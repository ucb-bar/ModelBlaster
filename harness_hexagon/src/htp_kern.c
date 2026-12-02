/* htp kernel table, host side: which ops the NPU takes, and their packed data (weights in HMX tile layout, bias banks,
 * per-column scales) placed in the graph arena at prepare. The DSP kernels are in dsp/. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "htp_q8.h"
#include "htp_fd.h"
#include "htp.h"

#define P(i) (op->ip[i])

static int dt(k3_graph *g, int id) { return g->t[id].dtype; }

static float wget(const k3_op *op, int j, int64_t i)       /* weight j element i as fp32 (binary16 widened) */
{
    if ((op->ip[K3_IP_WF16] >> j) & 1) {
        _Float16 h;
        memcpy(&h, (const uint8_t *)op->wp[j] + 2 * i, 2);
        return (float)h;
    }
    return ((const float *)op->wp[j])[i];
}

static int linear_ok(k3_graph *g, k3_op *op, int *N)
{
    const int kind = op->kind;
    if (kind != K_LINEAR_DQ_S8 && kind != K_LINEAR3_DQ_S8 && kind != K_LINEAR_DQ_ADD_S8) return 0;
    *N = kind == K_LINEAR3_DQ_S8 ? (int)(P(2) + P(3) + (op->nout > 2 ? P(4) : 0)) : (int)P(2);
    if (dt(g, op->in[0]) != DT_I8 || dt(g, op->in[1]) != DT_F32) return 0;
    for (int j = 0; j < op->nout; j++)
        if (dt(g, op->out[j]) != DT_F16) return 0;               /* fp32 outputs: every lane would be hard */
    if (kind == K_LINEAR_DQ_ADD_S8 && dt(g, op->in[2]) != DT_F16) return 0;
    if (!op->wp[0] || !op->wp[2]) return 0;
    if ((P(1) + 31) / 32 * 1024 * 4 > (5 << 20)) return 0;     /* two double-buffered 2-tile weight panels must fit VTCM */
    if (getenv("HTP_LIN_MINM") && P(0) < atoi(getenv("HTP_LIN_MINM"))) return 0;
    return 1;
}

static int quant_ok(k3_graph *g, k3_op *op)
{
    if (op->kind != K_QUANTIZE_ROWS_S8) return 0;
    const int xd = dt(g, op->in[0]);
    if (xd != DT_F16 && xd != DT_F32) return 0;
    if (dt(g, op->in[1]) != DT_F32 || dt(g, op->out[0]) != DT_I8 || dt(g, op->out[1]) != DT_F32) return 0;
    return 1;
}

/* opt-in fp16 HMX linear (HTP_F16HMX=1; bounded error, not the K3 fp16 contract): binary16 x, W, y */
int htp_f16hmx = -1;
static int f16hmx(void)
{
    if (htp_f16hmx < 0) htp_f16hmx = getenv("HTP_F16HMX") && atoi(getenv("HTP_F16HMX")) ? 1 : 0;
    return htp_f16hmx;
}
static int lin16_ok(k3_graph *g, k3_op *op)
{
    if (!f16hmx() || op->kind != K_LINEAR || op->nin != 1 || op->nout != 1) return 0;
    if (dt(g, op->in[0]) != DT_F16 || dt(g, op->out[0]) != DT_F16 || !op->wp[0]) return 0;
    if (!((op->ip[K3_IP_WF16] >> 0) & 1) || (op->wp[1] && !((op->ip[K3_IP_WF16] >> 1) & 1))) return 0;
    if (P(1) > 16384 || P(0) < 1) return 0;
    return 1;
}
static size_t lin16_size(k3_op *op)
{
    const size_t K = (size_t)P(1), N = (size_t)P(2), kt = (K + 63) / 64 * 2, nt = (N + 63) / 64 * 2;
    return nt * kt * 2048 + nt * 256 + 4096;
}
static void lin16_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t doff)
{
    k3_graph *g = &G->g;
    k3_op *op = &g->ops[idx];
    mbh_op *t = &G->tab[idx];
    const int M = (int)P(0), K = (int)P(1), N = (int)P(2), kt = (K + 63) / 64 * 2, nt = (N + 63) / 64 * 2;
    t->kind = MBH_LIN16;
    t->M = M; t->K = K; t->N = N; t->kt = kt; t->nt = nt; t->nout = 1; t->n0 = N;
    t->flags = MBH_F_OUT16 | MBH_F_IN16;
    t->in0 = htp_off(G, op->in[0]);
    t->out0 = htp_off(G, op->out[0]);
    /* weight tiles [nt][kt]: element (k, n) at half (k%32/2)*64 + (n%32)*2 + k%2 = W[n][k] */
    const _Float16 *w = (const _Float16 *)op->wp[0];
    _Float16 *T = (_Float16 *)dst;
    memset(dst, 0, (size_t)nt * kt * 2048);
    for (int n = 0; n < N; n++) {
        const int ct = n / 32, c = n % 32;
        for (int k = 0; k < K; k++) {
            const int kk = k / 32, r = k % 32;
            T[((size_t)ct * kt + kk) * 1024 + (r / 2) * 64 + c * 2 + (r & 1)] = w[(size_t)n * K + k];
        }
    }
    t->w = doff;
    const size_t o = (size_t)nt * kt * 2048;
    uint16_t *B = (uint16_t *)(dst + o);           /* bias blocks [nt][128 halves]: word c = {1.0, b_c}, then 128 zero bytes */
    memset(B, 0, (size_t)nt * 256);
    for (int ct = 0; ct < nt; ct++)
        for (int c = 0; c < 32; c++) {
            const int n = ct * 32 + c;
            _Float16 b = (_Float16)0.0f;
            if (op->wp[1] && n < N) b = (_Float16)wget(op, 1, n);
            B[(size_t)ct * 128 + 2 * c] = 0x3c00;
            memcpy(&B[(size_t)ct * 128 + 2 * c + 1], &b, 2);
        }
    t->bank = doff + (uint32_t)o;
    t->ip[18] = getenv("HTP_EPI_SF") ? 1 : 0;
    t->ip[19] = getenv("HTP_EPI_SERIAL") ? 1 : 0;      /* fp32 instead of binary16 transcendental epilogues (debug) */
    G->oi[idx].impl = "hmx16_lin";
    G->oi[idx].macs = (double)M * N * K;
    G->oi[idx].bytes = (double)M * K * 2 + (double)N * K * 2 + (double)M * N * 2;
}

/* vq-ports opt-in (HTP_C16DDR=1): a stride-2 conv16 whose column-phase planes exceed the 2 MB VTCM budget keeps them in
 * the op's arena region (DDR) instead: dealt there by HVX, cleaned, then read by the slab UDMA as the stride-1 input */
static int c16ddr(void) { static int v = -1; if (v < 0) v = getenv("HTP_C16DDR") && atoi(getenv("HTP_C16DDR")) ? 1 : 0; return v; }
static int64_t c16_php(const int64_t *q) { return q[10] == 2 ? 2 * q[1] * q[2] * ((q[3] + 1) / 2) * 2 + (64 << 10) : 0; }
static int c16_ddrph(const int64_t *q) { return q[10] == 2 && c16_php(q) > (2 << 20) && c16ddr(); }

/* opt-in fp16 HMX conv2d (HTP_F16HMX=1): NCHW, stride-1 columns, transposed GEMM with a bias row */
static int conv16_ok(k3_graph *g, k3_op *op)
{
    if (!f16hmx() || op->kind != K_CONV2D || op->nin != 1) return 0;
    const int64_t *q = op->ip;     /* N IC IH IW OC OH OW KH KW SH SW PH PW DH DW G */
    if (q[0] != 1 || q[15] > 1 || (q[10] != 1 && q[10] != 2) || q[14] != 1) return 0;
    int64_t php = q[10] == 2 ? 2 * q[1] * q[2] * ((q[3] + 1) / 2) * 2 + (64 << 10) : 0;   /* phase planes + staging */
    if (php > (2 << 20) && !c16_ddrph(q)) return 0;
    if (c16_ddrph(q)) php = (64 << 10) + 256;            /* vq-ports: planes in DDR, only the staging in VTCM */
    if (dt(g, op->in[0]) != DT_F16 || dt(g, op->out[0]) != DT_F16 || !op->wp[0] || !((op->ip[K3_IP_WF16] >> 0) & 1)) return 0;
    if (op->wp[1] && !((op->ip[K3_IP_WF16] >> 1) & 1)) return 0;
    const int64_t K = q[1] * q[7] * q[8] + 1, Kp = (K + 63) / 64 * 64, oct = (q[4] + 31) / 32;
    if (Kp > 8192 || oct * 32 * Kp * 2 > (3 << 20) || q[8] > 64) return 0;
    /* one block of one output row must fit (dsp/mbhtp_f16.c mbh_conv16 VTCM plan) */
    const int64_t OWq = q[6] + q[8] + 2, Pp = (OWq + 63) / 64 * 64, nsl = q[1] * q[7] * q[10];
    if (2 * (nsl * OWq * 2 + 2304) + 2 * Pp * Kp * 2 + 4 * Pp * oct * 32 * 2 + oct * 32 * Kp * 2 + php + 65536 > (8 << 20)) return 0;
    return 1;
}
static size_t conv16_size(k3_op *op)
{
    const int64_t *q = op->ip;
    const size_t K = (size_t)(q[1] * q[7] * q[8] + 1), kt = (K + 63) / 64 * 2, oct = (size_t)(q[4] + 31) / 32;
    size_t b = oct * kt * 2048 + 4096;
    if (q[7] > 1 && !getenv("HTP_NOCONVK")) {             /* per-kh weight tiles of the kh-offset variant (htp_fuse16.c) */
        const size_t ktx = (size_t)(q[1] * q[8] + 1 + 31) / 32;
        b = ((b + 4095) & ~(size_t)4095) + (size_t)q[7] * oct * ktx * 2048 + 4096;
    }
    if (c16_ddrph(q)) b = ((b + 4095) & ~(size_t)4095) + (size_t)(c16_php(q) - (64 << 10)) + 4096;   /* vq-ports: DDR phase planes */
    return b;
}
static void conv16_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t doff)
{
    k3_graph *g = &G->g;
    k3_op *op = &g->ops[idx];
    mbh_op *t = &G->tab[idx];
    const int64_t *q = op->ip;
    const int OC = (int)q[4], K = (int)(q[1] * q[7] * q[8] + 1), kt = (K + 63) / 64 * 2, oct = (OC + 31) / 32;
    t->kind = MBH_CONV16;
    for (int i = 0; i < 16; i++) t->ip[i] = (int32_t)q[i];
    t->M = OC; t->K = K; t->N = (int)(q[5] * q[6]); t->kt = kt; t->nt = oct;
    t->flags = MBH_F_OUT16 | MBH_F_IN16;
    t->in0 = htp_off(G, op->in[0]);
    t->out0 = htp_off(G, op->out[0]);
    /* W as activation tiles [oct][kt]: element (r = oc, c = k) at half (r%32/2)*64 + (c%32)*2 + r%2; column K-1 = bias */
    _Float16 *T = (_Float16 *)dst;
    memset(dst, 0, (size_t)oct * kt * 2048);
    for (int oc = 0; oc < OC; oc++)
        for (int k = 0; k < K; k++) {
            const float v = k < K - 1 ? wget(op, 0, (int64_t)oc * (K - 1) + k) : (op->wp[1] ? wget(op, 1, oc) : 0.0f);
            const int r = oc % 32, c = k % 32;
            T[((size_t)(oc / 32) * kt + k / 32) * 1024 + (r / 2) * 64 + c * 2 + (r & 1)] = (_Float16)v;
        }
    t->w = doff;
    if (c16_ddrph(q)) {                                   /* vq-ports: DDR phase planes at the end of the op's region */
        const size_t K0 = (size_t)(q[1] * q[7] * q[8] + 1), kt0 = (K0 + 63) / 64 * 2, oct0 = (size_t)(q[4] + 31) / 32;
        size_t b = oct0 * kt0 * 2048 + 4096;
        if (q[7] > 1 && !getenv("HTP_NOCONVK")) {
            const size_t ktx = (size_t)(q[1] * q[8] + 1 + 31) / 32;
            b = ((b + 4095) & ~(size_t)4095) + (size_t)q[7] * oct0 * ktx * 2048 + 4096;
        }
        b = (b + 4095) & ~(size_t)4095;
        t->ip[22] = (int32_t)(doff + b);
    }
    G->oi[idx].impl = "hmx16_conv";
    G->oi[idx].macs = (double)OC * (K - 1) * q[5] * q[6];
    G->oi[idx].bytes = (double)htp_tbytes(G, op->in[0]) + (double)htp_tbytes(G, op->out[0]);
}

/* vq-ports: grouped conv2d with one input channel per group (depthwise x m) on HVX (MBH_DWC, dsp/mbhtp_dwc.c), NCHW
 * binary16, exact vs kern_ref. HTP_NODWC=1 leaves it on the CPU reference. */
static int dwc_ok(k3_graph *g, k3_op *op)
{
    const int64_t *q = op->ip;     /* N IC IH IW OC OH OW KH KW SH SW PH PW DH DW G */
    if (op->kind != K_CONV2D_GROUPED || op->nin != 1 || getenv("HTP_NODWC")) return 0;
    if (q[0] != 1 || q[15] != q[1] || q[4] % q[1] || q[13] != q[14] || q[9] != q[10] || (q[9] != 1 && q[9] != 2)) return 0;
    if (q[13] > 1 && (q[9] != 1 || q[13] > 16)) return 0;    /* dilation: stride 1 only */
    if (q[7] > 7 || q[8] > 7 || q[11] >= (q[7] - 1) * q[13] + 1 || q[12] >= (q[8] - 1) * q[14] + 1) return 0;
    if (g->t[op->in[0]].dtype != DT_F16 || g->t[op->out[0]].dtype != DT_F16 || !op->wp[0] || !((op->ip[K3_IP_WF16] >> 0) & 1)) return 0;
    if (op->wp[1] && !((op->ip[K3_IP_WF16] >> 1) & 1)) return 0;
    /* one input plane + its m output planes must fit the VTCM plan (dsp/mbhtp_dwc.c) */
    const int64_t OWp = (q[6] + 63) / 64 * 64, PR = q[2] + 2 * q[11];
    int64_t RW = q[3] + 2 * q[12];
    if (RW < q[9] * OWp + (q[8] - 1) * q[14] + 65) RW = q[9] * OWp + (q[8] - 1) * q[14] + 65;
    RW = (RW + 63) / 64 * 64;
    if (PR * RW * 2 + (q[4] / q[1]) * q[5] * OWp * 2 + q[4] * (q[7] * q[8] * 2 + 4) + 65536 > (6 << 20)) return 0;
    return 1;
}
static size_t dwc_size(k3_op *op) { return (size_t)P(4) * P(7) * P(8) * 2 + 256 + (size_t)P(4) * 4 + 4096; }
/* vq-ports: maxpool2d NCHW (layout ip[14] = 0) binary16 on the same kernel (ip[14] = 1: -inf border, max); HTP_NODWC=1 off */
static int mpc_ok(k3_graph *g, k3_op *op)
{
    const int64_t *q = op->ip;     /* N C IH IW OH OW KH KW SH SW PH PW DH DW layout */
    if (op->kind != K_MAXPOOL2D || q[14] != 0 || getenv("HTP_NODWC") || q[0] != 1 || q[12] != 1 || q[13] != 1) return 0;
    if (q[8] != q[9] || (q[8] != 1 && q[8] != 2) || q[6] > 7 || q[7] > 7 || g->t[op->in[0]].dtype != DT_F16 || g->t[op->out[0]].dtype != DT_F16) return 0;
    if ((q[4] - 1) * q[8] + q[6] > q[2] + 2 * q[10] || (q[5] - 1) * q[9] + q[7] > q[3] + 2 * q[11]) return 0;  /* no ceil-mode overhang */
    const int64_t OWp = (q[5] + 63) / 64 * 64, PR = q[2] + 2 * q[10];
    int64_t RW = q[3] + 2 * q[11];
    if (RW < q[8] * OWp + q[7] + 64) RW = q[8] * OWp + q[7] + 64;
    RW = (RW + 63) / 64 * 64;
    return PR * RW * 2 + q[4] * OWp * 2 + 65536 <= (6 << 20);
}
/* vq-ports: upsample_nearest NCHW binary16 by 2 / 4 on the same kernel (ip[14] = 2), byte-identical; HTP_NODWC=1 off */
static int ups_ok(k3_graph *g, k3_op *op)
{
    const int64_t *q = op->ip;     /* NC IH IW OH OW */
    if (op->kind != K_UPSAMPLE_NEAREST || getenv("HTP_NODWC") || q[1] <= 0 || q[2] <= 0) return 0;
    const int64_t f = q[3] / q[1];
    if ((f != 2 && f != 4) || q[3] != f * q[1] || q[4] != f * q[2]) return 0;
    if (g->t[op->in[0]].dtype != DT_F16 || g->t[op->out[0]].dtype != DT_F16) return 0;
    return q[1] * q[2] * 2 + q[3] * q[4] * 2 + 16384 <= (6 << 20);
}
static void ups_prepare(htp_graph *G, int idx)
{
    k3_op *op = &G->g.ops[idx];
    mbh_op *t = &G->tab[idx];
    t->kind = MBH_DWC;
    t->flags = MBH_F_IN16 | MBH_F_OUT16;
    t->ip[0] = (int32_t)op->ip[0]; t->ip[1] = (int32_t)op->ip[1]; t->ip[2] = (int32_t)op->ip[2];
    t->ip[4] = (int32_t)op->ip[3]; t->ip[5] = (int32_t)op->ip[4]; t->ip[14] = 2;
    t->in0 = htp_off(G, op->in[0]);
    t->out0 = htp_off(G, op->out[0]);
    G->oi[idx].impl = "hvx_ups";
    G->oi[idx].bytes = (double)htp_tbytes(G, op->in[0]) + (double)htp_tbytes(G, op->out[0]);
}
static void mpc_prepare(htp_graph *G, int idx)
{
    k3_op *op = &G->g.ops[idx];
    mbh_op *t = &G->tab[idx];
    const int64_t *q = op->ip;
    t->kind = MBH_DWC;
    t->flags = MBH_F_IN16 | MBH_F_OUT16;
    const int32_t v[12] = {(int32_t)q[1], (int32_t)q[2], (int32_t)q[3], (int32_t)q[1], (int32_t)q[4], (int32_t)q[5], (int32_t)q[6],
                           (int32_t)q[7], (int32_t)q[8], (int32_t)q[9], (int32_t)q[10], (int32_t)q[11]};
    for (int i = 0; i < 12; i++) t->ip[i] = v[i];
    t->ip[14] = 1;
    t->in0 = htp_off(G, op->in[0]);
    t->out0 = htp_off(G, op->out[0]);
    G->oi[idx].impl = "hvx_mpc";
    G->oi[idx].bytes = (double)htp_tbytes(G, op->in[0]) + (double)htp_tbytes(G, op->out[0]);
}
static void dwc_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t doff)
{
    k3_graph *g = &G->g;
    k3_op *op = &g->ops[idx];
    mbh_op *t = &G->tab[idx];
    const int64_t *q = op->ip;
    const int OC = (int)q[4], KK = (int)(q[7] * q[8]);
    t->kind = MBH_DWC;
    t->flags = MBH_F_IN16 | MBH_F_OUT16;
    const int map[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    for (int i = 0; i < 12; i++) t->ip[i] = (int32_t)q[map[i]];
    t->ip[12] = op->wp[1] != NULL;
    t->ip[15] = (int32_t)q[13];                                 /* dilation */
    const uint32_t boff = ((uint32_t)OC * KK * 2 + 127) & ~127u;
    t->ip[13] = (int32_t)boff;
    memcpy(dst, op->wp[0], (size_t)OC * KK * 2);                 /* binary16 [OC][1][KH][KW] as stored */
    float *b = (float *)(dst + boff);
    if (op->wp[1]) for (int c = 0; c < OC; c++) b[c] = wget(op, 1, c);
    t->in0 = htp_off(G, op->in[0]);
    t->out0 = htp_off(G, op->out[0]);
    t->cs = doff;
    G->oi[idx].impl = "hvx_dwc";
    G->oi[idx].macs = (double)OC * KK * q[5] * q[6];
    G->oi[idx].bytes = (double)htp_tbytes(G, op->in[0]) + (double)htp_tbytes(G, op->out[0]);
}

/* ---------------- glue kinds ---------------- */
static int is16(k3_graph *g, int id) { return g->t[id].dtype == DT_F16; }
static int isf(k3_graph *g, int id) { return g->t[id].dtype == DT_F16 || g->t[id].dtype == DT_F32; }

/* elementwise opcode (dsp/mbhtp_glue.c EW_*) of an op over n contiguous elements, -1 if not taken */
static int ew_code(k3_graph *g, k3_op *op, int *nin)
{
    *nin = 1;
    switch (op->kind) {
    case K_ADD: *nin = 2; return 0;
    case K_MUL: *nin = 2; return 2;
    case K_MUL_SCALAR: return 5;
    case K_RELU: return 6;
    case K_SIGMOID: return 7;
    case K_GELU: return 8;
    case K_GELU_EXACT: return 9;
    case K_SILU: return 10;
    case K_SILU_MUL: *nin = 2; return 11;
    case K_TANH: return 12;
    case K_SOFTPLUS: return f16hmx() ? 16 : -1;       /* opt-in variant only (bounded error; the default keeps the CPU) */
    case K_CAST: return isf(g, op->in[0]) && isf(g, op->out[0]) ? 13 : -1;
    case K_EWISE1:
        switch (op->ip[0]) {
        case 6: return 12; case 7: return 7; case 8: return 6; case 12: return 8; case 13: return 9; case 14: return 10;
        case 30: return 13;
        case 4: return getenv("HTP_NOSIN") ? -1 : 20;   /* vq-lang-gd: rsqrt on HVX (3 Newton steps) */
        case 9: return getenv("HTP_NOSIN") ? -1 : 19;    /* vq-lang-gd: sin on HVX (bounded, |err| < 4e-6) */
        case 20: return getenv("HTP_ELU") && atoi(getenv("HTP_ELU")) ? 17 : -1;   /* vq-ports opt-in: elu on HVX (bounded, vexp) */
        case 15: return getenv("HTP_ELU") && atoi(getenv("HTP_ELU")) && op->fp[0] == 0.0 && op->fp[1] == 6.0 ? 18 : -1;  /* relu6 (exact) */
        }
        return -1;
    }
    return -1;
}

/* columns for a dense n-element stream: a divisor of n in [64, 4096] (rows of C), or n itself when small */
static int dense_cols(int64_t n)
{
    for (int c = 4096; c >= 64; c--)
        if (n % c == 0) return c;
    return n <= 65536 ? (int)n : 0;
}

typedef struct { uint32_t so, d_o, rb, nr, ss, ds; } dmae;
/* UDMA list of a data-movement op (NULL out: count only); -1 if not expressible */
static int64_t dma_entries(htp_graph *G, k3_op *op, dmae *out)
{
    k3_graph *g = &G->g;
    int64_t n = 0;
#define EMIT(a, b, c, d, e, f) do { if (out) { dmae t_ = {(uint32_t)(a), (uint32_t)(b), (uint32_t)(c), (uint32_t)(d), (uint32_t)(e), (uint32_t)(f)}; out[n] = t_; } n++; } while (0)
    if (op->kind == K_STRIDED_COPY) {
        const int64_t *d = op->ip + 1, *st = op->ip + 7, off = op->ip[0];
        const size_t es = k3_esz(g->t[op->in[0]].dtype);
        if (st[5] != 1) return -1;
        const uint32_t si = htp_off(G, op->in[0]), so = htp_off(G, op->out[0]);
        int64_t o = 0;
        for (int64_t i0 = 0; i0 < d[0]; i0++)
            for (int64_t i1 = 0; i1 < d[1]; i1++)
                for (int64_t i2 = 0; i2 < d[2]; i2++)
                    for (int64_t i3 = 0; i3 < d[3]; i3++) {
                        const int64_t b = off + i0 * st[0] + i1 * st[1] + i2 * st[2] + i3 * st[3];
                        EMIT(si + b * es, so + o * es, d[5] * es, d[4], st[4] * es, d[5] * es);
                        o += d[4] * d[5];
                        if (n > 200000) return -1;
                    }
        return n;
    }
    if (op->kind == K_CATN) {
        const int64_t n_in = op->ip[0], outer = op->ip[1], inner = op->ip[2];
        int64_t ctot = 0;
        for (int i = 0; i < n_in; i++) ctot += op->ip[3 + i];
        const size_t es = k3_esz(g->t[op->out[0]].dtype);
        const uint32_t so = htp_off(G, op->out[0]);
        for (int i = 0, cpos = 0; i < n_in; cpos += (int)op->ip[3 + i], i++) {
            const int64_t c = op->ip[3 + i];
            /* rows = outer, row = c * inner elements: src dense, dst stride ctot * inner */
            EMIT(htp_off(G, op->in[i]), so + cpos * inner * es, c * inner * es, outer, c * inner * es, ctot * inner * es);
        }
        return n;
    }
    if (op->kind == K_IM2COL && op->ip[13] == 1) {      /* NHWC: rows (oh, ow), columns (kh, kw, ic) */
        const int64_t IC = op->ip[0], IH = op->ip[1], IW = op->ip[2], OH = op->ip[3], OW = op->ip[4], KH = op->ip[5],
                      KW = op->ip[6], SH = op->ip[7], SW = op->ip[8], PH = op->ip[9], PW = op->ip[10], DH = op->ip[11],
                      DW = op->ip[12], KK = IC * KH * KW;
        const size_t es = k3_esz(g->t[op->in[0]].dtype);
        const uint32_t si = htp_off(G, op->in[0]), so = htp_off(G, op->out[0]);
        for (int64_t oh = 0; oh < OH; oh++)
            for (int64_t kh = 0; kh < KH; kh++) {
                const int64_t ih = oh * SH - PH + kh * DH;
                if (ih < 0 || ih >= IH) continue;              /* stays zero (arena zeroed; no other writer) */
                for (int64_t kw = 0; kw < KW; kw++) {
                    int64_t ow0 = 0, ow1 = OW;                  /* valid: 0 <= ow*SW - PW + kw*DW < IW */
                    while (ow0 < OW && ow0 * SW - PW + kw * DW < 0) ow0++;
                    while (ow1 > ow0 && (ow1 - 1) * SW - PW + kw * DW >= IW) ow1--;
                    if (ow1 <= ow0) continue;
                    const int64_t iw0 = ow0 * SW - PW + kw * DW;
                    EMIT(si + ((ih * IW + iw0) * IC) * es, so + ((oh * OW + ow0) * KK + (kh * KW + kw) * IC) * es, IC * es,
                         ow1 - ow0, SW * IC * es, KK * es);
                    if (n > 200000) return -1;
                }
            }
        return n;
    }
    return -1;
#undef EMIT
}

/* vq-lang-gd: K_ROW_GATHER with a constant index as a UDMA list. Runs of consecutive source rows -> one descriptor
 * each, consecutive runs of the same length with constant source / destination steps (>= the run size) -> one 2D
 * descriptor; zero rows (-1) as 1D descriptors from a zero region (RG_ZB bytes at zoff, the arena is zeroed at prepare
 * and nothing writes it). out == NULL: count only. */
#define RG_ZB (64u << 10)
static int64_t rg_entries(htp_graph *G, k3_op *op, dmae *out, uint32_t zoff)
{
    k3_graph *g = &G->g;
    const int64_t J = op->ip[1], inner = op->ip[2];
    const size_t es = k3_esz(g->t[op->in[0]].dtype), R = (size_t)inner * es;
    const int32_t *idx = (const int32_t *)(g->cblob + g->t[op->in[1]].a);
    const uint32_t si = out ? htp_off(G, op->in[0]) : 0, so = out ? htp_off(G, op->out[0]) : 0;
    int64_t n = 0;
    dmae cur = {0, 0, 0, 0, 0, 0};
    int have = 0;
#define RG_FLUSH() do { if (have) { if (out) out[n] = cur; n++; have = 0; } } while (0)
    if (R >= (1u << 22) || R == 0) return -1;
    for (int64_t j = 0; j < J;) {
        int64_t k = j + 1;
        if (idx[j] < 0) {
            while (k < J && idx[k] < 0) k++;
            RG_FLUSH();
            size_t bytes = (size_t)(k - j) * R;
            uint32_t d = so + (uint32_t)(j * R);
            while (bytes) {
                const uint32_t c = bytes > RG_ZB ? RG_ZB : (uint32_t)bytes;
                dmae z = {zoff, d, c, 1, c, c};
                if (out) out[n] = z;
                n++;
                d += c; bytes -= c;
            }
        } else {
            while (k < J && idx[k] == idx[k - 1] + 1) k++;
            const uint32_t rb = (uint32_t)((k - j) * R), s0 = si + (uint32_t)((size_t)idx[j] * R), d0 = so + (uint32_t)(j * R);
            if (rb >= (1u << 24)) return -1;
            if (have && cur.rb == rb && cur.nr < 65535) {
                const int64_t ss = (int64_t)s0 - (int64_t)(cur.so + (uint64_t)(cur.nr - 1) * (cur.nr > 1 ? cur.ss : 0));
                const int64_t ds = (int64_t)d0 - (int64_t)(cur.d_o + (uint64_t)(cur.nr - 1) * (cur.nr > 1 ? cur.ds : 0));
                if (cur.nr == 1 && ss >= rb && ds >= rb && ss < (1 << 24) && ds < (1 << 24)) {
                    cur.ss = (uint32_t)ss; cur.ds = (uint32_t)ds; cur.nr = 2;
                } else if (cur.nr > 1 && ss == cur.ss && ds == cur.ds) {
                    cur.nr++;
                } else {
                    RG_FLUSH();
                }
            } else {
                RG_FLUSH();
            }
            if (!have) { dmae e = {s0, d0, rb, 1, rb, rb}; cur = e; have = 1; }
        }
        j = k;
        if (n > 400000) return -1;
    }
    RG_FLUSH();
#undef RG_FLUSH
    return n;
}

/* vq-lang-gd: K_MSDA on HVX (dsp/mbhtp_msda.c): D = 32, L P = 16, L <= 4, even head count, binary16 tensors */
static int msda_ok(k3_graph *g, k3_op *op)
{
    if (op->kind != K_MSDA || getenv("HTP_NOMSDA")) return 0;
    const int64_t *p = op->ip;
    if (p[3] != 32 || p[4] * p[5] != 16 || p[4] > 4 || (p[2] & 1) || p[2] > 64 || (p[6] == 1 && p[5] != 4)) return 0;
    for (int j = 0; j < op->nin; j++) if (g->t[op->in[j]].dtype != DT_F16) return 0;
    if (g->t[op->out[0]].dtype != DT_F16) return 0;
    const size_t maps = 4 * (((size_t)(p[0] + 2) * 64 + 127) & ~(size_t)127) + 256;
    return maps + (size_t)128 * p[2] * 64 * 2 + (size_t)128 * p[2] * 160 + 4096 < (8u << 20);
}

/* vq-lang-gd: K_WATTN on HVX (dsp/mbhtp_wattn.c): S = 49, D = 32, binary16 qkv / bias / output, int32 classes */
static int wattn_ok(k3_graph *g, k3_op *op)
{
    if (op->kind != K_WATTN || getenv("HTP_NOWATTN")) return 0;
    const int64_t *p = op->ip;
    if (p[2] != 32 || p[3] != 49) return 0;
    if (g->t[op->in[0]].dtype != DT_F16 || g->t[op->in[1]].dtype != DT_F16 || g->t[op->out[0]].dtype != DT_F16) return 0;
    if (g->t[op->in[1]].kind != TK_CONST || g->t[op->in[2]].kind != TK_CONST || g->t[op->in[2]].dtype != DT_I32) return 0;
    const size_t bt = (size_t)p[4] * p[1] * 49 * 128, rowb = (size_t)p[1] * 32 * 6, orow = (size_t)p[1] * 64;
    return bt + 4 * 285 * 128 + 2 * 49 * (rowb + orow) + 16384 < (8u << 20);
}
static size_t wattn_size(k3_op *op) { return (size_t)op->ip[4] * op->ip[1] * 49 * 128 + (size_t)op->ip[0] * 4 + 4096; }
static void wattn_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t doff)
{
    k3_graph *g = &G->g;
    k3_op *op = &g->ops[idx];
    mbh_op *t = &G->tab[idx];
    const int nW = (int)op->ip[0], H = (int)op->ip[1], ncls = (int)op->ip[4];
    const uint16_t *b = (const uint16_t *)(g->cblob + g->t[op->in[1]].a);
    uint16_t *bt = (uint16_t *)dst;                         /* [ncls][H][j][64 queries] */
    memset(bt, 0, (size_t)ncls * H * 49 * 128);
    for (int c = 0; c < ncls; c++)
        for (int h = 0; h < H; h++)
            for (int i = 0; i < 49; i++)
                for (int j = 0; j < 49; j++)
                    bt[(((size_t)c * H + h) * 49 + j) * 64 + i] = b[(((size_t)c * H + h) * 49 + i) * 49 + j];
    const size_t btb = (size_t)ncls * H * 49 * 128;
    memcpy(dst + btb, g->cblob + g->t[op->in[2]].a, (size_t)nW * 4);
    t->kind = MBH_WATTN;
    t->flags = MBH_F_IN16 | MBH_F_OUT16;
    t->in0 = htp_off(G, op->in[0]);
    t->out0 = htp_off(G, op->out[0]);
    t->cs = doff;
    t->w = doff + (uint32_t)btb;
    for (int i = 0; i < 5; i++) t->ip[i] = (int32_t)op->ip[i];
    G->oi[idx].impl = "hvx_wattn";
    G->oi[idx].macs = 2.0 * nW * H * 49 * 49 * 32;
    G->oi[idx].bytes = (double)nW * 49 * H * 32 * 2 * 4;
}

static int glue_ok(htp_graph *G, k3_op *op, size_t *bytes)
{
    k3_graph *g = &G->g;
    int nin;
    *bytes = 64;
    if (getenv("HTP_NO_GLUE")) return 0;
    if (ew_code(g, op, &nin) >= 0) {
        for (int j = 0; j < nin; j++) if (!isf(g, op->in[j])) return 0;
        if (!isf(g, op->out[0])) return 0;
        return dense_cols(op->kind == K_EWISE1 ? op->ip[1] : op->ip[0]) > 0;
    }
    if (op->kind == K_EWISE2) {
        const int64_t *d = op->ip + 1, *sa = op->ip + 7, *sb = op->ip + 13;
        const int opc = (int)op->ip[0];
        if (!(opc == 0 || opc == 1 || opc == 2 || opc == 4 || opc == 5)) return 0;
        if (d[0] * d[1] * d[2] * d[3] != 1 || sa[5] != 1 || sb[5] != 1) return 0;
        if (!isf(g, op->in[0]) || !isf(g, op->in[1]) || !isf(g, op->out[0])) return 0;
        if (d[4] > 1 && sa[4] == 0 && !(sb[4] != 0 && (opc == 0 || opc == 2 || opc == 4 || opc == 5) && op->fp[0] == 1.0)) return 0;
        if (d[4] > 1 && sa[4] < d[5] && sa[4] != 0) return 0;      /* overlapping rows */
        if (d[4] > 1 && sb[4] < d[5] && sb[4] != 0) return 0;
        if (d[4] == 1 && d[5] > 65536) return dense_cols(d[5]) > 0;    /* one long dense row: re-rowed at prepare */
        return d[5] <= 65536;
    }
    if (op->kind == K_LAYER_NORM || op->kind == K_RMS_NORM) {
        if (!isf(g, op->in[0]) || !isf(g, op->out[0]) || op->ip[1] > 16384) return 0;
        *bytes = (size_t)op->ip[1] * 8 + 64;
        return 1;
    }
    if (op->kind == K_CONV_T2D) {
        const int64_t *q = op->ip;     /* N IC IH IW OC OH OW KH KW SH SW PH PW DH DW G */
        if (q[0] != 1 || q[15] != 1 || q[7] != q[9] || q[8] != q[10] || q[11] || q[12] || q[13] != 1 || q[14] != 1) return 0;
        if (q[5] != q[2] * q[7] || q[6] != q[3] * q[8] || !(q[8] == 1 || q[8] == 2 || q[8] == 4)) return 0;
        if (!is16(g, op->in[0]) || !is16(g, op->out[0]) || q[1] > 4096) return 0;
        const size_t N = (size_t)q[4] * q[7] * q[8], M = (size_t)q[2] * q[3];
        *bytes = N * q[1] * 2 + q[4] * 4 + 256 + N * (M + 64) * 2 + (size_t)q[4] * q[5] * q[6] * 2 + 4096;
        return 1;
    }
    if (op->kind == K_MAXPOOL2D)
        return op->ip[14] == 1 && op->ip[0] == 1 && is16(g, op->in[0]) && is16(g, op->out[0]) && op->ip[1] % 64 == 0;
    if (op->kind == K_CONV2D) {          /* N IC IH IW OC OH OW KH KW SH SW PH PW DH DW */
        const int64_t *q = op->ip;
        if (q[0] != 1 || q[7] != q[9] || q[8] != q[10] || q[11] || q[12] || q[13] != 1 || q[14] != 1) return 0;
        if (!is16(g, op->in[0]) || !is16(g, op->out[0]) || q[5] * q[9] > q[2] || q[6] * q[10] > q[3]) return 0;
        const size_t K = (size_t)q[1] * q[7] * q[8], M = (size_t)q[5] * q[6], OC = (size_t)q[4];
        if (K > 4096 || M > 4096) return 0;
        const size_t nl = (size_t)q[5] * q[1] * q[7];
        *bytes = OC * K * 2 + 256 + OC * 4 + 256 + M * K * 2 + 256 + 4 + nl * 24 + 4096;
        return 1;
    }
    if (op->kind == K_ROPE_HALF)
        return (op->ip[2] == 32 || op->ip[2] == 64) && is16(g, op->in[0]) && is16(g, op->in[1]) && is16(g, op->in[2]) &&
               is16(g, op->out[0]) && op->ip[0] * op->ip[1] * op->ip[2] * 2 * 2 * 2 < (6 << 20);   /* vq-lang: half 64 */
    if (op->kind == K_SOFTMAX) return isf(g, op->in[0]) && isf(g, op->out[0]) && op->ip[1] <= 32768;   /* vq-lang-gd: 16384 -> 32768 */
    if (op->kind == K_ROW_GATHER) {                         /* vq-lang-gd: constant index -> UDMA list */
        if (g->t[op->in[1]].kind != TK_CONST || g->t[op->in[1]].dtype != DT_I32) return 0;
        const int64_t n = rg_entries(G, op, NULL, 0);
        if (n < 0) return 0;
        *bytes = ((4 + (size_t)n * 24 + 4095) & ~(size_t)4095) + RG_ZB;
        return 1;
    }
    if (op->kind == K_IM2COL && op->ip[13] == 0) {
        if (!is16(g, op->in[0]) || op->ip[8] > 2 || op->ip[10] > 64) return 0;
        return 1;
    }
    if (op->kind == K_STRIDED_COPY && op->ip[12] != 1) {   /* element-strided inner dim: a batched transpose? */
        const int64_t *d = op->ip + 1, *st = op->ip + 7;
        if (d[0] * d[1] * d[2] == 1 && st[4] == 1 && st[5] >= d[4] && k3_esz(g->t[op->in[0]].dtype) == 2 &&
            op->ip[0] == 0 && (d[3] == 1 || st[3] >= 0))
            return 1;
        return 0;
    }
    if (op->kind == K_STRIDED_COPY || op->kind == K_CATN || op->kind == K_IM2COL) {
        if (op->kind == K_CATN && op->ip[0] > 8) return 0;
        int64_t n = dma_entries(G, op, NULL);
        if (n < 0) return 0;
        *bytes = 4 + (size_t)n * 24 + 64;
        return 1;
    }
    if (op->kind == K_MATMUL || op->kind == K_BMM_STRIDED) {
        for (int j = 0; j < 2; j++) if (!is16(g, op->in[j])) return 0;
        if (!is16(g, op->out[0])) return 0;
        if (op->kind == K_BMM_STRIDED) {
            const int64_t *p = op->ip;
            if (p[9] != 1 || p[19] != 1 || !(p[14] == 1 || p[13] == 1)) return 0;
            if (p[3] > 4096 || p[4] > 4096) return 0;
            for (int i = 0; i < 20; i++) if (p[i] > 0x7fffffff) return 0;
        } else if (op->ip[1] > 4096 || op->ip[2] > 4096) return 0;
        return 1;
    }
    if (op->kind == K_SDPA) {
        for (int j = 0; j < 3; j++) if (!is16(g, op->in[j])) return 0;
        if ((op->ip[3] && op->ip[3] != op->ip[1]) || (getenv("HTP_SDPA_VIAKV") && atoi(getenv("HTP_SDPA_VIAKV")))) {   /* vq-ports */
            if (!is16(g, op->out[0]) || (op->ip[3] ? op->ip[3] : op->ip[1]) > 2048 || op->ip[2] > 128 || op->ip[1] > 16384) return 0;
            *bytes = 4096;
            return 1;
        }
        if (!is16(g, op->out[0]) || op->ip[1] > 2048 || op->ip[2] > 256) return 0;
        *bytes = (size_t)op->ip[1] * op->ip[1] * 2 + 4096;
        return 1;
    }
    return 0;
}

static void glue_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t doff)
{
    k3_graph *g = &G->g;
    k3_op *op = &g->ops[idx];
    mbh_op *t = &G->tab[idx];
    htp_opinfo *oi = &G->oi[idx];
    int nin;
    t->in0 = htp_off(G, op->in[0]);
    if (op->nin > 1) t->in1 = htp_off(G, op->in[1]);
    if (op->nin > 2) t->in2 = htp_off(G, op->in[2]);
    t->out0 = htp_off(G, op->out[0]);
    if (is16(g, op->in[0])) t->flags |= MBH_F_IN16;
    if (op->nin > 1 && is16(g, op->in[1])) t->flags |= 1u << 11;
    if (is16(g, op->out[0])) t->flags |= MBH_F_OUT16;
    const int opc = ew_code(g, op, &nin);
    if (opc >= 0) {
        const int64_t n = op->kind == K_EWISE1 ? op->ip[1] : op->ip[0];
        const int C = dense_cols(n);
        t->kind = MBH_EW;
        t->ip[0] = opc; t->ip[1] = (int)(n / C); t->ip[2] = C; t->ip[3] = C; t->ip[4] = C; t->ip[6] = C; t->ip[7] = nin;
        t->fp[0] = (float)op->fp[0];
        oi->impl = "hvx_ew";
        oi->bytes = (double)n * 2 * (nin + 1);
        return;
    }
    if (op->kind == K_EWISE2) {
        const int64_t *d = op->ip + 1, *sa = op->ip + 7, *sb = op->ip + 13;
        const int o = (int)op->ip[0];
        const float alpha = (float)op->fp[0];
        int code = o == 0 ? 0 : o == 1 ? 1 : o == 2 ? 2 : o == 4 ? 3 : 4;
        if ((o == 0 || o == 1) && alpha != 1.0f) code = o == 0 ? 14 : 15;
        t->kind = MBH_EW;
        t->ip[0] = code; t->ip[1] = (int)d[4]; t->ip[2] = (int)d[5]; t->ip[3] = (int)sa[4]; t->ip[4] = (int)sb[4];
        t->ip[6] = (int)d[5]; t->ip[7] = 2;
        t->fp[0] = alpha;
        if (d[4] == 1) { t->ip[3] = (int)d[5]; t->ip[4] = (int)d[5]; }
        if (d[4] == 1 && d[5] > 65536) {                  /* dense: rows of C columns (same elementwise arithmetic) */
            const int C = dense_cols(d[5]);
            t->ip[1] = (int)(d[5] / C); t->ip[2] = C; t->ip[3] = C; t->ip[4] = C; t->ip[6] = C;
        }
        if (d[4] > 1 && sa[4] == 0) {          /* a broadcast row: swap operands (commutative opcodes only) */
            uint32_t tmp = t->in0; t->in0 = t->in1; t->in1 = tmp;
            const uint32_t fa = t->flags & MBH_F_IN16, fb = t->flags & (1u << 11);
            t->flags = (t->flags & ~(MBH_F_IN16 | (1u << 11))) | (fa ? (1u << 11) : 0) | (fb ? MBH_F_IN16 : 0);
            t->ip[3] = (int)sb[4]; t->ip[4] = 0;
        }
        oi->impl = "hvx_ew2";
        oi->bytes = (double)d[4] * d[5] * 6;
        return;
    }
    if (op->kind == K_LAYER_NORM || op->kind == K_RMS_NORM) {
        const int M = (int)op->ip[0], K = (int)op->ip[1];
        t->kind = MBH_LNORM;
        t->ip[1] = M; t->ip[2] = K; t->ip[3] = K; t->ip[6] = K; t->ip[7] = 1;
        t->fp[1] = (float)op->fp[0];
        if (op->kind == K_RMS_NORM) {
            /* row_op reads ip[1] as rows; the norm kind flag is in ip[9] */
        }
        float *gb = (float *)dst;
        if (op->kind == K_LAYER_NORM) {
            t->flags |= MBH_F_BIAS;
            for (int k = 0; k < K; k++) {
                gb[k] = op->wp[0] ? wget(op, 0, k) : 1.0f;
                gb[K + k] = op->wp[1] ? wget(op, 1, k) : 0.0f;
            }
            t->ip[8] = (op->wp[0] ? 0 : 1) | (op->wp[1] ? 0 : 2);
        }
        t->ip[9] = op->kind == K_RMS_NORM;
        if (f16hmx() && !getenv("HTP_NONORM4")) t->ip[10] = 4;     /* four rows interleaved (byte-identical) */
        t->cs = doff;
        oi->impl = "hvx_norm";
        oi->bytes = (double)M * K * 4;
        return;
    }
    if (op->kind == K_CONV_T2D) {
        const int64_t *q = op->ip;
        const int IC = (int)q[1], OC = (int)q[4], KH = (int)q[7], KW = (int)q[8], N = OC * KH * KW;
        t->kind = MBH_CONVT;
        for (int i = 0; i < 16; i++) t->ip[i] = (int32_t)q[i];
        _Float16 *Wt = (_Float16 *)dst;            /* w [IC][OC][KH][KW] -> Wt [(oc,kh,kw)][ic] */
        for (int ic = 0; ic < IC; ic++)
            for (int n = 0; n < N; n++) Wt[(size_t)n * IC + ic] = (_Float16)wget(op, 0, (int64_t)ic * N + n);
        float *b = (float *)(dst + (size_t)N * IC * 2);
        if (op->wp[1]) { t->flags |= MBH_F_BIAS; for (int o = 0; o < OC; o++) b[o] = wget(op, 1, o); }
        t->cs = doff;
        oi->impl = "hvx_convt";
        oi->macs = (double)N * IC * q[2] * q[3];
        return;
    }
    if (op->kind == K_MAXPOOL2D) {
        t->kind = MBH_POOL;
        for (int i = 0; i < 14; i++) t->ip[i] = (int32_t)op->ip[i];
        oi->impl = "hvx_maxpool";
        oi->bytes = (double)htp_tbytes(G, op->in[0]) + htp_tbytes(G, op->out[0]);
        return;
    }
    if (op->kind == K_CONV2D) {
        const int64_t *q = op->ip;
        const int IC = (int)q[1], IH = (int)q[2], IW = (int)q[3], OC = (int)q[4], OH = (int)q[5], OW = (int)q[6], KH = (int)q[7],
                  KW = (int)q[8], SH = (int)q[9], SW = (int)q[10];
        const int K = IC * KH * KW, M = OH * OW;
        size_t o = 0;
        _Float16 *W = (_Float16 *)dst;                       /* weight [OC][IC][KH][KW] = [OC][K] */
        for (size_t i = 0; i < (size_t)OC * K; i++) W[i] = (_Float16)wget(op, 0, (int64_t)i);
        o = ((size_t)OC * K * 2 + 255) & ~(size_t)255;
        const size_t boff = o;
        float *b = (float *)(dst + o);
        if (op->wp[1]) for (int c = 0; c < OC; c++) b[c] = wget(op, 1, c);
        o = (o + (size_t)OC * 4 + 255) & ~(size_t)255;
        const size_t aoff = o;
        o = (o + (size_t)M * K * 2 + 255) & ~(size_t)255;
        const size_t loff = o;
        uint32_t *L = (uint32_t *)(dst + o);
        uint32_t n = 0;
        const uint32_t xi = htp_off(G, op->in[0]), ai = doff + (uint32_t)aoff;
        for (int oh = 0; oh < OH; oh++)
            for (int ic = 0; ic < IC; ic++)
                for (int kh = 0; kh < KH; kh++) {
                    uint32_t *e = L + 1 + 6 * n++;
                    e[0] = xi + (uint32_t)(((size_t)ic * IH + (size_t)oh * SH + kh) * IW) * 2;       /* x[ic][oh*SH+kh][0] */
                    e[1] = ai + (uint32_t)(((size_t)oh * OW * K) + ((size_t)ic * KH + kh) * KW) * 2; /* A[oh*OW][(ic,kh,0)] */
                    e[2] = (uint32_t)KW * 2; e[3] = (uint32_t)OW; e[4] = (uint32_t)SW * 2; e[5] = (uint32_t)K * 2;
                }
        L[0] = n;
        t->kind = MBH_CONV;
        t->ip[0] = OC; t->ip[1] = K; t->ip[2] = M; t->ip[3] = 0; t->ip[4] = (int)boff; t->ip[5] = (int)aoff;
        t->ip[6] = (int)loff; t->ip[7] = op->wp[1] != NULL;
        t->cs = doff;
        oi->impl = "udma_im2col+hvx_gemm16";
        oi->macs = (double)OC * K * M;
        return;
    }
    if (op->kind == K_ROPE_HALF) {
        t->kind = MBH_ROPE;
        t->ip[0] = (int)op->ip[0]; t->ip[1] = (int)op->ip[1]; t->ip[2] = (int)op->ip[2];
        oi->impl = "hvx_rope";
        oi->bytes = (double)htp_tbytes(G, op->in[0]) * 2;
        return;
    }
    if (op->kind == K_SOFTMAX) {
        t->kind = MBH_SOFTMAX;
        t->ip[1] = (int)op->ip[0]; t->ip[2] = (int)op->ip[1]; t->ip[3] = (int)op->ip[1]; t->ip[6] = (int)op->ip[1]; t->ip[7] = 1;
        oi->impl = "hvx_softmax";
        oi->bytes = (double)op->ip[0] * op->ip[1] * 4;
        return;
    }
    if (op->kind == K_IM2COL && op->ip[13] == 0) {
        t->kind = MBH_IM2COL;
        for (int i = 0; i < 13; i++) t->ip[i] = (int32_t)op->ip[i];
        oi->impl = "hvx_im2col";
        oi->bytes = (double)htp_tbytes(G, op->out[0]) * 1.2;
        return;
    }
    if (op->kind == K_STRIDED_COPY && op->ip[12] != 1) {
        const int64_t *d = op->ip + 1, *st = op->ip + 7;
        t->kind = MBH_TRANS;
        t->ip[0] = (int)d[3]; t->ip[1] = (int)d[4]; t->ip[2] = (int)d[5]; t->ip[3] = (int)st[3]; t->ip[4] = (int)st[5];
        oi->impl = "hvx_transpose";
        oi->bytes = (double)htp_tbytes(G, op->out[0]) * 2;
        return;
    }
    if (op->kind == K_ROW_GATHER) {                         /* vq-lang-gd */
        uint32_t *L = (uint32_t *)dst;
        const size_t lb = (4 + (size_t)rg_entries(G, op, NULL, 0) * 24 + 4095) & ~(size_t)4095;
        L[0] = (uint32_t)rg_entries(G, op, (dmae *)(L + 1), doff + (uint32_t)lb);
        t->kind = MBH_COPY2D;
        t->cs = doff;
        oi->impl = "udma_rowgather";
        oi->bytes = (double)htp_tbytes(G, op->out[0]) * 2;
        return;
    }
    if (op->kind == K_STRIDED_COPY || op->kind == K_CATN || op->kind == K_IM2COL) {
        uint32_t *L = (uint32_t *)dst;
        int64_t n = dma_entries(G, op, (dmae *)(L + 1));
        L[0] = (uint32_t)n;
        t->kind = MBH_COPY2D;
        t->cs = doff;
        oi->impl = op->kind == K_IM2COL ? "udma_im2col" : "udma_copy";
        oi->bytes = (double)htp_tbytes(G, op->out[0]) * 2;
        return;
    }
    if (op->kind == K_MATMUL || op->kind == K_BMM_STRIDED) {
        t->kind = MBH_BMM;
        t->cs = doff;                                     /* fp16 HMX variant: room for a fused attention's mask tiles */
        t->ip[21] = getenv("HTP_BMM_HMX") && atoi(getenv("HTP_BMM_HMX")) ? 1 : 0;   /* opt-in HMX fp16 (bounded) */
        if (op->kind == K_MATMUL) {
            const int M = (int)op->ip[0], K = (int)op->ip[1], N = (int)op->ip[2];
            int p[20] = {1, 1, M, K, N, 0, 0, 0, K, 1, 0, 0, 0, N, 1, 0, 0, 0, N, 1};
            for (int i = 0; i < 20; i++) t->ip[i] = p[i];
            oi->macs = (double)M * K * N;
        } else {
            for (int i = 0; i < 20; i++) t->ip[i] = (int32_t)op->ip[i];
            oi->macs = (double)op->ip[0] * op->ip[1] * op->ip[2] * op->ip[3] * op->ip[4];
        }
        oi->impl = t->ip[21] ? "hmx16_gemm" : "hvx_gemm16";
        return;
    }
    if (op->kind == K_SDPA) {
        t->kind = MBH_SDPA;
        t->ip[23] = getenv("HTP_SDPA_HMX") && atoi(getenv("HTP_SDPA_HMX")) ? 0 : 1;   /* opt-in HMX fp16 sdpa (bounded, 8.2e-4 vs 7.5e-4) */
        t->ip[22] = getenv("HTP_SDPA_NOKC") ? 1 : 0;      /* key centring off (debug) */
        if (f16hmx()) {                                   /* fp16 HMX variant: pipelined sdpa, binary16 exp */
            t->ip[23] = 0; t->ip[12] = getenv("HTP_SDPA_NOPIPE") ? 0 : 1; t->ip[13] = getenv("HTP_SDPA_SFEXP") ? 1 : 0;
        }
        t->ip[0] = (int)op->ip[0]; t->ip[1] = (int)op->ip[1]; t->ip[2] = (int)op->ip[2];
        if (op->ip[2] != 16 && op->ip[2] != 64) {          /* vq-ports C684: the HMX attention kernels default ip[11] = 0 to */
            _Float16 hs = (_Float16)(1.0f / sqrtf((float)op->ip[2]));    /* 0.125 (D 64) or 0.25 (else): pass 1/sqrt(D) */
            uint16_t hb; memcpy(&hb, &hs, 2); t->ip[11] = hb;           /* (D 16 / 64 plans keep ip[11] = 0: unchanged) */
        }
        t->cs = doff;
        oi->impl = t->ip[23] ? "hvx_sdpa" : "hmx16_sdpa";
        oi->macs = 2.0 * op->ip[0] * op->ip[1] * op->ip[1] * op->ip[2];
        /* vq-ports: unequal key / value length; HTP_SDPA_VIAKV=1 also routes equal-length sdpa through this path (the
         * default HMX paths are wrong for SegFormer-B0's stage 4, S = 60, 8 heads, D = 32: check max_rel 0.52) */
        if ((op->ip[3] && op->ip[3] != op->ip[1]) || (getenv("HTP_SDPA_VIAKV") && atoi(getenv("HTP_SDPA_VIAKV")))) {
            const int S = (int)op->ip[1], T = op->ip[3] ? (int)op->ip[3] : S, D = (int)op->ip[2];
            t->ip[21] = T; t->ip[23] = 1; t->ip[12] = 0; t->ip[13] = 0;
            oi->impl = "hvx_sdpa_kv";
            oi->macs = 2.0 * op->ip[0] * op->ip[1] * T * op->ip[2];
            if (f16hmx() && !getenv("HTP_SDPA_KV_HVX") && T <= 1024 && D <= 128) {
                /* the pipelined HMX attention (dsp mbh_attn16, Sk = ip[14]) over query chunks of <= 1024 rows; ip[16] keeps
                 * the batched / cross-group variants (attn16b, htp_tf pass_attf) off; scale as a binary16 (bounded) */
                t->ip[12] = 1; t->ip[23] = 0; t->ip[16] = 1; t->ip[14] = T;
                t->ip[3] = D; t->ip[4] = S * D; t->ip[5] = D; t->ip[6] = T * D; t->ip[7] = D; t->ip[8] = T * D; t->ip[9] = D; t->ip[10] = S * D;
                _Float16 hs = (_Float16)(1.0f / sqrtf((float)D));
                uint16_t hb; memcpy(&hb, &hs, 2); t->ip[11] = hb;
                oi->impl = "hmx16_attn_kv";
            }
        }
        return;
    }
}

/* packed weights [nt][kt][1024]: (k, n) of a 32 x 32 tile at (k/4)*128 + n*4 + k%4; perm (or NULL): packed column k
 * holds weight column perm[k] */
static void pack_w(const int8_t *w, uint8_t *W, int N, int K, int kt, int nt, const int *perm)
{
    for (int ct = 0; ct < nt; ct++)
        for (int kk = 0; kk < kt; kk++) {
            uint8_t *tile = W + ((size_t)ct * kt + kk) * 1024;
            for (int n = 0; n < 32; n++) {
                const int nn = ct * 32 + n;
                if (nn >= N) continue;
                const int8_t *row = w + (size_t)nn * K;
                for (int k = 0; k < 32; k++) {
                    const int kx = kk * 32 + k;
                    if (kx < K) tile[(k / 4) * 128 + n * 4 + (k & 3)] = (uint8_t)row[perm ? perm[kx] : kx];
                }
            }
        }
}

/* fused NCHW im2col: repack the linear's weights and a copy of col_inv in (kh, kw, ic) column order
 * (reference column (ic, kh, kw)); returns the arena offset of the permuted col_inv */
uint32_t htp_kern_linear_perm(htp_graph *G, int idx, const float *ci, int IC, int KH, int KW)
{
    k3_op *op = &G->g.ops[idx];
    mbh_op *t = &G->tab[idx];
    const int K = t->K, N = t->N;
    int *perm = malloc(sizeof(int) * K);
    for (int kh = 0; kh < KH; kh++)
        for (int kw = 0; kw < KW; kw++)
            for (int ic = 0; ic < IC; ic++) perm[(kh * KW + kw) * IC + ic] = (ic * KH + kh) * KW + kw;
    uint8_t *W = G->arena + t->w;
    memset(W, 0, (size_t)t->nt * t->kt * 1024);
    pack_w(op->wp[0], W, N, K, t->kt, t->nt, perm);
    const uint32_t co = (t->cs + (uint32_t)t->nt * 32 * 8 + 127) & ~127u;
    float *cp = (float *)(G->arena + co);
    for (int k = 0; k < K; k++) cp[k] = ci[perm[k]];
    free(perm);
    return co;
}

/* bytes of a glue op's own packed data (the start of any extra region reserved after it, rounded to 4096) */
size_t htp_kern_glue_bytes(htp_graph *G, int idx)
{
    size_t b = 0;
    if (!glue_ok(G, &G->g.ops[idx], &b)) return 0;
    return (b + 4095) & ~(size_t)4095;
}

size_t htp_kern_size(htp_graph *G, int idx)
{
    k3_graph *g = &G->g;
    k3_op *op = &g->ops[idx];
    int N;
    if (op->kind == K_Q8) return htp_q8_size(G, idx);
    if (op->kind == K_FD) return htp_fd_size(G, idx);               /* FastDepth NHWC variant (htp_fd.c) */               /* opt-in static W8A8 kinds (htp_q8.c) */
    if (linear_ok(g, op, &N)) {
        const size_t K = (size_t)P(1), kt = (K + 31) / 32, nt = (((size_t)N + 31) / 32 + 1) & ~(size_t)1;
        return nt * kt * 1024 + nt * 1024 + nt * 32 * 8 + 4096 + K * 4 + 512;   /* + a permuted col_inv (fused im2col) */
    }
    if (quant_ok(g, op)) return 64;
    if (lin16_ok(g, op)) return lin16_size(op);
    if (conv16_ok(g, op)) return conv16_size(op);
    if (dwc_ok(g, op)) return dwc_size(op);
    if (msda_ok(g, op)) return 4096;                       /* vq-lang-gd */
    if (wattn_ok(g, op)) return wattn_size(op);
    if (mpc_ok(g, op) || ups_ok(g, op)) return 4096;
    size_t b;
    if (glue_ok(G, op, &b)) {
        if (op->kind == K_BMM_STRIDED && f16hmx())             /* mask tiles of a fused attention (htp_rt.c) */
            b += (size_t)((P(2) + 63) & ~63) * ((P(3) + 63) & ~63) * 2 + 4096;
        if (op->kind == K_MATMUL && f16hmx())                  /* 2-tap table of a fused resize (src/htp_fuse16.c) */
            b += (size_t)P(2) * 16 + 256;
        if (op->kind == K_MATMUL && f16hmx() && G->g.t[op->in[1]].kind == TK_CONST && !getenv("HTP_NOMMW")) {
            const size_t kt = ((size_t)P(1) + 63) / 64 * 2, nt = ((size_t)P(2) + 63) / 64 * 2;  /* LIN16 tiles (htp_fuse16.c) */
            b = ((b + 4095) & ~(size_t)4095) + nt * kt * 2048 + nt * 256 + 4096;
        }
        if (op->kind == K_CONV_T2D && f16hmx() && !getenv("HTP_NOCONVT16")) {   /* conv16 weight tiles (htp_fuse16.c) */
            const size_t K = (size_t)P(1) + 1, kt = (K + 63) / 64 * 2, oct = ((size_t)P(4) * P(7) * P(8) + 31) / 32;
            b = ((b + 4095) & ~(size_t)4095) + oct * kt * 2048 + 4096;
        }
        if (op->kind == K_CONV2D && f16hmx() && !getenv("HTP_NOPATCH")) {   /* HMX weight tiles of a patch embedding (htp_fuse16.c) */
            const size_t K = (size_t)P(1) * P(7) * P(8), kt = (K + 63) / 64 * 2, nt = ((size_t)P(4) + 63) / 64 * 2;
            b = ((b + 4095) & ~(size_t)4095) + nt * kt * 2048 + nt * 256 + 4096;
        }
        return b;
    }
    return 0;
}

int htp_kern_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t doff)
{
    k3_graph *g = &G->g;
    k3_op *op = &g->ops[idx];
    mbh_op *t = &G->tab[idx];
    memset(t, 0, sizeof *t);
    htp_opinfo *oi = &G->oi[idx];
    int N;
    if (op->kind == K_Q8) return htp_q8_prepare(G, idx, dst, doff);
    if (op->kind == K_FD) return htp_fd_prepare(G, idx, dst, doff);
    if (linear_ok(g, op, &N)) {
        const int M = (int)P(0), K = (int)P(1), kt = (K + 31) / 32, nt = ((N + 31) / 32 + 1) & ~1;
        t->kind = MBH_LINEAR;
        t->M = M; t->K = K; t->N = N; t->kt = kt; t->nt = nt;
        t->flags = MBH_F_OUT16;
        if (op->wp[1]) t->flags |= MBH_F_BIAS;
        if (op->kind == K_LINEAR_DQ_ADD_S8) { t->flags |= MBH_F_ADD | MBH_F_ADD16; t->in2 = htp_off(G, op->in[2]); }
        if (op->kind == K_LINEAR3_DQ_S8) {
            t->nout = op->nout;
            t->n0 = (int)P(2); t->n1 = (int)P(3); t->n2 = op->nout > 2 ? (int)P(4) : 0;
        } else {
            t->nout = 1;
            t->n0 = N;
        }
        t->in0 = htp_off(G, op->in[0]);
        t->in1 = htp_off(G, op->in[1]);
        t->out0 = htp_off(G, op->out[0]);
        if (op->nout > 1) t->out1 = htp_off(G, op->out[1]);
        if (op->nout > 2) t->out2 = htp_off(G, op->out[2]);
        const int8_t *w = op->wp[0];
        pack_w(w, dst, N, K, kt, nt, NULL);
        t->w = doff;
        size_t o = (size_t)nt * kt * 1024;
        /* bias banks [nt][4][64 words]: {exponent 24 - 8j << 10} x 32, {-128 colsum} x 32 */
        int32_t *B = (int32_t *)(dst + o);
        for (int ct = 0; ct < nt; ct++)
            for (int j = 0; j < 4; j++) {
                int32_t *bk = B + ((size_t)ct * 4 + j) * 64;
                for (int n = 0; n < 32; n++) {
                    const int nn = ct * 32 + n;
                    int32_t cs = 0;
                    if (nn < N)
                        for (int k = 0; k < K; k++) cs += w[(size_t)nn * K + k];
                    bk[n] = (24 - 8 * j) << 10;
                    bk[32 + n] = -128 * cs;
                }
            }
        t->bank = doff + (uint32_t)o;
        o += (size_t)nt * 1024;
        float *cs = (float *)(dst + o);
        for (int n = 0; n < N; n++) {
            cs[n] = wget(op, 2, n);
            cs[(size_t)nt * 32 + n] = op->wp[1] ? wget(op, 1, n) : 0.0f;
        }
        t->cs = doff + (uint32_t)o;
        oi->impl = "hmx_i32";
        oi->macs = (double)M * N * K;
        oi->bytes = (double)M * K + (double)N * K + (double)M * N * 2;
        return 1;
    }
    if (quant_ok(g, op)) {
        t->kind = MBH_QUANT;
        t->M = (int)P(0);
        t->K = (int)P(1);
        t->flags = dt(g, op->in[0]) == DT_F16 ? MBH_F_IN16 : 0;
        t->in0 = htp_off(G, op->in[0]);
        t->in1 = htp_off(G, op->in[1]);
        t->out0 = htp_off(G, op->out[0]);
        t->out1 = htp_off(G, op->out[1]);
        oi->impl = "hvx_q8";
        oi->bytes = (double)P(0) * P(1) * (k3_esz(dt(g, op->in[0])) + 1);
        return 1;
    }
    if (lin16_ok(g, op)) {
        lin16_prepare(G, idx, dst, doff);
        return 1;
    }
    if (conv16_ok(g, op)) {
        conv16_prepare(G, idx, dst, doff);
        return 1;
    }
    if (dwc_ok(g, op)) {
        dwc_prepare(G, idx, dst, doff);
        return 1;
    }
    if (wattn_ok(g, op)) {                                 /* vq-lang-gd: dsp/mbhtp_wattn.c */
        wattn_prepare(G, idx, dst, doff);
        return 1;
    }
    if (msda_ok(g, op)) {                                  /* vq-lang-gd: dsp/mbhtp_msda.c */
        t->kind = MBH_MSDA;
        t->flags = MBH_F_IN16 | MBH_F_OUT16;
        t->in0 = htp_off(G, op->in[0]); t->in1 = htp_off(G, op->in[1]); t->in2 = htp_off(G, op->in[2]);
        if (op->nin > 3) t->w = htp_off(G, op->in[3]);
        t->out0 = htp_off(G, op->out[0]);
        for (int i = 0; i < 16; i++) t->ip[i] = (int32_t)op->ip[i];
        t->ip[16] = getenv("HTP_MSDA_VX") && atoi(getenv("HTP_MSDA_VX")) ? 0 : 1;   /* 1: table path (faster: 14.7 vs 20.9 ms) */
        t->ip[17] = getenv("HTP_MSDA_DBG") ? atoi(getenv("HTP_MSDA_DBG")) : 0;     /* timing experiments only */
        oi->impl = "hvx_msda";
        oi->macs = (double)op->ip[1] * op->ip[2] * 16 * 4 * op->ip[3];
        oi->bytes = (double)op->ip[0] * op->ip[2] * op->ip[3] * 2 * 2 + (double)op->ip[1] * op->ip[2] * (64 + 32 + 64);
        return 1;
    }
    if (mpc_ok(g, op)) {
        mpc_prepare(G, idx);
        return 1;
    }
    if (ups_ok(g, op)) {
        ups_prepare(G, idx);
        return 1;
    }
    size_t b;
    if (glue_ok(G, op, &b)) {
        glue_prepare(G, idx, dst, doff);
        return 1;
    }
    return 0;
}
