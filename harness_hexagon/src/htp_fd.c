/* FastDepth NHWC binary16 plan variant (opt-in, htp-qnn252-fd): host side. See htp_fd.h.
 *
 * K_FD reference (CPU): y[oy][ox][c] = RN16(act(b[c] + sum_{kh, kw} x[iy / u][ix / u][c] w[c][kh][kw])), fp32 sums in
 * (kh, kw) order, iy = oy S - P + kh, ix = ox S - P + kw over the upsampled input (zero outside).
 * DSP packing: weights [ncv][K*K][64] binary16 (ncv = ceil(C / 64), zero lanes past C), bias [ncv][64] after them. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp_fd.h"

#define P(i) (op->ip[i])
#define EPI_RELU6 56                       /* dsp/mbhtp_f16.c act16 */

static int fd_ok(htp_graph *G, k3_op *op)
{
    k3_graph *g = &G->g;
    if (op->kind != K_FD || P(18) != 1 || P(0) != 1 || P(1) != P(4) || P(15) != P(1)) return 0;
    if (g->t[op->in[0]].dtype != DT_F16 || g->t[op->out[0]].dtype != DT_F16) return 0;
    if (!op->wp[0] || !op->wp[1] || !((P(K3_IP_WF16) >> 0) & 1) || !((P(K3_IP_WF16) >> 1) & 1)) return 0;
    if (P(7) != P(8) || (P(7) != 3 && P(7) != 5) || P(9) != P(10) || (P(9) != 1 && P(9) != 2) || P(11) != P(12)) return 0;
    if ((P(16) != 1 && P(16) != 2) || (P(16) == 2 && P(9) != 1)) return 0;
    if (getenv("HTP_FD_CPU")) return 0;
    return 1;
}
/* tile-layout output buffer of the fused pointwise (htp_fd_tiles): [ceil32(M)][nt * 32] binary16 in HMX tile order, after
 * the depthwise weights in the op's own arena region (encoder depthwise only; 0 = none) */
static size_t fd_tile_bytes(htp_graph *G, k3_op *op)
{
    k3_graph *g = &G->g;
    if (P(16) != 1 || getenv("HTP_FD_NOTILE")) return 0;
    const int64_t M = P(5) * P(6);
    int j = -1, nr = 0;
    for (int q = 0; q < g->n_ops; q++)
        for (int x = 0; x < g->ops[q].nin; x++) if (g->ops[q].in[x] == op->out[0]) { nr++; j = q; }
    if (nr != 1 || !g->ops[j].nout) return 0;
    const int64_t N = g->t[g->ops[j].out[0]].nelem / M;
    if (N <= 0 || N * M != g->t[g->ops[j].out[0]].nelem) return 0;
    const int64_t nt = (((N + 31) / 32) + 1) & ~1;
    return (size_t)((M + 31) & ~31) * (size_t)nt * 64 + 2048;      /* (the layout uses ceil(N / 32) <= nt column tiles) */
}
/* opt-in HMX depthwise (u = 2, HTP_FD_HMXDW): per 32-channel tile and tap (py, px, a, b) a diagonal fp16 weight tile
 * (element (k, n) at half (k % 32 / 2) 64 + (n % 32) 2 + k % 2, k = n = channel), then a bias bank per 32 channels
 * (word c = {1.0, b_c}); the merged weights are the HVX kernel's (same binary16 values) */
static size_t fd_hdw_bytes(k3_op *op)
{
    if (P(16) != 2) return 0;
    const size_t nct = (size_t)(P(1) + 63) / 64 * 2;
    return nct * 36 * 2048 + nct * 256 + 4096;
}
size_t htp_fd_size(htp_graph *G, int idx)
{
    k3_op *op = &G->g.ops[idx];
    if (!fd_ok(G, op)) return 0;
    const size_t ncv = (size_t)(P(1) + 63) / 64, KK = (size_t)(P(7) * P(8)), nwv = P(16) == 2 ? 36 : KK;
    return ncv * (nwv + 1) * 128 + 4096 + fd_tile_bytes(G, op) + fd_hdw_bytes(op);
}
int htp_fd_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t doff)
{
    k3_graph *g = &G->g;
    k3_op *op = &g->ops[idx];
    mbh_op *t = &G->tab[idx];
    if (!fd_ok(G, op)) return 0;
    const int C = (int)P(1), u = (int)P(16), K = (int)P(7), KK = K * K, ncv = (C + 63) / 64;
    t->kind = MBH_FDW;
    t->flags = MBH_F_IN16 | MBH_F_OUT16;
    t->ip[0] = C; t->ip[1] = (int)P(2) / u; t->ip[2] = (int)P(3) / u; t->ip[3] = (int)P(5); t->ip[4] = (int)P(6);
    t->ip[5] = K; t->ip[6] = (int)P(9); t->ip[7] = (int)P(11); t->ip[8] = u; t->ip[9] = (int)P(17);
    t->ip[10] = getenv("HTP_FD_DBG") ? atoi(getenv("HTP_FD_DBG")) : 0;   /* debug: 1 no compute, 2 no output DMA */
    t->in0 = htp_off(G, op->in[0]);
    t->out0 = htp_off(G, op->out[0]);
    const uint16_t *w = op->wp[0], *b = op->wp[1];
    const int nwv = u == 2 ? 36 : KK;
    uint16_t *W = (uint16_t *)dst;
    memset(dst, 0, (size_t)ncv * (nwv + 1) * 128);
    /* u = 2 (K 5, P 2): merged taps per output parity p: input offset -1 <- {0, 1} / {0}, 0 <- {2, 3} / {1, 2},
     * +1 <- {4} / {3, 4} (p = 0 / 1); weight set [py][px][a][b] = sum of w[kh][kw] over the groups, fp32, one rounding */
    static const int g0[2][3] = {{0, 2, 4}, {0, 1, 3}}, g1[2][3] = {{1, 3, 4}, {0, 2, 4}};      /* group a = taps g0..g1 */
    for (int c = 0; c < C; c++) {
        if (u == 2) {
            for (int py = 0; py < 2; py++)
                for (int px = 0; px < 2; px++)
                    for (int a = 0; a < 3; a++)
                        for (int bb = 0; bb < 3; bb++) {
                            float s = 0.0f;
                            for (int kh = g0[py][a]; kh <= g1[py][a]; kh++)
                                for (int kw = g0[px][bb]; kw <= g1[px][bb]; kw++) {
                                    _Float16 h;
                                    memcpy(&h, &w[(size_t)c * KK + kh * 5 + kw], 2);
                                    s += (float)h;
                                }
                            _Float16 hs = (_Float16)s;
                            memcpy(&W[((size_t)(c / 64) * 36 + (py * 2 + px) * 9 + a * 3 + bb) * 64 + c % 64], &hs, 2);
                        }
        } else
            for (int k = 0; k < KK; k++) W[((size_t)(c / 64) * KK + k) * 64 + c % 64] = w[(size_t)c * KK + k];
        W[(size_t)ncv * nwv * 64 + c] = b[c];
    }
    t->ip[11] = getenv("HTP_FD_ACC") && atoi(getenv("HTP_FD_ACC")) ? 0 : 1;   /* 1: separate vmpy / vadd (faster than vmpyacc: 249 vs 305 us on dec5) */
    t->w = doff;
    t->bank = doff + (uint32_t)((size_t)ncv * nwv * 128);
    if (u == 2) {                                         /* diag tiles + banks for the opt-in HMX depthwise */
        const uint32_t dof = (doff + (uint32_t)((size_t)ncv * (nwv + 1) * 128) + 4096 + 2047) & ~2047u;
        const int nct = ncv * 2;
        uint16_t *D = (uint16_t *)(dst + (dof - doff));
        memset(D, 0, (size_t)nct * 36 * 2048 + (size_t)nct * 256);
        for (int c = 0; c < C; c++) {
            const int ct = c / 32, cc = c % 32;
            for (int tp = 0; tp < 36; tp++)
                D[((size_t)ct * 36 + tp) * 1024 + (cc / 2) * 64 + cc * 2 + (cc & 1)] = W[((size_t)(c / 64) * 36 + tp) * 64 + c % 64];
            uint16_t *B = D + (size_t)nct * 36 * 1024 + (size_t)ct * 128;
            B[2 * cc] = 0x3c00;
            B[2 * cc + 1] = b[c];
        }
        t->out2 = dof;
        t->cs = dof + (uint32_t)nct * 36 * 2048;
    }
    t->nout = fd_tile_bytes(G, op) ? (int32_t)((doff + (uint32_t)((size_t)ncv * (nwv + 1) * 128) + 4096 + 2047) & ~2047u) : 0;
    G->oi[idx].impl = u == 2 ? "hvx_fd_dw+up" : "hvx_fd_dw";
    G->oi[idx].macs = (double)C * KK * P(5) * P(6);
    G->oi[idx].bytes = (double)htp_tbytes(G, op->in[0]) + (double)htp_tbytes(G, op->out[0]);
    return 1;
}
void htp_fd_ref(htp_graph *G, int idx)
{
    k3_graph *g = &G->g;
    k3_op *op = &g->ops[idx];
    const int C = (int)P(1), IH = (int)P(2), IW = (int)P(3), OH = (int)P(5), OW = (int)P(6), K = (int)P(7), S = (int)P(9),
              PD = (int)P(11), u = (int)P(16), act = (int)P(17), IWl = IW / u;
    const _Float16 *x = g->t[op->in[0]].data, *w = op->wp[0], *b = op->wp[1];
    _Float16 *y = g->t[op->out[0]].data;
    float *acc = malloc(sizeof(float) * C);
    for (int oy = 0; oy < OH; oy++)
        for (int ox = 0; ox < OW; ox++) {
            for (int c = 0; c < C; c++) acc[c] = (float)b[c];
            for (int kh = 0; kh < K; kh++) {
                const int iy = oy * S - PD + kh;
                if (iy < 0 || iy >= IH) continue;
                for (int kw = 0; kw < K; kw++) {
                    const int ix = ox * S - PD + kw;
                    if (ix < 0 || ix >= IW) continue;
                    const _Float16 *xp = x + ((size_t)(iy / u) * IWl + ix / u) * C;
                    for (int c = 0; c < C; c++) acc[c] += (float)xp[c] * (float)w[(size_t)c * K * K + kh * K + kw];
                }
            }
            _Float16 *yp = y + ((size_t)oy * OW + ox) * C;
            for (int c = 0; c < C; c++) {
                float v = acc[c];
                if (act >= 1 && !(v > 0.0f)) v = 0.0f;
                if (act == 2 && v > 6.0f) v = 6.0f;
                yp[c] = (_Float16)v;
            }
        }
    free(acc);
}

/* relu6 = ewise1 opc 15 (p0 0, p1 6) reading only an fp16 HMX linear's output (no act / addend yet): the linear's
 * epilogue applies min(max(y, 0), 6) to its rounded output (same value as the unfused op), the ewise1 is skipped */
int htp_fd_fuse(htp_graph *G)
{
    k3_graph *g = &G->g;
    if (getenv("HTP_NOFUSE") || getenv("HTP_NOEPI") || getenv("HTP_FD_NORELU6")) return 0;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || t->ip[16] || (t->flags & MBH_F_ADD)) continue;
        const int T = g->ops[i].out[0];
        int ok = 1, nr = 0, j = -1;
        for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != T;
        for (int a = 0; a < g->n_tensors && ok; a++) if (g->t[a].kind == TK_ALIAS && g->t[a].a == T) ok = 0;
        for (int q = 0; q < g->n_ops && ok; q++)
            for (int x = 0; x < g->ops[q].nin; x++) if (g->ops[q].in[x] == T) { nr++; j = q; }
        if (!ok) continue;
        if (t->N == 1 && t->K == 32 && !getenv("HTP_FD_NOHEAD")) {     /* the head: HVX dot kind MBH_FDH */
            const k3_op *op = &g->ops[i];
            uint16_t *wd = (uint16_t *)(G->arena + t->w);
            const uint16_t *w = op->wp[0], *b = op->wp[1];
            memset(wd, 0, 256);
            for (int c = 0; c < 32; c++) wd[c] = wd[32 + c] = w[c];
            wd[64] = b ? b[0] : 0;
            const uint32_t in0 = t->in0, out0 = t->out0, wo = t->w;
            const int M = t->M;
            memset(t, 0, sizeof *t);
            t->kind = MBH_FDH; t->flags = MBH_F_IN16 | MBH_F_OUT16; t->ip[0] = M; t->ip[1] = 32;
            t->in0 = in0; t->out0 = out0; t->w = wo;
            G->oi[i].impl = "hvx_fd_head";
            continue;
        }
        if (nr != 1 || j <= i) continue;
        k3_op *e = &g->ops[j];
        if (e->kind != K_EWISE1 || e->ip[0] != 15 || e->fp[0] != 0.0 || e->fp[1] != 6.0 || G->oi[j].npu) continue;
        if (g->t[e->out[0]].dtype != DT_F16 || g->t[e->out[0]].nelem != (int64_t)t->M * t->N) continue;
        t->ip[16] = EPI_RELU6;
        t->out0 = htp_off(G, e->out[0]);
        memset(&G->tab[j], 0, sizeof(mbh_op));
        G->oi[j].npu = 2;
        G->oi[j].impl = "fused";
        G->oi[i].impl = "hmx16_lin+relu6";
        n++;
    }
    /* stem (MBH_FDSTEM): cast f32 -> f16 of the graph input -> im2col (NCHW, IC 3, 3x3 / s2 / p1) -> fp16 HMX linear
     * (K 27, N <= 32, act relu6 / relu / none) as one kernel reading the fp32 input */
    int nst = 0;
    for (int i = 0; i < g->n_ops && !getenv("HTP_FD_NOSTEM"); i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || t->K != 27 || t->N > 32 || (t->flags & ~(MBH_F_OUT16 | MBH_F_IN16))) continue;
        if (t->ip[16] != 0 && t->ip[16] != 6 && t->ip[16] != EPI_RELU6) continue;
        const int col = g->ops[i].in[0];
        int m = -1, cst = -1, ok = 1;
        for (int q = 0; q < i; q++) if (g->ops[q].nout && g->ops[q].out[0] == col) m = q;
        if (m < 0 || g->ops[m].kind != K_IM2COL || G->oi[m].npu != 1) continue;
        const int64_t *ip = g->ops[m].ip;
        if (ip[13] != 0 || ip[0] != 3 || ip[5] != 3 || ip[6] != 3 || ip[7] != 2 || ip[8] != 2 || ip[9] != 1 || ip[10] != 1 || ip[11] != 1 ||
            ip[12] != 1 || (ip[1] & 1) || (ip[2] & 31) || ip[2] > 256 || ip[3] * 2 != ip[1] || ip[4] * 2 != ip[2])
            continue;
        const int xh = g->ops[m].in[0];
        for (int q = 0; q < m; q++) if (g->ops[q].nout && g->ops[q].out[0] == xh) cst = q;
        if (cst < 0 || g->ops[cst].kind != K_CAST || G->oi[cst].npu != 1 || g->t[g->ops[cst].in[0]].dtype != DT_F32) continue;
        for (int q = 0; q < g->n_ops && ok; q++) {          /* the f16 copy and the columns have no other reader */
            if (q == m || q == i) continue;
            for (int x = 0; x < g->ops[q].nin; x++) ok &= g->ops[q].in[x] != xh && g->ops[q].in[x] != col;
        }
        for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != xh && g->outputs[o] != col;
        if (!ok) continue;
        const int act = t->ip[16];
        const uint32_t w = t->w, bk = t->bank, out0 = t->out0;
        memset(t, 0, sizeof *t);
        t->kind = MBH_FDSTEM; t->flags = MBH_F_OUT16; t->ip[0] = (int)ip[1]; t->ip[1] = (int)ip[2]; t->ip[2] = act;
        t->in0 = htp_off(G, g->ops[cst].in[0]); t->w = w; t->bank = bk; t->out0 = out0;
        t->n0 = getenv("HTP_FD_STEMR") ? atoi(getenv("HTP_FD_STEMR")) : 16;  /* pipelined stem: output rows per band (0: serial) */
        t->ip[3] = getenv("HTP_FD_STEMTR") ? atoi(getenv("HTP_FD_STEMTR")) : 0;                       /* debug: stem per-step trace (an FDX row) */
        memset(&G->tab[m], 0, sizeof(mbh_op)); G->oi[m].npu = 2; G->oi[m].impl = "fused";
        memset(&G->tab[cst], 0, sizeof(mbh_op)); G->oi[cst].npu = 2; G->oi[cst].impl = "fused";
        G->oi[i].impl = "hmx_fd_stem";
        nst++;
    }
    if (getenv("HTP_VERBOSE")) printf("HTP_FD_FUSE %s stem=%d\n", G->tag, nst);
    /* depthwise -> pointwise in VTCM (MBH_FDWP): a K_FD whose output is read only by one fp16 HMX linear (1x1 conv, act
     * relu / relu6 / none, optional residual addend that exists before the depthwise runs), + the head (MBH_FDH) when
     * it is the only reader of that linear's output */
    int nf = 0, nh = 0;
    for (int i = 0; i < g->n_ops && !getenv("HTP_FD_NOFUSE"); i++) {
        mbh_op *d = &G->tab[i];
        if (G->oi[i].npu != 1 || d->kind != MBH_FDW) continue;
        const int T = g->ops[i].out[0];
        int ok = 1, nr = 0, j = -1;
        for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != T;
        for (int q = 0; q < g->n_ops && ok; q++)
            for (int x = 0; x < g->ops[q].nin; x++) if (g->ops[q].in[x] == T) { nr++; j = q; }
        if (!ok || nr != 1 || j <= i || G->oi[j].npu != 1) continue;
        mbh_op *t = &G->tab[j];
        const int C = d->ip[0], Cp = (C + 63) / 64 * 64, act = t->ip[16];
        if (t->kind != MBH_LIN16 || t->in0 != d->out0 || t->K != C || t->kt * 32 != Cp || (t->nt & 1) || t->N > t->nt * 32) continue;
        if ((act != 0 && act != 6 && act != EPI_RELU6) || (t->flags & ~(MBH_F_OUT16 | MBH_F_IN16 | MBH_F_ADD | MBH_F_ADD16))) continue;
        if ((size_t)t->nt * t->kt * 2048 > (2u << 20)) continue;
        if (t->flags & MBH_F_ADD) {                       /* the addend's producer must run before the depthwise */
            int prod = -1;
            for (int q = 0; q < g->n_ops; q++)
                for (int y = 0; y < g->ops[q].nout; y++)
                    if (g->t[g->ops[q].out[y]].kind == TK_BUF && htp_off(G, g->ops[q].out[y]) == t->in2) prod = q;
            if (prod < 0 || prod >= i) continue;
        }
        mbh_op f = *t;
        f.kind = MBH_FDWP;
        f.nout = d->nout;                                 /* tile-layout output buffer (or 0) */
        if (d->ip[8] == 2) { f.out2 = d->out2; f.cs = d->cs; }   /* opt-in HMX depthwise data (u = 2) */
        f.in0 = d->in0;
        for (int q = 0; q < 12; q++) f.ip[q] = d->ip[q];
        f.ip[12] = (int32_t)d->w; f.ip[13] = (int32_t)d->bank; f.ip[14] = 0; f.ip[15] = 0;
        /* head: the only NPU reader of the linear's (fused) output is an MBH_FDH */
        int k = -1, nk = 0;
        for (int q = j + 1; q < g->n_ops; q++) {
            const mbh_op *c = &G->tab[q];
            if (G->oi[q].npu != 1) { for (int x = 0; x < g->ops[q].nin; x++) if (htp_off(G, g->ops[q].in[x]) == f.out0) nk += 2; continue; }
            if (c->in0 == f.out0 || c->in1 == f.out0 || c->in2 == f.out0) { nk++; k = q; }
        }
        int ko = 1;
        for (int o = 0; o < g->n_out; o++) ko &= htp_off(G, g->outputs[o]) != f.out0;
        if (ko && nk == 1 && G->tab[k].kind == MBH_FDH && act == 6 && f.N == 32 && f.nt == 2 && !(f.flags & MBH_F_ADD) && !getenv("HTP_FD_NOHEADF")) {
            f.ip[14] = 1; f.ip[15] = (int32_t)G->tab[k].w; f.out0 = G->tab[k].out0;
            memset(&G->tab[k], 0, sizeof(mbh_op)); G->oi[k].npu = 2; G->oi[k].impl = "fused";
            nh++;
        }
        *d = f;
        memset(t, 0, sizeof *t);
        G->oi[j].npu = 2; G->oi[j].impl = "fused";
        G->oi[i].impl = f.ip[14] ? "hvx_dw+hmx_pw+head" : "hvx_dw+hmx_pw";
        G->oi[i].macs += (double)f.M * f.N * f.K;
        nf++;
    }
    /* skip projection into a fused depthwise -> pointwise (decoder): an fp16 HMX linear (no act, no bias needed) whose
     * addend is the fused op's output, that output read by nothing else: y = act(pw) + skip_in x Ws in the epilogue */
    int nsk = 0;
    for (int i = 0; i < g->n_ops && !getenv("HTP_FD_NOSKIP"); i++) {
        mbh_op *f = &G->tab[i];
        if (G->oi[i].npu != 1 || f->kind != MBH_FDWP || f->ip[14] || f->ip[17] || (f->flags & MBH_F_ADD)) continue;
        int L = -1, nrd = 0, ok = 1;
        for (int o = 0; o < g->n_out; o++) ok &= htp_off(G, g->outputs[o]) != f->out0;
        for (int q = i + 1; q < g->n_ops && ok; q++) {
            const mbh_op *c = &G->tab[q];
            if (G->oi[q].npu != 1) continue;
            if (c->in0 == f->out0 || c->in1 == f->out0 || c->in2 == f->out0) { nrd++; L = q; }
        }
        if (!ok || nrd != 1) continue;
        mbh_op *l = &G->tab[L];
        if (l->kind != MBH_LIN16 || !(l->flags & MBH_F_ADD) || l->in2 != f->out0 || l->ip[16] || l->nt != f->nt || l->N != f->N ||
            (l->kt & 1) || l->kt > 8 || (l->flags & ~(MBH_F_OUT16 | MBH_F_IN16 | MBH_F_ADD | MBH_F_ADD16)))
            continue;
        int prod = -1;                                     /* the skip input exists before the fused op runs */
        for (int q = 0; q < g->n_ops; q++)
            for (int y = 0; y < g->ops[q].nout; y++)
                if (g->t[g->ops[q].out[y]].kind == TK_BUF && htp_off(G, g->ops[q].out[y]) == l->in0) prod = q;
        if (prod < 0 || prod >= i) continue;
        f->ip[17] = 1; f->ip[18] = l->K; f->ip[19] = l->kt; f->ip[20] = (int32_t)l->w; f->ip[21] = (int32_t)l->bank;
        f->in1 = l->in0;
        f->out0 = l->out0;
        memset(l, 0, sizeof *l);
        G->oi[L].npu = 2; G->oi[L].impl = "fused";
        G->oi[i].impl = "hvx_dw+hmx_pw+skip";
        nsk++;
    }
    /* expand into a fused depthwise -> pointwise (MBH_FDWP, not upsampled): the fp16 HMX linear producing the depthwise
     * input (act relu6 / relu / none, no addend), that input read by nothing else and fitting VTCM whole */
    int nex = 0;
    for (int i = 0; i < g->n_ops && !getenv("HTP_FD_NOEXP"); i++) {
        mbh_op *f = &G->tab[i];
        if (G->oi[i].npu != 1 || f->kind != MBH_FDWP || f->ip[8] != 1 || f->ip[23]) continue;
        const int C = f->ip[0], Cp = (C + 63) / 64 * 64, IH = f->ip[1], IW = f->ip[2], PD = f->ip[7];
        int e = -1;
        for (int q = 0; q < i; q++) if (G->oi[q].npu == 1 && G->tab[q].kind == MBH_LIN16 && G->tab[q].out0 == f->in0) e = q;
        if (e < 0) continue;
        mbh_op *l = &G->tab[e];
        const int act = l->ip[16];
        if ((act != 0 && act != 6 && act != EPI_RELU6) || (l->flags & ~(MBH_F_OUT16 | MBH_F_IN16)) || l->nt * 32 != Cp || l->N != C ||
            (l->kt & 1) || l->kt > 8 || l->M != IH * IW)
            continue;
        const size_t vt = (size_t)IH * (IW + 2 * PD) * Cp * 2 + (size_t)l->M * l->K * 2;
        if (vt > (size_t)(getenv("HTP_FD_EXPMB") ? atof(getenv("HTP_FD_EXPMB")) * 1048576 : 5.0 * 1048576)) continue;
        int ok = 1, nrd = 0;                               /* the depthwise is the only reader of the expand output */
        for (int o = 0; o < g->n_out; o++) ok &= htp_off(G, g->outputs[o]) != l->out0;
        for (int q = 0; q < g->n_ops && ok; q++)
            for (int x = 0; x < g->ops[q].nin; x++) if (g->t[g->ops[q].in[x]].kind == TK_BUF && htp_off(G, g->ops[q].in[x]) == l->out0) nrd++;
        if (!ok || nrd != 1) continue;
        f->out1 = l->in0; f->out2 = l->w; f->cs = l->bank;
        f->ip[22] = l->K | (l->kt << 16); f->ip[23] = act + 1;
        memset(l, 0, sizeof *l);
        G->oi[e].npu = 2; G->oi[e].impl = "fused";
        G->oi[i].impl = f->ip[17] ? "hmx_exp+hvx_dw+hmx_pw+skip" : "hmx_exp+hvx_dw+hmx_pw";
        nex++;
    }
    /* the output cast (binary16 -> binary32, exact) of a fused head into its epilogue: ip[14] = 2, out0 = the f32 tensor */
    int ncast = 0;
    for (int i = 0; i < g->n_ops && !getenv("HTP_FD_NOCASTF"); i++) {
        mbh_op *f = &G->tab[i];
        if (G->oi[i].npu != 1 || f->kind != MBH_FDWP || f->ip[14] != 1) continue;
        int c = -1, nrd = 0;
        for (int q = 0; q < g->n_ops; q++)
            for (int x = 0; x < g->ops[q].nin; x++)
                if (g->t[g->ops[q].in[x]].kind == TK_BUF && htp_off(G, g->ops[q].in[x]) == f->out0) { nrd++; c = q; }
        int ok = nrd == 1 && c > i && g->ops[c].kind == K_CAST && G->oi[c].npu == 1 && g->t[g->ops[c].out[0]].dtype == DT_F32 &&
                 g->t[g->ops[c].in[0]].dtype == DT_F16 && g->t[g->ops[c].out[0]].kind == TK_BUF;
        for (int o = 0; o < g->n_out && ok; o++) ok &= htp_off(G, g->outputs[o]) != f->out0;
        if (!ok) continue;
        f->ip[14] = 2;
        f->out0 = htp_off(G, g->ops[c].out[0]);
        memset(&G->tab[c], 0, sizeof(mbh_op)); G->oi[c].npu = 2; G->oi[c].impl = "fused";
        G->oi[i].impl = "hvx_dw+hmx_pw+head+f32";
        ncast++;
    }
    /* pipeline knobs of the fused kernels (dsp/mbhtp_fd.c fdwp_op): n0 = minimum bands | band-0 rows << 8, n1 = depthwise
     * x segment (pixels); schedule only, the arithmetic per element is unchanged */
    const char *knb = getenv("HTP_FD_NB"), *kr0 = getenv("HTP_FD_R0"), *ksg = getenv("HTP_FD_SEG");
    for (int i = 0; i < g->n_ops; i++) {
        mbh_op *f = &G->tab[i];
        if (G->oi[i].npu != 1 || f->kind != MBH_FDWP) continue;
        f->n0 = (knb ? atoi(knb) : 4) & 255;            /* defaults = the best measured schedule (r3 sweeps s1-s3) */
        f->n0 |= ((kr0 ? atoi(kr0) : 0) & 255) << 8;
        f->n1 = ksg ? atoi(ksg) : 0;
        f->n2 = ((f->ip[8] == 2 && getenv("HTP_FD_HMXDW") ? atoi(getenv("HTP_FD_HMXDW")) & 15 : 0) << 24) |
                (getenv("HTP_FD_EPU") ? atoi(getenv("HTP_FD_EPU")) & 255 : 16) | (getenv("HTP_FD_PKU") ? (atoi(getenv("HTP_FD_PKU")) & 255) << 8 : 16 << 8) |
                (getenv("HTP_FD_KTRIM") ? (atoi(getenv("HTP_FD_KTRIM")) ? 1 << 16 : 0) : 1 << 16) |
                (uint32_t)(getenv("HTP_FD_DWR") ? atoi(getenv("HTP_FD_DWR")) & 15 : 0) << 28 |
                ((getenv("HTP_FD_DF") ? atoi(getenv("HTP_FD_DF")) : 1) ? 1u << 21 : 0);   /* dataflow schedule (n2 bit 21; HTP_FD_DF=0: step loop) */
    }
    /* HMX tile layout between fused kernels (n2 bits 17-20): an encoder FDWP output read only as expand input, residual
     * addend (the reader's output tile-layout too) or skip input (reader bands on 32-pixel boundaries) is written in the
     * HMX activation tile order into the op's tile buffer; the readers DMA tiles instead of packing rows. Same values. */
    int ntile = 0;
    {
        static signed char el[4096];
        const int no = g->n_ops < 4096 ? g->n_ops : 4096;
        for (int i = 0; i < no; i++) {
            const mbh_op *P = &G->tab[i];
            el[i] = G->oi[i].npu == 1 && P->kind == MBH_FDWP && !P->ip[14] && !P->ip[17] && P->ip[8] == 1 && P->nout > 1;
            for (int o = 0; o < g->n_out && el[i]; o++) el[i] &= htp_off(G, g->outputs[o]) != P->out0;
        }
        for (int ch = 1; ch;) {
            ch = 0;
            for (int i = 0; i < no; i++) {
                if (!el[i]) continue;
                const mbh_op *P = &G->tab[i];
                const uint32_t T = P->out0;
                int ok = 1, nr = 0;
                for (int q = 0; q < no && ok; q++) {
                    if (q == i) continue;
                    if (G->oi[q].npu == 0)
                        for (int x = 0; x < g->ops[q].nin; x++) ok &= !(g->t[g->ops[q].in[x]].kind == TK_BUF && htp_off(G, g->ops[q].in[x]) == T);
                    if (G->oi[q].npu != 1) continue;
                    const mbh_op *Q = &G->tab[q];
                    if (Q->kind != MBH_FDWP) { ok &= Q->in0 != T && Q->in1 != T && Q->in2 != T; continue; }
                    if (Q->in0 == T) ok = 0;
                    ok &= ((Q->n2 >> 16) & 1) != 0;              /* readers of tile tensors read ceil(K / 32) tiles (K trim) */
                    if (Q->ip[23] && Q->out1 == T) { nr++; ok &= (Q->ip[22] & 0xffff) == P->N; }
                    if ((Q->flags & MBH_F_ADD) && Q->in2 == T) { nr++; ok &= Q->N == P->N && el[q]; }
                    if (Q->ip[17] && Q->in1 == T) {
                        const int OW = Q->ip[4], lb = OW & -OW;
                        nr++;
                        ok &= Q->ip[18] == P->N && 32 / (lb > 32 ? 32 : lb) <= 8;
                    }
                }
                if (!ok || !nr) { el[i] = 0; ch = 1; }
            }
        }
        for (int i = 0; i < no; i++) {
            if (!el[i]) continue;
            mbh_op *P = &G->tab[i];
            const uint32_t T = P->out0, Tt = (uint32_t)P->nout;
            for (int q = 0; q < no; q++) {
                mbh_op *Q = &G->tab[q];
                if (q == i || G->oi[q].npu != 1 || Q->kind != MBH_FDWP) continue;
                if (Q->ip[23] && Q->out1 == T) { Q->out1 = Tt; Q->n2 |= 1 << 18; }
                if ((Q->flags & MBH_F_ADD) && Q->in2 == T) { Q->in2 = Tt; Q->n2 |= 1 << 20; }
                if (Q->ip[17] && Q->in1 == T) { Q->in1 = Tt; Q->n2 |= 1 << 19; }
            }
            P->out0 = Tt;
            P->n2 |= 1 << 17;
            ntile++;
        }
    }
    /* cross-kernel weight prefetch (dsp/mbhtp_fd.c fdwp_op): fp[7] = index delta to the next NPU op when it is a fused
     * kernel and every op between is fused away (HTP_FD_NOWPF=1: off) */
    int nwpf = 0;
    for (int i = 0; i < g->n_ops; i++) {
        mbh_op *f = &G->tab[i];
        if (G->oi[i].npu != 1 || f->kind != MBH_FDWP) continue;
        f->fp[7] = 0.0f;
        if (getenv("HTP_FD_NOWPF") && atoi(getenv("HTP_FD_NOWPF"))) continue;
        int j = i + 1;
        while (j < g->n_ops && G->oi[j].npu == 2 && G->tab[j].kind == 0) j++;
        if (j < g->n_ops && G->oi[j].npu == 1 && G->tab[j].kind == MBH_FDWP) { f->fp[7] = (float)(j - i); nwpf++; }
    }
    {                                                  /* debug: unit timeline of FDX kernel HTP_FD_TL (fp[6]) */
        const int tk = getenv("HTP_FD_TL") ? atoi(getenv("HTP_FD_TL")) : -1;
        for (int i = 0, k = 0; i < g->n_ops; i++)
            if (G->oi[i].npu == 1 && G->tab[i].kind == MBH_FDWP) G->tab[i].fp[6] = k++ == tk ? 1.0f : 0.0f;
    }
    if (getenv("HTP_VERBOSE")) printf("HTP_FD_FUSE %s relu6=%d dwpw=%d head=%d skip=%d expand=%d tiles=%d wpf=%d\n", G->tag, n, nf, nh, nsk, nex, ntile, nwpf);
    return n;                                          /* relu6 ops left the CPU list */
}

void htp_fd_lstat(int print)
{
    int64_t st[1];
    static uint8_t buf[8 + 32 * 14 * 8] __attribute__((aligned(8)));
    if (htp_probe(25, buf, 0, buf, (int)sizeof buf, st, 1)) return;
    if (!print) return;
    int n;
    memcpy(&n, buf, 4);
    const uint64_t (*x)[14] = (const void *)(buf + 8);
    double s[12] = {0};
    for (int i = 0; i < n && i < 32; i++) {
        const double q = 19.2;
        printf("FDX %2d C %4d OH %3d nb %2d%s | tot %6.1f setup %5.1f exp %6.1f (hmx %5.1f) pro %5.1f band %6.1f hmx %6.1f join %6.1f | wk dw %6.1f ep %6.1f pk %5.1f es %6.1f\n",
               i, (int)(x[i][13] & 0xffff), (int)((x[i][13] >> 16) & 0xffff), (int)(x[i][12] & 0xffff),
               (x[i][12] >> 32 & 3) == 3 ? " P>" : (x[i][12] >> 32 & 1) ? " P " : (x[i][12] >> 33 & 1) ? "  >" : "   ", x[i][0] / q, x[i][1] / q, x[i][2] / q, x[i][3] / q,
               x[i][4] / q, x[i][5] / q, x[i][6] / q, x[i][7] / q, x[i][8] / q, x[i][9] / q, x[i][10] / q, x[i][11] / q);
        for (int k = 0; k < 12; k++) s[k] += x[i][k] / q;
    }
    if (getenv("HTP_FD_TL")) {                          /* unit timeline of one kernel (dsp fdtl_ev), FDX rows 23.. */
        const uint64_t *r = &x[23][0];
        const int ne = (int)r[0] < 9 * 14 - 1 ? (int)r[0] : 9 * 14 - 1;
        for (int i = 0; i < ne; i++)
            printf("FDTL %d th %d %.2f %.2f\n", (int)(r[1 + i] >> 56), (int)((r[1 + i] >> 52) & 15), ((r[1 + i] >> 24) & 0xffffff) / 19.2,
                   (r[1 + i] & 0xffffff) / 19.2);
    }
    printf("FDX sum n %d | tot %.1f setup %.1f exp %.1f (hmx %.1f) pro %.1f band %.1f hmx %.1f join %.1f | wk dw %.1f ep %.1f pk %.1f es %.1f\n", n,
           s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]);
}
