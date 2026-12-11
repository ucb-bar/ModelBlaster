/* (k1-vipl) static W8A8 ViPlanner kinds on k3ir (K_Q8): the plan of harness_hexagon/q8/q8_plan.py (VENTUNO CAL-W S1 build,
 * REPORT 16f; plan kind 100 is mapped to K_Q8 at load) runs unchanged on the K1, so both boards run the same int8 model.
 * Numerics: q8_model.py / harness_hexagon/src/htp_q8.c ref_* (this file's q8_ref_* are line-by-line ports of those
 * references; the K1 kernels are held byte-equal to them by --check).
 *   subkind 1 IN    : fp32 NCHW input -> padded NHWC uint8, q = (int)clamp(fl(fl(x * inv) + 0.5), 0, 255)
 *   subkind 2 CONV  : uint8 x int8 implicit GEMM, int32 acc; per output channel sh, ib from the HMX banks:
 *                     v = (acc + ib) >> sh; U8 clamp 0..255 | V16 wrap16 | ADDI / ADDV: clamp((sat16(wrap16(v) + vs) + 16) >> 5)
 *                     ip[22] stem32 K layout (one 32-wide k-tile per kernel row), ip[24] fused 3x3 s2 p1 maxpool
 *   subkind 3 POOL  : 3x3 s2 p1 max on uint8
 *   subkind 4 DCONV : decoder conv on uint8 (one plane) or u16 (lo / hi planes), fp32 epilogue (+ goal term per border
 *                     class), u16 requantize
 *   subkind 5 FC    : GEMV on u16 lo / hi planes, fp32 epilogue, u16 or fp32 out */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "mb_interp.h"

enum { Q8_IN = 1, Q8_CONV = 2, Q8_POOL = 3, Q8_DCONV = 4, Q8_FC = 5, Q8_UP = 6 };
enum { Q8CV_U8 = 0, Q8CV_V16 = 1, Q8CV_ADDI = 2, Q8CV_ADDV = 3 };
#define Q8_KV 5
#define IP(i) ((int)op->ip[i])
#define TD(id) (g->t[id].data)

static inline int32_t wtile(const int8_t *W, int kt, int k, int n)        /* HMX weight tiles [nt][kt][1024] */
{
    return W[((size_t)(n >> 5) * kt + (k >> 5)) * 1024 + ((k & 31) >> 2) * 128 + (n & 31) * 4 + (k & 3)];
}
static inline int32_t bankw(const int32_t *B, int nb, int n, int which, int word)    /* banks [nt][nb][64] */
{
    return B[((size_t)(n >> 5) * nb + which) * 64 + word * 32 + (n & 31)];
}
static inline int32_t wrap16(int32_t v) { return (int32_t)(int16_t)(uint16_t)(uint32_t)v; }
static inline int32_t sat16(int64_t v) { return v > 32767 ? 32767 : v < -32768 ? -32768 : (int32_t)v; }
static inline int32_t clampi(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline uint32_t rq16(float y, float inv)
{
    if (!(y > 0.0f)) return 0;
    float u = y * inv;
    u = u + 0.5f;
    if (u >= 65535.0f) return 65535;
    return (uint32_t)u;
}

/* ---------------------------------------------------------------- references (ports of htp_q8.c ref_*) */
static void q8_ref_in(mbpi_graph *g, const mbpi_op *op)
{
    const float *x = TD(op->in[0]);
    uint8_t *y = TD(op->out[0]);
    const int C = IP(1), H = IP(2), W = IP(3), p = IP(4), Cs = IP(5), Wp = W + 2 * p;
    const float inv = (float)op->fp[0];
    for (int c = 0; c < C; c++)
        for (int r = 0; r < H; r++)
            for (int q = 0; q < W; q++) {
                float t = x[((size_t)c * H + r) * W + q] * inv;
                t = t + 0.5f;
                t = t < 0.0f ? 0.0f : t > 255.0f ? 255.0f : t;
                y[((size_t)(r + p) * Wp + q + p) * Cs + c] = (uint8_t)(int)t;
            }
}
static void q8_ref_pool_buf(const uint8_t *X, uint8_t *Y, int IW, int C, int pin, int OH, int OW, int opad)
{
    const int IWp = IW + 2 * pin, OWp = OW + 2 * opad;
    for (int oy = 0; oy < OH; oy++)
        for (int ox = 0; ox < OW; ox++)
            for (int c = 0; c < C; c++) {
                int m = 0;
                for (int kh = 0; kh < 3; kh++)
                    for (int kw = 0; kw < 3; kw++) {
                        const int v = X[((size_t)(2 * oy - 1 + kh + pin) * IWp + 2 * ox - 1 + kw + pin) * C + c];
                        if (v > m) m = v;
                    }
                Y[((size_t)(oy + opad) * OWp + ox + opad) * C + c] = (uint8_t)m;
            }
}
/* the per-channel output stage of a conv (shared by the reference and the K1 kernels) */
static inline void q8_conv_out(const mbpi_op *op, const int32_t *acc, uint8_t *yp, const uint8_t *Sk, int oy, int ox, int n0, int n1)
{
    const int mode = IP(1), OW = IP(11), spitch = IP(18), spad = IP(19), R = IP(20), q = IP(21);
    const int32_t *Bk = (const int32_t *)((const uint8_t *)op->wp[0] + op->ip[31]);
    const int nb = mode == Q8CV_U8 ? 1 : 2;
    for (int n = n0; n < n1; n++) {
        const int32_t E = bankw(Bk, nb, n, 0, 0) >> 10, ib = bankw(Bk, nb, n, 0, 1), sh = 24 - E;
        const int32_t v = (acc[n - n0] + ib) >> sh;
        if (mode == Q8CV_U8) { yp[n] = (uint8_t)clampi(v, 0, 255); continue; }
        const int32_t vm = wrap16(v);
        if (mode == Q8CV_V16) { int16_t h = (int16_t)vm; memcpy(yp + 2 * n, &h, 2); continue; }
        int32_t vs;
        if (mode == Q8CV_ADDI) {
            const int x = Sk[((size_t)(oy + spad) * (OW + 2 * spad) + ox + spad) * spitch + n];
            vs = sat16(((int64_t)x * R + (1 << (q - 1))) >> q);
        } else {
            int16_t h;
            memcpy(&h, Sk + ((size_t)(oy + spad) * (OW + 2 * spad) + ox + spad) * spitch + 2 * n, 2);
            vs = h;
        }
        yp[n] = (uint8_t)clampi((sat16((int64_t)vm + vs) + (1 << (Q8_KV - 1))) >> Q8_KV, 0, 255);
    }
}
static void q8_ref_conv_to(mbpi_graph *g, const mbpi_op *op, uint8_t *Y, int opitch, int ocoff, int opad)
{
    const uint8_t *X = TD(op->in[0]);
    const int C = IP(4), pin = IP(5), KH = IP(6), KW = IP(7), S = IP(8), P = IP(9);
    const int IW = IP(3), OH = IP(10), OW = IP(11), N = IP(12), kt = IP(17), st32 = IP(22);
    const int IWp = IW + 2 * pin, OWp = OW + 2 * opad;
    const int8_t *Wt = op->wp[0];
    const uint8_t *Sk = op->nin > 1 && op->in[1] >= 0 ? TD(op->in[1]) : NULL;
    int32_t *acc = malloc(sizeof(int32_t) * N);
    for (int oy = 0; oy < OH; oy++)
        for (int ox = 0; ox < OW; ox++) {
            memset(acc, 0, sizeof(int32_t) * N);
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++) {
                    const uint8_t *px = X + ((size_t)(oy * S - P + kh + pin) * IWp + (ox * S - P + kw + pin)) * C;
                    const int k0 = st32 ? kh * 32 + kw * C : (kh * KW + kw) * C;
                    for (int c = 0; c < C; c++) {
                        const int a = px[c];
                        if (!a) continue;
                        for (int n = 0; n < N; n++) acc[n] += a * wtile(Wt, kt, k0 + c, n);
                    }
                }
            uint8_t *yp = Y + ((size_t)(oy + opad) * OWp + ox + opad) * opitch + ocoff;
            q8_conv_out(op, acc, yp, Sk, oy, ox, 0, N);
        }
    free(acc);
}
static void q8_ref_conv(mbpi_graph *g, const mbpi_op *op)
{
    if (op->ip[24] & 1) {
        const int OH = IP(10), OW = IP(11), N = IP(12);
        uint8_t *tmp = calloc((size_t)(OH + 2) * (OW + 2) * N, 1);
        q8_ref_conv_to(g, op, tmp, N, 0, 1);
        q8_ref_pool_buf(tmp, TD(op->out[0]), OW, N, 1, OH / 2, OW / 2, 1);
        free(tmp);
        return;
    }
    q8_ref_conv_to(g, op, TD(op->out[0]), IP(13), IP(14), IP(15));
}
static void q8_ref_dconv(mbpi_graph *g, const mbpi_op *op)
{
    const int in16 = IP(1), IW = IP(3), C = IP(4), pin = IP(5), KH = IP(6), KW = IP(7), P = IP(8);
    const int OH = IP(9), OW = IP(10), N = IP(11), kt = IP(13), goal = IP(14), IWp = IW + 2 * pin;
    const uint8_t *Xl = TD(op->in[0]), *Xh = in16 ? TD(op->in[1]) : NULL;
    const int8_t *Wt = op->wp[0];
    const float *cs = (const float *)((const uint8_t *)op->wp[0] + op->ip[31]);
    const float *sA = cs, *b = cs + N, *Bc = cs + N, *Ac = cs + N + 9 * N;
    const float inv = (float)op->fp[0];
    uint8_t *Yl = TD(op->out[0]), *Yh = TD(op->out[1]);
    float *Gc = malloc(sizeof(float) * 9 * N);
    if (goal) {
        const float *gg = TD(op->in[2]);
        for (int c = 0; c < 9; c++)
            for (int n = 0; n < N; n++) {
                float v = Bc[c * N + n] + Ac[(c * 3 + 0) * N + n] * gg[0];
                v = v + Ac[(c * 3 + 1) * N + n] * gg[1];
                v = v + Ac[(c * 3 + 2) * N + n] * gg[2];
                Gc[c * N + n] = v;
            }
    }
    int32_t *al = malloc(sizeof(int32_t) * N), *ah = malloc(sizeof(int32_t) * N);
    for (int oy = 0; oy < OH; oy++)
        for (int ox = 0; ox < OW; ox++) {
            memset(al, 0, sizeof(int32_t) * N);
            memset(ah, 0, sizeof(int32_t) * N);
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++) {
                    const size_t po = ((size_t)(oy - P + kh + pin) * IWp + (ox - P + kw + pin)) * C;
                    const int k0 = (kh * KW + kw) * C;
                    for (int c = 0; c < C; c++) {
                        const int a = Xl[po + c], h = in16 ? Xh[po + c] : 0;
                        if (!a && !h) continue;
                        for (int n = 0; n < N; n++) {
                            const int32_t w = wtile(Wt, kt, k0 + c, n);
                            al[n] += a * w;
                            ah[n] += h * w;
                        }
                    }
                }
            const int cls = (oy == 0 ? 0 : oy == OH - 1 ? 2 : 1) * 3 + (ox == 0 ? 0 : ox == OW - 1 ? 2 : 1);
            const size_t pix = (size_t)oy * OW + ox;
            for (int n = 0; n < N; n++) {
                float y;
                if (in16) {
                    float t = (float)ah[n] * 256.0f;
                    t = t + (float)al[n];
                    t = t * sA[n];
                    y = t + b[n];
                } else {
                    y = (float)al[n] * sA[n];
                    y = y + (goal ? Gc[cls * N + n] : b[n]);
                }
                const uint32_t qv = rq16(y, inv);
                Yl[pix * N + n] = (uint8_t)(qv & 255);
                Yh[pix * N + n] = (uint8_t)(qv >> 8);
            }
        }
    free(al); free(ah); free(Gc);
}
static void q8_ref_fc(mbpi_graph *g, const mbpi_op *op)
{
    const int K = IP(1), N = IP(2), Np = IP(3), mode = IP(4);
    const uint8_t *Xl = TD(op->in[0]), *Xh = TD(op->in[1]);
    const int8_t *Wt = op->wp[0];
    const float *cs = (const float *)((const uint8_t *)op->wp[0] + op->ip[31]), *sA = cs, *b = cs + Np;
    const float inv = (float)op->fp[0];
    for (int n = 0; n < N; n++) {
        int32_t al = 0, ah = 0;
        for (int k = 0; k < K; k++) {
            const int32_t w = (int32_t)((const uint8_t *)Wt)[((size_t)(n >> 5) * (K / 4) + (k >> 2)) * 128 + (n & 31) * 4 + (k & 3)] - 128;
            al += Xl[k] * w;
            ah += Xh[k] * w;
        }
        float t = (float)ah * 256.0f;
        t = t + (float)al;
        t = t * sA[n];
        const float y = t + b[n];
        if (mode == 1) ((float *)TD(op->out[0]))[n] = y;
        else {
            const uint32_t qv = rq16(y, inv);
            ((uint8_t *)TD(op->out[0]))[n] = (uint8_t)(qv & 255);
            ((uint8_t *)TD(op->out[1]))[n] = (uint8_t)(qv >> 8);
        }
    }
}
/* (k1-vipl) subkind 6 UP: nearest resize of a padded uint8 NHWC map [IH + 2 pin][IW + 2 pin][C] into the output at
 * (pitch, channel offset, pad); source index floor(i * in / out) (torch nearest) */
static void q8_ref_up(mbpi_graph *g, const mbpi_op *op)
{
    const int IH = IP(1), IW = IP(2), C = IP(3), pin = IP(4), OH = IP(5), OW = IP(6), opitch = IP(7), ocoff = IP(8), opad = IP(9);
    const uint8_t *X = TD(op->in[0]);
    uint8_t *Y = TD(op->out[0]);
    for (int oy = 0; oy < OH; oy++)
        for (int ox = 0; ox < OW; ox++) {
            const int iy = oy * IH / OH, ix = ox * IW / OW;
            memcpy(Y + ((size_t)(oy + opad) * (OW + 2 * opad) + ox + opad) * opitch + ocoff,
                   X + ((size_t)(iy + pin) * (IW + 2 * pin) + ix + pin) * C, (size_t)C);
        }
}
void k3_q8_ref(mbpi_graph *g, mbpi_op *op)
{
    switch (IP(0)) {
    case Q8_IN: q8_ref_in(g, op); break;
    case Q8_CONV: q8_ref_conv(g, op); break;
    case Q8_POOL: q8_ref_pool_buf(TD(op->in[0]), TD(op->out[0]), IP(2), IP(3), IP(4), IP(5), IP(6), IP(7)); break;
    case Q8_DCONV: q8_ref_dconv(g, op); break;
    case Q8_FC: q8_ref_fc(g, op); break;
    case Q8_UP: q8_ref_up(g, op); break;
    default: fprintf(stderr, "k3ir: q8 subkind %d unknown\n", IP(0)); exit(4);
    }
}

/* ---------------------------------------------------------------- K1 IME kernels (X100 / X60 tiles: TM = TN = 4, TK = 8)
 * GEMM view of every conv: rows = output positions (oy, ox), K = the plan's HMX k index space (kt * 32 values: (kh, kw, c), or
 * stem32 (kh, 32-wide tile of (kw, c))), N = output channels. Activations are uint8; they enter the signed vmadot as
 * a - 128 (byte XOR 0x80) and every output channel gets 128 * sum_k w[k][n] back (corr): exact int32 sums. Weights are
 * repacked at prepare from the HMX tiles into [n-block][slab][4 n-tiles][4 cols][8] (zero padded past N). Units of MC
 * m-blocks (8 positions each): the unit's A rows are gathered into a per-worker buffer in the packed tile layout
 * [m-block][slab][2 tiles][4 rows][8], then every n-block runs the 2 x 4 K loop against it and the block's output stage
 * (q8_conv_out's arithmetic) writes the 8 x 16 outputs. Byte-equal to q8_ref_* (--check). */
#if defined(__riscv_vector) && !defined(K3_NO_IME)
#define Q8_IME 1
#include <riscv_vector.h>
__asm__(".macro q8_vmadot vd, vs1, vs2\n .word (0x2b | (\\vd<<7) | (3<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x71<<25))\n.endm\n"
        ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n .set v\\n, \\n\n.endr\n");
typedef struct {
    int sub, ks, nblk, N, K;                       /* K: real k extent (kt * 32), ks = K / 8 slabs */
    int8_t *wp;                                    /* [nblk][ks][4][4][8] */
    int32_t *corr, *sh, *ib;                       /* per n (padded to nblk * 16) */
    int mc;                                        /* m-blocks per unit */
    int8_t *wsl;                                   /* sliding direct conv weights (3x3 s1 p1), or NULL */
    int dense;                                     /* (stem32 convs) K = (kh, kw, c) dense, padded to 8: the plan's 32-wide
                                                      per-kernel-row k-tiles hold KW * C values, the rest zero weights */
    int sfast;                                     /* (k1-vipl-2, --q8-sfast) stem A m-blocks built directly from the input:
                                                      1 = stem32 K (C * S == 8: each slab of 8 rows is 64 contiguous bytes),
                                                      2 = kh8 K (C == 1, KW <= 8: k = kh * 8 + kw, slabs by vrgather) */
    uint16_t *e4s16;                               /* (--q8-eclip) e4s as u16 */
    int32_t *e4c, *e4s;                            /* (--q8-epi4) per n-block 64 entries in tile order [j][rr][c]: corr + ib, sh */
    int opi;                                       /* op index (K3_Q8_PROF) */
    uint64_t ph[4], pcalls;                        /* K3_Q8_PROF thread-time ticks: gather / GEMM / output stage / pool+border */
} q8k;
int k3_q8_ng = 256;                                /* (default 256: board j23b / j24, byte-identical) --q8-ng KB: n-group blocking of the m-chunk convs (weight panel per group
                                                      <= KB, groups outer, so a group's panel stays in L2), 0 off */
int k3_q8_ngmax = 4;                               /* --q8-ngmax: at most this many groups (else K-outer / plain) */
int k3_q8_epi4 = 1;                                /* (default on: j23b / j24) --q8-epi4 1: output stage of 4 positions x 16 channels per vector op */
extern int k3_q8_mb3, k3_q8_dpf;
int k3_q8_rr = 1;                                   /* --q8-rr 0: no round-robin unit order under contiguous-slice splits */
int k3_q8_gfork = 1;                                /* --q8-gfork 0: one fork over (group, m-unit) units (gout / numbering) */
int k3_q8_gout = 1;                                 /* --q8-gout 0: n-groups numbered group-outer even under a static split */
int mbpi_pool_contig(void);
int k3_q8_depiv = 1;                               /* --q8-depiv: vector decoder epilogue (default on: board j30, --check 0) */
int k3_q8_eclip = 0;                               /* --q8-eclip 1: narrowing-clip U8 output stage in the epi4 path */
int k3_q8_sfast = 1;                               /* (default on: j23b / j24) --q8-sfast 1: direct stem A blocks (see q8k.sfast) */
/* (k1-vipl, --q8-rr) round-robin unit order for pools / teams that hand each worker a contiguous slice (static split, stealing
 * slices): position u of n maps to unit k * nw + w (w = u's slice, k = its offset), so at any time the workers run neighbouring
 * units (shared input rows / skip rows in L2) as under the dynamic pool. A bijection on 0 .. n-1; identity when rrw <= 1. */
static inline int64_t q8_rr(int64_t u, int64_t n, int nw)
{
    if (nw <= 1 || n < nw) return u;
    const int64_t q = n / nw, r = n % nw;
    int64_t w, k;
    if (u < r * (q + 1)) { w = u / (q + 1); k = u % (q + 1); }
    else { const int64_t v = u - r * (q + 1); w = r + v / q; k = v % q; }
    return k * nw + w;
}
static inline uint64_t q8_rt(void) { uint64_t t; __asm__ volatile("rdtime %0" : "=r"(t)); return t; }
static int q8_prof_on(void) { static int on = -1; if (on < 0) on = getenv("K3_Q8_PROF") != NULL; return on; }
static q8k *q8_all[256];
static int q8_nall;
int k3_q8k = -1;                                   /* --q8k: K1 kernels for the q8 kinds (-1 auto: X100 tiles, 0 reference) */
int k3_q8_mckb = 48;                               /* --q8-mckb: A bytes per unit (KB) */
static void *q8_xalloc(size_t n) { void *p = aligned_alloc(64, (n + 127) & ~(size_t)63); memset(p, 0, (n + 127) & ~(size_t)63); return p; }
static __thread int8_t *q8_scr[4];
static __thread size_t q8_scn[4];
static void *q8_scratch(int i, size_t n)
{
    if (q8_scn[i] < n) { free(q8_scr[i]); q8_scn[i] = (n + 4095) & ~(size_t)4095; q8_scr[i] = aligned_alloc(64, q8_scn[i]); }
    return q8_scr[i];
}
/* weight value w(k, n) of the op's packed weights: CONV / DCONV HMX tiles, FC biased GEMV layout */
static inline int32_t q8_w(const mbpi_op *op, int sub, int kt, int K, int k, int n)
{
    if (sub == Q8_FC) return (int32_t)((const uint8_t *)op->wp[0])[((size_t)(n >> 5) * (K / 4) + (k >> 2)) * 128 + (n & 31) * 4 + (k & 3)] - 128;
    return wtile(op->wp[0], kt, k, n);
}
int k3_q8_dense = 1;                               /* --q8-dense 0: stems keep the plan's stem32 K (A/B) */
static q8k *q8k_build(const mbpi_op *op, int sub, int K, int N, int kt)
{
    q8k *d = calloc(1, sizeof(q8k));
    int kwc = 0, seg = 0;
    if (sub == Q8_CONV && IP(22) && k3_q8_sfast && IP(8) == 2 && IP(11) % 8 == 0 && IP(4) == 4 && IP(7) * IP(4) <= 32)
        d->sfast = 1;                              /* stem32 K kept: (kh, s) slab of 8 consecutive positions = 64 bytes */
    else if (sub == Q8_CONV && IP(22) && k3_q8_sfast && IP(8) == 2 && IP(11) % 8 == 0 && IP(4) == 1 && IP(7) <= 8) {
        kwc = IP(7); seg = 8;                      /* kh8 K: k = kh * 8 + kw (kw >= KW: zero weight) */
        K = IP(6) * 8;
        d->sfast = 2;
    } else if (sub == Q8_CONV && IP(22) && k3_q8_dense) {   /* dense stem K: k -> HMX k = kh * 32 + rem */
        kwc = IP(7) * IP(4); seg = kwc;
        K = (IP(6) * kwc + 7) / 8 * 8;
        d->dense = 1;
    }
    d->sub = sub; d->K = K; d->N = N; d->ks = K / 8; d->nblk = (N + 15) / 16;
    d->wp = q8_xalloc((size_t)d->nblk * d->ks * 128);
    d->corr = q8_xalloc(sizeof(int32_t) * d->nblk * 16);
    d->sh = q8_xalloc(sizeof(int32_t) * d->nblk * 16);
    d->ib = q8_xalloc(sizeof(int32_t) * d->nblk * 16);
    for (int n = 0; n < N; n++) {
        int64_t cs = 0;
        for (int k = 0; k < K; k++) {
            const int kh_ = kwc ? k / seg : 0, rem = kwc ? k % seg : 0;
            const int32_t w = !kwc ? q8_w(op, sub, kt, K, k, n) : kh_ < IP(6) && rem < kwc ? q8_w(op, sub, kt, K, kh_ * 32 + rem, n) : 0;
            cs += w;
            const int nb = n / 16, j = (n / 4) % 4, col = n % 4, s = k / 8;
            d->wp[(((size_t)nb * d->ks + s) * 4 + j) * 32 + col * 8 + (k % 8)] = (int8_t)w;
        }
        d->corr[n] = (int32_t)(128 * cs);
    }
    if (sub == Q8_CONV) {
        const int32_t *Bk = (const int32_t *)((const uint8_t *)op->wp[0] + op->ip[31]);
        const int nbk = IP(1) == Q8CV_U8 ? 1 : 2;
        for (int n = 0; n < N; n++) { d->sh[n] = 24 - (bankw(Bk, nbk, n, 0, 0) >> 10); d->ib[n] = bankw(Bk, nbk, n, 0, 1); }
        d->e4c = q8_xalloc(sizeof(int32_t) * d->nblk * 64);
        d->e4s = q8_xalloc(sizeof(int32_t) * d->nblk * 64);
        d->e4s16 = q8_xalloc(sizeof(uint16_t) * d->nblk * 64);
        for (int nb = 0; nb < d->nblk; nb++)
            for (int e = 0; e < 64; e++) {         /* tile order: e = j * 16 + rr * 4 + c, channel nb * 16 + j * 4 + c */
                const int n = nb * 16 + (e / 16) * 4 + e % 4;
                d->e4c[nb * 64 + e] = (int32_t)((uint32_t)d->corr[n] + (uint32_t)d->ib[n]);
                d->e4s[nb * 64 + e] = n < N ? d->sh[n] : 0;
                d->e4s16[nb * 64 + e] = (uint16_t)d->e4s[nb * 64 + e];
            }
    }
    const size_t mbb = (size_t)d->ks * 64;
    d->mc = (int)((size_t)k3_q8_mckb * 1024 / mbb);
    if (d->mc < 1) d->mc = 1;
    return d;
}
/* ns slabs of one 2 x 4 block, int32 tiles to cb in [i][j][4][4] order */
static inline void q8_kloop_np(const int8_t *a, const int8_t *b, long ns, int32_t *cb)
{
    __asm__ volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n vmv.v.i v20, 0\n vmv.v.i v22, 0\n"
        "li t0, 32\n vsetvli zero, t0, e8, m1, ta, ma\n"
        "1:\n vle8.v v0, (%[a])\n addi t2, %[a], 32\n vle8.v v1, (t2)\n vle8.v v2, (%[b])\n addi t2, %[b], 32\n vle8.v v3, (t2)\n"
        "q8_vmadot v8, v0, v2\n q8_vmadot v10, v1, v2\n q8_vmadot v12, v0, v3\n q8_vmadot v14, v1, v3\n"
        "addi t2, %[b], 64\n vle8.v v4, (t2)\n addi t2, %[b], 96\n vle8.v v5, (t2)\n"
        "q8_vmadot v16, v0, v4\n q8_vmadot v18, v1, v4\n q8_vmadot v20, v0, v5\n q8_vmadot v22, v1, v5\n"
        "addi %[a], %[a], 64\n addi %[b], %[b], 128\n addi %[k], %[k], -1\n bnez %[k], 1b\n"
        "vsetivli zero, 16, e32, m2, ta, ma\n vse32.v v8, (%[c])\n addi t1, %[c], 64\n vse32.v v12, (t1)\n addi t1, t1, 64\n vse32.v v16, (t1)\n addi t1, t1, 64\n vse32.v v20, (t1)\n"
        "addi t1, t1, 64\n vse32.v v10, (t1)\n addi t1, t1, 64\n vse32.v v14, (t1)\n addi t1, t1, 64\n vse32.v v18, (t1)\n addi t1, t1, 64\n vse32.v v22, (t1)\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(ns)
        : [c] "r"(cb)
        : "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}
/* 3 x 4: 12-row m-blocks [slab][3][4][8], 12 accumulators (v8 .. v31), tiles to cb in [i][j][4][4] order */
static inline void q8_kloop3_np(const int8_t *a, const int8_t *b, long ns, int32_t *cb)
{
    __asm__ volatile(
        "vsetvli t0, zero, e32, m8, ta, ma\n vmv.v.i v8, 0\n vmv.v.i v16, 0\n vmv.v.i v24, 0\n"
        "vsetvli t0, zero, e8, m1, ta, ma\n"
        "1:\n vl2re8.v v2, (%[a])\n addi t2, %[a], 64\n vl1re8.v v1, (t2)\n vl4re8.v v4, (%[b])\n"
        "q8_vmadot v8, v2, v4\n q8_vmadot v10, v2, v5\n q8_vmadot v12, v2, v6\n q8_vmadot v14, v2, v7\n"
        "q8_vmadot v16, v3, v4\n q8_vmadot v18, v3, v5\n q8_vmadot v20, v3, v6\n q8_vmadot v22, v3, v7\n"
        "q8_vmadot v24, v1, v4\n q8_vmadot v26, v1, v5\n q8_vmadot v28, v1, v6\n q8_vmadot v30, v1, v7\n"
        "addi %[a], %[a], 96\n addi %[b], %[b], 128\n addi %[k], %[k], -1\n bnez %[k], 1b\n"
        "vsetvli t0, zero, e32, m8, ta, ma\n vse32.v v8, (%[c])\n addi t1, %[c], 256\n vse32.v v16, (t1)\n addi t1, t1, 256\n vse32.v v24, (t1)\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(ns)
        : [c] "r"(cb)
        : "t0", "t1", "t2", "memory", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}
/* (--q8-apf N) prefetch.r of the A and B streams N slabs ahead inside the loop */
/* ns slabs of one 2 x 4 block, int32 tiles to cb in [i][j][4][4] order */
static inline void q8_kloop_pf(const int8_t *a, const int8_t *b, long ns, int32_t *cb, long pa, long pb)
{
    __asm__ volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n vmv.v.i v20, 0\n vmv.v.i v22, 0\n"
        "li t0, 32\n vsetvli zero, t0, e8, m1, ta, ma\n"
        "1:\n add t3, %[a], %[pa]\n prefetch.r 0(t3)\n add t3, %[b], %[pb]\n prefetch.r 0(t3)\n prefetch.r 64(t3)\n vle8.v v0, (%[a])\n addi t2, %[a], 32\n vle8.v v1, (t2)\n vle8.v v2, (%[b])\n addi t2, %[b], 32\n vle8.v v3, (t2)\n"
        "q8_vmadot v8, v0, v2\n q8_vmadot v10, v1, v2\n q8_vmadot v12, v0, v3\n q8_vmadot v14, v1, v3\n"
        "addi t2, %[b], 64\n vle8.v v4, (t2)\n addi t2, %[b], 96\n vle8.v v5, (t2)\n"
        "q8_vmadot v16, v0, v4\n q8_vmadot v18, v1, v4\n q8_vmadot v20, v0, v5\n q8_vmadot v22, v1, v5\n"
        "addi %[a], %[a], 64\n addi %[b], %[b], 128\n addi %[k], %[k], -1\n bnez %[k], 1b\n"
        "vsetivli zero, 16, e32, m2, ta, ma\n vse32.v v8, (%[c])\n addi t1, %[c], 64\n vse32.v v12, (t1)\n addi t1, t1, 64\n vse32.v v16, (t1)\n addi t1, t1, 64\n vse32.v v20, (t1)\n"
        "addi t1, t1, 64\n vse32.v v10, (t1)\n addi t1, t1, 64\n vse32.v v14, (t1)\n addi t1, t1, 64\n vse32.v v18, (t1)\n addi t1, t1, 64\n vse32.v v22, (t1)\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(ns)
        : [c] "r"(cb), [pa] "r"(pa), [pb] "r"(pb)
        : "t0", "t1", "t2", "t3", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}
/* 3 x 4: 12-row m-blocks [slab][3][4][8], 12 accumulators (v8 .. v31), tiles to cb in [i][j][4][4] order */
static inline void q8_kloop3_pf(const int8_t *a, const int8_t *b, long ns, int32_t *cb, long pa, long pb)
{
    __asm__ volatile(
        "vsetvli t0, zero, e32, m8, ta, ma\n vmv.v.i v8, 0\n vmv.v.i v16, 0\n vmv.v.i v24, 0\n"
        "vsetvli t0, zero, e8, m1, ta, ma\n"
        "1:\n add t3, %[a], %[pa]\n prefetch.r 0(t3)\n prefetch.r 64(t3)\n add t3, %[b], %[pb]\n prefetch.r 0(t3)\n prefetch.r 64(t3)\n vl2re8.v v2, (%[a])\n addi t2, %[a], 64\n vl1re8.v v1, (t2)\n vl4re8.v v4, (%[b])\n"
        "q8_vmadot v8, v2, v4\n q8_vmadot v10, v2, v5\n q8_vmadot v12, v2, v6\n q8_vmadot v14, v2, v7\n"
        "q8_vmadot v16, v3, v4\n q8_vmadot v18, v3, v5\n q8_vmadot v20, v3, v6\n q8_vmadot v22, v3, v7\n"
        "q8_vmadot v24, v1, v4\n q8_vmadot v26, v1, v5\n q8_vmadot v28, v1, v6\n q8_vmadot v30, v1, v7\n"
        "addi %[a], %[a], 96\n addi %[b], %[b], 128\n addi %[k], %[k], -1\n bnez %[k], 1b\n"
        "vsetvli t0, zero, e32, m8, ta, ma\n vse32.v v8, (%[c])\n addi t1, %[c], 256\n vse32.v v16, (t1)\n addi t1, t1, 256\n vse32.v v24, (t1)\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(ns)
        : [c] "r"(cb), [pa] "r"(pa), [pb] "r"(pb)
        : "t0", "t1", "t2", "t3", "memory", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}
int k3_q8_apf = 0;                                  /* --q8-apf N: kloops prefetch A / B N slabs ahead (0 off) */
static inline void q8_kloop(const int8_t *a, const int8_t *b, long ns, int32_t *cb)
{
    if (k3_q8_apf) q8_kloop_pf(a, b, ns, cb, (long)k3_q8_apf * 64, (long)k3_q8_apf * 128); else q8_kloop_np(a, b, ns, cb);
}
static inline void q8_kloop3(const int8_t *a, const int8_t *b, long ns, int32_t *cb)
{
    if (k3_q8_apf) q8_kloop3_pf(a, b, ns, cb, (long)k3_q8_apf * 96, (long)k3_q8_apf * 128); else q8_kloop3_np(a, b, ns, cb);
}
/* R (8 or 12) rows (row-major, K bytes each) -> one packed m-block [ks][R / 4][4][8] */
static inline void q8_packr(const int8_t *rows, int K, int8_t *dst, int R)
{
    const int ks = K / 8;
    for (int r = 0; r < R; r++) {
        const int8_t *row = rows + (size_t)r * K;
        int8_t *d = dst + (r / 4) * 32 + (r % 4) * 8;
        for (int s = 0; s < ks;) {
            const size_t v = __riscv_vsetvl_e64m4((size_t)(ks - s));
            __riscv_vsse64_v_u64m4((uint64_t *)(d + (size_t)s * R * 8), (ptrdiff_t)R * 8, __riscv_vle64_v_u64m4((const uint64_t *)(row + (size_t)s * 8), v), v);
            s += (int)v;
        }
    }
}
int k3_q8_mb3 = 1;                                 /* (default on: j22 / j24) --q8-mb3 1: 3 x 4 register blocking (12-row m-blocks) in the m-chunk convs */
/* copy n bytes XOR 0x80 */
static inline void q8_cpx(int8_t *d, const uint8_t *s, int n)
{
    for (int i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e8m4((size_t)(n - i));
        __riscv_vse8_v_u8m4((uint8_t *)d + i, __riscv_vxor_vx_u8m4(__riscv_vle8_v_u8m4(s + i, vl), 0x80, vl), vl);
        i += (int)vl;
    }
}
/* 8 rows (row-major, K bytes each) -> one packed m-block [ks][2][4][8] */
static inline void q8_pack8(const int8_t *rows, int K, int8_t *dst)
{
    const int ks = K / 8;
    for (int r = 0; r < 8; r++) {
        const int8_t *row = rows + (size_t)r * K;
        int8_t *d = dst + (r / 4) * 32 + (r % 4) * 8;
        for (int s = 0; s < ks;) {
            const size_t v = __riscv_vsetvl_e64m4((size_t)(ks - s));
            __riscv_vsse64_v_u64m4((uint64_t *)(d + (size_t)s * 64), 64, __riscv_vle64_v_u64m4((const uint64_t *)(row + (size_t)s * 8), v), v);
            s += (int)v;
        }
    }
}
/* the gathered (a - 128) row of output position m of a CONV: K bytes */
static void q8_conv_row(const mbpi_op *op, const uint8_t *X, int m, int8_t *row, int K)
{
    const int C = IP(4), pin = IP(5), KH = IP(6), KW = IP(7), S = IP(8), P = IP(9), IW = IP(3), OW = IP(11), st32 = IP(22);
    const int IWp = IW + 2 * pin, oy = m / OW, ox = m % OW;
    if (st32 && K < KH * 32) {                     /* dense stem K (q8k.dense): KW * C bytes per kernel row, back to back */
        for (int kh = 0; kh < KH; kh++)
            q8_cpx(row + kh * KW * C, X + ((size_t)(oy * S - P + kh + pin) * IWp + (ox * S - P + pin)) * C, KW * C);
        if (KH * KW * C < K) memset(row + KH * KW * C, 0x80, (size_t)(K - KH * KW * C));
        return;
    }
    if (st32) {                                    /* per kh one 32-wide tile: (kw, c) = KW * C contiguous bytes, rest 0 */
        for (int kh = 0; kh < KH; kh++) {
            const uint8_t *px = X + ((size_t)(oy * S - P + kh + pin) * IWp + (ox * S - P + pin)) * C;
            q8_cpx(row + kh * 32, px, KW * C);
            memset(row + kh * 32 + KW * C, 0x80, 32 - KW * C);           /* a = 0 (weights there are 0 anyway) */
        }
        if (KH * 32 < K) memset(row + KH * 32, 0x80, (size_t)(K - KH * 32));
        return;
    }
    for (int kh = 0; kh < KH; kh++) {              /* (kh, kw, c): one row of KW pixels is KW * C contiguous bytes */
        const uint8_t *px = X + ((size_t)(oy * S - P + kh + pin) * IWp + (ox * S - P + pin)) * C;
        if (S == 1) q8_cpx(row + kh * KW * C, px, KW * C);
        else for (int kw = 0; kw < KW; kw++) q8_cpx(row + (kh * KW + kw) * C, px + (size_t)kw * C, C);
    }
    if (KH * KW * C < K) memset(row + KH * KW * C, 0x80, (size_t)(K - KH * KW * C));
}
/* vectorised output stage of one position, channels n0 .. n0 + nn (nn <= 16) of a 2 x 4 block: the tile layout
 * [i][j][rr][c] is read by an indexed load (element j * 16 + c of row (i, rr)), then q8_conv_out's integer arithmetic */
static __thread uint32_t q8_eidx[16];
static inline void q8_conv_outv(const mbpi_op *op, const q8k *d, const int32_t *cb, int i, int rr, uint8_t *yp, const uint8_t *Sk,
                                int oy, int ox, int n0, int nn)
{
    const int mode = IP(1), OW = IP(11), spitch = IP(18), spad = IP(19), R = IP(20), q = IP(21);
    if (!q8_eidx[1]) for (int e = 0; e < 16; e++) q8_eidx[e] = (uint32_t)((e / 4) * 64 + (e % 4) * 4);
    const size_t vl = __riscv_vsetvl_e32m2((size_t)nn);
    const int32_t *base = cb + (i * 4) * 16 + rr * 4;
    vint32m2_t a = __riscv_vluxei32_v_i32m2(base, __riscv_vle32_v_u32m2(q8_eidx, vl), vl);
    a = __riscv_vadd_vv_i32m2(a, __riscv_vle32_v_i32m2(d->corr + n0, vl), vl);
    a = __riscv_vadd_vv_i32m2(a, __riscv_vle32_v_i32m2(d->ib + n0, vl), vl);
    vint32m2_t v = __riscv_vsra_vv_i32m2(a, __riscv_vreinterpret_v_i32m2_u32m2(__riscv_vle32_v_i32m2(d->sh + n0, vl)), vl);
    if (mode == Q8CV_U8) {
        v = __riscv_vmax_vx_i32m2(__riscv_vmin_vx_i32m2(v, 255, vl), 0, vl);
        __riscv_vse8_v_u8mf2(yp + n0, __riscv_vncvt_x_x_w_u8mf2(__riscv_vncvt_x_x_w_u16m1(__riscv_vreinterpret_v_i32m2_u32m2(v), vl), vl), vl);
        return;
    }
    const vint16m1_t vm16 = __riscv_vncvt_x_x_w_i16m1(v, vl);            /* wrap16 */
    if (mode == Q8CV_V16) { __riscv_vse16_v_i16m1((int16_t *)(yp + 2 * n0), vm16, vl); return; }
    const vint32m2_t vm = __riscv_vsext_vf2_i32m2(vm16, vl);
    vint32m2_t vs;
    const size_t so = ((size_t)(oy + spad) * (OW + 2 * spad) + ox + spad) * spitch;
    if (mode == Q8CV_ADDI) {
        const vint32m2_t x = __riscv_vreinterpret_v_u32m2_i32m2(__riscv_vzext_vf4_u32m2(__riscv_vle8_v_u8mf2(Sk + so + n0, vl), vl));
        vs = __riscv_vsra_vx_i32m2(__riscv_vadd_vx_i32m2(__riscv_vmul_vx_i32m2(x, R, vl), 1 << (q - 1), vl), (size_t)q, vl);
        vs = __riscv_vmax_vx_i32m2(__riscv_vmin_vx_i32m2(vs, 32767, vl), -32768, vl);
    } else vs = __riscv_vsext_vf2_i32m2(__riscv_vle16_v_i16m1((const int16_t *)(Sk + so + 2 * n0), vl), vl);
    vint32m2_t t = __riscv_vadd_vv_i32m2(vm, vs, vl);
    t = __riscv_vmax_vx_i32m2(__riscv_vmin_vx_i32m2(t, 32767, vl), -32768, vl);
    t = __riscv_vsra_vx_i32m2(__riscv_vadd_vx_i32m2(t, 1 << (Q8_KV - 1), vl), Q8_KV, vl);
    t = __riscv_vmax_vx_i32m2(__riscv_vmin_vx_i32m2(t, 255, vl), 0, vl);
    __riscv_vse8_v_u8mf2(yp + n0, __riscv_vncvt_x_x_w_u8mf2(__riscv_vncvt_x_x_w_u16m1(__riscv_vreinterpret_v_i32m2_u32m2(t), vl), vl), vl);
}
int k3_q8_vepi = 1;                                /* --q8-vepi 0: the scalar output stage (A/B) */
/* (k1-vipl-2, --q8-epi4) output stage of 4 positions (rows rr = 0..3 of tile row i: consecutive ox of one output row) x 16
 * channels in one e32m8 pass over the tile order [j][rr][c]: the same integer steps as q8_conv_outv (corr + ib summed
 * mod 2^32 first: equal), the 4-byte (u8) / 8-byte (int16) channel groups scattered by indexed stores / gathered by
 * indexed loads. oi / si: [j][rr] byte offsets (rr * pitch + j * 4 or j * 8). */
static inline void q8_conv_out4(const mbpi_op *op, const q8k *d, const int32_t *cbi, int nb, uint8_t *yp0, const uint8_t *sk0,
                                const uint32_t *oi, const uint32_t *si)
{
    const int mode = IP(1), R = IP(20), q = IP(21);
    const size_t vl = __riscv_vsetvl_e32m8(64);
    vint32m8_t a = __riscv_vle32_v_i32m8(cbi, vl);
    a = __riscv_vadd_vv_i32m8(a, __riscv_vle32_v_i32m8(d->e4c + nb * 64, vl), vl);
    if (mode == Q8CV_U8 && k3_q8_eclip) {          /* --q8-eclip: clamp(a >> sh, 0, 255) = clip_u8(clip_u16(max(a, 0) >> sh)), rdn */
        const vuint32m8_t ap = __riscv_vreinterpret_v_i32m8_u32m8(__riscv_vmax_vx_i32m8(a, 0, vl));
        const vuint16m4_t h = __riscv_vnclipu_wv_u16m4(ap, __riscv_vle16_v_u16m4(d->e4s16 + nb * 64, vl), __RISCV_VXRM_RDN, vl);
        const vuint8m2_t b8 = __riscv_vnclipu_wx_u8m2(h, 0, __RISCV_VXRM_RDN, vl);
        __riscv_vsuxei32_v_u32m2((uint32_t *)yp0, __riscv_vle32_v_u32m2(oi, 16), __riscv_vreinterpret_v_u8m2_u32m2(b8), 16);
        return;
    }
    vint32m8_t v = __riscv_vsra_vv_i32m8(a, __riscv_vreinterpret_v_i32m8_u32m8(__riscv_vle32_v_i32m8(d->e4s + nb * 64, vl)), vl);
    if (mode == Q8CV_U8) {
        v = __riscv_vmax_vx_i32m8(__riscv_vmin_vx_i32m8(v, 255, vl), 0, vl);
        const vuint8m2_t b8 = __riscv_vncvt_x_x_w_u8m2(__riscv_vncvt_x_x_w_u16m4(__riscv_vreinterpret_v_i32m8_u32m8(v), vl), vl);
        __riscv_vsuxei32_v_u32m2((uint32_t *)yp0, __riscv_vle32_v_u32m2(oi, 16), __riscv_vreinterpret_v_u8m2_u32m2(b8), 16);
        return;
    }
    const vint16m4_t vm16 = __riscv_vncvt_x_x_w_i16m4(v, vl);              /* wrap16 */
    if (mode == Q8CV_V16) {
        __riscv_vsuxei32_v_u64m4((uint64_t *)yp0, __riscv_vle32_v_u32m2(oi, 16), __riscv_vreinterpret_v_u16m4_u64m4(__riscv_vreinterpret_v_i16m4_u16m4(vm16)), 16);
        return;
    }
    const vint32m8_t vm = __riscv_vsext_vf2_i32m8(vm16, vl);
    vint32m8_t vs;
    if (mode == Q8CV_ADDI) {
        const vuint8m2_t x8 = __riscv_vreinterpret_v_u32m2_u8m2(__riscv_vluxei32_v_u32m2((const uint32_t *)sk0, __riscv_vle32_v_u32m2(si, 16), 16));
        const vint32m8_t x = __riscv_vreinterpret_v_u32m8_i32m8(__riscv_vzext_vf4_u32m8(x8, vl));
        vs = __riscv_vsra_vx_i32m8(__riscv_vadd_vx_i32m8(__riscv_vmul_vx_i32m8(x, R, vl), 1 << (q - 1), vl), (size_t)q, vl);
        vs = __riscv_vmax_vx_i32m8(__riscv_vmin_vx_i32m8(vs, 32767, vl), -32768, vl);
    } else {
        const vuint64m4_t s64 = __riscv_vluxei32_v_u64m4((const uint64_t *)sk0, __riscv_vle32_v_u32m2(si, 16), 16);
        vs = __riscv_vsext_vf2_i32m8(__riscv_vreinterpret_v_u16m4_i16m4(__riscv_vreinterpret_v_u64m4_u16m4(s64)), vl);
    }
    vint32m8_t t = __riscv_vadd_vv_i32m8(vm, vs, vl);
    t = __riscv_vmax_vx_i32m8(__riscv_vmin_vx_i32m8(t, 32767, vl), -32768, vl);
    t = __riscv_vsra_vx_i32m8(__riscv_vadd_vx_i32m8(t, 1 << (Q8_KV - 1), vl), Q8_KV, vl);
    t = __riscv_vmax_vx_i32m8(__riscv_vmin_vx_i32m8(t, 255, vl), 0, vl);
    const vuint8m2_t b8 = __riscv_vncvt_x_x_w_u8m2(__riscv_vncvt_x_x_w_u16m4(__riscv_vreinterpret_v_i32m8_u32m8(t), vl), vl);
    __riscv_vsuxei32_v_u32m2((uint32_t *)yp0, __riscv_vle32_v_u32m2(oi, 16), __riscv_vreinterpret_v_u8m2_u32m2(b8), 16);
}
/* (k1-vipl-2, --q8-dgat) slabs s0 .. s1 of an R-row A block (R <= 16) straight into the packed layout [s][R][8]: with C % 8 == 0
 * slab s (k = 8 s .. 8 s + 7, k = (kh, kw, c)) of row r is 8 contiguous input bytes at X0 + offs[r] + (kh * IWp + kw) * C + c,
 * so one indexed load of R 64-bit elements per slab (offs: per-row byte offset of the row's (kh, kw) = (0, 0) pixel; rows past
 * the end point anywhere valid, their outputs are dropped). k >= KK: 0x80 (zero weights there). XOR 0x80 = a - 128. */
int k3_q8_dgat = 0;
static inline void q8_gat(const uint8_t *X0, const uint64_t *offs, int R, int C, int KW, int IWp, int KK, int s0, int s1, int8_t *dst)
{
    const size_t vl = __riscv_vsetvl_e64m4((size_t)R);
    const vuint64m4_t vo = __riscv_vle64_v_u64m4(offs, vl);
    const uint64_t x80 = 0x8080808080808080ull;
    for (int s = s0; s < s1; s++) {
        uint64_t *d = (uint64_t *)(dst + (size_t)(s - s0) * R * 8);
        const int k = s * 8;
        if (k >= KK) { __riscv_vse64_v_u64m4(d, __riscv_vmv_v_x_u64m4(x80, vl), vl); continue; }
        const int kh = k / (KW * C), rem = k % (KW * C), kw = rem / C, c = rem % C;
        const uint8_t *b = X0 + ((size_t)kh * IWp + kw) * C + c;
        __riscv_vse64_v_u64m4(d, __riscv_vxor_vx_u64m4(__riscv_vluxei64_v_u64m4((const uint64_t *)b, vo, vl), x80, vl), vl);
    }
}
/* (k1-vipl-2, --q8-sfast) one stem m-block (8 consecutive positions of output row oy from ox0) straight into the packed
 * layout [ks][2][4][8]: row r of slab s = 8 input bytes. sfast 1 (stem32 K, C * S == 8): slab (kh, s4) = the 64 contiguous
 * bytes from pixel ox0 * S - P of input row oy * S - P + kh, offset 8 * s4 (k >= KW * C of each 32-wide tile reads the
 * next pixel's bytes: zero weights). sfast 2 (kh8 K, C == 1): slab kh row r = bytes 2r .. 2r + 7 of that row (vrgather;
 * kw >= KW zero weights). XOR 0x80 = a - 128. */
static __thread uint8_t q8_sgi[64];
static inline void q8_stem_block(const mbpi_op *op, const q8k *d, const uint8_t *X, int oy, int ox0, int8_t *A)
{
    const int C = IP(4), pin = IP(5), KH = IP(6), S = IP(8), P = IP(9), IW = IP(3), IWp = IW + 2 * pin;
    for (int kh = 0; kh < KH; kh++) {
        const uint8_t *src = X + ((size_t)(oy * S - P + kh + pin) * IWp + (ox0 * S - P + pin)) * C;
        if (d->sfast == 1) {
            const size_t vl = __riscv_vsetvl_e8m2(64);
            for (int s4 = 0; s4 < 4; s4++)
                __riscv_vse8_v_u8m2((uint8_t *)A + (size_t)(kh * 4 + s4) * 64, __riscv_vxor_vx_u8m2(__riscv_vle8_v_u8m2(src + 8 * s4, vl), 0x80, vl), vl);
        } else {
            if (!q8_sgi[1]) for (int e = 0; e < 64; e++) q8_sgi[e] = (uint8_t)((e / 8) * S + e % 8);
            const vuint8m2_t w = __riscv_vle8_v_u8m2(src, (size_t)(7 * S + 8));
            const size_t vl = __riscv_vsetvl_e8m2(64);
            const vuint8m2_t gth = __riscv_vrgather_vv_u8m2(w, __riscv_vle8_v_u8m2(q8_sgi, vl), vl);
            __riscv_vse8_v_u8m2((uint8_t *)A + (size_t)kh * 64, __riscv_vxor_vx_u8m2(gth, 0x80, vl), vl);
        }
    }
}
typedef struct { mbpi_graph *g; mbpi_op *op; q8k *d; uint8_t *Y; int opitch, ocoff, opad, M, R, mc, mu, gper, gout, gsel, rrw; int64_t rrn; } q8c_ctx;
/* gsel (--q8-gfork, default): n-groups as one fork per group over the m-units (gsel = group + 1): every worker is in the same
 * group whatever the pool / team split (static, dynamic, stealing) */
/* gout (n-groups under a static contiguous split, e.g. an XPU-RT walker team): units are m-units only and every worker runs
 * the groups outer over its own m-range, so all workers stream the same group's panel at the same time (group-outer unit
 * numbering would hand each worker a different group: ngr panels at once, more than the shared L2) */
static void q8_conv_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    q8c_ctx *x = vc;
    mbpi_graph *g = x->g;
    const mbpi_op *op = x->op;
    q8k *d = x->d;
    const uint8_t *X = TD(op->in[0]);
    const uint8_t *Sk = op->nin > 1 && op->in[1] >= 0 ? TD(op->in[1]) : NULL;
    const int K = d->K, ks = d->ks, M = x->M, OW = IP(11), N = d->N, OWp = OW + 2 * x->opad;
    const int R = x->R, mc = x->mc;                /* rows per m-block (8: 2 x 4, 12: 3 x 4), m-blocks per unit */
    const size_t mbb = (size_t)ks * R * 8;
    const int mblk = (M + R - 1) / R;
    int8_t *rows = q8_scratch(0, (size_t)R * K + 64);
    int8_t *A = q8_scratch(1, mbb * mc + 64);
    int32_t *cb = q8_scratch(2, 768 + 64), acc[16];
    const int mode = IP(1), spitch = IP(18), spad = IP(19);
    const int wide = mode == Q8CV_V16, swide = mode == Q8CV_ADDV;
    /* epi4: 4-position output needs 4- (8-) byte aligned channel groups at every position (pitches, offsets) */
    int e4 = k3_q8_epi4 && N % 16 == 0 && x->opitch % (wide ? 8 : 4) == 0 && x->ocoff % (wide ? 8 : 4) == 0 &&
             ((uintptr_t)x->Y % 8) == 0 && (!Sk || (spitch % (swide ? 8 : 4) == 0 && ((uintptr_t)Sk % 8) == 0));
    uint32_t oi[16], si[16];
    for (int e = 0; e < 16; e++) {                 /* e = j * 4 + rr */
        oi[e] = (uint32_t)((e % 4) * x->opitch + (e / 4) * (wide ? 8 : 4));
        si[e] = (uint32_t)((e % 4) * spitch + (e / 4) * (swide ? 8 : 4));
    }
    const int pf = q8_prof_on();
    const int gC = IP(4), gpin = IP(5), gKW = IP(7), gS = IP(8), gP = IP(9), gIWp = IP(3) + 2 * IP(5), gKK = IP(6) * IP(7) * IP(4);
    const int dg = k3_q8_dgat && !d->sfast && !d->dense && !IP(22) && gC % 8 == 0 && R <= 16;
    uint64_t tg = 0, tm = 0, te = 0, t0 = 0, t1;
    const int64_t nit = (u1 - u0) * (x->gout ? x->gout : 1);
    for (int64_t it = 0; it < nit; it++) {
        const int64_t u = x->gout ? u0 + it % (u1 - u0) : x->rrw > 1 ? q8_rr(u0 + it, x->rrn, x->rrw) : u0 + it;
        const int grp = x->gsel ? x->gsel - 1 : x->gout ? (int)(it / (u1 - u0)) : (int)(u / x->mu),
                  mu = x->gsel || x->gout ? (int)u : (int)(u % x->mu);
        const int nbA = grp * x->gper, nbB = nbA + x->gper < d->nblk ? nbA + x->gper : d->nblk;
        const int mb0 = mu * mc, mb1 = mb0 + mc < mblk ? mb0 + mc : mblk;
        if (pf) t0 = q8_rt();
        for (int mb = mb0; mb < mb1; mb++) {
            if (d->sfast && R == 8 && mb * 8 + 7 < M) {
                const int m = mb * 8;
                q8_stem_block(op, d, X, m / OW, m % OW, A + (size_t)(mb - mb0) * mbb);
                continue;
            }
            if (dg) {
                uint64_t offs[16];
                for (int r = 0; r < R; r++) {
                    const int m = mb * R + r < M ? mb * R + r : 0, oy = m / OW, ox = m % OW;
                    offs[r] = ((uint64_t)(oy * gS - gP + gpin) * gIWp + (uint64_t)(ox * gS - gP + gpin)) * gC;
                }
                q8_gat(X, offs, R, gC, gKW, gIWp, gKK, 0, ks, A + (size_t)(mb - mb0) * mbb);
                continue;
            }
            for (int r = 0; r < R; r++) {
                const int m = mb * R + r;
                if (m < M) q8_conv_row(op, X, m, rows + (size_t)r * K, K); else memset(rows + (size_t)r * K, 0x80, (size_t)K);
            }
            q8_packr(rows, K, A + (size_t)(mb - mb0) * mbb, R);
        }
        if (pf) { t1 = q8_rt(); tg += t1 - t0; t0 = t1; }
        for (int nb = nbA; nb < nbB; nb++) {
            const int8_t *B = d->wp + (size_t)nb * ks * 128;
            const int n0 = nb * 16, n1 = n0 + 16 < N ? n0 + 16 : N;
            for (int mb = mb0; mb < mb1; mb++) {
                if (R == 12) q8_kloop3(A + (size_t)(mb - mb0) * mbb, B, ks, cb);
                else q8_kloop(A + (size_t)(mb - mb0) * mbb, B, ks, cb);
                if (pf) { t1 = q8_rt(); tm += t1 - t0; t0 = t1; }
                for (int r = 0; r < R; r++) {
                    const int m = mb * R + r;
                    if (m >= M) break;
                    const int i = r / 4, rr = r % 4, oy = m / OW, ox = m % OW;
                    if (e4 && rr == 0 && m + 3 < M && ox + 3 < OW) {
                        uint8_t *yp = x->Y + ((size_t)(oy + x->opad) * OWp + ox + x->opad) * x->opitch + x->ocoff + (wide ? 2 : 1) * n0;
                        const uint8_t *sk0 = Sk ? Sk + ((size_t)(oy + spad) * (OW + 2 * spad) + ox + spad) * spitch + (swide ? 2 : 1) * n0 : NULL;
                        q8_conv_out4(op, d, cb + i * 64, nb, yp, sk0, oi, si);
                        r += 3;
                        continue;
                    }
                    for (int n = n0; n < n1 && !k3_q8_vepi; n++) {
                        const int j = (n - n0) / 4, c = n % 4;
                        acc[n - n0] = cb[(i * 4 + j) * 16 + rr * 4 + c] + d->corr[n];
                    }
                    uint8_t *yp = x->Y + ((size_t)(oy + x->opad) * OWp + ox + x->opad) * x->opitch + x->ocoff;
                    if (k3_q8_vepi) { q8_conv_outv(op, d, cb, i, rr, yp, Sk, oy, ox, n0, n1 - n0); continue; }
                    q8_conv_out(op, acc, yp, Sk, oy, ox, n0, n1);
                }
                if (pf) { t1 = q8_rt(); te += t1 - t0; t0 = t1; }
            }
        }
    }
    if (pf) { __atomic_fetch_add(&d->ph[0], tg, __ATOMIC_RELAXED); __atomic_fetch_add(&d->ph[1], tm, __ATOMIC_RELAXED);
              __atomic_fetch_add(&d->ph[2], te, __ATOMIC_RELAXED); }
}
/* 3x3 s2 p1 max pool on uint8 (padded NHWC in and out), vector over the channels, parallel over output rows: the
 * reference's max over the 9 taps (borders are zero and every value >= 0, so the max over the padded window is the
 * reference's) */
typedef struct { const uint8_t *X; uint8_t *Y; int IW, C, pin, OH, OW, opad; } q8p_ctx;
static void q8_pool_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    const q8p_ctx *p = vc;
    const int IWp = p->IW + 2 * p->pin, OWp = p->OW + 2 * p->opad, C = p->C;
    for (int64_t oy = r0; oy < r1; oy++)
        for (int ox = 0; ox < p->OW; ox++) {
            uint8_t *y = p->Y + ((size_t)(oy + p->opad) * OWp + ox + p->opad) * C;
            for (int c = 0; c < C;) {
                const size_t vl = __riscv_vsetvl_e8m2((size_t)(C - c));
                vuint8m2_t m = __riscv_vmv_v_x_u8m2(0, vl);
                for (int kh = 0; kh < 3; kh++) {
                    const uint8_t *x = p->X + ((size_t)(2 * oy - 1 + kh + p->pin) * IWp + 2 * ox - 1 + p->pin) * C + c;
                    m = __riscv_vmaxu_vv_u8m2(m, __riscv_vle8_v_u8m2(x, vl), vl);
                    m = __riscv_vmaxu_vv_u8m2(m, __riscv_vle8_v_u8m2(x + C, vl), vl);
                    m = __riscv_vmaxu_vv_u8m2(m, __riscv_vle8_v_u8m2(x + 2 * C, vl), vl);
                }
                __riscv_vse8_v_u8m2(y + c, m, vl);
                c += (int)vl;
            }
        }
}
static void q8_pool_k1(const uint8_t *X, uint8_t *Y, int IW, int C, int pin, int OH, int OW, int opad)
{
    q8p_ctx p = {X, Y, IW, C, pin, OH, OW, opad};
    if (mbpi_pool_size() == 1) q8_pool_range(&p, 0, OH, 0); else mbpi_parallel(OH, 1, q8_pool_range, &p);
}
/* ---- sliding direct conv (3x3, stride 1, pad 1, C % 8 == 0): the X60's vmadot1 / vmadot2 (f7 0x73, f3 3 / 7: A rows of
 * the register pair vs1|vs1+1 slid by 1 / 2, board probe j19) give the kw = 1, 2 taps from the A pair of kw = 0, so no
 * im2col: per (kh, slab) two A pairs (pixels x0 .. x0+7, x0+4 .. x0+11 of one input row, one 8-channel slab) and 12 B tiles
 * (3 kw x 4 n-tiles) feed 24 vmadots into the 8 accumulators of a 2 x 4 block. The input is transposed once per conv into
 * slab rows Xs[y][s][x][8] (a - 128); weights [nb][kh][s][kw][4][4][8]. Exact int32 sums: byte-equal to the reference. */
#define W8(f3, f7, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n\t"
#define SLIDE_TAP(f3, f7, b0, b1, b2, b3) W8(f3, f7, 8, 24, b0) W8(f3, f7, 10, 24, b1) W8(f3, f7, 12, 24, b2) W8(f3, f7, 14, 24, b3) \
                                          W8(f3, f7, 16, 26, b0) W8(f3, f7, 18, 26, b1) W8(f3, f7, 20, 26, b2) W8(f3, f7, 22, 26, b3)
static inline void q8_slide_kh(const int8_t *a, size_t astr, const int8_t *b, long ns, int first)
{
    if (first) __asm__ volatile("vsetvli t0, zero, e32, m8, ta, ma\n vmv.v.i v8, 0\n vmv.v.i v16, 0\n" ::: "t0", "v8", "v9", "v10", "v11", "v12",
                                "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
    __asm__ volatile(
        "vsetvli t0, zero, e8, m1, ta, ma\n\t"
        "1:\n\t vl2re8.v v24, (%[a])\n\t addi t1, %[a], 32\n\t vl2re8.v v26, (t1)\n\t"
        "vl4re8.v v0, (%[b])\n\t addi t1, %[b], 128\n\t vl4re8.v v4, (t1)\n\t addi t1, %[b], 256\n\t vl4re8.v v28, (t1)\n\t"
        SLIDE_TAP(3, 0x71, 0, 1, 2, 3) SLIDE_TAP(3, 0x73, 4, 5, 6, 7) SLIDE_TAP(7, 0x73, 28, 29, 30, 31)
        "add %[a], %[a], %[as]\n\t addi %[b], %[b], 384\n\t addi %[n], %[n], -1\n\t bnez %[n], 1b\n\t"
        : [a] "+r"(a), [b] "+r"(b), [n] "+r"(ns)
        : [as] "r"(astr)
        : "t0", "t1", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}
static inline void q8_slide_store(int32_t *cb)
{
    __asm__ volatile("vsetivli zero, 16, e32, m2, ta, ma\n vse32.v v8, (%[c])\n addi t1, %[c], 64\n vse32.v v10, (t1)\n addi t1, t1, 64\n"
                     "vse32.v v12, (t1)\n addi t1, t1, 64\n vse32.v v14, (t1)\n addi t1, t1, 64\n vse32.v v16, (t1)\n addi t1, t1, 64\n"
                     "vse32.v v18, (t1)\n addi t1, t1, 64\n vse32.v v20, (t1)\n addi t1, t1, 64\n vse32.v v22, (t1)\n"
                     :: [c] "r"(cb) : "t1", "memory");
}
int k3_q8_slide = -1;                              /* --q8-slide: sliding direct conv for 3x3 s1 p1 convs (-1 auto: on) */
typedef struct { mbpi_graph *g; mbpi_op *op; q8k *d; int8_t *xs, *wsl; int XW, nsl; uint8_t *Y; int opitch, ocoff, opad; } q8s_ctx;
static void q8_slide_tr(void *vc, int64_t y0, int64_t y1, int wid)       /* padded NHWC rows -> slab rows (XOR 0x80) */
{
    (void)wid;
    q8s_ctx *x = vc;
    mbpi_graph *g = x->g;
    const mbpi_op *op = x->op;
    const uint8_t *X = TD(op->in[0]);
    const int C = IP(4), IWp = IP(3) + 2 * IP(5);
    for (int64_t y = y0; y < y1; y++)
        for (int sl = 0; sl < x->nsl; sl++) {
            uint64_t *dst = (uint64_t *)(x->xs + ((size_t)y * x->nsl + sl) * x->XW * 8);
            const uint8_t *src = X + (size_t)y * IWp * C + (size_t)sl * 8;
            for (int px = 0; px < IWp;) {
                const size_t vl = __riscv_vsetvl_e64m4((size_t)(IWp - px));
                vuint64m4_t v = __riscv_vlse64_v_u64m4((const uint64_t *)(src + (size_t)px * C), C, vl);
                __riscv_vse64_v_u64m4(dst + px, __riscv_vxor_vx_u64m4(v, 0x8080808080808080ull, vl), vl);
                px += (int)vl;
            }
            for (int px = IWp; px < x->XW; px++) dst[px] = 0x8080808080808080ull;
        }
}
static void q8_slide_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    q8s_ctx *x = vc;
    mbpi_graph *g = x->g;
    const mbpi_op *op = x->op;
    const q8k *d = x->d;
    const uint8_t *Sk = op->nin > 1 && op->in[1] >= 0 ? TD(op->in[1]) : NULL;
    const int OH = IP(10), OW = IP(11), N = d->N, OWp = OW + 2 * x->opad, nsl = x->nsl;
    const size_t rowb = (size_t)x->XW * 8, astr = rowb;            /* slab s -> s + 1: next slab row of the same y */
    int32_t *cb = q8_scratch(2, 512 + 64);
    for (int64_t u = u0; u < u1; u++) {
        const int oy = (int)(u % OH), nb = (int)(u / OH);          /* n-block major: the n-block's weights stay in L1 */
        const int8_t *wb = x->wsl + (size_t)nb * 3 * nsl * 384;
        const int n0 = nb * 16, nn = N - n0 < 16 ? N - n0 : 16;
        for (int ox0 = 0; ox0 < OW; ox0 += 8) {
            for (int kh = 0; kh < 3; kh++)
                q8_slide_kh(x->xs + ((size_t)(oy + kh) * nsl) * rowb + (size_t)ox0 * 8, astr, wb + (size_t)kh * nsl * 384, nsl, kh == 0);
            q8_slide_store(cb);
            for (int r = 0; r < 8 && ox0 + r < OW; r++) {
                uint8_t *yp = x->Y + ((size_t)(oy + x->opad) * OWp + ox0 + r + x->opad) * x->opitch + x->ocoff;
                q8_conv_outv(op, d, cb, r / 4, r % 4, yp, Sk, oy, ox0 + r, n0, nn);
            }
        }
    }
}
static int q8_slide_ok(const mbpi_op *op)
{
    return k3_q8_slide != 0 && IP(6) == 3 && IP(7) == 3 && IP(8) == 1 && IP(9) == 1 && IP(5) == 1 && !IP(22) && !(op->ip[24] & 1) &&
           IP(4) % 8 == 0 && IP(10) == IP(2) && IP(11) == IP(3);
}
static int8_t *q8_slide_w(const mbpi_op *op, const q8k *d)  /* [nb][kh][s][kw][4][4][8] from the HMX tiles */
{
    const int C = IP(4), nsl = C / 8, N = d->N, kt = IP(17);
    int8_t *w = q8_xalloc((size_t)d->nblk * 3 * nsl * 384);
    for (int n = 0; n < N; n++)
        for (int kh = 0; kh < 3; kh++)
            for (int kw = 0; kw < 3; kw++)
                for (int c = 0; c < C; c++) {
                    const int nb = n / 16, j = (n % 16) / 4, col = n % 4, sl = c / 8;
                    w[((((size_t)nb * 3 + kh) * nsl + sl) * 3 + kw) * 128 + j * 32 + col * 8 + c % 8] =
                        (int8_t)wtile(op->wp[0], kt, (kh * 3 + kw) * C + c, n);
                }
    return w;
}
static int q8_conv_slide(mbpi_graph *g, mbpi_op *op, uint8_t *Y, int opitch, int ocoff, int opad)
{
    q8k *d = op->s8;
    if (!d->wsl) return 0;
    const int OH = IP(10), IH = IP(2), IWp = IP(3) + 2 * IP(5), nsl = IP(4) / 8;
    const int XW = IWp + 16;
    static __thread int8_t *xs; static __thread size_t nxs;
    const size_t nb = (size_t)(IH + 2) * nsl * XW * 8 + 64;
    if (nxs < nb) { free(xs); xs = aligned_alloc(64, nxs = (nb + 4095) & ~(size_t)4095); }
    q8s_ctx x = {g, op, d, xs, d->wsl, XW, nsl, Y, opitch, ocoff, opad};
    const int nw = mbpi_pool_size();
    if (nw == 1) q8_slide_tr(&x, 0, IH + 2, 0); else mbpi_parallel(IH + 2, 1, q8_slide_tr, &x);
    const int64_t units = (int64_t)OH * d->nblk;
    if (nw == 1) q8_slide_range(&x, 0, units, 0); else mbpi_parallel(units, 1, q8_slide_range, &x);
    return 1;
}
static int q8_conv_ko(mbpi_graph *g, mbpi_op *op, uint8_t *Y, int opitch, int ocoff, int opad);
static void q8_conv_k1(mbpi_graph *g, mbpi_op *op)
{
    q8k *d = op->s8;
    const int OH = IP(10), OW = IP(11), N = IP(12);
    q8c_ctx x = {g, op, d, NULL, IP(13), IP(14), IP(15), OH * OW, k3_q8_mb3 && !d->sfast ? 12 : 8, d->mc, 0, d->nblk};   /* sfast stems: 8-row blocks */
    if (x.R == 12) { x.mc = (int)((size_t)k3_q8_mckb * 1024 / ((size_t)d->ks * 96)); if (x.mc < 1) x.mc = 1; }
    uint8_t *tmp = NULL;
    /* --q8-ng: weight panel of the whole op larger than the budget -> ngr n-groups (groups outer, each group's panel
     * shared in L2 by the harts working on its m-units; the A blocks are gathered once per group) */
    int ngr = 1;
    if (k3_q8_ng > 0 && !(op->ip[24] & 1)) {
        const size_t wb = (size_t)d->nblk * d->ks * 128, bud = (size_t)k3_q8_ng * 1024;
        if (wb > bud) { ngr = (int)((wb + bud - 1) / bud); if (ngr > k3_q8_ngmax || ngr > d->nblk) ngr = 1; }
        if (ngr > 1) x.gper = (d->nblk + ngr - 1) / ngr, ngr = (d->nblk + x.gper - 1) / x.gper;
    }
    const int pf = q8_prof_on();
    uint64_t tp0 = pf ? q8_rt() : 0;
    if (op->ip[24] & 1) {                          /* stem + maxpool: conv into a padded temporary, then pool */
        tmp = q8_scratch(3, (size_t)(OH + 2) * (OW + 2) * N + 64);
        const size_t rb = (size_t)(OW + 2) * N;    /* zero border (the conv writes every interior byte) */
        memset(tmp, 0, rb); memset(tmp + (size_t)(OH + 1) * rb, 0, rb);
        for (int r = 1; r <= OH; r++) { memset(tmp + r * rb, 0, N); memset(tmp + r * rb + (size_t)(OW + 1) * N, 0, N); }
        x.Y = tmp; x.opitch = N; x.ocoff = 0; x.opad = 1;
    } else {
        x.Y = TD(op->out[0]);
        if (q8_conv_slide(g, op, x.Y, x.opitch, x.ocoff, x.opad)) return;
        if (ngr == 1 && q8_conv_ko(g, op, x.Y, x.opitch, x.ocoff, x.opad)) return;
    }
    x.mu = ((OH * OW + x.R - 1) / x.R + x.mc - 1) / x.mc;
    int units = x.mu * ngr;
    if (ngr > 1 && k3_q8_gfork) {                  /* one fork per n-group */
        if (pf) { const uint64_t t = q8_rt(); d->ph[3] += t - tp0; tp0 = t; }
        if (k3_q8_rr == 2 || (k3_q8_rr && mbpi_pool_size() > 1 && mbpi_pool_contig())) { x.rrw = k3_q8_rr == 2 ? 4 : mbpi_pool_size(); x.rrn = x.mu; }
        for (int gi = 0; gi < ngr; gi++) {
            x.gsel = gi + 1;
            if (mbpi_pool_size() == 1 || x.mu < 2) q8_conv_range(&x, 0, x.mu, 0); else mbpi_parallel(x.mu, 1, q8_conv_range, &x);
        }
        if (pf) { d->ph[3] += 0; d->pcalls++; }
        return;
    }
    if (ngr > 1 && (k3_q8_gout == 2 || (k3_q8_gout && mbpi_pool_size() > 1 && mbpi_pool_contig())))   /* 2: force (tests) */ { x.gout = ngr; units = x.mu; }
    if (pf) { const uint64_t t = q8_rt(); d->ph[3] += t - tp0; tp0 = t; }
    if (!x.gout && (k3_q8_rr == 2 || (k3_q8_rr && mbpi_pool_size() > 1 && mbpi_pool_contig()))) { x.rrw = k3_q8_rr == 2 ? 4 : mbpi_pool_size(); x.rrn = units; }
    if (mbpi_pool_size() == 1 || units < 2) q8_conv_range(&x, 0, units, 0); else mbpi_parallel(units, 1, q8_conv_range, &x);
    if (pf) { const uint64_t t = q8_rt(); tp0 = t; }
    if (tmp) q8_pool_k1(tmp, TD(op->out[0]), OW, N, 1, OH / 2, OW / 2, 1);
    if (pf) { d->ph[3] += (q8_rt() - tp0) * (uint64_t)mbpi_pool_size(); d->pcalls++; }
}

/* ---- DCONV (decoder): GEMM rows = (plane, position): one plane (conv1, u8 concat) or lo / hi (conv2, u16), K-outer: per K
 * chunk of kc slabs the A chunk of every row block is gathered (a - 128) into a shared packed buffer, each worker runs its
 * own n-blocks against all row blocks (the weight chunk stays in L1, every weight byte is read once) into int32 tiles
 * kept per (n-block, row block); after the last chunk the fp32 epilogue of q8_ref_dconv. */
typedef struct { mbpi_graph *g; mbpi_op *op; q8k *d; int M, R, mblk, k0, kc; int8_t *ach; int32_t *part; const float *Gc; int RB, nw, rrw; } q8d_ctx;
/* nw: the caller's mbpi_pool_size(), passed in because the range functions run on the team's worker threads, where
 * mbpi_cur_team (thread-local) is not set inside a walker team (hw-suite H9f fix 3bb6b9a5, ported) */
/* RB: rows per A block of the K-outer GEMMs (8: 2 x 4 kloop, 12: 3 x 4 kloop3, --q8-dmb3); tiles per (n-block, row block) RB * 16 int32 */
int k3_q8_dmb3 = 1;                                /* default on: j24 */
static void q8_dconv_row(const mbpi_op *op, const uint8_t *X, int m, int8_t *row, int kb0, int kb1)
{
    const int IW = IP(3), C = IP(4), pin = IP(5), KW = IP(7), P = IP(8), OW = IP(10), IWp = IW + 2 * pin;
    const int oy = m / OW, ox = m % OW, KK = IP(6) * KW * C;
    for (int k = kb0; k < kb1;) {
        if (k >= KK) { memset(row + (k - kb0), 0x80, (size_t)(kb1 - k)); break; }
        const int kh = k / (KW * C), rem = k % (KW * C);
        int run = KW * C - rem;                    /* (kw, c) of one kernel row are contiguous bytes */
        if (run > kb1 - k) run = kb1 - k;
        q8_cpx(row + (k - kb0), X + ((size_t)(oy - P + kh + pin) * IWp + (ox - P + pin)) * C + rem, run);
        k += run;
    }
}
static void q8_dprod_range(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    q8d_ctx *x = vc;
    mbpi_graph *g = x->g;
    const mbpi_op *op = x->op;
    const int kb0 = x->k0 * 8, kb1 = (x->k0 + x->kc) * 8, kb = kb1 - kb0;
    const int RB = x->RB;
    if (k3_q8_dgat && IP(4) % 8 == 0) {            /* --q8-dgat: direct packed gather (rows of both planes, offsets from plane 0) */
        const int IW = IP(3), C = IP(4), pin = IP(5), KW = IP(7), P = IP(8), OW = IP(10), IWp = IW + 2 * pin, KK = IP(6) * KW * C;
        const uint8_t *X0 = TD(op->in[0]);
        for (int64_t b_ = b0; b_ < b1; b_++) {
            const int64_t b = x->rrw > 1 ? q8_rr(b_, x->mblk, x->rrw) : b_;
            uint64_t offs[16];
            for (int r = 0; r < RB; r++) {
                const int R = (int)b * RB + r < x->R ? (int)b * RB + r : 0, pl = R / x->M, m = R % x->M, oy = m / OW, ox = m % OW;
                offs[r] = (uint64_t)((const uint8_t *)TD(op->in[pl]) - X0) + ((uint64_t)(oy - P + pin) * IWp + (uint64_t)(ox - P + pin)) * C;
            }
            q8_gat(X0, offs, RB, C, KW, IWp, KK, x->k0, x->k0 + x->kc, x->ach + (size_t)b * x->kc * RB * 8);
        }
        return;
    }
    int8_t *rows = q8_scratch(0, (size_t)RB * kb + 64);
    for (int64_t b_ = b0; b_ < b1; b_++) {
        const int64_t b = x->rrw > 1 ? q8_rr(b_, x->mblk, x->rrw) : b_;
        for (int r = 0; r < RB; r++) {
            const int R = (int)b * RB + r;         /* row = plane * M + position */
            if (R >= x->R) { memset(rows + (size_t)r * kb, 0x80, (size_t)kb); continue; }
            const int pl = R / x->M, m = R % x->M;
            q8_dconv_row(op, TD(op->in[pl]), m, rows + (size_t)r * kb, kb0, kb1);
        }
        if (RB == 8) q8_pack8(rows, kb, x->ach + (size_t)b * x->kc * 64);
        else q8_packr(rows, kb, x->ach + (size_t)b * x->kc * RB * 8, RB);
    }
}
static void q8_dgemm_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    q8d_ctx *x = vc;
    const q8k *d = x->d;
    const int nw = x->nw, per = (d->nblk + nw - 1) / nw;
    for (int64_t u = u0; u < u1; u++) {
        const int nb0 = (int)u * per, nb1 = nb0 + per < d->nblk ? nb0 + per : d->nblk;
        const int RB = x->RB, TL = RB * 16;
        int32_t *cb = q8_scratch(2, 768 + 64);
        for (int nb = nb0; nb < nb1; nb++) {
            const int8_t *B = d->wp + ((size_t)nb * d->ks + x->k0) * 128;
            /* --q8-dpf: prefetch.r the next B chunk (next n-block, or the first n-block's next K chunk) spread over the m-blocks */
            const int8_t *Bn = NULL;
            int pl = 0, pper = 0;
            if (k3_q8_dpf) {
                if (nb + 1 < nb1) Bn = d->wp + ((size_t)(nb + 1) * d->ks + x->k0) * 128, pl = x->kc * 2;
                else if (x->k0 + x->kc < d->ks) { const int kn = d->ks - x->k0 - x->kc < x->kc ? d->ks - x->k0 - x->kc : x->kc;
                    Bn = d->wp + ((size_t)nb0 * d->ks + x->k0 + x->kc) * 128, pl = kn * 2; }
                pper = (pl + x->mblk - 1) / x->mblk;
            }
            for (int b = 0; b < x->mblk; b++) {
                int32_t *pt = x->part + ((size_t)nb * x->mblk + b) * TL;
                for (int l = b * pper; Bn && l < pl && l < (b + 1) * pper; l++) __builtin_prefetch(Bn + (size_t)l * 64, 0, 3);
                if (RB == 12) q8_kloop3(x->ach + (size_t)b * x->kc * 96, B, x->kc, cb);
                else q8_kloop(x->ach + (size_t)b * x->kc * 64, B, x->kc, cb);
                for (int e = 0; e < TL;) {         /* accumulate the chunk's tiles */
                    const size_t vl = __riscv_vsetvl_e32m8((size_t)(TL - e));
                    vint32m8_t v = __riscv_vle32_v_i32m8(cb + e, vl);
                    if (x->k0) v = __riscv_vadd_vv_i32m8(v, __riscv_vle32_v_i32m8(pt + e, vl), vl);
                    __riscv_vse32_v_i32m8(pt + e, v, vl);
                    e += (int)vl;
                }
            }
        }
    }
}
static int32_t q8_tile_acc(const int32_t *part, int mblk, int R, int n, int RB)   /* row R, channel n from the int32 tiles */
{
    const int b = R / RB, r = R % RB, i = r / 4, rr = r % 4, nb = n / 16, j = (n % 16) / 4, c = n % 4;
    return part[((size_t)nb * mblk + b) * RB * 16 + (i * 4 + j) * 16 + rr * 4 + c];
}
static void q8_depi_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    q8d_ctx *x = vc;
    mbpi_graph *g = x->g;
    const mbpi_op *op = x->op;
    const q8k *d = x->d;
    const int in16 = IP(1), OH = IP(9), OW = IP(10), N = IP(11), goal = IP(14);
    const float *cs = (const float *)((const uint8_t *)op->wp[0] + op->ip[31]), *sA = cs, *b = cs + N;
    const float inv = (float)op->fp[0];
    uint8_t *Yl = TD(op->out[0]), *Yh = TD(op->out[1]);
    if (k3_q8_depiv && N % 16 == 0) {             /* --q8-depiv: the same fp32 steps on 16 channels per vector op (no FMA) */
        if (!q8_eidx[1]) for (int e = 0; e < 16; e++) q8_eidx[e] = (uint32_t)((e / 4) * 64 + (e % 4) * 4);
        const size_t vl = __riscv_vsetvl_e32m2(16);
        const vuint32m2_t ix = __riscv_vle32_v_u32m2(q8_eidx, vl);
        const int RB = x->RB;
        for (int64_t m = m0; m < m1; m++) {
            const int oy = (int)m / OW, ox = (int)m % OW;
            const int cls = (oy == 0 ? 0 : oy == OH - 1 ? 2 : 1) * 3 + (ox == 0 ? 0 : ox == OW - 1 ? 2 : 1);
            const int bl = (int)m / RB, rl = (int)m % RB, bh = (x->M + (int)m) / RB, rh = (x->M + (int)m) % RB;
            for (int n0 = 0; n0 < N; n0 += 16) {
                const int nb = n0 / 16;
                const vint32m2_t corr = __riscv_vle32_v_i32m2(d->corr + n0, vl);
                const int32_t *tl = x->part + ((size_t)nb * x->mblk + bl) * RB * 16 + (rl / 4) * 64 + (rl % 4) * 4;
                const vint32m2_t al = __riscv_vadd_vv_i32m2(__riscv_vluxei32_v_i32m2(tl, ix, vl), corr, vl);
                vfloat32m2_t y;
                if (in16) {
                    const int32_t *th = x->part + ((size_t)nb * x->mblk + bh) * RB * 16 + (rh / 4) * 64 + (rh % 4) * 4;
                    const vint32m2_t ah = __riscv_vadd_vv_i32m2(__riscv_vluxei32_v_i32m2(th, ix, vl), corr, vl);
                    vfloat32m2_t t = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_x_v_f32m2(ah, vl), 256.0f, vl);
                    t = __riscv_vfadd_vv_f32m2(t, __riscv_vfcvt_f_x_v_f32m2(al, vl), vl);
                    t = __riscv_vfmul_vv_f32m2(t, __riscv_vle32_v_f32m2(sA + n0, vl), vl);
                    y = __riscv_vfadd_vv_f32m2(t, __riscv_vle32_v_f32m2(b + n0, vl), vl);
                } else {
                    y = __riscv_vfmul_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(al, vl), __riscv_vle32_v_f32m2(sA + n0, vl), vl);
                    y = __riscv_vfadd_vv_f32m2(y, __riscv_vle32_v_f32m2(goal ? x->Gc + cls * N + n0 : b + n0, vl), vl);
                }
                /* rq16: !(y > 0) -> 0; u = y * inv + 0.5 (two roundings); u >= 65535 -> 65535; else trunc */
                const vbool16_t pos = __riscv_vmfgt_vf_f32m2_b16(y, 0.0f, vl);
                vfloat32m2_t u = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(y, inv, vl), 0.5f, vl);
                u = __riscv_vfmin_vf_f32m2(u, 65535.0f, vl);
                vuint32m2_t qv = __riscv_vfcvt_rtz_xu_f_v_u32m2(u, vl);
                qv = __riscv_vmerge_vxm_u32m2(qv, 0, __riscv_vmnot_m_b16(pos, vl), vl);
                const vuint16m1_t q16 = __riscv_vncvt_x_x_w_u16m1(qv, vl);
                __riscv_vse8_v_u8mf2(Yl + m * N + n0, __riscv_vncvt_x_x_w_u8mf2(q16, vl), vl);
                __riscv_vse8_v_u8mf2(Yh + m * N + n0, __riscv_vnsrl_wx_u8mf2(q16, 8, vl), vl);
            }
        }
        return;
    }
    for (int64_t m = m0; m < m1; m++) {
        const int oy = (int)m / OW, ox = (int)m % OW;
        const int cls = (oy == 0 ? 0 : oy == OH - 1 ? 2 : 1) * 3 + (ox == 0 ? 0 : ox == OW - 1 ? 2 : 1);
        for (int n = 0; n < N; n++) {
            const int32_t al = q8_tile_acc(x->part, x->mblk, (int)m, n, x->RB) + d->corr[n];
            float y;
            if (in16) {
                const int32_t ah = q8_tile_acc(x->part, x->mblk, x->M + (int)m, n, x->RB) + d->corr[n];
                float t = (float)ah * 256.0f;
                t = t + (float)al;
                t = t * sA[n];
                y = t + b[n];
            } else {
                y = (float)al * sA[n];
                y = y + (goal ? x->Gc[cls * N + n] : b[n]);
            }
            const uint32_t qv = rq16(y, inv);
            Yl[m * N + n] = (uint8_t)(qv & 255);
            Yh[m * N + n] = (uint8_t)(qv >> 8);
        }
    }
}
int k3_q8_dpf = 0;                                 /* --q8-dpf 1: prefetch.r of the next weight chunk in the K-outer GEMMs */
int k3_q8_dkb = 256;                               /* (default 256: j22 / j24) --q8-dkb: shared A chunk (KB) of the decoder's K-outer GEMM */
static uint64_t q8_pt[3][3], q8_pn[3];             /* K3_Q8_PROF: [dconv1, dconv2, conv K-outer][gather, GEMM, epilogue] ns */
static uint64_t q8_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static void q8_dconv_k1(mbpi_graph *g, mbpi_op *op)
{
    q8k *d = op->s8;
    const int in16 = IP(1), OH = IP(9), OW = IP(10), N = IP(11), goal = IP(14);
    const int RB = k3_q8_dmb3 ? 12 : 8;
    const int M = OH * OW, R = (in16 ? 2 : 1) * M, mblk = (R + RB - 1) / RB;
    int kc = (int)((size_t)k3_q8_dkb * 1024 / ((size_t)mblk * RB * 8));
    if (kc < 8) kc = 8;
    if (kc > d->ks) kc = d->ks;
    static __thread int8_t *ach; static __thread size_t nach;
    static __thread int32_t *part; static __thread size_t npart;
    const size_t na = (size_t)mblk * kc * RB * 8 + 64, np = sizeof(int32_t) * (size_t)d->nblk * mblk * RB * 16 + 64;
    if (nach < na) { free(ach); ach = aligned_alloc(64, nach = (na + 4095) & ~(size_t)4095); }
    if (npart < np) { free(part); part = aligned_alloc(64, npart = (np + 4095) & ~(size_t)4095); }
    float *Gc = NULL;
    if (goal) {
        const float *cs = (const float *)((const uint8_t *)op->wp[0] + op->ip[31]), *Bc = cs + N, *Ac = cs + N + 9 * N;
        const float *gg = TD(op->in[2]);
        Gc = q8_scratch(3, sizeof(float) * 9 * N + 64);
        for (int c = 0; c < 9; c++)
            for (int n = 0; n < N; n++) {
                float v = Bc[c * N + n] + Ac[(c * 3 + 0) * N + n] * gg[0];
                v = v + Ac[(c * 3 + 1) * N + n] * gg[1];
                v = v + Ac[(c * 3 + 2) * N + n] * gg[2];
                Gc[c * N + n] = v;
            }
    }
    q8d_ctx x = {g, op, d, M, R, mblk, 0, 0, ach, part, Gc, RB, 0};
    const int nw = mbpi_pool_size(), pf = q8_prof_on(), pi = in16 ? 1 : 0;
    x.nw = nw;
    if (k3_q8_rr == 2 || (k3_q8_rr && nw > 1 && mbpi_pool_contig())) x.rrw = k3_q8_rr == 2 ? 4 : nw;   /* 2: forced (tests) */
    uint64_t t0 = pf ? q8_ns() : 0, t1;
    for (int k0 = 0; k0 < d->ks; k0 += kc) {
        x.k0 = k0; x.kc = d->ks - k0 < kc ? d->ks - k0 : kc;
        if (nw == 1) q8_dprod_range(&x, 0, mblk, 0); else mbpi_parallel(mblk, 1, q8_dprod_range, &x);
        if (pf) { t1 = q8_ns(); q8_pt[pi][0] += t1 - t0; t0 = t1; }
        if (nw == 1) q8_dgemm_range(&x, 0, 1, 0); else mbpi_parallel(nw, 1, q8_dgemm_range, &x);
        if (pf) { t1 = q8_ns(); q8_pt[pi][1] += t1 - t0; t0 = t1; }
    }
    if (nw == 1) q8_depi_range(&x, 0, M, 0); else mbpi_parallel(M, 1, q8_depi_range, &x);
    if (pf) { q8_pt[pi][2] += q8_ns() - t0; q8_pn[pi]++; }
}

/* ---- CONV K-outer (small M, large weights: ViPlanner layers 3-4): the decoder's chunked GEMM with the conv's K-range row
 * gather and output stage */
static void q8_conv_rowk(const mbpi_op *op, const uint8_t *X, int m, int8_t *row, int kb0, int kb1)
{
    const int C = IP(4), pin = IP(5), KH = IP(6), KW = IP(7), S = IP(8), P = IP(9), IW = IP(3), OW = IP(11), st32 = IP(22);
    const int IWp = IW + 2 * pin, oy = m / OW, ox = m % OW, seg = st32 ? 32 : KW * C, KK = KH * seg;
    for (int k = kb0; k < kb1;) {
        if (k >= KK) { memset(row + (k - kb0), 0x80, (size_t)(kb1 - k)); break; }
        const int kh = k / seg, rem = k % seg;
        if (rem >= KW * C) { const int run = seg - rem < kb1 - k ? seg - rem : kb1 - k; memset(row + (k - kb0), 0x80, (size_t)run); k += run; continue; }
        int run = KW * C - rem;
        if (run > kb1 - k) run = kb1 - k;
        q8_cpx(row + (k - kb0), X + ((size_t)(oy * S - P + kh + pin) * IWp + (ox * S - P + pin)) * C + rem, run);
        k += run;
    }
}
static void q8_cprod_range(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    q8d_ctx *x = vc;
    mbpi_graph *g = x->g;
    const mbpi_op *op = x->op;
    const int kb0 = x->k0 * 8, kb1 = (x->k0 + x->kc) * 8, kb = kb1 - kb0;
    const int RB = x->RB;
    if (k3_q8_dgat && !IP(22) && IP(4) % 8 == 0) {     /* --q8-dgat: direct packed gather of the chunk's slabs */
        const int C = IP(4), pin = IP(5), KW = IP(7), S = IP(8), P = IP(9), IWp = IP(3) + 2 * pin, OW = IP(11), KK = IP(6) * KW * C;
        for (int64_t b_ = b0; b_ < b1; b_++) {
            const int64_t b = x->rrw > 1 ? q8_rr(b_, x->mblk, x->rrw) : b_;
            uint64_t offs[16];
            for (int r = 0; r < RB; r++) {
                const int m = (int)b * RB + r < x->M ? (int)b * RB + r : 0, oy = m / OW, ox = m % OW;
                offs[r] = ((uint64_t)(oy * S - P + pin) * IWp + (uint64_t)(ox * S - P + pin)) * C;
            }
            q8_gat(TD(op->in[0]), offs, RB, C, KW, IWp, KK, x->k0, x->k0 + x->kc, x->ach + (size_t)b * x->kc * RB * 8);
        }
        return;
    }
    int8_t *rows = q8_scratch(0, (size_t)RB * kb + 64);
    for (int64_t b_ = b0; b_ < b1; b_++) {
        const int64_t b = x->rrw > 1 ? q8_rr(b_, x->mblk, x->rrw) : b_;
        for (int r = 0; r < RB; r++) {
            const int m = (int)b * RB + r;
            if (m >= x->M) memset(rows + (size_t)r * kb, 0x80, (size_t)kb);
            else q8_conv_rowk(op, TD(op->in[0]), m, rows + (size_t)r * kb, kb0, kb1);
        }
        if (RB == 8) q8_pack8(rows, kb, x->ach + (size_t)b * x->kc * 64);
        else q8_packr(rows, kb, x->ach + (size_t)b * x->kc * RB * 8, RB);
    }
}
typedef struct { q8d_ctx *x; uint8_t *Y; int opitch, ocoff, opad; } q8ce_ctx;
static void q8_cepi_range(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    q8ce_ctx *e = vc;
    q8d_ctx *x = e->x;
    mbpi_graph *g = x->g;
    const mbpi_op *op = x->op;
    const q8k *d = x->d;
    const uint8_t *Sk = op->nin > 1 && op->in[1] >= 0 ? TD(op->in[1]) : NULL;
    const int OW = IP(11), N = d->N, OWp = OW + 2 * e->opad;
    for (int64_t b_ = b0; b_ < b1; b_++) {
        const int64_t b = x->rrw > 1 ? q8_rr(b_, x->mblk, x->rrw) : b_;
        for (int nb = 0; nb < d->nblk; nb++) {
            const int32_t *cb = x->part + ((size_t)nb * x->mblk + b) * x->RB * 16;
            const int n0 = nb * 16, nn = N - n0 < 16 ? N - n0 : 16;
            for (int r = 0; r < x->RB; r++) {
                const int m = (int)b * x->RB + r;
                if (m >= x->M) break;
                const int oy = m / OW, ox = m % OW;
                uint8_t *yp = e->Y + ((size_t)(oy + e->opad) * OWp + ox + e->opad) * e->opitch + e->ocoff;
                q8_conv_outv(op, d, cb, r / 4, r % 4, yp, Sk, oy, ox, n0, nn);
            }
        }
    }
}
int k3_q8_ko = -1;                                 /* --q8-ko: K-outer convs (-1 auto by estimated traffic, 0 off, 1 all) */
static int q8_conv_ko(mbpi_graph *g, mbpi_op *op, uint8_t *Y, int opitch, int ocoff, int opad)
{
    q8k *d = op->s8;
    const int M = IP(10) * IP(11), mblk = (M + 7) / 8;
    int kc = (int)((size_t)k3_q8_dkb * 1024 / ((size_t)mblk * 64));
    if (kc < 8) kc = 8;
    if (kc > d->ks) kc = d->ks;
    const double wb = (double)d->nblk * d->ks * 128, pb = (double)d->nblk * mblk * 512;
    const int units = (mblk + d->mc - 1) / d->mc, nch = (d->ks + kc - 1) / kc;
    const double tA = wb > 128 * 1024 ? units * wb : wb, tB = wb + (nch > 1 ? 2.0 * nch * pb : pb);
    if (!(k3_q8_ko > 0 || (k3_q8_ko < 0 && tB < tA))) return 0;
    /* (the choice above stays on 8-row blocks; --q8-dmb3 then runs 12-row blocks with the same A chunk bytes) */
    const int RB = k3_q8_dmb3 ? 12 : 8, mblkR = (M + RB - 1) / RB;
    if (RB != 8) { kc = (int)((size_t)k3_q8_dkb * 1024 / ((size_t)mblkR * RB * 8)); if (kc < 8) kc = 8; if (kc > d->ks) kc = d->ks; }
    static __thread int8_t *ach; static __thread size_t nach;
    static __thread int32_t *part; static __thread size_t npart;
    const size_t na = (size_t)mblkR * kc * RB * 8 + 64, np = sizeof(int32_t) * (size_t)d->nblk * mblkR * RB * 16 + 64;
    if (nach < na) { free(ach); ach = aligned_alloc(64, nach = (na + 4095) & ~(size_t)4095); }
    if (npart < np) { free(part); part = aligned_alloc(64, npart = (np + 4095) & ~(size_t)4095); }
    q8d_ctx x = {g, op, d, M, M, mblkR, 0, 0, ach, part, NULL, RB, 0};
    const int nw = mbpi_pool_size(), pf = q8_prof_on();
    x.nw = nw;
    if (k3_q8_rr == 2 || (k3_q8_rr && nw > 1 && mbpi_pool_contig())) x.rrw = k3_q8_rr == 2 ? 4 : nw;   /* 2: forced (tests) */
    uint64_t t0 = pf ? q8_ns() : 0, t1;
    for (int k0 = 0; k0 < d->ks; k0 += kc) {
        x.k0 = k0; x.kc = d->ks - k0 < kc ? d->ks - k0 : kc;
        if (nw == 1) q8_cprod_range(&x, 0, mblkR, 0); else mbpi_parallel(mblkR, 1, q8_cprod_range, &x);
        if (pf) { t1 = q8_ns(); q8_pt[2][0] += t1 - t0; t0 = t1; }
        if (nw == 1) q8_dgemm_range(&x, 0, 1, 0); else mbpi_parallel(nw, 1, q8_dgemm_range, &x);
        if (pf) { t1 = q8_ns(); q8_pt[2][1] += t1 - t0; t0 = t1; }
    }
    q8ce_ctx e = {&x, Y, opitch, ocoff, opad};
    if (nw == 1) q8_cepi_range(&e, 0, mblkR, 0); else mbpi_parallel(mblkR, 1, q8_cepi_range, &e);
    if (pf) { q8_pt[2][2] += q8_ns() - t0; q8_pn[2]++; }
    return 1;
}

/* ---- FC (GEMV on the u16 lo / hi planes): one 4-row A tile per slab (rows lo, hi, 0, 0) packed once, workers own n-blocks;
 * the fp32 epilogue of q8_ref_fc */
typedef struct { mbpi_graph *g; mbpi_op *op; q8k *d; int8_t *a; } q8f_ctx;
static inline void q8_kloop1(const int8_t *a, const int8_t *b, long ns, int32_t *cb)   /* 1 x 4: tiles [j][4][4] */
{
    __asm__ volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n"
        "li t0, 32\n vsetvli zero, t0, e8, m1, ta, ma\n"
        "1:\n vle8.v v0, (%[a])\n vle8.v v2, (%[b])\n addi t2, %[b], 32\n vle8.v v3, (t2)\n addi t2, %[b], 64\n vle8.v v4, (t2)\n addi t2, %[b], 96\n vle8.v v5, (t2)\n"
        "q8_vmadot v8, v0, v2\n q8_vmadot v10, v0, v3\n q8_vmadot v12, v0, v4\n q8_vmadot v14, v0, v5\n"
        "addi %[a], %[a], 32\n addi %[b], %[b], 128\n addi %[k], %[k], -1\n bnez %[k], 1b\n"
        "vsetivli zero, 16, e32, m2, ta, ma\n vse32.v v8, (%[c])\n addi t1, %[c], 64\n vse32.v v10, (t1)\n addi t1, t1, 64\n vse32.v v12, (t1)\n addi t1, t1, 64\n vse32.v v14, (t1)\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(ns)
        : [c] "r"(cb)
        : "t0", "t1", "t2", "memory", "v0", "v2", "v3", "v4", "v5", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
}
static void q8_fc_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    q8f_ctx *x = vc;
    mbpi_graph *g = x->g;
    const mbpi_op *op = x->op;
    const q8k *d = x->d;
    const int N = IP(2), Np = IP(3), mode = IP(4);
    const float *cs = (const float *)((const uint8_t *)op->wp[0] + op->ip[31]), *sA = cs, *b = cs + Np;
    const float inv = (float)op->fp[0];
    int32_t *cb = q8_scratch(2, 256 + 64);
    for (int64_t nb = u0; nb < u1; nb++) {
        q8_kloop1(x->a, d->wp + (size_t)nb * d->ks * 128, d->ks, cb);
        for (int n = (int)nb * 16; n < (int)nb * 16 + 16 && n < N; n++) {
            const int j = (n % 16) / 4, c = n % 4;
            const int32_t al = cb[j * 16 + 0 * 4 + c] + d->corr[n], ah = cb[j * 16 + 1 * 4 + c] + d->corr[n];
            float t = (float)ah * 256.0f;
            t = t + (float)al;
            t = t * sA[n];
            const float y = t + b[n];
            if (mode == 1) ((float *)TD(op->out[0]))[n] = y;
            else {
                const uint32_t qv = rq16(y, inv);
                ((uint8_t *)TD(op->out[0]))[n] = (uint8_t)(qv & 255);
                ((uint8_t *)TD(op->out[1]))[n] = (uint8_t)(qv >> 8);
            }
        }
    }
}
static void q8_fc_k1(mbpi_graph *g, mbpi_op *op)
{
    q8k *d = op->s8;
    const int K = IP(1);
    const uint8_t *Xl = TD(op->in[0]), *Xh = TD(op->in[1]);
    int8_t *a = q8_scratch(1, (size_t)d->ks * 32 + 64);
    memset(a, 0x80, (size_t)d->ks * 32);           /* rows 2, 3: a = 0 */
    for (int s = 0; s < d->ks; s++)
        for (int kk = 0; kk < 8; kk++) {
            const int k = s * 8 + kk;
            a[s * 32 + 0 * 8 + kk] = (int8_t)((k < K ? Xl[k] : 0) ^ 0x80);
            a[s * 32 + 1 * 8 + kk] = (int8_t)((k < K ? Xh[k] : 0) ^ 0x80);
        }
    q8f_ctx x = {g, op, d, a};
    if (mbpi_pool_size() == 1 || d->nblk < 2) q8_fc_range(&x, 0, d->nblk, 0); else mbpi_parallel(d->nblk, 1, q8_fc_range, &x);
}

/* ---- IN: fp32 NCHW -> padded NHWC uint8, the reference's (int)clamp(fl(fl(x * inv) + 0.5), 0, 255) per element */
static void q8_in_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    void **cx = vc;
    mbpi_graph *g = cx[0];
    const mbpi_op *op = cx[1];
    const float *x = TD(op->in[0]);
    uint8_t *y = TD(op->out[0]);
    const int C = IP(1), H = IP(2), W = IP(3), p = IP(4), Cs = IP(5), Wp = W + 2 * p;
    const float inv = (float)op->fp[0];
    for (int64_t cr = r0; cr < r1; cr++) {
        const int c = (int)(cr / H), r = (int)(cr % H);
        const float *xr = x + ((size_t)c * H + r) * W;
        uint8_t *yr = y + ((size_t)(r + p) * Wp + p) * Cs + c;
        for (int q = 0; q < W;) {
            const size_t vl = __riscv_vsetvl_e32m8((size_t)(W - q));
            vfloat32m8_t t = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(xr + q, vl), inv, vl);
            t = __riscv_vfadd_vf_f32m8(t, 0.5f, vl);
            t = __riscv_vfmin_vf_f32m8(__riscv_vfmax_vf_f32m8(t, 0.0f, vl), 255.0f, vl);
            const vuint8m2_t u = __riscv_vncvt_x_x_w_u8m2(__riscv_vncvt_x_x_w_u16m4(__riscv_vfcvt_rtz_xu_f_v_u32m8(t, vl), vl), vl);
            if (Cs == 1) __riscv_vse8_v_u8m2(yr + q, u, vl);
            else __riscv_vsse8_v_u8m2(yr + (size_t)q * Cs, Cs, u, vl);
            q += (int)vl;
        }
    }
}
/* (--q8-inseg 1) C = 3, Cs = 4: one pass per row, the 3 quantised channels + a zero 4th byte stored by one segment store
 * (same per-element arithmetic; the reference leaves channel 3 untouched: zero in the plan's input buffer) */
int k3_q8_inseg = 0;
static void q8_in_seg_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    void **cx = vc;
    mbpi_graph *g = cx[0];
    const mbpi_op *op = cx[1];
    const float *x = TD(op->in[0]);
    uint8_t *y = TD(op->out[0]);
    const int H = IP(2), W = IP(3), p = IP(4), Wp = W + 2 * p;
    const float inv = (float)op->fp[0];
    for (int64_t r = r0; r < r1; r++) {
        uint8_t *yr = y + ((size_t)(r + p) * Wp + p) * 4;
        for (int q = 0; q < W;) {
            const size_t vl = __riscv_vsetvl_e32m8((size_t)(W - q));
            vuint8m2x4_t tu = __riscv_vundefined_u8m2x4();
#define Q8_INQ(c) do { vfloat32m8_t t = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(x + ((size_t)(c) * H + r) * W + q, vl), inv, vl); \
                t = __riscv_vfadd_vf_f32m8(t, 0.5f, vl); t = __riscv_vfmin_vf_f32m8(__riscv_vfmax_vf_f32m8(t, 0.0f, vl), 255.0f, vl); \
                tu = __riscv_vset_v_u8m2_u8m2x4(tu, c, __riscv_vncvt_x_x_w_u8m2(__riscv_vncvt_x_x_w_u16m4(__riscv_vfcvt_rtz_xu_f_v_u32m8(t, vl), vl), vl)); } while (0)
            Q8_INQ(0); Q8_INQ(1); Q8_INQ(2);
#undef Q8_INQ
            tu = __riscv_vset_v_u8m2_u8m2x4(tu, 3, __riscv_vmv_v_x_u8m2(0, vl));
            __riscv_vsseg4e8_v_u8m2x4(yr + (size_t)q * 4, tu, vl);
            q += (int)vl;
        }
    }
}
static void q8_in_k1(mbpi_graph *g, mbpi_op *op)
{
    void *cx[2] = {g, op};
    if (k3_q8_inseg && IP(1) == 3 && IP(5) == 4) {
        if (mbpi_pool_size() == 1) q8_in_seg_range(cx, 0, IP(2), 0); else mbpi_parallel(IP(2), 1, q8_in_seg_range, cx);
        return;
    }
    const int64_t n = (int64_t)IP(1) * IP(2);
    if (mbpi_pool_size() == 1) q8_in_range(cx, 0, n, 0); else mbpi_parallel(n, 1, q8_in_range, cx);
}
#endif


/* ---------------------------------------------------------------- (power_b1) AArch64 NEON kernels for the A78C / A55 (VENTUNO Q)
 * Same GEMM view as the K1 kernels: rows = output positions, K = the plan's HMX k index space, N = output channels;
 * uint8 activations enter the signed SDOT as a - 128 (byte XOR 0x80) and every channel gets 128 * sum_k w[k][n] back
 * (corr): exact int32 sums, so the outputs are byte-equal to q8_ref_* (--check). Weights repacked at prepare into
 * [n-block of 8][k4][8 cols][4]; per m-block of 8 positions the gathered rows are packed [k4][8 rows][4] and an 8 x 8
 * SDOT (vdotq_laneq_s32) tile runs per n-block; output stages = the reference arithmetic (q8_conv_out, the DCONV / FC
 * fp32 epilogues). CONV (incl. stem32 and the fused 3x3 s2 maxpool), DCONV (one or two planes) and FC; IN / POOL / UP
 * stay on the reference. Threads: m-blocks over the k3 pool. */
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define Q8_NEON 1
#include <arm_neon.h>
typedef struct { int K, N, nb; int8_t *wp; int32_t *corr; } q8n;
static void *q8n_alloc(size_t n) { void *p = aligned_alloc(64, (n + 127) & ~(size_t)63); memset(p, 0, (n + 127) & ~(size_t)63); return p; }
static q8n *q8n_build(const mbpi_op *op, int sub, int K, int N, int kt)
{
    q8n *d = calloc(1, sizeof(q8n));
    d->K = K; d->N = N; d->nb = (N + 7) / 8;
    d->wp = q8n_alloc((size_t)d->nb * K * 8);
    d->corr = q8n_alloc(sizeof(int32_t) * d->nb * 8);
    for (int n = 0; n < N; n++) {
        int64_t cs = 0;
        for (int k = 0; k < K; k++) {
            int32_t w;
            if (sub == Q8_FC) w = (int32_t)((const uint8_t *)op->wp[0])[((size_t)(n >> 5) * (K / 4) + (k >> 2)) * 128 + (n & 31) * 4 + (k & 3)] - 128;
            else w = wtile(op->wp[0], kt, k, n);
            cs += w;
            d->wp[(((size_t)(n / 8) * (K / 4) + k / 4) * 8 + (n % 8)) * 4 + (k % 4)] = (int8_t)w;
        }
        d->corr[n] = (int32_t)(128 * cs);
    }
    return d;
}
/* 8 x 8 tile: A [k4][8][4], B [k4][8][4] -> c[8 rows][8 cols] (int32, + corr) */
static inline void q8n_tile(const int8_t *A, const int8_t *B, int nk4, const int32_t *corr, int32_t *c, int cpitch)
{
    int32x4_t c00 = vdupq_n_s32(0), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00, c30 = c00, c31 = c00;
    int32x4_t c40 = c00, c41 = c00, c50 = c00, c51 = c00, c60 = c00, c61 = c00, c70 = c00, c71 = c00;
    for (int k = 0; k < nk4; k++) {
        const int8x16_t a0 = vld1q_s8(A), a1 = vld1q_s8(A + 16), b0 = vld1q_s8(B), b1 = vld1q_s8(B + 16);
        c00 = vdotq_laneq_s32(c00, b0, a0, 0); c01 = vdotq_laneq_s32(c01, b1, a0, 0);
        c10 = vdotq_laneq_s32(c10, b0, a0, 1); c11 = vdotq_laneq_s32(c11, b1, a0, 1);
        c20 = vdotq_laneq_s32(c20, b0, a0, 2); c21 = vdotq_laneq_s32(c21, b1, a0, 2);
        c30 = vdotq_laneq_s32(c30, b0, a0, 3); c31 = vdotq_laneq_s32(c31, b1, a0, 3);
        c40 = vdotq_laneq_s32(c40, b0, a1, 0); c41 = vdotq_laneq_s32(c41, b1, a1, 0);
        c50 = vdotq_laneq_s32(c50, b0, a1, 1); c51 = vdotq_laneq_s32(c51, b1, a1, 1);
        c60 = vdotq_laneq_s32(c60, b0, a1, 2); c61 = vdotq_laneq_s32(c61, b1, a1, 2);
        c70 = vdotq_laneq_s32(c70, b0, a1, 3); c71 = vdotq_laneq_s32(c71, b1, a1, 3);
        A += 32; B += 32;
    }
    const int32x4_t r0 = vld1q_s32(corr), r1 = vld1q_s32(corr + 4);
#define Q8N_ST(r, x0, x1) vst1q_s32(c + (r) * cpitch, vaddq_s32(x0, r0)); vst1q_s32(c + (r) * cpitch + 4, vaddq_s32(x1, r1))
    Q8N_ST(0, c00, c01); Q8N_ST(1, c10, c11); Q8N_ST(2, c20, c21); Q8N_ST(3, c30, c31);
    Q8N_ST(4, c40, c41); Q8N_ST(5, c50, c51); Q8N_ST(6, c60, c61); Q8N_ST(7, c70, c71);
#undef Q8N_ST
}
static inline void q8n_cpx(int8_t *d, const uint8_t *s, int n)
{
    int i = 0;
    for (; i + 16 <= n; i += 16) vst1q_s8(d + i, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(s + i), vdupq_n_u8(0x80))));
    for (; i < n; i++) d[i] = (int8_t)(s[i] ^ 0x80);
}
static __thread int8_t *q8n_scr[3];
static __thread size_t q8n_scn[3];
static void *q8n_scratch(int i, size_t n)
{
    if (q8n_scn[i] < n) { free(q8n_scr[i]); q8n_scn[i] = (n + 4095) & ~(size_t)4095; q8n_scr[i] = aligned_alloc(64, q8n_scn[i]); }
    return q8n_scr[i];
}
/* gathered (a - 128) row of output position m: CONV (q8_conv_row's index map) or DCONV (stride 1, plane X) */
static void q8n_row_conv(const mbpi_op *op, const uint8_t *X, int m, int8_t *row, int K)
{
    const int C = IP(4), pin = IP(5), KH = IP(6), KW = IP(7), S = IP(8), P = IP(9), IW = IP(3), OW = IP(11), st32 = IP(22);
    const int IWp = IW + 2 * pin, oy = m / OW, ox = m % OW;
    memset(row, 0x80, (size_t)K);
    for (int kh = 0; kh < KH; kh++) {
        const uint8_t *px = X + ((size_t)(oy * S - P + kh + pin) * IWp + (ox * S - P + pin)) * C;
        q8n_cpx(row + (st32 ? kh * 32 : kh * KW * C), px, KW * C);   /* the KW pixels of a kernel row are adjacent */
    }
}
static void q8n_row_dconv(const mbpi_op *op, const uint8_t *X, int m, int8_t *row, int K)
{
    const int IW = IP(3), C = IP(4), pin = IP(5), KH = IP(6), KW = IP(7), P = IP(8), OW = IP(10), IWp = IW + 2 * pin;
    const int oy = m / OW, ox = m % OW;
    memset(row, 0x80, (size_t)K);
    for (int kh = 0; kh < KH; kh++)
        q8n_cpx(row + kh * KW * C, X + ((size_t)(oy - P + kh + pin) * IWp + (ox - P + pin)) * C, KW * C);
}
/* rows [m0, m0 + 8) of one plane -> acc [8][nb * 8] */
typedef void (*q8n_rowfn)(const mbpi_op *, const uint8_t *, int, int8_t *, int);
static void q8n_block(const mbpi_op *op, const q8n *d, q8n_rowfn rf, const uint8_t *X, int m0, int M, int32_t *acc, int slot)
{
    const int K = d->K, nk4 = K / 4, np = d->nb * 8;
    int8_t *rows = q8n_scratch(slot, (size_t)8 * K), *A = q8n_scratch(2, (size_t)8 * K);
    for (int r = 0; r < 8; r++) {
        if (m0 + r < M) rf(op, X, m0 + r, rows + (size_t)r * K, K);
        else memset(rows + (size_t)r * K, 0, (size_t)K);
    }
    for (int k4 = 0; k4 < nk4; k4++)
        for (int r = 0; r < 8; r++) memcpy(A + (size_t)k4 * 32 + r * 4, rows + (size_t)r * K + k4 * 4, 4);
    for (int nb = 0; nb < d->nb; nb++) q8n_tile(A, d->wp + (size_t)nb * K * 8, nk4, d->corr + nb * 8, acc + nb * 8, np);
}
typedef struct { mbpi_graph *g; mbpi_op *op; uint8_t *Y; int opitch, ocoff, opad; } q8n_cx;
static void q8n_conv_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    q8n_cx *x = vc;
    mbpi_graph *g = x->g; const mbpi_op *op = x->op;
    const q8n *d = op->s8;
    const uint8_t *X = TD(op->in[0]);
    const uint8_t *Sk = op->nin > 1 && op->in[1] >= 0 ? TD(op->in[1]) : NULL;
    const int OH = IP(10), OW = IP(11), N = IP(12), M = OH * OW, OWp = OW + 2 * x->opad, np = d->nb * 8;
    int32_t *A32 = malloc(sizeof(int32_t) * 8 * np);
    for (int64_t u = u0; u < u1; u++) {
        const int m0 = (int)u * 8;
        q8n_block(op, d, q8n_row_conv, X, m0, M, A32, 0);
        for (int r = 0; r < 8 && m0 + r < M; r++) {
            const int m = m0 + r, oy = m / OW, ox = m % OW;
            uint8_t *yp = x->Y + ((size_t)(oy + x->opad) * OWp + ox + x->opad) * x->opitch + x->ocoff;
            q8_conv_out(op, A32 + (size_t)r * np, yp, Sk, oy, ox, 0, N);
        }
    }
    free(A32);
}
static void q8n_conv_to(mbpi_graph *g, mbpi_op *op, uint8_t *Y, int opitch, int ocoff, int opad)
{
    q8n_cx x = {g, op, Y, opitch, ocoff, opad};
    const int64_t units = ((int64_t)IP(10) * IP(11) + 7) / 8;
    if (mbpi_pool_size() == 1 || units < 2) q8n_conv_range(&x, 0, units, 0); else mbpi_parallel(units, 1, q8n_conv_range, &x);
}
static void q8n_conv(mbpi_graph *g, mbpi_op *op)
{
    if (op->ip[24] & 1) {
        const int OH = IP(10), OW = IP(11), N = IP(12);
        uint8_t *tmp = calloc((size_t)(OH + 2) * (OW + 2) * N, 1);
        q8n_conv_to(g, op, tmp, N, 0, 1);
        q8_ref_pool_buf(tmp, TD(op->out[0]), OW, N, 1, OH / 2, OW / 2, 1);
        free(tmp);
        return;
    }
    q8n_conv_to(g, op, TD(op->out[0]), IP(13), IP(14), IP(15));
}
typedef struct { mbpi_graph *g; mbpi_op *op; float *Gc; } q8n_dx;
static void q8n_dconv_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    q8n_dx *x = vc;
    mbpi_graph *g = x->g; const mbpi_op *op = x->op;
    const q8n *d = op->s8;
    const int in16 = IP(1), OH = IP(9), OW = IP(10), N = IP(11), goal = IP(14), M = OH * OW, np = d->nb * 8;
    const uint8_t *Xl = TD(op->in[0]), *Xh = in16 ? TD(op->in[1]) : NULL;
    const float *cs = (const float *)((const uint8_t *)op->wp[0] + op->ip[31]);
    const float *sA = cs, *b = cs + N;
    const float inv = (float)op->fp[0];
    uint8_t *Yl = TD(op->out[0]), *Yh = TD(op->out[1]);
    int32_t *al = malloc(sizeof(int32_t) * 8 * np), *ah = malloc(sizeof(int32_t) * 8 * np);
    for (int64_t u = u0; u < u1; u++) {
        const int m0 = (int)u * 8;
        q8n_block(op, d, q8n_row_dconv, Xl, m0, M, al, 0);
        if (in16) q8n_block(op, d, q8n_row_dconv, Xh, m0, M, ah, 0);
        for (int r = 0; r < 8 && m0 + r < M; r++) {
            const int m = m0 + r, oy = m / OW, ox = m % OW;
            const int cls = (oy == 0 ? 0 : oy == OH - 1 ? 2 : 1) * 3 + (ox == 0 ? 0 : ox == OW - 1 ? 2 : 1);
            const int32_t *pl = al + (size_t)r * np, *ph = ah + (size_t)r * np;
            for (int n = 0; n < N; n++) {
                float y;
                if (in16) {
                    float t = (float)ph[n] * 256.0f;
                    t = t + (float)pl[n];
                    t = t * sA[n];
                    y = t + b[n];
                } else {
                    y = (float)pl[n] * sA[n];
                    y = y + (goal ? x->Gc[cls * N + n] : b[n]);
                }
                const uint32_t qv = rq16(y, inv);
                Yl[(size_t)m * N + n] = (uint8_t)(qv & 255);
                Yh[(size_t)m * N + n] = (uint8_t)(qv >> 8);
            }
        }
    }
    free(al); free(ah);
}
static void q8n_dconv(mbpi_graph *g, mbpi_op *op)
{
    const int N = IP(11), goal = IP(14);
    const float *cs = (const float *)((const uint8_t *)op->wp[0] + op->ip[31]);
    const float *Bc = cs + N, *Ac = cs + N + 9 * N;
    float *Gc = malloc(sizeof(float) * 9 * N);
    if (goal) {
        const float *gg = TD(op->in[2]);
        for (int c = 0; c < 9; c++)
            for (int n = 0; n < N; n++) {
                float v = Bc[c * N + n] + Ac[(c * 3 + 0) * N + n] * gg[0];
                v = v + Ac[(c * 3 + 1) * N + n] * gg[1];
                v = v + Ac[(c * 3 + 2) * N + n] * gg[2];
                Gc[c * N + n] = v;
            }
    }
    q8n_dx x = {g, op, Gc};
    const int64_t units = ((int64_t)IP(9) * IP(10) + 7) / 8;
    if (mbpi_pool_size() == 1 || units < 2) q8n_dconv_range(&x, 0, units, 0); else mbpi_parallel(units, 1, q8n_dconv_range, &x);
    free(Gc);
}
/* FC: GEMV of the two planes (rows 0 / 1 of one m-block) */
static void q8n_row_fc(const mbpi_op *op, const uint8_t *X, int m, int8_t *row, int K) { (void)op; (void)m; q8n_cpx(row, X, K); }
static void q8n_fc(mbpi_graph *g, mbpi_op *op)
{
    const q8n *d = op->s8;
    const int N = IP(2), Np = IP(3), mode = IP(4), np = d->nb * 8;
    const float *cs = (const float *)((const uint8_t *)op->wp[0] + op->ip[31]), *sA = cs, *b = cs + Np;
    const float inv = (float)op->fp[0];
    int32_t *al = malloc(sizeof(int32_t) * 8 * np), *ah = malloc(sizeof(int32_t) * 8 * np);
    q8n_block(op, d, q8n_row_fc, TD(op->in[0]), 0, 1, al, 0);
    q8n_block(op, d, q8n_row_fc, TD(op->in[1]), 0, 1, ah, 0);
    for (int n = 0; n < N; n++) {
        float t = (float)ah[n] * 256.0f;
        t = t + (float)al[n];
        t = t * sA[n];
        const float y = t + b[n];
        if (mode == 1) ((float *)TD(op->out[0]))[n] = y;
        else {
            const uint32_t qv = rq16(y, inv);
            ((uint8_t *)TD(op->out[0]))[n] = (uint8_t)(qv & 255);
            ((uint8_t *)TD(op->out[1]))[n] = (uint8_t)(qv >> 8);
        }
    }
    free(al); free(ah);
}
#endif

void k3_q8_prof_dump(void)
{
#ifdef Q8_IME
    if (!q8_prof_on()) return;
    const char *nm[3] = {"dconv1", "dconv2", "conv_ko"};
    for (int i = 0; i < 3; i++)
        if (q8_pn[i]) printf("Q8PROF %s calls=%llu gather_ms=%.2f gemm_ms=%.2f epi_ms=%.2f (per call)\n", nm[i], (unsigned long long)q8_pn[i],
                             q8_pt[i][0] / 1e6 / q8_pn[i], q8_pt[i][1] / 1e6 / q8_pn[i], q8_pt[i][2] / 1e6 / q8_pn[i]);
    /* m-chunk convs: thread-time (rdtime ticks, 24 MHz on the K1; K3_Q8_TICK_MHZ overrides) summed over the harts, per call */
    const double mhz = getenv("K3_Q8_TICK_MHZ") ? atof(getenv("K3_Q8_TICK_MHZ")) : 24.0;
    for (int i = 0; i < q8_nall; i++) {
        const q8k *d = q8_all[i];
        if (!d->pcalls) continue;
        const double f = 1.0 / (mhz * 1e3 * (double)d->pcalls);
        printf("Q8PH op=%d K=%d N=%d gather=%.3f gemm=%.3f epi=%.3f pool_setup=%.3f thread-ms per call\n", d->opi, d->K, d->N,
               d->ph[0] * f, d->ph[1] * f, d->ph[2] * f, d->ph[3] * f);
    }
#endif
}
/* ---------------------------------------------------------------- prepare / run */
/* consolidated (MERGE_LOG K1): the NEON build (b1-a78c) keeps its own default k3_q8k = -1 (auto); every K1 q8 lever
   (k1-vipl-dconv) is declared for it and for the reference build with the off values, as on the K1 line */
#if defined(Q8_NEON)
int k3_q8k = -1, k3_q8_mckb = 48, k3_q8_vepi = 1, k3_q8_dkb = 160, k3_q8_ko = 0, k3_q8_slide = 0, k3_q8_dense = 0, k3_q8_mb3 = 0;
int k3_q8_ng = 0, k3_q8_ngmax = 4, k3_q8_epi4 = 0, k3_q8_sfast = 0, k3_q8_dpf = 0, k3_q8_dmb3 = 0, k3_q8_inseg = 0, k3_q8_apf = 0, k3_q8_dgat = 0, k3_q8_eclip = 0, k3_q8_depiv = 0, k3_q8_gout = 1, k3_q8_gfork = 1, k3_q8_rr = 1;
#elif !defined(Q8_IME)
int k3_q8k = 0, k3_q8_mckb = 48, k3_q8_vepi = 1, k3_q8_dkb = 160, k3_q8_ko = 0, k3_q8_slide = 0, k3_q8_dense = 0, k3_q8_mb3 = 0;
int k3_q8_ng = 0, k3_q8_ngmax = 4, k3_q8_epi4 = 0, k3_q8_sfast = 0, k3_q8_dpf = 0, k3_q8_dmb3 = 0, k3_q8_inseg = 0, k3_q8_apf = 0, k3_q8_dgat = 0, k3_q8_eclip = 0, k3_q8_depiv = 0, k3_q8_gout = 1, k3_q8_gfork = 1, k3_q8_rr = 1;
#endif
#ifdef Q8_IME
static int q8_slide_ok(const mbpi_op *op);
static int8_t *q8_slide_w(const mbpi_op *op, const q8k *d);
#endif
int k3_q8_prepare(mbpi_graph *g, mbpi_op *op)
{
    (void)g;
#if defined(Q8_NEON)
    if (!k3_q8k) return 0;
    if (IP(0) == Q8_CONV) { op->s8 = q8n_build(op, Q8_CONV, IP(17) * 32, IP(12), IP(17)); return 1; }
    if (IP(0) == Q8_DCONV) { op->s8 = q8n_build(op, Q8_DCONV, IP(13) * 32, IP(11), IP(13)); return 1; }
    if (IP(0) == Q8_FC && IP(1) % 4 == 0) { op->s8 = q8n_build(op, Q8_FC, IP(1), IP(2), 0); return 1; }
    return 0;
#elif !defined(Q8_IME)
    (void)op;
    return 0;
#else
    if (!k3_q8k || __riscv_vlenb() != 32) return 0;
    if (IP(0) == Q8_CONV) {
        if (IP(1) > Q8CV_ADDV || IP(12) > 4096) return 0;
        op->s8 = q8k_build(op, Q8_CONV, IP(17) * 32, IP(12), IP(17));
        if (q8_slide_ok(op)) ((q8k *)op->s8)->wsl = q8_slide_w(op, op->s8);
        ((q8k *)op->s8)->opi = (int)(op - g->ops);
        if (q8_nall < 256) q8_all[q8_nall++] = op->s8;
        return 1;
    }
    if (IP(0) == Q8_DCONV) { op->s8 = q8k_build(op, Q8_DCONV, IP(13) * 32, IP(11), IP(13)); return 1; }
    if (IP(0) == Q8_FC) {
        if (IP(1) % 8) return 0;
        op->s8 = q8k_build(op, Q8_FC, IP(1), IP(2), 0);
        return 1;
    }
    if (IP(0) == Q8_IN) return 1;
    return 0;
#endif
}
void k3_q8_run(mbpi_graph *g, mbpi_op *op)
{
#ifdef Q8_NEON
    if (IP(0) == Q8_CONV && op->s8) { q8n_conv(g, op); return; }
    if (IP(0) == Q8_DCONV && op->s8) { q8n_dconv(g, op); return; }
    if (IP(0) == Q8_FC && op->s8) { q8n_fc(g, op); return; }
#endif
#ifdef Q8_IME
    if (IP(0) == Q8_CONV && op->s8) { q8_conv_k1(g, op); return; }
    if (IP(0) == Q8_DCONV && op->s8) { q8_dconv_k1(g, op); return; }
    if (IP(0) == Q8_FC && op->s8) { q8_fc_k1(g, op); return; }
    if (IP(0) == Q8_IN) { q8_in_k1(g, op); return; }
#endif
    k3_q8_ref(g, op);
}
