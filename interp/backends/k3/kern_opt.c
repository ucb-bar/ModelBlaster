/* Optimised K3 kernels of the IR runtime.
 *
 * int8 GEMM (linear_dq_s8 / linear3_dq_s8 / linear_dq_add_s8): SpacemiT IME vmadot, C += A . B^T,
 *   tile TM x TK x TN = 8x16x8 on the A100 (vlenb 128), 4x8x4 on the X100 (vlenb 32); the tile shape
 *   follows vlenb at run time, so one code path serves both clusters. 2x4 register blocking (8
 *   accumulator pairs, 6 operand loads per 8 vmadots; the A100 is load-bound, see
 *   artifacts/k3_probes/ime/summary.md). Weights are packed once at load into
 *   [n-block of 4 tiles][k-slab][4][TN x TK]; activations per call into [m-block][k-slab][2][TM x TK].
 *   The int32 accumulators are exact, and the epilogue performs the reference's arithmetic in the
 *   same order and precision: s = (double)row_scale * (double)w_scale (exact), y = (float)(acc * s)
 *   (one RNE rounding), y + bias (fp32), addend + y (fp32). So the result is byte-identical to the
 *   KernelSpec reference C, which the runtime's --check mode verifies op by op.
 * quantize_rows_s8: vector x * col_inv, vfredmax, the scalar scale and reciprocal, vfcvt with
 *   round-to-nearest-max-magnitude (= roundf), clamp; byte-identical to the reference.
 * fp32 kinds: RVV (vector-length agnostic) GEMM for linear / bmm / conv (im2col), row kernels for
 *   softmax / layer_norm / rms_norm, elementwise exp-based kernels (silu_mul, gelu_tanh). These are
 *   held to the fp32 per-slot bound, not to bit-exactness.
 * Every kernel splits its work over the pool (mbpi_parallel). */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* sched_getcpu (the BLIS teams) */
#endif
#include <math.h>
#include <riscv_vector.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mb_interp.h"

#define IN(i) mbpi_ptr(g, op->in[i])
#define OUT(i) mbpi_ptr(g, op->out[i])
#define P(i) (op->ip[i])

#ifndef K3_NO_IME
__asm__(".macro k3_vmadot_s8 vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (3<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x71<<25))\n"
        ".endm\n"
        ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
        " .set v\\n, \\n\n"
        ".endr\n");
#define VMADOT(c, a, b) __asm__ volatile("k3_vmadot_s8 %0, %1, %2" : "+vr"(c) : "vr"(a), "vr"(b))
/* smt.vpack.vv vd, vs1, vs2, 1 (A100 only; SpacemiT binutils encoding f7 0x33, f3 1; probe k3_kernopt3
 * scripts/k3_ime_variants_probe.c): vd|vd+1 = vs1[0:16] vs2[0:16] vs1[16:32] vs2[16:32] ... (16-byte chunks) */
__asm__(".macro k3_vpack16 vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (1<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x33<<25))\n"
        ".endm\n");
#define ZIP16(d, a, b) __asm__ volatile("k3_vpack16 %0, %1, %2" : "=&vr"(d) : "vr"(a), "vr"(b))
/* vmadot traps unless vtype has LMUL 1 (probe: LMUL 2 SIGILL); the grouped operand loads leave e8 m2 / m4 */
#define E8M1(n) __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"((long)(n)))
#endif
int k3_vpack = -1;     /* --vpack 0/1: A100 activation pack through the vpack transpose network (-1 auto: A100) */
int k3_ntl = 0;                /* --ntl (k3_kernopt7 probe): non-temporal hint before the X100 epilogue stores */
int k3_xg = 0, k3_xg_kb = 40;  /* --xg G / --xg-kb (k3_kernopt7: n-block groups of the m-chunk order; see xg_groups) */
int k3_x34 = -1, k3_x34_g = 0, k3_x34_kc = 0, k3_x34_nmin = 0;
int k3_x26 = -1, k3_x26_kc = 32, k3_x26_split = 40, k3_x26_ord = 1, k3_x26_l1 = 64;   /* --x26 (k3_kernopt8, X100 2 x 6 blocking; see gemm_x26_range) */   /* --x34: -1 auto (X100, >= 8 n-blocks), 0 off */   /* --x34 / --x34-g (k3_kernopt7, X100 3 x 4 blocking; see gemm_x34_range) */
int k3_gload = -1;     /* --gload 0/1: K loop operands as one e8 m2 (A) + one e8 m4 (B) load per slab (-1 auto: on) */

/* tile geometry follows the executing thread's cluster (vlenb): thread-local, so two pools on the two
 * clusters can run in one process */
static __thread size_t g_vlenb;
static __thread int TM, TN, TK;
extern int k3_vstore, k3_bpf, k3_mtail;               /* IME tile */

#define NBT 4  /* n-tiles per block */
#define MBT 2  /* m-tiles per block */
static __thread uint16_t g_perm[256];
int k3_vperm = -1;   /* -1: auto (X100 only; vrgather is slow on the A100) */

static void init_tiles(void)
{
    if (g_vlenb) return;
    g_vlenb = __riscv_vlenb();
    TM = TN = (int)(g_vlenb / 16);   /* 8 (A100) / 2... see below */
    if (g_vlenb == 128) { TM = 8; TN = 8; TK = 16; }
    else if (g_vlenb == 32) { TM = 4; TN = 4; TK = 8; }
    else { TM = TN = TK = 0; }
    if (TM) {                    /* [row][tile][pair] <- [tile][row][pair] over one m-tile's NBT tiles */
        const int PR = TN / 2, np = NBT * TM * PR;
        for (int t = 0; t < np; t++) {
            const int r = t / (NBT * PR), q = t % (NBT * PR), j = q / PR, pp = q % PR;
            g_perm[t] = (uint16_t)(j * TM * PR + r * PR + pp);
        }
    }
}

static void *xalloc(size_t n)
{
    void *p = aligned_alloc(64, (n + 127) & ~(size_t)63);
    memset(p, 0, (n + 127) & ~(size_t)63);
    return p;
}

/* per-thread grow-only scratch */
static __thread void *scr_p[8];
static __thread size_t scr_n[8];
static void *scratch(int i, size_t n)
{
    if (scr_n[i] < n) {
        free(scr_p[i]);
        scr_n[i] = (n + 4095) & ~(size_t)4095;
        scr_p[i] = aligned_alloc(64, scr_n[i]);
    }
    return scr_p[i];
}

/* shared (per-op-call) scratch: packed A, row-scale patterns */
static __thread void *sh_p[4];      /* per calling thread: concurrent teams (mb_interp_mm.c) */
static __thread size_t sh_n[4];
static void *shared_scratch(int i, size_t n)
{
    if (sh_n[i] < n) {
        free(sh_p[i]);
        sh_n[i] = (n + 4095) & ~(size_t)4095;
        sh_p[i] = aligned_alloc(64, sh_n[i]);
    }
    return sh_p[i];
}

/* Run small ops on the calling thread: a pool dispatch + barrier costs ~10 us on the A100s, more
 * than a 50 x 720 row op takes. `work` ~ elements touched. */
int k3_par_min = 32768;
/* --rowop-w W: work weight of row reductions and transcendental elementwise ops (layer/rms norm, softmax,
 * quantize_rows_s8, gelu / silu / tanh / softplus / sigmoid and their row op + quantize fusions) in the
 * par_min test: they cost 2-9 ns per element on the X100 (one pass ~0.2 ns), so with the static-split pool
 * (dispatch + barrier 0.3-0.9 us) a 16 x 256 layer norm (15 us single-threaded) pays to split. Row and
 * element splits do not change any result (byte-identical). 1 = the old element-count test. */
int k3_rowop_w = 8;
static void par(int64_t n, int64_t work, mbpi_range_fn fn, void *ctx)
{
    const int nw = mbpi_pool_size();
    if (nw == 1 || work < k3_par_min || n < 2) {
        fn(ctx, 0, n, 0);
        return;
    }
    int64_t grain = (n + 4 * nw - 1) / (4 * nw);
    mbpi_parallel(n, grain < 1 ? 1 : grain, fn, ctx);
}

/* ======================================================================== int8 IME GEMM */

typedef struct {
    int8_t *bp;            /* packed weights */
    int8_t *bp6;           /* --x26 (X100): the weights as [n-pair of 12 tiles][k-slab][2][6][TN x TK], or NULL */
    double *wsp;           /* [nblocks*NBT][TM*TN] w_scale pattern (col = idx % TN) */
    float *wsp32;          /* the same pattern in fp32 (epilogue mode 3) */
    float *bip;            /* [nblocks*NBT][TM*TN] bias pattern, NULL if no bias */
    int N, K, Np, Kp, nblk;
    int N0, N1, N2;        /* output split (linear3) */
    int tm, tk;            /* tile of the preparing cluster */
    int8_t *bpd;           /* --t2-dma: copy of bp in a /dev/ai_dma buffer (physically contiguous), or NULL */
    int dmatry;
} gemm_w;

static int gemm_prepare(mbpi_op *op, int N, int K)
{
    init_tiles();
    if (!TM) return 0;
    if (k3_vstore < 0) k3_vstore = TM == 8;
    gemm_w *w = calloc(1, sizeof(gemm_w));
    const int nbw = NBT * TN;
    w->N = N;
    w->K = K;
    w->Np = (N + nbw - 1) / nbw * nbw;
    w->Kp = (K + TK - 1) / TK * TK;
    w->nblk = w->Np / nbw;
    w->tm = TM; w->tk = TK;
    const int ks = w->Kp / TK, tt = TN * TK;
    const int8_t *src = op->wp[0];
    w->bp = xalloc((size_t)w->Np * w->Kp);
    for (int nb = 0; nb < w->nblk; nb++)
        for (int s = 0; s < ks; s++)
            for (int j = 0; j < NBT; j++) {
                int8_t *d = w->bp + (((size_t)nb * ks + s) * NBT + j) * tt;
                for (int c = 0; c < TN; c++) {
                    const int n = (nb * NBT + j) * TN + c;
                    for (int kk = 0; kk < TK; kk++) {
                        const int k = s * TK + kk;
                        d[c * TK + kk] = (n < N && k < K) ? src[(size_t)n * K + k] : 0;
                    }
                }
            }
#ifndef K3_NO_IME
    if (k3_x26 != 0 && TM == 4 && NBT == 4 && w->nblk % 3 == 0 && w->nblk >= 6) {
        /* n-pair p = n-tiles 12p .. 12p + 11 (3 n-blocks); per slab the two 6-tile halves back to back (384 B), so a K
         * chunk of a pair is contiguous */
        const int npair = w->nblk / 3;
        w->bp6 = xalloc((size_t)w->Np * w->Kp);
        for (int pp = 0; pp < npair; pp++)
            for (int s = 0; s < ks; s++)
                for (int t = 0; t < 12; t++) {
                    const int nt = 12 * pp + t, nb = nt / NBT, j = nt % NBT;
                    memcpy(w->bp6 + (((size_t)pp * ks + s) * 12 + t) * tt, w->bp + (((size_t)nb * ks + s) * NBT + j) * tt, tt);
                }
    }
#endif
    const float *ws = op->wp[2], *bias = op->wp[1];
    const int ntl = w->nblk * NBT, tsz = TM * TN;
    w->wsp = xalloc(sizeof(double) * (size_t)ntl * tsz);
    w->wsp32 = xalloc(sizeof(float) * (size_t)ntl * tsz);
    if (bias) w->bip = xalloc(sizeof(float) * (size_t)ntl * tsz);
    for (int t = 0; t < ntl; t++)
        for (int e = 0; e < tsz; e++) {
            const int n = t * TN + e % TN;
            w->wsp[(size_t)t * tsz + e] = n < N ? (double)ws[n] : 0.0;
            w->wsp32[(size_t)t * tsz + e] = n < N ? ws[n] : 0.0f;
            if (bias) w->bip[(size_t)t * tsz + e] = n < N ? bias[n] : 0.0f;
        }
    op->prep.wpack = w;
    return 1;
}

typedef struct {
    mbpi_graph *g;
    mbpi_op *op;
    gemm_w *w;
    const int8_t *x;
    const float *rs;
    int8_t *ap;            /* packed activations */
    double *rsp;           /* [mtiles][TM*TN] row-scale pattern (row = idx / TN) */
    float *rsp32;          /* [mtiles][TM*TN] the same in fp32, one copy per m-tile (epilogue mode 3) */
    int M, Mp, mblk, ks;
    float *out[3];
    const float *addend;
    int mgroups, mper;
    const k3_epi16 *e16;   /* binary16 output(s) or addend: the block store of kern_f16.c (NULL: all fp32) */
    k3_rowprod_fn prod;    /* fused producer of the (packed) activation rows and their scales (NULL: in memory) */
    void *pctx;
    int x34kc;             /* --x34: K chunk in slabs (0: whole K) */
} gemm_ctx;
/* (k1-vipl --epiz) set by gemm_mc_range around a unit's plain n-block loop: the epilogue may cbo.zero output lines */
static __thread int g_czero;

#ifndef K3_NO_IME
/* A100 (TM 8, TK 16): an m-tile's 8 rows x 128 B (8 k-slabs) -> its 8 [8 x 16] tiles with 8 unit-stride row loads,
 * 12 vpacks (3 rounds of 16-byte zips pairing registers (i, i+4): output register k = tile of k-slab k, see
 * k3_kernopt3 scripts/vpack_net.py) and 8 tile stores; the scalar 64-bit path below moves 1.3 GB/s per core, this
 * 13.5 GB/s (L2) / 4.4 GB/s (DRAM) (k3_kernopt3 results, bench3). Same bytes: byte-identical. */
static const int8_t g_zero128[128] __attribute__((aligned(64)));
/* rows at stride ld, K bytes each (the BLIS pack passes a K chunk of longer rows) */
static void pack_vpack_rows_ld(const int8_t *r0, size_t ld, size_t K, int nrows, int8_t *d0, size_t dstr)
{
    const int8_t *rp[8];
    for (int r = 0; r < 8; r++) rp[r] = r < nrows ? r0 + (size_t)r * ld : NULL;   /* rows past M read zeros */
    const size_t ks = (K + 15) / 16;
    for (size_t kb = 0; kb < K; kb += 128) {
        const size_t rem = K - kb < 128 ? K - kb : 128, vl = __riscv_vsetvl_e8m1(rem);
        /* a short last block: tail-undisturbed loads onto zero registers, so bytes past K are 0 (the padding) */
        vint8m1_t z = __riscv_vmv_v_x_i8m1(0, __riscv_vsetvl_e8m1(128));
#define LR(r) (rp[r] ? __riscv_vle8_v_i8m1_tu(z, rp[r] + kb, vl) : z)
        vint8m1_t a0 = LR(0), a1 = LR(1), a2 = LR(2), a3 = LR(3), a4 = LR(4), a5 = LR(5), a6 = LR(6), a7 = LR(7);
#undef LR
        E8M1(128);                    /* the zips at e8, vl = VLMAX (a short last block left vl < 128) */
        vint8m2_t p0, p1, p2, p3, q0, q1, q2, q3, o0, o1, o2, o3;
        ZIP16(p0, a0, a4); ZIP16(p1, a1, a5); ZIP16(p2, a2, a6); ZIP16(p3, a3, a7);
        ZIP16(q0, __riscv_vget_v_i8m2_i8m1(p0, 0), __riscv_vget_v_i8m2_i8m1(p2, 0));
        ZIP16(q1, __riscv_vget_v_i8m2_i8m1(p0, 1), __riscv_vget_v_i8m2_i8m1(p2, 1));
        ZIP16(q2, __riscv_vget_v_i8m2_i8m1(p1, 0), __riscv_vget_v_i8m2_i8m1(p3, 0));
        ZIP16(q3, __riscv_vget_v_i8m2_i8m1(p1, 1), __riscv_vget_v_i8m2_i8m1(p3, 1));
        ZIP16(o0, __riscv_vget_v_i8m2_i8m1(q0, 0), __riscv_vget_v_i8m2_i8m1(q2, 0));
        ZIP16(o1, __riscv_vget_v_i8m2_i8m1(q0, 1), __riscv_vget_v_i8m2_i8m1(q2, 1));
        ZIP16(o2, __riscv_vget_v_i8m2_i8m1(q1, 0), __riscv_vget_v_i8m2_i8m1(q3, 0));
        ZIP16(o3, __riscv_vget_v_i8m2_i8m1(q1, 1), __riscv_vget_v_i8m2_i8m1(q3, 1));
        int8_t *d = d0 + (kb / 16) * dstr;
        const size_t ns = ks - kb / 16 < 8 ? ks - kb / 16 : 8, v128 = __riscv_vsetvl_e8m1(128);
        __riscv_vse8_v_i8m1(d + 0 * dstr, __riscv_vget_v_i8m2_i8m1(o0, 0), v128);
        if (ns > 1) __riscv_vse8_v_i8m1(d + 1 * dstr, __riscv_vget_v_i8m2_i8m1(o0, 1), v128);
        if (ns > 2) __riscv_vse8_v_i8m1(d + 2 * dstr, __riscv_vget_v_i8m2_i8m1(o1, 0), v128);
        if (ns > 3) __riscv_vse8_v_i8m1(d + 3 * dstr, __riscv_vget_v_i8m2_i8m1(o1, 1), v128);
        if (ns > 4) __riscv_vse8_v_i8m1(d + 4 * dstr, __riscv_vget_v_i8m2_i8m1(o2, 0), v128);
        if (ns > 5) __riscv_vse8_v_i8m1(d + 5 * dstr, __riscv_vget_v_i8m2_i8m1(o2, 1), v128);
        if (ns > 6) __riscv_vse8_v_i8m1(d + 6 * dstr, __riscv_vget_v_i8m2_i8m1(o3, 0), v128);
        if (ns > 7) __riscv_vse8_v_i8m1(d + 7 * dstr, __riscv_vget_v_i8m2_i8m1(o3, 1), v128);
    }
}
void k3_pack_vpack_rows(const int8_t *r0, size_t K, int nrows, int8_t *d0, size_t dstr)
{
    pack_vpack_rows_ld(r0, K, K, nrows, d0, dstr);
}
/* (k3_a100ime) the same network for kern_hime.c's binary16 tiles (an fp16 tile row is 16 bytes) */
void k3_pack_vpack_rows_ld(const int8_t *r0, size_t ld, size_t K, int nrows, int8_t *d0, size_t dstr)
{
    pack_vpack_rows_ld(r0, ld, K, nrows, d0, dstr);
}
#endif

static void build_pats(gemm_ctx *c, int mt);
/* pack k-slabs [sb, sb + nsl) of m-block mb of the int8 activations to dst ([k-slab - sb][MBT][TM x TK]); the
 * whole K (sb 0, nsl ks) is the classic pack, a K chunk the BLIS pack of A~ */
static void pack_a_mb_k(gemm_ctx *c, int64_t mb, int sb, int nsl, int8_t *dst)
{
    const int K = c->w->K, tt = TM * TK, nfull = K / TK;
    const int ks = sb + nsl;                              /* end slab */
    dst -= (size_t)sb * MBT * tt;                         /* slab s lands at dst + (s - sb) * dstr */
    const size_t dstr = (size_t)MBT * tt;                 /* bytes between a row's consecutive slabs */
    /* vector copies when every row starts 8-byte aligned (K % 8 == 0); else byte copies (a 64-bit load at an odd
     * K address is misaligned) */
    const int vec = !(K & 7) && !((uintptr_t)c->x & 7) && (TK == 16 || TK == 8);
    for (int i = 0; i < MBT; i++) {
        const int mt = (int)mb * MBT + i;
        int s0 = sb;                                      /* slabs already packed by the vpack network */
#ifndef K3_NO_IME
        if (TM == 8 && k3_vpack != 0) {            /* every slab and row of the m-tile, padding included */
            const int nr = c->M - mt * TM < 0 ? 0 : c->M - mt * TM > TM ? TM : c->M - mt * TM;
            const size_t k0 = (size_t)sb * TK, kl = (size_t)ks * TK < (size_t)K ? (size_t)ks * TK - k0 : (size_t)K - k0;
            pack_vpack_rows_ld(c->x + (size_t)mt * TM * K + k0, (size_t)K, kl, nr, dst + (size_t)sb * dstr + (size_t)i * tt, dstr);
            s0 = ks;
        }
#endif
        for (int r = 0; r < TM && s0 < ks; r++) {
            const int m = mt * TM + r;
            int8_t *d0 = dst + (size_t)i * tt + r * TK;
            if (m >= c->M) {
                for (int s = sb; s < ks; s++) memset(d0 + s * dstr, 0, TK);
                continue;
            }
            const int8_t *row = c->x + (size_t)m * K;
            int s = s0;
            const int sfull = nfull < ks ? nfull : ks;   /* full slabs of the range */
            if (vec && TK == 8) {                         /* X100: one 64-bit element per slab, strided store
                                                             (board: ViPlanner 8 X100 124 -> 114 ms) */
                while (s < sfull) {
                    size_t vl = __riscv_vsetvl_e64m4(sfull - s);
                    vuint64m4_t v = __riscv_vle64_v_u64m4((const uint64_t *)(row + (size_t)s * 8), vl);
                    __riscv_vsse64_v_u64m4((uint64_t *)(d0 + s * dstr), (ptrdiff_t)dstr, v, vl);
                    s += (int)vl;
                }
            } else {
                /* scalar 64-bit moves, pointer-stepped and unrolled (the A100's strided / segment vector loads
                 * and stores are element-serial: 10-100x slower than this); unaligned rows (K % 8 != 0) use the
                 * core's misaligned 64-bit loads as the original loop did */
                const uint64_t *sp = (const uint64_t *)(row + (size_t)s * TK);
                uint8_t *dp = (uint8_t *)(d0 + (size_t)s * dstr);
                const int w8 = TK / 8;                    /* 64-bit words per slab chunk: 2 (A100) or 1 (X100) */
                if (w8 == 2) {
                    for (; s + 2 <= sfull; s += 2, sp += 4, dp += 2 * dstr) {
                        const uint64_t a = sp[0], b = sp[1], c2 = sp[2], d2 = sp[3];
                        ((uint64_t *)dp)[0] = a; ((uint64_t *)dp)[1] = b;
                        ((uint64_t *)(dp + dstr))[0] = c2; ((uint64_t *)(dp + dstr))[1] = d2;
                    }
                    for (; s < sfull; s++, sp += 2, dp += dstr) { ((uint64_t *)dp)[0] = sp[0]; ((uint64_t *)dp)[1] = sp[1]; }
                } else {
                    for (; s < sfull; s++, sp++, dp += dstr) *(uint64_t *)dp = *sp;
                }
            }
            for (; s < ks; s++) {                         /* tail slab: zero padding past K */
                int8_t *d = d0 + s * dstr;
                const int k0 = s * TK;
                for (int kk = 0; kk < TK; kk++) d[kk] = k0 + kk < K ? row[k0 + kk] : 0;
            }
        }
    }
}
/* the classic pack: every slab, and the m-block's row-scale patterns */
static void pack_a_mb(gemm_ctx *c, int64_t mb, int8_t *dst)
{
    pack_a_mb_k(c, mb, 0, c->ks, dst);
    for (int i = 0; i < MBT; i++) build_pats(c, (int)mb * MBT + i);
}

/* row-scale patterns of m-tile mt (pack_a_mb; alone when the activations arrive packed) */
static void build_pats(gemm_ctx *c, int mt)
{
    const int tsz = TM * TN;
    float *rq = c->rsp32 + (size_t)mt * tsz * 2;          /* two copies: one m4 chunk = 2 tiles */
    if (!c->rsp) {                                         /* (k3_kernopt8) the fp64 pattern only for the epilogue modes
                                                              that read it (0, 2): it was 4 x 16 doubles per m-tile written
                                                              for every GEMM (DA-V2 105840 x 32 -> 1: 57 MB, 3 ms on 8 X100) */
        for (int r = 0; r < TM; r++) {
            const int m = mt * TM + r;
            const float v = m < c->M ? c->rs[m] : 0.0f;  /* (float)(double)rs = rs */
            for (int q = 0; q < TN; q++) rq[r * TN + q] = rq[tsz + r * TN + q] = v;
        }
        return;
    }
    double *rp = c->rsp + (size_t)mt * tsz * NBT;          /* NBT copies: one per n-tile of a block */
    for (int e = 0; e < tsz; e++) {
        const int m = mt * TM + e / TN;
        rp[e] = m < c->M ? (double)c->rs[m] : 0.0;
    }
    for (int j = 1; j < NBT; j++) memcpy(rp + j * tsz, rp, sizeof(double) * tsz);
    for (int e = 0; e < tsz; e++) rq[e] = rq[e + tsz] = (float)rp[e];
}

static void pack_a_range(void *vc, int64_t b0, int64_t b1, int wid)
{
    init_tiles();
    (void)wid;
    gemm_ctx *c = vc;
    for (int64_t mb = b0; mb < b1; mb++) pack_a_mb(c, mb, c->ap + (size_t)mb * c->ks * MBT * TM * TK);
}
static void pats_range(void *vc, int64_t b0, int64_t b1, int wid)    /* pre-packed activations: patterns only */
{
    init_tiles();
    (void)wid;
    gemm_ctx *c = vc;
    for (int64_t mb = b0; mb < b1; mb++) for (int i = 0; i < MBT; i++) build_pats(c, (int)mb * MBT + i);
}

/* write one fp32 tile (row-major TM x TN in `y`) to the outputs. Rows go out as scalar 64-bit copies:
 * on the A100 a short (vl = 8) vle32 / vse32 pair costs ~37 ns per row, a 64-bit ld / sd ~1 ns. */
static inline void copy_row(float *d, const float *s, int n, int even)
{
    if (even) {
        uint64_t *dd = (uint64_t *)d;
        const uint64_t *ss = (const uint64_t *)s;
        for (int i = 0; i < n / 2; i++) dd[i] = ss[i];
    } else {
        uint32_t *dd = (uint32_t *)d;
        const uint32_t *ss = (const uint32_t *)s;
        for (int i = 0; i < n; i++) dd[i] = ss[i];
    }
}

extern int k3_vstore;
static inline void store_tile(gemm_ctx *c, float *y, int mt, int nt)
{
    gemm_w *w = c->w;
    const int n0 = nt * TN;
    if (n0 >= w->N) return;
    float *dst;
    int ld, col;
    if (n0 + TN <= w->N0) { dst = c->out[0]; ld = w->N0; col = n0; }
    else if (n0 >= w->N0 && n0 + TN <= w->N0 + w->N1) { dst = c->out[1]; ld = w->N1; col = n0 - w->N0; }
    else if (n0 >= w->N0 + w->N1 && n0 + TN <= w->N) { dst = c->out[2]; ld = w->N2; col = n0 - w->N0 - w->N1; }
    else dst = NULL;                                       /* tile straddles an output split or N */
    const int rows = c->M - mt * TM < TM ? c->M - mt * TM : TM;
    if (dst && k3_vstore) {        /* vector row copies: no scalar reads of vector-written data (slow on the A100) */
        const size_t vl = __riscv_vsetvl_e32m1(TN);
        for (int r = 0; r < rows; r++) {
            vfloat32m1_t v = __riscv_vle32_v_f32m1(y + r * TN, vl);
            if (c->addend) v = __riscv_vfadd_vv_f32m1(__riscv_vle32_v_f32m1(c->addend + (size_t)(mt * TM + r) * w->N + n0, vl), v, vl);
            __riscv_vse32_v_f32m1(dst + (size_t)(mt * TM + r) * ld + col, v, vl);
        }
        return;
    }
    if (dst) {
        const int even = !(ld & 1) && !(col & 1);
        if (c->addend) {                                   /* gather the addend tile, one vector add */
            float *ab = scratch(2, sizeof(float) * TM * TN);
            const int aeven = !(w->N & 1);
            for (int r = 0; r < rows; r++) copy_row(ab + r * TN, c->addend + (size_t)(mt * TM + r) * w->N + n0, TN, aeven);
            size_t vl = __riscv_vsetvl_e32m2(TM * TN);
            __riscv_vse32_v_f32m2(y, __riscv_vfadd_vv_f32m2(__riscv_vle32_v_f32m2(ab, vl), __riscv_vle32_v_f32m2(y, vl), vl), vl);
        }
        for (int r = 0; r < rows; r++) copy_row(dst + (size_t)(mt * TM + r) * ld + col, y + r * TN, TN, even);
        return;
    }
    for (int r = 0; r < rows; r++) {
        const int m = mt * TM + r;
        const float *yr = y + r * TN;
        for (int e = 0; e < TN; e++) {
            const int n = n0 + e;
            if (n >= w->N) break;
            float v = yr[e];
            if (c->addend) v = c->addend[(size_t)m * w->N + n] + v;
            if (n < w->N0) c->out[0][(size_t)m * w->N0 + n] = v;
            else if (n < w->N0 + w->N1) c->out[1][(size_t)m * w->N1 + n - w->N0] = v;
            else c->out[2][(size_t)m * w->N2 + n - w->N0 - w->N1] = v;
        }
    }
}

/* prefetch.w the output (and prefetch.r the addend) lines this block will write: the A100 stalls ~90 ns
 * on every write-allocate miss of a 32-byte tile row otherwise. Issued before the K loop, so the
 * misses overlap the vmadots. */
int k3_prefetch = 0;   /* measured: no gain on the A100 */
int k3_vstore = -1;
int k3_bpf = 0;        /* --bpf N: prefetch.r the weight stream N k-slabs ahead (first m-block of a unit) */
int k3_mtail = 0;      /* --mtail: one-m-tile K loop when the block's second m-tile is all padding */    /* -1 auto: on for the A100 (TM == 8); --vstore 0/1 */
int k3_cbozero = 1;
int k3_kc_kb = -1;           /* --kc-kb: K chunk of the weights (gemm_blocks_kc); -1 auto, 0 off */
static __thread int g_kc_kb = 32;
int k3_apf = 0;              /* --apf: prefetch.r the next m-block's packed activations during the K loop */
/* ---- A100 TCM (k3_hwchar hwchar_tcm.md): 8 x 384 KiB blocks, block b fast only from CPUs 8 + b's pair; IME
 * operands read from the own pair's TCM run 335 MAC/ns per core and scale to 8 cores (vs 190-240 from L1 / L2 with
 * neighbours sharing the cluster's vector-load path). Each A100 worker maps block (cpu - 8), its own, once; the
 * mapping is direct (/dev/tcm, block i at offset i x 0x60000). No atomics on TCM (they fault). --tcm 0/1/2 */
int k3_tcm = 3;
int k3_tcm_minmb = 16;       /* --tcm-minmb: B n-blocks go to TCM for GEMMs of >= this many m-blocks (board: SmolVLA
                                prefix / step GEMMs, M <= 150, slower with it) and units of >= 2 m-blocks */
#define TCM_BLK ((size_t)0x60000)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/file.h>
#include <sched.h>
#include <unistd.h>
static __thread int8_t *tcm_p;
static __thread int tcm_cpu = -1, tcm_bad;
static int8_t *tcm_get(void)
{
#if defined(K3_NO_IME) || defined(K3_SPIKE)
    return NULL;
#else
    if (!k3_tcm || tcm_bad) return NULL;
    const int cpu = sched_getcpu();
    if (tcm_p && cpu == tcm_cpu) return tcm_p;
    if (tcm_p) { tcm_bad = 1; return NULL; }          /* thread moved: stop using TCM on it */
    if (cpu < 8 || cpu > 15 || TM != 8) { tcm_bad = 1; return NULL; }
    /* one user per block: a process-wide claim (ordinary memory, CAS) and a per-CPU lock file across processes
     * (flock, held for the process lifetime); a thread that loses either does not use TCM */
    static int claimed[8];
    if (__atomic_exchange_n(&claimed[cpu - 8], 1, __ATOMIC_ACQ_REL)) { tcm_bad = 1; return NULL; }
    char lk[256];
    const char *ld = getenv("K3IR_TCM_LOCKDIR");      /* default: the working directory */
    snprintf(lk, sizeof lk, "%s/.k3ir_tcm_cpu%d.lock", ld ? ld : ".", cpu);
    const int lfd = open(lk, O_RDWR | O_CREAT, 0666);
    if (lfd < 0 || flock(lfd, LOCK_EX | LOCK_NB) != 0) { if (lfd >= 0) close(lfd); tcm_bad = 1; return NULL; }
    const int fd = open("/dev/tcm", O_RDWR | O_SYNC);
    if (fd < 0) { tcm_bad = 1; return NULL; }
    void *m = mmap(NULL, TCM_BLK, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)(cpu - 8) * (off_t)TCM_BLK);
    close(fd);
    if (m == MAP_FAILED) { tcm_bad = 1; return NULL; }
    tcm_p = m; tcm_cpu = cpu;
    return tcm_p;
#endif
}
int8_t *k3_tcm_get(void) { return tcm_get(); }
/* (k3_a100ime) TCM for kernels that never ran an int8 GEMM on this thread (tcm_get checks the int8 tile geometry) */
int8_t *k3_tcm_get_any(void) { init_tiles(); return tcm_get(); }
static inline void vcopy8(int8_t *d, const int8_t *s, size_t n)
{
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8m8(n - i);
        __riscv_vse8_v_i8m8(d + i, __riscv_vle8_v_i8m8(s + i, vl), vl);
        i += vl;
    }
}
int k3_t2_ovl = 0, k3_t2_dma = 0;   /* --t2-ovl (board kernopt6: SmolVLA step 14.46 -> 14.76 ms, off), --t2-dma (opt-in probe: slower) */
#if defined(K3_NO_IME) || !defined(MODELBLASTER_PLATFORM_LINUX)
void k3_t2_dma_summary(void) {}
#endif
int k3_t2_parts = 0;          /* --t2-parts H: m-parts per n-group of --gemm-order 2 (0 auto: smallest H whose A part fits next to a B block) */
int k3_gemm_order = -1;      /* -1 auto, 0 n-block order, 1 m-chunk order (gemm_mc_range) */
int k3_mc_kb = -1;           /* --mc-kb: packed activation chunk per worker (KB; -1 auto: A100 48, X100 96, board kernopt5 x3) */
int k3_skip_epilogue;
static inline void prefetch_block(gemm_ctx *c, int mt0, int nt0)
{
    gemm_w *w = c->w;
    for (int j = 0; j < NBT; j++) {
        const int n0 = (nt0 + j) * TN;
        if (n0 >= w->N) break;
        float *dst;
        int ld, col;
        if (n0 < w->N0) { dst = c->out[0]; ld = w->N0; col = n0; }
        else if (n0 < w->N0 + w->N1) { dst = c->out[1]; ld = w->N1; col = n0 - w->N0; }
        else { dst = c->out[2]; ld = w->N2; col = n0 - w->N0 - w->N1; }
        for (int r = 0; r < MBT * TM; r++) {
            const int m = mt0 * TM + r;
            if (m >= c->M) break;
            __asm__ volatile("prefetch.w 0(%0)" ::"r"(dst + (size_t)m * ld + col));
            if (c->addend) __asm__ volatile("prefetch.r 0(%0)" ::"r"(c->addend + (size_t)m * w->N + n0));
        }
    }
}

/* Epilogue of one 2x4 block: the 8 int32 tiles go to an L1 buffer [i][j][TM*TN] (8 stores), the
 * dequantisation runs over the whole block with long vectors (e64 m8), and the fp32 tile rows are
 * copied to the row-major outputs with scalar 64-bit moves: one vector->scalar turnaround per block
 * instead of per tile (the A100 pays ~100+ ns per turnaround and ~10 ns per short vector op). */
/* (k1-vipl) --epik1: fused binary16 epilogue for the X100 / K1 tile geometry (TM = TN = 4, NBT = 4): per m-tile and half
 * block (2 tiles, 32 values) the mode-3 arithmetic in registers (exact (double) rs * (double) ws by a widening fp32
 * multiply, (double) acc by a widening convert, one f64 multiply, the narrowing to fp32, + bias in fp32), then relu
 * (max(y, 0)) and the RNE fp16 conversion of block_store16_fast, and the 8 tile rows (4 halves = 8 bytes each) leave with
 * one indexed store (1) or two strided stores (2), no fp32 / fp16 staging. Same operations on the same values as
 * mode 3 + block_store16_fast: byte-identical. Taken for a single binary16 output without addend / silu, full m-tiles and
 * a whole n-block inside N; anything else falls back. -1 auto: on for the K1 (X60). */
int k3_epik1 = 0;
int k3_f16_epik1(const k3_epi16 *e, const int32_t *cb, const float *rsp32, const float *wq, const float *bq, int mt0, int nt0,
                 int ni, int mode, int czero);
int k3_epiz = 0;
static inline int epi_k1(gemm_ctx *c, const int32_t *cb, int mt0, int nt0, const int ni)
{
    const k3_epi16 *e = c->e16;
    gemm_w *w = c->w;
    if (TM != 4 || TN != 4 || NBT != 4 || !e || e->addend || e->silu || !e->is16[0] || w->N1 || c->op->nout != 1) return 0;
    const int n0 = nt0 * TN, N = e->N;
    if (n0 + NBT * TN > N || (mt0 + ni) * TM > c->M || (N & 3) || ((uintptr_t)e->out[0] & 7)) return 0;
    const int tsz = TM * TN;
    return k3_f16_epik1(e, cb, c->rsp32, w->wsp32 + (size_t)nt0 * tsz, w->bip ? w->bip + (size_t)nt0 * tsz : NULL, mt0, nt0, ni,
                        k3_epik1, g_czero);
}
static inline void block_epilogue_n(gemm_ctx *c, int32_t *cb, int mt0, int nt0, float *yb, const int ni)
{
    gemm_w *w = c->w;
    const int tsz = TM * TN, n4 = NBT * tsz;
    if (k3_skip_epilogue == 1) return;
    if (k3_epik1 && k3_skip_epilogue == 3 && c->e16 && epi_k1(c, cb, mt0, nt0, ni)) return;
    if (k3_skip_epilogue == 5) {
        /* --epi-mode 5 (numerics change, opt-in): fp32 epilogue y = fp32(acc) * fp32(rs * ws) (+ bias), e32 only.
         * Differs from the reference's double-precision dequantisation by ~1-2 fp32 ulp (int32 accumulators
         * above 2^24 round, the scale product rounds); not byte-identical, judged by model accuracy. */
        const float *bp = w->bip ? w->bip + (size_t)nt0 * tsz : NULL, *wq = w->wsp32 + (size_t)nt0 * tsz;
        for (int e = 0; e < n4;) {
            size_t vl = __riscv_vsetvl_e32m4(n4 - e);
            vfloat32m4_t wv = __riscv_vle32_v_f32m4(wq + e, vl), bv;
            if (bp) bv = __riscv_vle32_v_f32m4(bp + e, vl);
            for (int i = 0; i < ni; i++) {
                const float *rq = c->rsp32 + (size_t)(mt0 + i) * tsz * 2;
                vfloat32m4_t sc = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(rq + (e % (2 * tsz)), vl), wv, vl);
                vfloat32m4_t y = __riscv_vfmul_vv_f32m4(__riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4(cb + i * n4 + e, vl), vl), sc, vl);
                if (bp) y = __riscv_vfadd_vv_f32m4(y, bv, vl);
                __riscv_vse32_v_f32m4(yb + i * n4 + e, y, vl);
            }
            e += (int)vl;
        }
    } else if (k3_skip_epilogue == 3 || k3_skip_epilogue == 4) {
        /* exact as above: (double)rs * (double)ws is formed by a widening fp32 multiply (exact: 24 + 24 bits
         * < 53), from fp32 patterns (half the bytes); the column-scale and bias chunks are loaded once for
         * both m-tiles. Byte-identical to the mode-0 epilogue. */
        const float *bp = w->bip ? w->bip + (size_t)nt0 * tsz : NULL, *wq = w->wsp32 + (size_t)nt0 * tsz;
        for (int e = 0; e < n4;) {
            size_t vl = __riscv_vsetvl_e32m4(n4 - e);
            vfloat32m4_t wv = __riscv_vle32_v_f32m4(wq + e, vl), bv;
            if (bp) bv = __riscv_vle32_v_f32m4(bp + e, vl);
            for (int i = 0; i < ni; i++) {
                const float *rq = c->rsp32 + (size_t)(mt0 + i) * tsz * 2;
                vfloat64m8_t sc = __riscv_vfwmul_vv_f64m8(__riscv_vle32_v_f32m4(rq + (e % (2 * tsz)), vl), wv, vl);
                vfloat64m8_t a = __riscv_vfwcvt_f_x_v_f64m8(__riscv_vle32_v_i32m4(cb + i * n4 + e, vl), vl);
                vfloat32m4_t y = __riscv_vfncvt_f_f_w_f32m4(__riscv_vfmul_vv_f64m8(a, sc, vl), vl);
                if (bp) y = __riscv_vfadd_vv_f32m4(y, bv, vl);
                __riscv_vse32_v_f32m4(yb + i * n4 + e, y, vl);
            }
            e += (int)vl;
        }
    } else
    for (int i = 0; i < ni; i++) {
        const int32_t *ci = cb + i * n4;
        const double *rp = c->rsp + (size_t)(mt0 + i) * n4, *wp = w->wsp + (size_t)nt0 * tsz;
        const float *bp = w->bip ? w->bip + (size_t)nt0 * tsz : NULL;
        float *yi = yb + i * n4;
        for (int e = 0; e < n4;) {
            size_t vl = __riscv_vsetvl_e64m8(n4 - e);
            vfloat64m8_t a = __riscv_vfwcvt_f_x_v_f64m8(__riscv_vle32_v_i32m4(ci + e, vl), vl);
            vfloat64m8_t sc = __riscv_vfmul_vv_f64m8(__riscv_vle64_v_f64m8(rp + e, vl), __riscv_vle64_v_f64m8(wp + e, vl), vl);
            vfloat32m4_t y = __riscv_vfncvt_f_f_w_f32m4(__riscv_vfmul_vv_f64m8(a, sc, vl), vl);
            if (bp) y = __riscv_vfadd_vv_f32m4(y, __riscv_vle32_v_f32m4(bp + e, vl), vl);
            __riscv_vse32_v_f32m4(yi + e, y, vl);
            e += (int)vl;
        }
    }
    if (k3_skip_epilogue == 2) return;
    if (k3_skip_epilogue == 4) return;             /* mode 3 math without the stores (timing only) */
    if (c->e16) { k3_f16_block_store(c->e16, yb, ni, mt0, nt0); return; }
    /* Fast store: the block's 4 tiles of one m-tile land in one output as rows of NBT*TN floats (128 B on
     * the A100, 64 B on the X100). One vrgather (e64 pairs) turns [tile][row][col] into [row][tile][col],
     * and each row leaves with one vector store: no per-tile-row short stores, no scalar turnaround. */
    if (k3_vperm > 0 || (k3_vperm < 0 && TM == 4)) {
        const int n0 = nt0 * TN, span = NBT * TN;
        float *dst = NULL;
        int ld = 0, col = 0;
        if (n0 + span <= w->N0) { dst = c->out[0]; ld = w->N0; col = n0; }
        else if (n0 >= w->N0 && n0 + span <= w->N0 + w->N1) { dst = c->out[1]; ld = w->N1; col = n0 - w->N0; }
        else if (n0 >= w->N0 + w->N1 && n0 + span <= w->N) { dst = c->out[2]; ld = w->N2; col = n0 - w->N0 - w->N1; }
        if (dst && !(ld & 1) && !(col & 1) && !(((uintptr_t)dst) & 7)) {
            const int np = n4 / 2;                          /* pairs per m-tile block */
            for (int i = 0; i < ni; i++) {
                size_t vl = __riscv_vsetvl_e64m8(np);
                vuint64m8_t v = __riscv_vle64_v_u64m8((const uint64_t *)(yb + i * n4), vl);
                v = __riscv_vrgatherei16_vv_u64m8(v, __riscv_vle16_v_u16m2(g_perm, vl), vl);
                const int rows = c->M - (mt0 + i) * TM < TM ? c->M - (mt0 + i) * TM : TM;
                float *d0 = dst + (size_t)((mt0 + i) * TM) * ld + col;
                if (c->addend) {
                    __riscv_vse64_v_u64m8((uint64_t *)(yb + i * n4), v, vl);   /* rows now contiguous */
                    for (int r = 0; r < rows; r++) {
                        size_t v2 = __riscv_vsetvl_e32m2(span);
                        vfloat32m2_t y = __riscv_vle32_v_f32m2(yb + i * n4 + r * span, v2);
                        y = __riscv_vfadd_vv_f32m2(__riscv_vle32_v_f32m2(c->addend + (size_t)((mt0 + i) * TM + r) * w->N + n0, v2), y, v2);
                        __riscv_vse32_v_f32m2(d0 + (size_t)r * ld, y, v2);
                    }
                } else if (TM == 8) {                       /* A100: a row is one m1 register (16 pairs) */
                    if (rows > 0) __riscv_vse64_v_u64m1((uint64_t *)(d0 + 0 * (size_t)ld), __riscv_vget_v_u64m8_u64m1(v, 0), 16);
                    if (rows > 1) __riscv_vse64_v_u64m1((uint64_t *)(d0 + 1 * (size_t)ld), __riscv_vget_v_u64m8_u64m1(v, 1), 16);
                    if (rows > 2) __riscv_vse64_v_u64m1((uint64_t *)(d0 + 2 * (size_t)ld), __riscv_vget_v_u64m8_u64m1(v, 2), 16);
                    if (rows > 3) __riscv_vse64_v_u64m1((uint64_t *)(d0 + 3 * (size_t)ld), __riscv_vget_v_u64m8_u64m1(v, 3), 16);
                    if (rows > 4) __riscv_vse64_v_u64m1((uint64_t *)(d0 + 4 * (size_t)ld), __riscv_vget_v_u64m8_u64m1(v, 4), 16);
                    if (rows > 5) __riscv_vse64_v_u64m1((uint64_t *)(d0 + 5 * (size_t)ld), __riscv_vget_v_u64m8_u64m1(v, 5), 16);
                    if (rows > 6) __riscv_vse64_v_u64m1((uint64_t *)(d0 + 6 * (size_t)ld), __riscv_vget_v_u64m8_u64m1(v, 6), 16);
                    if (rows > 7) __riscv_vse64_v_u64m1((uint64_t *)(d0 + 7 * (size_t)ld), __riscv_vget_v_u64m8_u64m1(v, 7), 16);
                } else if (k3_ntl) {                        /* X100, --ntl: Zihintntl NTL.ALL before each row store */
                    for (int r = 0; r < rows && r < 4; r++) {
                        vuint64m2_t vr = r == 0 ? __riscv_vget_v_u64m8_u64m2(v, 0) : r == 1 ? __riscv_vget_v_u64m8_u64m2(v, 1)
                                       : r == 2 ? __riscv_vget_v_u64m8_u64m2(v, 2) : __riscv_vget_v_u64m8_u64m2(v, 3);
                        __asm__ volatile("add x0, x0, x5");
                        __riscv_vse64_v_u64m2((uint64_t *)(d0 + (size_t)r * ld), vr, 8);
                    }
                } else {                                    /* X100: a row is one m2 register pair (8 pairs) */
                    if (rows > 0) __riscv_vse64_v_u64m2((uint64_t *)(d0 + 0 * (size_t)ld), __riscv_vget_v_u64m8_u64m2(v, 0), 8);
                    if (rows > 1) __riscv_vse64_v_u64m2((uint64_t *)(d0 + 1 * (size_t)ld), __riscv_vget_v_u64m8_u64m2(v, 1), 8);
                    if (rows > 2) __riscv_vse64_v_u64m2((uint64_t *)(d0 + 2 * (size_t)ld), __riscv_vget_v_u64m8_u64m2(v, 2), 8);
                    if (rows > 3) __riscv_vse64_v_u64m2((uint64_t *)(d0 + 3 * (size_t)ld), __riscv_vget_v_u64m8_u64m2(v, 3), 8);
                }
            }
            return;
        }
    }
    for (int i = 0; i < ni; i++)
        for (int j = 0; j < NBT; j++) store_tile(c, yb + (i * NBT + j) * tsz, mt0 + i, nt0 + j);
}

static inline void block_epilogue(gemm_ctx *c, int32_t *cb, int mt0, int nt0, float *yb)
{
    block_epilogue_n(c, cb, mt0, nt0, yb, (mt0 + 1) * TM < c->M ? 2 : 1);
}

#ifndef K3_NO_IME
/* --gload: one slab's two A tiles with one e8 m2 load and its four B tiles with one e8 m4 load (2 load instructions
 * per 8 vmadots instead of 6; bench3 L1: A100 245 -> 325 MAC/ns, X100 147 -> 150), then vtype back to m1 for the
 * vmadots. Same operands, same order of accumulation: byte-identical. */
static __thread int g_gl_bigm;     /* the current GEMM has >= 16 m-blocks (set per range call) */
/* auto: A100; X100 for GEMMs of >= 16 m-blocks (board kernopt5 x3: CLIPSeg 4 X100 216.4 -> 209.8 ms with --mc-kb 96, the
 * student's 8-m-block GEMMs 8.43 -> 8.53 ms: off there) */
static inline int use_gload(void) { return k3_gload > 0 || (k3_gload < 0 && (TM == 8 || g_gl_bigm)); }
#define SLAB_GLOAD(AP, BP) do { \
        vint8m2_t A2 = __riscv_vle8_v_i8m2((AP), __riscv_vsetvl_e8m2(2 * tt)); \
        vint8m4_t B4 = __riscv_vle8_v_i8m4((BP), __riscv_vsetvl_e8m4(4 * tt)); \
        vint8m1_t a0 = __riscv_vget_v_i8m2_i8m1(A2, 0), a1 = __riscv_vget_v_i8m2_i8m1(A2, 1); \
        vint8m1_t b0 = __riscv_vget_v_i8m4_i8m1(B4, 0), b1 = __riscv_vget_v_i8m4_i8m1(B4, 1); \
        vint8m1_t b2 = __riscv_vget_v_i8m4_i8m1(B4, 2), b3 = __riscv_vget_v_i8m4_i8m1(B4, 3); \
        E8M1(tt); \
        VMADOT(c00, a0, b0); VMADOT(c10, a1, b0); VMADOT(c01, a0, b1); VMADOT(c11, a1, b1); \
        VMADOT(c02, a0, b2); VMADOT(c12, a1, b2); VMADOT(c03, a0, b3); VMADOT(c13, a1, b3); \
    } while (0)

/* (k3_kernopt4 tried an X100 3 x 4 register blocking over m-tile triples here, --mr3: 12 % slower in situ on the
 * CLIPSeg shapes, K loop alone 100 vs 124 MAC/ns on one core; removed, see results/exhaustion_log.md) */
int k3_mr3 = 0;
/* one MBT x NBT block: K loop on the packed operands, accumulators out, epilogue */
static inline __attribute__((always_inline)) void gemm_block(gemm_ctx *c, const int8_t *abase, const int8_t *bbase,
                                                             int mb, int nb, int pf, int32_t *cbuf, float *ybuf,
                                                             const int8_t *anext)
{
    const int tt = TM * TK, ks = c->ks;
    {
        {
            if (k3_prefetch) prefetch_block(c, mb * MBT, nb * NBT);
            size_t vl32 = __riscv_vsetvl_e32m2(TM * TN);
            vint32m2_t c00 = __riscv_vmv_v_x_i32m2(0, vl32), c01 = c00, c02 = c00, c03 = c00;
            vint32m2_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;
            const int8_t *ap = abase, *bp = bbase;
            const int half = k3_mtail && (mb * MBT + 1) * TM >= c->M;
            const int gl = use_gload();
            if (half) {                 /* second m-tile all padding (e.g. M = 50 on the A100): 4 vmadots per slab */
                for (int s = 0; s < ks; s++, ap += MBT * tt, bp += NBT * tt) {
                    size_t vl8 = __riscv_vsetvl_e8m1(tt);
                    if (pf) for (int o = 0; o < NBT * tt; o += 64) __asm__ volatile("prefetch.r 0(%0)" ::"r"(bp + k3_bpf * NBT * tt + o));
                    vint8m1_t a0 = __riscv_vle8_v_i8m1(ap, vl8);
                    vint8m1_t b0 = __riscv_vle8_v_i8m1(bp, vl8), b1 = __riscv_vle8_v_i8m1(bp + tt, vl8);
                    vint8m1_t b2 = __riscv_vle8_v_i8m1(bp + 2 * tt, vl8), b3 = __riscv_vle8_v_i8m1(bp + 3 * tt, vl8);
                    VMADOT(c00, a0, b0);
                    VMADOT(c01, a0, b1);
                    VMADOT(c02, a0, b2);
                    VMADOT(c03, a0, b3);
                }
            }
            for (int s = half ? ks : 0; s < ks; s++, ap += MBT * tt, bp += NBT * tt) {
                size_t vl8 = __riscv_vsetvl_e8m1(tt);
                if (pf) for (int o = 0; o < NBT * tt; o += 64) __asm__ volatile("prefetch.r 0(%0)" ::"r"(bp + k3_bpf * NBT * tt + o));
                if (anext) for (int o = 0; o < MBT * tt; o += 64) __asm__ volatile("prefetch.r 0(%0)" ::"r"(anext + (size_t)s * MBT * tt + o));
                if (gl) { SLAB_GLOAD(ap, bp); continue; }
                vint8m1_t a0 = __riscv_vle8_v_i8m1(ap, vl8), a1 = __riscv_vle8_v_i8m1(ap + tt, vl8);
                vint8m1_t b0 = __riscv_vle8_v_i8m1(bp, vl8), b1 = __riscv_vle8_v_i8m1(bp + tt, vl8);
                VMADOT(c00, a0, b0);
                VMADOT(c10, a1, b0);
                VMADOT(c01, a0, b1);
                VMADOT(c11, a1, b1);
                vint8m1_t b2 = __riscv_vle8_v_i8m1(bp + 2 * tt, vl8), b3 = __riscv_vle8_v_i8m1(bp + 3 * tt, vl8);
                VMADOT(c02, a0, b2);
                VMADOT(c12, a1, b2);
                VMADOT(c03, a0, b3);
                VMADOT(c13, a1, b3);
            }
            const int mt = mb * MBT, nt = nb * NBT, tsz = TM * TN;
            {
                size_t vl = __riscv_vsetvl_e32m2(tsz);
                __riscv_vse32_v_i32m2(cbuf + 0 * tsz, c00, vl);
                __riscv_vse32_v_i32m2(cbuf + 1 * tsz, c01, vl);
                __riscv_vse32_v_i32m2(cbuf + 2 * tsz, c02, vl);
                __riscv_vse32_v_i32m2(cbuf + 3 * tsz, c03, vl);
                __riscv_vse32_v_i32m2(cbuf + 4 * tsz, c10, vl);
                __riscv_vse32_v_i32m2(cbuf + 5 * tsz, c11, vl);
                __riscv_vse32_v_i32m2(cbuf + 6 * tsz, c12, vl);
                __riscv_vse32_v_i32m2(cbuf + 7 * tsz, c13, vl);
            }
            block_epilogue(c, cbuf, mt, nt, ybuf);
        }
    }
}

/* k1-opt2 --ktouch (X60): the K1 has no data prefetch (prefetch.r is a no-op), so the first m-block's pass over a cold
 * weight chunk waits on DRAM line by line. During every pass over chunk c, scalar loads into x0 touch a share of chunk
 * c + 1 (or of the next n-block's first chunk), one line per slab: the chunk arrives while the IME works. Loads only:
 * byte-identical. 0 off, 1 on, -1 auto (X60). */
int k3_ktouch = 0;
static __thread const int8_t *g_tp;      /* touch cursor of the current pass (NULL: none) */
static __thread size_t g_tstep;          /* bytes per slab */
#define KTOUCH(s) do { if (g_tp) __asm__ volatile("lb zero, 0(%0)" ::"r"(g_tp + (size_t)(s) * g_tstep)); } while (0)
/* K-chunk of one block: slabs [s0, s1) accumulated onto acc (8 int32 tiles; zero when first) */
static inline __attribute__((always_inline)) void gemm_kchunk(const int8_t *ap, const int8_t *bp, int ns, int32_t *acc,
                                                              int first)
{
    const int tt = TM * TK, tsz = TM * TN;
    size_t vl32 = __riscv_vsetvl_e32m2(tsz);
    vint32m2_t c00, c01, c02, c03, c10, c11, c12, c13;
    if (first) {
        c00 = __riscv_vmv_v_x_i32m2(0, vl32); c01 = c00; c02 = c00; c03 = c00; c10 = c00; c11 = c00; c12 = c00; c13 = c00;
    } else {
        c00 = __riscv_vle32_v_i32m2(acc + 0 * tsz, vl32); c01 = __riscv_vle32_v_i32m2(acc + 1 * tsz, vl32);
        c02 = __riscv_vle32_v_i32m2(acc + 2 * tsz, vl32); c03 = __riscv_vle32_v_i32m2(acc + 3 * tsz, vl32);
        c10 = __riscv_vle32_v_i32m2(acc + 4 * tsz, vl32); c11 = __riscv_vle32_v_i32m2(acc + 5 * tsz, vl32);
        c12 = __riscv_vle32_v_i32m2(acc + 6 * tsz, vl32); c13 = __riscv_vle32_v_i32m2(acc + 7 * tsz, vl32);
    }
    const int gl = use_gload();
    for (int s = 0; s < ns; s++, ap += MBT * tt, bp += NBT * tt) {
        size_t vl8 = __riscv_vsetvl_e8m1(tt);
        KTOUCH(s);
        if (gl) { SLAB_GLOAD(ap, bp); continue; }
        vint8m1_t a0 = __riscv_vle8_v_i8m1(ap, vl8), a1 = __riscv_vle8_v_i8m1(ap + tt, vl8);
        vint8m1_t b0 = __riscv_vle8_v_i8m1(bp, vl8), b1 = __riscv_vle8_v_i8m1(bp + tt, vl8);
        VMADOT(c00, a0, b0);
        VMADOT(c10, a1, b0);
        VMADOT(c01, a0, b1);
        VMADOT(c11, a1, b1);
        vint8m1_t b2 = __riscv_vle8_v_i8m1(bp + 2 * tt, vl8), b3 = __riscv_vle8_v_i8m1(bp + 3 * tt, vl8);
        VMADOT(c02, a0, b2);
        VMADOT(c12, a1, b2);
        VMADOT(c03, a0, b3);
        VMADOT(c13, a1, b3);
    }
    vl32 = __riscv_vsetvl_e32m2(tsz);
    __riscv_vse32_v_i32m2(acc + 0 * tsz, c00, vl32); __riscv_vse32_v_i32m2(acc + 1 * tsz, c01, vl32);
    __riscv_vse32_v_i32m2(acc + 2 * tsz, c02, vl32); __riscv_vse32_v_i32m2(acc + 3 * tsz, c03, vl32);
    __riscv_vse32_v_i32m2(acc + 4 * tsz, c10, vl32); __riscv_vse32_v_i32m2(acc + 5 * tsz, c11, vl32);
    __riscv_vse32_v_i32m2(acc + 6 * tsz, c12, vl32); __riscv_vse32_v_i32m2(acc + 7 * tsz, c13, vl32);
}

/* Blocks mb0..mb1 of n-block nb with the K loop split into chunks of the n-block's weights (--kc-kb, 32 KB:
 * L1-resident), each chunk run over every m-block before the next: the weights are read once per unit instead
 * of once per m-block (an A100 n-block of a K = 26000 layer is 832 KB). The int32 accumulators of the m-blocks
 * wait in an L1 buffer between chunks; integer sums do not depend on the split: byte-identical. */
static void gemm_blocks_kc(gemm_ctx *c, const int8_t *abase0, size_t astride, const int8_t *bbase, int mb0, int mb1,
                           int nb, int32_t *cbuf, float *ybuf, const int8_t *bnext)
{
    const int tt = TM * TK, ks = c->ks, tsz = TM * TN, n8 = MBT * NBT * tsz;
    int kcs = (int)((size_t)g_kc_kb * 1024 / ((size_t)NBT * tt));
    if (kcs < 1) kcs = 1;
    int32_t *acc = scratch(4, sizeof(int32_t) * (size_t)n8 * (mb1 - mb0));
    const int nm = mb1 - mb0;
    for (int s0 = 0; s0 < ks; s0 += kcs) {
        const int ns = s0 + kcs < ks ? kcs : ks - s0;
        /* --ktouch: the next chunk (or the next unit's first chunk), its kcs x NBT x tt bytes spread over the nm passes */
        const int8_t *tb = s0 + kcs < ks ? bbase + (size_t)(s0 + kcs) * NBT * tt : bnext;
        const int nsn = s0 + kcs < ks ? (s0 + 2 * kcs < ks ? kcs : ks - s0 - kcs) : (kcs < ks ? kcs : ks);
        g_tstep = (size_t)nsn * NBT * tt / ((size_t)nm * ns);     /* floor: never past the next chunk */
        for (int mb = mb0; mb < mb1; mb++) {
            g_tp = k3_ktouch && tb ? tb + (size_t)(mb - mb0) * ns * g_tstep : NULL;
            gemm_kchunk(abase0 + (size_t)(mb - mb0) * astride + (size_t)s0 * MBT * tt, bbase + (size_t)s0 * NBT * tt, ns,
                        acc + (size_t)(mb - mb0) * n8, s0 == 0);
        }
        g_tp = NULL;
    }
    for (int mb = mb0; mb < mb1; mb++) {
        /* block_epilogue reads the tiles as [i][j]: c00 c01 c02 c03 c10 .. = acc order */
        memcpy(cbuf, acc + (size_t)(mb - mb0) * n8, sizeof(int32_t) * n8);
        block_epilogue(c, cbuf, mb * MBT, nb * NBT, ybuf);
    }
}
/* auto (--kc-kb -1): A100 32 KB chunks for n-blocks over 512 KB (K > 16384; the K = 26000 layer 9.9 -> 6.9 ms on
 * 8 cores, shorter K slower: 485 x 3072 x 768 1.48 -> 1.95 ms), X100 16 KB chunks over 32 KB (1.3-1.6x at
 * K >= 2304); --kc-kb N > 0: N KB chunks over 2N KB on both, 0 off */
static inline int use_kc(gemm_ctx *c, int nmb)
{
    const size_t nbb = (size_t)c->ks * NBT * TN * TK;
    if (k3_kc_kb == 0 || k3_mtail || nmb < 2) return 0;
    if (k3_kc_kb > 0) { g_kc_kb = k3_kc_kb; return nbb > (size_t)2 * k3_kc_kb * 1024; }
    g_kc_kb = TM == 8 ? 32 : 16;
    return nbb > (TM == 8 ? (size_t)512 * 1024 : (size_t)32 * 1024);
}

/* --xg G (k3_kernopt7): n-block groups. Inside a unit, G n-blocks' weights (G x nbb, or G K chunks) stay in L1 while
 * each m-block of the unit runs against all G of them back to back, so the packed activations are read from L2 once
 * per group instead of once per n-block (the X100 cluster's L2 delivers ~42 GB/s to 4 IME cores; the A re-stream is
 * the 4-core loss). Same blocks, same K loop, same epilogue per block: byte-identical. -1 auto, 0 / 1 off. */
static inline int xg_groups(size_t bbytes)
{
    if (k3_xg > 1) return k3_xg;
    if (k3_xg >= 0) return 1;
    int g = (int)((size_t)k3_xg_kb * 1024 / (bbytes ? bbytes : 1));
    return g < 1 ? 1 : g > 8 ? 8 : g;
}
/* gemm_blocks_kc over G n-blocks [nb0, nb0 + ng): per K chunk, every m-block against the ng chunks */
static void gemm_blocks_kc_g(gemm_ctx *c, const int8_t *abase0, size_t astride, int nb0, int ng, int mb0, int mb1,
                             int32_t *cbuf, float *ybuf)
{
    const int tt = TM * TK, ks = c->ks, tsz = TM * TN, n8 = MBT * NBT * tsz;
    int kcs = (int)((size_t)g_kc_kb * 1024 / ((size_t)NBT * tt));
    if (kcs < 1) kcs = 1;
    const size_t nbs = (size_t)ks * NBT * tt;
    int32_t *acc = scratch(4, sizeof(int32_t) * (size_t)n8 * (mb1 - mb0) * ng);
    for (int s0 = 0; s0 < ks; s0 += kcs) {
        const int ns = s0 + kcs < ks ? kcs : ks - s0;
        for (int mb = mb0; mb < mb1; mb++)
            for (int g = 0; g < ng; g++)
                gemm_kchunk(abase0 + (size_t)(mb - mb0) * astride + (size_t)s0 * MBT * tt,
                            c->w->bp + (size_t)(nb0 + g) * nbs + (size_t)s0 * NBT * tt, ns,
                            acc + ((size_t)(mb - mb0) * ng + g) * n8, s0 == 0);
    }
    for (int mb = mb0; mb < mb1; mb++)
        for (int g = 0; g < ng; g++) {
            memcpy(cbuf, acc + ((size_t)(mb - mb0) * ng + g) * n8, sizeof(int32_t) * n8);
            block_epilogue(c, cbuf, mb * MBT, (nb0 + g) * NBT, ybuf);
        }
}

/* k1-opt2 --kouter (X60): weight-heavy GEMMs whose activations exceed the workers' L2 share (ViPlanner's decoder conv,
 * 180 x 26000 x 512: 13.3 MB of weights, 4.7 MB of packed activations). The 3 x 4 / 2 x 6 paths give each worker units
 * of a few m-blocks and sweep ALL the weights per unit (there: 12 units, ~160 MB of weight traffic from DRAM). Here each
 * worker owns a range of n-blocks (the weights are read once in total) and walks K in chunks of --kouter-kb KB of one
 * n-block's weights: per chunk, per owned n-block, every m-block (the activation chunk, shared by the workers in L2)
 * against the chunk held in L1; the int32 tiles of (m-block, n-block) wait in a per-worker buffer between chunks.
 * Exact int32 sums per tile, then the per-block epilogue of the 2 x 4 path: byte-identical. -1 auto, 0 off, 1 force. */
int k3_kouter = 0, k3_kouter_kb = 16;
static void gemm_kouter_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    init_tiles();
    (void)wid;
    gemm_ctx *c = vc;
    gemm_w *w = c->w;
    g_gl_bigm = c->mblk >= 16;
    const int tt = TM * TK, ks = c->ks, tsz = TM * TN, n8 = MBT * NBT * tsz;
    const size_t mbb = (size_t)ks * MBT * tt, nbs = (size_t)ks * NBT * tt;
    float *ybuf = scratch(0, sizeof(float) * (MBT * NBT + 1) * tsz);
    int32_t *cbuf = scratch(3, sizeof(int32_t) * n8);
    int kcs = (int)((size_t)k3_kouter_kb * 1024 / ((size_t)NBT * tt));
    if (kcs < 1) kcs = 1;
    for (int64_t u = u0; u < u1; u++) {
        const int nb0 = (int)(u * w->nblk / c->mgroups), nb1 = (int)((u + 1) * w->nblk / c->mgroups), nn = nb1 - nb0;
        if (nn <= 0) continue;
        int32_t *acc = scratch(4, sizeof(int32_t) * (size_t)n8 * nn * c->mblk);
        for (int s0 = 0; s0 < ks; s0 += kcs) {
            const int ns = s0 + kcs < ks ? kcs : ks - s0;
            for (int nb = nb0; nb < nb1; nb++)
                for (int mb = 0; mb < c->mblk; mb++)
                    gemm_kchunk(c->ap + (size_t)mb * mbb + (size_t)s0 * MBT * tt, w->bp + (size_t)nb * nbs + (size_t)s0 * NBT * tt,
                                ns, acc + ((size_t)(nb - nb0) * c->mblk + mb) * n8, s0 == 0);
        }
        for (int nb = nb0; nb < nb1; nb++)
            for (int mb = 0; mb < c->mblk; mb++) {
                memcpy(cbuf, acc + ((size_t)(nb - nb0) * c->mblk + mb) * n8, sizeof(int32_t) * n8);
                block_epilogue(c, cbuf, mb * MBT, nb * NBT, ybuf);
            }
    }
}

/* k1-opt2 --kc-small (X60): in the n-block order (units of one n-block and a few m-blocks: the Qwen parser's M = 32
 * linears, 4 m-blocks), K chunks of --kc-small KB of the n-block's weights when they exceed twice that, each chunk run
 * over the unit's m-blocks: the chunk is reused from L1 by every m-block (the whole n-block, 24 KB at K = 1536, does not
 * stay in L1 next to the activations). Board bench 32 x 1536 x 8960 on 4 harts: 61.8 -> 71.3 MAC/ns. Integer sums:
 * byte-identical. -1 auto (K1: 4 KB, units of 2..8 m-blocks), 0 off, N > 0: N KB on any X100 tile. */
int k3_kc_small = 0;
static inline int use_kc_small(gemm_ctx *c, int nmb)
{
    extern int k3_is_k1(void);
    if (k3_kc_small == 0 || k3_kc_kb == 0 || k3_mtail || TM != 4 || nmb < 2) return 0;
    const int kb = k3_kc_small > 0 ? k3_kc_small : (k3_is_k1() && nmb <= 8 ? 4 : 0);
    if (!kb) return 0;
    const size_t nbb = (size_t)c->ks * NBT * TN * TK;
    if (nbb <= (size_t)2 * kb * 1024) return 0;
    g_kc_kb = kb;
    return 1;
}
static void gemm_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    init_tiles();
    (void)wid;
    gemm_ctx *c = vc;
    g_gl_bigm = c->mblk >= 16;
    gemm_w *w = c->w;
    const int tt = TM * TK, ks = c->ks;
    float *ybuf = scratch(0, sizeof(float) * (MBT * NBT + 1) * TM * TN);
    int32_t *cbuf = scratch(3, sizeof(int32_t) * MBT * NBT * TM * TN);
    for (int64_t u = u0; u < u1; u++) {
        const int nb = (int)(u / c->mgroups), mg = (int)(u % c->mgroups);
        const int mb0 = mg * c->mper, mb1 = mb0 + c->mper < c->mblk ? mb0 + c->mper : c->mblk;
        const int8_t *bbase = w->bp + (size_t)nb * ks * NBT * tt;
        if (k3_tcm & 1) {                   /* the unit's B n-block, reused over its m-blocks, read from TCM */
            const size_t nbb = (size_t)ks * NBT * tt;
            int8_t *tp = nbb <= TCM_BLK && mb1 - mb0 >= 2 && c->mblk >= k3_tcm_minmb ? tcm_get() : NULL;
            if (tp) { vcopy8(tp, bbase, nbb); bbase = tp; }
        }
        if (use_kc(c, mb1 - mb0) || use_kc_small(c, mb1 - mb0)) {
            const int nbn = u + 1 < u1 ? (int)((u + 1) / c->mgroups) : -1;      /* --ktouch: the next unit's n-block */
            gemm_blocks_kc(c, c->ap + (size_t)mb0 * ks * MBT * tt, (size_t)ks * MBT * tt, bbase, mb0, mb1, nb, cbuf, ybuf,
                           nbn >= 0 && nbn != nb ? w->bp + (size_t)nbn * ks * NBT * tt : NULL);
            continue;
        }
        for (int mb = mb0; mb < mb1; mb++)
            gemm_block(c, c->ap + (size_t)mb * ks * MBT * tt, bbase, mb, nb, k3_bpf && mb == mb0, cbuf, ybuf,
                       k3_apf && mb + 1 < mb1 ? c->ap + (size_t)(mb + 1) * ks * MBT * tt : NULL);
    }
}

/* m-chunk order (--gemm-order 1, auto for many m-blocks): a unit is a chunk of mper m-blocks; the worker packs
 * the chunk into its own scratch (sized to stay in L2), then sweeps every n-block over it, the n-block's
 * weights reused from L1 across the chunk. The activations are read from memory once (the n-block order
 * re-reads them once per n-block) and the separate pack pass and its barrier go away. Same blocks, same K
 * loop, same epilogue: byte-identical. */
extern int k3_i2gs;
static void lay_redirect(int8_t *dst, int64_t mb0);
static inline int lay_rows(const mbpi_op *q);
static void gemm_mc_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    init_tiles();
    (void)wid;
    gemm_ctx *c = vc;
    g_gl_bigm = c->mblk >= 16;
    gemm_w *w = c->w;
    const int tt = TM * TK, ks = c->ks;
    const size_t mbb = (size_t)ks * MBT * tt;
    float *ybuf = scratch(0, sizeof(float) * (MBT * NBT + 1) * TM * TN);
    int32_t *cbuf = scratch(3, sizeof(int32_t) * MBT * NBT * TM * TN);
    int8_t *la = NULL;
    if ((k3_tcm & 2) && mbb * c->mper <= TCM_BLK) la = tcm_get();   /* the worker's packed m-chunk in its TCM */
    if (!la) la = scratch(1, mbb * c->mper);
    int8_t *const lsc = la;                    /* (--i2gs) the worker's m-chunk buffer */
    /* (--epiz) one worker writes all n-blocks of its rows, n-block 2k (first half of a 64-byte output line) before 2k + 1,
     * in the plain n-block loop below: the line may be zero-allocated at 2k (N a multiple of 32, 64-byte aligned rows) */
    const int cz = k3_epiz && c->e16 && !c->e16->addend && c->op->nout == 1 && !(c->e16->N & 31) &&
                   !((uintptr_t)c->e16->out[0] & 63) && k3_skip_epilogue == 3 && k3_epik1;
    extern int k3_check_on;
    const int gs = k3_i2gs && c->prod && !k3_check_on && lay_rows(c->op) == MBT * TM;
    static int dbg = -1;                       /* K3_GEMM_DBG (timing only, wrong results): 1 no pack, 2 no K loop */
    if (dbg < 0) { const char *e = getenv("K3_GEMM_DBG"); dbg = e ? atoi(e) : 0; }
    for (int64_t u = u0; u < u1; u++) {
        const int mb0 = (int)u * c->mper, mb1 = mb0 + c->mper < c->mblk ? mb0 + c->mper : c->mblk;
        if (c->op->lay == 2) {                 /* activations already in this layout (k3_layout_plan) */
            la = (int8_t *)c->x + (size_t)mb0 * mbb;
            if (c->prod) {                     /* produced here, consumed while in L1 / L2 */
                const int64_t r0 = (int64_t)mb0 * MBT * TM, r1 = (int64_t)mb1 * MBT * TM;
                if (gs) { la = lsc; lay_redirect(lsc, mb0); }
                c->prod(c->pctx, r0, r1 < c->M ? r1 : c->M);
                if (gs) lay_redirect(NULL, 0);
            }
            for (int mb = mb0; mb < mb1; mb++) for (int i = 0; i < MBT; i++) build_pats(c, mb * MBT + i);
        } else {
            if (c->prod) {                     /* rows produced here, packed below while still in L1 / L2 */
                const int64_t r0 = (int64_t)mb0 * MBT * TM, r1 = (int64_t)mb1 * MBT * TM;
                c->prod(c->pctx, r0, r1 < c->M ? r1 : c->M);
            }
            if (!(dbg & 1)) for (int mb = mb0; mb < mb1; mb++) pack_a_mb(c, mb, la + (size_t)(mb - mb0) * mbb);
        }
        if (dbg & 2) continue;
        {
            const size_t nbb = (size_t)ks * NBT * tt;
            const int kc = use_kc(c, mb1 - mb0);
            const int G = TM == 4 ? xg_groups(kc ? (size_t)g_kc_kb * 1024 : nbb) : 1;
            if (G > 1) {
                for (int nb0 = 0; nb0 < w->nblk; nb0 += G) {
                    const int ng = nb0 + G <= w->nblk ? G : w->nblk - nb0;
                    if (kc) { gemm_blocks_kc_g(c, la, mbb, nb0, ng, mb0, mb1, cbuf, ybuf); continue; }
                    for (int mb = mb0; mb < mb1; mb++)
                        for (int g = 0; g < ng; g++)
                            gemm_block(c, la + (size_t)(mb - mb0) * mbb, w->bp + (size_t)(nb0 + g) * nbb, mb, nb0 + g, 0,
                                       cbuf, ybuf, NULL);
                }
                continue;
            }
        }
        g_czero = cz && !use_kc(c, mb1 - mb0);
        for (int nb = 0; nb < w->nblk; nb++) {
            const int8_t *bbase = w->bp + (size_t)nb * ks * NBT * tt;
            if (use_kc(c, mb1 - mb0)) { gemm_blocks_kc(c, la, mbb, bbase, mb0, mb1, nb, cbuf, ybuf, NULL); continue; }
            for (int mb = mb0; mb < mb1; mb++)
                gemm_block(c, la + (size_t)(mb - mb0) * mbb, bbase, mb, nb, k3_bpf && mb == mb0, cbuf, ybuf,
                           k3_apf ? la + (size_t)(mb + 1 < mb1 ? mb + 1 - mb0 : 0) * mbb : NULL);
        }
        g_czero = 0;
    }
}

#ifndef K3_NO_IME
/* --x34 (k3_kernopt7, X100): 3 x 4 register blocking over 12-row activation blocks. The activations of a unit are packed
 * as [3-block][k-slab][3][TM x TK] (one A stream per block, unlike pass 4's 3 x 4 over two 2-tile m-blocks, which needed
 * three streams and lost in situ), the weights keep their [n-block][k-slab][4][TN x TK] layout. K loop in asm: 12 int32
 * accumulator tiles (v8..v31), A tiles 0-1 by one e8 m2 load (v2 v3) and tile 2 by one e8 m1 load (v1), the 4 B tiles
 * by one e8 m4 load (v4..v7): 3 loads per 12 vmadots (2 x 4 grouped: 2 per 8). Microbenchmark (scripts/xbench.c, X100
 * K loop, C1 shape): 3 x 4 189 vs 2 x 4 150 MAC/ns from L1, 181 vs 144 in the in-situ order on one core. Exact int32
 * sums per tile, the same epilogue per tile (block_epilogue_n): byte-identical. --x34-g G: n-block groups (G n-blocks'
 * weights reused from L1 while each 3-block runs against all of them: A re-read from L2 once per group). */
#define MB3 3
static void pack_a_x3(gemm_ctx *c, int b3, int8_t *dst)
{
    const int K = c->w->K, ks = c->ks, nfull = K / TK;
    const size_t dstr = (size_t)MB3 * TM * TK;
    const int vec = !(K & 7) && !((uintptr_t)c->x & 7);
    for (int r = 0; r < MB3 * TM; r++) {
        const int m = b3 * MB3 * TM + r;
        int8_t *d0 = dst + (size_t)r * TK;               /* tile r / 4 at 32 (r / 4), row r % 4 at 8 (r % 4) */
        if (m >= c->M) {
            for (int s = 0; s < ks; s++) memset(d0 + s * dstr, 0, TK);
            continue;
        }
        const int8_t *row = c->x + (size_t)m * K;
        int s = 0;
        if (vec)
            while (s < nfull) {
                size_t vl = __riscv_vsetvl_e64m4(nfull - s);
                vuint64m4_t v = __riscv_vle64_v_u64m4((const uint64_t *)(row + (size_t)s * 8), vl);
                __riscv_vsse64_v_u64m4((uint64_t *)(d0 + s * dstr), (ptrdiff_t)dstr, v, vl);
                s += (int)vl;
            }
        else
            for (; s < nfull; s++) memcpy(d0 + s * dstr, row + (size_t)s * 8, 8);
        for (; s < ks; s++) {
            int8_t *d = d0 + s * dstr;
            const int k0 = s * TK;
            for (int kk = 0; kk < TK; kk++) d[kk] = k0 + kk < K ? row[k0 + kk] : 0;
        }
    }
}
/* K loop of one 3 x 4 block over ks slabs; the 12 tiles to cb as [i][j] (block_epilogue_n's order) */
static inline void x34_kloop(const int8_t *ap, const int8_t *bp, long n, int32_t *cb, long first)
{
    __asm__ volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "beqz %[f], 5f\n"
        "vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n"
        "vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "j 6f\n"
        "5:\n"                                  /* continue a K split: the 12 tiles from cb ([i][j] order) */
        "vle32.v v8, (%[c])\n addi t0, %[c], 64\n vle32.v v14, (t0)\n addi t0, %[c], 128\n vle32.v v20, (t0)\n"
        "addi t0, %[c], 192\n vle32.v v26, (t0)\n addi t0, %[c], 256\n vle32.v v10, (t0)\n addi t0, %[c], 320\n vle32.v v16, (t0)\n"
        "addi t0, %[c], 384\n vle32.v v22, (t0)\n addi t0, %[c], 448\n vle32.v v28, (t0)\n addi t0, %[c], 512\n vle32.v v12, (t0)\n"
        "addi t0, %[c], 576\n vle32.v v18, (t0)\n addi t0, %[c], 640\n vle32.v v24, (t0)\n addi t0, %[c], 704\n vle32.v v30, (t0)\n"
        "6:\n"
        "li t1, 64\n li t2, 32\n li t3, 128\n"
        "1:\n"
        "vsetvli zero, t3, e8, m4, ta, ma\n"
        "vle8.v v4, (%[b])\n"
        "vsetvli zero, t1, e8, m2, ta, ma\n"
        "vle8.v v2, (%[a])\n"
        "addi t0, %[a], 64\n"
        "vsetvli zero, t2, e8, m1, ta, ma\n"
        "vle8.v v1, (t0)\n"
        "k3_vmadot_s8 v8, v2, v4\n k3_vmadot_s8 v10, v3, v4\n k3_vmadot_s8 v12, v1, v4\n"
        "k3_vmadot_s8 v14, v2, v5\n k3_vmadot_s8 v16, v3, v5\n k3_vmadot_s8 v18, v1, v5\n"
        "k3_vmadot_s8 v20, v2, v6\n k3_vmadot_s8 v22, v3, v6\n k3_vmadot_s8 v24, v1, v6\n"
        "k3_vmadot_s8 v26, v2, v7\n k3_vmadot_s8 v28, v3, v7\n k3_vmadot_s8 v30, v1, v7\n"
        "addi %[a], %[a], 96\n addi %[b], %[b], 128\n addi %[n], %[n], -1\n bnez %[n], 1b\n"
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "vse32.v v8, (%[c])\n addi t0, %[c], 64\n vse32.v v14, (t0)\n addi t0, %[c], 128\n vse32.v v20, (t0)\n"
        "addi t0, %[c], 192\n vse32.v v26, (t0)\n addi t0, %[c], 256\n vse32.v v10, (t0)\n addi t0, %[c], 320\n vse32.v v16, (t0)\n"
        "addi t0, %[c], 384\n vse32.v v22, (t0)\n addi t0, %[c], 448\n vse32.v v28, (t0)\n addi t0, %[c], 512\n vse32.v v12, (t0)\n"
        "addi t0, %[c], 576\n vse32.v v18, (t0)\n addi t0, %[c], 640\n vse32.v v24, (t0)\n addi t0, %[c], 704\n vse32.v v30, (t0)\n"
        : [a] "+r"(ap), [b] "+r"(bp), [n] "+r"(n)
        : [c] "r"(cb), [f] "r"(first)
        : "t0", "t1", "t2", "t3", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
          "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "memory");
}
static inline void x34_block(gemm_ctx *c, const int8_t *ap, const int8_t *bp, int b3, int nb, int32_t *cbuf, float *ybuf)
{
    const int mt0 = b3 * MB3, tsz = TM * TN;
    x34_kloop(ap, bp, c->ks, cbuf, 1);
    const int nv = (c->M - mt0 * TM + TM - 1) / TM;      /* m-tiles of the block that hold rows */
    block_epilogue_n(c, cbuf, mt0, nb * NBT, ybuf, nv >= 2 ? 2 : 1);
    if (nv >= 3) block_epilogue_n(c, cbuf + 2 * NBT * tsz, mt0 + 2, nb * NBT, ybuf, 1);
}
static void gemm_x34_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    init_tiles();
    (void)wid;
    gemm_ctx *c = vc;
    gemm_w *w = c->w;
    const int tt = TM * TK, ks = c->ks, tsz = TM * TN, nb3 = (c->M + MB3 * TM - 1) / (MB3 * TM);
    const size_t bbb = (size_t)ks * MB3 * tt, nbb = (size_t)ks * NBT * tt;
    float *ybuf = scratch(0, sizeof(float) * (MBT * NBT + 1) * tsz);
    int32_t *cbuf = scratch(3, sizeof(int32_t) * MB3 * NBT * tsz);
    int8_t *la = scratch(1, bbb * c->mper);
    const int G = k3_x34_g > 1 ? k3_x34_g : 1;
    for (int64_t u = u0; u < u1; u++) {
        const int b0 = (int)u * c->mper, b1 = b0 + c->mper < nb3 ? b0 + c->mper : nb3;
        for (int b = b0; b < b1; b++) {
            pack_a_x3(c, b, la + (size_t)(b - b0) * bbb);
            for (int i = 0; i < MB3; i++)
                if ((b * MB3 + i) * TM < c->M) build_pats(c, b * MB3 + i);
        }
        if (c->x34kc > 0 && c->x34kc < ks) {    /* K split: per n-block, chunks of kcs slabs over the unit's 3-blocks, the
                                                   int32 tiles of each 3-block wait in an L1 buffer between chunks */
            const int kcs = c->x34kc, n12 = MB3 * NBT * tsz;
            int32_t *acc = scratch(4, sizeof(int32_t) * (size_t)n12 * (b1 - b0));
            for (int nb = 0; nb < w->nblk; nb++) {
                for (int s0 = 0; s0 < ks; s0 += kcs) {
                    const int ns = s0 + kcs < ks ? kcs : ks - s0;
                    for (int b = b0; b < b1; b++)
                        x34_kloop(la + (size_t)(b - b0) * bbb + (size_t)s0 * MB3 * tt, w->bp + (size_t)nb * nbb + (size_t)s0 * NBT * tt,
                                  ns, acc + (size_t)(b - b0) * n12, s0 == 0);
                }
                for (int b = b0; b < b1; b++) {
                    int32_t *cb = acc + (size_t)(b - b0) * n12;
                    const int mt0 = b * MB3, nv = (c->M - mt0 * TM + TM - 1) / TM;
                    block_epilogue_n(c, cb, mt0, nb * NBT, ybuf, nv >= 2 ? 2 : 1);
                    if (nv >= 3) block_epilogue_n(c, cb + 2 * NBT * tsz, mt0 + 2, nb * NBT, ybuf, 1);
                }
            }
            continue;
        }
        for (int nb0 = 0; nb0 < w->nblk; nb0 += G) {
            const int ng = nb0 + G <= w->nblk ? G : w->nblk - nb0;
            for (int b = b0; b < b1; b++)
                for (int g = 0; g < ng; g++)
                    x34_block(c, la + (size_t)(b - b0) * bbb, w->bp + (size_t)(nb0 + g) * nbb, b, nb0 + g, cbuf, ybuf);
        }
    }
}
#endif

#ifndef K3_NO_IME
/* --x26 (k3_kernopt8, X100): 2 x 6 register blocking. The K loop runs 2 m-tiles (the 8-row m-blocks of the 2 x 4 path,
 * packed by pack_a_mb) against 6 n-tiles: A by one e8 m2 load (v2 v3), B tiles 0-3 by one e8 m4 load (v4..v7), tiles 4-5
 * by one e8 m2 load (v0 v1), 12 int32 accumulator tiles acc(i, j) = v(8 + 4 j + 2 i): 3 loads and 64 A bytes per 12
 * vmadots (3 x 4: 96 A bytes), so 1/3 less of the A stream that 4 cores pull from the shared L2. The vmadots need vtype
 * e8 m1 (they trap under m2). Two 6-tile halves form an n-pair of 12 tiles = 3 n-blocks; the tiles go to cb as
 * [n-block q][m-tile i][4 tiles], so the epilogue runs per n-block (block_epilogue_n, nt0 a multiple of 4) unchanged:
 * exact int32 sums per tile, the same epilogue: byte-identical. Weights: gemm_w.bp6 (pair-interleaved, 384 B per slab).
 * xbench (scripts/xbench.c kern 27, C1 shape): 200 MAC/ns from L1 (3 x 4 188), unit order on 4 cores 155-162 (3 x 4 143). */
#define X26_ACC_LD(o, r) "addi t0, %[c], " #o "\n vle32.v " #r ", (t0)\n"
#define X26_ACC_ST(o, r) "addi t0, %[c], " #o "\n vse32.v " #r ", (t0)\n"
/* byte offsets of acc(i, j) in cb for half h: tile (6 h + j) -> n-block q = t / 4, column tile t % 4: ((q * 2 + i) * 4 + t % 4) * 64 */
#define X26_ACC(OP, a00, a01, a02, a03, a04, a05, a10, a11, a12, a13, a14, a15) \
    OP(a00, v8) OP(a01, v12) OP(a02, v16) OP(a03, v20) OP(a04, v24) OP(a05, v28) \
    OP(a10, v10) OP(a11, v14) OP(a12, v18) OP(a13, v22) OP(a14, v26) OP(a15, v30)
#define X26_H0(OP) X26_ACC(OP, 0, 64, 128, 192, 512, 576, 256, 320, 384, 448, 768, 832)
#define X26_H1(OP) X26_ACC(OP, 640, 704, 1024, 1088, 1152, 1216, 896, 960, 1280, 1344, 1408, 1472)
#define X26_BODY(HALF)                                                                                                  \
    __asm__ volatile(                                                                                                   \
        "vsetivli zero, 16, e32, m2, ta, ma\n"                                                                          \
        "beqz %[f], 5f\n"                                                                                               \
        "vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n"          \
        "vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"          \
        "j 6f\n"                                                                                                        \
        "5:\n" HALF(X26_ACC_LD)                                                                                         \
        "6:\n"                                                                                                          \
        "li t1, 64\n li t2, 32\n li t3, 128\n"                                                                          \
        "1:\n"                                                                                                          \
        "vsetvli zero, t3, e8, m4, ta, ma\n"                                                                            \
        "vle8.v v4, (%[b])\n"                                                                                           \
        "vsetvli zero, t1, e8, m2, ta, ma\n"                                                                            \
        "vle8.v v2, (%[a])\n"                                                                                           \
        "addi t0, %[b], 128\n"                                                                                          \
        "vle8.v v0, (t0)\n"                                                                                             \
        "vsetvli zero, t2, e8, m1, ta, ma\n"                                                                            \
        "k3_vmadot_s8 v8, v2, v4\n k3_vmadot_s8 v10, v3, v4\n k3_vmadot_s8 v12, v2, v5\n k3_vmadot_s8 v14, v3, v5\n"    \
        "k3_vmadot_s8 v16, v2, v6\n k3_vmadot_s8 v18, v3, v6\n k3_vmadot_s8 v20, v2, v7\n k3_vmadot_s8 v22, v3, v7\n"   \
        "k3_vmadot_s8 v24, v2, v0\n k3_vmadot_s8 v26, v3, v0\n k3_vmadot_s8 v28, v2, v1\n k3_vmadot_s8 v30, v3, v1\n"   \
        "addi %[a], %[a], 64\n addi %[b], %[b], 384\n addi %[n], %[n], -1\n bnez %[n], 1b\n"                            \
        "vsetivli zero, 16, e32, m2, ta, ma\n" HALF(X26_ACC_ST)                                                         \
        : [a] "+r"(ap), [b] "+r"(bp), [n] "+r"(n)                                                                       \
        : [c] "r"(cb), [f] "r"(first)                                                                                   \
        : "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",       \
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",       \
          "v28", "v29", "v30", "v31", "memory")
/* K loop of half h of an n-pair over n slabs (ap: the m-block's slab 0 of the range, bp: the pair's slab 0 + h halves) */
static inline void x26_kloop(const int8_t *ap, const int8_t *bp, long n, int32_t *cb, long first, int h)
{
    if (h == 0) X26_BODY(X26_H0);
    else X26_BODY(X26_H1);
}
static inline void x26_epi(gemm_ctx *c, int32_t *cb, int mb, int pp, float *ybuf)
{
    const int mt0 = mb * MBT, tsz = TM * TN;
    const int nv = (c->M - mt0 * TM + TM - 1) / TM >= 2 ? 2 : 1;      /* m-tiles of the block that hold rows */
    for (int q = 0; q < 3; q++) block_epilogue_n(c, cb + (size_t)q * MBT * NBT * tsz, mt0, 12 * pp + q * NBT, ybuf, nv);
}
static void gemm_x26_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    init_tiles();
    (void)wid;
    gemm_ctx *c = vc;
    gemm_w *w = c->w;
    const int tt = TM * TK, ks = c->ks, tsz = TM * TN, npair = w->nblk / 3, n24 = 24 * tsz;
    const size_t mbb = (size_t)ks * MBT * tt, pb = (size_t)ks * 12 * tt;
    float *ybuf = scratch(0, sizeof(float) * (MBT * NBT + 1) * tsz);
    int32_t *cbuf = scratch(3, sizeof(int32_t) * n24);
    int8_t *la = scratch(1, mbb * c->mper);
    const int kcs = c->x34kc > 0 && c->x34kc < ks ? c->x34kc : ks;
    for (int64_t u = u0; u < u1; u++) {
        const int b0 = (int)u * c->mper, b1 = b0 + c->mper < c->mblk ? b0 + c->mper : c->mblk;
        for (int b = b0; b < b1; b++) pack_a_mb(c, b, la + (size_t)(b - b0) * mbb);
        if (kcs == ks && k3_x26_ord == 0) {      /* per m-block: both halves over the whole K, then the epilogue */
            for (int pp = 0; pp < npair; pp++)
                for (int b = b0; b < b1; b++) {
                    const int8_t *ap = la + (size_t)(b - b0) * mbb, *bp = w->bp6 + (size_t)pp * pb;
                    x26_kloop(ap, bp, ks, cbuf, 1, 0);
                    x26_kloop(ap, bp + 6 * tt, ks, cbuf, 1, 1);
                    x26_epi(c, cbuf, b, pp, ybuf);
                }
            continue;
        }
        /* K chunks of kcs slabs (both halves of the pair per chunk, A chunk re-read from L1 for half 1), or (--x26-ord 1)
         * half-major over the whole K; the 24 int32 tiles of each m-block wait in an L1 buffer */
        int32_t *acc = scratch(4, sizeof(int32_t) * (size_t)n24 * (b1 - b0));
        for (int pp = 0; pp < npair; pp++) {
            const int8_t *bpp = w->bp6 + (size_t)pp * pb;
            if (kcs == ks) {
                for (int h = 0; h < 2; h++)
                    for (int b = b0; b < b1; b++)
                        x26_kloop(la + (size_t)(b - b0) * mbb, bpp + h * 6 * tt, ks, acc + (size_t)(b - b0) * n24, 1, h);
            } else {
                for (int s0 = 0; s0 < ks; s0 += kcs) {
                    const int ns = s0 + kcs < ks ? kcs : ks - s0;
                    for (int b = b0; b < b1; b++) {
                        const int8_t *ap = la + (size_t)(b - b0) * mbb + (size_t)s0 * MBT * tt, *bp = bpp + (size_t)s0 * 12 * tt;
                        x26_kloop(ap, bp, ns, acc + (size_t)(b - b0) * n24, s0 == 0, 0);
                        x26_kloop(ap, bp + 6 * tt, ns, acc + (size_t)(b - b0) * n24, s0 == 0, 1);
                    }
                }
            }
            for (int b = b0; b < b1; b++) x26_epi(c, acc + (size_t)(b - b0) * n24, b, pp, ybuf);
        }
    }
}
#endif

/* --t2-ovl (k3_kernopt6, A100 auto): gemm_block's grouped-load K loop with a copy stream folded in: each slab stores the
 * 512 B loaded at the previous slab and issues the next 512 B load of the following n-block's weights (DRAM -> the other
 * TCM B slot), so the copy's DRAM latency hides behind the slab's vmadots (in-order core: a load stalls only at its first
 * use). The weights were copied before the K loop (copy, then compute: board kernopt6, SmolVLA step 720 x 4096 = 16
 * n-blocks x (9.2 us copy + 4.4 us IME) per worker). Same K loop, same epilogue: byte-identical. */
typedef struct { const int8_t *s; int8_t *d; size_t n; } cpstream;
static inline __attribute__((always_inline)) void gemm_block_cp(gemm_ctx *c, const int8_t *abase, const int8_t *bbase,
                                                                int mb, int nb, int32_t *cbuf, float *ybuf, cpstream *cp)
{
    const int tt = TM * TK, ks = c->ks;
    size_t vl32 = __riscv_vsetvl_e32m2(TM * TN);
    vint32m2_t c00 = __riscv_vmv_v_x_i32m2(0, vl32), c01 = c00, c02 = c00, c03 = c00;
    vint32m2_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    const int8_t *ap = abase, *bp = bbase;
    vint8m4_t cb = __riscv_vundefined_i8m4();
    int8_t *pd = NULL;
    for (int s = 0; s < ks; s++, ap += MBT * tt, bp += NBT * tt) {
        if (pd || cp->n) {
            const size_t v5 = __riscv_vsetvl_e8m4(512);
            if (pd) __riscv_vse8_v_i8m4(pd, cb, v5);
            pd = NULL;
            if (cp->n) { cb = __riscv_vle8_v_i8m4(cp->s, v5); pd = cp->d; cp->s += 512; cp->d += 512; cp->n -= 512; }
        }
        SLAB_GLOAD(ap, bp);
    }
    if (pd) __riscv_vse8_v_i8m4(pd, cb, __riscv_vsetvl_e8m4(512));
    const int mt = mb * MBT, nt = nb * NBT, tsz = TM * TN;
    {
        size_t vl = __riscv_vsetvl_e32m2(tsz);
        __riscv_vse32_v_i32m2(cbuf + 0 * tsz, c00, vl);
        __riscv_vse32_v_i32m2(cbuf + 1 * tsz, c01, vl);
        __riscv_vse32_v_i32m2(cbuf + 2 * tsz, c02, vl);
        __riscv_vse32_v_i32m2(cbuf + 3 * tsz, c03, vl);
        __riscv_vse32_v_i32m2(cbuf + 4 * tsz, c10, vl);
        __riscv_vse32_v_i32m2(cbuf + 5 * tsz, c11, vl);
        __riscv_vse32_v_i32m2(cbuf + 6 * tsz, c12, vl);
        __riscv_vse32_v_i32m2(cbuf + 7 * tsz, c13, vl);
    }
    block_epilogue(c, cbuf, mt, nt, ybuf);
}

/* --t2-dma P (k3_kernopt6, opt-in, A100, order 2): P % of each worker's n-blocks are staged into its TCM block by the
 * SoC AI DMA (spacemit ai_dma driver: request ring mmap'd from /dev/aidma_list, kick = store of the MSI data word to the
 * mmap'd /dev/dma_msi page, completion = the ring status polled by the worker), from a copy of the packed weights in a
 * /dev/ai_dma buffer (the driver translates only the first page: sources and destinations must be physically
 * contiguous), issued at the start of the unit, while the worker core-copies and computes its other n-blocks.
 * Safety rules (hwchar_aidma.md): <= 7 requests in flight (one per worker 0-6, the others core-copy), lengths multiples of
 * 512 B, own buffers only, 2 s timeout (abort, buffers kept mapped). Same blocks and K loop: byte-identical. */
#if !defined(K3_NO_IME) && defined(MODELBLASTER_PLATFORM_LINUX)
typedef struct {
    void *src, *dst; int pid; _Bool is_sgdg; size_t size;
    struct { size_t k_size, m_size, kr_size, mr_size; _Bool pack, transpose; unsigned int pad_value; int ele_size; } ai;
} aid_param_t;
typedef struct { aid_param_t p; volatile unsigned int status; } __attribute__((aligned(64))) aid_req_t;
_Static_assert(sizeof(aid_req_t) == 128, "aid req");
static aid_req_t *g_aring;
static volatile uint32_t *g_abell;
static uint32_t g_ahwirq;
static int g_aid_state;                    /* 0 untried, 1 ok, -1 unavailable */
static uint64_t g_dma_req, g_dma_bytes, g_dma_wait_ns, g_dma_fallback;
/* timing of the probe (k3_kernopt6 rerun): per-slot submit time and length; requests the worker had to wait for give the
 * DMA latency submit -> completion (the poll sees it within ~0.1 us); core copies of the same units timed alongside */
static uint64_t g_dsub[8], g_dlen[8], g_dstall_n, g_dstall_bytes, g_dstall_ns, g_dpre_n, g_cp_bytes, g_cp_ns;
static int aid_init(void)
{
    if (g_aid_state) return g_aid_state > 0;
    g_aid_state = -1;
    int fl = open("/dev/aidma_list", O_RDWR), fm = open("/dev/dma_msi", O_RDWR);
    if (fl < 0 || fm < 0) return 0;
    void *r = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fl, 0);
    if (r == MAP_FAILED) return 0;
    if (ioctl(fm, 0, &g_ahwirq)) return 0;
    void *b = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fm, 0);
    if (b == MAP_FAILED) return 0;
    g_aring = r; g_abell = b;
    for (int i = 0; i < 32; i++) if (g_aring[i].status) return 0;
    g_aid_state = 1;
    return 1;
}
/* the packed weights of w mirrored in a /dev/ai_dma buffer (once; single-threaded caller) */
static void dma_mirror(gemm_w *w, size_t bytes)
{
    if (w->dmatry) return;
    w->dmatry = 1;
    if (bytes > ((size_t)4 << 20) || !aid_init()) return;
    const int fd = open("/dev/ai_dma", O_RDWR);
    if (fd < 0) return;
    const size_t mb = (bytes + 4095) & ~(size_t)4095;
    void *p = mmap(NULL, mb, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return;
    memcpy(p, w->bp, bytes);
    w->bpd = p;
}
static void dma_submit(int slot, const void *src, void *dst, size_t n)
{
    aid_req_t *R = &g_aring[slot];
    memset((void *)&R->p, 0, sizeof R->p);
    R->p.src = (void *)src; R->p.dst = dst; R->p.pid = getpid(); R->p.size = n;
    __sync_synchronize();
    g_dlen[slot] = n; g_dsub[slot] = mbpi_now_ns();
    R->status = 1;
    __sync_synchronize();
    *g_abell = g_ahwirq;
    __sync_synchronize();
}
static void dma_wait(int slot)
{
    const uint64_t t0 = mbpi_now_ns();
    if (g_aring[slot].status == 3) __atomic_add_fetch(&g_dpre_n, 1, __ATOMIC_RELAXED);
    else {
        while (g_aring[slot].status != 3)
            if (mbpi_now_ns() - t0 > 2000000000ull) break;
        if (g_aring[slot].status == 3) {
            __atomic_add_fetch(&g_dstall_n, 1, __ATOMIC_RELAXED);
            __atomic_add_fetch(&g_dstall_bytes, g_dlen[slot], __ATOMIC_RELAXED);
            __atomic_add_fetch(&g_dstall_ns, mbpi_now_ns() - g_dsub[slot], __ATOMIC_RELAXED);
        }
    }
    while (g_aring[slot].status != 3)
        if (mbpi_now_ns() - t0 > 2000000000ull) {
            fprintf(stderr, "mb-interp: AI DMA timeout (slot %d status %u)\n", slot, g_aring[slot].status);
            fflush(stderr);
            sleep(20);
            _exit(9);
        }
    __sync_synchronize();
    g_aring[slot].status = 0;
    __atomic_add_fetch(&g_dma_wait_ns, mbpi_now_ns() - t0, __ATOMIC_RELAXED);
}
void k3_t2_dma_summary(void)
{
    if (k3_t2_dma) printf("T2DMA requests=%llu MB=%.1f wait_ms=%.3f fallback_units=%llu\n", (unsigned long long)g_dma_req,
                          g_dma_bytes / 1e6, g_dma_wait_ns / 1e6, (unsigned long long)g_dma_fallback);
    if (k3_t2_dma) printf("T2DMA_RATE stalled=%llu prefinished=%llu dma_GBps_per_req=%.3f core_copy_GBps_per_worker=%.3f core_copy_MB=%.1f\n",
                          (unsigned long long)g_dstall_n, (unsigned long long)g_dpre_n,
                          g_dstall_ns ? (double)g_dstall_bytes / g_dstall_ns : 0.0, g_cp_ns ? (double)g_cp_bytes / g_cp_ns : 0.0,
                          g_cp_bytes / 1e6);
}
#endif

/* --gemm-order 2 (A100, TCM; k3_kernopt5): one unit per worker = (n-group, m-part). The worker copies its m-part of the
 * packed activations (all K) into its own TCM block once, then sweeps its n-blocks: each n-block's weights go to the
 * same TCM block behind the A part (or stay in memory when they do not fit), reused over the m-part. Both K-loop
 * operands then come from TCM (hwchar: 335 MAC/ns per core, no cluster sharing) and the weights are read from DRAM
 * once per n-group instead of once per m-chunk (the m-chunk order reads a K = 768, N = 3072 layer's 2.4 MB of weights
 * 8 times: ~28 GB/s, the DRAM ceiling). Same blocks, same K loop, same epilogue: byte-identical. */
static void gemm_t2_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    init_tiles();
    (void)wid;
    gemm_ctx *c = vc;
    g_gl_bigm = c->mblk >= 16;
    gemm_w *w = c->w;
    const int tt = TM * TK, ks = c->ks, H = c->mgroups, G = c->mper;
    const size_t mbb = (size_t)ks * MBT * tt, nbb = (size_t)ks * NBT * tt;
    float *ybuf = scratch(0, sizeof(float) * (MBT * NBT + 1) * TM * TN);
    int32_t *cbuf = scratch(3, sizeof(int32_t) * MBT * NBT * TM * TN);
    static int t2dbg = -1;                     /* K3_T2_DBG (timing only, wrong results): 1 weights copied once per unit */
    if (t2dbg < 0) { const char *e = getenv("K3_T2_DBG"); t2dbg = e ? atoi(e) : 0; }
    for (int64_t u = u0; u < u1; u++) {
        const int h = (int)(u % H), gi = (int)(u / H);
        const int mpp = (c->mblk + H - 1) / H, mb0 = h * mpp, mb1 = mb0 + mpp < c->mblk ? mb0 + mpp : c->mblk;
        const int npg = (w->nblk + G - 1) / G, nb0 = gi * npg, nb1 = nb0 + npg < w->nblk ? nb0 + npg : w->nblk;
        if (mb0 >= mb1 || nb0 >= nb1) continue;
        const size_t asz = (size_t)(mb1 - mb0) * mbb;
        int8_t *tp = tcm_get();
        const int8_t *abase = c->ap + (size_t)mb0 * mbb;
        int8_t *bt = NULL;
        if (tp && asz <= TCM_BLK) {
            vcopy8(tp, abase, asz);
            abase = tp;
            if (asz + nbb <= TCM_BLK) bt = tp + asz;
        }
#if !defined(K3_NO_IME) && defined(MODELBLASTER_PLATFORM_LINUX)
        if (k3_t2_dma > 0 && bt && w->bpd && wid < 7 && nb1 - nb0 >= 2 && !t2dbg) {
            int q = ((nb1 - nb0) * k3_t2_dma + 50) / 100;          /* the last q n-blocks of the unit by DMA */
            const size_t room = TCM_BLK - asz - nbb;
            if ((size_t)q * nbb > room) q = (int)(room / nbb);
            if (q > nb1 - nb0 - 1) q = nb1 - nb0 - 1;
            if (q >= 1) {
                int8_t *dr = bt + nbb;
                const int nd = nb1 - q;
                dma_submit(wid, w->bpd + (size_t)nd * nbb, dr, (size_t)q * nbb);
                __atomic_add_fetch(&g_dma_req, 1, __ATOMIC_RELAXED);
                __atomic_add_fetch(&g_dma_bytes, (uint64_t)q * nbb, __ATOMIC_RELAXED);
                for (int nb = nb0; nb < nb1; nb++) {
                    const int8_t *bbase;
                    if (nb < nd) {
                        const uint64_t c0 = mbpi_now_ns();
                        vcopy8(bt, w->bp + (size_t)nb * nbb, nbb); bbase = bt;
                        __atomic_add_fetch(&g_cp_ns, mbpi_now_ns() - c0, __ATOMIC_RELAXED);
                        __atomic_add_fetch(&g_cp_bytes, (uint64_t)nbb, __ATOMIC_RELAXED);
                    }
                    else { if (nb == nd) dma_wait(wid); bbase = dr + (size_t)(nb - nd) * nbb; }
                    for (int mb = mb0; mb < mb1; mb++) gemm_block(c, abase + (size_t)(mb - mb0) * mbb, bbase, mb, nb, 0, cbuf, ybuf, NULL);
                }
                continue;
            }
        }
        if (k3_t2_dma > 0) __atomic_add_fetch(&g_dma_fallback, 1, __ATOMIC_RELAXED);
#endif
        const int ovl = bt && asz + 2 * nbb <= TCM_BLK && !k3_mtail && use_gload() && !use_kc(c, mb1 - mb0) &&
                        (k3_t2_ovl > 0 || (k3_t2_ovl < 0 && nb1 - nb0 >= 2)) && !t2dbg;
        if (ovl) {                             /* two B slots: n-block nb + 1 streams in during nb's K loops */
            int8_t *slot[2] = {bt, bt + nbb};
            vcopy8(slot[0], w->bp + (size_t)nb0 * nbb, nbb);
            for (int nb = nb0; nb < nb1; nb++) {
                const int i = (nb - nb0) & 1;
                cpstream cp = {w->bp + (size_t)(nb + 1) * nbb, slot[i ^ 1], nb + 1 < nb1 ? nbb : 0};
                for (int mb = mb0; mb < mb1; mb++)
                    gemm_block_cp(c, abase + (size_t)(mb - mb0) * mbb, slot[i], mb, nb, cbuf, ybuf, &cp);
                if (cp.n) vcopy8(cp.d, cp.s, cp.n);
            }
            continue;
        }
        for (int nb = nb0; nb < nb1; nb++) {
            const int8_t *bbase = w->bp + (size_t)nb * nbb;
            if (bt) { if (!(t2dbg & 1) || nb == nb0) vcopy8(bt, bbase, nbb); bbase = bt; }
            if (use_kc(c, mb1 - mb0)) { gemm_blocks_kc(c, abase, mbb, bbase, mb0, mb1, nb, cbuf, ybuf, NULL); continue; }
            for (int mb = mb0; mb < mb1; mb++) {
                gemm_block(c, abase + (size_t)(mb - mb0) * mbb, bbase, mb, nb, 0, cbuf, ybuf, NULL);
            }
        }
    }
}
#endif


/* ======================================================================== BLIS-style blocked int8 GEMM (--blis) */
/* The BLIS loop nest (runtime/mb_hwdesc.h) on the IME micro-kernel above: MR x NR = (MBT TM) x (NBT TN), KR = TK.
 * B~: the weights, packed once at load as full-K B micro-panels ([n-block][k-slab][NBT tiles]); the KC chunk of a
 * micro-panel is contiguous. A~: an MC x KC block of the activations, packed per (jc, pc, ic) by the team that shares
 * one L2 into that L2, read by every core of the team (activations already in the GEMM layout, lay 2, are used in
 * place). Block sizes come from the hardware row of the executing cluster with sysfs cache sizes, for the team's
 * cores: KC from L1, MC from the team's L2 share, NC from L2 (no L3) when K is split. Teams: the pool's cores grouped
 * by L2 domain (sysfs shared_cpu_list); teams split ic or jc (whichever operand is smaller is read by both), the
 * cores of a team split jr (then ir). A split K keeps each micro-tile's int32 partial sums in a team buffer between
 * KC chunks; the epilogue runs on the last chunk. Integer sums do not depend on the blocking, the epilogue is the
 * same: byte-identical to the classic path and the reference. One unit per worker with spin barriers inside:
 * static-split pools only (--pool 1, the multi-model teams); the dynamic pool keeps the classic path. */
#ifdef MODELBLASTER_PLATFORM_LINUX
#define MB_HWDESC_SYSFS
#endif
#include "mb_hwdesc.h"
#include "mb_blis.h"
int k3_blis = -1;             /* --blis 0/1, -1 auto: the hardware row's selection rule (mb_blis_select) */
int k3_blis_dbg = 0;          /* --blis-dbg: one line per GEMM call with the derived blocks (first 64 calls) */
double k3_blis_f[3] = {MB_BLIS_F1, MB_BLIS_F2, MB_BLIS_FC};   /* --blis-f F1,F2,FC */
int k3_blis_grid[1] = {0};    /* --blis-pj N: cores per A~ group (0: derived) */
int k3_blis_pf = 1;           /* --blis-pf 0/1: prefetch the next micro-tile's int32 partial sums (split K) */
static __thread mb_hwdesc g_hwd;
static __thread int g_hwd_ok, g_hwd_dom;
static const mb_hwdesc *hwd_get(int *dom)
{
    if (!g_hwd_ok) {
        const char *f = getenv("MB_HWDESC");
        const mb_hwdesc *r = f ? mb_hw_row(f) : NULL;
        g_hwd = *(r ? r : &mb_hw_table[TM == 8 ? MB_HW_K3_A100 : MB_HW_K3_X100]);
        g_hwd.mr = MBT * TM; g_hwd.nr = NBT * TN; g_hwd.kr = TK;   /* the micro-kernel of this cluster */
        g_hwd_dom = -1;
#ifdef MB_HWDESC_SYSFS
        const int cpu = sched_getcpu();
        if (cpu >= 0 && !getenv("MB_HWDESC_NOSYSFS") && mb_hwdesc_probe(cpu, &g_hwd, &g_hwd_dom) && !r)
            for (int i = 0; i < MB_HW_N; i++)       /* name the row whose caches match (e.g. the K1 X60) */
                if (mb_hw_table[i].vlen_bits == (int)g_vlenb * 8 && mb_hw_table[i].l1d == g_hwd.l1d &&
                    mb_hw_table[i].l2 == g_hwd.l2) {
                    g_hwd.name = mb_hw_table[i].name;
                    g_hwd.split_k = mb_hw_table[i].split_k;
                    g_hwd.fsel = mb_hw_table[i].fsel;
                }
#endif
        g_hwd_ok = 1;
    }
    *dom = g_hwd_dom;
    return &g_hwd;
}

/* k1-envelope: 1 on the SpacemiT K1 (/proc/cpuinfo names the X60 core; env K3IR_K1=0/1 overrides), for K1-only
 * defaults. Read from cpuinfo, not from the cache-probe row (hwd_get caches the calling thread's cluster on the K3). */
int k3_is_k1(void)
{
    static int k1 = -1;
    if (k1 < 0) {
        const char *e = getenv("K3IR_K1");
        if (e) k1 = atoi(e);
        else {
            k1 = 0;
            FILE *f = fopen("/proc/cpuinfo", "r");
            char ln[256];
            while (f && fgets(ln, sizeof ln, f)) if (strstr(ln, "model name") && strstr(ln, "X60")) { k1 = 1; break; }
            if (f) fclose(f);
        }
    }
    return k1;
}
#ifdef K3_NO_IME
/* functional stand-in of the IME micro-kernel (Spike and other cores without IME): vmadot tile semantics on the same
 * packed operands, C[i][j] (TM x TN row-major) += A_i (TM x TK) . B_j (TN x TK)^T; exact int32 */
static void bl_ukr(const int8_t *ap, const int8_t *bp, int ns, int32_t *acc, int first)
{
    const int tt = TM * TK, tsz = TM * TN;
    if (first) memset(acc, 0, sizeof(int32_t) * MBT * NBT * tsz);
    for (int s = 0; s < ns; s++, ap += MBT * tt, bp += NBT * tt)
        for (int i = 0; i < MBT; i++)
            for (int j = 0; j < NBT; j++) {
                int32_t *c = acc + (i * NBT + j) * tsz;
                const int8_t *a = ap + i * tt, *b = bp + j * tt;
                for (int r = 0; r < TM; r++)
                    for (int q = 0; q < TN; q++) {
                        int32_t v = 0;
                        for (int k = 0; k < TK; k++) v += (int32_t)a[r * TK + k] * b[q * TK + k];
                        c[r * TN + q] += v;
                    }
            }
}
#else
#define bl_ukr gemm_kchunk
#endif

#define BL_MAXW 16
#define BL_MAXT 8
typedef struct { int8_t *a; size_t an; int32_t *cw; size_t cn; } bl_buf;
typedef struct {
    gemm_ctx *c;
    int nw;
    mb_bar gbar;
    mb_bar tbar[BL_MAXW];     /* per group (indexed by its first unit) */
    int dom[BL_MAXW];
    bl_buf *bufs;             /* [BL_MAXW], owned by the calling thread (grow-only) */
} bl_ctx;
static __thread bl_buf g_blbufs[BL_MAXW];

static void *bl_grow(void **p, size_t *n, size_t need)
{
    if (*n < need) {
        free(*p);
        *n = (need + 4095) & ~(size_t)4095;
        *p = aligned_alloc(64, *n);
    }
    return *p;
}

static void bl_worker(void *vc, int64_t u0, int64_t u1, int wid)
{
    init_tiles();
    (void)u1; (void)wid;
    bl_ctx *b = vc;
    gemm_ctx *c = b->c;
    gemm_w *w = c->w;
    const int u = (int)u0, nw = b->nw, tt = TM * TK, tsz = TM * TN, n8 = MBT * NBT * tsz;
    const int ks = c->ks, MB = c->mblk, NB = w->nblk;
    int dom;
    const mb_hwdesc *h = hwd_get(&dom);
    b->dom[u] = dom;
    {   /* row-scale patterns of every m-tile, split over all workers, before anything reads them */
        int t0, t1;
        mb_split(MB * MBT, nw, u, &t0, &t1);
        for (int t = t0; t < t1; t++) build_pats(c, t);
    }
    int gs = 0;
    mb_bar_wait(&b->gbar, nw, &gs);
    /* teams: workers of one L2 domain, numbered in order of first appearance; rank = order within the team */
    int tid[BL_MAXW], tsize[BL_MAXT] = {0}, nt = 0, me_t = 0, me_r = 0;
    for (int i = 0; i < nw; i++) {
        int t = -1;
        for (int j = 0; j < i && t < 0; j++) if (b->dom[j] == b->dom[i]) t = tid[j];
        if (t < 0) t = nt < BL_MAXT ? nt++ : BL_MAXT - 1;
        tid[i] = t;
        if (i == u) { me_t = t; me_r = tsize[t]; }
        tsize[t]++;
    }
    const int P = tsize[me_t];
    /* the team's part: ic or jc split over the teams in proportion to their sizes */
    int m0 = 0, m1 = MB, n0 = 0, n1 = NB;
    if (nt > 1) {
        if (mb_team_split_n(c->M, w->N, w->K, 1, 1)) mb_split_w(NB, tsize, nt, me_t, &n0, &n1);
        else mb_split_w(MB, tsize, nt, me_t, &m0, &m1);
    }
    const int MR = MBT * TM, NR = NBT * TN;
    /* the team's cores over jr x ic (BLIS's 2D split): pj cores share one A~ and split the B micro-panels (jr), pi
     * groups of them take disjoint m ranges (ic), each with its own A~ in its L2 share. Sharing A~ saves the B~
     * traffic of the other groups, so the team shares (pj as large as the jr loop allows) unless the team's B~ fits
     * in its L2 share and is read from there by every group anyway: then each core is its own group (no barriers). */
    int pj, pi;
    {
        const int sh = h->l2_share > 0 ? h->l2_share : 1;
        const double l2t = (double)h->l2 * (P < sh ? P : sh) / sh;
        if ((double)(n1 - n0) * NR * w->Kp <= k3_blis_f[1] * l2t && m1 - m0 >= 2 * P) { pj = 1; pi = P; }
        else mb_team_grid(P, n1 - n0, &pj, &pi);
        if (k3_blis_grid[0] > 0 && P % k3_blis_grid[0] == 0) { pj = k3_blis_grid[0]; pi = P / pj; }   /* --blis-pj */
    }
    const int me_g = me_r / pj, me_q = me_r % pj;      /* group, rank in the group */
    {
        int g0, g1;
        mb_split(m1 - m0, pi, me_g, &g0, &g1);
        m1 = m0 + g1; m0 = m0 + g0;
    }
    const mb_blis_blocks bk = mb_blis_derive_f(h, (m1 - m0) * MR, (n1 - n0) * NR, w->Kp, pj, k3_blis_f[0], k3_blis_f[1],
                                               k3_blis_f[2]);
    const int kcs = bk.kc / TK, mcb = bk.mc / MR, ncb = bk.nc / NR;
    if (k3_blis_dbg && u == 0) {
        static _Atomic int nprint;
        if (atomic_fetch_add(&nprint, 1) < 64)
            fprintf(stderr, "BLIS %s l1=%d l2=%d/%d src=%s M=%d N=%d K=%d teams=%d P=%d pj=%d pi=%d part m[%d,%d) "
                            "n[%d,%d) KC=%d MC=%d NC=%d npc=%d nic=%d njc=%d lay=%d\n", h->name, h->l1d, h->l2, h->l2_share,
                    h->src, c->M, w->N, w->K, nt, P, pj, pi, m0, m1, n0, n1, bk.kc, bk.mc, bk.nc, bk.npc, bk.nic, bk.njc,
                    c->op->lay);
    }
    const int prepacked = c->op->lay == 2;
    const size_t mbb = (size_t)ks * MBT * tt;
    int lead = 0;                                      /* the group's id: its first worker's unit */
    for (int i = 0, r = 0; i < nw; i++) if (tid[i] == me_t && r++ == me_g * pj) { lead = i; break; }
    bl_buf *tb = &b->bufs[lead];
    mb_bar *bar = &b->tbar[lead];
    int ts = 0;
    if (me_q == 0) {                          /* the group leader sizes the group's buffers */
        if (!prepacked) bl_grow((void **)&tb->a, &tb->an, (size_t)mcb * kcs * MBT * tt);
        if (bk.npc > 1) bl_grow((void **)&tb->cw, &tb->cn, sizeof(int32_t) * (size_t)(m1 - m0) * ncb * n8);
    }
    mb_bar_wait(bar, pj, &ts);
    float *ybuf = scratch(0, sizeof(float) * (MBT * NBT + 1) * TM * TN);
    int32_t *cbuf = scratch(3, sizeof(int32_t) * n8);
    for (int jc = n0; jc < n1; jc += ncb) {
        const int jc1 = jc + ncb < n1 ? jc + ncb : n1;
        for (int s0 = 0; s0 < ks; s0 += kcs) {
            const int ns = s0 + kcs < ks ? kcs : ks - s0, first = s0 == 0, last = s0 + ns >= ks;
            for (int ic = m0; ic < m1; ic += mcb) {
                const int ic1 = ic + mcb < m1 ? ic + mcb : m1;
                const int8_t *abase;
                size_t astr;
                if (prepacked) {
                    abase = c->x + (size_t)ic * mbb + (size_t)s0 * MBT * tt;
                    astr = mbb;
                } else {                      /* the team packs A~ (MC x KC) together, then all of it reads it */
                    int p0, p1;
                    astr = (size_t)ns * MBT * tt;
                    mb_split(ic1 - ic, pj, me_q, &p0, &p1);
                    for (int mb = ic + p0; mb < ic + p1; mb++) pack_a_mb_k(c, mb, s0, ns, tb->a + (size_t)(mb - ic) * astr);
                    abase = tb->a;
                    mb_bar_wait(bar, pj, &ts);
                }
                int qj, qi, j0, j1, i0, i1;          /* the group over jr (ir when the NC chunk is short) */
                mb_team_grid(pj, jc1 - jc, &qj, &qi);
                mb_split(jc1 - jc, qj, me_q % qj, &j0, &j1);
                mb_split(ic1 - ic, qi, me_q / qj, &i0, &i1);
                for (int nb = jc + j0; nb < jc + j1; nb++) {
                    const int8_t *bp = w->bp + ((size_t)nb * ks + s0) * NBT * tt;   /* B micro-panel: L1 over ir */
                    for (int mb = ic + i0; mb < ic + i1; mb++) {
                        const int8_t *ap = abase + (size_t)(mb - ic) * astr;
                        if (first && last) {
                            bl_ukr(ap, bp, ns, cbuf, 1);
                            block_epilogue(c, cbuf, mb * MBT, nb * NBT, ybuf);
                        } else {        /* partial sums [nb][mb]: the ir loop walks them as one stream */
                            int32_t *acc = tb->cw + ((size_t)(nb - jc) * (m1 - m0) + (mb - m0)) * n8;
                            if (!first && k3_blis_pf && mb + 1 < ic + i1)
                                for (int o = 0; o < n8; o += 16) __asm__ volatile("prefetch.r 0(%0)" ::"r"(acc + n8 + o));
                            bl_ukr(ap, bp, ns, acc, first);
                            if (last) block_epilogue(c, acc, mb * MBT, nb * NBT, ybuf);
                        }
                    }
                }
                if (!prepacked) mb_bar_wait(bar, pj, &ts);  /* A~ is overwritten by the next pack */
            }
        }
    }
}

int mbpi_pool_is_static(void);
static int bl_run(gemm_ctx *c)
{
    const int nw = mbpi_pool_size();
    if (nw > BL_MAXW || (nw > 1 && !mbpi_pool_is_static())) return 0;
    bl_ctx b;
    memset(&b, 0, sizeof b);
    b.c = c;
    b.nw = nw;
    b.bufs = g_blbufs;
    if (nw == 1) bl_worker(&b, 0, 1, 0);
    else mbpi_parallel(nw, 1, bl_worker, &b);
    return 1;
}

/* fused producer handoff (k3_gemm_set_producer -> the next gemm_run on this thread) */
static __thread struct { mbpi_op *op; k3_rowprod_fn fn; void *ctx; } g_prod;
int k3_i2gemm = 0;                 /* --i2gemm 0/1: im2col + quantize rows produced inside the GEMM's m-chunks (board:
                                       ViPlanner 8 A100 86.0 -> 96.2 ms, DA-V2 8 X100 137.4 -> 142.5 ms: off) */
void k3_gemm_set_producer(mbpi_op *gemm, k3_rowprod_fn fn, void *ctx) { g_prod.op = gemm; g_prod.fn = fn; g_prod.ctx = ctx; }
static void prod_all_range(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    gemm_ctx *c = vc;
    init_tiles();
    const int64_t r0 = b0 * MBT * TM, r1 = b1 * MBT * TM;
    c->prod(c->pctx, r0, r1 < c->M ? r1 : c->M);
}
int mbpi_pool_is_static(void);
/* gemm_run's path choice for this GEMM: 1 when it takes the m-chunk order with activations in the GEMM layout */
static int gemm_mc_taken(const gemm_ctx *c)
{
#ifdef K3_NO_IME
    (void)c;
    return 0;
#else
    const gemm_w *w = c->w;
    const int nw = mbpi_pool_size();
    if (k3_blis != 0) {
        int dom;
        const mb_hwdesc *h = hwd_get(&dom);
        if ((k3_blis > 0 || mb_blis_select(h, w->Kp)) && !(nw > BL_MAXW || (nw > 1 && !mbpi_pool_is_static()))) return 0;
    }
    const size_t nbb = (size_t)c->ks * NBT * TN * TK;
    return (c->op->lay == 2 || c->op->lay == 0) &&
           (k3_gemm_order == 1 || (k3_gemm_order < 0 && c->mblk >= 4 * nw && w->nblk > 1 && (TM == 8 || nbb <= 48 * 1024)));
#endif
}
int k3_gemm_mc_fusable(mbpi_graph *g, mbpi_op *op)
{
    (void)g;
    init_tiles();
    extern int k3_i2gemm_r;
    if ((!k3_i2gemm && k3_i2gemm_r <= 0) || !TM || op->kind != K_LINEAR_DQ_S8 || !op->prep.wpack || op->impl == 0) return 0;
    gemm_ctx c = {0};
    c.op = op;
    c.w = op->prep.wpack;
    c.M = (int)P(0);
    c.ks = c.w->Kp / TK;
    c.mblk = (c.M + MBT * TM - 1) / (MBT * TM);
    return gemm_mc_taken(&c);
}

/* ======================================================================== --dconv: direct int8 conv (opt-in numerics)
 * For an NHWC binary16 im2col (stride 1, no dilation, IC a multiple of TK) -> quantize_rows_s8 (column factors all 1)
 * -> linear_dq_s8 chain on the A100: no im2col matrix. Each input pixel p is quantised once with its own scale
 * s_p = absmax_c |x_p,c| / 127 (round to nearest even, clamp +-127; the patch rows' quantiser per input pixel instead of per output
 * patch), into Q[slab][IH + 2 PH][IW + 2 PW][TK] (zero border); per output block of 8 pixels x 32 channels, each tap's
 * IME accumulators are scaled by the 8 source pixels' s_p and summed in fp32: y = ws (sum_taps s_p acc_tap) + b, then
 * the GEMM's binary16 block store (relu as fused). A numerics change (scales per input pixel, fp32 sum over taps): not
 * byte-identical; off by default, off under --check. */
int k3_dconv = 0;
int k3_dconv_wkb = 32;          /* --dconv-wkb: largest n-block of weights (KB) for the direct conv */
typedef struct {
    int IC, IH, IW, OH, OW, KH, KW, PH, PW, nsl, Hp, Wp, xt;
    int8_t *q;                 /* [nsl][Hp][Wp][16] */
    float *s8;                 /* [Hp][Wp][8]: s_p replicated over a C tile row */
} dconv_d;
int k3_dconv_plan(mbpi_graph *g)
{
#ifdef K3_NO_IME
    (void)g; return 0;
#else
    int n = 0;
    for (int i = 0; i + 2 < g->n_ops; i++) {
        mbpi_op *im = &g->ops[i], *qo = &g->ops[i + 1], *op = &g->ops[i + 2];
        if (im->kind != K_IM2COL || im->impl != 4 || im->prep.npad != i + 1 || qo->kind != K_QUANTIZE_ROWS_S8) continue;
        if (op->kind != K_LINEAR_DQ_S8 || !op->prep.wpack || op->impl == 0 || op->nout != 1) continue;
        if (op->in[0] != qo->out[0] || op->in[1] != qo->out[1]) continue;
        const int64_t *ip = im->ip;
        if (ip[13] != 1 || ip[7] != 1 || ip[8] != 1 || ip[11] != 1 || ip[12] != 1 || ip[0] % 16 || ip[4] % 8) continue;
        if (g->t[im->in[0]].dtype != DT_F16 || g->t[op->out[0]].dtype != DT_F16) continue;
        gemm_w *w = op->prep.wpack;
        if (w->tm != 8 || w->tk != 16 || w->N % 32 || w->K != ip[0] * ip[5] * ip[6]) continue;
        /* one n-block's weights must stay in L1 across the unit's pixel groups (board kernopt6: IC 64 3 x 3 18 KB,
         * 1.96 -> 1.39 ms; IC 128 / 256 (36 / 74 KB) slower than im2col + GEMM: 1.04 -> 1.21, 0.70 -> 1.11 ms) */
        if ((size_t)ip[5] * ip[6] * (ip[0] / 16) * 512 > (size_t)k3_dconv_wkb * 1024) continue;
        const mbpi_tensor *ct = &g->t[qo->in[1]];
        if (ct->kind != TK_CONST || ct->nelem != w->K) continue;
        int ones = 1;
        for (int64_t k = 0; k < ct->nelem; k++) ones &= ((const float *)ct->data)[k] == 1.0f;
        if (!ones) continue;
        dconv_d *d = calloc(1, sizeof(dconv_d));
        d->IC = (int)ip[0]; d->IH = (int)ip[1]; d->IW = (int)ip[2]; d->OH = (int)ip[3]; d->OW = (int)ip[4];
        d->KH = (int)ip[5]; d->KW = (int)ip[6]; d->PH = (int)ip[9]; d->PW = (int)ip[10]; d->nsl = d->IC / 16;
        if (d->OH != d->IH + 2 * d->PH - d->KH + 1 || d->OW != d->IW + 2 * d->PW - d->KW + 1) { free(d); continue; }
        d->Hp = d->IH + 2 * d->PH; d->Wp = d->IW + 2 * d->PW + 8;
        d->xt = im->in[0];
        d->q = xalloc((size_t)d->nsl * d->Hp * d->Wp * 16);
        d->s8 = xalloc(sizeof(float) * (size_t)d->Hp * d->Wp * 8);
        op->dconv = d;
        im->impl = 2;                          /* im2col + quantize skipped (the quantize is marked as computed by it) */
        n++;
    }
    return n;
#endif
}
#ifndef K3_NO_IME
typedef struct { gemm_ctx *c; dconv_d *d; const uint16_t *x; } dcv_ctx;
void k3_f16_dconv_q(const uint16_t *x, int IW, int IC, int PH, int PW, int Hp, int Wp, int nsl, int8_t *q, float *s8, int64_t r0, int64_t r1);
static void dconv_q_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    dcv_ctx *x = vc;
    dconv_d *d = x->d;
    k3_f16_dconv_q(x->x, d->IW, d->IC, d->PH, d->PW, d->Hp, d->Wp, d->nsl, d->q, d->s8, r0, r1);
}
static void dconv_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    init_tiles();
    dcv_ctx *x = vc;
    gemm_ctx *c = x->c;
    dconv_d *d = x->d;
    gemm_w *w = c->w;
    const int ks = w->Kp / TK, nsl = d->nsl, ng = d->OW / 8;
    const size_t plane = (size_t)d->Hp * d->Wp * 16;
    float *yb = scratch(0, sizeof(float) * 4 * 64 + 64);
    for (int64_t u = u0; u < u1; u++) {
        const int h = (int)(u / w->nblk), nb = (int)(u % w->nblk);
        const int8_t *wb = w->bp + (size_t)nb * ks * NBT * 128;
        const float *wq = w->wsp32 + (size_t)nb * NBT * 64, *bq = w->bip ? w->bip + (size_t)nb * NBT * 64 : NULL;
        for (int gi = 0; gi < ng; gi++) {
            const int w0 = gi * 8;
            size_t v64 = __riscv_vsetvl_e32m2(64);
            vfloat32m2_t f0 = __riscv_vfmv_v_f_f32m2(0.0f, v64), f1 = f0, f2 = f0, f3 = f0;
            for (int kh = 0; kh < d->KH; kh++)
                for (int kw = 0; kw < d->KW; kw++) {
                    const int t = kh * d->KW + kw;
                    v64 = __riscv_vsetvl_e32m2(64);
                    vint32m2_t c0 = __riscv_vmv_v_x_i32m2(0, v64), c1 = c0, c2 = c0, c3 = c0;
                    const size_t pix = (size_t)(h + kh) * d->Wp + w0 + kw;
                    const int8_t *a = d->q + pix * 16, *b = wb + (size_t)t * nsl * NBT * 128;
                    for (int j = 0; j < nsl; j++, a += plane, b += NBT * 128) {
                        vint8m1_t a0 = __riscv_vle8_v_i8m1(a, __riscv_vsetvl_e8m1(128));
                        vint8m4_t B4 = __riscv_vle8_v_i8m4(b, __riscv_vsetvl_e8m4(512));
                        E8M1(128);
                        VMADOT(c0, a0, __riscv_vget_v_i8m4_i8m1(B4, 0)); VMADOT(c1, a0, __riscv_vget_v_i8m4_i8m1(B4, 1));
                        VMADOT(c2, a0, __riscv_vget_v_i8m4_i8m1(B4, 2)); VMADOT(c3, a0, __riscv_vget_v_i8m4_i8m1(B4, 3));
                    }
                    v64 = __riscv_vsetvl_e32m2(64);
                    const vfloat32m2_t sp = __riscv_vle32_v_f32m2(d->s8 + pix * 8, v64);
                    f0 = __riscv_vfmacc_vv_f32m2(f0, sp, __riscv_vfcvt_f_x_v_f32m2(c0, v64), v64);
                    f1 = __riscv_vfmacc_vv_f32m2(f1, sp, __riscv_vfcvt_f_x_v_f32m2(c1, v64), v64);
                    f2 = __riscv_vfmacc_vv_f32m2(f2, sp, __riscv_vfcvt_f_x_v_f32m2(c2, v64), v64);
                    f3 = __riscv_vfmacc_vv_f32m2(f3, sp, __riscv_vfcvt_f_x_v_f32m2(c3, v64), v64);
                }
            v64 = __riscv_vsetvl_e32m2(64);
#define DCY(f, k) do { vfloat32m2_t y_ = __riscv_vfmul_vv_f32m2(f, __riscv_vle32_v_f32m2(wq + (k) * 64, v64), v64);       \
                       if (bq) y_ = __riscv_vfadd_vv_f32m2(y_, __riscv_vle32_v_f32m2(bq + (k) * 64, v64), v64);          \
                       __riscv_vse32_v_f32m2(yb + (k) * 64, y_, v64); } while (0)
            DCY(f0, 0); DCY(f1, 1); DCY(f2, 2); DCY(f3, 3);
#undef DCY
            k3_f16_block_store(c->e16, yb, 1, (h * d->OW + w0) / 8, nb * NBT);
        }
    }
}
static void dconv_run(mbpi_graph *g, mbpi_op *op, gemm_ctx *c)
{
    dconv_d *d = op->dconv;
    dcv_ctx x = {c, d, (const uint16_t *)mbpi_ptr(g, d->xt)};
    static int dbg = -1;                       /* K3_DCONV_DBG (timing only, wrong results): 1 no quantise pass, 2 no convs */
    if (dbg < 0) { const char *e = getenv("K3_DCONV_DBG"); dbg = e ? atoi(e) : 0; }
    if (!(dbg & 1)) mbpi_parallel(d->IH, 1, dconv_q_range, &x);
    if (!(dbg & 2)) mbpi_parallel((int64_t)d->OH * c->w->nblk, 1, dconv_range, &x);
}
#endif


/* ======================================================================== (k1-vipl) --ko: K-outer fused conv GEMM (X100 / K1 tiles)
 * For an NHWC binary16 im2col (impl 4, fused with its quantize_rows_s8, column factors all 1) -> int8 GEMM with few m-blocks
 * and a large K (the K1's m-chunk path would sweep the weights once per m-block; ViPlanner's decoder 180 x 26000 x 512): the
 * im2col matrix is never written. Per-row scales first (pixel maxima |x|, row max over the in-image taps, s = amax / 127
 * or 1, inv = 1 / s: the per-pixel phase's arithmetic), then per K chunk of kc slabs: (1) the chunk of every m-block is
 * quantised from the binary16 source (x * inv, RMM, saturate, max -127: k3_q8r_tri2's arithmetic on products x * 1) into a
 * shared packed buffer [mb][slab][MBT][TM x TK] (sized to stay in the L2), (2) each worker runs its own n-blocks against all
 * m-blocks (the n-block's weight chunk stays in L1, every weight byte is read once per GEMM), int32 tiles kept per worker;
 * after the last chunk the block epilogue (mode 3 / --epik1). Exact int32 sums of the same int8 products, the same scales
 * and epilogue: byte-identical. Off under --check (the reference reruns the skipped ops). -1 auto (K1), 0 off, 1 on. */
int k3_ko = 0, k3_ko_kb = 160, k3_ko_maxmb = 64, k3_ko_minkb = 48;
void k3_f16_pixmax(const void *x, int IC, float *pm, int64_t p0, int64_t p1);
void k3_f16_ko_quant(const void *src, int8_t *dst, int64_t n, float inv);
static void pack_rows_x100(const int8_t *r0, size_t K, int nrows, int8_t *d0, size_t dstr);
typedef struct {
    int IC, IH, IW, OH, OW, KH, KW, S, PH, PW, M, K, ks, mblk, kc, xt;
    float *pm, *rs;            /* pixel maxima [IH IW]; row scales s [M] then (after the scale pass) inv in rsi */
    float *rsi;
    int8_t *ach;               /* shared A chunk [mblk][kc][MBT TM TK] */
    int32_t *part;             /* int32 tiles [nblk][mblk][MBT NBT TM TN] across the chunks (a unit may change thread) */
} ko_d;
static int ko_on(void)
{
    extern int k3_is_k1(void);
    return k3_ko > 0 || (k3_ko < 0 && k3_is_k1());
}
int k3_ko_plan(mbpi_graph *g)
{
#ifdef K3_NO_IME
    (void)g; return 0;
#else
    if (!ko_on()) return 0;
    init_tiles();
    if (TM != 4) return 0;
    const int nw = mbpi_pool_size();
    int n = 0;
    for (int i = 0; i + 2 < g->n_ops; i++) {
        mbpi_op *im = &g->ops[i], *qo = &g->ops[i + 1], *op = &g->ops[i + 2];
        if (im->kind != K_IM2COL || im->impl != 4 || im->prep.npad != i + 1 || qo->kind != K_QUANTIZE_ROWS_S8) continue;
        if (op->kind != K_LINEAR_DQ_S8 || !op->prep.wpack || op->impl == 0 || op->nout != 1 || op->ko || op->dc || op->dconv) continue;
        if (op->in[0] != qo->out[0] || op->in[1] != qo->out[1] || qo->in[0] != im->out[0]) continue;
        const int64_t *ip = im->ip;
        if (ip[13] != 1 || ip[11] != 1 || ip[12] != 1 || ip[7] != ip[8]) continue;
        if (g->t[im->in[0]].dtype != DT_F16 || g->t[op->out[0]].dtype != DT_F16) continue;
        gemm_w *w = op->prep.wpack;
        const int64_t M = op->ip[0], K = ip[0] * ip[5] * ip[6];
        if (w->tm != 4 || w->tk != 8 || w->K != K || M != ip[3] * ip[4]) continue;
        const int ks = w->Kp / TK, mblk = (int)((M + MBT * TM - 1) / (MBT * TM));
        const size_t nbb = (size_t)ks * NBT * TN * TK;
        /* the K1 m-chunk path keeps a whole n-block of weights in L1 when it fits (<= 48 KB): leave those */
        if (mblk > k3_ko_maxmb || nbb <= (size_t)k3_ko_minkb * 1024 || w->nblk < nw) continue;
        if (qo->nin > 1) {
            const mbpi_tensor *ct = &g->t[qo->in[1]];
            if (ct->kind != TK_CONST || ct->dtype != DT_F32 || ct->nelem != K) continue;
            int ones = 1;
            for (int64_t k = 0; k < ct->nelem; k++) ones &= ((const float *)ct->data)[k] == 1.0f;
            if (!ones) continue;
        }
        /* nothing else reads the im2col matrix or the quantised rows / scales */
        int other = 0;
        for (int j = 0; j < g->n_ops; j++)
            for (int e = 0; e < g->ops[j].nin; e++) {
                const int t = g->ops[j].in[e];
                if (j != i + 1 && t == im->out[0]) other = 1;
                if (j != i + 2 && (t == qo->out[0] || t == qo->out[1])) other = 1;
            }
        for (int q = 0; q < g->n_out; q++) other |= g->outputs[q] == qo->out[0] || g->outputs[q] == qo->out[1] || g->outputs[q] == im->out[0];
        if (other) continue;
        ko_d *d = calloc(1, sizeof(ko_d));
        d->IC = (int)ip[0]; d->IH = (int)ip[1]; d->IW = (int)ip[2]; d->OH = (int)ip[3]; d->OW = (int)ip[4];
        d->KH = (int)ip[5]; d->KW = (int)ip[6]; d->S = (int)ip[7]; d->PH = (int)ip[9]; d->PW = (int)ip[10];
        d->M = (int)M; d->K = (int)K; d->ks = ks; d->mblk = mblk; d->xt = im->in[0];
        int kc = (int)((size_t)k3_ko_kb * 1024 / ((size_t)mblk * MBT * TM * TK));
        if (kc < 8) kc = 8;
        if (kc > ks) kc = ks;
        d->kc = kc;
        d->pm = xalloc(sizeof(float) * (size_t)d->IH * d->IW);
        d->rs = xalloc(sizeof(float) * (size_t)mblk * MBT * TM);
        d->rsi = xalloc(sizeof(float) * (size_t)mblk * MBT * TM);
        d->ach = xalloc((size_t)mblk * kc * MBT * TM * TK);
        d->part = xalloc(sizeof(int32_t) * (size_t)w->nblk * mblk * MBT * NBT * TM * TN);
        op->ko = d;
        im->impl = 2; im->dcskip = 1;
        qo->impl = 2; qo->dcskip = 1;
        n++;
    }
    return n;
#endif
}
#ifndef K3_NO_IME
typedef struct { gemm_ctx *c; ko_d *d; const uint16_t *x; int k0, kc, last; } ko_ctx;
static void ko_pm_range(void *vc, int64_t p0, int64_t p1, int wid)
{
    (void)wid;
    ko_ctx *x = vc;
    k3_f16_pixmax(x->x, x->d->IC, x->d->pm, p0, p1);
}
static void ko_rs_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    ko_ctx *x = vc;
    const ko_d *d = x->d;
    for (int64_t m = m0; m < m1; m++) {
        float amax = 0.0f;
        if (m < d->M) {
            const int oh = (int)(m / d->OW), ow = (int)(m % d->OW);
            for (int kh = 0; kh < d->KH; kh++) {
                const int ih = oh * d->S - d->PH + kh;
                if (ih < 0 || ih >= d->IH) continue;
                for (int kw = 0; kw < d->KW; kw++) {
                    const int iw = ow * d->S - d->PW + kw;
                    if (iw < 0 || iw >= d->IW) continue;
                    const float v = d->pm[(size_t)ih * d->IW + iw];
                    amax = v > amax ? v : amax;
                }
            }
        }
        const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
        d->rs[m] = sc;
        d->rsi[m] = 1.0f / sc;
    }
}
/* chunk [k0, k0 + kc) of m-blocks [b0, b1) into the shared packed chunk */
static void ko_prod_range(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    ko_ctx *x = vc;
    const ko_d *d = x->d;
    const int kc = x->kc, IC = d->IC, rows = MBT * TM;
    const int64_t kb0 = (int64_t)x->k0 * TK, kb1 = (int64_t)(x->k0 + kc) * TK;
    int8_t *st = scratch(5, (size_t)rows * kc * TK + 64);
    for (int64_t mb = b0; mb < b1; mb++) {
        for (int r = 0; r < rows; r++) {
            const int64_t m = mb * rows + r;
            int8_t *o = st + (size_t)r * kc * TK;
            if (m >= d->M) { memset(o, 0, (size_t)kc * TK); continue; }
            const int oh = (int)(m / d->OW), ow = (int)(m % d->OW);
            const float inv = d->rsi[m];
            for (int64_t k = kb0; k < kb1;) {
                if (k >= d->K) { memset(o + (k - kb0), 0, (size_t)(kb1 - k)); break; }
                const int t = (int)(k / IC), ic = (int)(k % IC), kh = t / d->KW, kw = t % d->KW;
                int64_t run = IC - ic;
                if (run > kb1 - k) run = kb1 - k;
                const int ih = oh * d->S - d->PH + kh, iw = ow * d->S - d->PW + kw;
                if (ih < 0 || ih >= d->IH || iw < 0 || iw >= d->IW) memset(o + (k - kb0), 0, (size_t)run);
                else k3_f16_ko_quant(x->x + ((size_t)ih * d->IW + iw) * IC + ic, o + (k - kb0), run, inv);
                k += run;
            }
        }
        int8_t *dst = d->ach + (size_t)mb * kc * rows * TK;
        for (int i = 0; i < MBT; i++)
            pack_rows_x100(st + (size_t)i * TM * kc * TK, (size_t)kc * TK, TM, dst + (size_t)i * TM * TK, (size_t)MBT * TM * TK);
    }
}
/* ns slabs of one 2 x 4 block, int32 tiles at cb in [i][j] order (gemm_block's), from zero when first */
static inline void ko_kloop(const int8_t *a, const int8_t *b, long ns, int32_t *cb, long first)
{
    __asm__ volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "beqz %[f], 5f\n vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n vmv.v.i v20, 0\n vmv.v.i v22, 0\n j 6f\n"
        "5:\n vle32.v v8, (%[c])\n addi t1, %[c], 64\n vle32.v v12, (t1)\n addi t1, t1, 64\n vle32.v v16, (t1)\n addi t1, t1, 64\n vle32.v v20, (t1)\n"
        "addi t1, t1, 64\n vle32.v v10, (t1)\n addi t1, t1, 64\n vle32.v v14, (t1)\n addi t1, t1, 64\n vle32.v v18, (t1)\n addi t1, t1, 64\n vle32.v v22, (t1)\n"
        "6:\n li t0, 32\n vsetvli zero, t0, e8, m1, ta, ma\n"
        "1:\n vle8.v v0, (%[a])\n addi t2, %[a], 32\n vle8.v v1, (t2)\n vle8.v v2, (%[b])\n addi t2, %[b], 32\n vle8.v v3, (t2)\n"
        "k3_vmadot_s8 v8, v0, v2\n k3_vmadot_s8 v10, v1, v2\n k3_vmadot_s8 v12, v0, v3\n k3_vmadot_s8 v14, v1, v3\n"
        "addi t2, %[b], 64\n vle8.v v4, (t2)\n addi t2, %[b], 96\n vle8.v v5, (t2)\n"
        "k3_vmadot_s8 v16, v0, v4\n k3_vmadot_s8 v18, v1, v4\n k3_vmadot_s8 v20, v0, v5\n k3_vmadot_s8 v22, v1, v5\n"
        "addi %[a], %[a], 64\n addi %[b], %[b], 128\n addi %[k], %[k], -1\n bnez %[k], 1b\n"
        "vsetivli zero, 16, e32, m2, ta, ma\n vse32.v v8, (%[c])\n addi t1, %[c], 64\n vse32.v v12, (t1)\n addi t1, t1, 64\n vse32.v v16, (t1)\n addi t1, t1, 64\n vse32.v v20, (t1)\n"
        "addi t1, t1, 64\n vse32.v v10, (t1)\n addi t1, t1, 64\n vse32.v v14, (t1)\n addi t1, t1, 64\n vse32.v v18, (t1)\n addi t1, t1, 64\n vse32.v v22, (t1)\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(ns)
        : [c] "r"(cb), [f] "r"(first)
        : "t0", "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}
/* worker wid's n-blocks against every m-block for the chunk; on the last chunk each block's epilogue right after it */
static void ko_gemm_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    init_tiles();
    ko_ctx *x = vc;
    gemm_ctx *c = x->c;
    const ko_d *d = x->d;
    gemm_w *w = c->w;
    const int nwk = mbpi_pool_size(), per = (w->nblk + nwk - 1) / nwk;
    const int kc = x->kc, tt = TM * TK, tsz = TM * TN;
    float *ybuf = scratch(0, sizeof(float) * (MBT * NBT + 1) * tsz);
    for (int64_t u = u0; u < u1; u++) {
        const int nb0 = (int)u * per, nb1 = nb0 + per < w->nblk ? nb0 + per : w->nblk;
        for (int nb = nb0; nb < nb1; nb++) {
            const int8_t *bp = w->bp + ((size_t)nb * d->ks + x->k0) * NBT * tt;
            for (int mb = 0; mb < d->mblk; mb++) {
                int32_t *cb = d->part + ((size_t)nb * d->mblk + mb) * MBT * NBT * tsz;
                ko_kloop(d->ach + (size_t)mb * kc * MBT * tt, bp, x->kc, cb, x->k0 == 0);
                if (x->last) block_epilogue(c, cb, mb * MBT, nb * NBT, ybuf);
            }
        }
    }
}
static void ko_run(mbpi_graph *g, mbpi_op *op, gemm_ctx *c)
{
    ko_d *d = op->ko;
    ko_ctx x = {c, d, (const uint16_t *)mbpi_ptr(g, d->xt), 0, 0, 0};
    const int nw = mbpi_pool_size();
    static int dbg = -1;                       /* K3_KO_DBG (timing only, wrong results): 1 no production, 2 no GEMM */
    if (dbg < 0) { const char *e = getenv("K3_KO_DBG"); dbg = e ? atoi(e) : 0; }
    const int64_t npx = (int64_t)d->IH * d->IW, mrows = (int64_t)d->mblk * MBT * TM;
    if (npx * d->IC < k3_par_min || nw == 1) ko_pm_range(&x, 0, npx, 0); else mbpi_parallel(npx, 1, ko_pm_range, &x);
    if (nw == 1) ko_rs_range(&x, 0, mrows, 0); else mbpi_parallel(mrows, 1, ko_rs_range, &x);
    c->rs = d->rs;
    for (int mt = 0; mt < d->mblk * MBT; mt++) build_pats(c, mt);
    for (int k0 = 0; k0 < d->ks; k0 += d->kc) {
        x.k0 = k0; x.kc = d->ks - k0 < d->kc ? d->ks - k0 : d->kc; x.last = k0 + x.kc >= d->ks;
        if (!(dbg & 1)) { if (nw == 1) ko_prod_range(&x, 0, d->mblk, 0); else mbpi_parallel(d->mblk, 1, ko_prod_range, &x); }
        if (!(dbg & 2)) { if (nw == 1) ko_gemm_range(&x, 0, 1, 0); else mbpi_parallel(nw, 1, ko_gemm_range, &x); }
    }
}
#endif
static void gemm_run_inner(mbpi_graph *g, mbpi_op *op);
void k3_f16_silu_par(void *y, int64_t n);
extern int k3_silu_blk;
int k3_dc_run(mbpi_graph *g, mbpi_op *op);
static void gemm_run(mbpi_graph *g, mbpi_op *op)
{
    if (op->dc && k3_dc_run(g, op)) return;     /* (k3_dconv) direct conv, silu applied in its epilogue */
    gemm_run_inner(g, op);
    /* (k3_dconv) a fused silu (k3_f16_prepare silu_try): one parallel pass over the binary16 output at full vector length */
    if (op->relu_to > 0 && g->ops[op->relu_to].kind == K_SILU && !k3_silu_blk && g->t[g->ops[op->relu_to].out[0]].dtype == DT_F16)
        k3_f16_silu_par(mbpi_ptr(g, g->ops[op->relu_to].out[0]), g->t[g->ops[op->relu_to].out[0]].nelem);
}
static void gemm_run_inner(mbpi_graph *g, mbpi_op *op)
{
    init_tiles();
#ifdef K3_NO_IME
    if (k3_blis <= 0) { mbpi_ref_run(g, op); return; }
#endif
    gemm_w *w = op->prep.wpack;
    gemm_ctx c = {0};
    c.g = g;
    c.op = op;
    c.w = w;
    if (g_prod.op == op) { c.prod = g_prod.fn; c.pctx = g_prod.ctx; g_prod.op = NULL; }
    c.x = IN(0);
    c.rs = IN(1);
    c.M = (int)P(0);
    c.ks = w->Kp / TK;
    const int mbr = MBT * TM;
    c.mblk = (c.M + mbr - 1) / mbr;
    c.Mp = c.mblk * mbr;
    c.rsp = (k3_skip_epilogue == 0 || k3_skip_epilogue == 2) ? shared_scratch(1, sizeof(double) * (size_t)c.mblk * MBT * TM * TN * NBT) : NULL;
    c.rsp32 = shared_scratch(3, sizeof(float) * (size_t)c.mblk * MBT * TM * TN * 2);
    if (op->kind == K_LINEAR3_DQ_S8) {
        w->N0 = (int)P(2); w->N1 = (int)P(3); w->N2 = (int)P(4);
        c.out[0] = OUT(0); c.out[1] = OUT(1); c.out[2] = op->nout > 2 ? OUT(2) : NULL;
    } else {
        w->N0 = w->N; w->N1 = w->N2 = 0;
        c.out[0] = OUT(0);
        c.addend = op->kind == K_LINEAR_DQ_ADD_S8 ? IN(2) : NULL;
    }
    k3_epi16 e16;
    {
        int any = 0;
        memset(&e16, 0, sizeof e16);
        for (int j = 0; j < op->nout && j < 3; j++) {
            e16.out[j] = OUT(j);
            any |= e16.is16[j] = g->t[op->out[j]].dtype == DT_F16;
        }
        if (op->kind == K_LINEAR_DQ_ADD_S8) {
            e16.addend = IN(2);
            any |= e16.add16 = g->t[op->in[2]].dtype == DT_F16;
        }
        if (any && op->relu_to > 0 && op->nout == 1 && e16.is16[0]) {    /* fused relu (k3_f16_prepare) */
            e16.out[0] = mbpi_ptr(g, g->ops[op->relu_to].out[0]);
            if (g->ops[op->relu_to].kind == K_SILU) e16.silu = 1; else e16.relu = 1;
        }
        if (any) {
            e16.M = c.M; e16.N = w->N; e16.N0 = w->N0; e16.N1 = w->N1; e16.N2 = w->N2;
            e16.tm = TM; e16.tn = TN; e16.nbt = NBT;
            c.e16 = &e16;
        }
    }
#ifndef K3_NO_IME
    if (op->ko && TM == 4 && c.e16) {         /* (k1-vipl) --ko */
        c.rsp = NULL;
        c.rsp32 = shared_scratch(3, sizeof(float) * (size_t)c.mblk * MBT * TM * TN * 2);
        ko_run(g, op, &c);
        return;
    }
#endif
#ifndef K3_NO_IME
    if (op->dconv && c.e16 && TM == 8) { dconv_run(g, op, &c); return; }
#endif
    if (c.prod && !gemm_mc_taken(&c)) {       /* not the m-chunk path after all: produce every row first */
        gemm_ctx *cp = &c;
        mbpi_parallel(c.mblk, 1, prod_all_range, cp);
        c.prod = NULL;
    }
    { static int dbg = -1; if (dbg < 0) { const char *e = getenv("K3_GEMM_SHAPES"); dbg = e ? atoi(e) : 0; }
      if (dbg) fprintf(stderr, "GEMM M=%d N=%d K=%d tm=%d nblk=%d mblk=%d\n", c.M, w->N, w->K, TM, w->nblk, c.mblk); }
#ifndef K3_NO_IME
    const int x34ok = k3_x34 != 0 && TM == 4 && !c.prod && op->lay != 2 && c.mblk >= 2 * mbpi_pool_size() &&
                      w->nblk >= (k3_x34_nmin > 0 ? k3_x34_nmin : 8);
#else
    const int x34ok = 0;
#endif
    if (k3_blis > 0 || (k3_blis < 0 && !x34ok)) {
        /* --x34 takes the X100 GEMMs (>= 8 n-blocks) the BLIS rule would */
        int dom;
        const mb_hwdesc *h = hwd_get(&dom);
        if ((k3_blis > 0 || mb_blis_select(h, w->Kp)) && bl_run(&c)) return;
    }
#ifndef K3_NO_IME
    const int nw = mbpi_pool_size();
    const size_t mbb = (size_t)c.ks * MBT * TM * TK;
    /* auto: m-chunk order when there are m-blocks for every worker; on the X100 only while one n-block of
     * weights stays in L1 (<= 48 KB; board bench: 1.3-1.9x for N <= 128, slower at K = 4608 / 26000) */
    const size_t nbb = (size_t)c.ks * NBT * TN * TK;
    int t2H = k3_t2_parts;                     /* parts H per n-group: A part + one B n-block in a 384 KB TCM block */
    if (t2H <= 0) { t2H = 1; while (t2H < nw && ((size_t)((c.mblk + t2H - 1) / t2H) * mbb + nbb > TCM_BLK || nw % t2H)) t2H++; }
    /* auto (board kernopt5 g2): weight-heavy layers, >= 2 n-blocks per worker A part + B block in one TCM block (CLIPSeg 8 A100
     * 85.3 -> 78.4 ms, SmolVLA 143.3 -> 137.8; the large-M, N <= 128 ViPlanner convs are slower: 3.15 -> 4.07 ms) */
    const int t2auto = k3_gemm_order < 0 && w->nblk >= 2 * nw && (size_t)((c.mblk + t2H - 1) / t2H) * mbb + nbb <= TCM_BLK;
    if ((k3_gemm_order == 2 || t2auto) && !c.prod && TM == 8 && k3_tcm && mbpi_pool_is_static() && nw > 1) {
        const int H = t2H;
        if (op->lay == 2) { c.ap = (int8_t *)c.x; mbpi_parallel(c.mblk, 1, pats_range, &c); }
        else { c.ap = shared_scratch(0, (size_t)c.Mp * w->Kp); mbpi_parallel(c.mblk, 1, pack_a_range, &c); }
        c.mgroups = H; c.mper = nw / H;        /* m-parts, n-groups */
#ifdef MODELBLASTER_PLATFORM_LINUX
        if (k3_t2_dma > 0) dma_mirror(w, (size_t)w->nblk * nbb);
#endif
        mbpi_parallel(nw, 1, gemm_t2_range, &c);
        return;
    }
    /* --x26 -1 (auto): when a worker's packed activations exceed the L1 (--x26-l1 KB, default 64), i.e. when the A stream
     * comes from the shared L2 (board kernopt8 p2: DA-V2 at 8 X100, K 384 (A chunk 27 KB) 3 x 4 faster, K 1536 2 x 6) */
    /* k3_kernopt9: not with one worker when the pair's weights need the K split (board p1, C2 485 x 3072 -> 768 on one X100:
     * 2 x 6 8.57 vs 3 x 4 8.16 ms; C1 (K 768, no split) 9.47 vs 9.83, and C2 on 4 X100 2.59 vs 2.99 keep 2 x 6): alone on
     * its L2 the A stream is not the limit and 3 x 4's smaller weight chunks win */
    /* --kouter auto (X100 tiles, k3_is_k1): weights over 2 MB and packed activations over 512 KB per worker, so the
     * 3 x 4 / 2 x 6 units would sweep the weights several times */
    {
        extern int k3_is_k1(void);
        const size_t wbytes = (size_t)w->nblk * nbb, abytes = (size_t)c.mblk * mbb;
        const int ko = k3_kouter > 0 || (k3_kouter < 0 && k3_is_k1() && x34ok && wbytes > ((size_t)2 << 20) &&
                                         abytes > (size_t)nw * 512 * 1024);
        if (ko && !c.prod && !k3_mtail && TM == 4 && w->nblk >= nw) {
            if (op->lay == 2) { c.ap = (int8_t *)c.x; mbpi_parallel(c.mblk, 1, pats_range, &c); }
            else { c.ap = shared_scratch(0, (size_t)c.Mp * w->Kp); mbpi_parallel(c.mblk, 1, pack_a_range, &c); }
            c.mgroups = nw;
            { static int dbg = -1; if (dbg < 0) { const char *e = getenv("K3_X34_DBG"); dbg = e ? atoi(e) : 0; }
              if (dbg) fprintf(stderr, "KOUTER M=%d N=%d K=%d nblk=%d mblk=%d units=%d kb=%d\n", c.M, w->N, w->K, w->nblk, c.mblk, nw, k3_kouter_kb); }
            mbpi_parallel(nw, 1, gemm_kouter_range, &c);
            return;
        }
    }
    const int x26_split1 = nw == 1 && (size_t)c.ks * 12 * TN * TK > (size_t)k3_x26_split * 1024;
    if (x34ok && w->bp6 && (k3_x26 > 0 || (k3_x26 < 0 && !x26_split1 && (size_t)((c.mblk + nw - 1) / nw) * mbb > (size_t)k3_x26_l1 * 1024))) {
        /* --x26: K split when a pair's weights (K x 48 B) exceed --x26-split KB, chunks of --x26-kc KB of the pair;
         * units of mper m-blocks as --x34 (fewest whose packed chunk fits --mc-kb) */
        const size_t pbb = (size_t)c.ks * 12 * TN * TK;
        c.x34kc = pbb > (size_t)k3_x26_split * 1024 ? (int)((size_t)k3_x26_kc * 1024 / ((size_t)12 * TN * TK)) : 0;
        const size_t cap = (size_t)(k3_mc_kb > 0 ? k3_mc_kb : 512) * 1024;
        int k = 1;
        while ((size_t)((c.mblk + nw * k - 1) / (nw * k)) * mbb > cap && (c.mblk + nw * k - 1) / (nw * k) > 1) k++;
        c.mper = (c.mblk + nw * k - 1) / (nw * k);
        { static int dbg = -1; if (dbg < 0) { const char *e = getenv("K3_X34_DBG"); dbg = e ? atoi(e) : 0; }
          if (dbg) fprintf(stderr, "X26 M=%d N=%d K=%d nblk=%d mblk=%d mper=%d units=%d kc=%d\n", c.M, w->N, w->K, w->nblk, c.mblk,
                           c.mper, (c.mblk + c.mper - 1) / c.mper, c.x34kc); }
        mbpi_parallel((c.mblk + c.mper - 1) / c.mper, 1, gemm_x26_range, &c);
        return;
    }
    if (x34ok) {
        /* K split when one n-block's weights exceed 32 KB: --x34-kc KB of weights per chunk (default 16) */
        c.x34kc = nbb > 32 * 1024 ? (int)((size_t)(k3_x34_kc > 0 ? k3_x34_kc : 16) * 1024 / ((size_t)NBT * TN * TK)) : 0;
        /* units of mper 3-blocks, k units per worker: every unit sweeps all of the weights (from DRAM / the shared L2), so
         * the fewest units whose packed chunk fits --mc-kb (default 512 KB, half a core's L2 share; board kernopt7 x34d:
         * C2 4 X100 7.9 ms at 2 units per worker (256 KB), 3.5 ms at 1) */
        const int nb3 = (c.M + MB3 * TM - 1) / (MB3 * TM);
        const size_t bbb = (size_t)c.ks * MB3 * TM * TK, cap = (size_t)(k3_mc_kb > 0 ? k3_mc_kb : 512) * 1024;
        int k = 1;
        while ((size_t)((nb3 + nw * k - 1) / (nw * k)) * bbb > cap && (nb3 + nw * k - 1) / (nw * k) > 1) k++;
        c.mper = (nb3 + nw * k - 1) / (nw * k);
        { static int dbg = -1; if (dbg < 0) { const char *e = getenv("K3_X34_DBG"); dbg = e ? atoi(e) : 0; }
          if (dbg) fprintf(stderr, "X34 M=%d N=%d K=%d nblk=%d nb3=%d mper=%d units=%d kc=%d\n", c.M, w->N, w->K, w->nblk, nb3,
                           c.mper, (nb3 + c.mper - 1) / c.mper, c.x34kc); }
        mbpi_parallel((nb3 + c.mper - 1) / c.mper, 1, gemm_x34_range, &c);
        return;
    }
    if (k3_gemm_order != 2 && (k3_gemm_order == 1 || (k3_gemm_order < 0 && c.mblk >= 4 * nw && w->nblk > 1 && (TM == 8 || nbb <= 48 * 1024)))) {
        int cmax = (int)((size_t)(k3_mc_kb > 0 ? k3_mc_kb : TM == 8 ? 48 : 96) * 1024 / mbb);
        if (cmax < 1) cmax = 1;
        int units = (c.mblk + cmax - 1) / cmax;          /* a multiple of the pool size (static split) */
        units = (units + nw - 1) / nw * nw;
        c.mper = (c.mblk + units - 1) / units;
        mbpi_parallel((c.mblk + c.mper - 1) / c.mper, 1, gemm_mc_range, &c);
        return;
    }
    if (op->lay == 2) {                        /* activations already in this layout (k3_layout_plan) */
        c.ap = (int8_t *)c.x;
        mbpi_parallel(c.mblk, 1, pats_range, &c);
    } else {
    c.ap = shared_scratch(0, (size_t)c.Mp * w->Kp);
    { static int nopack = -1; if (nopack < 0) { const char *e = getenv("K3_GEMM_DBG"); nopack = e ? atoi(e) & 1 : 0; }
      if (!nopack) mbpi_parallel(c.mblk, 1, pack_a_range, &c); }   /* K3_GEMM_DBG=1: no pack (timing what-if only) */
    }
    /* units: n-blocks x m-groups; enough units for every worker, n-block weights reused over the group */
    c.mgroups = 1;
    while (c.mgroups < c.mblk && w->nblk * c.mgroups < 4 * nw) c.mgroups++;
    c.mper = (c.mblk + c.mgroups - 1) / c.mgroups;
    c.mgroups = (c.mblk + c.mper - 1) / c.mper;
    mbpi_parallel((int64_t)w->nblk * c.mgroups, 1, gemm_range, &c);
#endif
}

/* ======================================================================== quantize_rows_s8 */
typedef struct { mbpi_graph *g; mbpi_op *op; } opctx;

/* static-RMM fallback (--frm-once 0) in its own function: a _rm intrinsic makes GCC switch frm around every call in
 * the function that contains it (an fsrm, i.e. a vector pipeline drain, before each call; k3_kernopt10) */
static __attribute__((noinline)) void q8_rmm_xc(int8_t *orow, const float *x, const float *ci, int K, float inv)
{
        for (int k = 0; k < K;) {
            size_t vl = __riscv_vsetvl_e32m4(K - k);
            vfloat32m4_t v = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(x + k, vl), __riscv_vle32_v_f32m4(ci + k, vl), vl);
            v = __riscv_vfmul_vf_f32m4(v, inv, vl);
            vint32m4_t q = __riscv_vfcvt_x_f_v_i32m4_rm(v, __RISCV_FRM_RMM, vl);
            q = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(q, 127, vl), -127, vl);
            vint16m2_t q16 = __riscv_vnsra_wx_i16m2(q, 0, vl);
            __riscv_vse8_v_i8m1(orow + k, __riscv_vnsra_wx_i8m1(q16, 0, vl), vl);
            k += (int)vl;
        }
}
static void qrows_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int K = (int)P(1);
    const float *in = IN(0), *ci = IN(1);
    int8_t *out = OUT(0);
    float *rs = OUT(1);
    for (int64_t m = m0; m < m1; m++) {
        const float *x = in + (size_t)m * K;
        size_t vlm = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
        for (int k = 0; k < K;) {
            size_t vl = __riscv_vsetvl_e32m4(K - k);
            vfloat32m4_t v = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(x + k, vl), __riscv_vle32_v_f32m4(ci + k, vl), vl);
            vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, __riscv_vfabs_v_f32m4(v, vl), vl);
            k += (int)vl;
        }
        vfloat32m1_t r = __riscv_vfredmax_vs_f32m4_f32m1(vmax, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm);
        const float amax = __riscv_vfmv_f_s_f32m1_f32(r);
        const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float inv = 1.0f / s;
        rs[m] = s;
        int8_t *orow = k3_lay_row(op, out, K, m);
        if (k3_frm_bits() & 4) k3_q8r_f32c(orow, x, ci, K, inv);
        else if (k3_frm_bits() & 1) {
            float *sb = scratch(6, sizeof(float) * (size_t)K);
            for (int k = 0; k < K;) {
                size_t vl = __riscv_vsetvl_e32m4(K - k);
                vfloat32m4_t v = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(x + k, vl), __riscv_vle32_v_f32m4(ci + k, vl), vl);
                __riscv_vse32_v_f32m4(sb + k, __riscv_vfmul_vf_f32m4(v, inv, vl), vl);
                k += (int)vl;
            }
            k3_q8_i32(orow, sb, K);
        } else
        q8_rmm_xc(orow, x, ci, K, inv);
        k3_lay_done(op, out, K, m, P(0));
    }
}

/* ======================================================================== fp32 GEMM */
/* C[m, n] (+)= sum_k A[m*lda + k] * B[k*ldb + n], row-major, rows m in [m0, m1), all N */
#define sgemm_rows k3_sgemm_rows
void k3_sgemm_rows(const float *A, int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc, int m0,
                   int m1, int K, int N, const float *bias, int accumulate)
{
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m2(N - n0);
        int m = m0;
        for (; m + 4 <= m1; m += 4) {
            vfloat32m2_t c0, c1, c2, c3;
            if (accumulate) {
                c0 = __riscv_vle32_v_f32m2(C + (size_t)m * ldc + n0, vl);
                c1 = __riscv_vle32_v_f32m2(C + (size_t)(m + 1) * ldc + n0, vl);
                c2 = __riscv_vle32_v_f32m2(C + (size_t)(m + 2) * ldc + n0, vl);
                c3 = __riscv_vle32_v_f32m2(C + (size_t)(m + 3) * ldc + n0, vl);
            } else if (bias) {
                c0 = __riscv_vle32_v_f32m2(bias + n0, vl);
                c1 = c0; c2 = c0; c3 = c0;
            } else {
                c0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                c1 = c0; c2 = c0; c3 = c0;
            }
            const float *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
            const float *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat32m2_t bv = __riscv_vle32_v_f32m2(b, vl);
                c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], bv, vl);
                c1 = __riscv_vfmacc_vf_f32m2(c1, a1[k], bv, vl);
                c2 = __riscv_vfmacc_vf_f32m2(c2, a2[k], bv, vl);
                c3 = __riscv_vfmacc_vf_f32m2(c3, a3[k], bv, vl);
            }
            __riscv_vse32_v_f32m2(C + (size_t)m * ldc + n0, c0, vl);
            __riscv_vse32_v_f32m2(C + (size_t)(m + 1) * ldc + n0, c1, vl);
            __riscv_vse32_v_f32m2(C + (size_t)(m + 2) * ldc + n0, c2, vl);
            __riscv_vse32_v_f32m2(C + (size_t)(m + 3) * ldc + n0, c3, vl);
        }
        for (; m < m1; m++) {
            vfloat32m2_t c0 = accumulate ? __riscv_vle32_v_f32m2(C + (size_t)m * ldc + n0, vl)
                              : bias ? __riscv_vle32_v_f32m2(bias + n0, vl) : __riscv_vfmv_v_f_f32m2(0.0f, vl);
            const float *a0 = A + (size_t)m * lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], __riscv_vle32_v_f32m2(b, vl), vl);
            __riscv_vse32_v_f32m2(C + (size_t)m * ldc + n0, c0, vl);
        }
        n0 += (int)vl;
    }
}

/* linear fp32: W [N, K] is transposed at load into [n-block][K][NB] (NB = VLMAX e32 m2) */
typedef struct { float *wt; int NB, nblk, N, K; } lin_w;

static int linear_prepare(mbpi_op *op)
{
    const int K = (int)P(1), N = (int)P(2);
    lin_w *w = calloc(1, sizeof(lin_w));
    w->NB = (int)__riscv_vsetvlmax_e32m2();
    w->N = N;
    w->K = K;
    w->nblk = (N + w->NB - 1) / w->NB;
    w->wt = xalloc(sizeof(float) * (size_t)w->nblk * w->NB * K);
    const float *src = op->wp[0];
    for (int nb = 0; nb < w->nblk; nb++)
        for (int k = 0; k < K; k++)
            for (int j = 0; j < w->NB; j++) {
                const int n = nb * w->NB + j;
                w->wt[((size_t)nb * K + k) * w->NB + j] = n < N ? src[(size_t)n * K + k] : 0.0f;
            }
    op->prep.wpack = w;
    return 1;
}

typedef struct { mbpi_graph *g; mbpi_op *op; int mper, mgroups; } lin_ctx;

static void linear_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    lin_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    lin_w *w = op->prep.wpack;
    const int M = (int)P(0), K = w->K, N = w->N;
    const float *x = IN(0), *bias = op->wp[1];
    float *y = OUT(0);
    float *tmp = scratch(1, sizeof(float) * (size_t)M * w->NB);
    for (int64_t u = u0; u < u1; u++) {
        const int nb = (int)(u / c->mgroups), mg = (int)(u % c->mgroups);
        const int m0 = mg * c->mper, m1 = m0 + c->mper < M ? m0 + c->mper : M;
        const int n0 = nb * w->NB, nn = N - n0 < w->NB ? N - n0 : w->NB;
        const float *bt = w->wt + (size_t)nb * K * w->NB;
        if (nn == w->NB) {
            sgemm_rows(x, K, bt, w->NB, y + n0, N, m0, m1, K, w->NB, bias ? bias + n0 : NULL, 0);
        } else {
            sgemm_rows(x, K, bt, w->NB, tmp, w->NB, m0, m1, K, w->NB, NULL, 0);
            for (int m = m0; m < m1; m++)
                for (int j = 0; j < nn; j++) y[(size_t)m * N + n0 + j] = tmp[(size_t)m * w->NB + j] + (bias ? bias[n0 + j] : 0.0f);
        }
    }
}

static void linear_run(mbpi_graph *g, mbpi_op *op)
{
    lin_w *w = op->prep.wpack;
    const int M = (int)P(0), nw = mbpi_pool_size();
    lin_ctx c = {g, op, M, 1};
    while (c.mgroups < (M + 3) / 4 && w->nblk * c.mgroups < 3 * nw) c.mgroups++;
    c.mper = ((M + c.mgroups - 1) / c.mgroups + 3) / 4 * 4;
    c.mgroups = (M + c.mper - 1) / c.mper;
    mbpi_parallel((int64_t)w->nblk * c.mgroups, 1, linear_range, &c);
}

/* bmm_strided with unit-stride rows: C = A B per (b0, b1) batch. B with unit k-stride (Q K^T) is
 * transposed into scratch first. */
typedef struct { mbpi_graph *g; mbpi_op *op; int mper, mgroups; float *bt; } bmm_ctx;

/* B with unit k-stride (Q K^T): transposed once per batch into shared scratch [batch][K][N] */
static void bmm_tr_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    bmm_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t *p = op->ip;
    const int64_t B1 = p[1], K = p[3], N = p[4];
    const float *b = IN(1);
    for (int64_t u = u0; u < u1; u++) {
        const int64_t x = u / B1, yy = u % B1;
        const float *B = b + p[10] + x * p[11] + yy * p[12];
        float *d = c->bt + u * K * N;
        for (int64_t n = 0; n < N; n++) {
            const float *src = B + n * p[14];
            for (int64_t k = 0; k < K; k++) d[k * N + n] = src[k];
        }
    }
}

static void bmm_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    bmm_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t *p = op->ip;
    const int64_t B1 = p[1], M = p[2], K = p[3], N = p[4];
    const float *a = IN(0), *b = IN(1);
    float *cc = OUT(0);
    for (int64_t u = u0; u < u1; u++) {
        const int64_t bt = u / c->mgroups, mg = u % c->mgroups;
        const int64_t x = bt / B1, yy = bt % B1;
        const float *A = a + p[5] + x * p[6] + yy * p[7];
        float *C = cc + p[15] + x * p[16] + yy * p[17];
        const int m0 = (int)(mg * c->mper), m1 = (int)(m0 + c->mper < M ? m0 + c->mper : M);
        if (c->bt) sgemm_rows(A, p[8], c->bt + bt * K * N, N, C, p[18], m0, m1, (int)K, (int)N, NULL, 0);
        else sgemm_rows(A, p[8], b + p[10] + x * p[11] + yy * p[12], p[13], C, p[18], m0, m1, (int)K, (int)N, NULL, 0);
    }
}

static int bmm_ok(mbpi_op *op)
{
    const int64_t *p = op->ip;
    /* unit k-stride in A, unit n-stride in C, B either n- or k-unit-stride; output fully covered */
    return p[9] == 1 && p[19] == 1 && (p[14] == 1 || p[13] == 1) && p[0] * p[1] * p[2] * p[4] == p[20];
}

static void bmm_run(mbpi_graph *g, mbpi_op *op)
{
    const int64_t *p = op->ip;
    const int64_t nb = p[0] * p[1], M = p[2], K = p[3], N = p[4];
    const int nw = mbpi_pool_size();
    bmm_ctx c = {g, op, (int)M, 1, NULL};
    if (p[14] != 1) {
        c.bt = shared_scratch(2, sizeof(float) * (size_t)(nb * K * N));
        par(nb, nb * K * N, bmm_tr_range, &c);
    }
    const int64_t work = nb * M * N * K;
    if (nw > 1 && work >= 4 * k3_par_min)
        while (c.mgroups < (M + 3) / 4 && nb * c.mgroups < 3 * nw) c.mgroups++;
    c.mper = (int)(((M + c.mgroups - 1) / c.mgroups + 3) / 4 * 4);
    c.mgroups = (int)((M + c.mper - 1) / c.mper);
    if (nw == 1 || work < 4 * k3_par_min) bmm_range(&c, 0, nb * c.mgroups, 0);
    else mbpi_parallel(nb * c.mgroups, 1, bmm_range, &c);
}

/* conv2d: im2col [OH*OW][IC*KH*KW] then out^T = W cols; output NCHW written per (oc) */
typedef struct { float *wt; int KK; } conv_w;

static int conv_prepare(mbpi_op *op)
{
    const int IC = (int)P(1), OC = (int)P(4), KH = (int)P(7), KW = (int)P(8);
    conv_w *w = calloc(1, sizeof(conv_w));
    w->KK = IC * KH * KW;
    w->wt = xalloc(sizeof(float) * (size_t)w->KK * OC);   /* [KK][OC] */
    const float *src = op->wp[0];
    for (int oc = 0; oc < OC; oc++)
        for (int k = 0; k < w->KK; k++) w->wt[(size_t)k * OC + oc] = src[(size_t)oc * w->KK + k];
    op->prep.wpack = w;
    return P(0) == 1;
}

typedef struct { mbpi_graph *g; mbpi_op *op; } conv_ctx;

/* units of CR output pixels: im2col chunk + GEMM + NCHW store, all in per-thread scratch */
#define CR 64
static void conv_unit_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    conv_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    conv_w *w = op->prep.wpack;
    const int IC = (int)P(1), IH = (int)P(2), IW = (int)P(3), OC = (int)P(4), OW = (int)P(6), KH = (int)P(7),
              KW = (int)P(8), SH = (int)P(9), SW = (int)P(10), PH = (int)P(11), PW = (int)P(12), DH = (int)P(13),
              DW = (int)P(14);
    const int OHW = (int)(P(5) * P(6)), KK = w->KK;
    const float *x = IN(0);
    float *y = OUT(0);
    float *col = scratch(1, sizeof(float) * (size_t)CR * KK), *tmp = scratch(2, sizeof(float) * (size_t)CR * OC);
    for (int64_t u = u0; u < u1; u++) {
        const int r0 = (int)u * CR, r1 = r0 + CR < OHW ? r0 + CR : OHW, nr = r1 - r0;
        for (int r = r0; r < r1; r++) {
            const int oh = r / OW, ow = r % OW;
            float *d = col + (size_t)(r - r0) * KK;
            for (int ic = 0; ic < IC; ic++)
                for (int kh = 0; kh < KH; kh++) {
                    const int ih = oh * SH - PH + kh * DH;
                    const float *xr = x + ((size_t)ic * IH + ih) * IW;
                    for (int kw = 0; kw < KW; kw++) {
                        const int iw = ow * SW - PW + kw * DW;
                        *d++ = (ih >= 0 && ih < IH && iw >= 0 && iw < IW) ? xr[iw] : 0.0f;
                    }
                }
        }
        sgemm_rows(col, KK, w->wt, OC, tmp, OC, 0, nr, KK, OC, op->wp[1], 0);
        for (int oc = 0; oc < OC; oc++) {
            float *yo = y + (size_t)oc * OHW + r0;
            for (int r = 0; r < nr; r++) yo[r] = tmp[(size_t)r * OC + oc];
        }
    }
}

static void conv_run(mbpi_graph *g, mbpi_op *op)
{
    conv_ctx c = {g, op};
    const int OHW = (int)(P(5) * P(6));
    const int64_t nu = (OHW + CR - 1) / CR;
    if (mbpi_pool_size() == 1 || nu < 2) conv_unit_range(&c, 0, nu, 0);
    else mbpi_parallel(nu, 1, conv_unit_range, &c);
}

/* conv_transpose2d with kernel == stride, no padding / dilation / groups: one GEMM [IH*IW, IC] x
 * [IC, OC*KH*KW] (the weight as stored), then a scatter of each pixel's OC x KH x KW block */
typedef struct { mbpi_graph *g; mbpi_op *op; float *xt; } ct_ctx;

static int convt_ok(mbpi_op *op)
{
    return P(0) == 1 && P(7) == P(9) && P(8) == P(10) && P(11) == 0 && P(12) == 0 && P(13) == 1 && P(14) == 1 &&
           P(15) == 1 && P(5) == P(2) * P(9) && P(6) == P(3) * P(10);
}

static void convt_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    ct_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int IC = (int)P(1), IH = (int)P(2), IW = (int)P(3), OC = (int)P(4), OW = (int)P(6), KH = (int)P(7),
              KW = (int)P(8);
    const int NO = OC * KH * KW, OHW = (int)(P(5) * P(6));
    const float *b = op->wp[1];
    float *y = OUT(0), *tmp = scratch(2, sizeof(float) * 16 * (size_t)NO);
    for (int64_t u = u0; u < u1; u++) {
        const int p0 = (int)u * 16, p1 = p0 + 16 < IH * IW ? p0 + 16 : IH * IW;
        sgemm_rows(c->xt + (size_t)p0 * IC, IC, op->wp[0], NO, tmp, NO, 0, p1 - p0, IC, NO, NULL, 0);
        for (int p = p0; p < p1; p++) {
            const int ih = p / IW, iw = p % IW;
            const float *t = tmp + (size_t)(p - p0) * NO;
            for (int oc = 0; oc < OC; oc++)
                for (int kh = 0; kh < KH; kh++)
                    for (int kw = 0; kw < KW; kw++)
                        y[(size_t)oc * OHW + (size_t)(ih * KH + kh) * OW + iw * KW + kw] =
                            t[(oc * KH + kh) * KW + kw] + (b ? b[oc] : 0.0f);
        }
    }
}

static void convt_run(mbpi_graph *g, mbpi_op *op)
{
    const int IC = (int)P(1), HW = (int)(P(2) * P(3));
    const float *x = IN(0);
    ct_ctx c = {g, op, shared_scratch(2, sizeof(float) * (size_t)HW * IC)};
    for (int ic = 0; ic < IC; ic++)
        for (int p = 0; p < HW; p++) c.xt[(size_t)p * IC + ic] = x[(size_t)ic * HW + p];
    mbpi_parallel((HW + 15) / 16, 1, convt_range, &c);
}

static void im2col_range(void *vc, int64_t R0, int64_t R1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    {                 /* [IC, IH, IW] -> [OH*OW, IC*KH*KW] */
        const int64_t IC = P(0), IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8),
                      PH = P(9), PW = P(10), DH = P(11), DW = P(12), KK = IC * KH * KW;
        const float *x = IN(0);
        float *y = OUT(0);
        if (P(13) == 1) {             /* NHWC source: KH*KW contiguous IC-element copies per output row */
            for (int64_t r = R0; r < R1; r++) {
                const int64_t oh = r / OW, ow = r % OW;
                float *d = y + r * KK;
                for (int64_t kh = 0; kh < KH; kh++) {
                    const int64_t ih = oh * SH - PH + kh * DH;
                    for (int64_t kw = 0; kw < KW; kw++, d += IC) {
                        const int64_t iw = ow * SW - PW + kw * DW;
                        if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) memcpy(d, x + (ih * IW + iw) * IC, (size_t)IC * 4);
                        else memset(d, 0, (size_t)IC * 4);
                    }
                }
            }
            return;
        }
        for (int64_t r = R0; r < R1; r++) {
            const int64_t oh = r / OW, ow = r % OW;
            float *d = y + r * KK;
            for (int64_t ic = 0; ic < IC; ic++)
                for (int64_t kh = 0; kh < KH; kh++) {
                    const int64_t ih = oh * SH - PH + kh * DH;
                    for (int64_t kw = 0; kw < KW; kw++) {
                        const int64_t iw = ow * SW - PW + kw * DW;
                        *d++ = (ih >= 0 && ih < IH && iw >= 0 && iw < IW) ? x[(ic * IH + ih) * IW + iw] : 0.0f;
                    }
                }
        }
}
}

/* matmul A [M, K] x B [K, N], row-major */
static void matmul_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int M = (int)P(0), K = (int)P(1), N = (int)P(2);
    const int m0 = (int)u0 * 16, m1 = (int)u1 * 16 < M ? (int)u1 * 16 : M;
    sgemm_rows(IN(0), K, IN(1), N, OUT(0), N, m0, m1, K, N, NULL, 0);
}

static void vsoftmax_row(float *x, int n, float scale);

/* sdpa [BH, S, D]: K transposed once (shared), then per (head, 32-row block): scores, softmax, P V */
typedef struct { mbpi_graph *g; mbpi_op *op; float *kt; } sdpa_ctx;

static void sdpa_tr(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    sdpa_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int S = (int)P(1), D = (int)P(2);
    const float *k = IN(1);
    for (int64_t b = b0; b < b1; b++)
        for (int j = 0; j < S; j++)
            for (int d = 0; d < D; d++) c->kt[((size_t)b * D + d) * S + j] = k[((size_t)b * S + j) * D + d];
}

static void sdpa_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    sdpa_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int S = (int)P(1), D = (int)P(2), nb = (S + 31) / 32;
    const float *q = IN(0), *v = IN(2);
    float *y = OUT(0), *sc = scratch(1, sizeof(float) * 32 * (size_t)S);
    const float scale = 1.0f / sqrtf((float)D);
    for (int64_t u = u0; u < u1; u++) {
        const int b = (int)(u / nb), i0 = (int)(u % nb) * 32, i1 = i0 + 32 < S ? i0 + 32 : S;
        sgemm_rows(q + (size_t)b * S * D, D, c->kt + (size_t)b * D * S, S, sc - (size_t)i0 * S, S, i0, i1, D, S, NULL, 0);
        for (int i = i0; i < i1; i++) vsoftmax_row(sc + (size_t)(i - i0) * S, S, scale);
        sgemm_rows(sc - (size_t)i0 * S, S, v + (size_t)b * S * D, D, y + (size_t)b * S * D, D, i0, i1, S, D, NULL, 0);
    }
}

static void sdpa_run(mbpi_graph *g, mbpi_op *op)
{
    const int BH = (int)P(0), S = (int)P(1), D = (int)P(2);
    sdpa_ctx c = {g, op, shared_scratch(2, sizeof(float) * (size_t)BH * S * D)};
    par(BH, (int64_t)BH * S * D, sdpa_tr, &c);
    const int64_t nu = (int64_t)BH * ((S + 31) / 32);
    if (mbpi_pool_size() == 1) sdpa_range(&c, 0, nu, 0);
    else mbpi_parallel(nu, 1, sdpa_range, &c);
}

/* ======================================================================== vector math */
static inline vfloat32m4_t vexp(vfloat32m4_t x, size_t vl)
{
    /* exp(x) = 2^n * p(r), r = x - n ln2, |r| <= ln2/2; degree-6 polynomial (rel. err ~2e-7) */
    x = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(x, -87.3f, vl), 88.3f, vl);
    vfloat32m4_t t = __riscv_vfmul_vf_f32m4(x, 1.44269504088896341f, vl);
    vint32m4_t n = ((k3_frm_bits() & 2) ? __riscv_vfcvt_x_f_v_i32m4(t, vl) : __riscv_vfcvt_x_f_v_i32m4(t, vl));
    vfloat32m4_t nf = __riscv_vfcvt_f_x_v_f32m4(n, vl);
    vfloat32m4_t r = __riscv_vfnmsac_vf_f32m4(x, 0.693359375f, nf, vl);
    r = __riscv_vfnmsac_vf_f32m4(r, -2.12194440e-4f, nf, vl);
    vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.9875691500e-4f, vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.3981999507e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(8.3334519073e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(4.1665795894e-2f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.6666665459e-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(5.0000001201e-1f, vl), vl);
    vfloat32m4_t r2 = __riscv_vfmul_vv_f32m4(r, r, vl);
    p = __riscv_vfmadd_vv_f32m4(p, r2, __riscv_vfadd_vf_f32m4(r, 1.0f, vl), vl);
    vint32m4_t e = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(n, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(e), vl);
}

/* log(x), x > 0 (Cephes logf: x = m 2^e, m in [sqrt(1/2), sqrt(2)), degree-8 polynomial) */
static inline vfloat32m4_t vlog(vfloat32m4_t x, size_t vl)
{
    vint32m4_t xi = __riscv_vreinterpret_v_f32m4_i32m4(x);
    vint32m4_t e = __riscv_vsub_vx_i32m4(__riscv_vsra_vx_i32m4(xi, 23, vl), 127, vl);
    vfloat32m4_t m = __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vor_vx_i32m4(__riscv_vand_vx_i32m4(xi, 0x007fffff, vl), 0x3f800000, vl));
    vbool8_t big = __riscv_vmfgt_vf_f32m4_b8(m, 1.41421356f, vl);
    m = __riscv_vfmul_vf_f32m4_mu(big, m, m, 0.5f, vl);
    e = __riscv_vadd_vx_i32m4_mu(big, e, e, 1, vl);
    vfloat32m4_t f = __riscv_vfsub_vf_f32m4(m, 1.0f, vl), z = __riscv_vfmul_vv_f32m4(f, f, vl);
    vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(7.0376836292e-2f, vl);
    const float c[8] = {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f,
                        -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f};
    for (int i = 0; i < 8; i++) p = __riscv_vfmadd_vv_f32m4(p, f, __riscv_vfmv_v_f_f32m4(c[i], vl), vl);
    p = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), z, vl);
    vfloat32m4_t ef = __riscv_vfcvt_f_x_v_f32m4(e, vl);
    p = __riscv_vfmacc_vf_f32m4(p, -2.12194440e-4f, ef, vl);
    p = __riscv_vfnmsac_vf_f32m4(p, 0.5f, z, vl);
    vfloat32m4_t r = __riscv_vfadd_vv_f32m4(f, p, vl);
    return __riscv_vfmacc_vf_f32m4(r, 0.693359375f, ef, vl);
}

/* tanh(x) = sign(x) (1 - 2 / (exp(2|x|) + 1)) */
static inline vfloat32m4_t vtanh(vfloat32m4_t x, size_t vl)
{
    vfloat32m4_t a = __riscv_vfabs_v_f32m4(x, vl);
    vfloat32m4_t e = vexp(__riscv_vfmul_vf_f32m4(a, 2.0f, vl), vl);
    vfloat32m4_t t = __riscv_vfrsub_vf_f32m4(__riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(e, 1.0f, vl), 2.0f, vl), 1.0f, vl);
    return __riscv_vfsgnj_vv_f32m4(t, x, vl);
}

/* erf(x): Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7) */
static inline vfloat32m4_t verf(vfloat32m4_t x, size_t vl)
{
    vfloat32m4_t a = __riscv_vfabs_v_f32m4(x, vl);
    vfloat32m4_t t = __riscv_vfrdiv_vf_f32m4(__riscv_vfmacc_vf_f32m4(__riscv_vfmv_v_f_f32m4(1.0f, vl), 0.3275911f, a, vl), 1.0f, vl);
    vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.061405429f, vl);
    const float c[4] = {-1.453152027f, 1.421413741f, -0.284496736f, 0.254829592f};
    for (int i = 0; i < 4; i++) p = __riscv_vfmadd_vv_f32m4(p, t, __riscv_vfmv_v_f_f32m4(c[i], vl), vl);
    p = __riscv_vfmul_vv_f32m4(p, t, vl);
    vfloat32m4_t e = vexp(__riscv_vfneg_v_f32m4(__riscv_vfmul_vv_f32m4(a, a, vl), vl), vl);
    vfloat32m4_t y = __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(p, e, vl), 1.0f, vl);
    return __riscv_vfsgnj_vv_f32m4(y, x, vl);
}

static void vsoftmax_row(float *y, int K, float scale)
{
    size_t vlm = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t vm = __riscv_vfmv_v_f_f32m4(-INFINITY, vlm);
    for (int k = 0; k < K;) {
        size_t vl = __riscv_vsetvl_e32m4(K - k);
        vfloat32m4_t t = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(y + k, vl), scale, vl);
        __riscv_vse32_v_f32m4(y + k, t, vl);
        vm = __riscv_vfmax_vv_f32m4_tu(vm, vm, t, vl);
        k += (int)vl;
    }
    const float mx = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vm, __riscv_vfmv_s_f_f32m1(-INFINITY, 1), vlm));
    vfloat32m4_t vs = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
    for (int k = 0; k < K;) {
        size_t vl = __riscv_vsetvl_e32m4(K - k);
        vfloat32m4_t e = vexp(__riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(y + k, vl), mx, vl), vl);
        __riscv_vse32_v_f32m4(y + k, e, vl);
        vs = __riscv_vfadd_vv_f32m4_tu(vs, vs, e, vl);
        k += (int)vl;
    }
    const float inv = 1.0f / __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vs, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
    for (int k = 0; k < K;) {
        size_t vl = __riscv_vsetvl_e32m4(K - k);
        __riscv_vse32_v_f32m4(y + k, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(y + k, vl), inv, vl), vl);
        k += (int)vl;
    }
}

static void softmax_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int K = (int)P(1);
    const float *in = IN(0);
    float *out = OUT(0);
    for (int64_t m = m0; m < m1; m++) {
        const float *x = in + (size_t)m * K;
        float *y = out + (size_t)m * K;
        size_t vlm = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t vm = __riscv_vfmv_v_f_f32m4(-INFINITY, vlm);
        for (int k = 0; k < K;) {
            size_t vl = __riscv_vsetvl_e32m4(K - k);
            vm = __riscv_vfmax_vv_f32m4_tu(vm, vm, __riscv_vle32_v_f32m4(x + k, vl), vl);
            k += (int)vl;
        }
        const float mx = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredmax_vs_f32m4_f32m1(vm, __riscv_vfmv_s_f_f32m1(-INFINITY, 1), vlm));
        vfloat32m4_t vs = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
        for (int k = 0; k < K;) {
            size_t vl = __riscv_vsetvl_e32m4(K - k);
            vfloat32m4_t e = vexp(__riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(x + k, vl), mx, vl), vl);
            if (mx == -INFINITY) e = __riscv_vfmv_v_f_f32m4(NAN, vl);
            __riscv_vse32_v_f32m4(y + k, e, vl);
            vs = __riscv_vfadd_vv_f32m4_tu(vs, vs, e, vl);
            k += (int)vl;
        }
        const float s = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32m4_f32m1(vs, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
        const float inv = 1.0f / s;
        for (int k = 0; k < K;) {
            size_t vl = __riscv_vsetvl_e32m4(K - k);
            __riscv_vse32_v_f32m4(y + k, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(y + k, vl), inv, vl), vl);
            k += (int)vl;
        }
    }
}

static float vsum(const float *x, int K, float sub, int sq)
{
    size_t vlm = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
    for (int k = 0; k < K;) {
        size_t vl = __riscv_vsetvl_e32m4(K - k);
        vfloat32m4_t v = __riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(x + k, vl), sub, vl);
        if (sq) v = __riscv_vfmul_vv_f32m4(v, v, vl);
        acc = __riscv_vfadd_vv_f32m4_tu(acc, acc, v, vl);
        k += (int)vl;
    }
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
}

static void norm_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int K = (int)P(1);
    const float eps = (float)op->fp[0];
    const float *in = IN(0), *ga = op->wp[0], *be = op->wp[1];
    float *out = OUT(0);
    for (int64_t m = m0; m < m1; m++) {
        const float *x = in + (size_t)m * K;
        float *y = out + (size_t)m * K;
        if (op->kind == K_RMS_NORM) {
            const float d = sqrtf(vsum(x, K, 0.0f, 1) / (float)K + eps);
            const float inv = 1.0f / d;
            for (int k = 0; k < K;) {
                size_t vl = __riscv_vsetvl_e32m4(K - k);
                __riscv_vse32_v_f32m4(y + k, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(x + k, vl), inv, vl), vl);
                k += (int)vl;
            }
        } else {
            const float mean = vsum(x, K, 0.0f, 0) / (float)K;
            const float var = vsum(x, K, mean, 1) / (float)K;
            const float rstd = 1.0f / sqrtf(var + eps);
            for (int k = 0; k < K;) {
                size_t vl = __riscv_vsetvl_e32m4(K - k);
                vfloat32m4_t v = __riscv_vfmul_vf_f32m4(__riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(x + k, vl), mean, vl), rstd, vl);
                if (ga) v = __riscv_vfmul_vv_f32m4(v, __riscv_vle32_v_f32m4(ga + k, vl), vl);
                if (be) v = __riscv_vfadd_vv_f32m4(v, __riscv_vle32_v_f32m4(be + k, vl), vl);
                __riscv_vse32_v_f32m4(y + k, v, vl);
                k += (int)vl;
            }
        }
    }
}

/* elementwise over [i0, i1) */
static void ewise_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const float *a = IN(0), *b = op->nin > 1 ? IN(1) : NULL;
    float *y = OUT(0);
    const float sc = (float)op->fp[0];
    for (int64_t i = i0; i < i1;) {
        size_t vl = __riscv_vsetvl_e32m4(i1 - i);
        vfloat32m4_t x = __riscv_vle32_v_f32m4(a + i, vl), r;
        switch (op->kind) {
        case K_ADD: r = __riscv_vfadd_vv_f32m4(x, __riscv_vle32_v_f32m4(b + i, vl), vl); break;
        case K_MUL_SCALAR: r = __riscv_vfmul_vf_f32m4(x, sc, vl); break;
        case K_SILU_MUL: case K_SILU: case K_EWISE1: {      /* x / (1 + exp(-x)) [* b] */
            vfloat32m4_t e = vexp(__riscv_vfneg_v_f32m4(x, vl), vl);
            r = __riscv_vfdiv_vv_f32m4(x, __riscv_vfadd_vf_f32m4(e, 1.0f, vl), vl);
            if (op->kind == K_SILU_MUL) r = __riscv_vfmul_vv_f32m4(r, __riscv_vle32_v_f32m4(b + i, vl), vl);
            break;
        }
        case K_GELU_EXACT: {                                 /* 0.5 x (1 + tanh(u)), tanh(u) = 1 - 2 / (exp(2u) + 1) */
            vfloat32m4_t x3 = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(x, x, vl), x, vl);
            vfloat32m4_t u = __riscv_vfmul_vf_f32m4(__riscv_vfmacc_vf_f32m4(x, 0.044715f, x3, vl), 0.79788456080286536f, vl);
            vfloat32m4_t e = vexp(__riscv_vfmul_vf_f32m4(u, 2.0f, vl), vl);
            vfloat32m4_t th = __riscv_vfrsub_vf_f32m4(__riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(e, 1.0f, vl), 2.0f, vl), 1.0f, vl);
            r = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(x, 0.5f, vl), __riscv_vfadd_vf_f32m4(th, 1.0f, vl), vl);
            break;
        }
        case K_GELU:
            r = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(x, 0.5f, vl),
                                      __riscv_vfadd_vf_f32m4(verf(__riscv_vfmul_vf_f32m4(x, 0.70710678118654752f, vl), vl), 1.0f, vl), vl);
            break;
        case K_TANH: r = vtanh(x, vl); break;
        case K_RELU: r = __riscv_vfmax_vf_f32m4(x, 0.0f, vl); break;
        case K_SIGMOID: r = __riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x, vl), vl), 1.0f, vl), 1.0f, vl); break;
        case K_SOFTPLUS: {                                  /* log1p(exp(x)), x for x > 20 (torch threshold) */
            vfloat32m4_t l = vlog(__riscv_vfadd_vf_f32m4(vexp(x, vl), 1.0f, vl), vl);
            r = __riscv_vmerge_vvm_f32m4(l, x, __riscv_vmfgt_vf_f32m4_b8(x, 20.0f, vl), vl);
            break;
        }
        case K_MUL: r = __riscv_vfmul_vv_f32m4(x, __riscv_vle32_v_f32m4(b + i, vl), vl); break;
        default: r = x;
        }
        __riscv_vse32_v_f32m4(y + i, r, vl);
        i += (int64_t)vl;
    }
}

/* ewise2 add / mul with innermost unit or zero strides (the broadcasts these graphs use) */
static void ewise2_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t *d = op->ip + 1, *sa = op->ip + 7, *sb = op->ip + 13;
    const float *a = IN(0), *b = IN(1);
    float *y = OUT(0);
    const int opc = (int)P(0);
    const int64_t n5 = d[5];
    for (int64_t r = r0; r < r1; r++) {               /* r enumerates (i0..i4) */
        int64_t t = r, idx[5];
        for (int k = 4; k >= 0; k--) { idx[k] = t % d[k]; t /= d[k]; }
        int64_t pa = 0, pb = 0;
        for (int k = 0; k < 5; k++) { pa += idx[k] * sa[k]; pb += idx[k] * sb[k]; }
        float *yo = y + r * n5;
        for (int64_t i = 0; i < n5;) {
            size_t vl = __riscv_vsetvl_e32m4(n5 - i);
            vfloat32m4_t va = sa[5] ? __riscv_vle32_v_f32m4(a + pa + i, vl) : __riscv_vfmv_v_f_f32m4(a[pa], vl);
            vfloat32m4_t vb = sb[5] ? __riscv_vle32_v_f32m4(b + pb + i, vl) : __riscv_vfmv_v_f_f32m4(b[pb], vl);
            vfloat32m4_t vr = opc == 0 ? __riscv_vfadd_vv_f32m4(va, vb, vl) : __riscv_vfmul_vv_f32m4(va, vb, vl);
            __riscv_vse32_v_f32m4(yo + i, vr, vl);
            i += (int64_t)vl;
        }
    }
}

static void rope_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int H = (int)P(1), half = (int)P(2);
    const float *in = IN(0), *ct = IN(1), *st = IN(2);
    float *out = OUT(0);
    for (int64_t r = r0; r < r1; r++)
        for (int h = 0; h < H; h++) {
            const float *x = in + ((size_t)r * H + h) * 2 * half;
            float *y = out + ((size_t)r * H + h) * 2 * half;
            for (int j = 0; j < half;) {
                size_t vl = __riscv_vsetvl_e32m4(half - j);
                vfloat32m4_t x1 = __riscv_vle32_v_f32m4(x + j, vl), x2 = __riscv_vle32_v_f32m4(x + half + j, vl);
                vfloat32m4_t cc = __riscv_vle32_v_f32m4(ct + (size_t)r * half + j, vl), ss = __riscv_vle32_v_f32m4(st + (size_t)r * half + j, vl);
                __riscv_vse32_v_f32m4(y + j, __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(x1, cc, vl), __riscv_vfmul_vv_f32m4(x2, ss, vl), vl), vl);
                __riscv_vse32_v_f32m4(y + half + j, __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(x2, cc, vl), __riscv_vfmul_vv_f32m4(x1, ss, vl), vl), vl);
                j += (int)vl;
            }
        }
}

/* strided_copy: rows of the innermost dim; unit stride -> memcpy */
static void scopy_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t off = P(0), *d = op->ip + 1, *s = op->ip + 7;
    const size_t es = mbpi_esz(g->t[op->in[0]].dtype);
    const uint8_t *in = IN(0);
    uint8_t *out = OUT(0);
    for (int64_t r = r0; r < r1; r++) {
        int64_t t = r, b = off;
        for (int k = 4; k >= 0; k--) { b += (t % d[k]) * s[k]; t /= d[k]; }
        uint8_t *o = out + (size_t)r * d[5] * es;
        if (s[5] == 1) memcpy(o, in + b * es, (size_t)d[5] * es);
        else if (es == 4) {
            const float *src = (const float *)in + b;
            float *dst = (float *)o;
            for (int64_t i = 0; i < d[5]; i++) dst[i] = src[i * s[5]];
        } else for (int64_t i = 0; i < d[5]; i++) memcpy(o + i * es, in + (b + i * s[5]) * es, es);
    }
}


/* ======================================================================== row op + quantize_rows_s8 */
/* A norm or elementwise op whose output is read by the next op, a quantize_rows_s8 over the same rows:
 * one pass per chunk of rows (producer rows, then their quantisation while they are in L1), one pool
 * dispatch instead of two. The producer output is still written, so later readers are unaffected, and both
 * halves run the same code as the separate kernels: byte-identical results. */
int k3_rowq_mode = 0;

static int rowq_producer(mbpi_op *op)
{
    switch (op->kind) {
    case K_LAYER_NORM: case K_RMS_NORM: case K_SILU_MUL: case K_GELU_EXACT: case K_GELU: case K_SILU: case K_MUL:
    case K_ADD: case K_RELU: case K_SIGMOID: case K_TANH: return 1;
    case K_EWISE1: return P(0) == 14;
    default: return 0;
    }
}

int k3_rowq_fuse(mbpi_graph *g)
{
    int n = 0;
    if (!k3_rowq_mode) return 0;
    for (int i = 0; i + 1 < g->n_ops; i++) {
        mbpi_op *op = &g->ops[i], *q = &g->ops[i + 1];
        if (op->impl != 1 || q->impl != 1 || q->kind != K_QUANTIZE_ROWS_S8 || !rowq_producer(op)) continue;
        if (g->t[q->in[0]].data != g->t[op->out[0]].data || g->t[q->in[0]].nelem != g->t[op->out[0]].nelem) continue;
        const int64_t M = q->ip[0], K = q->ip[1];
        if (op->kind == K_LAYER_NORM || op->kind == K_RMS_NORM) { if (op->ip[0] != M || op->ip[1] != K) continue; }
        else if ((op->kind == K_EWISE1 ? op->ip[1] : op->ip[0]) != M * K) continue;
        op->impl = 4;
        op->prep.npad = i + 1;          /* index of the fused quantize op */
        q->impl = 2;
        n++, i++;
    }
    return n;
}

typedef struct { mbpi_graph *g; mbpi_op *op, *q; int64_t K, rows; } rowq_ctx;
static void rowq_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    rowq_ctx *c = vc;
    opctx pc = {c->g, c->op}, qc = {c->g, c->q};
    const int norm = c->op->kind == K_LAYER_NORM || c->op->kind == K_RMS_NORM;
    for (int64_t m = m0; m < m1; m += c->rows) {
        const int64_t e = m + c->rows < m1 ? m + c->rows : m1;
        if (norm) norm_range(&pc, m, e, wid);
        else ewise_range(&pc, m * c->K, e * c->K, wid);
        qrows_range(&qc, m, e, wid);
    }
}

void k3_f16_i2cq_run(mbpi_graph *g, mbpi_op *op);
void k3_rowq_run(mbpi_graph *g, mbpi_op *op)
{
    if (op->kind == K_IM2COL) { k3_f16_i2cq_run(g, op); return; }     /* fp16 im2col + quantize (kern_f16.c) */
    mbpi_op *q = &g->ops[op->prep.npad];
    rowq_ctx c = {g, op, q, q->ip[1], 0};
    c.rows = 16384 / (4 * c.K) > 1 ? 16384 / (4 * c.K) : 1;
    k3_lay_par(q, q->ip[0], q->ip[0] * q->ip[1] * k3_rowop_w, rowq_range, &c);
}

static int ewise_costly(int kind)
{
    return kind == K_SILU_MUL || kind == K_GELU_EXACT || kind == K_SILU || kind == K_GELU || kind == K_TANH ||
           kind == K_SOFTPLUS || kind == K_SIGMOID;
}
/* element grain: 8192 as before, smaller for short costly ops so every worker gets a share (multiple of 64) */
static int64_t ewise_grain(int64_t n)
{
    int64_t g = (n + 4 * mbpi_pool_size() - 1) / (4 * mbpi_pool_size());
    g = (g + 63) & ~(int64_t)63;
    return g > 8192 ? 8192 : g < 64 ? 64 : g;
}

/* ======================================================================== dispatch */
int k3_opt_prepare(mbpi_graph *g, mbpi_op *op)
{
    (void)g;
    switch (op->kind) {
    case K_LINEAR_DQ_S8: return gemm_prepare(op, (int)P(2), (int)P(1));
    case K_LINEAR_DQ_ADD_S8: return gemm_prepare(op, (int)P(2), (int)P(1));
    case K_LINEAR3_DQ_S8: return gemm_prepare(op, (int)(P(2) + P(3) + P(4)), (int)P(1));
    case K_QUANTIZE_ROWS_S8: return 1;
    case K_LINEAR: return linear_prepare(op);
    case K_BMM_STRIDED: return bmm_ok(op);
    case K_CONV2D: return conv_prepare(op);
    case K_SOFTMAX: case K_LAYER_NORM: case K_RMS_NORM: case K_ROPE_HALF: case K_SILU_MUL: case K_GELU_EXACT:
    case K_ADD: case K_MUL_SCALAR: case K_STRIDED_COPY: case K_SILU: case K_GELU: case K_TANH: case K_SOFTPLUS:
    case K_MUL: case K_RELU: case K_SIGMOID: case K_MATMUL: return 1;
    case K_SDPA: return P(3) == 0 || P(3) == P(1);     /* unequal key / value length (vq-ports): kern_attn or the reference */
    case K_CONV_T2D: return convt_ok(op);
    case K_IM2COL: return 1;
    case K_EWISE1: return P(0) == 14;
    case K_EWISE2: return (P(0) == 0 || P(0) == 2) && op->fp[0] == 1.0 &&
                          (op->ip[7 + 5] == 0 || op->ip[7 + 5] == 1) && (op->ip[13 + 5] == 0 || op->ip[13 + 5] == 1);
    default: return 0;
    }
}

void k3_opt_run(mbpi_graph *g, mbpi_op *op)
{
    opctx c = {g, op};
    switch (op->kind) {
    case K_LINEAR_DQ_S8: case K_LINEAR_DQ_ADD_S8: case K_LINEAR3_DQ_S8: gemm_run(g, op); break;
    case K_QUANTIZE_ROWS_S8: k3_lay_par(op, P(0), P(0) * P(1) * k3_rowop_w, qrows_range, &c); break;
    case K_LINEAR: linear_run(g, op); break;
    case K_BMM_STRIDED: bmm_run(g, op); break;
    case K_CONV2D: conv_run(g, op); break;
    case K_CONV_T2D: convt_run(g, op); break;
    case K_SDPA: sdpa_run(g, op); break;
    case K_IM2COL: par(P(3) * P(4), P(3) * P(4) * P(0) * P(5) * P(6), im2col_range, &c); break;
    case K_MATMUL: par((P(0) + 15) / 16, P(0) * P(1) * P(2) / 8, matmul_range, &c); break;
    case K_SOFTMAX: par(P(0), P(0) * P(1) * k3_rowop_w, softmax_range, &c); break;
    case K_LAYER_NORM: case K_RMS_NORM: par(P(0), P(0) * P(1) * k3_rowop_w, norm_range, &c); break;
    case K_ROPE_HALF: par(P(0), P(0) * P(1) * P(2) * 2, rope_range, &c); break;
    case K_EWISE1:
        if (P(1) * k3_rowop_w < k3_par_min || mbpi_pool_size() == 1) ewise_range(&c, 0, P(1), 0);
        else mbpi_parallel(P(1), ewise_grain(P(1)), ewise_range, &c);
        break;
    case K_SILU_MUL: case K_GELU_EXACT: case K_ADD: case K_MUL_SCALAR: case K_SILU: case K_GELU: case K_TANH:
    case K_SOFTPLUS: case K_MUL: case K_RELU: case K_SIGMOID: {
        const int64_t w = P(0) * (ewise_costly(op->kind) ? k3_rowop_w : 1);
        if (w < k3_par_min || mbpi_pool_size() == 1) ewise_range(&c, 0, P(0), 0);
        else mbpi_parallel(P(0), ewise_grain(P(0)), ewise_range, &c);
        break;
    }
    case K_EWISE2: {
        const int64_t *d = op->ip + 1;
        par(d[0] * d[1] * d[2] * d[3] * d[4], d[0] * d[1] * d[2] * d[3] * d[4] * d[5], ewise2_range, &c);
        break;
    }
    case K_STRIDED_COPY: {
        const int64_t *d = op->ip + 1;
        par(d[0] * d[1] * d[2] * d[3] * d[4], d[0] * d[1] * d[2] * d[3] * d[4] * d[5], scopy_range, &c);
        break;
    }
    default: mbpi_ref_run(g, op);
    }
}

/* ======================================================================== compile-time activation layout */
/* k3_layout_plan: for each int8 activation tensor t (TK_BUF, not a graph input / output, no alias view) produced
 * as out[0] of a quantize_rows_s8 (plain impl 1, fp16 impl 5 incl. the im2col-fused one, or fused into a row op:
 * impl 2) whose readers are all int8 GEMMs (in[0] = t, same M and K, prepared on the producer's pool, one tile
 * shape): t is reallocated in the GEMMs' packed A layout, the producer gets lay 1 (rows staged per m-tile and
 * packed by the producing worker), the GEMMs lay 2 (no runtime pack; only the row-scale patterns are built).
 * Tensors that fail a test stay row-major: the consumer packs at run time (the relayout of a cross-pool or
 * multi-layout hand-off). --layout 0 turns the pass off; the feed / dump mode and K3_NO_IME builds never plan. */
int k3_layout_mode = 1;
static int lay_reader_ok(mbpi_graph *g, mbpi_op *r, int t, const mbpi_op *q, int *tm, int *tk)
{
    if (r->kind != K_LINEAR_DQ_S8 && r->kind != K_LINEAR3_DQ_S8 && r->kind != K_LINEAR_DQ_ADD_S8) return 0;
    if (r->impl != 1 && !(r->impl == 5 && k3_f16_epi)) return 0;
    if (r->in[0] != t || r->cl != q->cl || !r->prep.wpack) return 0;
    for (int j = 1; j < r->nin; j++) if (r->in[j] == t) return 0;
    const gemm_w *w = r->prep.wpack;
    if (r->ip[0] != q->ip[0] || w->K != q->ip[1]) return 0;
    if (*tm && (*tm != w->tm || *tk != w->tk)) return 0;
    *tm = w->tm; *tk = w->tk;
    (void)g;
    return 1;
}
int k3_lay_stem = 1;   /* (k1-vipl) --lay-stem: 1 packed layout behind stem im2cols too, 0 not, -1 auto (K1: 0) */
int k3_layout_plan(mbpi_graph *g)
{
#ifdef K3_NO_IME
    (void)g;
    return 0;
#else
    extern int k3_i2cq_grp;
    /* --layout 2 (k3_kernopt9; -1 auto = 2 on the X100): only the quantizes fused into an im2col (their batched row
     * producer writes the packed tiles itself, i2cq_rangeB); 1: every eligible quantize */
    const int lmode = k3_layout_mode < 0 ? (mbpi_backend == BK_X100 ? 2 : 0) : k3_layout_mode;
    if (!lmode || k3_i2cq_grp) return 0;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        mbpi_op *q = &g->ops[i];
        if (q->kind != K_QUANTIZE_ROWS_S8 || q->lay) continue;
        if (lmode == 2) {
            int fused = 0;
            for (int j = 0; j < g->n_ops && !fused; j++)
                fused = g->ops[j].kind == K_IM2COL && g->ops[j].impl == 4 && g->ops[j].prep.npad == i;
            if (!fused) continue;
        }
        if (q->impl != 1 && q->impl != 2 && q->impl != 5) continue;
        /* (k1-vipl) --lay-stem 0: no packed layout behind an NCHW (stem) im2col: its row gather (i2cs) writes rows, and the
         * per-tile packing of short rows (K 49 / 147) costs more than the GEMM's own pack (board, ViPlanner K1 c0: depth stem
         * im2col + GEMM 20.3 -> 15.6 ms, RGB stem 35.5 -> 26.0 ms). Placement only: byte-identical. -1 auto: off on the K1 */
        {
            extern int k3_lay_stem, k3_is_k1(void);
            const int skip = k3_lay_stem == 0 || (k3_lay_stem < 0 && k3_is_k1());
            int stem = 0;
            for (int j = 0; j < g->n_ops && skip && !stem; j++)
                stem = g->ops[j].kind == K_IM2COL && g->ops[j].prep.npad == i && g->ops[j].ip[13] == 0;
            if (stem) continue;
        }
        { const char *e = getenv("K3_LAY_SKIPK");                    /* probe (k3_kernopt10): ",K1,K2," not packed */
          char kb[32]; snprintf(kb, sizeof kb, ",%lld,", (long long)q->ip[1]);
          if (e && strstr(e, kb)) continue; }
        if (q->impl == 2 && !(i > 0 && g->ops[i - 1].impl == 4 && g->ops[i - 1].prep.npad == i)) continue;
        const int t = q->out[0];
        mbpi_tensor *tt = &g->t[t];
        if (tt->kind != TK_BUF || tt->dtype != DT_I8 || tt->nelem != q->ip[0] * q->ip[1]) continue;
        int bad = 0;
        for (int j = 0; j < g->n_in && !bad; j++) bad = g->inputs[j] == t;
        for (int j = 0; j < g->n_out && !bad; j++) bad = g->outputs[j] == t;
        for (int j = 0; j < g->n_tensors && !bad; j++) bad = g->t[j].kind == TK_ALIAS && g->t[j].a == t;
        int tm = 0, tk = 0, nr = 0;
        for (int j = 0; j < g->n_ops && !bad; j++) {
            mbpi_op *r = &g->ops[j];
            if (r == q) continue;
            int reads = 0;
            for (int e = 0; e < r->nin; e++) reads |= r->in[e] == t;
            for (int e = 0; e < r->nout; e++) bad |= r->out[e] == t;      /* a second writer */
            if (!reads) continue;
            if (!lay_reader_ok(g, r, t, q, &tm, &tk)) bad = 1;
            nr++;
        }
        if (bad || !nr) continue;
        const size_t nb = k3_lay_bytes(q->ip[0], q->ip[1], tm, tk);
        free(tt->data);
        tt->data = aligned_alloc(64, (nb + 127) & ~(size_t)63);
        memset(tt->data, 0, (nb + 127) & ~(size_t)63);
        q->lay = 1; q->lay_tm = tm; q->lay_tk = tk;
        for (int j = 0; j < g->n_ops; j++)
            if (&g->ops[j] != q && g->ops[j].nin && g->ops[j].in[0] == t) { g->ops[j].lay = 2; g->ops[j].lay_tm = tm; g->ops[j].lay_tk = tk; }
        n++;
    }
    return n;
#endif
}

/* producer side: row m of the quantize output goes to the worker's m-tile staging rows; the tile is packed when its
 * last row (or the op's last row M - 1) is done. Ranges are tile-aligned (k3_lay_par). */
static __thread int8_t *lay_stage;
static __thread size_t lay_stage_n;
/* k1-opt2 --laymb (X60): stage a whole m-block (MBT m-tiles) and write it with k3_lay_put_block (packed in an L1 / L2
 * buffer, then one contiguous copy: whole 64-byte lines in order) instead of packing each m-tile into the tensor with
 * 8-byte strided stores (each tile writes half of every line of its m-block, at a different time); the producers'
 * ranges become m-block aligned (k3_lay_par). Same bytes in the packed tensor (rows past M zero, as allocated):
 * byte-identical. -1 auto (K1 X100 tiles), 0 off, 1 on. */
int k3_laymb = 0;
static inline int lay_rows(const mbpi_op *q)
{
    extern int k3_is_k1(void);
    static int on = -2;
    if (on == -2) on = k3_laymb > 0 || (k3_laymb < 0 && k3_is_k1());
    return on && q->lay_tm == 4 ? MBT * q->lay_tm : q->lay_tm;
}
int8_t *k3_lay_row(const mbpi_op *q, int8_t *out, int64_t K, int64_t m)
{
    if (!q->lay) return out + (size_t)m * K;
    const int sr = lay_rows(q);
    const size_t need = (size_t)sr * K + 128;
    if (lay_stage_n < need) { free(lay_stage); lay_stage_n = (need + 4095) & ~(size_t)4095; lay_stage = aligned_alloc(64, lay_stage_n); }
    return lay_stage + (size_t)(m % sr) * K;
}
#ifndef K3_NO_IME
/* X100 (TK 8): rows of a staged m-tile -> [k-slab][MBT][TM x TK] tiles (one 64-bit element per slab, strided
 * store; tail slab zero-padded; rows past nrows zero) */
static void pack_rows_x100(const int8_t *r0, size_t K, int nrows, int8_t *d0, size_t dstr)
{
    const int ks = (int)((K + 7) / 8), nfull = (int)(K / 8);
    for (int r = 0; r < TM; r++) {
        int8_t *d = d0 + (size_t)r * TK;
        if (r >= nrows) {
            const size_t vl = __riscv_vsetvl_e64m4(ks);
            for (int s = 0; s < ks;) {
                const size_t v = __riscv_vsetvl_e64m4(ks - s);
                __riscv_vsse64_v_u64m4((uint64_t *)(d + (size_t)s * dstr), (ptrdiff_t)dstr, __riscv_vmv_v_x_u64m4(0, v), v);
                s += (int)v;
            }
            (void)vl;
            continue;
        }
        const int8_t *row = r0 + (size_t)r * K;
        if ((uintptr_t)row & 7) {
            /* k1-envelope: a row that is not 8-byte aligned (K % 8 != 0, e.g. ViPlanner's 7x7 conv on the 1-channel depth,
             * K = 49) is loaded as bytes. The K3 cores take misaligned 64-bit vector loads; the K1's X60 raises SIGBUS
             * (BUS_ADRALN). Same bytes stored, so the packed tile is byte-identical. */
            for (int s = 0; s < nfull;) {
                const size_t v = __riscv_vsetvl_e64m4(nfull - s);
                const vuint8m4_t b = __riscv_vle8_v_u8m4((const uint8_t *)(row + (size_t)s * 8), v * 8);
                __riscv_vsse64_v_u64m4((uint64_t *)(d + (size_t)s * dstr), (ptrdiff_t)dstr,
                                       __riscv_vreinterpret_v_u8m4_u64m4(b), v);
                s += (int)v;
            }
        } else
        for (int s = 0; s < nfull;) {
            const size_t v = __riscv_vsetvl_e64m4(nfull - s);
            __riscv_vsse64_v_u64m4((uint64_t *)(d + (size_t)s * dstr), (ptrdiff_t)dstr,
                                   __riscv_vle64_v_u64m4((const uint64_t *)(row + (size_t)s * 8), v), v);
            s += (int)v;
        }
        if (nfull < ks) {
            int8_t *dt = d + (size_t)nfull * dstr;
            for (int kk = 0; kk < 8; kk++) dt[kk] = (size_t)nfull * 8 + kk < K ? row[nfull * 8 + kk] : 0;
        }
    }
}
#endif
void k3_lay_done(const mbpi_op *q, int8_t *out, int64_t K, int64_t m, int64_t M)
{
#ifdef K3_NO_IME
    (void)q; (void)out; (void)K; (void)m; (void)M;
#else
    if (!q->lay) return;
    const int tm = q->lay_tm, sr = lay_rows(q);
    if (sr != tm) {                              /* --laymb: the whole m-block at its last row */
        if (m % sr != sr - 1 && m != M - 1) return;
        k3_lay_put_block(q, out, K, lay_stage, m / sr, (int)(m % sr + 1));
        return;
    }
    if (m % tm != tm - 1 && m != M - 1) return;
    init_tiles();
    const int64_t mt = m / tm;
    const int nrows = (int)(m - mt * tm + 1);
    const size_t ks = (size_t)((K + TK - 1) / TK), tt = (size_t)TM * TK, dstr = MBT * tt;
    int8_t *d0 = out + (size_t)(mt / MBT) * ks * MBT * tt + (size_t)(mt % MBT) * tt;
    if (TM == 8) k3_pack_vpack_rows(lay_stage, (size_t)K, nrows, d0, dstr);
    else pack_rows_x100(lay_stage, (size_t)K, nrows, d0, dstr);
#endif
}
/* k3_kernopt9: one whole m-block (MBT m-tiles, row-major rows, nrows valid) packed in an L1 buffer and written to its
 * place in one contiguous copy (the per-tile strided stores write 8 bytes into each of ks lines of the packed tensor
 * per row: piecewise write-allocation of every line) */
/* (k1-vipl) --i2gs: while a fused GEMM (--i2gemm) produces its m-chunk, the packed m-blocks go straight into the worker's
 * m-chunk buffer (L1 / L2, reused) instead of the packed tensor in DRAM (whose lines the X60 allocates by a blocking read
 * for ownership, and which the GEMM then reads back); the same bytes reach the K loop: byte-identical */
int k3_i2gs = 0;
static __thread int8_t *g_lay_dst;
static __thread int64_t g_lay_mb0;
static void lay_redirect(int8_t *dst, int64_t mb0) { g_lay_dst = dst; g_lay_mb0 = mb0; }
void k3_lay_put_block(const mbpi_op *q, int8_t *out, int64_t K, const int8_t *rows, int64_t mb, int nrows)
{
#ifdef K3_NO_IME
    (void)q; (void)out; (void)K; (void)rows; (void)mb; (void)nrows;
#else
    init_tiles();
    (void)q;
    const size_t ks = (size_t)((K + TK - 1) / TK), tt = (size_t)TM * TK, dstr = MBT * tt, nb = ks * dstr;
    if (g_lay_dst) {                           /* --i2gs: pack in place into the GEMM's m-chunk buffer */
        int8_t *d = g_lay_dst + (size_t)(mb - g_lay_mb0) * nb;
        for (int i = 0; i < MBT; i++) {
            const int nr = nrows - i * TM < 0 ? 0 : (nrows - i * TM > TM ? TM : nrows - i * TM);
            if (TM == 8) k3_pack_vpack_rows(rows + (size_t)i * TM * K, (size_t)K, nr, d + (size_t)i * tt, dstr);
            else pack_rows_x100(rows + (size_t)i * TM * K, (size_t)K, nr, d + (size_t)i * tt, dstr);
        }
        return;
    }
    static __thread int8_t *pk;
    static __thread size_t npk;
    if (npk < nb) { free(pk); npk = (nb + 4095) & ~(size_t)4095; pk = aligned_alloc(64, npk); }
    for (int i = 0; i < MBT; i++) {
        const int nr = nrows - i * TM < 0 ? 0 : (nrows - i * TM > TM ? TM : nrows - i * TM);
        if (TM == 8) k3_pack_vpack_rows(rows + (size_t)i * TM * K, (size_t)K, nr, pk + (size_t)i * tt, dstr);
        else pack_rows_x100(rows + (size_t)i * TM * K, (size_t)K, nr, pk + (size_t)i * tt, dstr);
    }
    int8_t *d = out + (size_t)mb * nb;
    for (size_t o = 0; o < nb;) {
        const size_t vl = __riscv_vsetvl_e8m8(nb - o);
        __riscv_vse8_v_i8m8(d + o, __riscv_vle8_v_i8m8(pk + o, vl), vl);
        o += vl;
    }
#endif
}
/* tile-aligned split of a packed producer's rows */
typedef struct { mbpi_range_fn fn; void *ctx; int64_t M; int tm; } lay_tramp;
static void lay_tramp_fn(void *vc, int64_t t0, int64_t t1, int wid)
{
    lay_tramp *c = vc;
    const int64_t r1 = t1 * c->tm < c->M ? t1 * c->tm : c->M;
    c->fn(c->ctx, t0 * c->tm, r1, wid);
}
void k3_lay_par_rows(int64_t M, int rows, int64_t work, mbpi_range_fn fn, void *ctx)   /* k3_kernopt9: units of `rows` rows */
{
    lay_tramp c = {fn, ctx, M, rows};
    par((M + rows - 1) / rows, work, lay_tramp_fn, &c);
}
void k3_lay_par(const mbpi_op *q, int64_t M, int64_t work, mbpi_range_fn fn, void *ctx)
{
    if (!q->lay) { par(M, work, fn, ctx); return; }
    lay_tramp c = {fn, ctx, M, lay_rows(q)};
    par((M + q->lay_tm - 1) / q->lay_tm, work, lay_tramp_fn, &c);
}
#ifdef K3_NO_IME
/* consolidated (MERGE_LOG K3-HOST): flags setup_flags sets whose definitions sit in the IME sections above; preview/k1's
 * own `make k1noime` / `make spike` did not link without them. No IME kernel reads them in a K3_NO_IME build. */
int k3_ktouch = 0, k3_kouter = 0, k3_kouter_kb = 16, k3_kc_small = 0;
#endif
