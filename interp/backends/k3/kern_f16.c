/* fp16-storage kernels of the plan interpreter (RVV + Zvfh; ModelBlaster's _f16 contract, f16_ir.py).
 *
 * Storage binary16, math fp32, one round-to-nearest-even rounding on store. Precision per op class:
 *   GEMM-class (linear, matmul, bmm_strided, conv2d via im2col, conv_transpose2d, the two products of sdpa):
 *     fp16 operands, vfwmacc.vf (fp16 x fp16 -> fp32, the product exact), fp32 accumulators in the
 *     reference's k order, bias in fp32 at the reference's position (after the sum; before it for
 *     conv_transpose2d), one rounding to fp16. Byte-identical to the reference C (--check).
 *   add / mul / ewise2 add|mul / relu: native e16 arithmetic. binary32 has p = 24 >= 2*11 + 2 bits, so
 *     fp16(fp32(a op b)) == fp16(a op b) for + and x (double rounding is innocuous): byte-identical.
 *   mul_scalar, rope_half, quantize_rows_s8: widened to fp32, the reference's fp32 operations in order:
 *     byte-identical.
 *   softmax, layer_norm, rms_norm: fp32 statistics; partial sums in vector lanes, final reduction ordered
 *     (vfredosum: deterministic for a given VLEN, so Spike and the board agree), not the reference's
 *     scalar order: held to the fp16 slot bound.
 *   silu / silu_mul / gelu / gelu_tanh / sigmoid / tanh / softplus: fp32 polynomials (kern_opt.c's),
 *     slot bound.
 *   linear_dq*_s8 with fp16 activations: kern_opt.c's IME kernel on an fp32 view of the operands
 *     (the addend widened exactly), result rounded once to fp16: byte-identical.
 *   copies (strided_copy, catn, index_select, upsample, maxpool) move binary16 elements unchanged. */
#include <math.h>
#include <riscv_vector.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mb_interp.h"
#include <pthread.h>

typedef _Float16 h16;
#define IN(i) mbpi_ptr(g, op->in[i])
#define OUT(i) mbpi_ptr(g, op->out[i])
#define P(i) (op->ip[i])

extern int k3_par_min;
/* k1-envelope (track A): K1-only fp16 paths (SpacemiT X60: VLEN 256 like the K3 X100, but 32 KB L1, 512 KB L2 per 4-core
 * cluster, no fp16 IME). --k1opt: -1 auto (on when /proc/cpuinfo names the X60), 0 off, 1 on. Every K1 path keeps each
 * output's fp32 accumulation sequence of the default kernels, so the bytes are the same; the K3 never takes them. */
int k3_k1opt = -1;
/* --k1sel (K1 only, each bit a byte-identical variant, for board A/B): 1 7-row blocks in the K-blocked GEMM (else 4),
 * 2 GEMM 4 x m4 for M <= 64, 4 sdpa P.V 6 rows (else 4), 8 sdpa vector K transpose, 16 direct stride-1 conv, 32 sdpa P.V
 * multi-row, 64 K-blocked GEMM (--hkc k steps per chunk, fp16 outputs, K > hkc), 128 7-row blocks in the plain GEMM,
 * 256 direct conv with the output-column chunk outer and the channel groups inner; (k1-opt2) 512 linear with packed A
 * (K >= --hpk-kmin) on m-major units of --hmb rows, 1024 m-major units of 2 --hmb rows on teams of more than 4 harts,
 * 2048 the rows past the last 7-row group K-blocked in the same chunk loop (and one m-group per unit for M <= 21),
 * 4096 element-wise grains of n / team on the K1 */
int k3_k1sel = 1 | 2 | 16 | 32 | 64 | 256 | 512 | 1024;   /* k1-opt2: 512 / 1024 measured on the five ViTs (v1); 2048 / 4096 opt-in: with them on, base5 regressed 8 % (v2, not separated) */   /* board A/B (f16 ab / ab6 / ab7 / ab9, 2026-12-03): 6-row P.V (4), vector transpose (8) and plain 7-row blocks (128) measured slower or equal */
#define K1SEL(b) (k1_on() && (k3_k1sel & (b)))
static int k1_det = -1;
static int k1_on(void)
{
    if (k3_k1opt >= 0) return k3_k1opt;
    if (k1_det < 0) {
        k1_det = 0;
        FILE *f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char ln[256];
            while (fgets(ln, sizeof ln, f))
                if (strstr(ln, "X60") || strstr(ln, "spacemit,x60")) { k1_det = 1; break; }
            fclose(f);
        }
    }
    return k1_det;
}
int k3_hg_cfg = 0;     /* GEMM register blocking: 0 auto (= 2), 1 = 8 rows x e32m2, 2 = 4 rows x e32m4. Both run at
                        * the vector fp32 FMA rate on the board (bench: A100 ~10.6, X100 13-16 MAC/ns per core);
                        * 2 is 5-12 % faster on the X100 and not slower on the A100 */

static void *xalloc(size_t n)
{
    void *p = aligned_alloc(64, (n + 127) & ~(size_t)63);
    memset(p, 0, (n + 127) & ~(size_t)63);
    return p;
}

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

/* k1-envelope: the SpacemiT K1's X60 harts (VLEN 256 like the K3's X100; 32 KB L1D, 512 KB L2 per cluster). From the
 * "model name" line of /proc/cpuinfo, read once; 0 elsewhere (K3, VENTUNO, hosts). Only speed choices depend on it. */
int k3_cpu_x60(void)
{
    static int v = -1;
    if (v < 0) {
        int r = 0;
#if defined(__riscv) && defined(__linux__)
        FILE *f = fopen("/proc/cpuinfo", "r");
        char ln[256];
        while (f && fgets(ln, sizeof ln, f))
            if (!strncmp(ln, "model name", 10) && strstr(ln, "X60")) { r = 1; break; }
        if (f) fclose(f);
#endif
        v = r;
    }
    return v;
}

/* register blocking for a GEMM with M rows: forced by --hg-cfg, else 4 rows x e32m4 except on the X100 (vlenb 32)
 * for M <= 64, where the 4-row panel [K][32] fp16 outgrows L1 for the few row groups that reuse it (SmolVLA
 * step, M = 50: 57 ms with 8 x m2 vs 71 ms with 4 x m4 on 8 X100) */
static int k1_on(void);
static int cfg_m(int64_t M)
{
    if (k3_hg_cfg) return k3_hg_cfg;
    if (K1SEL(2) || k3_cpu_x60()) return 2;   /* k1-envelope: 4/7 rows x e32m4 beat 8 rows x e32m2 on the X60 (f16 bench b01/b02; students M = 16) */
    return (__riscv_vlenb() == 32 && M <= 64) ? 1 : 2;
}

/* ======================================================================== GEMM
 * C[m, n] = sum_k A[m*lda + k] * B[k*ldb + n] (+ bias[n]) for rows [m0, m1), columns [0, N).
 * out16: C is binary16 (rounded once), else fp32. bias_first: the accumulators start at the bias. */
#define ST2(C, off, c, vl)                                                                                        \
    do {                                                                                                          \
        if (out16) __riscv_vse16_v_f16m1((h16 *)(C) + (off), __riscv_vfncvt_f_f_w_f16m1((c), (vl)), (vl));      \
        else __riscv_vse32_v_f32m2((float *)(C) + (off), (c), (vl));                                             \
    } while (0)
#define ST4(C, off, c, vl)                                                                                        \
    do {                                                                                                          \
        if (out16) __riscv_vse16_v_f16m2((h16 *)(C) + (off), __riscv_vfncvt_f_f_w_f16m2((c), (vl)), (vl));      \
        else __riscv_vse32_v_f32m4((float *)(C) + (off), (c), (vl));                                             \
    } while (0)

static void hgemm_m2(const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1,
                     int K, int N, const h16 *bias, int bias_first, int out16)
{
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m2(N - n0);
        vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(bias + n0, vl), vl) : z;
        vfloat32m2_t init = bias_first ? bv : z;
        const int addb = bias && !bias_first;
        int m = m0;
        for (; m + 8 <= m1; m += 8) {
            vfloat32m2_t c0 = init, c1 = init, c2 = init, c3 = init, c4 = init, c5 = init, c6 = init, c7 = init;
            const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda, *a4 = a3 + lda,
                      *a5 = a4 + lda, *a6 = a5 + lda, *a7 = a6 + lda;
            const h16 *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat16m1_t v = __riscv_vle16_v_f16m1(b, vl);
                c0 = __riscv_vfwmacc_vf_f32m2(c0, a0[k], v, vl);
                c1 = __riscv_vfwmacc_vf_f32m2(c1, a1[k], v, vl);
                c2 = __riscv_vfwmacc_vf_f32m2(c2, a2[k], v, vl);
                c3 = __riscv_vfwmacc_vf_f32m2(c3, a3[k], v, vl);
                c4 = __riscv_vfwmacc_vf_f32m2(c4, a4[k], v, vl);
                c5 = __riscv_vfwmacc_vf_f32m2(c5, a5[k], v, vl);
                c6 = __riscv_vfwmacc_vf_f32m2(c6, a6[k], v, vl);
                c7 = __riscv_vfwmacc_vf_f32m2(c7, a7[k], v, vl);
            }
            if (addb) {
                c0 = __riscv_vfadd_vv_f32m2(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m2(c1, bv, vl);
                c2 = __riscv_vfadd_vv_f32m2(c2, bv, vl); c3 = __riscv_vfadd_vv_f32m2(c3, bv, vl);
                c4 = __riscv_vfadd_vv_f32m2(c4, bv, vl); c5 = __riscv_vfadd_vv_f32m2(c5, bv, vl);
                c6 = __riscv_vfadd_vv_f32m2(c6, bv, vl); c7 = __riscv_vfadd_vv_f32m2(c7, bv, vl);
            }
            ST2(C, (size_t)(m + 0) * ldc + n0, c0, vl); ST2(C, (size_t)(m + 1) * ldc + n0, c1, vl);
            ST2(C, (size_t)(m + 2) * ldc + n0, c2, vl); ST2(C, (size_t)(m + 3) * ldc + n0, c3, vl);
            ST2(C, (size_t)(m + 4) * ldc + n0, c4, vl); ST2(C, (size_t)(m + 5) * ldc + n0, c5, vl);
            ST2(C, (size_t)(m + 6) * ldc + n0, c6, vl); ST2(C, (size_t)(m + 7) * ldc + n0, c7, vl);
        }
        for (; m + 2 <= m1; m += 2) {
            vfloat32m2_t c0 = init, c1 = init;
            const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat16m1_t v = __riscv_vle16_v_f16m1(b, vl);
                c0 = __riscv_vfwmacc_vf_f32m2(c0, a0[k], v, vl);
                c1 = __riscv_vfwmacc_vf_f32m2(c1, a1[k], v, vl);
            }
            if (addb) { c0 = __riscv_vfadd_vv_f32m2(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m2(c1, bv, vl); }
            ST2(C, (size_t)m * ldc + n0, c0, vl);
            ST2(C, (size_t)(m + 1) * ldc + n0, c1, vl);
        }
        for (; m < m1; m++) {
            vfloat32m2_t c0 = init;
            const h16 *a0 = A + (size_t)m * lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) c0 = __riscv_vfwmacc_vf_f32m2(c0, a0[k], __riscv_vle16_v_f16m1(b, vl), vl);
            if (addb) c0 = __riscv_vfadd_vv_f32m2(c0, bv, vl);
            ST2(C, (size_t)m * ldc + n0, c0, vl);
        }
        n0 += (int)vl;
    }
}

/* (k1-envelope, --k1sel 64) K-blocked GEMM on the K1: the B panel [K][32] fp16 is consumed in chunks of KC k steps for
 * every row block before the next chunk, so the chunk stays in the 32 KB L1; the R x 32 fp32 accumulators of a row block
 * go to a scratch between chunks (stored and reloaded exactly), so each output sees the same fp32 FMA sequence. */
int k3_hkc = 128;                   /* --hkc: KC of the K-blocked GEMM (k steps per chunk) */
static __thread float *kcb_p;
static __thread size_t kcb_n;
static float *kcbuf(size_t n)
{
    if (kcb_n < n) { free(kcb_p); kcb_n = (n + 1023) & ~(size_t)1023; kcb_p = aligned_alloc(64, kcb_n * sizeof(float)); }
    return kcb_p;
}
static int hgemm_m4_kc4(const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1,
                         int K, int N, const h16 *bias, int bias_first, int out16, int kc)
{
    const int mr = m0 + (m1 - m0) / 4 * 4;
    if (mr == m0) return m0;
    float *P = kcbuf((size_t)(mr - m0) * 32);
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m4(N - n0);
        vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + n0, vl), vl) : z;
        vfloat32m4_t init = bias_first ? bv : z;
        const int addb = bias && !bias_first;
        for (int k0 = 0; k0 < K; k0 += kc) {
            const int k1 = k0 + kc < K ? k0 + kc : K;
            for (int m = m0; m < mr; m += 4) {
                float *pp = P + (size_t)(m - m0) * 32;
                vfloat32m4_t c0 = k0 ? __riscv_vle32_v_f32m4(pp + 0 * 32, vl) : init; vfloat32m4_t c1 = k0 ? __riscv_vle32_v_f32m4(pp + 1 * 32, vl) : init; vfloat32m4_t c2 = k0 ? __riscv_vle32_v_f32m4(pp + 2 * 32, vl) : init; vfloat32m4_t c3 = k0 ? __riscv_vle32_v_f32m4(pp + 3 * 32, vl) : init;
                const h16 *a0 = A + (size_t)(m + 0) * lda; const h16 *a1 = A + (size_t)(m + 1) * lda; const h16 *a2 = A + (size_t)(m + 2) * lda; const h16 *a3 = A + (size_t)(m + 3) * lda;
                const h16 *b = B + n0 + (size_t)k0 * ldb;
                for (int k = k0; k < k1; k++, b += ldb) {
                    vfloat16m2_t v = __riscv_vle16_v_f16m2(b, vl);
                    c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], v, vl); c1 = __riscv_vfwmacc_vf_f32m4(c1, a1[k], v, vl); c2 = __riscv_vfwmacc_vf_f32m4(c2, a2[k], v, vl); c3 = __riscv_vfwmacc_vf_f32m4(c3, a3[k], v, vl);
                }
                if (k1 < K) {
                    __riscv_vse32_v_f32m4(pp + 0 * 32, c0, vl); __riscv_vse32_v_f32m4(pp + 1 * 32, c1, vl); __riscv_vse32_v_f32m4(pp + 2 * 32, c2, vl); __riscv_vse32_v_f32m4(pp + 3 * 32, c3, vl);
                    continue;
                }
                if (addb) { c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m4(c1, bv, vl); c2 = __riscv_vfadd_vv_f32m4(c2, bv, vl); c3 = __riscv_vfadd_vv_f32m4(c3, bv, vl); }
                ST4(C, (size_t)(m + 0) * ldc + n0, c0, vl); ST4(C, (size_t)(m + 1) * ldc + n0, c1, vl); ST4(C, (size_t)(m + 2) * ldc + n0, c2, vl); ST4(C, (size_t)(m + 3) * ldc + n0, c3, vl);
            }
        }
        n0 += (int)vl;
    }
    return mr;
}
/* (k1-opt2, --k1sel 2048) the rows past the last 7-row group, K-blocked inside the same chunk loop (4 / 2 / 1-row blocks,
 * accumulators stored exactly between chunks): the chunk of B is read once from memory for all rows of the unit instead
 * of a second full pass for the tail (students: M = 16 / 17 = 7 + 7 + 2 / 3). Same fp32 FMA order per output. */
#define KCT_LD(i) vfloat32m4_t c##i = k0 ? __riscv_vle32_v_f32m4(pp + i * 32, vl) : init
#define KCT_ST(i) __riscv_vse32_v_f32m4(pp + i * 32, c##i, vl)
#define KCT_FIN(i) do { if (addb) c##i = __riscv_vfadd_vv_f32m4(c##i, bv, vl); ST4(C, (size_t)(m + i) * ldc + n0, c##i, vl); } while (0)
static inline __attribute__((always_inline)) void kct_rows(int nr, const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C,
    int64_t ldc, int m, int n0, int k0, int k1, int K, float *pp, vfloat32m4_t init, vfloat32m4_t bv, int addb, int out16, size_t vl)
{
    const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
    const h16 *b = B + n0 + (size_t)k0 * ldb;
    if (nr == 4) {
        KCT_LD(0); KCT_LD(1); KCT_LD(2); KCT_LD(3);
        for (int k = k0; k < k1; k++, b += ldb) {
            vfloat16m2_t v = __riscv_vle16_v_f16m2(b, vl);
            c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], v, vl); c1 = __riscv_vfwmacc_vf_f32m4(c1, a1[k], v, vl);
            c2 = __riscv_vfwmacc_vf_f32m4(c2, a2[k], v, vl); c3 = __riscv_vfwmacc_vf_f32m4(c3, a3[k], v, vl);
        }
        if (k1 < K) { KCT_ST(0); KCT_ST(1); KCT_ST(2); KCT_ST(3); } else { KCT_FIN(0); KCT_FIN(1); KCT_FIN(2); KCT_FIN(3); }
    } else if (nr == 2) {
        KCT_LD(0); KCT_LD(1);
        for (int k = k0; k < k1; k++, b += ldb) {
            vfloat16m2_t v = __riscv_vle16_v_f16m2(b, vl);
            c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], v, vl); c1 = __riscv_vfwmacc_vf_f32m4(c1, a1[k], v, vl);
        }
        if (k1 < K) { KCT_ST(0); KCT_ST(1); } else { KCT_FIN(0); KCT_FIN(1); }
    } else {
        KCT_LD(0);
        for (int k = k0; k < k1; k++, b += ldb) c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], __riscv_vle16_v_f16m2(b, vl), vl);
        if (k1 < K) KCT_ST(0); else KCT_FIN(0);
    }
}
static inline __attribute__((always_inline)) void kct_tail(const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C, int64_t ldc,
    int mr, int m1, int n0, int k0, int k1, int K, float *P, int m0, vfloat32m4_t init, vfloat32m4_t bv, int addb, int out16, size_t vl)
{
    int m = mr;
    for (; m + 4 <= m1; m += 4) kct_rows(4, A, lda, B, ldb, C, ldc, m, n0, k0, k1, K, P + (size_t)(m - m0) * 32, init, bv, addb, out16, vl);
    for (; m + 2 <= m1; m += 2) kct_rows(2, A, lda, B, ldb, C, ldc, m, n0, k0, k1, K, P + (size_t)(m - m0) * 32, init, bv, addb, out16, vl);
    for (; m < m1; m++) kct_rows(1, A, lda, B, ldb, C, ldc, m, n0, k0, k1, K, P + (size_t)(m - m0) * 32, init, bv, addb, out16, vl);
}
static int hgemm_m4_kc7(const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1,
                         int K, int N, const h16 *bias, int bias_first, int out16, int kc)
{
    const int mr = m0 + (m1 - m0) / 7 * 7, tail = K1SEL(2048) && mr < m1;
    if (mr == m0) return m0;
    float *P = kcbuf((size_t)((tail ? m1 : mr) - m0) * 32);
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m4(N - n0);
        vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + n0, vl), vl) : z;
        vfloat32m4_t init = bias_first ? bv : z;
        const int addb = bias && !bias_first;
        for (int k0 = 0; k0 < K; k0 += kc) {
            const int k1 = k0 + kc < K ? k0 + kc : K;
            for (int m = m0; m < mr; m += 7) {
                float *pp = P + (size_t)(m - m0) * 32;
                vfloat32m4_t c0 = k0 ? __riscv_vle32_v_f32m4(pp + 0 * 32, vl) : init; vfloat32m4_t c1 = k0 ? __riscv_vle32_v_f32m4(pp + 1 * 32, vl) : init; vfloat32m4_t c2 = k0 ? __riscv_vle32_v_f32m4(pp + 2 * 32, vl) : init; vfloat32m4_t c3 = k0 ? __riscv_vle32_v_f32m4(pp + 3 * 32, vl) : init; vfloat32m4_t c4 = k0 ? __riscv_vle32_v_f32m4(pp + 4 * 32, vl) : init; vfloat32m4_t c5 = k0 ? __riscv_vle32_v_f32m4(pp + 5 * 32, vl) : init; vfloat32m4_t c6 = k0 ? __riscv_vle32_v_f32m4(pp + 6 * 32, vl) : init;
                const h16 *a0 = A + (size_t)(m + 0) * lda; const h16 *a1 = A + (size_t)(m + 1) * lda; const h16 *a2 = A + (size_t)(m + 2) * lda; const h16 *a3 = A + (size_t)(m + 3) * lda; const h16 *a4 = A + (size_t)(m + 4) * lda; const h16 *a5 = A + (size_t)(m + 5) * lda; const h16 *a6 = A + (size_t)(m + 6) * lda;
                const h16 *b = B + n0 + (size_t)k0 * ldb;
                for (int k = k0; k < k1; k++, b += ldb) {
                    vfloat16m2_t v = __riscv_vle16_v_f16m2(b, vl);
                    c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], v, vl); c1 = __riscv_vfwmacc_vf_f32m4(c1, a1[k], v, vl); c2 = __riscv_vfwmacc_vf_f32m4(c2, a2[k], v, vl); c3 = __riscv_vfwmacc_vf_f32m4(c3, a3[k], v, vl); c4 = __riscv_vfwmacc_vf_f32m4(c4, a4[k], v, vl); c5 = __riscv_vfwmacc_vf_f32m4(c5, a5[k], v, vl); c6 = __riscv_vfwmacc_vf_f32m4(c6, a6[k], v, vl);
                }
                if (k1 < K) {
                    __riscv_vse32_v_f32m4(pp + 0 * 32, c0, vl); __riscv_vse32_v_f32m4(pp + 1 * 32, c1, vl); __riscv_vse32_v_f32m4(pp + 2 * 32, c2, vl); __riscv_vse32_v_f32m4(pp + 3 * 32, c3, vl); __riscv_vse32_v_f32m4(pp + 4 * 32, c4, vl); __riscv_vse32_v_f32m4(pp + 5 * 32, c5, vl); __riscv_vse32_v_f32m4(pp + 6 * 32, c6, vl);
                    continue;
                }
                if (addb) { c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m4(c1, bv, vl); c2 = __riscv_vfadd_vv_f32m4(c2, bv, vl); c3 = __riscv_vfadd_vv_f32m4(c3, bv, vl); c4 = __riscv_vfadd_vv_f32m4(c4, bv, vl); c5 = __riscv_vfadd_vv_f32m4(c5, bv, vl); c6 = __riscv_vfadd_vv_f32m4(c6, bv, vl); }
                ST4(C, (size_t)(m + 0) * ldc + n0, c0, vl); ST4(C, (size_t)(m + 1) * ldc + n0, c1, vl); ST4(C, (size_t)(m + 2) * ldc + n0, c2, vl); ST4(C, (size_t)(m + 3) * ldc + n0, c3, vl); ST4(C, (size_t)(m + 4) * ldc + n0, c4, vl); ST4(C, (size_t)(m + 5) * ldc + n0, c5, vl); ST4(C, (size_t)(m + 6) * ldc + n0, c6, vl);
            }
            if (tail) kct_tail(A, lda, B, ldb, C, ldc, mr, m1, n0, k0, k1, K, P, m0, init, bv, addb, out16, vl);
        }
        n0 += (int)vl;
    }
    return tail ? m1 : mr;
}
/* (k1-opt2, --k1sel 512) the same K-blocked 7-row kernel on A packed once per op into 7-row groups [g][K][8] (row r of
 * group g at Ap[(g K + k) 8 + r]): one 16-byte group per k instead of 7 rows 2K bytes apart (gemm2 bench: 1.1-1.8x for
 * K >= 768 at 1-8 harts). Same values, same fp32 FMA order per output: byte-identical. m0 is a multiple of 7. */
static int hgemm_m4_kc7p(const h16 *Ap, const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1,
                         int K, int N, const h16 *bias, int bias_first, int out16, int kc)
{
    const int mr = m0 + (m1 - m0) / 7 * 7, tail = K1SEL(2048) && mr < m1;
    if (mr == m0) return m0;
    float *P = kcbuf((size_t)((tail ? m1 : mr) - m0) * 32);
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m4(N - n0);
        vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + n0, vl), vl) : z;
        vfloat32m4_t init = bias_first ? bv : z;
        const int addb = bias && !bias_first;
        for (int k0 = 0; k0 < K; k0 += kc) {
            const int k1 = k0 + kc < K ? k0 + kc : K;
            for (int m = m0; m < mr; m += 7) {
                float *pp = P + (size_t)(m - m0) * 32;
                vfloat32m4_t c0 = k0 ? __riscv_vle32_v_f32m4(pp + 0 * 32, vl) : init; vfloat32m4_t c1 = k0 ? __riscv_vle32_v_f32m4(pp + 1 * 32, vl) : init; vfloat32m4_t c2 = k0 ? __riscv_vle32_v_f32m4(pp + 2 * 32, vl) : init; vfloat32m4_t c3 = k0 ? __riscv_vle32_v_f32m4(pp + 3 * 32, vl) : init; vfloat32m4_t c4 = k0 ? __riscv_vle32_v_f32m4(pp + 4 * 32, vl) : init; vfloat32m4_t c5 = k0 ? __riscv_vle32_v_f32m4(pp + 5 * 32, vl) : init; vfloat32m4_t c6 = k0 ? __riscv_vle32_v_f32m4(pp + 6 * 32, vl) : init;
                const h16 *a = Ap + ((size_t)(m / 7) * K + k0) * 8;
                const h16 *b = B + n0 + (size_t)k0 * ldb;
                for (int k = k0; k < k1; k++, b += ldb, a += 8) {
                    vfloat16m2_t v = __riscv_vle16_v_f16m2(b, vl);
                    c0 = __riscv_vfwmacc_vf_f32m4(c0, a[0], v, vl); c1 = __riscv_vfwmacc_vf_f32m4(c1, a[1], v, vl); c2 = __riscv_vfwmacc_vf_f32m4(c2, a[2], v, vl); c3 = __riscv_vfwmacc_vf_f32m4(c3, a[3], v, vl); c4 = __riscv_vfwmacc_vf_f32m4(c4, a[4], v, vl); c5 = __riscv_vfwmacc_vf_f32m4(c5, a[5], v, vl); c6 = __riscv_vfwmacc_vf_f32m4(c6, a[6], v, vl);
                }
                if (k1 < K) {
                    __riscv_vse32_v_f32m4(pp + 0 * 32, c0, vl); __riscv_vse32_v_f32m4(pp + 1 * 32, c1, vl); __riscv_vse32_v_f32m4(pp + 2 * 32, c2, vl); __riscv_vse32_v_f32m4(pp + 3 * 32, c3, vl); __riscv_vse32_v_f32m4(pp + 4 * 32, c4, vl); __riscv_vse32_v_f32m4(pp + 5 * 32, c5, vl); __riscv_vse32_v_f32m4(pp + 6 * 32, c6, vl);
                    continue;
                }
                if (addb) { c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m4(c1, bv, vl); c2 = __riscv_vfadd_vv_f32m4(c2, bv, vl); c3 = __riscv_vfadd_vv_f32m4(c3, bv, vl); c4 = __riscv_vfadd_vv_f32m4(c4, bv, vl); c5 = __riscv_vfadd_vv_f32m4(c5, bv, vl); c6 = __riscv_vfadd_vv_f32m4(c6, bv, vl); }
                ST4(C, (size_t)(m + 0) * ldc + n0, c0, vl); ST4(C, (size_t)(m + 1) * ldc + n0, c1, vl); ST4(C, (size_t)(m + 2) * ldc + n0, c2, vl); ST4(C, (size_t)(m + 3) * ldc + n0, c3, vl); ST4(C, (size_t)(m + 4) * ldc + n0, c4, vl); ST4(C, (size_t)(m + 5) * ldc + n0, c5, vl); ST4(C, (size_t)(m + 6) * ldc + n0, c6, vl);
            }
            if (tail) kct_tail(A, lda, B, ldb, C, ldc, mr, m1, n0, k0, k1, K, P, m0, init, bv, addb, out16, vl);
        }
        n0 += (int)vl;
    }
    return tail ? m1 : mr;
}
static void hgemm_m4(const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1,
                     int K, int N, const h16 *bias, int bias_first, int out16)
{
    if (K1SEL(64) && k3_hkc > 0 && K > k3_hkc && out16) {
        m0 = (k3_k1sel & 1) ? hgemm_m4_kc7(A, lda, B, ldb, C, ldc, m0, m1, K, N, bias, bias_first, out16, k3_hkc)
                            : hgemm_m4_kc4(A, lda, B, ldb, C, ldc, m0, m1, K, N, bias, bias_first, out16, k3_hkc);
        if (m0 >= m1) return;
    }
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m4(N - n0);
        vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + n0, vl), vl) : z;
        vfloat32m4_t init = bias_first ? bv : z;
        const int addb = bias && !bias_first;
        int m = m0;
        if (K1SEL(128)) /* k1-envelope (--k1sel 128, off): 7 rows x e32m4 outside the K-blocked kernel (30 of 32 vector registers): 1.0-1.6x the 4-row block on the X60 for
                         * K >= 768 on 4 harts (bench b01: B panels re-read 7/4 times less from L2); same k order per output */
            for (; m + 7 <= m1; m += 7) {
                vfloat32m4_t c0 = init, c1 = init, c2 = init, c3 = init, c4 = init, c5 = init, c6 = init;
                const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda, *a4 = a3 + lda,
                          *a5 = a4 + lda, *a6 = a5 + lda;
                const h16 *b = B + n0;
                for (int k = 0; k < K; k++, b += ldb) {
                    vfloat16m2_t v = __riscv_vle16_v_f16m2(b, vl);
                    c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], v, vl);
                    c1 = __riscv_vfwmacc_vf_f32m4(c1, a1[k], v, vl);
                    c2 = __riscv_vfwmacc_vf_f32m4(c2, a2[k], v, vl);
                    c3 = __riscv_vfwmacc_vf_f32m4(c3, a3[k], v, vl);
                    c4 = __riscv_vfwmacc_vf_f32m4(c4, a4[k], v, vl);
                    c5 = __riscv_vfwmacc_vf_f32m4(c5, a5[k], v, vl);
                    c6 = __riscv_vfwmacc_vf_f32m4(c6, a6[k], v, vl);
                }
                if (addb) {
                    c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m4(c1, bv, vl);
                    c2 = __riscv_vfadd_vv_f32m4(c2, bv, vl); c3 = __riscv_vfadd_vv_f32m4(c3, bv, vl);
                    c4 = __riscv_vfadd_vv_f32m4(c4, bv, vl); c5 = __riscv_vfadd_vv_f32m4(c5, bv, vl);
                    c6 = __riscv_vfadd_vv_f32m4(c6, bv, vl);
                }
                ST4(C, (size_t)(m + 0) * ldc + n0, c0, vl); ST4(C, (size_t)(m + 1) * ldc + n0, c1, vl);
                ST4(C, (size_t)(m + 2) * ldc + n0, c2, vl); ST4(C, (size_t)(m + 3) * ldc + n0, c3, vl);
                ST4(C, (size_t)(m + 4) * ldc + n0, c4, vl); ST4(C, (size_t)(m + 5) * ldc + n0, c5, vl);
                ST4(C, (size_t)(m + 6) * ldc + n0, c6, vl);
            }
        for (; m + 4 <= m1; m += 4) {
            vfloat32m4_t c0 = init, c1 = init, c2 = init, c3 = init;
            const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
            const h16 *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat16m2_t v = __riscv_vle16_v_f16m2(b, vl);
                c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], v, vl);
                c1 = __riscv_vfwmacc_vf_f32m4(c1, a1[k], v, vl);
                c2 = __riscv_vfwmacc_vf_f32m4(c2, a2[k], v, vl);
                c3 = __riscv_vfwmacc_vf_f32m4(c3, a3[k], v, vl);
            }
            if (addb) {
                c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m4(c1, bv, vl);
                c2 = __riscv_vfadd_vv_f32m4(c2, bv, vl); c3 = __riscv_vfadd_vv_f32m4(c3, bv, vl);
            }
            ST4(C, (size_t)(m + 0) * ldc + n0, c0, vl); ST4(C, (size_t)(m + 1) * ldc + n0, c1, vl);
            ST4(C, (size_t)(m + 2) * ldc + n0, c2, vl); ST4(C, (size_t)(m + 3) * ldc + n0, c3, vl);
        }
        for (; m + 2 <= m1; m += 2) {
            vfloat32m4_t c0 = init, c1 = init;
            const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat16m2_t v = __riscv_vle16_v_f16m2(b, vl);
                c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], v, vl);
                c1 = __riscv_vfwmacc_vf_f32m4(c1, a1[k], v, vl);
            }
            if (addb) { c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m4(c1, bv, vl); }
            ST4(C, (size_t)m * ldc + n0, c0, vl);
            ST4(C, (size_t)(m + 1) * ldc + n0, c1, vl);
        }
        for (; m < m1; m++) {
            vfloat32m4_t c0 = init;
            const h16 *a0 = A + (size_t)m * lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], __riscv_vle16_v_f16m2(b, vl), vl);
            if (addb) c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl);
            ST4(C, (size_t)m * ldc + n0, c0, vl);
        }
        n0 += (int)vl;
    }
}

/* (Q428) --hgemm32 1: the same GEMMs through fp32 FMA (vfmacc) on operands converted exactly to fp32. Every
 * fp16 value is exact in fp32 and so is the product of two, so fma32(a32, b32, acc) = the widening vfwmacc's
 * single-rounded acc + a*b: byte-identical. The A100 runs fp32 FMA at 26.0 GMAC/s against 13.6 for vfwmacc
 * (K3 fp16 peak probe, A9 job 3915a7); the X100 runs both at 17.6. */
int k3_hgemm32 = -1;   /* -1 auto: on for the A100 (fp32 FMA 26.0 vs vfwmacc 13.6 GMAC/s), off on the X100 */
static inline int hg32_on(void) { return k3_hgemm32 > 0 || (k3_hgemm32 < 0 && __riscv_vlenb() != 32); }
static void hgemm_m2f(const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1,
                     int K, int N, const h16 *bias, int bias_first, int out16)
{
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m2(N - n0);
        vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(bias + n0, vl), vl) : z;
        vfloat32m2_t init = bias_first ? bv : z;
        const int addb = bias && !bias_first;
        int m = m0;
        for (; m + 8 <= m1; m += 8) {
            vfloat32m2_t c0 = init, c1 = init, c2 = init, c3 = init, c4 = init, c5 = init, c6 = init, c7 = init;
            const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda, *a4 = a3 + lda,
                      *a5 = a4 + lda, *a6 = a5 + lda, *a7 = a6 + lda;
            const h16 *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat32m2_t v = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(b, vl), vl);
                c0 = __riscv_vfmacc_vf_f32m2(c0, (float)a0[k], v, vl);
                c1 = __riscv_vfmacc_vf_f32m2(c1, (float)a1[k], v, vl);
                c2 = __riscv_vfmacc_vf_f32m2(c2, (float)a2[k], v, vl);
                c3 = __riscv_vfmacc_vf_f32m2(c3, (float)a3[k], v, vl);
                c4 = __riscv_vfmacc_vf_f32m2(c4, (float)a4[k], v, vl);
                c5 = __riscv_vfmacc_vf_f32m2(c5, (float)a5[k], v, vl);
                c6 = __riscv_vfmacc_vf_f32m2(c6, (float)a6[k], v, vl);
                c7 = __riscv_vfmacc_vf_f32m2(c7, (float)a7[k], v, vl);
            }
            if (addb) {
                c0 = __riscv_vfadd_vv_f32m2(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m2(c1, bv, vl);
                c2 = __riscv_vfadd_vv_f32m2(c2, bv, vl); c3 = __riscv_vfadd_vv_f32m2(c3, bv, vl);
                c4 = __riscv_vfadd_vv_f32m2(c4, bv, vl); c5 = __riscv_vfadd_vv_f32m2(c5, bv, vl);
                c6 = __riscv_vfadd_vv_f32m2(c6, bv, vl); c7 = __riscv_vfadd_vv_f32m2(c7, bv, vl);
            }
            ST2(C, (size_t)(m + 0) * ldc + n0, c0, vl); ST2(C, (size_t)(m + 1) * ldc + n0, c1, vl);
            ST2(C, (size_t)(m + 2) * ldc + n0, c2, vl); ST2(C, (size_t)(m + 3) * ldc + n0, c3, vl);
            ST2(C, (size_t)(m + 4) * ldc + n0, c4, vl); ST2(C, (size_t)(m + 5) * ldc + n0, c5, vl);
            ST2(C, (size_t)(m + 6) * ldc + n0, c6, vl); ST2(C, (size_t)(m + 7) * ldc + n0, c7, vl);
        }
        for (; m + 2 <= m1; m += 2) {
            vfloat32m2_t c0 = init, c1 = init;
            const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat32m2_t v = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(b, vl), vl);
                c0 = __riscv_vfmacc_vf_f32m2(c0, (float)a0[k], v, vl);
                c1 = __riscv_vfmacc_vf_f32m2(c1, (float)a1[k], v, vl);
            }
            if (addb) { c0 = __riscv_vfadd_vv_f32m2(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m2(c1, bv, vl); }
            ST2(C, (size_t)m * ldc + n0, c0, vl);
            ST2(C, (size_t)(m + 1) * ldc + n0, c1, vl);
        }
        for (; m < m1; m++) {
            vfloat32m2_t c0 = init;
            const h16 *a0 = A + (size_t)m * lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) c0 = __riscv_vfmacc_vf_f32m2(c0, (float)a0[k], __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(b, vl), vl), vl);
            if (addb) c0 = __riscv_vfadd_vv_f32m2(c0, bv, vl);
            ST2(C, (size_t)m * ldc + n0, c0, vl);
        }
        n0 += (int)vl;
    }
}

static void hgemm_m4f(const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1,
                     int K, int N, const h16 *bias, int bias_first, int out16)
{
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m4(N - n0);
        vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + n0, vl), vl) : z;
        vfloat32m4_t init = bias_first ? bv : z;
        const int addb = bias && !bias_first;
        int m = m0;
        for (; m + 4 <= m1; m += 4) {
            vfloat32m4_t c0 = init, c1 = init, c2 = init, c3 = init;
            const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
            const h16 *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat32m4_t v = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(b, vl), vl);
                c0 = __riscv_vfmacc_vf_f32m4(c0, (float)a0[k], v, vl);
                c1 = __riscv_vfmacc_vf_f32m4(c1, (float)a1[k], v, vl);
                c2 = __riscv_vfmacc_vf_f32m4(c2, (float)a2[k], v, vl);
                c3 = __riscv_vfmacc_vf_f32m4(c3, (float)a3[k], v, vl);
            }
            if (addb) {
                c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m4(c1, bv, vl);
                c2 = __riscv_vfadd_vv_f32m4(c2, bv, vl); c3 = __riscv_vfadd_vv_f32m4(c3, bv, vl);
            }
            ST4(C, (size_t)(m + 0) * ldc + n0, c0, vl); ST4(C, (size_t)(m + 1) * ldc + n0, c1, vl);
            ST4(C, (size_t)(m + 2) * ldc + n0, c2, vl); ST4(C, (size_t)(m + 3) * ldc + n0, c3, vl);
        }
        for (; m + 2 <= m1; m += 2) {
            vfloat32m4_t c0 = init, c1 = init;
            const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat32m4_t v = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(b, vl), vl);
                c0 = __riscv_vfmacc_vf_f32m4(c0, (float)a0[k], v, vl);
                c1 = __riscv_vfmacc_vf_f32m4(c1, (float)a1[k], v, vl);
            }
            if (addb) { c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m4(c1, bv, vl); }
            ST4(C, (size_t)m * ldc + n0, c0, vl);
            ST4(C, (size_t)(m + 1) * ldc + n0, c1, vl);
        }
        for (; m < m1; m++) {
            vfloat32m4_t c0 = init;
            const h16 *a0 = A + (size_t)m * lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) c0 = __riscv_vfmacc_vf_f32m4(c0, (float)a0[k], __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(b, vl), vl), vl);
            if (addb) c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl);
            ST4(C, (size_t)m * ldc + n0, c0, vl);
        }
        n0 += (int)vl;
    }
}

/* (Q428) --hgemm32 2: the fp32-FMA GEMMs on operands already in fp32 (weights converted once at prepare,
 * activation rows once per tile): no per-k widening convert of the weight row and no per-k scalar fcvt.s.h.
 * Same values, same k order, same single-rounded fp32 FMA: byte-identical to vfwmacc (and to --hgemm32 1). */
static void hgemm_m2g(const float *A, int64_t lda, const float *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1,
                     int K, int N, const h16 *bias, int bias_first, int out16)
{
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m2(N - n0);
        vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(bias + n0, vl), vl) : z;
        vfloat32m2_t init = bias_first ? bv : z;
        const int addb = bias && !bias_first;
        int m = m0;
        for (; m + 8 <= m1; m += 8) {
            vfloat32m2_t c0 = init, c1 = init, c2 = init, c3 = init, c4 = init, c5 = init, c6 = init, c7 = init;
            const float *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda, *a4 = a3 + lda,
                      *a5 = a4 + lda, *a6 = a5 + lda, *a7 = a6 + lda;
            const float *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat32m2_t v = __riscv_vle32_v_f32m2(b, vl);
                c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], v, vl);
                c1 = __riscv_vfmacc_vf_f32m2(c1, a1[k], v, vl);
                c2 = __riscv_vfmacc_vf_f32m2(c2, a2[k], v, vl);
                c3 = __riscv_vfmacc_vf_f32m2(c3, a3[k], v, vl);
                c4 = __riscv_vfmacc_vf_f32m2(c4, a4[k], v, vl);
                c5 = __riscv_vfmacc_vf_f32m2(c5, a5[k], v, vl);
                c6 = __riscv_vfmacc_vf_f32m2(c6, a6[k], v, vl);
                c7 = __riscv_vfmacc_vf_f32m2(c7, a7[k], v, vl);
            }
            if (addb) {
                c0 = __riscv_vfadd_vv_f32m2(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m2(c1, bv, vl);
                c2 = __riscv_vfadd_vv_f32m2(c2, bv, vl); c3 = __riscv_vfadd_vv_f32m2(c3, bv, vl);
                c4 = __riscv_vfadd_vv_f32m2(c4, bv, vl); c5 = __riscv_vfadd_vv_f32m2(c5, bv, vl);
                c6 = __riscv_vfadd_vv_f32m2(c6, bv, vl); c7 = __riscv_vfadd_vv_f32m2(c7, bv, vl);
            }
            ST2(C, (size_t)(m + 0) * ldc + n0, c0, vl); ST2(C, (size_t)(m + 1) * ldc + n0, c1, vl);
            ST2(C, (size_t)(m + 2) * ldc + n0, c2, vl); ST2(C, (size_t)(m + 3) * ldc + n0, c3, vl);
            ST2(C, (size_t)(m + 4) * ldc + n0, c4, vl); ST2(C, (size_t)(m + 5) * ldc + n0, c5, vl);
            ST2(C, (size_t)(m + 6) * ldc + n0, c6, vl); ST2(C, (size_t)(m + 7) * ldc + n0, c7, vl);
        }
        for (; m + 2 <= m1; m += 2) {
            vfloat32m2_t c0 = init, c1 = init;
            const float *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat32m2_t v = __riscv_vle32_v_f32m2(b, vl);
                c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], v, vl);
                c1 = __riscv_vfmacc_vf_f32m2(c1, a1[k], v, vl);
            }
            if (addb) { c0 = __riscv_vfadd_vv_f32m2(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m2(c1, bv, vl); }
            ST2(C, (size_t)m * ldc + n0, c0, vl);
            ST2(C, (size_t)(m + 1) * ldc + n0, c1, vl);
        }
        for (; m < m1; m++) {
            vfloat32m2_t c0 = init;
            const float *a0 = A + (size_t)m * lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], __riscv_vle32_v_f32m2(b, vl), vl);
            if (addb) c0 = __riscv_vfadd_vv_f32m2(c0, bv, vl);
            ST2(C, (size_t)m * ldc + n0, c0, vl);
        }
        n0 += (int)vl;
    }
}

static void hgemm_m4g(const float *A, int64_t lda, const float *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1,
                     int K, int N, const h16 *bias, int bias_first, int out16)
{
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m4(N - n0);
        vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + n0, vl), vl) : z;
        vfloat32m4_t init = bias_first ? bv : z;
        const int addb = bias && !bias_first;
        int m = m0;
        for (; m + 4 <= m1; m += 4) {
            vfloat32m4_t c0 = init, c1 = init, c2 = init, c3 = init;
            const float *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
            const float *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat32m4_t v = __riscv_vle32_v_f32m4(b, vl);
                c0 = __riscv_vfmacc_vf_f32m4(c0, a0[k], v, vl);
                c1 = __riscv_vfmacc_vf_f32m4(c1, a1[k], v, vl);
                c2 = __riscv_vfmacc_vf_f32m4(c2, a2[k], v, vl);
                c3 = __riscv_vfmacc_vf_f32m4(c3, a3[k], v, vl);
            }
            if (addb) {
                c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m4(c1, bv, vl);
                c2 = __riscv_vfadd_vv_f32m4(c2, bv, vl); c3 = __riscv_vfadd_vv_f32m4(c3, bv, vl);
            }
            ST4(C, (size_t)(m + 0) * ldc + n0, c0, vl); ST4(C, (size_t)(m + 1) * ldc + n0, c1, vl);
            ST4(C, (size_t)(m + 2) * ldc + n0, c2, vl); ST4(C, (size_t)(m + 3) * ldc + n0, c3, vl);
        }
        for (; m + 2 <= m1; m += 2) {
            vfloat32m4_t c0 = init, c1 = init;
            const float *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat32m4_t v = __riscv_vle32_v_f32m4(b, vl);
                c0 = __riscv_vfmacc_vf_f32m4(c0, a0[k], v, vl);
                c1 = __riscv_vfmacc_vf_f32m4(c1, a1[k], v, vl);
            }
            if (addb) { c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl); c1 = __riscv_vfadd_vv_f32m4(c1, bv, vl); }
            ST4(C, (size_t)m * ldc + n0, c0, vl);
            ST4(C, (size_t)(m + 1) * ldc + n0, c1, vl);
        }
        for (; m < m1; m++) {
            vfloat32m4_t c0 = init;
            const float *a0 = A + (size_t)m * lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) c0 = __riscv_vfmacc_vf_f32m4(c0, a0[k], __riscv_vle32_v_f32m4(b, vl), vl);
            if (addb) c0 = __riscv_vfadd_vv_f32m4(c0, bv, vl);
            ST4(C, (size_t)m * ldc + n0, c0, vl);
        }
        n0 += (int)vl;
    }
}

static inline int hg_rows(int c) { return c == 2 ? (K1SEL(1) && K1SEL(64) ? 7 : 4) : 8; }
static inline int hg_nb(int c) { return c == 2 ? (int)__riscv_vsetvlmax_e32m4() : (int)__riscv_vsetvlmax_e32m2(); }

static void hgemm_c(int c, const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1,
                    int K, int N, const h16 *bias, int bias_first, int out16)
{
    if (hg32_on()) {
        if (c == 2) hgemm_m4f(A, lda, B, ldb, C, ldc, m0, m1, K, N, bias, bias_first, out16);
        else hgemm_m2f(A, lda, B, ldb, C, ldc, m0, m1, K, N, bias, bias_first, out16);
        return;
    }
    if (c == 2) hgemm_m4(A, lda, B, ldb, C, ldc, m0, m1, K, N, bias, bias_first, out16);
    else hgemm_m2(A, lda, B, ldb, C, ldc, m0, m1, K, N, bias, bias_first, out16);
}
/* both blockings give the same bytes (same k order): the choice is speed only */
#define hgemm(A, lda, B, ldb, C, ldc, m0, m1, K, N, bias, bf, o16) \
    hgemm_c(cfg_m((m1) - (m0)), A, lda, B, ldb, C, ldc, m0, m1, K, N, bias, bf, o16)

/* ---- linear: W [N, K] packed at load into [n-block][K][NB] (NB = the GEMM's vector length) */
typedef struct { h16 *wt; h16 *bias; float *wt32; int NB, nblk, N, K, cfg; k3_hime_w *hime; void *hio; } hlin_w;
/* consolidated (MERGE_LOG K3-F16): two A100 fp16 IME GEMM implementations. k3_a100ime (kern_hime.c, --hime, default 1
 * on the K3 line) replaced the idle-opt section below on the K3 line; the K1 / VENTUNO line still carried it (opt-in,
 * --hime bits, default 0). It is kept here renamed (k3_hio*, hio_*, flags --hio / --hio-*; K3_HIO_DBG), opt-in, off by
 * default; --hio N != 0 turns --hime off for the run. */

/* ---- (idle-opt; consolidated: --hio, was --hime of idle-opt-k3-hgemm / the K1-VENTUNO line) --hio 1: linear on the A100 fp16 IME (vfwmadot, f7 0x4f f3 4; k3_dconv C610: tile 8 x 8 x 8 binary16,
 * C[i][j] = round_f32(C[i][j] + exact sum_k A[i][k] B[j][k]) per instruction, binary16 subnormal A and B read as 0
 * (B: idle-opt microbench mb1 / fwprobe3 on the board; the Spike IME model flushes A only),
 * 0.743 ns per instruction = 689 MAC/ns per core). OPT-IN NUMERICS CANDIDATE, A100 only: the reference (hgemm) rounds
 * the fp32 accumulator after every product in k order; here 8 products are summed exactly and rounded once, and
 * binary16 subnormal activations are flushed. Epilogue as the reference: y = fp16(acc + fp32(bias)).
 * A = activations [M, K] packed per call into [m-pair][k-slab][2 m-tiles][8 rows][8 k]; B = weights [N, K] packed at
 * load into [n-block of 32][k-slab][4 n-tiles][8 cols][8 k]; K padded to 8 with zeros, M / N tails padded. One unit =
 * one n-block x a range of m-pairs; per k-slab 2 A loads + 1 B load (whole-register, vtype stays e16 m1) + 8
 * vfwmadots into the 8 accumulator pairs v8..v23 ((mt, nt) -> v8 + 2 (4 mt + nt)). */
int k3_hio = 0;            /* --hime bits: 1 linear, 2 bmm_strided */
int k3_hio_check = 0;      /* --hime-check 1: the first m-pair of every hime linear recomputed by the scalar model */
long k3_hio_bad = 0, k3_hio_nchk = 0;
#ifndef K3_NO_IME
#define HWD(f7, f3, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n\t"
/* Operand scaling (--hime-sc bits 1 linear, 2 bmm; default 3): every A row (m) and every B row (n) is multiplied by
 * 2^s, s = 15 - e for the row's absmax in [2^(e-1), 2^e), capped to [0, 15], while packing (exact: a binary16
 * subnormal or normal times a power of two that stays below 2^15 is exact), and the fp32 tile is multiplied by
 * 2^-(s_m + s_n) in the epilogue (exact while the result is a normal fp32). The flush then only removes values below
 * 2^(-14 - s): the IME result equals the no-flush model round_f32(C + exact sum of 8) per instruction. */
int k3_hio_sc = 3;
int k3_hio_dbg = 0;        /* K3_HIO_DBG (timing decomposition only, outputs wrong): 1 no epilogue, 2 no MAC loop, 4 no A pack, 8 no bmm B pack */
int k3_hio_tm = 0;         /* --hime-tm 2 / 3: m-tiles (8 rows each) per register tile (x 4 n-tiles of 8 columns); 0 auto */
/* auto: the 3 x 4 tile moves 896 B of operands per 12 vfwmadots (2 x 4: 768 B per 8); board h8: MAC loop 0.80x of 2 x 4 at
 * one A100 core, 0.87x at 8; padding rows count fully */
static inline int hio_tm(int M)
{
    if (k3_hio_tm == 2 || k3_hio_tm == 3) return k3_hio_tm;
    const double c2 = (double)((M + 15) / 16) * 16, c3 = (double)((M + 23) / 24) * 24 * 0.85;
    return c3 < c2 ? 3 : 2;
}
int k3_hio_tcm = 0;        /* --hime-tcm 1: own-mode units pack A into the worker's A100 TCM block and copy each B n-block behind it */
int k3_hio_pkv = 0;        /* --hime-pkv 1: vector segment packing of full groups */
int k3_hio_bt = 0;         /* --hime-bt 1: bmm [K, N] B operands transposed by scalar code instead of segment stores */
int k3_hio_own = 1;        /* --hime-own 1: linear units = m-groups, each worker packs the A it consumes; used when there
                             * are at least as many m-groups as workers (h9: within 2 % of shared packing) */
/* Packed layouts. A: [group of TM m-tiles][k-slab][TM][8 rows][8 k] (TM x 128 B per slab). B: [32-column n-block][k-slab]
 * [4 n-tiles][8 columns][8 k] (512 B per slab). */
typedef struct { uint16_t *bp; float *cs, *cp, *bq; int nsl, nblk, N, K, anyc; } hio_w;  /* cs 2^-s per column; cp / bq column patterns [nblk][4][64] */
static __thread uint16_t *hio_ap;    /* packed activations of the running linear (pool master thread) */
static __thread size_t hio_an;
static __thread float *hio_as;       /* per row 2^-s, then the row patterns [m-tile][64] */
static __thread size_t hio_asn;

static inline int hsc_shift(float amax)
{
    if (!(amax > 0.0f)) return 0;
    int e;
    frexpf(amax, &e);
    const int s = 15 - e;
    return s < 0 ? 0 : s > 15 ? 15 : s;
}

static float hrow_amax(const h16 *x, int K)
{
    float am = 0.0f;
    for (int k = 0; k < K;) {
        const size_t vl = __riscv_vsetvl_e16m8(K - k);
        vfloat16m8_t v = __riscv_vfabs_v_f16m8(__riscv_vle16_v_f16m8(x + k, vl), vl);
        const float r = (float)__riscv_vfmv_f_s_f16m1_f16(__riscv_vfredmax_vs_f16m8_f16m1(v, __riscv_vfmv_v_f_f16m1((h16)0, 1), vl));
        if (r > am) am = r;
        k += (int)vl;
    }
    return am;
}
/* the row times 2^s into dst (contiguous, K values; vector) */
static void hrow_scale(const h16 *src, h16 *dst, int K, int s)
{
    const h16 f = (h16)ldexpf(1.0f, s);
    for (int k = 0; k < K;) {
        const size_t vl = __riscv_vsetvl_e16m8(K - k);
        __riscv_vse16_v_f16m8(dst + k, __riscv_vfmul_vf_f16m8(__riscv_vle16_v_f16m8(src + k, vl), f, vl), vl);
        k += (int)vl;
    }
}
static inline void hcopy16(uint16_t *d, const h16 *s)
{
    uint64_t a, b;
    memcpy(&a, s, 8); memcpy(&b, s + 4, 8);
    memcpy(d, &a, 8); memcpy(d + 4, &b, 8);
}

/* R rows (row r at x + r * lda, K values; rows >= nr zero) into slab-major chunks: dst + sl * dslab + r * 8 (8 halves
 * per chunk), written in order (slab, row), so the destination is filled sequentially (h7: the row-major fill wrote
 * each line in several visits, ~1 GB/s). Per-row scales into rs[r] (2^-s; 1 when sc = 0). */
/* R rows (row r at x + r * lda, K values; rows >= nr zero) into the chunks dst + sl * dslab + r * 8 (8 halves per chunk;
 * dslab = R * 8, so the rows' packed slabs are contiguous). Row-major copy (each row read sequentially, its chunks
 * written dslab apart; h9: faster than the slab-major order). Scaling: per-row shift from the row's absmax, applied
 * afterwards in place on the packed slabs with one vector multiply per slab (pattern of the R factors x 8). */
static void hpack_rows(const h16 *x, int64_t lda, int nr, int R, int K, int nsl, uint16_t *dst, long dslab, int sc, float *rs)
{
    const int nfull = K / 8;
    h16 pat[256] __attribute__((aligned(64)));
    int anys = 0;
    /* --hime-pkv 1: full groups with 8-byte aligned rows: per slab one strided 2-field segment load of the R rows' chunks
     * and one unit-stride segment store of the R x 16 contiguous bytes (h12: the A100's scalar stores ran ~0.45 GB/s) */
    const int vec = k3_hio_pkv && nr == R && R <= 32 && ((uintptr_t)x & 7) == 0 && ((lda * 2) & 7) == 0;
    if (vec)
        for (int sl = 0; sl < nfull; sl++)
            __asm__ volatile("vsetvli zero, %[r], e64, m2, ta, ma\n\t vlsseg2e64.v v0, (%[s]), %[ld]\n\t vsseg2e64.v v0, (%[d])\n\t"
                             : : [r] "r"((long)R), [s] "r"(x + (size_t)sl * 8), [ld] "r"((long)lda * 2), [d] "r"(dst + (size_t)sl * dslab)
                             : "memory", "v0", "v1", "v2", "v3");
    for (int r = 0; r < R; r++) {
        uint16_t *d = dst + (size_t)r * 8;
        int s = 0;
        if (r >= nr) { for (int sl = 0; sl < nsl; sl++) memset(d + (size_t)sl * dslab, 0, 16); }
        else {
            const h16 *sr = x + (size_t)r * lda;
            if (sc) s = hsc_shift(hrow_amax(sr, K));
            if (!vec) for (int sl = 0; sl < nfull; sl++) hcopy16(d + (size_t)sl * dslab, sr + (size_t)sl * 8);
            if (nfull < nsl) { h16 t[8] = {0}; memcpy(t, sr + (size_t)nfull * 8, sizeof(h16) * (K - nfull * 8)); memcpy(d + (size_t)nfull * dslab, t, 16); }
        }
        rs[r] = ldexpf(1.0f, -s);
        anys |= s;
        const h16 f = (h16)ldexpf(1.0f, s);
        for (int j = 0; j < 8; j++) pat[r * 8 + j] = f;
    }
    if (!anys) return;
    const size_t vl = __riscv_vsetvl_e16m4((size_t)R * 8);
    const vfloat16m4_t pv = __riscv_vle16_v_f16m4(pat, vl);
    for (int sl = 0; sl < nsl; sl++) {
        h16 *d = (h16 *)(dst + (size_t)sl * dslab);
        __riscv_vse16_v_f16m4(d, __riscv_vfmul_vv_f16m4(__riscv_vle16_v_f16m4(d, vl), pv, vl), vl);
    }
}

static int hio_cpat(const float *cs, const h16 *bias, int N, int nb, float *cp, float *bq);
static hio_w *hio_prepare(const h16 *W, const h16 *bias, int N, int K)
{
    hio_w *h = calloc(1, sizeof(hio_w));
    h->N = N; h->K = K; h->nsl = (K + 7) / 8; h->nblk = (N + 31) / 32;
    h->bp = xalloc(sizeof(uint16_t) * (size_t)h->nblk * h->nsl * 256);
    h->cs = xalloc(sizeof(float) * (size_t)h->nblk * 32);
    for (int nb = 0; nb < h->nblk; nb++)
        hpack_rows(W + (size_t)nb * 32 * K, K, N - nb * 32 < 32 ? N - nb * 32 : 32, 32, K, h->nsl, h->bp + (size_t)nb * h->nsl * 256,
                   256, k3_hio_sc & 1, h->cs + (size_t)nb * 32);
    h->cp = xalloc(sizeof(float) * (size_t)h->nblk * 256);
    if (bias) h->bq = xalloc(sizeof(float) * (size_t)h->nblk * 256);
    for (int nb = 0; nb < h->nblk; nb++) h->anyc |= hio_cpat(h->cs, bias, N, nb, h->cp + (size_t)nb * 256, h->bq ? h->bq + (size_t)nb * 256 : NULL);
    return h;
}

/* row pattern of m-tile mt: rp [64] = as over 8 columns */
static void hio_rpat(const float *as, int M, int mt, float *rp)
{
    for (int r = 0; r < 8; r++) {
        const int m = mt * 8 + r;
        const float a = m < M ? as[m] : 1.0f;
        for (int j = 0; j < 8; j++) rp[r * 8 + j] = a;
    }
}
/* A rows of groups [g0, g1) (TM m-tiles each) of a [M, K] matrix (row stride lda); as[m] per-row scales, rpat [mt][64] */
static void hpack_a(const h16 *x, int64_t lda, int M, int K, int nsl, int TM, int g0, int g1, uint16_t *ap, float *as,
                    int sc, float *rpat)
{
    for (int g = g0; g < g1; g++) {
        const int m0 = g * TM * 8;
        if (k3_hio_dbg & 4) { for (int r = 0; r < TM * 8; r++) as[m0 + r] = 1.0f; continue; }
        hpack_rows(x + (size_t)m0 * lda, lda, M - m0 < TM * 8 ? M - m0 : TM * 8, TM * 8, K, nsl, ap + (size_t)g * nsl * TM * 64,
                   (long)TM * 64, sc, as + m0);
        if (sc) for (int t = 0; t < TM; t++) hio_rpat(as, M, g * TM + t, rpat + (size_t)(g * TM + t) * 64);
    }
}
typedef struct { const h16 *x; uint16_t *ap; float *as, *rpat; int M, K, nsl, TM, sc; } hio_pk;
static void hio_pack_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    const hio_pk *c = vc;
    hpack_a(c->x, c->K, c->M, c->K, c->nsl, c->TM, (int)u0, (int)u1, c->ap, c->as, c->sc, c->rpat);
}

/* register tiles: TM x 4 (8 x 8 fp32 accumulator pairs), fb [TM][4][64] */
static inline __attribute__((always_inline)) void hio_tile2(const uint16_t *a, const uint16_t *b, long n_, float *fb)
{
    __asm__ volatile(
        "vsetvli t0, zero, e32, m8, ta, ma\n\t vmv.v.i v8, 0\n\t vmv.v.i v16, 0\n\t vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "1:\n\t vl1re8.v v24, (%[a])\n\t addi t1, %[a], 128\n\t vl1re8.v v26, (t1)\n\t vl4re8.v v4, (%[b])\n\t"
        HWD(0x4f, 4, 8, 24, 4) HWD(0x4f, 4, 10, 24, 5) HWD(0x4f, 4, 12, 24, 6) HWD(0x4f, 4, 14, 24, 7)
        HWD(0x4f, 4, 16, 26, 4) HWD(0x4f, 4, 18, 26, 5) HWD(0x4f, 4, 20, 26, 6) HWD(0x4f, 4, 22, 26, 7)
        "addi %[a], %[a], 256\n\t addi %[b], %[b], 512\n\t addi %[n], %[n], -1\n\t bnez %[n], 1b\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t vse32.v v8, (%[f0])\n\t vse32.v v16, (%[f1])\n\t"
        : [a] "+r"(a), [b] "+r"(b), [n] "+r"(n_)
        : [f0] "r"(fb), [f1] "r"(fb + 256)
        : "t0", "t1", "memory", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
          "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27");
}
/* 3 x 4: A m-tiles in v24 / v25 / v26 (slide 0 reads vs1 only), B v4..v7, accumulators m-tile 0 v8..v15, 1 v16..v23,
 * 2 v0 v2 v28 v30; 896 B of operands per 12 vfwmadots (2 x 4: 768 B per 8) */
static inline __attribute__((always_inline)) void hio_tile3(const uint16_t *a, const uint16_t *b, long n_, float *fb)
{
    __asm__ volatile(
        "vsetvli t0, zero, e32, m8, ta, ma\n\t vmv.v.i v8, 0\n\t vmv.v.i v16, 0\n\t"
        "vsetvli t0, zero, e32, m4, ta, ma\n\t vmv.v.i v0, 0\n\t vmv.v.i v28, 0\n\t vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "1:\n\t vl1re8.v v24, (%[a])\n\t addi t1, %[a], 128\n\t vl1re8.v v25, (t1)\n\t addi t1, %[a], 256\n\t vl1re8.v v26, (t1)\n\t"
        "vl4re8.v v4, (%[b])\n\t"
        HWD(0x4f, 4, 8, 24, 4) HWD(0x4f, 4, 10, 24, 5) HWD(0x4f, 4, 12, 24, 6) HWD(0x4f, 4, 14, 24, 7)
        HWD(0x4f, 4, 16, 25, 4) HWD(0x4f, 4, 18, 25, 5) HWD(0x4f, 4, 20, 25, 6) HWD(0x4f, 4, 22, 25, 7)
        HWD(0x4f, 4, 0, 26, 4) HWD(0x4f, 4, 2, 26, 5) HWD(0x4f, 4, 28, 26, 6) HWD(0x4f, 4, 30, 26, 7)
        "addi %[a], %[a], 384\n\t addi %[b], %[b], 512\n\t addi %[n], %[n], -1\n\t bnez %[n], 1b\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t vse32.v v8, (%[f0])\n\t vse32.v v16, (%[f1])\n\t"
        "vsetvli t0, zero, e32, m4, ta, ma\n\t vse32.v v0, (%[f2])\n\t vse32.v v28, (%[f3])\n\t"
        : [a] "+r"(a), [b] "+r"(b), [n] "+r"(n_)
        : [f0] "r"(fb), [f1] "r"(fb + 256), [f2] "r"(fb + 512), [f3] "r"(fb + 640)
        : "t0", "t1", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
          "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v28", "v29", "v30", "v31");
}

/* epilogue of one m-tile (rows m0 .. m0 + 7) x one n-block: fb [4][64]; rp [64] or NULL; cp / bq [4][64] or NULL.
 * 64-lane vector ops (e32 m2 at VLEN 1024), then 8 rows of 16 bytes by scalar copies (the A100 pays ~8 cycles per vector
 * op whatever vl). y[m * ldc + n] = fp16(acc * as[m] * cs[n] + fp32(bias[n])). */
static inline void hio_epi(const float *fb, h16 *y, int64_t ldc, int M, int N, int m0, int nb, const float *rp,
                            const float *cp, const float *bq)
{
    if ((k3_hio_dbg & 1) || m0 >= M) return;
    const int n0 = nb * 32, nn = N - n0 < 32 ? N - n0 : 32, mr = M - m0 < 8 ? M - m0 : 8;
    h16 o[64] __attribute__((aligned(128)));
    const size_t vl = __riscv_vsetvl_e32m2(64);
    vfloat32m2_t rv;
    if (rp) rv = __riscv_vle32_v_f32m2(rp, vl);
    for (int t = 0; t * 8 < nn; t++) {
        vfloat32m2_t v = __riscv_vle32_v_f32m2(fb + t * 64, vl);
        if (rp) v = __riscv_vfmul_vv_f32m2(v, rv, vl);
        if (cp) v = __riscv_vfmul_vv_f32m2(v, __riscv_vle32_v_f32m2(cp + t * 64, vl), vl);
        if (bq) v = __riscv_vfadd_vv_f32m2(v, __riscv_vle32_v_f32m2(bq + t * 64, vl), vl);
        __riscv_vse16_v_f16m1(o, __riscv_vfncvt_f_f_w_f16m1(v, vl), vl);
        const int nc = nn - t * 8 < 8 ? nn - t * 8 : 8;
        h16 *yr = y + (size_t)m0 * ldc + n0 + t * 8;
        if (nc == 8) for (int i = 0; i < mr; i++) hcopy16((uint16_t *)(yr + (size_t)i * ldc), o + i * 8);
        else for (int i = 0; i < mr; i++) memcpy(yr + (size_t)i * ldc, o + i * 8, sizeof(h16) * nc);
    }
}
/* column patterns of n-block nb: cp [4][64] = cs over 8 rows (returns 0 when every cs is 1), bq [4][64] = bias */
static int hio_cpat(const float *cs, const h16 *bias, int N, int nb, float *cp, float *bq)
{
    int any = 0;
    for (int t = 0; t < 4; t++)
        for (int j = 0; j < 8; j++) {
            const int n = nb * 32 + t * 8 + j;
            const float c = n < N ? cs[n] : 1.0f, b = bias && n < N ? (float)bias[n] : 0.0f;
            any |= c != 1.0f;
            for (int i = 0; i < 8; i++) { cp[t * 64 + i * 8 + j] = c; if (bq) bq[t * 64 + i * 8 + j] = b; }
        }
    return any;
}

/* one n-block (B panel b0) x groups [g0, g1) of TM m-tiles */
/* (ag: the packed A of group g0; rpat: the row patterns of group g0's first m-tile, or NULL) */
static void hio_block(const uint16_t *ag, const uint16_t *b0, int nsl, int TM, int g0, int g1, h16 *y, int64_t ldc,
                       int M, int N, int nb, const float *rpat, const float *cp, const float *bq)
{
    float fb[768] __attribute__((aligned(128)));
    for (int g = g0; g < g1; g++) {
        const uint16_t *a = ag + (size_t)(g - g0) * nsl * TM * 64;
        if (!(k3_hio_dbg & 2)) { if (TM == 3) hio_tile3(a, b0, nsl, fb); else hio_tile2(a, b0, nsl, fb); }
        for (int t = 0; t < TM; t++) {
            const int mt = g * TM + t;
            hio_epi(fb + t * 256, y, ldc, M, N, mt * 8, nb, rpat ? rpat + (size_t)(mt - g0 * TM) * 64 : NULL, cp, bq);
        }
    }
}

typedef struct { const hio_w *h; const uint16_t *ap; const float *rpat; h16 *y; int M, TM, ng, mper, mgroups; } hio_ctx;
static void hio_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    const hio_ctx *c = vc;
    const hio_w *h = c->h;
    for (int64_t u = u0; u < u1; u++) {
        const int nb = (int)(u / c->mgroups), mg = (int)(u % c->mgroups);
        const int g0 = mg * c->mper, g1 = g0 + c->mper < c->ng ? g0 + c->mper : c->ng;
        hio_block(c->ap + (size_t)g0 * h->nsl * c->TM * 64, h->bp + (size_t)nb * h->nsl * 256, h->nsl, c->TM, g0, g1, c->y, h->N,
                   c->M, h->N, nb, c->rpat ? c->rpat + (size_t)g0 * c->TM * 64 : NULL,
                   h->anyc ? h->cp + (size_t)nb * 256 : NULL, h->bq ? h->bq + (size_t)nb * 256 : NULL);
    }
}

/* ---- bmm_strided on the IME (--hime bit 2): per batch, A [M, K] (row stride p8) and B (either [K, N] with row stride
 * p13, or [N, K] read through column stride p14) packed into the tile layouts with per-row / per-column scales,
 * C [M, N] (row stride p18), no bias. */
typedef struct { mbpi_graph *g; mbpi_op *op; uint16_t *ap, *bp; float *as, *cs, *rpat, *cpat; int nsl, ng, nblk, TM, mper, mgroups, sc; } hiob_ctx;
static void hiob_pack(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    hiob_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t *p = op->ip;
    const int64_t B1 = p[1];
    const int M = (int)p[2], K = (int)p[3], N = (int)p[4], nsl = c->nsl, TM = c->TM;
    const h16 *a = IN(0), *b = IN(1);
    for (int64_t bt = u0; bt < u1; bt++) {
        const int64_t x = bt / B1, yy = bt % B1;
        const h16 *A = a + p[5] + x * p[6] + yy * p[7], *Bm = b + p[10] + x * p[11] + yy * p[12];
        uint16_t *ap = c->ap + (size_t)bt * c->ng * nsl * TM * 64, *bp = c->bp + (size_t)bt * c->nblk * nsl * 256;
        float *as = c->as + (size_t)bt * c->ng * TM * 8, *cs = c->cs + (size_t)bt * c->nblk * 32;
        hpack_a(A, p[8], M, K, nsl, TM, 0, c->ng, ap, as, c->sc, c->rpat + (size_t)bt * c->ng * TM * 64);
        if (k3_hio_dbg & 8) { for (int n = 0; n < c->nblk * 32; n++) cs[n] = 1.0f; }
        else if (p[14] == 1 && k3_hio_bt) {    /* B (k, n) at k * p13 + n: scalar transpose (--hime-bt 1) */
            for (int nb = 0; nb < c->nblk; nb++) {
                const int n0 = nb * 32, nn = N - n0 < 32 ? N - n0 : 32;
                float am[32] = {0};
                for (int k = 0; k < K; k++) { const h16 *r = Bm + (size_t)k * p[13] + n0; for (int j = 0; j < nn; j++) { const float v = fabsf((float)r[j]); if (v > am[j]) am[j] = v; } }
                float f[32];
                for (int j = 0; j < 32; j++) { const int sh = j < nn && c->sc ? hsc_shift(am[j]) : 0; f[j] = ldexpf(1.0f, sh); cs[n0 + j] = ldexpf(1.0f, -sh); }
                uint16_t *d0 = bp + (size_t)nb * nsl * 256;
                for (int sl = 0; sl < nsl; sl++) {
                    h16 *d = (h16 *)(d0 + (size_t)sl * 256);
                    for (int j = 0; j < 32; j++)
                        for (int k = 0; k < 8; k++) {
                            const int kk = sl * 8 + k;
                            d[j * 8 + k] = j < nn && kk < K ? (h16)((float)Bm[(size_t)kk * p[13] + n0 + j] * f[j]) : (h16)0.0f;
                        }
                }
            }
        }
        else if (p[14] != 1) {                       /* B (k, n) at n * p14 + k: rows n contiguous in k */
            for (int nb = 0; nb < c->nblk; nb++)
                hpack_rows(Bm + (size_t)nb * 32 * p[14], p[14], N - nb * 32 < 32 ? N - nb * 32 : 32, 32, K, nsl,
                           bp + (size_t)nb * nsl * 256, 256, c->sc, cs + (size_t)nb * 32);
        } else {                                /* B (k, n) at k * p13 + n: 8 x 32 transposes by segment stores */
            for (int nb = 0; nb < c->nblk; nb++) {
                const int n0 = nb * 32, nn = N - n0 < 32 ? N - n0 : 32;
                const size_t vl = __riscv_vsetvl_e16m1(nn);
                vfloat16m1_t am = __riscv_vfmv_v_f_f16m1((h16)0, vl);
                for (int k = 0; k < K; k++) am = __riscv_vfmax_vv_f16m1(am, __riscv_vfabs_v_f16m1(__riscv_vle16_v_f16m1(Bm + (size_t)k * p[13] + n0, vl), vl), vl);
                h16 amx[64], scv[64];
                __riscv_vse16_v_f16m1(amx, am, vl);
                for (int j = 0; j < 32; j++) {
                    const int s = j < nn && c->sc ? hsc_shift((float)amx[j]) : 0;
                    scv[j] = (h16)ldexpf(1.0f, s);
                    cs[n0 + j] = ldexpf(1.0f, -s);
                }
                const vfloat16m1_t sv = __riscv_vle16_v_f16m1(scv, vl);
                uint16_t *d0 = bp + (size_t)nb * nsl * 256;
                if (nn < 32) memset(d0, 0, sizeof(uint16_t) * (size_t)nsl * 256);
                for (int sl = 0; sl < nsl; sl++) {
                    const h16 *r0 = Bm + (size_t)sl * 8 * p[13] + n0;
                    const long ld = (long)p[13] * 2, kr = K - sl * 8 < 8 ? K - sl * 8 : 8;
                    __asm__ volatile("vsetvli zero, %[vl], e16, m1, ta, ma\n\t"
                                     "vmv.v.i v0, 0\n\t vmv.v.i v1, 0\n\t vmv.v.i v2, 0\n\t vmv.v.i v3, 0\n\t"
                                     "vmv.v.i v4, 0\n\t vmv.v.i v5, 0\n\t vmv.v.i v6, 0\n\t vmv.v.i v7, 0\n\t"
                                     "mv t1, %[r]\n\t li t2, 0\n\t"
                                     "1:\n\t bge t2, %[kr], 2f\n\t vle16.v v0, (t1)\n\t vfmul.vv v0, v0, %[sv]\n\t add t1, t1, %[ld]\n\t addi t2, t2, 1\n\t"
                                     "bge t2, %[kr], 2f\n\t vle16.v v1, (t1)\n\t vfmul.vv v1, v1, %[sv]\n\t add t1, t1, %[ld]\n\t addi t2, t2, 1\n\t"
                                     "bge t2, %[kr], 2f\n\t vle16.v v2, (t1)\n\t vfmul.vv v2, v2, %[sv]\n\t add t1, t1, %[ld]\n\t addi t2, t2, 1\n\t"
                                     "bge t2, %[kr], 2f\n\t vle16.v v3, (t1)\n\t vfmul.vv v3, v3, %[sv]\n\t add t1, t1, %[ld]\n\t addi t2, t2, 1\n\t"
                                     "bge t2, %[kr], 2f\n\t vle16.v v4, (t1)\n\t vfmul.vv v4, v4, %[sv]\n\t add t1, t1, %[ld]\n\t addi t2, t2, 1\n\t"
                                     "bge t2, %[kr], 2f\n\t vle16.v v5, (t1)\n\t vfmul.vv v5, v5, %[sv]\n\t add t1, t1, %[ld]\n\t addi t2, t2, 1\n\t"
                                     "bge t2, %[kr], 2f\n\t vle16.v v6, (t1)\n\t vfmul.vv v6, v6, %[sv]\n\t add t1, t1, %[ld]\n\t addi t2, t2, 1\n\t"
                                     "bge t2, %[kr], 2f\n\t vle16.v v7, (t1)\n\t vfmul.vv v7, v7, %[sv]\n\t"
                                     "2:\n\t vsseg8e16.v v0, (%[d])\n\t"
                                     :
                                     : [vl] "r"(vl), [r] "r"(r0), [ld] "r"(ld), [kr] "r"(kr), [sv] "vr"(sv), [d] "r"(d0 + (size_t)sl * 256)
                                     : "t1", "t2", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
                }
            }
        }
        if (c->sc) for (int nb = 0; nb < c->nblk; nb++) hio_cpat(cs, NULL, N, nb, c->cpat + ((size_t)bt * c->nblk + nb) * 256, NULL);
    }
}
static void hiob_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    hiob_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t *p = op->ip;
    const int64_t B1 = p[1];
    const int M = (int)p[2], N = (int)p[4], TM = c->TM;
    h16 *cc = OUT(0);
    const int64_t per = (int64_t)c->nblk * c->mgroups;
    for (int64_t u = u0; u < u1; u++) {
        const int64_t bt = u / per, r = u % per;
        const int nb = (int)(r / c->mgroups), mg = (int)(r % c->mgroups);
        const int64_t x = bt / B1, yy = bt % B1;
        h16 *C = cc + p[15] + x * p[16] + yy * p[17];
        const uint16_t *ap = c->ap + (size_t)bt * c->ng * c->nsl * TM * 64, *bp = c->bp + ((size_t)bt * c->nblk + nb) * c->nsl * 256;
        const int g0 = mg * c->mper, g1 = g0 + c->mper < c->ng ? g0 + c->mper : c->ng;
        hio_block(ap + (size_t)g0 * c->nsl * TM * 64, bp, c->nsl, TM, g0, g1, C, p[18], M, N, nb,
                   c->sc ? c->rpat + ((size_t)bt * c->ng + g0) * TM * 64 : NULL,
                   c->sc ? c->cpat + ((size_t)bt * c->nblk + nb) * 256 : NULL, NULL);
    }
}

/* the scalar model (no flush below 2^(-14 - s): applied to the scaled operands as the kernel sees them) */
static float hmodel(const h16 *A, int64_t sa, const h16 *B, int64_t sb, int K, float ra, float rb)
{
    const float fa = 1.0f / ra, fb = 1.0f / rb;
    float f = 0.0f;
    for (int s0 = 0; s0 < K; s0 += 8) {
        double q = (double)f;
        for (int kk = s0; kk < s0 + 8 && kk < K; kk++) {
            float av = (float)(h16)((float)A[kk * sa] * fa), bv = (float)(h16)((float)B[kk * sb] * fb);
            if (fabsf(av) < 0x1p-14f) av = 0.0f;
            if (fabsf(bv) < 0x1p-14f) bv = 0.0f;
            q += (double)av * (double)bv;
        }
        f = (float)q;
    }
    return f * ra * rb;
}
static void hcheck_one(h16 got, float want, long m, long n)
{
    const h16 r = (h16)want;
    k3_hio_nchk++;
    if (memcmp(&r, &got, 2)) {
        if (k3_hio_bad < 8) fprintf(stderr, "HIME_CHECK mismatch m %ld n %ld got %g want %g\n", m, n, (float)got, (float)r);
        k3_hio_bad++;
    }
}

static void hgroups(int ng, int nn, int nw, int *mper, int *mgroups)
{
    int mg = 1;
    while (mg < ng && nn * mg < 3 * nw) mg++;
    *mper = (ng + mg - 1) / mg;
    *mgroups = (ng + *mper - 1) / *mper;
}

static void hiob_run(mbpi_graph *g, mbpi_op *op)
{
    const int64_t *p = op->ip;
    const int64_t nbt = p[0] * p[1];
    const int TM = hio_tm((int)p[2]);
    hiob_ctx c = {g, op, NULL, NULL, NULL, NULL, NULL, NULL, (int)((p[3] + 7) / 8), (int)((p[2] + TM * 8 - 1) / (TM * 8)),
                  (int)((p[4] + 31) / 32), TM, 1, 1, (k3_hio_sc >> 1) & 1};
    c.ap = shared_scratch(2, sizeof(uint16_t) * (size_t)nbt * c.ng * c.nsl * TM * 64);
    c.bp = shared_scratch(3, sizeof(uint16_t) * (size_t)nbt * c.nblk * c.nsl * 256);
    c.as = shared_scratch(1, sizeof(float) * (size_t)nbt * (c.ng * TM * 72 + c.nblk * 288));
    c.cs = c.as + (size_t)nbt * c.ng * TM * 8;
    c.rpat = c.cs + (size_t)nbt * c.nblk * 32;
    c.cpat = c.rpat + (size_t)nbt * c.ng * TM * 64;
    const int nw = mbpi_pool_size();
    if (nw == 1 || nbt < 2) hiob_pack(&c, 0, nbt, 0); else mbpi_parallel(nbt, 1, hiob_pack, &c);
    hgroups(c.ng, (int)(nbt * c.nblk), nw, &c.mper, &c.mgroups);
    const int64_t nu = nbt * c.nblk * c.mgroups;
    if (nw == 1 || nu < 2) hiob_range(&c, 0, nu, 0); else mbpi_parallel(nu, 1, hiob_range, &c);
    if (k3_hio_check) {        /* batch 0, the first 16 rows */
        const int64_t M = p[2], K = p[3], N = p[4];
        const h16 *A = (const h16 *)IN(0) + p[5], *Bm = (const h16 *)IN(1) + p[10];
        const h16 *C = (const h16 *)OUT(0) + p[15];
        for (int64_t m = 0; m < (M < 16 ? M : 16); m++)
            for (int64_t n = 0; n < N; n++) {
                const h16 *bcol = p[14] == 1 ? Bm + n : Bm + n * p[14];
                hcheck_one(C[m * p[18] + n], hmodel(A + m * p[8], 1, bcol, p[14] == 1 ? p[13] : 1, (int)K, c.as[m], c.cs[n]), (long)m, (long)n);
            }
    }
}

/* --hime-own: one unit = one m-group; the worker packs that group's A into its own buffer and sweeps every n-block */
typedef struct { const hio_w *h; const hio_pk *pk; h16 *y; } hio_own_ctx;
static __thread uint16_t *hown_p;
static __thread size_t hown_n;
static void hio_own_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    const hio_own_ctx *c = vc;
    const hio_w *h = c->h;
    const hio_pk *pk = c->pk;
    const size_t gsz = (size_t)h->nsl * pk->TM * 64;
    if (hown_n < gsz) { free(hown_p); hown_n = gsz; hown_p = aligned_alloc(128, gsz * sizeof(uint16_t)); }
    const size_t bsz = (size_t)h->nsl * 256;    /* halves per B n-block */
    uint16_t *tcm = NULL;
    if (k3_hio_tcm && (gsz + 2 * bsz) * sizeof(uint16_t) <= (size_t)0x60000) {
        extern int8_t *k3_tcm_get(void);
        tcm = (uint16_t *)k3_tcm_get();
    }
    for (int64_t g = u0; g < u1; g++) {
        /* as / rpat go to the shared arrays (each group owns its rows), A to the worker's buffer (or its TCM block, with
         * each B n-block copied behind it: both K-loop operands from the A100 pair's TCM, --hime-tcm 1) */
        uint16_t *ag = tcm ? tcm : hown_p;
        hpack_a(pk->x, pk->K, pk->M, pk->K, pk->nsl, pk->TM, (int)g, (int)g + 1, ag - (size_t)g * gsz, pk->as, pk->sc, pk->rpat);
        for (int nb = 0; nb < h->nblk; nb++) {
            const uint16_t *b0 = h->bp + (size_t)nb * bsz;
            if (tcm) {                          /* double buffer: n-block nb into slot nb % 2 */
                uint16_t *d = tcm + gsz + (size_t)(nb & 1) * bsz;
                const uint8_t *src = (const uint8_t *)b0;
                for (size_t i = 0, nby = bsz * 2; i < nby;) {
                    const size_t vl = __riscv_vsetvl_e8m8(nby - i);
                    __riscv_vse8_v_u8m8((uint8_t *)d + i, __riscv_vle8_v_u8m8(src + i, vl), vl);
                    i += vl;
                }
                b0 = d;
            }
            hio_block(ag, b0, h->nsl, pk->TM, (int)g, (int)g + 1, c->y, h->N, pk->M, h->N, nb,
                       pk->sc ? pk->rpat + (size_t)g * pk->TM * 64 : NULL, h->anyc ? h->cp + (size_t)nb * 256 : NULL,
                       h->bq ? h->bq + (size_t)nb * 256 : NULL);
        }
    }
}

static void hio_run(mbpi_graph *g, mbpi_op *op, const hio_w *h, const h16 *bias)
{
    const int M = (int)P(0), nw = mbpi_pool_size(), TM = hio_tm(M), ng = (M + TM * 8 - 1) / (TM * 8);
    const size_t need = (size_t)ng * h->nsl * TM * 64;
    if (hio_an < need) { free(hio_ap); hio_an = (need + 4095) & ~(size_t)4095; hio_ap = aligned_alloc(128, hio_an * sizeof(uint16_t)); }
    if (hio_asn < (size_t)ng * TM * 72) { free(hio_as); hio_asn = (size_t)ng * TM * 72; hio_as = aligned_alloc(128, hio_asn * sizeof(float)); }
    const int sc = k3_hio_sc & 1;
    float *rpat = hio_as + (size_t)ng * TM * 8;
    hio_pk pk = {IN(0), hio_ap, hio_as, rpat, M, h->K, h->nsl, TM, sc};
    if (k3_hio_own && nw > 1 && ng >= nw) {
        hio_own_ctx oc = {h, &pk, OUT(0)};
        mbpi_parallel(ng, 1, hio_own_range, &oc);
    } else {
    if (nw == 1 || ng < 2) hio_pack_range(&pk, 0, ng, 0);
    else mbpi_parallel(ng, 1, hio_pack_range, &pk);
    hio_ctx c = {h, hio_ap, sc ? rpat : NULL, OUT(0), M, TM, ng, 1, 1};
    hgroups(ng, h->nblk, nw, &c.mper, &c.mgroups);
    const int64_t nu = (int64_t)h->nblk * c.mgroups;
    if (nw == 1 || nu < 2) hio_range(&c, 0, nu, 0);
    else mbpi_parallel(nu, 1, hio_range, &c);
    }
    if (k3_hio_check) {        /* the first 16 rows; W rows unpacked from op->wp[0] */
        const h16 *x = IN(0), *W = op->wp[0], *y = OUT(0);
        for (int m = 0; m < (M < 16 ? M : 16); m++)
            for (int n = 0; n < h->N; n++)
                hcheck_one(y[(size_t)m * h->N + n], hmodel(x + (size_t)m * h->K, 1, W + (size_t)n * h->K, 1, h->K, hio_as[m], h->cs[n]) + (bias ? (float)bias[n] : 0.0f), m, n);
    }
}
#endif

static int hlinear_prepare(mbpi_op *op)
{
    const int K = (int)P(1), N = (int)P(2);
    if (!((P(K3_IP_WF16) & 1)) || (op->wp[1] && !((P(K3_IP_WF16) >> 1) & 1))) return 0;
#ifndef K3_NO_IME
    if (k3_hime && __riscv_vlenb() == 128) {          /* (k3_a100ime) A100 IME: weights packed in its tile layout only */
        hlin_w *w = calloc(1, sizeof(hlin_w));
        w->N = N; w->K = K;
        w->hime = k3_hime_pack(op->wp[0], K, 1, N, K, op->wp[1]);
        op->prep.wpack = w;
        op->hime = 1;
        return 1;
    }
#endif
    hlin_w *w = calloc(1, sizeof(hlin_w));
    w->cfg = cfg_m(P(0));
    w->NB = hg_nb(w->cfg);
    w->N = N;
    w->K = K;
    w->nblk = (N + w->NB - 1) / w->NB;
    w->wt = xalloc(sizeof(h16) * (size_t)w->nblk * w->NB * K);
    const h16 *src = op->wp[0];
    for (int nb = 0; nb < w->nblk; nb++)
        for (int k = 0; k < K; k++)
            for (int j = 0; j < w->NB; j++) {
                const int n = nb * w->NB + j;
                w->wt[((size_t)nb * K + k) * w->NB + j] = n < N ? src[(size_t)n * K + k] : (h16)0;
            }
    if (op->wp[1]) {
        w->bias = xalloc(sizeof(h16) * (size_t)w->nblk * w->NB);
        memcpy(w->bias, op->wp[1], sizeof(h16) * N);
    }
    if (k3_hgemm32 == 2) {                   /* (Q428) fp32 copy of the packed weights for hgemm_m*g */
        const size_t nwt = (size_t)w->nblk * w->NB * K;
        w->wt32 = xalloc(sizeof(float) * nwt);
        for (size_t i = 0; i < nwt;) {
            size_t vl = __riscv_vsetvl_e16m4(nwt - i);
            __riscv_vse32_v_f32m8(w->wt32 + i, __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(w->wt + i, vl), vl), vl);
            i += vl;
        }
    }
#ifndef K3_NO_IME
    if ((k3_hio & 1) && __riscv_vlenb() == 128) w->hio = hio_prepare(op->wp[0], op->wp[1], N, K);   /* consolidated: idle-opt --hio */
#endif
    op->prep.wpack = w;
    return 1;
}

/* (k1-opt2, --k1sel 8192, OFF by default: OPT-IN NUMERICS) fp16-accumulate GEMM on the K1. The X60 issues the
 * non-widening e16 vfmacc at 2x the MAC rate of the widening vfwmacc (ime16 LMUL sweep ef0adb: 16 vs 8 MAC / cycle). Each
 * output sums --h16kc consecutive products in fp16 (vfmacc.vf e16, rounded to fp16 after every FMA), then widens the
 * partial into an fp32 accumulator (vfwadd.wv); y = fp16(acc32 + bias). 12 rows x 32 columns (e16m2 accumulators) per
 * block, B chunks of 128 k steps from L1; the rows past the last 12-row block use the default (fp32) kernel. */
int k3_h16kc = 32;
#define HA2(c, s) c = __riscv_vfmacc_vf_f16m2(c, s, v, vl)
#define HAF(r, c) do { float *q = P + (size_t)(m - m0 + (r)) * 32;                                                         \
        vfloat32m4_t w_ = first ? __riscv_vfwcvt_f_f_v_f32m4(c, vl) : __riscv_vfwadd_wv_f32m4(__riscv_vle32_v_f32m4(q, vl), c, vl); \
        if (last) { if (bias) w_ = __riscv_vfadd_vv_f32m4(w_, bv, vl);                                                    \
                    __riscv_vse16_v_f16m2((h16 *)C + (size_t)(m + (r)) * ldc + n0, __riscv_vfncvt_f_f_w_f16m2(w_, vl), vl); } \
        else __riscv_vse32_v_f32m4(q, w_, vl); } while (0)
static int hgemm_acc16(const h16 *A, int64_t lda, const h16 *B, int64_t ldb, void *C, int64_t ldc, int m0, int m1, int K, int N,
                       const h16 *bias, int kc)
{
    const int mr = m0 + (m1 - m0) / 12 * 12;
    if (mr == m0) return m0;
    if (kc < 1) kc = K;
    float *P = kcbuf((size_t)(mr - m0) * 32);
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m4(N - n0);
        vfloat32m4_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + n0, vl), vl) : __riscv_vfmv_v_f_f32m4(0.0f, vl);
        for (int k0 = 0; k0 < K; k0 += 128) {
            const int k1 = k0 + 128 < K ? k0 + 128 : K;
            for (int m = m0; m < mr; m += 12) {
                const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda,
                          *a6 = a5 + lda, *a7 = a6 + lda, *a8 = a7 + lda, *a9 = a8 + lda, *a10 = a9 + lda, *a11 = a10 + lda;
                for (int s0 = k0; s0 < k1; s0 += kc) {
                    const int s1 = s0 + kc < k1 ? s0 + kc : k1, first = s0 == 0, last = s1 == K;
                    vfloat16m2_t z = __riscv_vfmv_v_f_f16m2(0, vl), c0 = z, c1 = z, c2 = z, c3 = z, c4 = z, c5 = z, c6 = z, c7 = z, c8 = z, c9 = z, c10 = z, c11 = z;
                    const h16 *b = B + n0 + (size_t)s0 * ldb;
                    for (int k = s0; k < s1; k++, b += ldb) {
                        vfloat16m2_t v = __riscv_vle16_v_f16m2(b, vl);
                        HA2(c0, a0[k]); HA2(c1, a1[k]); HA2(c2, a2[k]); HA2(c3, a3[k]); HA2(c4, a4[k]); HA2(c5, a5[k]);
                        HA2(c6, a6[k]); HA2(c7, a7[k]); HA2(c8, a8[k]); HA2(c9, a9[k]); HA2(c10, a10[k]); HA2(c11, a11[k]);
                    }
                    HAF(0, c0); HAF(1, c1); HAF(2, c2); HAF(3, c3); HAF(4, c4); HAF(5, c5); HAF(6, c6); HAF(7, c7); HAF(8, c8); HAF(9, c9); HAF(10, c10); HAF(11, c11);
                }
            }
        }
        n0 += (int)vl;
    }
    return mr;
}
/* --h16rows 6 (default): 6 rows x 64 columns from two adjacent 32-column panels in one e16m4 group (acc16 bench: 1.2-1.4x the
 * widening kernel at 1 hart; the 12 x 32 form reaches 0.85-1.15x); units of panel pairs. --h16rows 12: hgemm_acc16. */
int k3_h16rows = 6;
#define HA4(c, s) c = __riscv_vfmacc_vf_f16m4(c, s, v, 64)
#define HFH(r, c, h) do { vfloat16m2_t ch_ = __riscv_vget_v_f16m4_f16m2(c, h); float *q = P + ((size_t)(h) * (mr - m0) + (m - m0 + (r))) * 32; \
        vfloat32m4_t w_ = first ? __riscv_vfwcvt_f_f_v_f32m4(ch_, 32) : __riscv_vfwadd_wv_f32m4(__riscv_vle32_v_f32m4(q, 32), ch_, 32); \
        if (last) { if (bias) w_ = __riscv_vfadd_vv_f32m4(w_, h ? bv1 : bv0, 32);                                         \
                    __riscv_vse16_v_f16m2((h16 *)C + (size_t)(m + (r)) * ldc + 32 * (h), __riscv_vfncvt_f_f_w_f16m2(w_, 32), 32); } \
        else __riscv_vse32_v_f32m4(q, w_, 32); } while (0)
#define HF4(r, c) do { HFH(r, c, 0); HFH(r, c, 1); } while (0)
/* two full 32-column panels B0 (columns 0..31 of C) and B1 (32..63), rows [m0, m1) in blocks of 6; returns the first row not done */
static int hgemm_acc16x6(const h16 *A, int64_t lda, const h16 *B0, const h16 *B1, void *C, int64_t ldc, int m0, int m1, int K,
                         const h16 *bias, int kc)
{
    const int mr = m0 + (m1 - m0) / 6 * 6;
    if (mr == m0) return m0;
    if (kc < 1) kc = K;
    float *P = kcbuf((size_t)(mr - m0) * 64);
    vfloat32m4_t bv0 = __riscv_vfmv_v_f_f32m4(0.0f, 32), bv1 = bv0;
    if (bias) { bv0 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias, 32), 32); bv1 = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + 32, 32), 32); }
    for (int k0 = 0; k0 < K; k0 += 128) {
        const int k1 = k0 + 128 < K ? k0 + 128 : K;
        for (int m = m0; m < mr; m += 6) {
            const h16 *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
            for (int s0 = k0; s0 < k1; s0 += kc) {
                const int s1 = s0 + kc < k1 ? s0 + kc : k1, first = s0 == 0, last = s1 == K;
                vfloat16m4_t z = __riscv_vfmv_v_f_f16m4(0, 64), c0 = z, c1 = z, c2 = z, c3 = z, c4 = z, c5 = z;
                const h16 *b = B0 + (size_t)s0 * 32, *bq = B1 + (size_t)s0 * 32;
                for (int k = s0; k < s1; k++, b += 32, bq += 32) {
                    vfloat16m4_t v = __riscv_vset_v_f16m2_f16m4(__riscv_vundefined_f16m4(), 0, __riscv_vle16_v_f16m2(b, 32));
                    v = __riscv_vset_v_f16m2_f16m4(v, 1, __riscv_vle16_v_f16m2(bq, 32));
                    HA4(c0, a0[k]); HA4(c1, a1[k]); HA4(c2, a2[k]); HA4(c3, a3[k]); HA4(c4, a4[k]); HA4(c5, a5[k]);
                }
                HF4(0, c0); HF4(1, c1); HF4(2, c2); HF4(3, c3); HF4(4, c4); HF4(5, c5);
            }
        }
    }
    return mr;
}
typedef struct { mbpi_graph *g; mbpi_op *op; int mper, mgroups; const float *x32; const h16 *ap; int mmaj, pair; } hlin_ctx;
/* (k1-opt2) --k1sel 512: linears on the K-blocked 7-row path with K >= --hpk-kmin pack A once per op (7-row groups,
 * hgemm_m4_kc7p) and run m-major units of --hmb rows (all harts on one m-block: its A stays in the shared L2, each B
 * panel is re-read M / hmb times); --k1sel 1024: m-major units of 2 hmb rows without the pack on teams of more than 4
 * harts (both clusters). Partition / layout only: byte-identical. */
int k3_hpk_kmin = 768, k3_hmb = 70;
static __thread h16 *hpk_p;
static __thread size_t hpk_n;
typedef struct { const h16 *x; h16 *ap; int K; } hpk_ctx;
static void hpk_range(void *vc, int64_t g0, int64_t g1, int wid)
{
    (void)wid;
    hpk_ctx *c = vc;
    const int K = c->K;
    for (int64_t g = g0; g < g1; g++)
        for (int r = 0; r < 7; r++) {
            const h16 *src = c->x + ((size_t)g * 7 + r) * K;
            h16 *dst = c->ap + (size_t)g * K * 8 + r;
            for (int k = 0; k < K;) {
                size_t vl = __riscv_vsetvl_e16m4(K - k);
                __riscv_vsse16_v_f16m4(dst + (size_t)k * 8, 16, __riscv_vle16_v_f16m4(src + k, vl), vl);
                k += (int)vl;
            }
        }
}

static __thread float *hl32_p;   /* (Q428) fp32 activations of the running linear, owned by the calling (pool master) thread; workers get the pointer via hlin_ctx */
static __thread size_t hl32_n;
static void hlinear_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    hlin_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    hlin_w *w = op->prep.wpack;
    const int M = (int)P(0), K = w->K, N = w->N;
    const h16 *x = IN(0);
    h16 *y = OUT(0);
    for (int64_t u = u0; u < u1; u++) {
        if (c->pair) {                          /* (k1-opt2) --h16rows 6: unit = a pair of panels x an m-group */
            const int nb = 2 * (int)(u / c->mgroups), mg = (int)(u % c->mgroups);
            int m0 = mg * c->mper;
            const int m1 = m0 + c->mper < M ? m0 + c->mper : M;
            if (m0 >= m1) continue;
            const h16 *bias = w->bias ? w->bias + nb * w->NB : NULL;
            if (nb + 1 < w->nblk && N - nb * w->NB >= 64)
                m0 = hgemm_acc16x6(x, K, w->wt + (size_t)nb * K * w->NB, w->wt + (size_t)(nb + 1) * K * w->NB, y + nb * w->NB, N, m0, m1, K, bias, k3_h16kc);
            for (int q = nb; q < nb + 2 && q < w->nblk; q++) {
                const int n0 = q * w->NB, nn = N - n0 < w->NB ? N - n0 : w->NB;
                const h16 *bt = w->wt + (size_t)q * K * w->NB;
                int ma = m0;
                if (ma == mg * c->mper) ma = hgemm_acc16(x, K, bt, w->NB, y + n0, N, ma, m1, K, nn, w->bias ? w->bias + n0 : NULL, k3_h16kc);
                if (ma < m1) hgemm_c(w->cfg, x, K, bt, w->NB, y + n0, N, ma, m1, K, nn, w->bias ? w->bias + n0 : NULL, 0, 1);
            }
            continue;
        }
        const int nb = (int)(c->mmaj ? u % w->nblk : u / c->mgroups), mg = (int)(c->mmaj ? u / w->nblk : u % c->mgroups);
        int m0 = mg * c->mper;
        const int m1 = m0 + c->mper < M ? m0 + c->mper : M;
        const int n0 = nb * w->NB, nn = N - n0 < w->NB ? N - n0 : w->NB;
        const h16 *bt = w->wt + (size_t)nb * K * w->NB;
        if (m0 >= m1) continue;
        if (K1SEL(8192) && w->cfg == 2 && !hg32_on()) {   /* (k1-opt2) opt-in fp16 accumulation */
            m0 = hgemm_acc16(x, K, bt, w->NB, y + n0, N, m0, m1, K, nn, w->bias ? w->bias + n0 : NULL, k3_h16kc);
            if (m0 < m1) hgemm_c(w->cfg, x, K, bt, w->NB, y + n0, N, m0, m1, K, nn, w->bias ? w->bias + n0 : NULL, 0, 1);
            continue;
        }
        if (c->ap) {                            /* (k1-opt2) packed A: the 7-row groups, then the rows past them in place */
            m0 = hgemm_m4_kc7p(c->ap, x, K, bt, w->NB, y + n0, N, m0, m1, K, nn, w->bias ? w->bias + n0 : NULL, 0, 1, k3_hkc);
            if (m0 < m1) hgemm_c(w->cfg, x, K, bt, w->NB, y + n0, N, m0, m1, K, nn, w->bias ? w->bias + n0 : NULL, 0, 1);
            continue;
        }
        if (w->wt32 && c->x32) {                /* (Q428) --hgemm32 2: shared fp32 activations (hlinear_run) */
            const float *bt32 = w->wt32 + (size_t)nb * K * w->NB;
            if (w->cfg == 2) hgemm_m4g(c->x32, K, bt32, w->NB, y + n0, N, m0, m1, K, nn, w->bias ? w->bias + n0 : NULL, 0, 1);
            else hgemm_m2g(c->x32, K, bt32, w->NB, y + n0, N, m0, m1, K, nn, w->bias ? w->bias + n0 : NULL, 0, 1);
            continue;
        }
        hgemm_c(w->cfg, x, K, bt, w->NB, y + n0, N, m0, m1, K, nn, w->bias ? w->bias + n0 : NULL, 0, 1);
    }
}

static void hlinear_run(mbpi_graph *g, mbpi_op *op)
{
    hlin_w *w = op->prep.wpack;
#ifndef K3_NO_IME
    if (w->hio && __riscv_vlenb() == 128) { hio_run(g, op, w->hio, w->bias); return; }
    if (w->hime) { k3_hime_gemm(w->hime, IN(0), w->K, (int)P(0), OUT(0), w->N, 1, 0); return; }
#endif
    const int a16 = K1SEL(8192) && w->cfg == 2 && !hg32_on() && K1SEL(64) && k3_hkc > 0 && w->K > k3_hkc;   /* opt-in fp16 accumulation */
    const int M = (int)P(0), nw = mbpi_pool_size(), R = a16 ? (k3_h16rows == 6 ? 6 : 12) : hg_rows(w->cfg);   /* row groups in whole blocks */
    hlin_ctx c = {g, op, M, 1, NULL};
    if (w->wt32) {                              /* (Q428) --hgemm32 2: activations to fp32 once per op */
        const size_t need = (size_t)M * w->K;
        if (hl32_n < need) { free(hl32_p); hl32_n = need; hl32_p = malloc(need * sizeof(float)); if (!hl32_p) hl32_n = 0; }
        if (hl32_p) {
            const h16 *x = IN(0);
            for (size_t i = 0; i < need;) {
                size_t vl = __riscv_vsetvl_e16m4(need - i);
                __riscv_vse32_v_f32m8(hl32_p + i, __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(x + i, vl), vl), vl);
                i += vl;
            }
            c.x32 = hl32_p;
        }
    }
    while (c.mgroups < (M + R - 1) / R && w->nblk * c.mgroups < 3 * nw) c.mgroups++;
    c.mper = ((M + c.mgroups - 1) / c.mgroups + R - 1) / R * R;
    c.mgroups = (M + c.mper - 1) / c.mper;
    const int kc7 = (R == 7 || a16) && w->cfg == 2 && !hg32_on() && K1SEL(64) && k3_hkc > 0 && w->K > k3_hkc;
    if (kc7 && !a16 && K1SEL(2048) && M <= 3 * 7 && c.mgroups > 1) { c.mgroups = 1; c.mper = M; }   /* (k1-opt2) small M: all rows per unit, tail K-blocked */
    const int hmb = (k3_hmb + 6) / 7 * 7;
    if (kc7 && K1SEL(512) && !K1SEL(8192) && w->K >= k3_hpk_kmin && M >= 2 * 7 && hmb > 0) {      /* (k1-opt2) packed A, m-major units */
        const int ng = M / 7;
        const size_t need = (size_t)ng * w->K * 8;
        if (hpk_n < need) { free(hpk_p); hpk_n = (need + 4095) & ~(size_t)4095; hpk_p = aligned_alloc(64, hpk_n * sizeof(h16)); }
        hpk_ctx pc = {IN(0), hpk_p, w->K};
        if (nw == 1 || ng < 2) hpk_range(&pc, 0, ng, 0);
        else mbpi_parallel(ng, 1, hpk_range, &pc);
        c.ap = hpk_p; c.mmaj = 1; c.mper = hmb; c.mgroups = (M + hmb - 1) / hmb;
    } else if (kc7 && K1SEL(1024) && nw > 4 && hmb > 0 && M > 2 * hmb) {         /* (k1-opt2) m-major units, both clusters */
        c.mmaj = 1; c.mper = a16 ? (2 * hmb + R - 1) / R * R : 2 * hmb; c.mgroups = (M + c.mper - 1) / c.mper;
    }
    if (kc7 && K1SEL(8192) && k3_h16rows == 6) { c.pair = 1; c.mmaj = 0; }
    const int64_t nu = (int64_t)(c.pair ? (w->nblk + 1) / 2 : w->nblk) * c.mgroups;
    if (nw == 1 || nu < 2) hlinear_range(&c, 0, nu, 0);
    else mbpi_parallel(nu, 1, hlinear_range, &c);
}

/* ---- matmul A [M, K] x B [K, N] */
typedef struct { mbpi_graph *g; mbpi_op *op; } opctx;

static void hmatmul_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int M = (int)P(0), K = (int)P(1), N = (int)P(2);
    const int m0 = (int)u0 * 16, m1 = (int)u1 * 16 < M ? (int)u1 * 16 : M;
    hgemm(IN(0), K, IN(1), N, OUT(0), N, m0, m1, K, N, NULL, 0, 1);
}


/* ---- matmul with a constant B of <= 2 nonzeros per column (k3_kernopt8, --hsmm; the bilinear interpolations of DA-V2's
 * DPT head run as A x B with B [K, N] holding the two tap weights of each output column: 8960 x 216 x 378 in 7.0 ms on
 * 8 X100). hgemm's accumulator per element is acc = +0, then acc = acc + a_k b_k (vfwmacc: exact binary16 product, one
 * fp32 rounding) for k = 0 .. K-1. A zero b_k leaves acc unchanged (acc is never -0: it starts at +0 and an exact-zero
 * sum rounds to +0 in RNE), so the same vfwmacc sequence over the nonzero taps in k order gives the same fp32 acc and
 * the same binary16 output. Not identical only when a skipped a_k is inf / NaN (the dense product 0 x inf is NaN). */
int k3_hsmm = -1;   /* --hsmm 0 off, 1 indexed loads, 2 window load + register gathers (-1 auto: 2 where every column chunk fits the window, else 1) */
typedef struct { int K, N, nch; uint16_t *o0, *o1; h16 *w0, *w1; int *cn0, *cvl, *ckb; uint16_t *l0, *l1; } hsmm_w;
static hsmm_w *hsmm_prepare(mbpi_graph *g, mbpi_op *op)
{
    if (k3_hsmm == 0 || g->t[op->in[1]].kind != TK_CONST) return NULL;
    const int K = (int)P(1), N = (int)P(2);
    if ((int64_t)K * 2 > 65535) return NULL;
    const h16 *B = g->t[op->in[1]].data;
    hsmm_w *w = calloc(1, sizeof(hsmm_w));
    w->K = K; w->N = N;
    w->o0 = xalloc(sizeof(uint16_t) * N); w->o1 = xalloc(sizeof(uint16_t) * N);
    w->w0 = xalloc(sizeof(h16) * N); w->w1 = xalloc(sizeof(h16) * N);
    for (int n = 0; n < N; n++) {
        int t = 0;
        for (int k = 0; k < K; k++) {
            const h16 b = B[(size_t)k * N + n];
            if ((float)b == 0.0f) continue;
            if (t == 2) { free(w->o0); free(w->o1); free(w->w0); free(w->w1); free(w); return NULL; }
            if (t == 0) { w->o0[n] = (uint16_t)(2 * k); w->w0[n] = b; } else { w->o1[n] = (uint16_t)(2 * k); w->w1[n] = b; }
            t++;
        }
        if (t < 2) { w->o1[n] = w->o0[n]; w->w1[n] = (h16)0; }   /* +0 tap: acc + (+-0) = acc */
        if (t < 1) w->w0[n] = (h16)0;
    }
    /* --hsmm 2: column chunks whose taps lie in a window of <= VLMAX(e16 m2) consecutive A elements (one load + register
     * gathers with window-local indices) */
    const int vm = (int)__riscv_vsetvlmax_e16m2();
    w->cn0 = xalloc(sizeof(int) * (N + 1)); w->cvl = xalloc(sizeof(int) * (N + 1)); w->ckb = xalloc(sizeof(int) * (N + 1));
    w->l0 = xalloc(sizeof(uint16_t) * N); w->l1 = xalloc(sizeof(uint16_t) * N);
    for (int n0 = 0; n0 < N;) {
        int lo = w->o0[n0] / 2, hi = lo, n = n0;
        while (n < N && n - n0 < vm) {
            const int a0 = w->o0[n] / 2, a1 = w->o1[n] / 2, l2 = a0 < lo ? a0 : lo, h2 = a1 > hi ? a1 : hi;
            if (h2 - l2 >= vm || (a1 < a0 ? a1 : a0) < l2) break;
            lo = l2; hi = h2 > a0 ? h2 : a0; n++;
        }
        if (n == n0) { w->nch = -1; break; }               /* a column alone spans more than the window */
        for (int j = n0; j < n; j++) { w->l0[j] = (uint16_t)(w->o0[j] / 2 - lo); w->l1[j] = (uint16_t)(w->o1[j] / 2 - lo); }
        w->cn0[w->nch] = n0; w->cvl[w->nch] = n - n0; w->ckb[w->nch] = lo; w->nch++;
        n0 = n;
    }
    if (getenv("K3_HSMM_DBG")) {
        int mx = 0; for (int ch = 0; ch < w->nch; ch++) if (w->cvl[ch] > mx) mx = w->cvl[ch];
        fprintf(stderr, "HSMM M=%d K=%d N=%d nch=%d maxvl=%d taps n0 %d,%d n1 %d,%d nlast %d,%d\n", (int)P(0), K, N, w->nch, mx,
                w->o0[0] / 2, w->o1[0] / 2, w->o0[1] / 2, w->o1[1] / 2, w->o0[N - 1] / 2, w->o1[N - 1] / 2);
    }
    return w;
}
static void hsmm_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const hsmm_w *w = op->prep.wpack;
    const int M = (int)P(0), K = w->K, N = w->N;
    const h16 *A = IN(0);
    h16 *C = OUT(0);
    const int m0 = (int)u0 * 16, m1 = (int)u1 * 16 < M ? (int)u1 * 16 : M;
    if (k3_hsmm != 1 && w->nch > 0) {           /* auto (board kernopt8 hs4: 397 1.52-2.06 -> 1.29-1.33 ms) */
        for (int ch = 0; ch < w->nch; ch++) {
            const int n0 = w->cn0[ch], kb = w->ckb[ch];
            const size_t vl = (size_t)w->cvl[ch], wl = __riscv_vsetvl_e16m2(K - kb);
            const vuint16m2_t i0 = __riscv_vle16_v_u16m2(w->l0 + n0, vl), i1 = __riscv_vle16_v_u16m2(w->l1 + n0, vl);
            const vfloat16m2_t b0 = __riscv_vle16_v_f16m2(w->w0 + n0, vl), b1 = __riscv_vle16_v_f16m2(w->w1 + n0, vl);
            const vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            for (int m = m0; m < m1; m++) {
                const vfloat16m2_t win = __riscv_vle16_v_f16m2(A + (size_t)m * K + kb, wl);
                vfloat32m4_t acc = __riscv_vfwmacc_vv_f32m4(z, __riscv_vrgatherei16_vv_f16m2(win, i0, vl), b0, vl);
                acc = __riscv_vfwmacc_vv_f32m4(acc, __riscv_vrgatherei16_vv_f16m2(win, i1, vl), b1, vl);
                __riscv_vse16_v_f16m2(C + (size_t)m * N + n0, __riscv_vfncvt_f_f_w_f16m2(acc, vl), vl);
            }
        }
        return;
    }
    for (int n0 = 0; n0 < N;) {
        const size_t vl = __riscv_vsetvl_e32m4(N - n0);
        const vuint16m2_t i0 = __riscv_vle16_v_u16m2(w->o0 + n0, vl), i1 = __riscv_vle16_v_u16m2(w->o1 + n0, vl);
        const vfloat16m2_t b0 = __riscv_vle16_v_f16m2(w->w0 + n0, vl), b1 = __riscv_vle16_v_f16m2(w->w1 + n0, vl);
        const vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        for (int m = m0; m < m1; m++) {
            const h16 *a = A + (size_t)m * K;
            vfloat32m4_t acc = __riscv_vfwmacc_vv_f32m4(z, __riscv_vluxei16_v_f16m2(a, i0, vl), b0, vl);
            acc = __riscv_vfwmacc_vv_f32m4(acc, __riscv_vluxei16_v_f16m2(a, i1, vl), b1, vl);
            __riscv_vse16_v_f16m2(C + (size_t)m * N + n0, __riscv_vfncvt_f_f_w_f16m2(acc, vl), vl);
        }
        n0 += (int)vl;
    }
}


/* ---- --bil (k3_kernopt9): DA-V2's DPT upsampling chain, run as one NHWC separable bilinear. The graph does
 *   S1 strided_copy X [H W][C] -> [C][H W], S2 [C][H][W] -> [C][W][H], M1 matmul [C W][H] x B1 [H][H'] (hsmm),
 *   S3 [C][W][H'] -> [C][H'][W], M2 matmul [C H'][W] x B2 [W][W'] (hsmm), S4 [C][H' W'] -> [H' W'][C].
 * Per element M1 / M2 are hsmm's acc = +0, acc += a_k0 b_k0, acc += a_k1 b_k1 (vfwmacc, exact binary16 products, one
 * fp32 rounding each), one RNE narrowing to binary16; the transposes only move elements. The fused op computes, per
 * output row h': T[w][c] = M1's value for (c, w, h') (taps h0 h1 of column h'), stored as binary16 in an L1 row, then
 * Y[h'][w'][c] = M2's value for (c, h', w') from T (taps w0 w1 of column w'): the same two vfwmaccs from +0 and the same
 * narrowing per element, channel-contiguous vectors, no transposes: byte-identical (hsmm's caveat: a skipped tap on an
 * inf / NaN activation). Planned after preparation (S1 .. M2 get impl 2, S4 runs the fused kernel), not under --check
 * (its per-op reference reruns read the skipped intermediates). */
int k3_bil = -1;          /* --bil 0/1 (-1 auto: on) */
extern int k3_check_on;
#define BIL_MARK (-7178)
typedef struct { int H, W, C, H2, W2, xt; const hsmm_w *wh, *ww; } bil_d;
static void bil_rows(const bil_d *b, const h16 *X, h16 *Y, int r0, int r1)
{
    const int W = b->W, C = b->C, W2 = b->W2, WC = W * C;
    h16 *T = scratch(7, sizeof(h16) * (size_t)WC + 64);
    for (int h2 = r0; h2 < r1; h2++) {
        const int h0 = b->wh->o0[h2] / 2, h1 = b->wh->o1[h2] / 2;
        const h16 a0 = b->wh->w0[h2], a1 = b->wh->w1[h2];
        const h16 *x0 = X + (size_t)h0 * WC, *x1 = X + (size_t)h1 * WC;
        for (int e = 0; e < WC;) {
            const size_t vl = __riscv_vsetvl_e16m4(WC - e);
            vfloat32m8_t acc = __riscv_vfwmacc_vf_f32m8(__riscv_vfmv_v_f_f32m8(0.0f, vl), a0, __riscv_vle16_v_f16m4(x0 + e, vl), vl);
            acc = __riscv_vfwmacc_vf_f32m8(acc, a1, __riscv_vle16_v_f16m4(x1 + e, vl), vl);
            __riscv_vse16_v_f16m4(T + e, __riscv_vfncvt_f_f_w_f16m4(acc, vl), vl);
            e += (int)vl;
        }
        h16 *y = Y + (size_t)h2 * W2 * C;
        for (int w2 = 0; w2 < W2; w2++) {
            const h16 *t0 = T + (size_t)(b->ww->o0[w2] / 2) * C, *t1 = T + (size_t)(b->ww->o1[w2] / 2) * C;
            const h16 c0 = b->ww->w0[w2], c1 = b->ww->w1[w2];
            for (int e = 0; e < C;) {
                const size_t vl = __riscv_vsetvl_e16m4(C - e);
                vfloat32m8_t acc = __riscv_vfwmacc_vf_f32m8(__riscv_vfmv_v_f_f32m8(0.0f, vl), c0, __riscv_vle16_v_f16m4(t0 + e, vl), vl);
                acc = __riscv_vfwmacc_vf_f32m8(acc, c1, __riscv_vle16_v_f16m4(t1 + e, vl), vl);
                __riscv_vse16_v_f16m4(y + (size_t)w2 * C + e, __riscv_vfncvt_f_f_w_f16m4(acc, vl), vl);
                e += (int)vl;
            }
        }
    }
}
static void bil_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const bil_d *b = op->prep.wpack;
    bil_rows(b, mbpi_ptr(g, b->xt), OUT(0), (int)u0, (int)u1);
}
static int sc_is(const mbpi_op *o, int64_t d3, int64_t d4, int64_t d5, int64_t s3, int64_t s4, int64_t s5)
{
    const int64_t *p = o->ip;
    return o->kind == K_STRIDED_COPY && o->impl == 5 && p[0] == 0 && p[1] == 1 && p[2] == 1 && p[3] == 1 && p[4] == d3 &&
           p[5] == d4 && p[6] == d5 && p[7] == 0 && p[8] == 0 && p[9] == 0 && p[10] == s3 && p[11] == s4 && p[12] == s5 &&
           p[13] == 0 && p[14] == 0 && p[15] == 0;
}
static int alias_base(mbpi_graph *g, int t)        /* a whole-tensor view (offset 0, same size) -> its base */
{
    while (g->t[t].kind == TK_ALIAS && g->t[t].b == 0 && g->t[g->t[t].a].nelem == g->t[t].nelem) t = (int)g->t[t].a;
    return t;
}
static int producer(mbpi_graph *g, int t, int before)
{
    t = alias_base(g, t);
    for (int i = before - 1; i >= 0; i--)
        for (int j = 0; j < g->ops[i].nout; j++) if (g->ops[i].out[j] == t) return i;
    return -1;
}
static int sole_reader(mbpi_graph *g, int t, int r)    /* t (or a view of it) read by op r only, not a graph output */
{
    for (int x = 0; x < g->n_tensors; x++) {
        if (alias_base(g, x) != t) continue;
        if (x != t && (g->t[x].kind != TK_ALIAS || g->t[x].b != 0)) return 0;
        for (int j = 0; j < g->n_out; j++) if (g->outputs[j] == x) return 0;
        for (int i = 0; i < g->n_ops; i++) {
            if (i == r) continue;
            for (int j = 0; j < g->ops[i].nin; j++) if (g->ops[i].in[j] == x) return 0;
        }
    }
    for (int x = 0; x < g->n_tensors; x++)            /* partial views of t: not handled */
        if (g->t[x].kind == TK_ALIAS && g->t[x].a == t && alias_base(g, x) != t) return 0;
    return 1;
}
int k3_bil_plan(mbpi_graph *g)
{
    if (!k3_bil || k3_check_on) return 0;
    int n = 0;
    for (int i4 = 0; i4 < g->n_ops; i4++) {
        mbpi_op *s4 = &g->ops[i4];
        int64_t Pn, C;
        const int64_t *q = s4->ip;
        if (s4->kind == K_STRIDED_COPY && s4->impl == 5) {
            Pn = q[5]; C = q[6];
            if (!sc_is(s4, 1, Pn, C, 0, 1, Pn)) continue;
        } else if (s4->kind == K_IM2COL && s4->impl == 5 && q[13] == 0 && q[1] == q[3] && q[2] == q[4] && q[5] == 1 && q[6] == 1 &&
                   q[7] == 1 && q[8] == 1 && q[9] == 0 && q[10] == 0 && q[11] == 1 && q[12] == 1) {
            C = q[0]; Pn = q[1] * q[2];         /* 1 x 1 im2col of an NCHW tensor: rows [H' W'][C], the transpose S4 does */
        } else continue;
        const int im2 = producer(g, s4->in[0], i4);
        if (im2 < 0) continue;
        mbpi_op *m2 = &g->ops[im2];
        if (m2->kind != K_MATMUL || m2->impl != 5 || !m2->prep.wpack || m2->ip[0] % C) continue;
        const int64_t H2 = m2->ip[0] / C, W = m2->ip[1], W2 = m2->ip[2];
        if (H2 * W2 != Pn) continue;
        const int is3 = producer(g, m2->in[0], im2);
        if (is3 < 0 || !sc_is(&g->ops[is3], C, H2, W, W * H2, 1, H2)) continue;
        const int im1 = producer(g, g->ops[is3].in[0], is3);
        if (im1 < 0) continue;
        mbpi_op *m1 = &g->ops[im1];
        if (m1->kind != K_MATMUL || m1->impl != 5 || !m1->prep.wpack || m1->ip[0] != C * W || m1->ip[2] != H2) continue;
        const int64_t H = m1->ip[1];
        const int is2 = producer(g, m1->in[0], im1);
        if (is2 < 0 || !sc_is(&g->ops[is2], C, W, H, H * W, 1, W)) continue;
        const int is1 = producer(g, g->ops[is2].in[0], is2);
        if (is1 < 0 || !sc_is(&g->ops[is1], 1, C, H * W, 0, 1, C)) continue;
        const int ts[5] = {alias_base(g, g->ops[is1].out[0]), alias_base(g, g->ops[is2].out[0]), alias_base(g, m1->out[0]),
                           alias_base(g, g->ops[is3].out[0]), alias_base(g, m2->out[0])};
        const int rd[5] = {is2, im1, is3, im2, i4};
        int ok = 1;
        for (int k = 0; k < 5 && ok; k++) ok = sole_reader(g, ts[k], rd[k]);
        if (!ok) continue;
        const hsmm_w *wh = m1->prep.wpack, *ww = m2->prep.wpack;
        if (wh->K != H || wh->N != H2 || ww->K != W || ww->N != W2) continue;
        bil_d *b = calloc(1, sizeof(bil_d));
        b->H = (int)H; b->W = (int)W; b->C = (int)C; b->H2 = (int)H2; b->W2 = (int)W2; b->xt = g->ops[is1].in[0]; b->wh = wh; b->ww = ww;
        if (getenv("K3_BIL_DBG")) fprintf(stderr, "BIL ops %d %d %d %d %d %d: H %d W %d C %d -> %d x %d\n", is1, is2, im1, is3, im2, i4, b->H, b->W, b->C, b->H2, b->W2);
        g->ops[is1].impl = 2; g->ops[is2].impl = 2; m1->impl = 2; g->ops[is3].impl = 2; m2->impl = 2;
        s4->prep.wpack = b; s4->prep.kpad = BIL_MARK;
        n++;
    }
    return n;
}
/* bench --kind bil (k3_kernopt9; pure vector, runs on Spike): bil_rows against a scalar model of the unfused chain
 * (transposes by index, the two fp32 fmas from +0 per element with the same taps, binary16 rounding of M1 / M2) on a
 * random 2-tap align-corners-like geometry: mismatching output elements */
long k3_bil_test(int H, int W, int C, int H2, int W2, unsigned seed)
{
    hsmm_w wh = {0}, ww = {0};
    wh.K = H; wh.N = H2; ww.K = W; ww.N = W2;
    wh.o0 = calloc(H2, 2); wh.o1 = calloc(H2, 2); wh.w0 = calloc(H2, 2); wh.w1 = calloc(H2, 2);
    ww.o0 = calloc(W2, 2); ww.o1 = calloc(W2, 2); ww.w0 = calloc(W2, 2); ww.w1 = calloc(W2, 2);
    for (int n = 0; n < H2; n++) { const float f = (float)n * (H - 1) / (H2 - 1); const int k0 = (int)f, k1 = k0 + 1 < H ? k0 + 1 : k0;
        wh.o0[n] = (uint16_t)(2 * k0); wh.o1[n] = (uint16_t)(2 * k1); wh.w0[n] = (h16)(1.0f - (f - k0)); wh.w1[n] = (h16)(k1 == k0 ? 0.0f : f - k0); }
    for (int n = 0; n < W2; n++) { const float f = (float)n * (W - 1) / (W2 - 1); const int k0 = (int)f, k1 = k0 + 1 < W ? k0 + 1 : k0;
        ww.o0[n] = (uint16_t)(2 * k0); ww.o1[n] = (uint16_t)(2 * k1); ww.w0[n] = (h16)(1.0f - (f - k0)); ww.w1[n] = (h16)(k1 == k0 ? 0.0f : f - k0); }
    bil_d b = {H, W, C, H2, W2, 0, &wh, &ww};
    h16 *X = calloc((size_t)H * W * C, 2), *Y = calloc((size_t)H2 * W2 * C, 2), *T = calloc((size_t)C * W * H2, 2);
    for (size_t i = 0; i < (size_t)H * W * C; i++) { seed = seed * 1103515245u + 12345u; X[i] = (h16)(((int)(seed >> 9 & 0xffff) - 32768) / 1024.0f); }
    bil_rows(&b, X, Y, 0, H2);
    long bad = 0;
    for (int c = 0; c < C; c++)                       /* M1 on [C][W][H] (= X transposed): T[c][w][h2] */
        for (int w = 0; w < W; w++)
            for (int h2 = 0; h2 < H2; h2++) {
                float acc = fmaf((float)X[((size_t)(wh.o0[h2] / 2) * W + w) * C + c], (float)wh.w0[h2], 0.0f);
                acc = fmaf((float)X[((size_t)(wh.o1[h2] / 2) * W + w) * C + c], (float)wh.w1[h2], acc);
                T[((size_t)c * W + w) * H2 + h2] = (h16)acc;
            }
    for (int c = 0; c < C; c++)                       /* M2 on [C][H2][W]: out[c][h2][w2], compared in NHWC */
        for (int h2 = 0; h2 < H2; h2++)
            for (int w2 = 0; w2 < W2; w2++) {
                float acc = fmaf((float)T[((size_t)c * W + ww.o0[w2] / 2) * H2 + h2], (float)ww.w0[w2], 0.0f);
                acc = fmaf((float)T[((size_t)c * W + ww.o1[w2] / 2) * H2 + h2], (float)ww.w1[w2], acc);
                const h16 r = (h16)acc, y = Y[((size_t)h2 * W2 + w2) * C + c];
                bad += memcmp(&r, &y, 2) != 0;
            }
    free(X); free(Y); free(T);
    return bad;
}

/* ---- bmm_strided: unit k-stride A, unit n-stride C, B with unit n- or k-stride (the latter transposed) */
typedef struct { mbpi_graph *g; mbpi_op *op; int mper, mgroups; h16 *bt; } hbmm_ctx;

static void hbmm_tr_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    hbmm_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t *p = op->ip;
    const int64_t B1 = p[1], K = p[3], N = p[4];
    const h16 *b = IN(1);
    for (int64_t u = u0; u < u1; u++) {
        const int64_t x = u / B1, yy = u % B1;
        const h16 *Bm = b + p[10] + x * p[11] + yy * p[12];
        h16 *d = c->bt + u * K * N;
        for (int64_t n = 0; n < N; n++) {
            const h16 *src = Bm + n * p[14];
            for (int64_t k = 0; k < K; k++) d[k * N + n] = src[k];
        }
    }
}

static void hbmm_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    hbmm_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t *p = op->ip;
    const int64_t B1 = p[1], M = p[2], K = p[3], N = p[4];
    const h16 *a = IN(0), *b = IN(1);
    h16 *cc = OUT(0);
    for (int64_t u = u0; u < u1; u++) {
        const int64_t bt = u / c->mgroups, mg = u % c->mgroups;
        const int64_t x = bt / B1, yy = bt % B1;
        const h16 *A = a + p[5] + x * p[6] + yy * p[7];
        h16 *C = cc + p[15] + x * p[16] + yy * p[17];
        const int m0 = (int)(mg * c->mper), m1 = (int)(m0 + c->mper < M ? m0 + c->mper : M);
        if (c->bt) hgemm(A, p[8], c->bt + bt * K * N, N, C, p[18], m0, m1, (int)K, (int)N, NULL, 0, 1);
        else hgemm(A, p[8], b + p[10] + x * p[11] + yy * p[12], p[13], C, p[18], m0, m1, (int)K, (int)N, NULL, 0, 1);
    }
}

/* (k1-rung-audit) --bmmc 0/1 (default 1): bmm_strided with a non-unit output column stride (Lite-Mono's XCA attn @ v
 * writes C transposed): the same kernel into a dense [B][M][N] scratch, then a scatter into the strided output. Same
 * arithmetic per element: byte-identical (the op covers every output element, p[20] = B M N). */
int k3_bmmc = 1;
static void hbmm_run_dense(mbpi_graph *g, mbpi_op *op);
static int hbmm_ok(mbpi_op *op)
{
    const int64_t *p = op->ip;
    return p[9] == 1 && (p[19] == 1 || k3_bmmc) && (p[14] == 1 || p[13] == 1) && p[0] * p[1] * p[2] * p[4] == p[20];
}

static void hbmm_run(mbpi_graph *g, mbpi_op *op)
{
    const int64_t *q = op->ip;
    if (q[19] != 1) {
        const int64_t B0 = q[0], B1 = q[1], M = q[2], N = q[4];
        mbpi_op o2 = *op;
        o2.ip[15] = 0; o2.ip[16] = B1 * M * N; o2.ip[17] = M * N; o2.ip[18] = N; o2.ip[19] = 1;
        mbpi_tensor *t = &g->t[op->out[0]];
        h16 *dst = t->data;
        h16 *tmp = shared_scratch(3, sizeof(h16) * (size_t)(B0 * B1 * M * N) + 64);
        t->data = tmp;
        hbmm_run_dense(g, &o2);
        t->data = dst;
        const int64_t co = q[15], cs0 = q[16], cs1 = q[17], csm = q[18], csn = q[19];
        for (int64_t x = 0; x < B0; x++)
            for (int64_t y = 0; y < B1; y++)
                for (int64_t m = 0; m < M; m++) {
                    const h16 *src = tmp + ((x * B1 + y) * M + m) * N;
                    h16 *d = dst + co + x * cs0 + y * cs1 + m * csm;
                    for (int64_t n = 0; n < N;) {
                        size_t vl = __riscv_vsetvl_e16m4(N - n);
                        __riscv_vsse16_v_f16m4(d + n * csn, csn * 2, __riscv_vle16_v_f16m4(src + n, vl), vl);
                        n += (int64_t)vl;
                    }
                }
        return;
    }
    hbmm_run_dense(g, op);
}
static void hbmm_run_dense(mbpi_graph *g, mbpi_op *op)
{
#ifndef K3_NO_IME
    if ((k3_hio & 2) && __riscv_vlenb() == 128) { hiob_run(g, op); return; }   /* consolidated: idle-opt --hio */
#endif
    const int64_t *p = op->ip;
    const int64_t nb = p[0] * p[1], M = p[2], K = p[3], N = p[4];
    const int nw = mbpi_pool_size(), R = hg_rows(cfg_m(M));
    hbmm_ctx c = {g, op, (int)M, 1, NULL};
    if (p[14] != 1) {
        c.bt = shared_scratch(2, sizeof(h16) * (size_t)(nb * K * N));
        par(nb, nb * K * N, hbmm_tr_range, &c);
    }
    const int64_t work = nb * M * N * K;
    if (nw > 1 && work >= 4 * k3_par_min)
        while (c.mgroups < (M + R - 1) / R && nb * c.mgroups < 3 * nw) c.mgroups++;
    c.mper = (int)(((M + c.mgroups - 1) / c.mgroups + R - 1) / R * R);
    c.mgroups = (int)((M + c.mper - 1) / c.mper);
    if (nw == 1 || work < 4 * k3_par_min) hbmm_range(&c, 0, nb * c.mgroups, 0);
    else mbpi_parallel(nb * c.mgroups, 1, hbmm_range, &c);
}

/* ---- conv2d (N = 1): im2col chunk [CR][KK] (fp16, exact) -> GEMM with W^T [KK][OC] -> fp32 tile -> NCHW */
typedef struct hcd_w_s { h16 *wq; } hcd_w;
typedef struct { h16 *wt; int KK; void *direct; k3_hime_w *hime; struct k3_hime_conv_d *hc; } hconv_w;
#define CR 32

static int hcd_ok(const mbpi_op *op);
static int hconv_prepare(mbpi_op *op)
{
    if (P(0) != 1 || !(P(K3_IP_WF16) & 1) || (op->wp[1] && !((P(K3_IP_WF16) >> 1) & 1))) return 0;
    const int IC = (int)P(1), OC = (int)P(4), KH = (int)P(7), KW = (int)P(8);
    hconv_w *w = calloc(1, sizeof(hconv_w));
    w->KK = IC * KH * KW;
#ifndef K3_NO_IME
    if (k3_hime && k3_hime_conv && __riscv_vlenb() == 128 && P(9) == 1 && P(10) == 1 && P(13) == 1 && P(14) == 1 && P(15) <= 1 &&
        IC % 8 == 0 && OC >= 8) {   /* (k3_a100ime) stride-1 conv: direct IME GEMM from the padded input (kern_hime.c) */
        w->hc = k3_hime_conv_prep(op->wp[0], op->wp[1], IC, OC, KH, KW);
        op->prep.wpack = w;
        op->hime = 1;
        return 1;
    }
    if (k3_hime && __riscv_vlenb() == 128 && w->KK >= 8) {   /* (k3_a100ime) W [OC][KK] in the IME tile layout */
        w->hime = k3_hime_pack(op->wp[0], w->KK, 1, OC, w->KK, op->wp[1]);
        op->prep.wpack = w;
        op->hime = 1;
        return 1;
    }
#endif
    w->wt = xalloc(sizeof(h16) * (size_t)w->KK * OC);
    const h16 *src = op->wp[0];
    for (int oc = 0; oc < OC; oc++)
        for (int k = 0; k < w->KK; k++) w->wt[(size_t)k * OC + oc] = src[(size_t)oc * w->KK + k];
    if (hcd_ok(op)) {                       /* k1-envelope: direct stride-1 path, weights [OC/4][KK][4] */
        hcd_w *d = calloc(1, sizeof(hcd_w));
        d->wq = xalloc(sizeof(h16) * (size_t)w->KK * OC);
        const int OC4 = OC / 4 * 4;
        for (int oc = 0; oc < OC; oc++)
            for (int k = 0; k < w->KK; k++) {
                if (oc < OC4) d->wq[((size_t)(oc / 4) * w->KK + k) * 4 + oc % 4] = src[(size_t)oc * w->KK + k];
                else d->wq[(size_t)OC4 * w->KK + (size_t)(oc - OC4) * w->KK + k] = src[(size_t)oc * w->KK + k];
            }
        w->direct = d;
    }
    op->prep.wpack = w;
    return 1;
}

/* units: (pixel chunk of CR, output-channel block of OCb): late layers (10 x 10 pixels) have few pixel chunks,
 * so the output channels are split too (each unit re-does its chunk's im2col, which is ~1/OCb of its GEMM) */
typedef struct { mbpi_graph *g; mbpi_op *op; int noc, ocb; } hconv_ctx;

static void hconv_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    hconv_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    hconv_w *w = op->prep.wpack;
    const int IC = (int)P(1), IH = (int)P(2), IW = (int)P(3), OC = (int)P(4), OW = (int)P(6), KH = (int)P(7),
              KW = (int)P(8), SH = (int)P(9), SW = (int)P(10), PH = (int)P(11), PW = (int)P(12), DH = (int)P(13),
              DW = (int)P(14);
    const int OHW = (int)(P(5) * P(6)), KK = w->KK;
    const h16 *x = IN(0), *bias = op->wp[1];
    h16 *y = OUT(0);
    h16 *col = scratch(1, sizeof(h16) * (size_t)CR * KK);
    float *tmp = scratch(2, sizeof(float) * (size_t)CR * c->ocb);
    int last = -1;
    for (int64_t u = u0; u < u1; u++) {
        const int pc = (int)(u / c->noc), q = (int)(u % c->noc);
        const int r0 = pc * CR, r1 = r0 + CR < OHW ? r0 + CR : OHW, nr = r1 - r0;
        const int oc0 = q * c->ocb, oc1 = oc0 + c->ocb < OC ? oc0 + c->ocb : OC, noc = oc1 - oc0;
        if (pc != last) {
            for (int r = r0; r < r1; r++) {
                const int oh = r / OW, ow = r % OW;
                h16 *d = col + (size_t)(r - r0) * KK;
                for (int ic = 0; ic < IC; ic++)
                    for (int kh = 0; kh < KH; kh++) {
                        const int ih = oh * SH - PH + kh * DH;
                        const h16 *xr = x + ((size_t)ic * IH + ih) * IW;
                        if (ih < 0 || ih >= IH) {
                            for (int kw = 0; kw < KW; kw++) *d++ = (h16)0;
                            continue;
                        }
                        for (int kw = 0; kw < KW; kw++) {
                            const int iw = ow * SW - PW + kw * DW;
                            *d++ = (iw >= 0 && iw < IW) ? xr[iw] : (h16)0;
                        }
                    }
            }
            last = pc;
        }
#ifndef K3_NO_IME
        if (w->hime) {                                  /* (k3_a100ime) bias in the packed weights' epilogue */
            k3_hime_w *v = scratch(3, k3_hime_wsize());
            k3_hime_view(v, w->hime, oc0, noc);
            k3_hime_gemm_st(v, col, KK, nr, tmp, noc, 0, 0);
        } else
#endif
        hgemm(col, KK, w->wt + oc0, OC, tmp, noc, 0, nr, KK, noc, bias ? bias + oc0 : NULL, 0, 0);
        for (int oc = 0; oc < noc; oc++) {
            h16 *yo = y + (size_t)(oc0 + oc) * OHW + r0;
            const float *t = tmp + oc;
            for (int r = 0; r < nr; r++) yo[r] = (h16)t[(size_t)r * noc];
        }
    }
}

/* ---- (k1-envelope) direct fp16 conv for stride 1, dilation 1 (the DA-V2 DPT head: 3x3 / 1x1 at up to 252 x 448), K1 only.
 * The im2col path copies KK scalars per pixel and runs a GEMM 32 pixels x OC (OC = 32 / 64: short vectors), then
 * transposes the fp32 tile with scalar stores. Here the vectors run along the output row (OW contiguous in NCHW): for
 * an output row and 4 output channels, acc[r][ow..] = sum over (ic, kh, kw) in the im2col k order of
 * w[oc+r][ic][kh][kw] * xp[ic][oh+kh][ow+kw] (vfwmacc, one fp32 rounding each, from +0), then + fp32(bias), one fp16
 * rounding: the GEMM's sequence per output, so the bytes are the same. xp = the input zero-padded by (PH, PW) (the
 * im2col's zeros: a zero product leaves a nonzero acc unchanged and +0 + -0 = +0). Weights repacked [OC/4][KK][4]. */
static int hcd_ok(const mbpi_op *op)
{
    return K1SEL(16) && P(9) == 1 && P(10) == 1 && P(13) == 1 && P(14) == 1 && P(6) >= 16;
}
typedef struct { mbpi_graph *g; mbpi_op *op; const h16 *wq, *xp; int IHP, IWP, nocb; } hcd_ctx;
static void hcd_pad(void *vc, int64_t r0, int64_t r1, int wid)
{
    /* row-interleaved padded copy xp[ihp][ic][iwp]: the KH input rows of all channels of one output row sit within
     * KH x IC x IWP x 2 bytes (fewer pages per output row than the planar copy: board bench b03, 1.3-1.9x on 4 harts) */
    (void)wid;
    hcd_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int IC = (int)P(1), IH = (int)P(2), IW = (int)P(3), PH = (int)P(11), PW = (int)P(12);
    const h16 *x = IN(0);
    h16 *xp = (h16 *)c->xp;
    for (int64_t r = r0; r < r1; r++) {           /* r = padded input row */
        const int ih = (int)r - PH;
        for (int ic = 0; ic < IC; ic++) {
            h16 *d = xp + ((size_t)r * IC + ic) * c->IWP;
            if (ih < 0 || ih >= IH) { memset(d, 0, sizeof(h16) * c->IWP); continue; }
            for (int j = 0; j < PW; j++) d[j] = (h16)0;
            memcpy(d + PW, x + ((size_t)ic * IH + ih) * IW, sizeof(h16) * IW);
            for (int j = PW + IW; j < c->IWP; j++) d[j] = (h16)0;
        }
    }
}
static void hcd_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    hcd_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int IC = (int)P(1), OC = (int)P(4), OH = (int)P(5), OW = (int)P(6), KH = (int)P(7), KW = (int)P(8);
    const int KK = IC * KH * KW, IWP = c->IWP, OC4 = OC / 4 * 4;
    const size_t rs = (size_t)IC * IWP;                    /* one padded input row of all channels */
    const h16 *bias = op->wp[1];
    h16 *y = OUT(0);
    for (int64_t u = u0; u < u1; u++) {
        const int oh = (int)(u / c->nocb), ob = (int)(u % c->nocb);
        const int oc0 = ob * 16, oc1 = oc0 + 16 < OC ? oc0 + 16 : OC;
        const h16 *xo = c->xp + (size_t)oh * rs;
        int oc = oc0;
        if (K1SEL(256)) {   /* --k1sel 256: output-column chunk outer, the 4-channel groups inner (the chunk's input rows reused
                             * from L1 by every group; per output the same FMA sequence) */
            const int ocx = oc1 < OC4 ? oc1 : OC4;
            for (int ow = 0; ow < OW;) {
                const size_t vl = __riscv_vsetvl_e32m4(OW - ow);
                for (int og = oc; og + 4 <= ocx; og += 4) {
                    const h16 *w = c->wq + (size_t)(og / 4) * KK * 4;
                    vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), a1 = a0, a2 = a0, a3 = a0;
                    for (int ic = 0; ic < IC; ic++)
                        for (int kh = 0; kh < KH; kh++) {
                            const h16 *xr = xo + kh * rs + (size_t)ic * IWP + ow;
                            for (int kw = 0; kw < KW; kw++, w += 4) {
                                vfloat16m2_t v = __riscv_vle16_v_f16m2(xr + kw, vl);
                                a0 = __riscv_vfwmacc_vf_f32m4(a0, w[0], v, vl);
                                a1 = __riscv_vfwmacc_vf_f32m4(a1, w[1], v, vl);
                                a2 = __riscv_vfwmacc_vf_f32m4(a2, w[2], v, vl);
                                a3 = __riscv_vfwmacc_vf_f32m4(a3, w[3], v, vl);
                            }
                        }
                    if (bias) {
                        a0 = __riscv_vfadd_vf_f32m4(a0, (float)bias[og + 0], vl); a1 = __riscv_vfadd_vf_f32m4(a1, (float)bias[og + 1], vl);
                        a2 = __riscv_vfadd_vf_f32m4(a2, (float)bias[og + 2], vl); a3 = __riscv_vfadd_vf_f32m4(a3, (float)bias[og + 3], vl);
                    }
                    h16 *yo = y + (size_t)og * OH * OW + (size_t)oh * OW + ow;
                    __riscv_vse16_v_f16m2(yo, __riscv_vfncvt_f_f_w_f16m2(a0, vl), vl);
                    __riscv_vse16_v_f16m2(yo + (size_t)OH * OW, __riscv_vfncvt_f_f_w_f16m2(a1, vl), vl);
                    __riscv_vse16_v_f16m2(yo + (size_t)2 * OH * OW, __riscv_vfncvt_f_f_w_f16m2(a2, vl), vl);
                    __riscv_vse16_v_f16m2(yo + (size_t)3 * OH * OW, __riscv_vfncvt_f_f_w_f16m2(a3, vl), vl);
                }
                ow += (int)vl;
            }
            while (oc + 4 <= ocx) oc += 4;
        }
        for (; oc + 4 <= oc1 && oc < OC4; oc += 4) {
            const h16 *wq = c->wq + (size_t)(oc / 4) * KK * 4;
            for (int ow = 0; ow < OW;) {
                const size_t vl = __riscv_vsetvl_e32m4(OW - ow);
                vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), a1 = a0, a2 = a0, a3 = a0;
                const h16 *w = wq;
                for (int ic = 0; ic < IC; ic++)
                    for (int kh = 0; kh < KH; kh++) {
                        const h16 *xr = xo + kh * rs + (size_t)ic * IWP + ow;
                        for (int kw = 0; kw < KW; kw++, w += 4) {
                            vfloat16m2_t v = __riscv_vle16_v_f16m2(xr + kw, vl);
                            a0 = __riscv_vfwmacc_vf_f32m4(a0, w[0], v, vl);
                            a1 = __riscv_vfwmacc_vf_f32m4(a1, w[1], v, vl);
                            a2 = __riscv_vfwmacc_vf_f32m4(a2, w[2], v, vl);
                            a3 = __riscv_vfwmacc_vf_f32m4(a3, w[3], v, vl);
                        }
                    }
                if (bias) {
                    a0 = __riscv_vfadd_vf_f32m4(a0, (float)bias[oc + 0], vl); a1 = __riscv_vfadd_vf_f32m4(a1, (float)bias[oc + 1], vl);
                    a2 = __riscv_vfadd_vf_f32m4(a2, (float)bias[oc + 2], vl); a3 = __riscv_vfadd_vf_f32m4(a3, (float)bias[oc + 3], vl);
                }
                h16 *yo = y + (size_t)oc * OH * OW + (size_t)oh * OW + ow;
                __riscv_vse16_v_f16m2(yo, __riscv_vfncvt_f_f_w_f16m2(a0, vl), vl);
                __riscv_vse16_v_f16m2(yo + (size_t)OH * OW, __riscv_vfncvt_f_f_w_f16m2(a1, vl), vl);
                __riscv_vse16_v_f16m2(yo + (size_t)2 * OH * OW, __riscv_vfncvt_f_f_w_f16m2(a2, vl), vl);
                __riscv_vse16_v_f16m2(yo + (size_t)3 * OH * OW, __riscv_vfncvt_f_f_w_f16m2(a3, vl), vl);
                ow += (int)vl;
            }
        }
        for (; oc < oc1; oc++) {                       /* OC % 4 tail (e.g. the DPT head's last 1x1 conv, OC = 1) */
            const h16 *w0 = c->wq + (size_t)OC4 * KK + (size_t)(oc - OC4) * KK;
            for (int ow = 0; ow < OW;) {
                const size_t vl = __riscv_vsetvl_e32m4(OW - ow);
                vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                const h16 *w = w0;
                for (int ic = 0; ic < IC; ic++)
                    for (int kh = 0; kh < KH; kh++) {
                        const h16 *xr = xo + kh * rs + (size_t)ic * IWP + ow;
                        for (int kw = 0; kw < KW; kw++, w++)
                            a0 = __riscv_vfwmacc_vf_f32m4(a0, w[0], __riscv_vle16_v_f16m2(xr + kw, vl), vl);
                    }
                if (bias) a0 = __riscv_vfadd_vf_f32m4(a0, (float)bias[oc], vl);
                __riscv_vse16_v_f16m2(y + (size_t)oc * OH * OW + (size_t)oh * OW + ow, __riscv_vfncvt_f_f_w_f16m2(a0, vl), vl);
                ow += (int)vl;
            }
        }
    }
}
static void hcd_run(mbpi_graph *g, mbpi_op *op, hcd_w *d)
{
    const int IC = (int)P(1), IH = (int)P(2), IW = (int)P(3), OC = (int)P(4), OH = (int)P(5);
    hcd_ctx c = {g, op, d->wq, NULL, IH + 2 * (int)P(11), IW + 2 * (int)P(12), (OC + 15) / 16};
    c.IHP = c.IHP > OH + (int)P(7) - 1 ? c.IHP : OH + (int)P(7) - 1;
    c.xp = shared_scratch(3, sizeof(h16) * ((size_t)IC * c.IHP * c.IWP + 64));
    par(c.IHP, (int64_t)IC * IH * IW, hcd_pad, &c);
    const int64_t nu = (int64_t)OH * c.nocb;
    if (mbpi_pool_size() == 1 || nu < 2) hcd_range(&c, 0, nu, 0);
    else mbpi_parallel(nu, 1, hcd_range, &c);
}

static void hconv_run(mbpi_graph *g, mbpi_op *op)
{
    {
        hconv_w *hw = op->prep.wpack;
        if (hw->direct) { hcd_run(g, op, (hcd_w *)hw->direct); return; }
    }
#ifndef K3_NO_IME
    {
        hconv_w *w = op->prep.wpack;
        if (w->hc) {
            k3_hime_conv_run(w->hc, IN(0), (int)P(2), (int)P(3), (int)P(11), (int)P(12), (int)P(5), (int)P(6), OUT(0));
            return;
        }
    }
#endif
    const int OHW = (int)(P(5) * P(6)), OC = (int)P(4), nw = mbpi_pool_size();
    const int npc = (OHW + CR - 1) / CR;
    int noc = 1;
    if (nw > 1 && npc < 4 * nw) {
        noc = (4 * nw + npc - 1) / npc;
        const int mx = OC / 64 > 1 ? OC / 64 : 1;          /* blocks of >= 64 output channels */
        if (noc > mx) noc = mx;
    }
    int ocb = (OC + noc - 1) / noc;
    ocb = (ocb + 31) / 32 * 32;
    noc = (OC + ocb - 1) / ocb;
    hconv_ctx c = {g, op, noc, ocb};
    const int64_t nu = (int64_t)npc * noc;
    if (nw == 1 || nu < 2) hconv_range(&c, 0, nu, 0);
    else mbpi_parallel(nu, 1, hconv_range, &c);
}

/* ---- conv_transpose2d, kernel == stride, no padding / dilation / groups: [HW, IC] x [IC, OC*KH*KW] with the
 * accumulators starting at the bias (the reference adds the products to the bias in ic order) */
typedef struct { h16 *bexp; } hct_w;
typedef struct { mbpi_graph *g; mbpi_op *op; h16 *xt; } hct_ctx;

static int hconvt_prepare(mbpi_op *op)
{
    if (!(P(0) == 1 && P(7) == P(9) && P(8) == P(10) && P(11) == 0 && P(12) == 0 && P(13) == 1 && P(14) == 1 &&
          P(15) == 1 && P(5) == P(2) * P(9) && P(6) == P(3) * P(10)))
        return 0;
    if (!(P(K3_IP_WF16) & 1) || (op->wp[1] && !((P(K3_IP_WF16) >> 1) & 1))) return 0;
    const int OC = (int)P(4), KH = (int)P(7), KW = (int)P(8);
    hct_w *w = calloc(1, sizeof(hct_w));
    w->bexp = xalloc(sizeof(h16) * (size_t)OC * KH * KW);
    const h16 *b = op->wp[1];
    for (int i = 0; i < OC * KH * KW; i++) w->bexp[i] = b ? b[i / (KH * KW)] : (h16)0;
    op->prep.wpack = w;
    return 1;
}

static void hconvt_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    hct_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    hct_w *w = op->prep.wpack;
    const int IC = (int)P(1), IH = (int)P(2), IW = (int)P(3), OC = (int)P(4), OW = (int)P(6), KH = (int)P(7),
              KW = (int)P(8);
    const int NO = OC * KH * KW, OHW = (int)(P(5) * P(6));
    h16 *y = OUT(0);
    float *tmp = scratch(2, sizeof(float) * 16 * (size_t)NO);
    for (int64_t u = u0; u < u1; u++) {
        const int p0 = (int)u * 16, p1 = p0 + 16 < IH * IW ? p0 + 16 : IH * IW;
        hgemm(c->xt + (size_t)p0 * IC, IC, op->wp[0], NO, tmp, NO, 0, p1 - p0, IC, NO, w->bexp, 1, 0);
        for (int p = p0; p < p1; p++) {
            const int ih = p / IW, iw = p % IW;
            const float *t = tmp + (size_t)(p - p0) * NO;
            for (int oc = 0; oc < OC; oc++)
                for (int kh = 0; kh < KH; kh++)
                    for (int kw = 0; kw < KW; kw++)
                        y[(size_t)oc * OHW + (size_t)(ih * KH + kh) * OW + iw * KW + kw] = (h16)t[(oc * KH + kh) * KW + kw];
        }
    }
}

static void hconvt_run(mbpi_graph *g, mbpi_op *op)
{
    const int IC = (int)P(1), HW = (int)(P(2) * P(3));
    const h16 *x = IN(0);
    hct_ctx c = {g, op, shared_scratch(2, sizeof(h16) * (size_t)HW * IC)};
    for (int ic = 0; ic < IC; ic++)
        for (int p = 0; p < HW; p++) c.xt[(size_t)p * IC + ic] = x[(size_t)ic * HW + p];
    const int64_t nu = (HW + 15) / 16;
    if (mbpi_pool_size() == 1 || nu < 2) hconvt_range(&c, 0, nu, 0);
    else mbpi_parallel(nu, 1, hconvt_range, &c);
}

/* ======================================================================== fp32 vector math (kern_opt.c's) */
static inline vfloat32m4_t vexp(vfloat32m4_t x, size_t vl)
{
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

static inline vfloat32m4_t vtanh(vfloat32m4_t x, size_t vl)
{
    vfloat32m4_t a = __riscv_vfabs_v_f32m4(x, vl);
    vfloat32m4_t e = vexp(__riscv_vfmul_vf_f32m4(a, 2.0f, vl), vl);
    vfloat32m4_t t = __riscv_vfrsub_vf_f32m4(__riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(e, 1.0f, vl), 2.0f, vl), 1.0f, vl);
    return __riscv_vfsgnj_vv_f32m4(t, x, vl);
}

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

static inline vfloat32m4_t ld16(const h16 *p, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(p, vl), vl); }
static inline void st16(h16 *p, vfloat32m4_t v, size_t vl) { __riscv_vse16_v_f16m2(p, __riscv_vfncvt_f_f_w_f16m2(v, vl), vl); }

extern int k3_check_on, k3_f16_epi;
static int all_f16(mbpi_graph *g, mbpi_op *op);
/* ======================================================================== elementwise */
static inline __attribute__((always_inline)) vfloat32m4_t hew_vec(int kind, vfloat32m4_t x, const h16 *b, float sc, size_t vl);
static inline vfloat32m4_t silu_fast_vec(vfloat32m4_t x, size_t vl);
static int silu_fast_ok(void);
static void hew_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const h16 *a = IN(0), *b = op->nin > 1 ? IN(1) : NULL;
    h16 *y = OUT(0);
    h16 *yr = op->relu_to > 0 ? mbpi_ptr(g, g->ops[op->relu_to].out[0]) : NULL;   /* fused add -> relu */
    const float sc = (float)op->fp[0];
    switch (op->kind) {
    case K_ADD: case K_MUL: case K_RELU:                 /* native binary16: equal to fp32 math + one rounding */
        for (int64_t i = i0; i < i1;) {
            size_t vl = __riscv_vsetvl_e16m8(i1 - i);
            vfloat16m8_t x = __riscv_vle16_v_f16m8(a + i, vl), r;
            if (op->kind == K_ADD) {
                r = __riscv_vfadd_vv_f16m8(x, __riscv_vle16_v_f16m8(b + i, vl), vl);
                if (yr) { __riscv_vse16_v_f16m8(yr + i, __riscv_vfmax_vf_f16m8(r, (h16)0.0f, vl), vl); if (!k3_check_on) { i += (int64_t)vl; continue; } }
            }
            else if (op->kind == K_MUL) r = __riscv_vfmul_vv_f16m8(x, __riscv_vle16_v_f16m8(b + i, vl), vl);
            else r = __riscv_vfmax_vf_f16m8(x, (h16)0.0f, vl);
            __riscv_vse16_v_f16m8(y + i, r, vl);
            i += (int64_t)vl;
        }
        return;
    case K_EWISE1:
        if (P(0) == 15) {   /* (A9) clamp(p0, p1) (relu6): the reference's x < p0 ? p0 : x > p1 ? p1 : x on the binary16
                             * values (NaN passes through, as in the reference); p0, p1 binary16-exact: byte-exact */
            const h16 lo = (h16)(float)op->fp[0], hi = (h16)(float)op->fp[1];
            for (int64_t i = i0; i < i1;) {
                size_t vl = __riscv_vsetvl_e16m8(i1 - i);
                vfloat16m8_t x = __riscv_vle16_v_f16m8(a + i, vl);
                x = __riscv_vfmerge_vfm_f16m8(x, hi, __riscv_vmfgt_vf_f16m8_b2(x, hi, vl), vl);
                x = __riscv_vfmerge_vfm_f16m8(x, lo, __riscv_vmflt_vf_f16m8_b2(x, lo, vl), vl);
                __riscv_vse16_v_f16m8(y + i, x, vl);
                i += (int64_t)vl;
            }
            return;
        }
        break;
    default: break;
    }
    if (op->kind == K_SILU && silu_fast_ok()) {
        for (int64_t i = i0; i < i1;) {
            size_t vl = __riscv_vsetvl_e32m4(i1 - i);
            st16(y + i, silu_fast_vec(ld16(a + i, vl), vl), vl);
            i += (int64_t)vl;
        }
        return;
    }
    for (int64_t i = i0; i < i1;) {
        size_t vl = __riscv_vsetvl_e32m4(i1 - i);
        st16(y + i, hew_vec(op->kind, ld16(a + i, vl), b ? b + i : NULL, sc, vl), vl);
        i += (int64_t)vl;
    }
}

/* the fp32 math of hew_range's unary / silu_mul kinds on one vector (shared with the f16 lookup tables below) */
static inline __attribute__((always_inline)) vfloat32m4_t hew_vec(int kind, vfloat32m4_t x, const h16 *b, float sc, size_t vl)
{
    vfloat32m4_t r;
    {
        switch (kind) {
        case K_MUL_SCALAR: r = __riscv_vfmul_vf_f32m4(x, sc, vl); break;
        case K_SILU_MUL: case K_SILU: case K_EWISE1: {
            vfloat32m4_t e = vexp(__riscv_vfneg_v_f32m4(x, vl), vl);
            r = __riscv_vfdiv_vv_f32m4(x, __riscv_vfadd_vf_f32m4(e, 1.0f, vl), vl);
            if (kind == K_SILU_MUL) r = __riscv_vfmul_vv_f32m4(r, ld16(b, vl), vl);
            break;
        }
        case K_GELU_EXACT: {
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
        case K_SIGMOID: r = __riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x, vl), vl), 1.0f, vl), 1.0f, vl); break;
        case K_SOFTPLUS: {
            vfloat32m4_t l = vlog(__riscv_vfadd_vf_f32m4(vexp(x, vl), 1.0f, vl), vl);
            r = __riscv_vmerge_vvm_f32m4(l, x, __riscv_vmfgt_vf_f32m4_b8(x, 20.0f, vl), vl);
            break;
        }
        default: r = x;
        }
    }
    return r;
}

/* (k3_dconv) the silu of hew_vec with the division replaced by a reciprocal estimate (vfrec7), two Newton steps and
 * one residual correction (q = q0 + (x - q0 d) r), x's sign, x itself for +-inf: the same fp32 x and d = 1 + exp(-x);
 * the quotient is not guaranteed correctly rounded in fp32 (Spike, microbench/silutest.c: the fp32 values equal the
 * vfdiv form's for all 65536 binary16 inputs but one NaN payload), so it is used only after silu_fast_ok() has compared
 * the binary16 results
 * of both forms for all 65536 binary16 inputs on this core kind (identical outputs by exhaustion; else the vfdiv form).
 * board sbench: the vfdiv is ~2.6 of the ~3.8 ns per element of the A100 silu (latency-bound in the chain). */
static inline vfloat32m4_t silu_fast_vec(vfloat32m4_t x, size_t vl)
{
    const vfloat32m4_t d = __riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(x, vl), vl), 1.0f, vl);
    const vfloat32m4_t two = __riscv_vfmv_v_f_f32m4(2.0f, vl);
    vfloat32m4_t r = __riscv_vfrec7_v_f32m4(d, vl);
    r = __riscv_vfmul_vv_f32m4(r, __riscv_vfnmsac_vv_f32m4(two, d, r, vl), vl);          /* r (2 - d r) */
    r = __riscv_vfmul_vv_f32m4(r, __riscv_vfnmsac_vv_f32m4(two, d, r, vl), vl);
    vfloat32m4_t q = __riscv_vfmul_vv_f32m4(x, r, vl);
    const vfloat32m4_t e = __riscv_vfnmsac_vv_f32m4(x, q, d, vl);                          /* x - q d (fused) */
    q = __riscv_vfmacc_vv_f32m4(q, e, r, vl);                                               /* q + e r */
    q = __riscv_vfsgnj_vv_f32m4(q, x, vl);                  /* x / d keeps x's sign (x = -0: the correction gives +0) */
    /* x = +-inf: x / d = x (the correction would give inf - inf) */
    return __riscv_vmerge_vvm_f32m4(q, x, __riscv_vmfeq_vf_f32m4_b8(__riscv_vfabs_v_f32m4(x, vl), INFINITY, vl), vl);
}
static __thread int g_silu_fast_vb = -1;   /* per thread: vlenb the check ran for */
static __thread int g_silu_fast_res;
int k3_silu_fast = 1;                       /* --silu-fast 0/1 */
int g_silu_fast_cache[2] = {-1, -1};        /* exhaustive check per core kind: -1 not run, 0 mismatch (vfdiv form), 1 identical */
static int silu_fast_ok(void)
{
    if (!k3_silu_fast) return 0;
    const int vb = (int)__riscv_vlenb();
    if (g_silu_fast_vb == vb) return g_silu_fast_res;
    int *cache = g_silu_fast_cache;          /* per core kind (0: vlenb 32, 1: other) */
    static pthread_mutex_t mx = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mx);
    int *cr = &cache[vb != 32];
    if (*cr < 0) {
        int bad = 0;
        uint16_t in[256] __attribute__((aligned(64)));
        uint16_t a[256] __attribute__((aligned(64))), b[256] __attribute__((aligned(64)));
        for (int base = 0; base < 65536; base += 256) {
            for (int i = 0; i < 256; i++) in[i] = (uint16_t)(base + i);
            for (int i = 0; i < 256;) {
                size_t vl = __riscv_vsetvl_e32m4(256 - i);
                vfloat32m4_t x = ld16((const h16 *)in + i, vl);
                st16((h16 *)a + i, hew_vec(K_SILU, x, NULL, 0.0f, vl), vl);
                st16((h16 *)b + i, silu_fast_vec(x, vl), vl);
                i += (int)vl;
            }
            for (int i = 0; i < 256; i++) bad += a[i] != b[i];
        }
        *cr = bad == 0;
        if (getenv("K3_SILU_FAST_DBG")) fprintf(stderr, "SILU_FAST vlenb=%d mismatches=%d -> %s\n", vb, bad, bad ? "vfdiv" : "fast");
    }
    g_silu_fast_res = *cr;
    pthread_mutex_unlock(&mx);
    g_silu_fast_vb = vb;
    return g_silu_fast_res;
}
static inline vfloat32m4_t silu_vec(vfloat32m4_t x, int fast, size_t vl)
{
    return fast ? silu_fast_vec(x, vl) : hew_vec(K_SILU, x, NULL, 0.0f, vl);
}

/* x * sigmoid(c x) (QuickGELU) as one pass: mul_scalar -> sigmoid -> mul, each step with the separate ops' operations
 * and binary16 roundings (t16 = f16(x c); s16 = f16(1 / (1 + exp(-t16))); y = x16 * s16 in binary16), so the output
 * is byte-identical; the two intermediates are written only under --check (their ops' checks read them). */
extern int k3_check_on;
int k3_qgelu = 1;                  /* --qgelu 0/1 */
static inline __attribute__((always_inline)) vfloat16m2_t hqgelu_vec(vfloat16m2_t x16, float sc, vfloat16m2_t *t16o, vfloat16m2_t *s16o, size_t vl)
{
    vfloat16m2_t t16 = __riscv_vfncvt_f_f_w_f16m2(__riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_f_v_f32m4(x16, vl), sc, vl), vl);
    vfloat32m4_t t = __riscv_vfwcvt_f_f_v_f32m4(t16, vl);
    vfloat32m4_t r = __riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(vexp(__riscv_vfneg_v_f32m4(t, vl), vl), 1.0f, vl), 1.0f, vl);
    vfloat16m2_t s16 = __riscv_vfncvt_f_f_w_f16m2(r, vl);
    *t16o = t16; *s16o = s16;
    return __riscv_vfmul_vv_f16m2(x16, s16, vl);
}
static void hqgelu_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op, *sg = op + 1, *ml = &g->ops[op->fuse3];
    const h16 *a = IN(0);
    h16 *y = mbpi_ptr(g, ml->out[0]);
    h16 *tt = k3_check_on ? mbpi_ptr(g, op->out[0]) : NULL, *ss = k3_check_on ? mbpi_ptr(g, sg->out[0]) : NULL;
    const float sc = (float)op->fp[0];
    for (int64_t i = i0; i < i1;) {
        size_t vl = __riscv_vsetvl_e32m4(i1 - i);
        vfloat16m2_t t16, s16;
        __riscv_vse16_v_f16m2(y + i, hqgelu_vec(__riscv_vle16_v_f16m2(a + i, vl), sc, &t16, &s16, vl), vl);
        if (tt) { __riscv_vse16_v_f16m2(tt + i, t16, vl); __riscv_vse16_v_f16m2(ss + i, s16, vl); }
        i += (int64_t)vl;
    }
}

/* f16 lookup tables (--hlut, k3_kernopt7): a unary binary16 op whose fp32 math reads only its input (and constants) is a
 * function of 16 input bits, so its output for every one of the 65536 patterns is computed once, by the same vector code
 * (hew_vec / hqgelu_vec) on the same core kind, and the op becomes a table lookup per element: byte-identical by
 * construction. Tables are cached per (kind, constant, core kind). X100 QuickGELU / GELU: ~10 cycles per element of
 * vector math (vfrdiv 48 cycles per m4, exp polynomial) against one table load. */
extern int k3_rowop_w;
int k3_hlut = -1;                  /* --hlut 0/1/2 (1: scalar lookups, 2: vector gathers; -1 auto: 1 on the X100, off on the
                                      A100: board kernopt7 lut1, CLIPSeg 8 A100 75.6 -> 79.6 / 85.3 ms with 1 / 2) */
int k3_hlut_dbg = 0;               /* --hlut-dbg: one stderr line per table built */
#include <pthread.h>
typedef struct { int kind; uint32_t scb; int vb; uint16_t *t; } hlut_ent;
static hlut_ent g_hlut[32];
static int g_nhlut;
static pthread_mutex_t g_hlut_mx = PTHREAD_MUTEX_INITIALIZER;
static const uint16_t *hlut_get(int kind, float sc)        /* kind -1: QuickGELU */
{
    uint32_t scb;
    memcpy(&scb, &sc, 4);
    const int vb = (int)__riscv_vlenb();
    pthread_mutex_lock(&g_hlut_mx);
    for (int i = 0; i < g_nhlut; i++)
        if (g_hlut[i].kind == kind && g_hlut[i].scb == scb && g_hlut[i].vb == vb) {
            const uint16_t *t = g_hlut[i].t;
            pthread_mutex_unlock(&g_hlut_mx);
            return t;
        }
    uint16_t *t = NULL, *in = NULL;
    if (g_nhlut < 32 && !posix_memalign((void **)&t, 64, 65536 * 2) && !posix_memalign((void **)&in, 64, 65536 * 2)) {
        for (int i = 0; i < 65536; i++) in[i] = (uint16_t)i;
        for (int i = 0; i < 65536;) {
            size_t vl = __riscv_vsetvl_e32m4(65536 - i);
            if (kind < 0) {
                vfloat16m2_t t16, s16;
                __riscv_vse16_v_f16m2((h16 *)t + i, hqgelu_vec(__riscv_vle16_v_f16m2((const h16 *)in + i, vl), sc, &t16, &s16, vl), vl);
            } else
                st16((h16 *)t + i, hew_vec(kind, ld16((const h16 *)in + i, vl), NULL, sc, vl), vl);
            i += (int)vl;
        }
        g_hlut[g_nhlut++] = (hlut_ent){kind, scb, vb, t};
        if (k3_hlut_dbg) fprintf(stderr, "HLUT table kind=%d sc=%g vlenb=%d\n", kind, (double)sc, vb);
    } else { free(t); t = NULL; }
    free(in);
    pthread_mutex_unlock(&g_hlut_mx);
    return t;
}
typedef struct { const uint16_t *a, *t; uint16_t *y; int mode; } hlut_ctx;
static void hlut_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    const hlut_ctx *c = vc;
    const uint16_t *a = c->a, *t = c->t;
    uint16_t *y = c->y;
    if (c->mode == 2) {
        for (int64_t i = i0; i < i1;) {
            size_t vl = __riscv_vsetvl_e16m2(i1 - i);
            vuint32m4_t o = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(a + i, vl), vl), 1, vl);
            __riscv_vse16_v_u16m2(y + i, __riscv_vluxei32_v_u16m2(t, o, vl), vl);
            i += (int64_t)vl;
        }
        return;
    }
    int64_t i = i0;
    for (; i + 4 <= i1; i += 4) {
        const uint16_t x0 = a[i], x1 = a[i + 1], x2 = a[i + 2], x3 = a[i + 3];
        y[i] = t[x0]; y[i + 1] = t[x1]; y[i + 2] = t[x2]; y[i + 3] = t[x3];
    }
    for (; i < i1; i++) y[i] = t[a[i]];
}
/* run a unary op through its table; 0 if not applicable */
static int hlut_run(const h16 *a, h16 *y, int64_t n, int kind, float sc)
{
    const int mode = k3_hlut >= 0 ? k3_hlut : __riscv_vlenb() == 32;
    if (!mode || n < 65536) return 0;
    const uint16_t *t = hlut_get(kind, sc);
    if (!t) return 0;
    hlut_ctx c = {(const uint16_t *)a, t, (uint16_t *)y, mode};
    if (n < k3_par_min) hlut_range(&c, 0, n, 0); else mbpi_parallel(n, 8192, hlut_range, &c);
    return 1;
}
/* (k1-rung-audit) --rlut 1 (default): fp16 unary ops without an fp16 kernel (ewise1 opcodes other than 14 / 15,
 * ewise_scalar) run through a 65536-entry table built from the reference's own scalar map (kern_ref.c ew1 / ews on the
 * widened binary16 value, (_Float16) rounding), so every output equals the reference's byte for byte by construction
 * (NaN encodings included: the table covers every input bit pattern). Built once per (kind, opcode, constants) at
 * prepare time; lookups as hlut_range (K1: vector gathers). --rlut 0: those ops stay on the reference wrapper. */
int k3_rlut = 1;
int k3_ew2x = 1;   /* (k1-rung-audit) --ew2x 0/1: ewise2 sub / div (alpha 1, inner strides 0 / 1) on the fp16 path */
typedef struct { int kind, opc; uint32_t a, b; uint16_t *t; } rlut_ent;
static rlut_ent g_rlut[64];
static int g_nrlut;
static const uint16_t *rlut_get(int kind, int opc, float a, float b)
{
    uint32_t ab, bb;
    memcpy(&ab, &a, 4); memcpy(&bb, &b, 4);
    pthread_mutex_lock(&g_hlut_mx);
    for (int i = 0; i < g_nrlut; i++)
        if (g_rlut[i].kind == kind && g_rlut[i].opc == opc && g_rlut[i].a == ab && g_rlut[i].b == bb) {
            const uint16_t *t = g_rlut[i].t;
            pthread_mutex_unlock(&g_hlut_mx);
            return t;
        }
    uint16_t *t = NULL;
    if (g_nrlut < 64 && !posix_memalign((void **)&t, 64, 65536 * 2)) {
        for (int i = 0; i < 65536; i++) {
            uint16_t u = (uint16_t)i;
            h16 x;
            memcpy(&x, &u, 2);
            const float r = kind == K_EWISE1 ? k3_ref_ew1(opc, (float)x, a, b) : k3_ref_ews(opc, (float)x, a);
            const h16 y = (h16)r;
            memcpy(&t[i], &y, 2);
        }
        g_rlut[g_nrlut++] = (rlut_ent){kind, opc, ab, bb, t};
        if (k3_hlut_dbg) fprintf(stderr, "RLUT table kind=%d opc=%d a=%g b=%g\n", kind, opc, (double)a, (double)b);
    }
    pthread_mutex_unlock(&g_hlut_mx);
    return t;
}
static int rlut_prepare(mbpi_graph *g, mbpi_op *op)
{
    if (!k3_rlut) return 0;
    for (int j = 0; j < op->nin; j++) if (g->t[op->in[j]].dtype != DT_F16) return 0;
    for (int j = 0; j < op->nout; j++) if (g->t[op->out[j]].dtype != DT_F16) return 0;
    if (op->nin != 1 || op->nout != 1) return 0;
    const int opc = (int)P(0);
    if (op->kind == K_EWISE1 && !(opc <= 17 || opc == 19 || opc == 20 || opc == 30)) return 0;   /* ew1's opcodes */
    if (op->kind == K_EWISE_SCALAR && !(opc <= 6 || opc == 8 || opc == 9)) return 0;             /* ews's opcodes */
    if (!rlut_get(op->kind, opc, (float)op->fp[0], op->kind == K_EWISE1 ? (float)op->fp[1] : 0.0f)) return 0;
    op->prep.kpad = K3_RLUT_MARK;
    return 1;
}
static void rlut_run(mbpi_graph *g, mbpi_op *op)
{
    const uint16_t *t = rlut_get(op->kind, (int)P(0), (float)op->fp[0], op->kind == K_EWISE1 ? (float)op->fp[1] : 0.0f);
    const int mode = k3_hlut > 0 ? k3_hlut : (__riscv_vlenb() == 32 ? 2 : 1);
    hlut_ctx c = {(const uint16_t *)mbpi_ptr(g, op->in[0]), t, (uint16_t *)mbpi_ptr(g, op->out[0]), mode};
    const int64_t n = P(1);
    if (n < k3_par_min) hlut_range(&c, 0, n, 0); else mbpi_parallel(n, 8192, hlut_range, &c);
}

/* (k1-rung-audit) --hred 1 (default): reduce opcodes 0 sum, 1 mean, 5 sum of squares, 6 L2 norm with inner = 1 on binary16
 * tensors: one output row per vector lane (rows read with a strided load), each lane's sum over r in the reference's
 * order (fp32 accumulator from 0; v * v of binary16 values is exact in fp32, so vfwmacc equals the reference's
 * acc += v * v), then mean / sqrt in fp32 (correctly rounded, as divf / sqrtf) and one rounding: byte-identical. */
int k3_hred = 1;
typedef struct { mbpi_graph *g; mbpi_op *op; } hred_ctx;
static void hred_range(void *vc, int64_t o0, int64_t o1, int wid)
{
    (void)wid;
    hred_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t R = P(1), opc = P(3);
    const h16 *x = mbpi_ptr(g, op->in[0]);
    h16 *y = mbpi_ptr(g, op->out[0]);
    for (int64_t o = o0; o < o1;) {
        const size_t vl = __riscv_vsetvl_e32m4((size_t)(o1 - o));
        vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        const h16 *xr = x + o * R;
        for (int64_t r = 0; r < R; r++) {
            const vfloat16m2_t v = __riscv_vlse16_v_f16m2(xr + r, (ptrdiff_t)(R * 2), vl);
            acc = (opc == 5 || opc == 6) ? __riscv_vfwmacc_vv_f32m4(acc, v, v, vl) : __riscv_vfwadd_wv_f32m4(acc, v, vl);
        }
        if (opc == 1) acc = __riscv_vfdiv_vf_f32m4(acc, (float)R, vl);
        if (opc == 6) acc = __riscv_vfsqrt_v_f32m4(acc, vl);
        __riscv_vse16_v_f16m2(y + o, __riscv_vfncvt_f_f_w_f16m2(acc, vl), vl);
        o += (int64_t)vl;
    }
}
static int hred_ok(mbpi_graph *g, mbpi_op *op)
{
    if (!k3_hred || P(2) != 1) return 0;
    const int64_t opc = P(3);
    if (!(opc == 0 || opc == 1 || opc == 5 || opc == 6)) return 0;
    return g->t[op->in[0]].dtype == DT_F16 && g->t[op->out[0]].dtype == DT_F16;
}
static void hred_run(mbpi_graph *g, mbpi_op *op)
{
    hred_ctx c = {g, op};
    const int64_t outer = P(0);
    const int64_t vmax = (int64_t)__riscv_vsetvlmax_e32m4();
    if (mbpi_pool_size() == 1 || outer <= vmax) { hred_range(&c, 0, outer, 0); return; }
    mbpi_parallel(outer, vmax, hred_range, &c);
}

static int only_reader(mbpi_graph *g, int t, int reader)
{
    for (int j = 0; j < g->n_ops; j++) {
        if (j == reader) continue;
        for (int k = 0; k < g->ops[j].nin; k++) {
            const int u = g->ops[j].in[k];
            if (u == t || (g->t[u].kind == TK_ALIAS && g->t[u].a == t)) return 0;
        }
    }
    for (int o = 0; o < g->n_out; o++) if (g->outputs[o] == t) return 0;
    return g->t[t].kind == TK_BUF;
}
static void qgelu_try(mbpi_graph *g, mbpi_op *op)
{
    const int i = (int)(op - g->ops);
    if (!k3_qgelu || i < 2) return;
    mbpi_op *ms = &g->ops[i - 2], *sg = &g->ops[i - 1];
    if (ms->kind != K_MUL_SCALAR || sg->kind != K_SIGMOID || ms->impl != 5 || sg->impl != 5 || ms->fuse3 || sg->fuse3) return;
    if (sg->in[0] != ms->out[0] || op->nin != 2) return;
    const int x = ms->in[0], s = sg->out[0];
    if (!((op->in[0] == x && op->in[1] == s) || (op->in[0] == s && op->in[1] == x))) return;
    if (ms->ip[0] != P(0) || sg->ip[0] != P(0)) return;
    if (!only_reader(g, ms->out[0], i - 1) || !only_reader(g, s, i)) return;
    ms->fuse3 = i;
    sg->fuse3 = -1;
    op->fuse3 = -1;
}

/* relu after an fp16 GEMM (its epilogue applies max(y, 0) before the rounding) or after a native fp16 add (one
 * pass): byte-identical (rounding is monotonic and f16(+0) = +0; vfmax(NaN, 0) = 0 both ways). Off under --check
 * (the producer's check compares its own output, which the fusion does not write). --relufuse 0/1 */
int k3_relufuse = 1;
static void relu_try(mbpi_graph *g, mbpi_op *op)
{
    const int i = (int)(op - g->ops);
    if (!k3_relufuse || k3_check_on || i < 1 || op->relu_to) return;
    mbpi_op *p = &g->ops[i - 1];
    if (p->impl != 5 || p->relu_to || p->nout != 1 || p->out[0] != op->in[0] || !only_reader(g, p->out[0], i)) return;
    if (g->t[op->out[0]].kind != TK_BUF) return;
    if (p->kind == K_ADD) {
        if (!all_f16(g, p) || p->ip[0] != P(0)) return;
    } else if (p->kind == K_LINEAR_DQ_S8 || p->kind == K_LINEAR_DQ_ADD_S8) {
        if (!k3_f16_epi || g->t[p->out[0]].dtype != DT_F16 || p->ip[0] * p->ip[2] != P(0)) return;
    } else return;
    p->relu_to = i;
    op->relu_to = -1;
}

/* (k3_dconv) silu after an int8 GEMM with a binary16 output: the GEMM's block store writes the rounded values into the
 * silu's output and applies the silu op's arithmetic (hew_vec K_SILU on the binary16 values, one rounding) to them in
 * place while they are in L1: the same values as the separate op, without its pass (which ran on one thread below
 * k3_par_min: YOLOv8n 57 silus, 2.6-2.7 ms of 6-7.3 ms on 8 X100 / 8 A100). Off under --check. --silufuse 0/1 */
int k3_silufuse = 1;
static void silu_try(mbpi_graph *g, mbpi_op *op)
{
    const int i = (int)(op - g->ops);
    if (!k3_silufuse || k3_check_on || i < 1 || op->relu_to) return;
    mbpi_op *p = &g->ops[i - 1];
    if (p->impl != 5 || p->relu_to || p->nout != 1 || p->out[0] != op->in[0] || !only_reader(g, p->out[0], i)) return;
    if (g->t[op->out[0]].kind != TK_BUF) return;
    if (p->kind != K_LINEAR_DQ_S8 && p->kind != K_LINEAR_DQ_ADD_S8) return;
    if (!k3_f16_epi || g->t[p->out[0]].dtype != DT_F16 || p->ip[0] * p->ip[2] != P(0)) return;
    p->relu_to = i;
    op->relu_to = -1;
}

/* ewise2 add / mul with innermost unit or zero strides: native binary16 */
static void hew2_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t *d = op->ip + 1, *sa = op->ip + 7, *sb = op->ip + 13;
    const h16 *a = IN(0), *b = IN(1);
    h16 *y = OUT(0);
    const int opc = (int)P(0);
    const int64_t n5 = d[5];
    for (int64_t r = r0; r < r1; r++) {
        int64_t t = r, idx[5];
        for (int k = 4; k >= 0; k--) { idx[k] = t % d[k]; t /= d[k]; }
        int64_t pa = 0, pb = 0;
        for (int k = 0; k < 5; k++) { pa += idx[k] * sa[k]; pb += idx[k] * sb[k]; }
        h16 *yo = y + r * n5;
        if (opc == 1 || opc == 3) {   /* (k1-rung-audit) sub / div: the reference's fp32 operation on the widened
                                       * operands, one rounding to binary16 (alpha 1 only): byte-identical */
            for (int64_t i = 0; i < n5;) {
                size_t vl = __riscv_vsetvl_e16m4(n5 - i);
                vfloat16m4_t va = sa[5] ? __riscv_vle16_v_f16m4(a + pa + i, vl) : __riscv_vfmv_v_f_f16m4(a[pa], vl);
                vfloat16m4_t vb = sb[5] ? __riscv_vle16_v_f16m4(b + pb + i, vl) : __riscv_vfmv_v_f_f16m4(b[pb], vl);
                vfloat32m8_t wa = __riscv_vfwcvt_f_f_v_f32m8(va, vl), wb = __riscv_vfwcvt_f_f_v_f32m8(vb, vl);
                vfloat32m8_t wr = opc == 1 ? __riscv_vfsub_vv_f32m8(wa, wb, vl) : __riscv_vfdiv_vv_f32m8(wa, wb, vl);
                __riscv_vse16_v_f16m4(yo + i, __riscv_vfncvt_f_f_w_f16m4(wr, vl), vl);
                i += (int64_t)vl;
            }
            continue;
        }
        for (int64_t i = 0; i < n5;) {
            size_t vl = __riscv_vsetvl_e16m8(n5 - i);
            vfloat16m8_t va = sa[5] ? __riscv_vle16_v_f16m8(a + pa + i, vl) : __riscv_vfmv_v_f_f16m8(a[pa], vl);
            vfloat16m8_t vb = sb[5] ? __riscv_vle16_v_f16m8(b + pb + i, vl) : __riscv_vfmv_v_f_f16m8(b[pb], vl);
            vfloat16m8_t vr = opc == 0 ? __riscv_vfadd_vv_f16m8(va, vb, vl) : __riscv_vfmul_vv_f16m8(va, vb, vl);
            __riscv_vse16_v_f16m8(yo + i, vr, vl);
            i += (int64_t)vl;
        }
    }
}

/* ======================================================================== rows: softmax, norms */
static float osum(vfloat32m4_t acc, size_t vlm)
{
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(acc, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
}

/* softmax of one fp32 row x (scaled by `scale`) into fp32 e (may alias x): max, exp, ordered sum, x 1/sum */
static void soft_row32(const float *x, float *e, int K, float scale)
{
    size_t vlm = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t vm = __riscv_vfmv_v_f_f32m4(-INFINITY, vlm);
    for (int k = 0; k < K;) {
        size_t vl = __riscv_vsetvl_e32m4(K - k);
        vm = __riscv_vfmax_vv_f32m4_tu(vm, vm, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(x + k, vl), scale, vl), vl);
        k += (int)vl;
    }
    const float mx = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vm, __riscv_vfmv_s_f_f32m1(-INFINITY, 1), vlm));
    vfloat32m4_t vs = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
    for (int k = 0; k < K;) {
        size_t vl = __riscv_vsetvl_e32m4(K - k);
        vfloat32m4_t t = vexp(__riscv_vfsub_vf_f32m4(__riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(x + k, vl), scale, vl), mx, vl), vl);
        if (mx == -INFINITY) t = __riscv_vfmv_v_f_f32m4(NAN, vl);
        __riscv_vse32_v_f32m4(e + k, t, vl);
        vs = __riscv_vfadd_vv_f32m4_tu(vs, vs, t, vl);
        k += (int)vl;
    }
    const float inv = 1.0f / osum(vs, vlm);
    for (int k = 0; k < K;) {
        size_t vl = __riscv_vsetvl_e32m4(K - k);
        __riscv_vse32_v_f32m4(e + k, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(e + k, vl), inv, vl), vl);
        k += (int)vl;
    }
}

static void hsoftmax_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int K = (int)P(1);
    const h16 *in = IN(0);
    h16 *out = OUT(0);
    float *row = scratch(3, sizeof(float) * (size_t)K);
    for (int64_t m = m0; m < m1; m++) {
        const h16 *x = in + (size_t)m * K;
        for (int k = 0; k < K;) {
            size_t vl = __riscv_vsetvl_e32m4(K - k);
            __riscv_vse32_v_f32m4(row + k, ld16(x + k, vl), vl);
            k += (int)vl;
        }
        soft_row32(row, row, K, 1.0f);
        h16 *y = out + (size_t)m * K;
        for (int k = 0; k < K;) {
            size_t vl = __riscv_vsetvl_e32m4(K - k);
            st16(y + k, __riscv_vle32_v_f32m4(row + k, vl), vl);
            k += (int)vl;
        }
    }
}

static float hsum(const h16 *x, int K, float sub, int sq)
{
    size_t vlm = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
    for (int k = 0; k < K;) {
        size_t vl = __riscv_vsetvl_e32m4(K - k);
        vfloat32m4_t v = __riscv_vfsub_vf_f32m4(ld16(x + k, vl), sub, vl);
        if (sq) v = __riscv_vfmul_vv_f32m4(v, v, vl);
        acc = __riscv_vfadd_vv_f32m4_tu(acc, acc, v, vl);
        k += (int)vl;
    }
    return osum(acc, vlm);
}

static void hnorm_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int K = (int)P(1);
    const float eps = (float)op->fp[0];
    const h16 *in = IN(0), *ga = op->wp[0], *be = op->wp[1];
    h16 *out = OUT(0);
    for (int64_t m = m0; m < m1; m++) {
        const h16 *x = in + (size_t)m * K;
        h16 *y = out + (size_t)m * K;
        if (op->kind == K_RMS_NORM) {
            const float inv = 1.0f / sqrtf(hsum(x, K, 0.0f, 1) / (float)K + eps);
            for (int k = 0; k < K;) {
                size_t vl = __riscv_vsetvl_e32m4(K - k);
                st16(y + k, __riscv_vfmul_vf_f32m4(ld16(x + k, vl), inv, vl), vl);
                k += (int)vl;
            }
        } else {
            const float mean = hsum(x, K, 0.0f, 0) / (float)K;
            const float var = hsum(x, K, mean, 1) / (float)K;
            const float rstd = 1.0f / sqrtf(var + eps);
            for (int k = 0; k < K;) {
                size_t vl = __riscv_vsetvl_e32m4(K - k);
                vfloat32m4_t v = __riscv_vfmul_vf_f32m4(__riscv_vfsub_vf_f32m4(ld16(x + k, vl), mean, vl), rstd, vl);
                if (ga) v = __riscv_vfmul_vv_f32m4(v, ld16(ga + k, vl), vl);
                if (be) v = __riscv_vfadd_vv_f32m4(v, ld16(be + k, vl), vl);
                st16(y + k, v, vl);
                k += (int)vl;
            }
        }
    }
}

/* ---- sdpa [BH, S, D]: q K^T (fp16 GEMM, fp32 scores), fp32 softmax, P V with V widened, one rounding */
/* (k1-rung-audit) --sdpa-pv 0/1/2 (default 0): P V variants, each output the same fp32 FMA chain in j order (vfmacc,
 * fused, accumulator 0 at j = 0), one rounding: byte-identical to 0. 1: D <= VLMAX(e32m8) in one m8 vector, 3 query rows
 * per widened V row (fewer V loads / widenings and scalar P loads per MAC). 2: as 1, with the j loop in blocks of
 * --sdpa-jb (64) rows of V (an L1-resident V block for every row group; fp32 partial chains kept in a per-unit buffer,
 * stored and reloaded exactly). K3_SDPA_PROF=1: per-phase CPU time (transpose, q K^T, softmax, P V) summed over workers,
 * printed at exit (timing only). */
int k3_sdpa_pv = 0, k3_sdpa_jb = 64;
#include <stdatomic.h>
#include <time.h>
static _Atomic uint64_t g_sdpa_t[4];
static int g_sdpa_prof = -1;
static inline uint64_t sdpa_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static void sdpa_prof_print(void)
{
    fprintf(stderr, "SDPA_PHASE_MS tr=%.3f qk=%.3f soft=%.3f pv=%.3f (cpu time, all workers, all calls)\n", g_sdpa_t[0] / 1e6,
            g_sdpa_t[1] / 1e6, g_sdpa_t[2] / 1e6, g_sdpa_t[3] / 1e6);
}
static int sdpa_prof_on(void)
{
    if (g_sdpa_prof < 0) { const char *e = getenv("K3_SDPA_PROF"); g_sdpa_prof = e && atoi(e) > 0; if (g_sdpa_prof) atexit(sdpa_prof_print); }
    return g_sdpa_prof;
}
/* rows [i0, i0 + n) of one unit (P in sc, row stride S) times V (S x D, row stride D) into y rows (stride D); jb > 0: blocks */
static void hsdpa_pv_m8(const float *sc, int S, int D, const h16 *vb, h16 *yo, int n, int jb, float *acc)
{
    const size_t vl = __riscv_vsetvl_e32m8((size_t)D);
    if (jb <= 0) jb = S;
    for (int j0 = 0; j0 < S; j0 += jb) {
        const int j1 = j0 + jb < S ? j0 + jb : S, last = j1 == S;
        int i = 0;
        for (; i + 3 <= n; i += 3) {
            const float *p0 = sc + (size_t)i * S, *p1 = p0 + S, *p2 = p1 + S;
            vfloat32m8_t a0, a1, a2;
            if (j0 == 0) { a0 = __riscv_vfmv_v_f_f32m8(0.0f, vl); a1 = a0; a2 = a0; }
            else { a0 = __riscv_vle32_v_f32m8(acc + (size_t)i * D, vl); a1 = __riscv_vle32_v_f32m8(acc + (size_t)(i + 1) * D, vl);
                   a2 = __riscv_vle32_v_f32m8(acc + (size_t)(i + 2) * D, vl); }
            for (int j = j0; j < j1; j++) {
                const vfloat32m8_t vv = __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(vb + (size_t)j * D, vl), vl);
                a0 = __riscv_vfmacc_vf_f32m8(a0, p0[j], vv, vl);
                a1 = __riscv_vfmacc_vf_f32m8(a1, p1[j], vv, vl);
                a2 = __riscv_vfmacc_vf_f32m8(a2, p2[j], vv, vl);
            }
            if (last) {
                __riscv_vse16_v_f16m4(yo + (size_t)i * D, __riscv_vfncvt_f_f_w_f16m4(a0, vl), vl);
                __riscv_vse16_v_f16m4(yo + (size_t)(i + 1) * D, __riscv_vfncvt_f_f_w_f16m4(a1, vl), vl);
                __riscv_vse16_v_f16m4(yo + (size_t)(i + 2) * D, __riscv_vfncvt_f_f_w_f16m4(a2, vl), vl);
            } else {
                __riscv_vse32_v_f32m8(acc + (size_t)i * D, a0, vl); __riscv_vse32_v_f32m8(acc + (size_t)(i + 1) * D, a1, vl);
                __riscv_vse32_v_f32m8(acc + (size_t)(i + 2) * D, a2, vl);
            }
        }
        for (; i < n; i++) {
            const float *pr = sc + (size_t)i * S;
            vfloat32m8_t a = j0 == 0 ? __riscv_vfmv_v_f_f32m8(0.0f, vl) : __riscv_vle32_v_f32m8(acc + (size_t)i * D, vl);
            for (int j = j0; j < j1; j++)
                a = __riscv_vfmacc_vf_f32m8(a, pr[j], __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(vb + (size_t)j * D, vl), vl), vl);
            if (last) __riscv_vse16_v_f16m4(yo + (size_t)i * D, __riscv_vfncvt_f_f_w_f16m4(a, vl), vl);
            else __riscv_vse32_v_f32m8(acc + (size_t)i * D, a, vl);
        }
    }
}
typedef struct { mbpi_graph *g; mbpi_op *op; h16 *kt; } hsdpa_ctx;

static void hsdpa_tr(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    hsdpa_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int S = (int)P(1), D = (int)P(2);
    const h16 *k = IN(1);
    if (K1SEL(8)) {      /* k1-envelope: strided vector loads along j (a byte copy, as the scalar loop) */
        for (int64_t b = b0; b < b1; b++)
            for (int d = 0; d < D; d++)
                for (int j = 0; j < S;) {
                    size_t vl = __riscv_vsetvl_e16m4(S - j);
                    __riscv_vse16_v_i16m4((int16_t *)c->kt + ((size_t)b * D + d) * S + j,
                                          __riscv_vlse16_v_i16m4((const int16_t *)k + ((size_t)b * S + j) * D + d, 2 * D, vl), vl);
                    j += (int)vl;
                }
        return;
    }
    for (int64_t b = b0; b < b1; b++)
        for (int j = 0; j < S; j++)
            for (int d = 0; d < D; d++) c->kt[((size_t)b * D + d) * S + j] = k[((size_t)b * S + j) * D + d];
}

static void hsdpa_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    hsdpa_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int S = (int)P(1), D = (int)P(2), nb = (S + 31) / 32;
    const h16 *q = IN(0), *v = IN(2);
    h16 *y = OUT(0);
    float *sc = scratch(1, sizeof(float) * 32 * (size_t)S);
    const float scale = 1.0f / sqrtf((float)D);
    const int pf = sdpa_prof_on();
    const int pv8 = k3_sdpa_pv > 0 && (size_t)D <= __riscv_vsetvlmax_e32m8();
    float *pacc = pv8 && k3_sdpa_pv == 2 ? scratch(6, sizeof(float) * 32 * (size_t)D) : NULL;
    for (int64_t u = u0; u < u1; u++) {
        const int b = (int)(u / nb), i0 = (int)(u % nb) * 32, i1 = i0 + 32 < S ? i0 + 32 : S;
        uint64_t t0 = pf ? sdpa_now() : 0, t1 = 0, t2 = 0;
        hgemm(q + (size_t)b * S * D + (size_t)i0 * D, D, c->kt + (size_t)b * D * S, S, sc, S, 0, i1 - i0, D, S, NULL, 0, 0);
        if (pf) t1 = sdpa_now();
        for (int i = 0; i < i1 - i0; i++) soft_row32(sc + (size_t)i * S, sc + (size_t)i * S, S, scale);
        if (pf) t2 = sdpa_now();
        const h16 *vb = v + (size_t)b * S * D;
        if (pv8) {
            hsdpa_pv_m8(sc, S, D, vb, y + ((size_t)b * S + i0) * D, i1 - i0, k3_sdpa_pv == 2 ? k3_sdpa_jb : 0, pacc);
            if (pf) { const uint64_t t3 = sdpa_now(); g_sdpa_t[1] += t1 - t0; g_sdpa_t[2] += t2 - t1; g_sdpa_t[3] += t3 - t2; }
            continue;
        }
        int ib = 0;
        if (K1SEL(32) && (k3_k1sel & 4))   /* k1-envelope: 6 query rows share each widened V row (per output the same fp32 FMA chain in j order) */
            for (; ib + 6 <= i1 - i0; ib += 6) {
                const float *p0 = sc + (size_t)ib * S, *p1 = p0 + S, *p2 = p1 + S, *p3 = p2 + S, *p4 = p3 + S, *p5 = p4 + S;
                h16 *yo = y + ((size_t)b * S + i0 + ib) * D;
                for (int d0 = 0; d0 < D;) {
                    size_t vl = __riscv_vsetvl_e32m4(D - d0);
                    vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
                    for (int j = 0; j < S; j++) {
                        const vfloat32m4_t vv = ld16(vb + (size_t)j * D + d0, vl);
                        a0 = __riscv_vfmacc_vf_f32m4(a0, p0[j], vv, vl);
                        a1 = __riscv_vfmacc_vf_f32m4(a1, p1[j], vv, vl);
                        a2 = __riscv_vfmacc_vf_f32m4(a2, p2[j], vv, vl);
                        a3 = __riscv_vfmacc_vf_f32m4(a3, p3[j], vv, vl);
                        a4 = __riscv_vfmacc_vf_f32m4(a4, p4[j], vv, vl);
                        a5 = __riscv_vfmacc_vf_f32m4(a5, p5[j], vv, vl);
                    }
                    st16(yo + d0, a0, vl); st16(yo + D + d0, a1, vl); st16(yo + 2 * D + d0, a2, vl);
                    st16(yo + 3 * D + d0, a3, vl); st16(yo + 4 * D + d0, a4, vl); st16(yo + 5 * D + d0, a5, vl);
                    d0 += (int)vl;
                }
            }
        if (K1SEL(32))      /* k1-envelope: 4 query rows share each widened V row (per output the same fp32 FMA chain in j order) */
            for (; ib + 4 <= i1 - i0; ib += 4) {
                const float *p0 = sc + (size_t)ib * S, *p1 = p0 + S, *p2 = p1 + S, *p3 = p2 + S;
                h16 *yo = y + ((size_t)b * S + i0 + ib) * D;
                for (int d0 = 0; d0 < D;) {
                    size_t vl = __riscv_vsetvl_e32m4(D - d0);
                    vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), a1 = a0, a2 = a0, a3 = a0;
                    for (int j = 0; j < S; j++) {
                        const vfloat32m4_t vv = ld16(vb + (size_t)j * D + d0, vl);
                        a0 = __riscv_vfmacc_vf_f32m4(a0, p0[j], vv, vl);
                        a1 = __riscv_vfmacc_vf_f32m4(a1, p1[j], vv, vl);
                        a2 = __riscv_vfmacc_vf_f32m4(a2, p2[j], vv, vl);
                        a3 = __riscv_vfmacc_vf_f32m4(a3, p3[j], vv, vl);
                    }
                    st16(yo + d0, a0, vl); st16(yo + D + d0, a1, vl); st16(yo + 2 * D + d0, a2, vl); st16(yo + 3 * D + d0, a3, vl);
                    d0 += (int)vl;
                }
            }
        for (int i = ib; i < i1 - i0; i++) {
            const float *pr = sc + (size_t)i * S;
            h16 *yo = y + ((size_t)b * S + i0 + i) * D;
            for (int d0 = 0; d0 < D;) {
                size_t vl = __riscv_vsetvl_e32m4(D - d0);
                vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                for (int j = 0; j < S; j++) acc = __riscv_vfmacc_vf_f32m4(acc, pr[j], ld16(vb + (size_t)j * D + d0, vl), vl);
                st16(yo + d0, acc, vl);
                d0 += (int)vl;
            }
        }
        if (pf) { const uint64_t t3 = sdpa_now(); g_sdpa_t[1] += t1 - t0; g_sdpa_t[2] += t2 - t1; g_sdpa_t[3] += t3 - t2; }
    }
}

static void hsdpa_run(mbpi_graph *g, mbpi_op *op)
{
    const int BH = (int)P(0), S = (int)P(1), D = (int)P(2);
    hsdpa_ctx c = {g, op, shared_scratch(2, sizeof(h16) * (size_t)BH * S * D)};
    const uint64_t tt0 = sdpa_prof_on() ? sdpa_now() : 0;
    par(BH, (int64_t)BH * S * D, hsdpa_tr, &c);
    if (tt0) g_sdpa_t[0] += sdpa_now() - tt0;
    const int64_t nu = (int64_t)BH * ((S + 31) / 32);
    if (mbpi_pool_size() == 1) hsdpa_range(&c, 0, nu, 0);
    else mbpi_parallel(nu, 1, hsdpa_range, &c);
}

/* ---- rope_half: widened, the reference's fp32 products and sums in order, one rounding */
static void hrope_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int H = (int)P(1), half = (int)P(2);
    const h16 *in = IN(0), *ct = IN(1), *st = IN(2);
    h16 *out = OUT(0);
    for (int64_t r = r0; r < r1; r++)
        for (int h = 0; h < H; h++) {
            const h16 *x = in + ((size_t)r * H + h) * 2 * half;
            h16 *y = out + ((size_t)r * H + h) * 2 * half;
            for (int j = 0; j < half;) {
                size_t vl = __riscv_vsetvl_e32m4(half - j);
                vfloat32m4_t x1 = ld16(x + j, vl), x2 = ld16(x + half + j, vl);
                vfloat32m4_t cc = ld16(ct + (size_t)r * half + j, vl), ss = ld16(st + (size_t)r * half + j, vl);
                st16(y + j, __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(x1, cc, vl), __riscv_vfmul_vv_f32m4(x2, ss, vl), vl), vl);
                st16(y + half + j, __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(x2, cc, vl), __riscv_vfmul_vv_f32m4(x1, ss, vl), vl), vl);
                j += (int)vl;
            }
        }
}

/* ---- quantize_rows_s8 from a binary16 input: the fp32 kernel's arithmetic on the exact widened values */
/* static-RMM fallbacks (--frm-once 0) in their own functions: a _rm intrinsic makes GCC switch frm around every call
 * in the function that contains it (an fsrm, i.e. a vector pipeline drain, before each call; k3_kernopt10) */
static __attribute__((noinline)) void q8_rmm_hc(int8_t *orow, const h16 *x, const float *ci, int K, float inv)
{
        for (int k = 0; k < K;) {
            size_t vl = __riscv_vsetvl_e32m4(K - k);
            vfloat32m4_t v = __riscv_vfmul_vv_f32m4(ld16(x + k, vl), __riscv_vle32_v_f32m4(ci + k, vl), vl);
            v = __riscv_vfmul_vf_f32m4(v, inv, vl);
            vint32m4_t q = __riscv_vfcvt_x_f_v_i32m4_rm(v, __RISCV_FRM_RMM, vl);
            q = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(q, 127, vl), -127, vl);
            vint16m2_t q16 = __riscv_vnsra_wx_i16m2(q, 0, vl);
            __riscv_vse8_v_i8m1(orow + k, __riscv_vnsra_wx_i8m1(q16, 0, vl), vl);
            k += (int)vl;
        }
}
/* o[k] = q8(src[k] * inv): RMM conversion narrowing to int16 (saturating; NaN -> 32767), max(q, -127), saturating
 * narrow to int8 (shift 0): for every input the reference's clamp(RMM(v) as int32, -127, 127) */
static __attribute__((noinline)) void q8_rmm_s16(int8_t *o, const float *src, int64_t n, float inv)
{
    for (int64_t k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e32m4(n - k);
        vfloat32m4_t v = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(src + k, vl), inv, vl);
        vint16m2_t q16 = __riscv_vfncvt_x_f_w_i16m2_rm(v, __RISCV_FRM_RMM, vl);
        q16 = __riscv_vmax_vx_i16m2(q16, -127, vl);
        __riscv_vse8_v_i8m1(o + k, __riscv_vnclip_wx_i8m1(q16, 0, __RISCV_VXRM_RNU, vl), vl);
        k += (int64_t)vl;
    }
}
static void hqrows_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int K = (int)P(1);
    const h16 *in = IN(0);
    const float *ci = IN(1);
    int8_t *out = OUT(0);
    float *rs = OUT(1);
    for (int64_t m = m0; m < m1; m++) {
        const h16 *x = in + (size_t)m * K;
        size_t vlm = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
        for (int k = 0; k < K;) {
            size_t vl = __riscv_vsetvl_e32m4(K - k);
            vfloat32m4_t v = __riscv_vfmul_vv_f32m4(ld16(x + k, vl), __riscv_vle32_v_f32m4(ci + k, vl), vl);
            vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, __riscv_vfabs_v_f32m4(v, vl), vl);
            k += (int)vl;
        }
        const float amax = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vmax, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
        const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float inv = 1.0f / s;
        rs[m] = s;
        int8_t *orow = k3_lay_row(op, out, K, m);
        if (k3_frm_bits() & 4) k3_q8r_f16c(orow, x, ci, K, inv);
        else if (k3_frm_bits() & 1) {
            float *sb = scratch(7, sizeof(float) * (size_t)K);
            for (int k = 0; k < K;) {
                size_t vl = __riscv_vsetvl_e32m4(K - k);
                vfloat32m4_t v = __riscv_vfmul_vv_f32m4(ld16(x + k, vl), __riscv_vle32_v_f32m4(ci + k, vl), vl);
                __riscv_vse32_v_f32m4(sb + k, __riscv_vfmul_vf_f32m4(v, inv, vl), vl);
                k += (int)vl;
            }
            k3_q8_i32(orow, sb, K);
        } else
        q8_rmm_hc(orow, x, ci, K, inv);
        k3_lay_done(op, out, K, m, P(0));
    }
}

/* ---- im2col (NHWC or NCHW, fp16) + quantize_rows_s8: one pass per output pixel row. The quantize's per-row absmax is
 * a max (exact, order-free) over the KH*KW taps of IC contiguous elements, and every element is quantised with
 * hqrows_range's fp32 operations (x * col_inv, * 1/s, RMM, clamp), so q8 and the row scales are byte-identical
 * to the two separate ops; the fp16 im2col matrix (KH*KW x the input) is not written (except under --check,
 * whose reference rerun of the quantize reads it) and not read back. Fused at prepare time when the
 * quantize is the im2col output's only reader: the im2col op gets impl 4 (k3_rowq_run -> k3_f16_i2cq_run),
 * the quantize op is marked in prep.kpad and returns at once. */
#define I2CQ_MARK (-7177)
extern int k3_check_on;
typedef struct { mbpi_graph *g; mbpi_op *op, *q; } i2cq_ctx;
/* n binary16 elements src -> dst (zeros when src is NULL), vector copies (the source is vector-written; scalar
 * reads of it are slow on the A100) */
static inline void vcopy16(h16 *dst, const h16 *src, int64_t n)
{
    for (int64_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m8(n - i);
        vuint16m8_t v = src ? __riscv_vle16_v_u16m8((const uint16_t *)src + i, vl) : __riscv_vmv_v_x_u16m8(0, vl);
        __riscv_vse16_v_u16m8((uint16_t *)dst + i, v, vl);
        i += (int64_t)vl;
    }
}
/* one row at a time (K < 1024: board, K 576 1.69 ms vs 2.43 ms in the grouped loop below) */
static void i2cq_range1(void *vc, int64_t R0, int64_t R1, int wid)
{
    (void)wid;
    i2cq_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op, *q = c->q;
    const int64_t IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8),
                  PH = P(9), PW = P(10), DH = P(11), DW = P(12), IC = P(0), KK = IC * KH * KW;
    const h16 *x = IN(0);
    const float *ci = mbpi_ptr(g, q->in[1]);
    int8_t *out = mbpi_ptr(g, q->out[0]);
    float *rs = mbpi_ptr(g, q->out[1]);
    h16 *y = k3_check_on ? OUT(0) : NULL;
    /* the pixel's im2col row is gathered into an L1 row buffer (fp16, tap copies as in him2col_range), then
     * quantised contiguously at full vector length (taps of IC = 1 / 3 / 64 would otherwise run short vectors) */
    h16 *row = scratch(4, sizeof(h16) * (size_t)KK + 64);
    float *prod = scratch(5, sizeof(float) * (size_t)KK);
    const int64_t kwic = KW * IC;
    for (int64_t r = R0; r < R1; r++) {
        const int64_t oh = r / OW, ow = r % OW, iw0 = ow * SW - PW;
        h16 *d = row;
        for (int64_t kh = 0; kh < KH; kh++, d += kwic) {
            const int64_t ih = oh * SH - PH + kh * DH;
            if (ih < 0 || ih >= IH) { vcopy16(d, NULL, kwic); continue; }
            if (DW == 1 && iw0 >= 0 && iw0 + KW <= IW) {    /* the KW taps are contiguous in NHWC: one copy */
                vcopy16(d, x + (ih * IW + iw0) * IC, kwic);
                continue;
            }
            for (int64_t kw = 0; kw < KW; kw++) {
                const int64_t iw = iw0 + kw * DW;
                vcopy16(d + kw * IC, iw >= 0 && iw < IW ? x + (ih * IW + iw) * IC : NULL, IC);
            }
        }
        if (y) memcpy(y + r * KK, row, (size_t)KK * 2);
        size_t vlm = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
        for (int64_t k = 0; k < KK;) {
            size_t vl = __riscv_vsetvl_e32m4(KK - k);
            vfloat32m4_t v = __riscv_vfmul_vv_f32m4(ld16(row + k, vl), __riscv_vle32_v_f32m4(ci + k, vl), vl);
            __riscv_vse32_v_f32m4(prod + k, v, vl);          /* x * ci, reloaded by the second pass */
            vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, __riscv_vfabs_v_f32m4(v, vl), vl);
            k += (int64_t)vl;
        }
        const float amax = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vmax, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
        const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float inv = 1.0f / s;
        rs[r] = s;
        int8_t *o = k3_lay_row(q, out, KK, r);
        if (k3_frm_bits() & 4) k3_q8r_f32(o, prod, KK, inv);
        else if (k3_frm_bits() & 1) {
            k3_scale_f32(prod, prod, KK, inv);
            k3_q8_i16(o, prod, KK);
        } else
        q8_rmm_s16(o, prod, KK, inv);
        k3_lay_done(q, out, KK, r, P(3) * P(4));
    }
}


/* --i2cq-batch (k3_kernopt8, X100 auto): i2cq_range1 over batches of rows: each row's gather, x * c products and absmax as
 * there, then the batch's scales s = amax / 127 (1 when amax is not > 0) and 1 / s by vector divisions (the same IEEE
 * operations as the scalar ones), each row scaled in RNE, and one RMM window (k3_q8_rmm) over the batch's contiguous
 * rows instead of one per row: byte-identical. Board (DA-V2 head 1x1 conv, 32-element rows): ~366 cycles per row, mostly
 * the per-row frm pair, vector -> scalar move and two scalar divisions. */
int k3_i2cq_batch = -1;   /* --i2cq-batch 0/1 (-1 auto: X100) */
/* --layout 2 (k3_kernopt9, X100: TM 4, TK 8, MBT 2): k3_q8_rmm over nr rows of K (a multiple of 8) floats, each row's
 * int8 bytes stored as the 8-byte slab pieces of its place in a packed m-block (slab s, row j at 64 s + 8 j: one strided
 * store per conversion chunk), inside one RMM window; the same conversion, max and saturating narrow as k3_q8_rmm */
static inline void q8_rmm_pk(int8_t *pk, const float *v, int64_t K, int nr)
{
    unsigned long t;
    __asm__ volatile("frrm %0\n\tfsrmi 4" : "=r"(t) : : "memory");
    for (int j = 0; j < nr; j++) {
        const float *vj = v + (size_t)j * K;
        int8_t *o = pk + 8 * j;
        int64_t n = K;
        unsigned long vl, sh, v8;
        __asm__ volatile("1:\n\tvsetvli %[vl],%[n],e32,m8,ta,ma\n\tvle32.v v8,(%[v])\n\t"
                         "vsetvli zero,%[vl],e16,m4,ta,ma\n\tvfncvt.x.f.w v24,v8\n\tvmax.vx v24,v24,%[m]\n\t"
                         "vsetvli zero,%[vl],e8,m2,ta,ma\n\tvnclip.wi v0,v24,0\n\t"
                         "srli %[v8],%[vl],3\n\tvsetvli zero,%[v8],e64,m2,ta,ma\n\tvsse64.v v0,(%[o]),%[st]\n\t"
                         "sub %[n],%[n],%[vl]\n\tslli %[sh],%[vl],2\n\tadd %[v],%[v],%[sh]\n\tslli %[sh],%[v8],6\n\tadd %[o],%[o],%[sh]\n\t"
                         "bnez %[n],1b"
                         : [vl] "=&r"(vl), [sh] "=&r"(sh), [v8] "=&r"(v8), [n] "+r"(n), [v] "+r"(vj), [o] "+r"(o)
                         : [m] "r"(-127L), [st] "r"(64L)
                         : "memory", "v0", "v1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v24", "v25", "v26", "v27");
    }
    __asm__ volatile("fsrm %0" : : "r"(t) : "memory");
}
static void i2cq_rangeB(void *vc, int64_t R0, int64_t R1, int wid)
{
    (void)wid;
    i2cq_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op, *q = c->q;
    const int64_t IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8),
                  PH = P(9), PW = P(10), DH = P(11), DW = P(12), IC = P(0), KK = IC * KH * KW;
    const h16 *x = IN(0);
    const float *ci = mbpi_ptr(g, q->in[1]);
    int8_t *out = mbpi_ptr(g, q->out[0]);
    float *rs = mbpi_ptr(g, q->out[1]);
    h16 *y = k3_check_on ? OUT(0) : NULL;
    const int RBm = KK <= 64 ? 32 : KK <= 512 || (q->lay && KK <= 1024) ? 8 : 4;
    h16 *row = scratch(4, sizeof(h16) * (size_t)KK + 64);
    float *prod = scratch(5, sizeof(float) * (size_t)KK * RBm);
    float amx[32];
    const int64_t kwic = KW * IC;
    for (int64_t rb = R0; rb < R1; rb += RBm) {
        const int nb = R1 - rb < RBm ? (int)(R1 - rb) : RBm;
        for (int j = 0; j < nb; j++) {
            const int64_t r = rb + j, oh = r / OW, ow = r % OW, iw0 = ow * SW - PW;
            h16 *d = row;
            for (int64_t kh = 0; kh < KH; kh++, d += kwic) {
                const int64_t ih = oh * SH - PH + kh * DH;
                if (ih < 0 || ih >= IH) { vcopy16(d, NULL, kwic); continue; }
                if (DW == 1 && iw0 >= 0 && iw0 + KW <= IW) { vcopy16(d, x + (ih * IW + iw0) * IC, kwic); continue; }
                for (int64_t kw = 0; kw < KW; kw++) {
                    const int64_t iw = iw0 + kw * DW;
                    vcopy16(d + kw * IC, iw >= 0 && iw < IW ? x + (ih * IW + iw) * IC : NULL, IC);
                }
            }
            if (y) memcpy(y + r * KK, row, (size_t)KK * 2);
            float *pj = prod + (size_t)j * KK;
            size_t vlm = __riscv_vsetvlmax_e32m4();
            vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
            for (int64_t k = 0; k < KK;) {
                size_t vl = __riscv_vsetvl_e32m4(KK - k);
                vfloat32m4_t v = __riscv_vfmul_vv_f32m4(ld16(row + k, vl), __riscv_vle32_v_f32m4(ci + k, vl), vl);
                __riscv_vse32_v_f32m4(pj + k, v, vl);
                vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, __riscv_vfabs_v_f32m4(v, vl), vl);
                k += (int64_t)vl;
            }
            amx[j] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vmax, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
        }
        for (int j = 0; j < nb;) {                         /* s, 1 / s: the scalar code's divisions, vectorised */
            const size_t vl = __riscv_vsetvl_e32m4(nb - j);
            const vfloat32m4_t a = __riscv_vle32_v_f32m4(amx + j, vl);
            const vbool8_t pos = __riscv_vmfgt_vf_f32m4_b8(a, 0.0f, vl);
            const vfloat32m4_t sv = __riscv_vmerge_vvm_f32m4(__riscv_vfmv_v_f_f32m4(1.0f, vl), __riscv_vfdiv_vf_f32m4(a, 127.0f, vl), pos, vl);
            __riscv_vse32_v_f32m4(rs + rb + j, sv, vl);
            __riscv_vse32_v_f32m4(amx + j, __riscv_vfrdiv_vf_f32m4(sv, 1.0f, vl), vl);
            j += (int)vl;
        }
        for (int j = 0; j < nb; j++) k3_scale_f32(prod + (size_t)j * KK, prod + (size_t)j * KK, KK, amx[j]);
        if (q->lay) {                                      /* --layout 2: the batch's rows (whole m-tiles: tile-aligned
                                                              ranges, RBm a multiple of the tile) straight into the
                                                              GEMM's packed A tiles */
            const int mbr = 2 * q->lay_tm;                 /* rows per m-block (MBT 2) */
            if (q->lay_tm == 4 && q->lay_tk == 8 && !(KK & 7)) {   /* X100: bytes straight into the packed m-block (L1), one copy out */
                const size_t mbb = (size_t)KK * 8;
                int8_t *pk = scratch(6, mbb + 64);
                for (int t = 0; t < nb; t += 8) {
                    const int nr = nb - t < 8 ? nb - t : 8;
                    if (nr < 8) memset(pk, 0, mbb);
                    q8_rmm_pk(pk, prod + (size_t)t * KK, KK, nr);
                    int8_t *d = out + (size_t)((rb + t) / 8) * mbb;
                    for (size_t o = 0; o < mbb;) {
                        const size_t vl = __riscv_vsetvl_e8m8(mbb - o);
                        __riscv_vse8_v_i8m8(d + o, __riscv_vle8_v_i8m8(pk + o, vl), vl);
                        o += vl;
                    }
                }
            } else {
            int8_t *qb = scratch(6, (size_t)RBm * KK + 64);
            k3_q8_i16(qb, prod, (int64_t)nb * KK);
            for (int t = 0; t < nb; t += mbr) k3_lay_put_block(q, out, KK, qb + (size_t)t * KK, (rb + t) / mbr, nb - t < mbr ? nb - t : mbr);
            }
        } else
        k3_q8_i16(out + rb * KK, prod, (int64_t)nb * KK);
    }
}

/* per-pixel variant (k3_i2cq_px, default on when the SmoothQuant factors repeat with period IC, as every conv
 * im2col's do): phase 1 forms each input pixel's products x * c (fp32, the same multiply the row loop does) and their
 * absmax once per pixel instead of once per tap; phase 2 takes a row's absmax as the max over its taps' pixel maxima
 * (padding taps are zeros: 0) and quantises the stored products. Same fp32 values and the same max => byte-identical
 * q8 and row scales; per im2col element 6 vector ops instead of 12 plus the tap gather. */
int k3_i2cq_px = 1;                  /* --i2cq-px 0/1 */
int k3_i2px_g = 1;                   /* --i2px-g 0/1 (k3_kernopt10) */
int k3_i2px_b = -1;                  /* --i2px-b -1 auto (A100 TCM ring path) / 0 / 1 (k3_kernopt10) */
static inline int k3_i2px_bat(int ring) { return k3_i2px_b > 0 || (k3_i2px_b < 0 && ring); }
typedef struct { mbpi_graph *g; mbpi_op *op, *q; float *pp; float *pm; int64_t nu; int h16; } i2px_ctx;
static __thread void *i2px_p; static __thread size_t i2px_n;
/* pixels [p0, p1) -> products at dpp[(p - p0) IC], maxima at dpm[p - p0] */
static void i2px_pix_to(i2px_ctx *c, int64_t p0, int64_t p1, float *dpp, float *dpm)
{
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IC = P(0);
    const h16 *x = IN(0);
    const float *ci = mbpi_ptr(g, c->q->in[1]);
    int64_t p = p0;
    if (k3_i2px_g && IC * 4 == (int64_t)__riscv_vsetvlmax_e32m8() && p1 - p0 >= 4) {
        /* --i2px-g (k3_kernopt10): four pixels per e32 m8 group when a pixel is one m2 slice (IC 64 on the A100):
         * one multiply / store / abs over 4 IC values, then each pixel's absmax by a reduction over its m2 slice,
         * stored from the vector register (no vector -> scalar move); same products and maxima: byte-identical */
        static __thread float ci4[1024];
        const size_t vm = (size_t)IC * 4;
        for (int j = 0; j < 4; j++) memcpy(ci4 + j * IC, ci, sizeof(float) * (size_t)IC);
        const vfloat32m8_t vc = __riscv_vle32_v_f32m8(ci4, vm);
        const vfloat32m1_t z = __riscv_vfmv_s_f_f32m1(0.0f, 1);
        for (; p + 4 <= p1; p += 4) {
            vfloat32m8_t v = __riscv_vfmul_vv_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4((const _Float16 *)(x + p * IC), vm), vm), vc, vm);
            __riscv_vse32_v_f32m8(dpp + (p - p0) * IC, v, vm);
            v = __riscv_vfabs_v_f32m8(v, vm);
            float *dm = dpm + (p - p0);
            __riscv_vse32_v_f32m1(dm + 0, __riscv_vfredmax_vs_f32m2_f32m1(__riscv_vget_v_f32m8_f32m2(v, 0), z, (size_t)IC), 1);
            __riscv_vse32_v_f32m1(dm + 1, __riscv_vfredmax_vs_f32m2_f32m1(__riscv_vget_v_f32m8_f32m2(v, 1), z, (size_t)IC), 1);
            __riscv_vse32_v_f32m1(dm + 2, __riscv_vfredmax_vs_f32m2_f32m1(__riscv_vget_v_f32m8_f32m2(v, 2), z, (size_t)IC), 1);
            __riscv_vse32_v_f32m1(dm + 3, __riscv_vfredmax_vs_f32m2_f32m1(__riscv_vget_v_f32m8_f32m2(v, 3), z, (size_t)IC), 1);
        }
    }
    for (; p < p1; p++) {
        const h16 *xp = x + p * IC;
        float *d = dpp + (p - p0) * IC;
        size_t vlm = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
        for (int64_t k = 0; k < IC;) {
            size_t vl = __riscv_vsetvl_e32m4(IC - k);
            vfloat32m4_t v = __riscv_vfmul_vv_f32m4(ld16(xp + k, vl), __riscv_vle32_v_f32m4(ci + k, vl), vl);
            __riscv_vse32_v_f32m4(d + k, v, vl);
            vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, __riscv_vfabs_v_f32m4(v, vl), vl);
            k += (int64_t)vl;
        }
        dpm[p - p0] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vmax, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
    }
}
static void i2px_pix(void *vc, int64_t p0, int64_t p1, int wid)
{
    (void)wid;
    i2px_ctx *c = vc;
    const int64_t IC = c->op->ip[0];
    i2px_pix_to(c, p0, p1, c->pp + p0 * IC, c->pm + p0);
}
/* A100 TCM ring of input-pixel rows (products + maxima) for one worker (i2px_tcm_unit); NULL: the shared arrays */
#define I2PX_RING 8
typedef struct { int64_t ih[I2PX_RING]; float *pp[I2PX_RING], *pm[I2PX_RING]; int n; } i2px_ring;
static inline void i2px_q(int8_t *o, const float *src, int64_t n, float inv)
{
    if (src) { q8_rmm_s16(o, src, n, inv); return; }
    for (int64_t k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e8m1(n - k);
        __riscv_vse8_v_i8m1(o + k, __riscv_vmv_v_x_i8m1(0, vl), vl);
        k += (int64_t)vl;
    }
}
/* scaled products of n elements (zeros for a padding tap) into the row buffer */
static inline void i2px_s(float *d, const float *src, int64_t n, float inv)
{
    if (src) { k3_scale_f32(d, src, n, inv); return; }
    for (int64_t k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e32m8(n - k);
        __riscv_vse32_v_f32m8(d + k, __riscv_vfmv_v_f_f32m8(0.0f, vl), vl);
        k += (int64_t)vl;
    }
}
/* (k1-vipl) --i2px16: the scaled products of n elements from the binary16 source (unit column factors: x * 1.0f = x, so
 * the same fp32 values as i2px_s on the stored products) */
static inline void i2px_s16(float *d, const h16 *src, int64_t n, float inv)
{
    if (!src) { i2px_s(d, NULL, n, inv); return; }
    for (int64_t k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e16m4(n - k);
        __riscv_vse32_v_f32m8(d + k, __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(src + k, vl), vl), inv, vl), vl);
        k += (int64_t)vl;
    }
}
/* phase 1 of --i2px16: pixel maxima only (no products array) */
void k3_f16_pixmax(const h16 *x, int IC, float *pm, int64_t p0, int64_t p1);
static void i2px_pmax(void *vc, int64_t p0, int64_t p1, int wid)
{
    (void)wid;
    i2px_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    k3_f16_pixmax((const h16 *)IN(0), (int)P(0), c->pm, p0, p1);
}
int k3_i2px16 = 0;                   /* (k1-vipl) --i2px16 0/1/-1 auto (K1): unit-factor per-pixel im2cols read the binary16 source */
static void i2px_rows_core(i2px_ctx *c, int64_t R0, int64_t R1, const i2px_ring *rg);
/* K3_I2PX_PH (timing only, wrong outputs): bit 0 no quantize of the rows, bit 1 interior rows without the frm switch,
 * bit 2 no phase 1 in the TCM ring (stale products) */
static int k3_i2px_ph = 0;
static inline void k3_q8r_tri_nf(int8_t *o0, const float *s0, size_t a, int8_t *o1, const float *s1, size_t b,
                                 int8_t *o2, const float *s2, size_t d, float inv)
{
    __asm__ volatile("vsetvli zero,%[a],e32,m8,ta,ma\n\tvle32.v v8,(%[s0])\n\tvfmul.vf v8,v8,%[inv]\n\t"
                     "vsetvli zero,%[b],e32,m8,ta,ma\n\tvle32.v v16,(%[s1])\n\tvfmul.vf v16,v16,%[inv]\n\t"
                     "vsetvli zero,%[d],e32,m8,ta,ma\n\tvle32.v v24,(%[s2])\n\tvfmul.vf v24,v24,%[inv]\n\t"
                     "vsetvli zero,%[a],e16,m4,ta,ma\n\tvfncvt.x.f.w v0,v8\n\tvmax.vx v0,v0,%[m]\n\t"
                     "vsetvli zero,%[a],e8,m2,ta,ma\n\tvnclip.wi v4,v0,0\n\tvse8.v v4,(%[o0])\n\t"
                     "vsetvli zero,%[b],e16,m4,ta,ma\n\tvfncvt.x.f.w v0,v16\n\tvmax.vx v0,v0,%[m]\n\t"
                     "vsetvli zero,%[b],e8,m2,ta,ma\n\tvnclip.wi v4,v0,0\n\tvse8.v v4,(%[o1])\n\t"
                     "vsetvli zero,%[d],e16,m4,ta,ma\n\tvfncvt.x.f.w v0,v24\n\tvmax.vx v0,v0,%[m]\n\t"
                     "vsetvli zero,%[d],e8,m2,ta,ma\n\tvnclip.wi v4,v0,0\n\tvse8.v v4,(%[o2])"
                     :
                     : [a] "r"(a), [b] "r"(b), [d] "r"(d), [s0] "r"(s0), [s1] "r"(s1), [s2] "r"(s2), [inv] "f"(inv),
                       [m] "r"(-127L), [o0] "r"(o0), [o1] "r"(o1), [o2] "r"(o2)
                     : K3_Q8R_CLOB);
}
/* k3_q8r_tri with the clamp to -127 after the saturating narrow to int8 (e8 vmax: half the i16 vmax's bytes):
 * max(-127, sat8(v)) = sat8(max(-127, v)) for every int16 v, so the same bytes. --i2px-nc 0/1 (k3_kernopt10) */
int k3_i2px_nc = 1;
int k3_i2px_il = 1;                  /* --i2px-il 0/1 (k3_kernopt10): tight loop over an image row's interior rows */
static inline void k3_q8r_tri2(int8_t *o0, const float *s0, size_t a, int8_t *o1, const float *s1, size_t b,
                               int8_t *o2, const float *s2, size_t d, float inv)
{
    unsigned long t;
    __asm__ volatile("vsetvli zero,%[a],e32,m8,ta,ma\n\tvle32.v v8,(%[s0])\n\tvfmul.vf v8,v8,%[inv]\n\t"
                     "vsetvli zero,%[b],e32,m8,ta,ma\n\tvle32.v v16,(%[s1])\n\tvfmul.vf v16,v16,%[inv]\n\t"
                     "vsetvli zero,%[d],e32,m8,ta,ma\n\tvle32.v v24,(%[s2])\n\tvfmul.vf v24,v24,%[inv]\n\t"
                     "frrm %[t]\n\tfsrmi 4\n\t"
                     "vsetvli zero,%[a],e16,m4,ta,ma\n\tvfncvt.x.f.w v0,v8\n\t"
                     "vsetvli zero,%[b],e16,m4,ta,ma\n\tvfncvt.x.f.w v4,v16\n\t"
                     "vsetvli zero,%[d],e16,m4,ta,ma\n\tvfncvt.x.f.w v8,v24\n\t"
                     "fsrm %[t]\n\t"
                     "vsetvli zero,%[a],e8,m2,ta,ma\n\tvnclip.wi v16,v0,0\n\tvmax.vx v16,v16,%[m]\n\tvse8.v v16,(%[o0])\n\t"
                     "vsetvli zero,%[b],e8,m2,ta,ma\n\tvnclip.wi v18,v4,0\n\tvmax.vx v18,v18,%[m]\n\tvse8.v v18,(%[o1])\n\t"
                     "vsetvli zero,%[d],e8,m2,ta,ma\n\tvnclip.wi v20,v8,0\n\tvmax.vx v20,v20,%[m]\n\tvse8.v v20,(%[o2])"
                     : [t] "=&r"(t)
                     : [a] "r"(a), [b] "r"(b), [d] "r"(d), [s0] "r"(s0), [s1] "r"(s1), [s2] "r"(s2), [inv] "f"(inv),
                       [m] "r"(-127L), [o0] "r"(o0), [o1] "r"(o1), [o2] "r"(o2)
                     : K3_Q8R_CLOB);
}
static void i2px_rows(void *vc, int64_t R0, int64_t R1, int wid)
{
    (void)wid;
    i2px_rows_core(vc, R0, R1, NULL);
}
static void i2px_rows_core(i2px_ctx *c, int64_t R0, int64_t R1, const i2px_ring *rg)
{
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op, *q = c->q;
    const int64_t IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8),
                  PH = P(9), PW = P(10), DH = P(11), DW = P(12), IC = P(0), KK = IC * KH * KW;
    const h16 *x = IN(0);
    int8_t *out = mbpi_ptr(g, q->out[0]);
    float *rs = mbpi_ptr(g, q->out[1]);
    h16 *y = k3_check_on ? OUT(0) : NULL;
    const float *pp = c->pp, *pm = c->pm;
#define PPX(ih, iw) (rg ? rg->pp[(ih) % rg->n] + (iw) * IC : pp + ((ih) * IW + (iw)) * IC)
#define PMX(ih, iw) (rg ? rg->pm[(ih) % rg->n][iw] : pm[(ih) * IW + (iw)])
    const int64_t kwic = KW * IC;
    /* per output image row: the KH input rows' product / maxima bases (NULL outside the image), and the column
     * maxima cm[iw] = max over the KH rows (max is exact and order-free: the same amax as tap by tap) */
    const float *rpp[16], *rpm[16];
    /* --i2px-b (k3_kernopt10): per output image row, the column maxima, the row maxima, the row scales s = amax / 127
     * (1 for amax 0) and inv = 1 / s by vector ops over the OW rows (the same IEEE divisions and an order-free max:
     * byte-identical) instead of 3 scalar maxima and two dependent scalar divisions per row */
    const int64_t bpad = PW > (KW - 1) * DW ? PW : (KW - 1) * DW;
    const int bat = k3_i2px_bat(rg != NULL) && KH <= 16 && bpad <= 16 && OW <= 4096;
    float *cm = KH <= 16 ? scratch(5, sizeof(float) * (size_t)(IW + 1 + (bat ? 2 * bpad + 3 * OW + 16 : 0))) : NULL;
    float *cmz = bat ? cm : NULL, *bs = NULL, *bi = NULL;
    if (bat) {
        cm = cmz + bpad;                                    /* cmz: cm with bpad zeros on either side */
        bs = cmz + IW + 2 * bpad + 16; bi = bs + OW;
        for (int64_t j = 0; j < bpad; j++) { cmz[j] = 0.0f; cm[IW + j] = 0.0f; }
    }
    int64_t coh = -1;
    const int il = k3_i2px_il && bat && cm && KH == 3 && DW == 1 && !y && !k3_i2px_ph && k3_i2px_nc && (k3_frm_bits() & 4) &&
                   kwic <= (int64_t)__riscv_vsetvlmax_e32m8();
    const int64_t owlo = (PW + SW - 1) / SW, owhi0 = IW - KW + PW >= 0 ? (IW - KW + PW) / SW + 1 : 0, owhi = owhi0 < OW ? owhi0 : OW;
    int64_t oh_ = R0 / OW, ow_ = R0 % OW - 1;              /* row -> (oh, ow) by counting, not two divisions */
    for (int64_t r = R0; r < R1; r++) {
        if (++ow_ == OW) { ow_ = 0; oh_++; }
        if (k3_i2px_ph & 64) continue;                     /* timing: no per-row work */
        const int64_t oh = oh_, ow = ow_, iw0 = ow * SW - PW;
        float amax = 0.0f;
        if (cm) {
            if (oh != coh) {
                coh = oh;
                for (int64_t kh = 0; kh < KH; kh++) {
                    const int64_t ih = oh * SH - PH + kh * DH;
                    const int in = ih >= 0 && ih < IH;
                    rpp[kh] = in ? PPX(ih, 0) : NULL;
                    rpm[kh] = in ? (rg ? rg->pm[ih % rg->n] : pm + ih * IW) : NULL;
                }
                if (bat && (k3_i2px_ph & 128)) ;               /* timing: no per-image-row batch */
                else if (bat) {
                    for (int64_t iw = 0; iw < IW;) {
                        const size_t vl = __riscv_vsetvl_e32m4(IW - iw);
                        vfloat32m4_t m = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                        for (int64_t kh = 0; kh < KH; kh++) if (rpm[kh]) m = __riscv_vfmax_vv_f32m4(m, __riscv_vle32_v_f32m4(rpm[kh] + iw, vl), vl);
                        __riscv_vse32_v_f32m4(cm + iw, m, vl);
                        iw += (int64_t)vl;
                    }
                    /* row maxima (taps outside the image read the zero pads), scales and inverses for the OW rows */
                    for (int64_t w = 0; w < OW;) {
                        const size_t vl = __riscv_vsetvl_e32m4(OW - w);
                        vfloat32m4_t m = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                        const float *b0 = cm + w * SW - PW;
                        for (int64_t kw = 0; kw < KW; kw++)
                            m = __riscv_vfmax_vv_f32m4(m, SW == 1 ? __riscv_vle32_v_f32m4(b0 + kw * DW, vl)
                                                                  : __riscv_vlse32_v_f32m4(b0 + kw * DW, SW * 4, vl), vl);
                        vbool8_t pos = __riscv_vmfgt_vf_f32m4_b8(m, 0.0f, vl);
                        vfloat32m4_t sv = __riscv_vfmerge_vfm_f32m4(__riscv_vfmv_v_f_f32m4(0.0f, vl), 1.0f, __riscv_vmnot_m_b8(pos, vl), vl);
                        sv = __riscv_vfdiv_vf_f32m4_mu(pos, sv, m, 127.0f, vl);
                        __riscv_vse32_v_f32m4(bs + w, sv, vl);
                        __riscv_vse32_v_f32m4(bi + w, __riscv_vfrdiv_vf_f32m4(sv, 1.0f, vl), vl);
                        w += (int64_t)vl;
                    }
                } else
                for (int64_t iw = 0; iw < IW; iw++) {
                    float m = 0.0f;
                    for (int64_t kh = 0; kh < KH; kh++) if (rpm[kh]) { const float v = rpm[kh][iw]; m = v > m ? v : m; }
                    cm[iw] = m;
                }
            }
            if (il && ow >= owlo && ow < owhi && rpp[0] && rpp[1] && rpp[2]) {
                /* --i2px-il (k3_kernopt10): the interior rows of this image row in one tight loop (same scales,
                 * the same k3_q8r_tri2 per row as below: byte-identical; no per-row branch chain) */
                int64_t n = owhi - ow; if (n > R1 - r) n = R1 - r;
                const int64_t st = SW * IC;
                const float *b0 = rpp[0] + iw0 * IC, *b1 = rpp[1] + iw0 * IC, *b2 = rpp[2] + iw0 * IC;
                for (int64_t i = 0; i < n; i++, b0 += st, b1 += st, b2 += st) {
                    rs[r + i] = bs[ow + i];
                    int8_t *o = q->lay ? k3_lay_row(q, out, KK, r + i) : out + (r + i) * KK;
                    k3_q8r_tri2(o, b0, (size_t)kwic, o + kwic, b1, (size_t)kwic, o + 2 * kwic, b2, (size_t)kwic, bi[ow + i]);
                    if (q->lay) k3_lay_done(q, out, KK, r + i, P(3) * P(4));
                }
                r += n - 1; ow_ += n - 1;
                continue;
            }
            if (bat) goto have_s;
            for (int64_t kw = 0; kw < KW; kw++) {
                const int64_t iw = iw0 + kw * DW;
                if (iw >= 0 && iw < IW) { const float m = cm[iw]; amax = m > amax ? m : amax; }
            }
        } else
        for (int64_t kh = 0; kh < KH; kh++) {
            const int64_t ih = oh * SH - PH + kh * DH;
            if (ih < 0 || ih >= IH) continue;
            for (int64_t kw = 0; kw < KW; kw++) {
                const int64_t iw = iw0 + kw * DW;
                if (iw >= 0 && iw < IW) { const float m = PMX(ih, iw); amax = m > amax ? m : amax; }
            }
        }
        float s, inv;
        if (0) { have_s: if (k3_i2px_ph & 1024) { s = 1.0f; inv = 1.0f; } else { s = bs[ow]; inv = bi[ow]; } }
        else { s = amax > 0.0f ? amax / 127.0f : 1.0f; inv = 1.0f / s; }
        if (!(k3_i2px_ph & 256)) rs[r] = s;
        int8_t *o = (k3_i2px_ph & 512) ? out + r * KK : k3_lay_row(q, out, KK, r);
        if (k3_i2px_ph & 2048) continue;
        if (y)                              /* --check: the im2col matrix for the quantize's reference rerun */
            for (int64_t kh = 0; kh < KH; kh++) {
                const int64_t ih = oh * SH - PH + kh * DH;
                h16 *d = y + r * KK + kh * kwic;
                for (int64_t kw = 0; kw < KW; kw++) {
                    const int64_t iw = iw0 + kw * DW;
                    vcopy16(d + kw * IC, ih >= 0 && ih < IH && iw >= 0 && iw < IW ? x + (ih * IW + iw) * IC : NULL, IC);
                }
            }
        if (k3_i2px_ph & 1) { k3_lay_done(q, out, KK, r, P(3) * P(4)); continue; }   /* timing: no quantize */
        if (k3_i2px_ph & 8) { static __thread int8_t sink[4096] __attribute__((aligned(64))); if (KK <= 4096) o = sink; }  /* timing: rows to an L1 sink */
        if ((k3_frm_bits() & 4) && cm && KH == 3 && DW == 1 && iw0 >= 0 && iw0 + KW <= IW && rpp[0] && rpp[1] && rpp[2] &&
            kwic <= (int64_t)__riscv_vsetvlmax_e32m8() && k3_i2px_nc) {      /* --i2px-nc: the int8 clamp after the narrow */
            k3_q8r_tri2(o, rpp[0] + iw0 * IC, (size_t)kwic, o + kwic, rpp[1] + iw0 * IC, (size_t)kwic,
                        o + 2 * kwic, rpp[2] + iw0 * IC, (size_t)kwic, inv);
        } else
        if ((k3_frm_bits() & 4) && cm && KH == 3 && DW == 1 && iw0 >= 0 && iw0 + KW <= IW && rpp[0] && rpp[1] && rpp[2] &&
            kwic <= (int64_t)__riscv_vsetvlmax_e32m8() && (k3_i2px_ph & 2)) {     /* timing: no frm switch */
            k3_q8r_tri_nf(o, rpp[0] + iw0 * IC, (size_t)kwic, o + kwic, rpp[1] + iw0 * IC, (size_t)kwic,
                          o + 2 * kwic, rpp[2] + iw0 * IC, (size_t)kwic, inv);
        } else
        if ((k3_frm_bits() & 4) && cm && KH == 3 && DW == 1 && iw0 >= 0 && iw0 + KW <= IW && rpp[0] && rpp[1] && rpp[2] &&
            kwic <= (int64_t)__riscv_vsetvlmax_e32m8()) {      /* interior 3-row window: one batch, one frm switch */
            k3_q8r_tri(o, rpp[0] + iw0 * IC, (size_t)kwic, o + kwic, rpp[1] + iw0 * IC, (size_t)kwic,
                       o + 2 * kwic, rpp[2] + iw0 * IC, (size_t)kwic, inv);
        } else if (k3_frm_bits() & 4) {           /* segments (output, products or NULL, length), converted in pairs */
            int8_t *so[64]; const float *ss[64]; int64_t sn[64]; int ns = 0;
            int8_t *oq = o;
            for (int64_t kh = 0; kh < KH; kh++, oq += kwic) {
                const int64_t ih = oh * SH - PH + kh * DH;
                if (ih < 0 || ih >= IH) { memset(oq, 0, (size_t)kwic); continue; }
                if (DW == 1 && iw0 >= 0 && iw0 + KW <= IW) { so[ns] = oq; ss[ns] = PPX(ih, iw0); sn[ns++] = kwic; continue; }
                for (int64_t kw = 0; kw < KW; kw++) {
                    const int64_t iw = iw0 + kw * DW;
                    if (iw >= 0 && iw < IW) { so[ns] = oq + kw * IC; ss[ns] = PPX(ih, iw); sn[ns++] = IC; }
                    else memset(oq + kw * IC, 0, (size_t)IC);
                }
            }
            const int64_t vm = (int64_t)__riscv_vsetvlmax_e32m8();
            int j = 0; int64_t off = 0;           /* walk the segments in VLMAX pieces, two pieces per batch */
            while (j < ns) {
                int8_t *o0 = so[j] + off; const float *s0 = ss[j] + off;
                size_t a = (size_t)(sn[j] - off < vm ? sn[j] - off : vm);
                off += (int64_t)a; if (off == sn[j]) { j++; off = 0; }
                int8_t *o1 = o0; const float *s1 = s0; size_t b = 0;
                if (j < ns) {
                    o1 = so[j] + off; s1 = ss[j] + off;
                    b = (size_t)(sn[j] - off < vm ? sn[j] - off : vm);
                    off += (int64_t)b; if (off == sn[j]) { j++; off = 0; }
                }
                k3_q8r_pair(o0, s0, a, o1, s1, b, inv);
            }
        } else if (!(k3_frm_bits() & 1)) {
            int8_t *oq = o;
            for (int64_t kh = 0; kh < KH; kh++, oq += kwic) {
                const int64_t ih = oh * SH - PH + kh * DH;
                if (ih < 0 || ih >= IH) { i2px_q(oq, NULL, kwic, inv); continue; }
                if (DW == 1 && iw0 >= 0 && iw0 + KW <= IW) { i2px_q(oq, PPX(ih, iw0), kwic, inv); continue; }
                for (int64_t kw = 0; kw < KW; kw++) {
                    const int64_t iw = iw0 + kw * DW;
                    i2px_q(oq + kw * IC, iw >= 0 && iw < IW ? PPX(ih, iw) : NULL, IC, inv);
                }
            }
        }
        float *sb = (k3_frm_bits() & 5) == 1 ? scratch(7, sizeof(float) * (size_t)KK) : NULL, *o0 = sb;
        float *o_ = sb;
        for (int64_t kh = 0; kh < KH && (k3_frm_bits() & 5) == 1; kh++, o_ += kwic) {
            const int64_t ih = oh * SH - PH + kh * DH;
            if (ih < 0 || ih >= IH) { i2px_s(o_, NULL, kwic, inv); continue; }
            if (c->h16) {                       /* --i2px16: from the binary16 source */
                if (DW == 1 && iw0 >= 0 && iw0 + KW <= IW) { i2px_s16(o_, x + (ih * IW + iw0) * IC, kwic, inv); continue; }
                for (int64_t kw = 0; kw < KW; kw++) {
                    const int64_t iw = iw0 + kw * DW;
                    i2px_s16(o_ + kw * IC, iw >= 0 && iw < IW ? x + (ih * IW + iw) * IC : NULL, IC, inv);
                }
                continue;
            }
            if (DW == 1 && iw0 >= 0 && iw0 + KW <= IW) { i2px_s(o_, PPX(ih, iw0), kwic, inv); continue; }
            for (int64_t kw = 0; kw < KW; kw++) {
                const int64_t iw = iw0 + kw * DW;
                i2px_s(o_ + kw * IC, iw >= 0 && iw < IW ? PPX(ih, iw) : NULL, IC, inv);
            }
        }
        if ((k3_frm_bits() & 5) == 1) {
            k3_q8_i16(o, o0, KK);
        }
        k3_lay_done(q, out, KK, r, P(3) * P(4));
    }
#undef PPX
#undef PMX
}
/* A100: each worker takes a contiguous range of output image rows and keeps the input-pixel rows it needs (products
 * + maxima, computed once per worker; 2 halo rows per range boundary recomputed) in a ring in its own TCM block:
 * phase 2 reads the products from TCM (35-39 GB/s per core, not through the cluster-shared vector-load path that
 * the shared array's L2 reads contend on: board, ViPlanner op 6 phase 2 alone 1156 cycles per 576-value row).
 * Same values, same order of operations: byte-identical. --i2px-tcm 0/1 */
int k3_i2px_tcm = 1;
int8_t *k3_tcm_get(void);
static __thread float *i2px_heap; static __thread size_t i2px_heap_n;
static __thread float *i2px_pmh; static __thread size_t i2px_pmh_n;
static void i2px_tcm_unit(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    i2px_ctx *c = vc;
    mbpi_op *op = c->op;
    const int64_t IH = P(1), IW = P(2), OH = P(3), OW = P(4), KH = P(5), SH = P(7), PH = P(9), DH = P(11), IC = P(0);
    const int64_t nu = c->nu, span = (KH - 1) * DH + 1, n = span + SH;
    const size_t rowf = (size_t)IW * (size_t)(IC + 1);
    float *base = (float *)k3_tcm_get();
    if (!base || rowf * 4 * (size_t)n > (size_t)0x60000) {
        if (i2px_heap_n < rowf * 4 * (size_t)n) { free(i2px_heap); i2px_heap_n = rowf * 4 * (size_t)n; i2px_heap = aligned_alloc(64, (i2px_heap_n + 63) & ~(size_t)63); }
        base = i2px_heap;
    }
    if (k3_i2px_ph & 16) return;                                   /* timing: dispatch only */
    i2px_ring rg;
    rg.n = (int)n;
    /* products in TCM (vector reads), maxima in the heap (the amax loop reads them with scalar loads, which are
     * uncached on TCM: 6-9 ns each) */
    const size_t pmn = (size_t)IW * (size_t)n;
    if (i2px_pmh_n < pmn) { free(i2px_pmh); i2px_pmh_n = pmn; i2px_pmh = aligned_alloc(64, (pmn * 4 + 63) & ~(size_t)63); }
    for (int k = 0; k < (int)n; k++) { rg.ih[k] = -1; rg.pp[k] = base + (size_t)k * rowf; rg.pm[k] = base == i2px_heap ? rg.pp[k] + (size_t)IW * IC : i2px_pmh + (size_t)k * IW; }
    for (int64_t u = u0; u < u1; u++) {
        const int64_t oh0 = u * OH / nu, oh1 = (u + 1) * OH / nu;
        for (int64_t oh = oh0; oh < oh1; oh++) {
            for (int64_t kh = 0; kh < KH; kh++) {
                const int64_t ih = oh * SH - PH + kh * DH;
                if (ih < 0 || ih >= IH || rg.ih[ih % n] == ih) continue;
                if (!(k3_i2px_ph & 4) || rg.ih[ih % n] < 0)
                i2px_pix_to(c, ih * IW, (ih + 1) * IW, rg.pp[ih % n], rg.pm[ih % n]);
                rg.ih[ih % n] = ih;
            }
            if (!(k3_i2px_ph & 32)) i2px_rows_core(c, oh * OW, (oh + 1) * OW, &rg);   /* timing: phase 1 only */
        }
    }
}
static __thread i2px_ctx i2px_keep;
static void i2px_prod(void *vc, int64_t r0, int64_t r1) { i2px_rows(vc, r0, r1, 0); }
/* the factors repeat with period IC (checked once per op; exact compare) */
static int i2px_ok(mbpi_graph *g, mbpi_op *op, mbpi_op *q)
{
    if (op->i2px) return op->i2px > 0;
    /* phase 1 visits every input pixel once: worth it when a pixel feeds >= 4 rows on average (KH KW >= 4 SH SW;
     * board: 1x1 / stride-2 3x3 convs 0.8-3x slower per pixel, stride-1 3x3 -23 %) */
    if (P(5) * P(6) < 4 * P(7) * P(8)) { op->i2px = -1; return 0; }
    /* and the pixels are wide enough for the per-pixel pass (an RGB / depth stem's IC 1 / 3 would run one-element
     * vectors and a reduction per pixel: the row gather of i2cq_range1 is cheaper) */
    if (P(0) < 16) { op->i2px = -1; return 0; }
    const int64_t IC = P(0), KK = IC * P(5) * P(6);
    const float *ci = mbpi_ptr(g, q->in[1]);
    int ok = q->nin > 1 && ci != NULL;
    for (int64_t k = IC; ok && k < KK; k++) ok = memcmp(&ci[k], &ci[k - IC], 4) == 0;
    int ones = ok;                              /* (k1-vipl) every factor exactly 1.0f: products = x (--i2px16) */
    for (int64_t k = 0; ones && k < IC; k++) ones = ci[k] == 1.0f;
    op->i2px = ok ? (ones ? 2 : 1) : -1;
    return ok;
}

static void i2cq_range(void *vc, int64_t R0, int64_t R1, int wid)
{
    (void)wid;
    i2cq_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op, *q = c->q;
    const int64_t IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8),
                  PH = P(9), PW = P(10), DH = P(11), DW = P(12), IC = P(0), KK = IC * KH * KW;
    const h16 *x = IN(0);
    const float *ci = mbpi_ptr(g, q->in[1]);
    int8_t *out = mbpi_ptr(g, q->out[0]);
    float *rs = mbpi_ptr(g, q->out[1]);
    h16 *y = k3_check_on ? OUT(0) : NULL;
    /* the pixel's im2col row is gathered into an L1 row buffer (fp16, tap copies as in him2col_range), then
     * quantised contiguously at full vector length (taps of IC = 1 / 3 / 64 would otherwise run short vectors) */
    h16 *row = scratch(4, sizeof(h16) * (size_t)KK * 4 + 64);
    float *prod = scratch(5, sizeof(float) * (size_t)KK * 4);
    const int64_t kwic = KW * IC;
    /* rows in groups of 4: the four reductions' vector -> scalar reads (a pipeline drain each on the A100)
     * follow the four first passes; every row keeps its own operations (byte-identical) */
    /* rows grouped by 4 for K >= 1024 only (board, 8 A100: K 1152 978 -> 840 us, K 576 1.70 -> 1.95 ms) */
    const int grp = 4;
    for (int64_t r0 = R0; r0 < R1; r0 += grp) {
        const int nr = R1 - r0 < grp ? (int)(R1 - r0) : grp;
        vfloat32m1_t red0, red1, red2, red3;
        red0 = red1 = red2 = red3 = __riscv_vfmv_s_f_f32m1(0.0f, 1);
        for (int j = 0; j < nr; j++) {
            const int64_t r = r0 + j, oh = r / OW, ow = r % OW, iw0 = ow * SW - PW;
            h16 *rowj = row + (size_t)j * KK, *d = rowj;
            float *pj = prod + (size_t)j * KK;
            if (P(13) != 1) {                                  /* NCHW source: row order [ic][kh][kw] */
                for (int64_t ic = 0; ic < IC; ic++)
                    for (int64_t kh = 0; kh < KH; kh++, d += KW) {
                        const int64_t ih = oh * SH - PH + kh * DH;
                        const h16 *xr = x + (ic * IH + ih) * IW;
                        if (ih < 0 || ih >= IH) { vcopy16(d, NULL, KW); continue; }
                        if (DW == 1 && iw0 >= 0 && iw0 + KW <= IW) { vcopy16(d, xr + iw0, KW); continue; }
                        for (int64_t kw = 0; kw < KW; kw++) {
                            const int64_t iw = iw0 + kw * DW;
                            vcopy16(d + kw, iw >= 0 && iw < IW ? xr + iw : NULL, 1);
                        }
                    }
            } else
            for (int64_t kh = 0; kh < KH; kh++, d += kwic) {
                const int64_t ih = oh * SH - PH + kh * DH;
                if (ih < 0 || ih >= IH) { vcopy16(d, NULL, kwic); continue; }
                if (DW == 1 && iw0 >= 0 && iw0 + KW <= IW) {    /* the KW taps are contiguous in NHWC: one copy */
                    vcopy16(d, x + (ih * IW + iw0) * IC, kwic);
                    continue;
                }
                for (int64_t kw = 0; kw < KW; kw++) {
                    const int64_t iw = iw0 + kw * DW;
                    vcopy16(d + kw * IC, iw >= 0 && iw < IW ? x + (ih * IW + iw) * IC : NULL, IC);
                }
            }
            if (y) memcpy(y + r * KK, rowj, (size_t)KK * 2);
            size_t vlm = __riscv_vsetvlmax_e32m4();
            vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
            for (int64_t k = 0; k < KK;) {
                size_t vl = __riscv_vsetvl_e32m4(KK - k);
                vfloat32m4_t v = __riscv_vfmul_vv_f32m4(ld16(rowj + k, vl), __riscv_vle32_v_f32m4(ci + k, vl), vl);
                __riscv_vse32_v_f32m4(pj + k, v, vl);            /* x * ci, reloaded by the second pass */
                vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, __riscv_vfabs_v_f32m4(v, vl), vl);
                k += (int64_t)vl;
            }
            vfloat32m1_t rd = __riscv_vfredmax_vs_f32m4_f32m1(vmax, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm);
            if (j == 0) red0 = rd; else if (j == 1) red1 = rd; else if (j == 2) red2 = rd; else red3 = rd;
        }
        float amx[4];
        amx[0] = __riscv_vfmv_f_s_f32m1_f32(red0);
        amx[1] = __riscv_vfmv_f_s_f32m1_f32(red1);
        amx[2] = __riscv_vfmv_f_s_f32m1_f32(red2);
        amx[3] = __riscv_vfmv_f_s_f32m1_f32(red3);
        for (int j = 0; j < nr; j++) {
            const int64_t r = r0 + j;
            const float amax = amx[j];
            const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
            const float inv = 1.0f / s;
            rs[r] = s;
            int8_t *o = out + r * KK;
            const float *pj = prod + (size_t)j * KK;
            q8_rmm_s16(o, pj, KK, inv);
        }
    }
}

int k3_i2cq_grp = 0;      /* K3_I2CQ_GRP=1: 4-row groups for K >= 1024 (board: slower in-model, op 180 0.9 -> 2.9 ms) */
/* ---- small-IC NCHW stem (an RGB / depth image's first conv: IC <= 4, stride 1 or 2): im2col + quantize vectorised
 * across output pixels. Per output image row and chunk of V output pixels:
 *   amax = max over ic of |c_ic| x (max over the window of |x|), by monotonicity of the fp32 multiply equal to the
 *          reference's max over the row of |x c| (the SmoothQuant factor of a column depends on ic only: checked);
 *   s = amax / 127 (1 when 0), inv = 1 / s as vectors (IEEE division, as the scalar path);
 *   for every column k = (ic, kh, kw): (x c_k) inv in fp32 RNE for the V pixels, then one RMM switch for the chunk;
 *   the int8 columns leave with strided stores (stride K) into row-major rows.
 * Same operations per element as hqrows_range: byte-identical. Inputs are read through per-row stride phases (SW
 * deinterleaved copies, zero margins) so every load is unit-stride. --i2cs 0/1 */
int k3_i2cs = 1;
int k3_i2cs_zip = 1;          /* --i2cs-zip 0/1 */
#ifndef K3_NO_IME
__asm__(".macro k3_vpack8 vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (0<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x33<<25))\n"
        ".endm\n");
#define ZIP8(d, a, b) __asm__ volatile("k3_vpack8 %0, %1, %2" : "=&vr"(d) : "vr"(a), "vr"(b))
#endif
static void him2col_range(void *vc, int64_t R0, int64_t R1, int wid);
static int i2cs_shape_ok(const mbpi_op *op)
{
    return op->ip[13] == 0 && op->ip[0] >= 1 && op->ip[0] <= 4 && op->ip[7] >= 1 && op->ip[7] <= 2 && op->ip[8] >= 1 &&
           op->ip[8] <= 2 && op->ip[11] == 1 && op->ip[12] == 1 && op->ip[5] * op->ip[6] <= 64 && op->ip[4] >= 16;
}
static int i2cs_ok(mbpi_graph *g, mbpi_op *op, mbpi_op *q)
{
    if (op->i2px) return op->i2px == 2;
    const int64_t IC = P(0), T = P(5) * P(6);
    const float *ci = mbpi_ptr(g, q->in[1]);
    int ok = q->nin > 1 && ci && i2cs_shape_ok(op) && !q->lay;
    for (int64_t ic = 0; ok && ic < IC; ic++)
        for (int64_t t = 1; ok && t < T; t++) ok = memcmp(&ci[ic * T + t], &ci[ic * T], 4) == 0;
    op->i2px = ok ? 2 : -1;
    return ok;
}
typedef struct { mbpi_graph *g; mbpi_op *op, *q; } i2cs_ctx;
static void i2cs_range(void *vc, int64_t oh0, int64_t oh1, int wid)
{
    (void)wid;
    i2cs_ctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op, *q = c->q;
    const int64_t IC = P(0), IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8),
                  PH = P(9), PW = P(10), T = KH * KW, K = IC * T;
    const h16 *x = IN(0);
    const float *ci = mbpi_ptr(g, q->in[1]);
    int8_t *out = mbpi_ptr(g, q->out[0]);
    float *rs = mbpi_ptr(g, q->out[1]);
    h16 *y = k3_check_on ? OUT(0) : NULL;
    const int64_t V = (int64_t)__riscv_vsetvlmax_e32m4();
    /* phases: for (ic, kh) and phase f < SW, element j = x[ic][ih][j SW + f - PW] (0 outside), j < OW + KW */
    const int64_t PL = OW + KW + 2;
    float *ph = scratch(5, sizeof(float) * (size_t)(IC * KH * SW * PL));
    float *buf = scratch(7, sizeof(float) * (size_t)(K * V));
    int8_t *qb = (int8_t *)scratch(4, (size_t)(K * V) + 64);
    float *va = scratch(6, sizeof(float) * (size_t)(3 * V));
    float *vam = va, *vs = va + V, *vinv = va + 2 * V;
    for (int64_t oh = oh0; oh < oh1; oh++) {
        /* vector-built phases (the input is vector-written: scalar reads of it are slow on the A100): the row is
         * copied into a zero-padded half buffer, then split into SW phases (u32 pairs -> narrowing shifts) and widened */
        const int64_t PADN = PL * SW + 8;
        uint16_t *pad = (uint16_t *)scratch(3, sizeof(uint16_t) * (size_t)PADN + 64);
        for (int64_t ic = 0; ic < IC; ic++)
            for (int64_t kh = 0; kh < KH; kh++) {
                const int64_t ih = oh * SH - PH + kh;
                for (int64_t j = 0; j < PADN;) {
                    size_t vl = __riscv_vsetvl_e16m8(PADN - j);
                    __riscv_vse16_v_u16m8(pad + j, __riscv_vmv_v_x_u16m8(0, vl), vl);
                    j += (int64_t)vl;
                }
                if (ih >= 0 && ih < IH) {
                    const int64_t n = IW < PADN - PW ? IW : PADN - PW;
                    const uint16_t *xr = (const uint16_t *)x + (ic * IH + ih) * IW;
                    for (int64_t j = 0; j < n;) {
                        size_t vl = __riscv_vsetvl_e16m8(n - j);
                        __riscv_vse16_v_u16m8(pad + PW + j, __riscv_vle16_v_u16m8(xr + j, vl), vl);
                        j += (int64_t)vl;
                    }
                }
                float *d0 = ph + ((ic * KH + kh) * SW + 0) * PL;
                if (SW == 1) {
                    for (int64_t j = 0; j < PL;) {
                        size_t vl = __riscv_vsetvl_e32m4(PL - j);
                        __riscv_vse32_v_f32m4(d0 + j, __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2((const h16 *)pad + j, vl), vl), vl);
                        j += (int64_t)vl;
                    }
                } else {
                    float *d1 = d0 + PL;
                    const uint32_t *p32 = (const uint32_t *)pad;     /* pair j = (pad[2j], pad[2j + 1]) */
                    for (int64_t j = 0; j < PL;) {
                        size_t vl = __riscv_vsetvl_e32m4(PL - j);
                        vuint32m4_t w = __riscv_vle32_v_u32m4(p32 + j, vl);
                        vfloat16m2_t e = __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vnsrl_wx_u16m2(w, 0, vl));
                        vfloat16m2_t o = __riscv_vreinterpret_v_u16m2_f16m2(__riscv_vnsrl_wx_u16m2(w, 16, vl));
                        __riscv_vse32_v_f32m4(d0 + j, __riscv_vfwcvt_f_f_v_f32m4(e, vl), vl);
                        __riscv_vse32_v_f32m4(d1 + j, __riscv_vfwcvt_f_f_v_f32m4(o, vl), vl);
                        j += (int64_t)vl;
                    }
                }
            }
        for (int64_t ow0 = 0; ow0 < OW; ow0 += V) {
            const size_t vl = __riscv_vsetvl_e32m4(OW - ow0 < V ? OW - ow0 : V);
            /* amax */
            vfloat32m4_t am = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            for (int64_t ic = 0; ic < IC; ic++) {
                vfloat32m4_t mx = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                for (int64_t kh = 0; kh < KH; kh++)
                    for (int64_t kw = 0; kw < KW; kw++) {
                        /* iw = (ow0 + o) SW + kw - PW = (ow0 + o + kw / SW) SW + kw % SW - PW: phase kw % SW */
                        const float *src = ph + ((ic * KH + kh) * SW + kw % SW) * PL + ow0 + kw / SW;
                        mx = __riscv_vfmax_vv_f32m4(mx, __riscv_vfabs_v_f32m4(__riscv_vle32_v_f32m4(src, vl), vl), vl);
                    }
                const float cab = fabsf(ci[ic * T]);
                am = __riscv_vfmax_vv_f32m4(am, __riscv_vfmul_vf_f32m4(mx, cab, vl), vl);
            }
            vbool8_t pos = __riscv_vmfgt_vf_f32m4_b8(am, 0.0f, vl);
            vfloat32m4_t sv = __riscv_vfmerge_vfm_f32m4(__riscv_vfmv_v_f_f32m4(1.0f, vl), 0.0f, pos, vl);
            sv = __riscv_vmerge_vvm_f32m4(sv, __riscv_vfdiv_vf_f32m4(am, 127.0f, vl), pos, vl);
            const vfloat32m4_t iv = __riscv_vfrdiv_vf_f32m4(sv, 1.0f, vl);
            __riscv_vse32_v_f32m4(rs + oh * OW + ow0, sv, vl);
            (void)vam; (void)vs; (void)vinv;
            /* columns (ic, kh, kw), as the reference: (x c) inv */
            for (int64_t ic = 0; ic < IC; ic++)
                for (int64_t kh = 0; kh < KH; kh++)
                    for (int64_t kw = 0; kw < KW; kw++) {
                        const int64_t k = (ic * KH + kh) * KW + kw;
                        const float *src = ph + ((ic * KH + kh) * SW + kw % SW) * PL + ow0 + kw / SW;
                        vfloat32m4_t v = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(src, vl), ci[k], vl);
                        __riscv_vse32_v_f32m4(buf + k * V, __riscv_vfmul_vv_f32m4(v, iv, vl), vl);
                    }
            k3_q8_rmm(qb, buf, K * V);                 /* one RMM window for the chunk (asm, mb_interp.h) */
            /* columns -> rows in an L1 tile (strided stores into cold output lines cost ~25 cycles per byte on the
             * A100, into L1 ~5), then the vl rows (contiguous in the output) leave with unit-stride copies */
            int8_t *tile = (int8_t *)scratch(2, (size_t)(K * V) + 64);
            int64_t k0 = 0;
#ifndef K3_NO_IME
            if (V == 128 && k3_i2cs_zip) {              /* A100: 8 columns at a time through 3 rounds of byte zips
                                                           (smt.vpack e8 mode 0): register k = rows 16k..16k+15 x 8
                                                           bytes, 16 strided 8-byte stores instead of 128 byte ones */
                for (; k0 + 8 <= K; k0 += 8) {
                    __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"(128L));
                    vint8m1_t c0 = __riscv_vle8_v_i8m1(qb + (k0 + 0) * V, 128), c1 = __riscv_vle8_v_i8m1(qb + (k0 + 1) * V, 128);
                    vint8m1_t c2 = __riscv_vle8_v_i8m1(qb + (k0 + 2) * V, 128), c3 = __riscv_vle8_v_i8m1(qb + (k0 + 3) * V, 128);
                    vint8m1_t c4 = __riscv_vle8_v_i8m1(qb + (k0 + 4) * V, 128), c5 = __riscv_vle8_v_i8m1(qb + (k0 + 5) * V, 128);
                    vint8m1_t c6 = __riscv_vle8_v_i8m1(qb + (k0 + 6) * V, 128), c7 = __riscv_vle8_v_i8m1(qb + (k0 + 7) * V, 128);
                    vint8m2_t p0, p1, p2, p3, q0, q1, q2, q3, o0, o1, o2, o3;
                    __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"(128L));
                    ZIP8(p0, c0, c4); ZIP8(p1, c1, c5); ZIP8(p2, c2, c6); ZIP8(p3, c3, c7);
#define G0(x) __riscv_vget_v_i8m2_i8m1(x, 0)
#define G1(x) __riscv_vget_v_i8m2_i8m1(x, 1)
                    /* round 2 pairs (i, i + 4) of [p0.0 p0.1 p1.0 p1.1 p2.0 p2.1 p3.0 p3.1] */
                    ZIP8(q0, G0(p0), G0(p2)); ZIP8(q1, G1(p0), G1(p2)); ZIP8(q2, G0(p1), G0(p3)); ZIP8(q3, G1(p1), G1(p3));
                    ZIP8(o0, G0(q0), G0(q2)); ZIP8(o1, G1(q0), G1(q2)); ZIP8(o2, G0(q1), G0(q3)); ZIP8(o3, G1(q1), G1(q3));
                    const size_t v64 = __riscv_vsetvl_e64m1(16);
#define ST(reg, kk) __riscv_vsse64_v_u64m1((uint64_t *)(tile + (16 * (kk)) * K + k0), (ptrdiff_t)K,                  \
                                           __riscv_vreinterpret_v_u8m1_u64m1(__riscv_vreinterpret_v_i8m1_u8m1(reg)), v64)
                    ST(G0(o0), 0); ST(G1(o0), 1); ST(G0(o1), 2); ST(G1(o1), 3);
                    ST(G0(o2), 4); ST(G1(o2), 5); ST(G0(o3), 6); ST(G1(o3), 7);
#undef ST
#undef G0
#undef G1
                }
            }
#endif
            for (int64_t k = k0; k < K; k++) {
                const size_t v8 = __riscv_vsetvl_e8m1(vl);
                __riscv_vsse8_v_i8m1(tile + k, (ptrdiff_t)K, __riscv_vle8_v_i8m1(qb + k * V, v8), v8);
            }
            {
                int8_t *dst = out + (oh * OW + ow0) * K;
                const int64_t nb = (int64_t)vl * K;
                for (int64_t j = 0; j < nb;) {
                    size_t v8 = __riscv_vsetvl_e8m8(nb - j);
                    __riscv_vse8_v_i8m8(dst + j, __riscv_vle8_v_i8m8(tile + j, v8), v8);
                    j += (int64_t)v8;
                }
            }
            if (y)                                  /* --check: the fp16 im2col matrix for the reference rerun */
                for (int64_t o = 0; o < (int64_t)vl; o++)
                    for (int64_t ic = 0; ic < IC; ic++)
                        for (int64_t kh = 0; kh < KH; kh++)
                            for (int64_t kw = 0; kw < KW; kw++) {
                                const int64_t ih = oh * SH - PH + kh, iw = (ow0 + o) * SW - PW + kw;
                                y[(oh * OW + ow0 + o) * K + (ic * KH + kh) * KW + kw] =
                                    (ih >= 0 && ih < IH && iw >= 0 && iw < IW) ? x[(ic * IH + ih) * IW + iw] : (h16)0.0f;
                            }
        }
    }
}

static __thread i2cq_ctx i2cq_keep;
static void i2cq_prod(void *vc, int64_t r0, int64_t r1) { i2cq_range1(vc, r0, r1, 0); }
int k3_i2gemm_r = 0;     /* --i2gemm-row 0/1 (k3_kernopt8) */
static int k3_i2gemm_row(int64_t rows) { (void)rows; return k3_i2gemm_r > 0; }
void k3_f16_i2cq_run(mbpi_graph *g, mbpi_op *op)
{
    { static int once; if (!once) { const char *e = getenv("K3_I2CQ_GRP"); k3_i2cq_grp = e ? atoi(e) : 0;
                                    e = getenv("K3_I2PX_PH"); k3_i2px_ph = e ? atoi(e) : 0; once = 1; } }
    i2cq_ctx c = {g, op, &g->ops[op->prep.npad]};
    extern int k3_rowop_w;
    { static int dbg = -1; if (dbg < 0) { const char *e = getenv("K3_I2CQ_DBG"); dbg = e ? atoi(e) : 0; }
      if (dbg) fprintf(stderr, "I2CQ IC=%d IH=%d IW=%d K=%dx%d S=%d P13=%d lay=%d px_ok=%d\n", (int)P(0), (int)P(1), (int)P(2), (int)P(5),
                       (int)P(6), (int)P(7), (int)P(13), c.q->lay, P(13) ? i2px_ok(g, op, c.q) : -9); }
    if (P(13) == 0) {                              /* fused only as a small-IC stem (i2cq_try) */
        if (i2cs_ok(g, op, c.q)) {
            i2cs_ctx d = {g, op, c.q};
            par(P(3), P(3) * P(4) * P(0) * P(5) * P(6) * k3_rowop_w, i2cs_range, &d);
            return;
        }
        /* fallback: the separate ops' arithmetic (him2col + hqrows) */
        opctx o1 = {g, op};
        par(P(3) * P(4), P(3) * P(4) * P(0) * P(5) * P(6), him2col_range, &o1);
        opctx o2 = {g, c.q};
        k3_lay_par(c.q, c.q->ip[0], c.q->ip[0] * c.q->ip[1] * k3_rowop_w, hqrows_range, &o2);
        return;
    }
    if (k3_i2cq_px && i2px_ok(g, op, c.q)) {
        const int64_t npx = P(1) * P(2), need = npx * (P(0) + 1) * 4 + 128;
        if ((int64_t)i2px_n < need) { free(i2px_p); i2px_n = ((size_t)need + 4095) & ~(size_t)4095; i2px_p = aligned_alloc(64, i2px_n); }
        i2px_ctx d = {g, op, c.q, i2px_p, (float *)i2px_p + npx * P(0), 0, 0};
        {
            extern int k3_is_k1(void);
            /* --i2px16 only on the phase-2 path that reads products through i2px_s ((frm & 5) == 1: the K1) */
            d.h16 = (k3_i2px16 > 0 || (k3_i2px16 < 0 && k3_is_k1())) && op->i2px == 2 && (k3_frm_bits() & 5) == 1;
        }
#ifdef K3_NO_IME
        const int i2t_kind = 0;                     /* no TCM: the ring path only when forced (--i2px-tcm 2) */
#else
        const int i2t_kind = __riscv_vlenb() == 128;
#endif
        if ((k3_i2px_tcm == 2 || (k3_i2px_tcm == 1 && i2t_kind)) && (!c.q->lay || P(4) % c.q->lay_tm == 0) && P(3) >= 2 &&
            (P(5) - 1) * P(11) + 1 + P(7) <= I2PX_RING) {
            const int nw = mbpi_pool_size();
            d.nu = nw < P(3) ? nw : P(3);
            if (d.nu < 2) d.nu = 1;
            if (d.nu == 1) i2px_tcm_unit(&d, 0, 1, 0); else mbpi_parallel(d.nu, 1, i2px_tcm_unit, &d);
            op->i2fuse = 0;
            return;
        }
        { static int dbg = -1; if (dbg < 0) { const char *e = getenv("K3_I2PX_DBG"); dbg = e ? atoi(e) : 0; }
          if (!(dbg & 1)) par(npx, npx * P(0) * k3_rowop_w, d.h16 ? i2px_pmax : i2px_pix, &d);    /* K3_I2PX_DBG (timing only): 1 no */
          if (dbg & 2) return; }                                                /* phase 1, 2 no phase 2 */
        /* the quantised rows feed only the next op's int8 GEMM in its m-chunk order: that GEMM produces each chunk
         * (i2px_prod) right before consuming it, instead of a separate pass writing every row to memory first */
        op->i2fuse = 0;
        const int qi = op->prep.npad;
        if (k3_i2gemm && qi + 1 < g->n_ops) {
            mbpi_op *gm = &g->ops[qi + 1];
            if (gm->nin >= 2 && gm->in[0] == c.q->out[0] && gm->in[1] == c.q->out[1] && k3_gemm_mc_fusable(g, gm)) {
                i2px_keep = d;
                k3_gemm_set_producer(gm, i2px_prod, &i2px_keep);
                op->i2fuse = 1;
                return;
            }
        }
        if (c.q->lay) k3_lay_par(c.q, P(3) * P(4), P(3) * P(4) * P(0) * P(5) * P(6) * k3_rowop_w, i2px_rows, &d);
        else par(P(3) * P(4), P(3) * P(4) * P(0) * P(5) * P(6) * k3_rowop_w, i2px_rows, &d);
        return;
    }
    /* --i2gemm (k3_kernopt8: also the row path): the next int8 GEMM produces each m-chunk's rows (i2cq_range1) right before
     * packing them, so the rows are read back from L1 / L2 instead of DRAM */
    op->i2fuse = 0;
    {
        const int qi = op->prep.npad;
        if (k3_i2gemm_row(P(4) * P(3)) && !c.q->lay && qi + 1 < g->n_ops) {
            mbpi_op *gm = &g->ops[qi + 1];
            if (gm->nin >= 2 && gm->in[0] == c.q->out[0] && gm->in[1] == c.q->out[1] && k3_gemm_mc_fusable(g, gm)) {
                i2cq_keep = c;
                k3_gemm_set_producer(gm, i2cq_prod, &i2cq_keep);
                op->i2fuse = 1;
                return;
            }
        }
    }
    const int i2b = (k3_i2cq_batch > 0 || (k3_i2cq_batch < 0 && __riscv_vlenb() == 32)) && (k3_frm_bits() & 1) && !(k3_frm_bits() & 4) &&
                    !k3_i2cq_grp;
    if (c.q->lay && i2b && (P(0) * P(5) * P(6) <= 64 ? 32 : P(0) * P(5) * P(6) <= 1024 ? 8 : 4) % (2 * c.q->lay_tm) == 0)
        k3_lay_par_rows(P(3) * P(4), 2 * c.q->lay_tm, P(3) * P(4) * P(0) * P(5) * P(6) * k3_rowop_w, i2cq_rangeB, &c);
    else if (c.q->lay) k3_lay_par(c.q, P(3) * P(4), P(3) * P(4) * P(0) * P(5) * P(6) * k3_rowop_w, i2cq_range1, &c);
    else if (i2b)
        par(P(3) * P(4), P(3) * P(4) * P(0) * P(5) * P(6) * k3_rowop_w, i2cq_rangeB, &c);
    else par(P(3) * P(4), P(3) * P(4) * P(0) * P(5) * P(6) * k3_rowop_w, k3_i2cq_grp && P(0) * P(5) * P(6) >= 1024 ? i2cq_range : i2cq_range1, &c);
}

/* the quantize op `op` (index i) reads only the output of an fp16 NHWC im2col at i - 1: fuse */
int k3_i2cq_enable = 1;
static void i2cq_try(mbpi_graph *g, mbpi_op *op)
{
    const int i = (int)(op - g->ops);
    if (!k3_i2cq_enable || i < 1) return;
    mbpi_op *p = &g->ops[i - 1];
    if (p->kind != K_IM2COL || p->impl != 5 || P(1) != p->ip[0] * p->ip[5] * p->ip[6]) return;
    /* NHWC order only: the NCHW gather (KW elements per channel and kernel row) measured slower than the
     * separate ops on the board (ViPlanner's IC 1 stem 1.7 -> 5.4 ms, DA-V2's head convs 1.75x) */
    if (p->ip[13] != 1 && !(k3_i2cs && i2cs_shape_ok(p))) return;
    if (p->ip[5] * p->ip[6] > 64 || op->in[0] != p->out[0] || g->t[p->out[0]].kind != TK_BUF) return;
    if (P(0) != p->ip[3] * p->ip[4] || g->t[op->out[0]].kind != TK_BUF || g->t[op->out[1]].kind != TK_BUF) return;
    const int t = p->out[0];
    for (int j = 0; j < g->n_ops; j++) {          /* no other reader of the im2col matrix (directly or by a view) */
        if (j == i) continue;
        for (int k = 0; k < g->ops[j].nin; k++) {
            const int u = g->ops[j].in[k];
            if (u == t || (g->t[u].kind == TK_ALIAS && g->t[u].a == t)) return;
        }
    }
    for (int o = 0; o < g->n_out; o++) if (g->outputs[o] == t) return;
    p->impl = 4;
    p->prep.npad = i;
    op->prep.kpad = I2CQ_MARK;
}

/* ---- casts and conversions */
typedef struct { const void *src; void *dst; int dir; } cvt_ctx;      /* dir 0: f16 -> f32, 1: f32 -> f16 */

static void cvt_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    cvt_ctx *c = vc;
    for (int64_t i = i0; i < i1;) {
        size_t vl = __riscv_vsetvl_e32m8(i1 - i);
        if (c->dir == 0)
            __riscv_vse32_v_f32m8((float *)c->dst + i, __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4((const h16 *)c->src + i, vl), vl), vl);
        else
            __riscv_vse16_v_f16m4((h16 *)c->dst + i, __riscv_vfncvt_f_f_w_f16m4(__riscv_vle32_v_f32m8((const float *)c->src + i, vl), vl), vl);
        i += (int64_t)vl;
    }
}

static void convert(const void *src, void *dst, int64_t n, int dir)
{
    cvt_ctx c = {src, dst, dir};
    if (n < k3_par_min || mbpi_pool_size() == 1) cvt_range(&c, 0, n, 0);
    else mbpi_parallel(n, 16384, cvt_range, &c);
}

void k3_f16_convert(const void *src, void *dst, int64_t n, int dir) { convert(src, dst, n, dir); }

/* ---- int8 IME GEMM epilogue with binary16 outputs (called by kern_opt.c's block_epilogue, k3_f16_epi = 1).
 * yb: [ni][NBT][TM x TN] fp32 values y = dequant(acc) (+ bias), exactly the values kern_opt.c would store in
 * fp32. Each element leaves as fp16(addend + y) (addend widened exactly) or as addend + y in fp32 for an fp32
 * output: the arithmetic of dq_run's fp32 view and its conversion pass, without the pass. */
int k3_f16_epi = 1;
static inline int epi_out(const k3_epi16 *e, int n, int *ld, int *col)
{
    if (n < e->N0) { *ld = e->N0; *col = n; return 0; }
    if (n < e->N0 + e->N1) { *ld = e->N1; *col = n - e->N0; return 1; }
    *ld = e->N2; *col = n - e->N0 - e->N1; return 2;
}
/* Fast path: the block's NBT tiles of each m-tile land side by side in one binary16 output. The whole block is
 * (addend added in fp32, as below) converted with long vectors, then each tile's rows (TN halves = 16 B on the
 * A100, 8 B on the X100) leave with one unit-stride segment load and one strided segment store; the per-row
 * path issues 3 short vector ops per tile row (~200 per A100 block, ~5-10 ns each). Same operations per element
 * (fp32 add a + y, one RNE conversion): byte-identical. */
int k3_fstore16 = -1;
extern int k3_ntl;
static int block_store16_fast(const k3_epi16 *e, const float *yb, int ni, int mt0, int nt0)
{
    const int TM = e->tm, TN = e->tn, tsz = TM * TN, nbt = e->nbt, n0 = nt0 * TN, span = nbt * TN;
    /* --fstore16 -1 (auto): X100 only; on the A100 the segment ops cost more than they save (board, CLIPSeg 8 A100
     * 138.5 ms off vs 142.3 ms on; X100 ViPlanner 110.6 off vs 108.4 on) */
    if (!k3_fstore16 || (k3_fstore16 < 0 && TN == 8) || (TN != 8 && TN != 4) || n0 + span > e->N) return 0;
    int ld, col, ld1, col1;
    const int o = epi_out(e, n0, &ld, &col), o1 = epi_out(e, n0 + span - 1, &ld1, &col1);
    if (o != o1 || !e->is16[o] || (ld & 3) || (col & 3) || ((uintptr_t)e->out[o] & 7)) return 0;
    if (e->addend && (!e->add16 || (e->N & 3) || ((uintptr_t)e->addend & 7))) return 0;
    const int nel = ni * nbt * tsz;
    h16 *t16 = scratch(6, sizeof(h16) * (size_t)nel + 64);
    const float *src = yb;
    if (e->addend) {                                  /* gather the addend tiles to [i][j][r][TN] halves */
        h16 *a16 = scratch(7, sizeof(h16) * (size_t)nel + 64);
        for (int i = 0; i < ni; i++) {
            const int mt = mt0 + i, rows = e->M - mt * TM < TM ? e->M - mt * TM : TM;
            for (int j = 0; j < nbt; j++) {
                const uint8_t *ab = (const uint8_t *)((const h16 *)e->addend + (size_t)mt * TM * e->N + n0 + j * TN);
                uint64_t *d = (uint64_t *)(a16 + (size_t)(i * nbt + j) * tsz);
                if (TN == 8) __riscv_vsseg2e64_v_u64m1x2(d, __riscv_vlsseg2e64_v_u64m1x2((const uint64_t *)ab, (ptrdiff_t)e->N * 2, rows), rows);
                else __riscv_vse64_v_u64m1(d, __riscv_vlse64_v_u64m1((const uint64_t *)ab, (ptrdiff_t)e->N * 2, rows), rows);
            }
        }
        float *ya = scratch(5, sizeof(float) * (size_t)nel + 64);
        for (int k = 0; k < nel;) {
            size_t vl = __riscv_vsetvl_e32m4(nel - k);
            vfloat32m4_t a = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(a16 + k, vl), vl);
            __riscv_vse32_v_f32m4(ya + k, __riscv_vfadd_vv_f32m4(a, __riscv_vle32_v_f32m4(yb + k, vl), vl), vl);
            k += (int)vl;
        }
        src = ya;
    }
    for (int k = 0; k < nel;) {
        size_t vl = __riscv_vsetvl_e32m4(nel - k);
        vfloat32m4_t vv = __riscv_vle32_v_f32m4(src + k, vl);
        if (e->relu) vv = __riscv_vfmax_vf_f32m4(vv, 0.0f, vl);
        __riscv_vse16_v_f16m2(t16 + k, __riscv_vfncvt_f_f_w_f16m2(vv, vl), vl);
        k += (int)vl;
    }
    for (int i = 0; i < ni; i++) {
        const int mt = mt0 + i, rows = e->M - mt * TM < TM ? e->M - mt * TM : TM;
        if (rows <= 0) continue;
        for (int j = 0; j < nbt; j++) {
            uint64_t *dst = (uint64_t *)((h16 *)e->out[o] + (size_t)mt * TM * ld + col + j * TN);
            const uint64_t *t = (const uint64_t *)(t16 + (size_t)(i * nbt + j) * tsz);
            if (k3_fstore16 == 2) {                   /* unit-stride row copies (vl = TN halves) */
                const size_t vl = __riscv_vsetvl_e16m1(TN);
                for (int r = 0; r < rows; r++)
                    __riscv_vse16_v_u16m1((uint16_t *)dst + (size_t)r * ld, __riscv_vle16_v_u16m1((const uint16_t *)t + r * TN, vl), vl);
            } else if (TN == 8) __riscv_vssseg2e64_v_u64m1x2(dst, (ptrdiff_t)ld * 2, __riscv_vlseg2e64_v_u64m1x2(t, rows), rows);
            else {
                const vuint64m1_t tv = __riscv_vle64_v_u64m1(t, rows);
                if (k3_ntl) __asm__ volatile("add x0, x0, x5");
                __riscv_vsse64_v_u64m1(dst, (ptrdiff_t)ld * 2, tv, rows);
            }
        }
    }
    return 1;
}

#ifndef K3_NO_IME
/* A100 (TN 8, NBT 4): the block's 4 fp32 tiles of an m-tile are transposed in registers to 8 rows of 32 floats
 * (one m1 register each) with 8 smt.vpack zips of 32-byte chunks (mode 2, A100 only; k3_kernopt3 imevar map), then
 * each row leaves with (addend +) one conversion and one 64 / 128-byte store: ~30 vector ops per m-tile instead of
 * 96 short ones (board stbench: the A100 costs ~8-13 cycles per vector op at any vl). Same fp32 add and RNE
 * conversion per element: byte-identical. --vpstore 0/1 (-1 auto: A100) */
__asm__(".macro k3_vpack32 vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (2<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x33<<25))\n"
        ".endm\n"
        ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
        " .set v\\n, \\n\n"
        ".endr\n");
#define ZIP32(d, a, b) __asm__ volatile("k3_vpack32 %0, %1, %2" : "=&vr"(d) : "vr"(a), "vr"(b))
int k3_vpstore = -1;
static int block_store_vp(const k3_epi16 *e, const float *yb, int ni, int mt0, int nt0)
{
    const int TM = e->tm, TN = e->tn, n0 = nt0 * TN, span = 32;
    if (!k3_vpstore || TN != 8 || e->nbt != 4 || __riscv_vlenb() != 128 || n0 + span > e->N) return 0;
    int ld, col, ld1, col1;
    const int o = epi_out(e, n0, &ld, &col), o1 = epi_out(e, n0 + span - 1, &ld1, &col1);
    if (o != o1) return 0;
    for (int i = 0; i < ni; i++) {
        const int mt = mt0 + i, rows = e->M - mt * TM < TM ? e->M - mt * TM : TM;
        const int8_t *yt = (const int8_t *)(yb + (size_t)i * 4 * 64);        /* tile j: 256 B at yt + 256 j */
        __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"(128L));
        vint8m1_t a0 = __riscv_vle8_v_i8m1(yt + 0, 128), a1 = __riscv_vle8_v_i8m1(yt + 256, 128);
        vint8m1_t a2 = __riscv_vle8_v_i8m1(yt + 512, 128), a3 = __riscv_vle8_v_i8m1(yt + 768, 128);
        vint8m1_t b0 = __riscv_vle8_v_i8m1(yt + 128, 128), b1 = __riscv_vle8_v_i8m1(yt + 384, 128);
        vint8m1_t b2 = __riscv_vle8_v_i8m1(yt + 640, 128), b3 = __riscv_vle8_v_i8m1(yt + 896, 128);
        vint8m2_t x0, y0, x1, y1, r01, r23, r45, r67;
        __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"(128L));
        ZIP32(x0, a0, a2); ZIP32(y0, a1, a3);                 /* rows 0-3: [t0 r][t2 r] / [t1 r][t3 r] chunk pairs */
        ZIP32(r01, __riscv_vget_v_i8m2_i8m1(x0, 0), __riscv_vget_v_i8m2_i8m1(y0, 0));
        ZIP32(r23, __riscv_vget_v_i8m2_i8m1(x0, 1), __riscv_vget_v_i8m2_i8m1(y0, 1));
        ZIP32(x1, b0, b2); ZIP32(y1, b1, b3);                 /* rows 4-7 */
        ZIP32(r45, __riscv_vget_v_i8m2_i8m1(x1, 0), __riscv_vget_v_i8m2_i8m1(y1, 0));
        ZIP32(r67, __riscv_vget_v_i8m2_i8m1(x1, 1), __riscv_vget_v_i8m2_i8m1(y1, 1));
#define VPROW(r, reg)                                                                                              \
        if ((r) < rows) {                                                                                         \
            const size_t m = (size_t)(mt * TM + (r));                                                             \
            vfloat32m1_t v = __riscv_vreinterpret_v_i32m1_f32m1(__riscv_vreinterpret_v_i8m1_i32m1(reg));            \
            if (e->addend) {                                                                                      \
                vfloat32m1_t a = e->add16                                                                         \
                    ? __riscv_vfwcvt_f_f_v_f32m1(__riscv_vle16_v_f16mf2((const h16 *)e->addend + m * e->N + n0, vl), vl) \
                    : __riscv_vle32_v_f32m1((const float *)e->addend + m * e->N + n0, vl);                        \
                v = __riscv_vfadd_vv_f32m1(a, v, vl);                                                             \
            }                                                                                                     \
            if (e->relu) v = __riscv_vfmax_vf_f32m1(v, 0.0f, vl);                                                \
            if (e->is16[o]) __riscv_vse16_v_f16mf2((h16 *)e->out[o] + m * ld + col, __riscv_vfncvt_f_f_w_f16mf2(v, vl), vl); \
            else __riscv_vse32_v_f32m1((float *)e->out[o] + m * ld + col, v, vl);                                  \
        }
        const size_t vl = __riscv_vsetvl_e32m1(span);
        VPROW(0, __riscv_vget_v_i8m2_i8m1(r01, 0)) VPROW(1, __riscv_vget_v_i8m2_i8m1(r01, 1))
        VPROW(2, __riscv_vget_v_i8m2_i8m1(r23, 0)) VPROW(3, __riscv_vget_v_i8m2_i8m1(r23, 1))
        VPROW(4, __riscv_vget_v_i8m2_i8m1(r45, 0)) VPROW(5, __riscv_vget_v_i8m2_i8m1(r45, 1))
        VPROW(6, __riscv_vget_v_i8m2_i8m1(r67, 0)) VPROW(7, __riscv_vget_v_i8m2_i8m1(r67, 1))
#undef VPROW
    }
    return 1;
}
#endif
static void block_store_main(const k3_epi16 *e, const float *yb, int ni, int mt0, int nt0);
/* (k3_dconv) silu in place on the binary16 values a block store just wrote (single output, no split) */
static void block_silu(const k3_epi16 *e, int ni, int mt0, int nt0)
{
    const int TM = e->tm, TN = e->tn, n0 = nt0 * TN, n1 = (nt0 + e->nbt) * TN < e->N ? (nt0 + e->nbt) * TN : e->N;
    if (n1 <= n0) return;
    h16 *y = (h16 *)e->out[0];
    for (int i = 0; i < ni; i++) {
        const int mt = mt0 + i, rows = e->M - mt * TM < TM ? e->M - mt * TM : TM;
        for (int r = 0; r < rows; r++) {
            h16 *p = y + (size_t)(mt * TM + r) * e->N;
            for (int n = n0; n < n1;) {
                size_t vl = __riscv_vsetvl_e32m4(n1 - n);
                st16(p + n, hew_vec(K_SILU, ld16(p + n, vl), NULL, 0.0f, vl), vl);
                n += (int)vl;
            }
        }
    }
}
int k3_silu_blk = 0;                /* (k3_dconv) --silu-blk 1: the silu inside each block store (short vectors; board s1: X1 / A1
                                      +3 / +8 ms on YOLOv8n); 0: one parallel pass after the GEMM (k3_f16_silu_par) */
/* (k1-vipl) --ko helpers. Pixel maxima: pm[p] = max over the IC channels of |x| (fp32 of the binary16 values, exact; the
 * per-pixel phase's maxima with unit column factors). Quantise run: n binary16 values -> int8 with the fused im2col +
 * quantize arithmetic of k3_q8r_tri2 on products x * 1 = x: fp32 x * inv (RNE), conversion to int16 under RMM, saturating
 * narrow to int8, max -127. */
void k3_f16_pixmax(const h16 *x, int IC, float *pm, int64_t p0, int64_t p1)
{
    for (int64_t p = p0; p < p1; p++) {
        const h16 *xp = x + (size_t)p * IC;
        float amax = 0.0f;
        for (int k = 0; k < IC;) {
            const size_t vl = __riscv_vsetvl_e16m4(IC - k);
            const vfloat32m8_t v = __riscv_vfabs_v_f32m8(__riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(xp + k, vl), vl), vl);
            const float m = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m8_f32m1(v, __riscv_vfmv_s_f_f32m1(0.0f, 1), vl));
            amax = m > amax ? m : amax;
            k += (int)vl;
        }
        pm[p] = amax;
    }
}
void k3_f16_ko_quant(const h16 *src, int8_t *dst, int64_t n, float inv)
{
    unsigned long t;
    for (int64_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e16m4(n - i);
        __asm__ volatile("vsetvli zero,%[n],e16,m4,ta,ma\n\tvle16.v v0,(%[s])\n\tvfwcvt.f.f.v v8,v0\n\t"
                         "vsetvli zero,%[n],e32,m8,ta,ma\n\tvfmul.vf v8,v8,%[inv]\n\t"
                         "frrm %[t]\n\tfsrmi 4\n\t"
                         "vsetvli zero,%[n],e16,m4,ta,ma\n\tvfncvt.x.f.w v0,v8\n\t"
                         "fsrm %[t]\n\t"
                         "vsetvli zero,%[n],e8,m2,ta,ma\n\tvnclip.wi v16,v0,0\n\tvmax.vx v16,v16,%[m]\n\tvse8.v v16,(%[o])"
                         : [t] "=&r"(t)
                         : [n] "r"(vl), [s] "r"(src + i), [inv] "f"(inv), [m] "r"(-127L), [o] "r"(dst + i)
                         : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
                           "v14", "v15", "v16", "v17");
        i += (int64_t)vl;
    }
}
/* (k1-vipl) --epik1 kernel (kern_opt.c epi_k1 checks the geometry: TM = TN = 4, 4 tiles per block, a single binary16
 * output, full m-tiles, the n-block inside N): per m-tile and half block (2 tiles, 32 values) the mode-3 arithmetic in
 * registers (exact (double) rs * (double) ws by a widening fp32 multiply, (double) acc by a widening convert, one f64
 * multiply, the narrowing to fp32, + bias in fp32), relu as max(y, 0), the RNE fp16 conversion of block_store16_fast,
 * and the 8 tile rows (8 bytes each) leave by one indexed store (mode 1) or two strided stores (mode 2): no fp32 / fp16
 * staging buffers. The same operations on the same values as mode 3 + block_store16_fast: byte-identical. */
long k3_epik1_n = 0;                       /* blocks through --epik1 (K3_EPIK1_DBG count; racy, diagnostic only) */
static __thread int64_t g_epik1_ld = -1;
static __thread uint64_t g_epik1_off[8];
/* czero (--epiz): n-block nt0 / 4 even opens its rows' 64-byte output lines (the odd n-block fills the second half later,
 * same worker): cbo.zero allocates them without the X60's blocking read for ownership; every byte is then written */
int k3_f16_epik1(const k3_epi16 *e, const int32_t *cb, const float *rsp32, const float *wq, const float *bq, int mt0, int nt0,
                 int ni, int mode, int czero)
{
    czero = czero && !((nt0 >> 2) & 1);
    const int N = e->N, n0 = nt0 * 4;
    if (g_epik1_ld != N) {                     /* byte offsets of u64 element u (tile u / 4, row u % 4) */
        for (int u = 0; u < 8; u++) g_epik1_off[u] = (uint64_t)(u % 4) * N * 2 + (uint64_t)(u / 4) * 8;
        g_epik1_ld = N;
    }
    k3_epik1_n++;
    h16 *out = (h16 *)e->out[0];
    for (int h = 0; h < 2; h++) {
        const size_t vl = __riscv_vsetvl_e32m4(32);
        const vfloat32m4_t wv = __riscv_vle32_v_f32m4(wq + h * 32, vl);
        vfloat32m4_t bv = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        if (bq) bv = __riscv_vle32_v_f32m4(bq + h * 32, vl);
        const vuint64m2_t off = __riscv_vle64_v_u64m2(g_epik1_off, 8);
        for (int i = 0; i < ni; i++) {
            const int mt = mt0 + i;
            const size_t v32 = __riscv_vsetvl_e32m4(32);
            vfloat64m8_t sc = __riscv_vfwmul_vv_f64m8(__riscv_vle32_v_f32m4(rsp32 + (size_t)mt * 32, v32), wv, v32);
            vfloat64m8_t a = __riscv_vfwcvt_f_x_v_f64m8(__riscv_vle32_v_i32m4(cb + i * 64 + h * 32, v32), v32);
            vfloat32m4_t y = __riscv_vfncvt_f_f_w_f32m4(__riscv_vfmul_vv_f64m8(a, sc, v32), v32);
            if (bq) y = __riscv_vfadd_vv_f32m4(y, bv, v32);
            if (e->relu) y = __riscv_vfmax_vf_f32m4(y, 0.0f, v32);
            const vuint64m2_t v = __riscv_vreinterpret_v_u16m2_u64m2(__riscv_vreinterpret_v_f16m2_u16m2(__riscv_vfncvt_f_f_w_f16m2(y, v32)));
            h16 *dst = out + (size_t)mt * 4 * N + n0 + h * 8;
            if (czero && h == 0)
                for (int r = 0; r < 4; r++) __asm__ volatile("cbo.zero (%0)" ::"r"(out + (size_t)(mt * 4 + r) * N + n0) : "memory");
            if (mode == 2) {
                __riscv_vsse64_v_u64m1((uint64_t *)dst, (ptrdiff_t)N * 2, __riscv_vget_v_u64m2_u64m1(v, 0), 4);
                __riscv_vsse64_v_u64m1((uint64_t *)(dst + 4), (ptrdiff_t)N * 2, __riscv_vget_v_u64m2_u64m1(v, 1), 4);
            } else
                __riscv_vsuxei64_v_u64m2((uint64_t *)dst, off, v, 8);
        }
    }
    return 1;
}
void k3_f16_block_store(const k3_epi16 *e, const float *yb, int ni, int mt0, int nt0)
{
    block_store_main(e, yb, ni, mt0, nt0);
    if (e->silu && k3_silu_blk) block_silu(e, ni, mt0, nt0);
}
/* (k3_dconv) the silu op's arithmetic in place over n binary16 values, split over the pool */
typedef struct { h16 *y; } silu_ctx;
static void silu_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    h16 *y = ((silu_ctx *)vc)->y;
    const int fast = silu_fast_ok();
    for (int64_t i = i0; i < i1;) {
        size_t vl = __riscv_vsetvl_e32m4(i1 - i);
        st16(y + i, silu_vec(ld16(y + i, vl), fast, vl), vl);
        i += (int64_t)vl;
    }
}
void k3_f16_silu_par(void *y, int64_t n)
{
    /* the separate silu op's table path first (X100, n >= 65536: the same table, in place element by element) */
    if (hlut_run((const h16 *)y, (h16 *)y, n, K_SILU, 0.0f)) return;
    silu_ctx c = {(h16 *)y};
    if (n * k3_rowop_w < k3_par_min) silu_range(&c, 0, n, 0);
    else mbpi_parallel(n, n * k3_rowop_w >= 8 * 8192 ? 8192 : 1024, silu_range, &c);
}
static void block_store_main(const k3_epi16 *e, const float *yb, int ni, int mt0, int nt0)
{
#ifndef K3_NO_IME
    if (block_store_vp(e, yb, ni, mt0, nt0)) return;
#endif
    if (block_store16_fast(e, yb, ni, mt0, nt0)) return;
    const int TM = e->tm, TN = e->tn, tsz = TM * TN;
    for (int i = 0; i < ni; i++) {
        const int mt = mt0 + i, rows = e->M - mt * TM < TM ? e->M - mt * TM : TM;
        for (int j = 0; j < e->nbt; j++) {
            const int n0 = (nt0 + j) * TN;
            if (n0 >= e->N) break;
            const float *y = yb + (size_t)(i * e->nbt + j) * tsz;
            int ld, col, ld1, col1;
            const int o = epi_out(e, n0, &ld, &col), o1 = epi_out(e, n0 + TN - 1, &ld1, &col1);
            if (o == o1 && n0 + TN <= e->N) {          /* whole tile in one output: vector rows */
                const size_t vl = __riscv_vsetvl_e32m1(TN);
                for (int r = 0; r < rows; r++) {
                    const size_t m = (size_t)(mt * TM + r);
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(y + r * TN, vl);
                    if (e->addend) {
                        vfloat32m1_t a = e->add16
                            ? __riscv_vfwcvt_f_f_v_f32m1(__riscv_vle16_v_f16mf2((const h16 *)e->addend + m * e->N + n0, vl), vl)
                            : __riscv_vle32_v_f32m1((const float *)e->addend + m * e->N + n0, vl);
                        v = __riscv_vfadd_vv_f32m1(a, v, vl);
                    }
                    if (e->relu) v = __riscv_vfmax_vf_f32m1(v, 0.0f, vl);
                    if (e->is16[o]) __riscv_vse16_v_f16mf2((h16 *)e->out[o] + m * ld + col, __riscv_vfncvt_f_f_w_f16mf2(v, vl), vl);
                    else __riscv_vse32_v_f32m1((float *)e->out[o] + m * ld + col, v, vl);
                }
                continue;
            }
            for (int r = 0; r < rows; r++) {             /* tile straddles an output split or N */
                const size_t m = (size_t)(mt * TM + r);
                for (int q = 0; q < TN && n0 + q < e->N; q++) {
                    const int n = n0 + q, oo = epi_out(e, n, &ld, &col);
                    float v = y[r * TN + q];
                    if (e->addend) v = (e->add16 ? (float)((const h16 *)e->addend)[m * e->N + n] : ((const float *)e->addend)[m * e->N + n]) + v;
                    if (e->relu) v = v > 0.0f ? v : 0.0f;
                    if (e->is16[oo]) ((h16 *)e->out[oo])[m * ld + col] = (h16)v;
                    else ((float *)e->out[oo])[m * ld + col] = v;
                }
            }
        }
    }
}

/* ---- int8 IME GEMMs with binary16 activations: kern_opt.c's kernel on fp32 views (k3_f16_epi = 0, and the
 * no-IME build), or with the fp16 block store above */
static void dq_run(mbpi_graph *g, mbpi_op *op)
{
#ifndef K3_NO_IME
    if (k3_f16_epi) { k3_opt_run(g, op); return; }
#endif
    mbpi_tensor *t[K3_NIN + K3_NOUT];
    void *orig[K3_NIN + K3_NOUT];
    int nt = 0;
    if (op->kind == K_LINEAR_DQ_ADD_S8 && g->t[op->in[2]].dtype == DT_F16) {
        mbpi_tensor *a = &g->t[op->in[2]];
        float *b = scratch(4, (size_t)a->nelem * 4 + 64);
        convert(a->data, b, a->nelem, 0);
        t[nt] = a; orig[nt] = a->data; nt++;
        a->data = b;
        a->dtype = DT_F32;
    }
    const int first_out = nt;
    for (int j = 0; j < op->nout; j++) {
        mbpi_tensor *o = &g->t[op->out[j]];
        if (o->dtype != DT_F16) continue;
        t[nt] = o; orig[nt] = o->data;
        o->data = shared_scratch(j < 3 ? j : 3, (size_t)o->nelem * 4 + 64);
        o->dtype = DT_F32;
        nt++;
    }
    k3_opt_run(g, op);
    for (int q = 0; q < nt; q++) {
        if (q >= first_out) convert(t[q]->data, orig[q], t[q]->nelem, 1);
        t[q]->data = orig[q];
        t[q]->dtype = DT_F16;
    }
}

/* ---- strided_copy of binary16 rows */
int k3_tseg = -1;   /* --tseg: -1 auto (X100: strided segment loads; A100: blocked transpose), 0 off, 1 segment, 2 blocked */
/* (Q427b) --tseg 2: a transpose (consecutive output rows one source element apart, s4 == 1) as a blocked
 * transpose for cores where strided / strided-segment LOADS are slow (A100): a block of R output rows (one
 * d4 group, R <= VLMAX e16m1) is read unit-stride per source column, and 8 columns at a time leave with one
 * strided segment store (16 B per output row); a column tail with one strided store per column. Same bytes
 * moved: byte-identical. */
static void hscopy_blk(const uint16_t *src, uint16_t *o, int64_t R, int64_t d5, int64_t s5, int64_t c0, int64_t c1)
{
    const size_t vl = __riscv_vsetvl_e16m1((size_t)R);
    const ptrdiff_t ost = (ptrdiff_t)d5 * 2;
    int64_t i = c0;
    for (; i + 8 <= c1; i += 8) {
        vuint16m1x8_t t = __riscv_vcreate_v_u16m1x8(
            __riscv_vle16_v_u16m1(src + (i + 0) * s5, vl), __riscv_vle16_v_u16m1(src + (i + 1) * s5, vl),
            __riscv_vle16_v_u16m1(src + (i + 2) * s5, vl), __riscv_vle16_v_u16m1(src + (i + 3) * s5, vl),
            __riscv_vle16_v_u16m1(src + (i + 4) * s5, vl), __riscv_vle16_v_u16m1(src + (i + 5) * s5, vl),
            __riscv_vle16_v_u16m1(src + (i + 6) * s5, vl), __riscv_vle16_v_u16m1(src + (i + 7) * s5, vl));
        __riscv_vssseg8e16_v_u16m1x8(o + i, ost, t, vl);
    }
    for (; i < c1; i++) __riscv_vsse16_v_u16m1(o + i, ost, __riscv_vle16_v_u16m1(src + i * s5, vl), vl);
}

/* rows [r, r + n) of the transpose through hscopy_blk, split at d4-group boundaries and VLMAX */
static void hscopy_blk_rows(const h16 *in, h16 *out, int64_t off, const int64_t *d, const int64_t *s,
                            int64_t r, int64_t n, int64_t c0, int64_t c1)
{
    const int64_t vmax = (int64_t)__riscv_vsetvlmax_e16m1();
    for (int64_t e = r + n; r < e;) {
        int64_t R = e - r, g = d[4] - r % d[4];
        if (R > g) R = g;
        if (R > vmax) R = vmax;
        int64_t t = r, b = off;
        for (int k = 4; k >= 0; k--) { b += (t % d[k]) * s[k]; t /= d[k]; }
        hscopy_blk((const uint16_t *)in + b, (uint16_t *)out + (size_t)r * d[5], R, d[5], s[5], c0, c1);
        r += R;
    }
}
int k3_copyfast = 1;    /* (k3_dconv) --copyfast 0/1: row-slice strided copies and catn as parallel 64-bit moves */
/* (k3_dconv) catn (any element size): per outer row the inputs' c_i x inner element runs, 64-bit moves when aligned */
static void hcatn_range(void *vc, int64_t x0, int64_t x1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t n_in = P(0), inner = P(2);
    int64_t ctot = 0;
    for (int i = 0; i < n_in; i++) ctot += P(3 + i);
    const size_t es = mbpi_esz(g->t[op->out[0]].dtype);
    uint8_t *o = OUT(0);
    for (int64_t x = x0; x < x1; x++) {
        int64_t cpos = 0;
        for (int i = 0; i < n_in; i++) {
            const int64_t ci = P(3 + i);
            if ((P(K3_IP_CATSKIP) >> i) & 1) { cpos += ci; continue; }   /* written in place by its producer */
            uint8_t *dp = o + ((x * ctot + cpos) * inner) * es;
            const uint8_t *sp = (const uint8_t *)IN(i) + (x * ci * inner) * es;
            const size_t nb = (size_t)(ci * inner) * es;
            if (!(((uintptr_t)dp | (uintptr_t)sp | nb) & 7))
                for (size_t k = 0; k < nb / 8; k++) ((uint64_t *)dp)[k] = ((const uint64_t *)sp)[k];
            else memcpy(dp, sp, nb);
            cpos += ci;
        }
    }
}
static void hscopy_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t off = P(0), *d = op->ip + 1, *s = op->ip + 7;
    const h16 *in = IN(0);
    h16 *out = OUT(0);
    /* a transpose (rows of d5 elements gathered at stride s5, consecutive rows one element apart: s4 == 1):
     * blocks of 8 rows leave with one strided segment load (8 fields = the 8 rows, 16 B contiguous per source row)
     * per 16 source rows and 8 unit-stride stores, instead of 2-byte gathers per element (board: DA-V2 X100
     * interpolation transposes ~46 cycles per element). Same bytes moved: byte-identical. --tseg 0/1 (-1 auto: X100) */
    /* --tseg -1 (auto): the X100 keeps the strided-segment path below; the A100 takes the blocked transpose
     * (K3 board, FastDepth-224: A100 w1 473.8 -> 385.0 ms, w8 76.7 -> 66.2; X100 w1 -3.5 %, w8 within noise) */
    if (k3_copyfast && __riscv_vlenb() == 32 && s[4] == 1 && s[5] != 1 && d[5] >= 2 && d[5] <= 4 && d[0] * d[1] * d[2] * d[3] == 1) {
        /* (k3_dconv) a narrow transpose (NCHW -> NHWC of a 2-4 channel map, e.g. the RGB input of a stem):
         * out[r][c] = in[off + c s5 + r]; each channel read unit-stride, the pixels written as one segment store of
         * d5 fields; X100 only (on the A100 the blocked transpose below is faster than scalar moves: board m2, dronet
         * A1 3.04 -> 3.21 ms with them). Same bytes: byte-identical */
        const int64_t C = d[5];
        const uint16_t *ib = (const uint16_t *)in + off;
        uint16_t *ob = (uint16_t *)out;
        if (__riscv_vlenb() == 32) {
            for (int64_t r = r0; r < r1;) {
                size_t vl = __riscv_vsetvl_e16m1(r1 - r);
                vuint16m1_t a0 = __riscv_vle16_v_u16m1(ib + r, vl), a1 = __riscv_vle16_v_u16m1(ib + s[5] + r, vl);
                if (C == 2) __riscv_vsseg2e16_v_u16m1x2(ob + r * 2, __riscv_vcreate_v_u16m1x2(a0, a1), vl);
                else {
                    vuint16m1_t a2 = __riscv_vle16_v_u16m1(ib + 2 * s[5] + r, vl);
                    if (C == 3) __riscv_vsseg3e16_v_u16m1x3(ob + r * 3, __riscv_vcreate_v_u16m1x3(a0, a1, a2), vl);
                    else __riscv_vsseg4e16_v_u16m1x4(ob + r * 4, __riscv_vcreate_v_u16m1x4(a0, a1, a2, __riscv_vle16_v_u16m1(ib + 3 * s[5] + r, vl)), vl);
                }
                r += (int64_t)vl;
            }
        } else
            for (int64_t r = r0; r < r1; r++)
                for (int64_t c = 0; c < C; c++) ob[r * C + c] = ib[c * s[5] + r];
        return;
    }
    if (k3_copyfast && s[5] == 1 && d[0] * d[1] * d[2] * d[3] == 1) {
        /* (k3_dconv) rows of d5 contiguous elements at row stride s4 (a channel slice of an NHWC map): no per-row
         * index divisions; 64-bit moves when every row is 8-byte aligned. Same bytes: byte-identical */
        const size_t n = (size_t)d[5];
        if (!(((uintptr_t)in | (uintptr_t)out) & 7) && !(off & 3) && !(s[4] & 3) && !(n & 3)) {
            for (int64_t r = r0; r < r1; r++) {
                const uint64_t *sp = (const uint64_t *)(in + off + r * s[4]);
                uint64_t *dp = (uint64_t *)(out + (size_t)r * n);
                for (size_t k = 0; k < n / 4; k++) dp[k] = sp[k];
            }
        } else
            for (int64_t r = r0; r < r1; r++) memcpy(out + (size_t)r * n, in + off + r * s[4], n * sizeof(h16));
        return;
    }
    const int blk = k3_tseg == 2 || (k3_tseg < 0 && __riscv_vlenb() != 32);
    if (blk && s[5] != 1 && s[4] == 1) { hscopy_blk_rows(in, out, off, d, s, r0, r1 - r0, 0, d[5]); return; }
    const int seg = (k3_tseg == 1 || (k3_tseg < 0 && __riscv_vlenb() == 32)) && s[5] != 1 && s[4] == 1 && d[4] >= 8 &&
                    s[5] * 2 * 16 <= (1 << 20);        /* 16 source rows of a load within 1 MiB (else page-walk bound) */
    for (int64_t r = r0; r < r1; r++) {
        int64_t t = r, b = off;
        for (int k = 4; k >= 0; k--) { b += (t % d[k]) * s[k]; t /= d[k]; }
        h16 *o = out + (size_t)r * d[5];
        if (seg && r % d[4] % 8 == 0 && r + 8 <= r1 && r % d[4] + 8 <= d[4]) {
            const uint16_t *src = (const uint16_t *)in + b;
            const ptrdiff_t st = (ptrdiff_t)s[5] * 2;
            for (int64_t i = 0; i < d[5];) {
                size_t vl = __riscv_vsetvl_e16m1(d[5] - i);
                vuint16m1x8_t v = __riscv_vlsseg8e16_v_u16m1x8(src + i * s[5], st, vl);
                uint16_t *dd = (uint16_t *)o + i;
                __riscv_vse16_v_u16m1(dd + 0 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 0), vl);
                __riscv_vse16_v_u16m1(dd + 1 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 1), vl);
                __riscv_vse16_v_u16m1(dd + 2 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 2), vl);
                __riscv_vse16_v_u16m1(dd + 3 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 3), vl);
                __riscv_vse16_v_u16m1(dd + 4 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 4), vl);
                __riscv_vse16_v_u16m1(dd + 5 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 5), vl);
                __riscv_vse16_v_u16m1(dd + 6 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 6), vl);
                __riscv_vse16_v_u16m1(dd + 7 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 7), vl);
                i += (int64_t)vl;
            }
            r += 7;
            continue;
        }
        if (s[5] == 1) memcpy(o, in + b, (size_t)d[5] * 2);
        else {
            const uint16_t *src = (const uint16_t *)in + b;
            uint16_t *dst = (uint16_t *)o;
            for (int64_t i = 0; i < d[5]; i++) dst[i] = src[i * s[5]];
        }
    }
}

/* the same transpose with few, long output rows (d0..d4 < 8 x workers): units are (8-row block, 1024-column chunk) */
static void hscopy_trc_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t off = P(0), *d = op->ip + 1, *s = op->ip + 7;
    const h16 *in = IN(0);
    h16 *out = OUT(0);
    const int64_t nrb = (d[0] * d[1] * d[2] * d[3] * d[4] + 7) / 8, ncc = (d[5] + 1023) / 1024;
    (void)nrb;
    for (int64_t u = u0; u < u1; u++) {
        const int64_t rb = u / ncc, c0 = (u % ncc) * 1024, c1 = c0 + 1024 < d[5] ? c0 + 1024 : d[5];
        const int64_t rtot = d[0] * d[1] * d[2] * d[3] * d[4];
        if (k3_tseg == 2) {
            const int64_t rr = rb * 8, nn = rr + 8 <= rtot ? 8 : rtot - rr;
            if (nn > 0) hscopy_blk_rows(in, out, off, d, s, rr, nn, c0, c1);
            continue;
        }
        for (int64_t r = rb * 8; r < rb * 8 + 8 && r < rtot; r++) {
            int64_t t = r, b = off;
            for (int k = 4; k >= 0; k--) { b += (t % d[k]) * s[k]; t /= d[k]; }
            h16 *o = out + (size_t)r * d[5];
            if (r % d[4] % 8 == 0 && r + 8 <= rtot && r % d[4] + 8 <= d[4]) {
                const uint16_t *src = (const uint16_t *)in + b;
                const ptrdiff_t st = (ptrdiff_t)s[5] * 2;
                for (int64_t i = c0; i < c1;) {
                    size_t vl = __riscv_vsetvl_e16m1(c1 - i);
                    vuint16m1x8_t v = __riscv_vlsseg8e16_v_u16m1x8(src + i * s[5], st, vl);
                    uint16_t *dd = (uint16_t *)o + i;
                    __riscv_vse16_v_u16m1(dd + 0 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 0), vl);
                    __riscv_vse16_v_u16m1(dd + 1 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 1), vl);
                    __riscv_vse16_v_u16m1(dd + 2 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 2), vl);
                    __riscv_vse16_v_u16m1(dd + 3 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 3), vl);
                    __riscv_vse16_v_u16m1(dd + 4 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 4), vl);
                    __riscv_vse16_v_u16m1(dd + 5 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 5), vl);
                    __riscv_vse16_v_u16m1(dd + 6 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 6), vl);
                    __riscv_vse16_v_u16m1(dd + 7 * d[5], __riscv_vget_v_u16m1x8_u16m1(v, 7), vl);
                    i += (int64_t)vl;
                }
                break;                                  /* the block's 8 rows are done for this chunk */
            }
            const uint16_t *src = (const uint16_t *)in + b;
            for (int64_t i = c0; i < c1; i++) ((uint16_t *)o)[i] = src[i * s[5]];
        }
    }
}

/* ---- maxpool2d (binary16, exact) */
static void hmaxpool_range(void *vc, int64_t c0, int64_t c1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IH = P(2), IW = P(3), OH = P(4), OW = P(5), KH = P(6), KW = P(7), SH = P(8), SW = P(9),
                  PH = P(10), PW = P(11);
    const h16 *x = IN(0);
    h16 *y = OUT(0);
    for (int64_t ch = c0; ch < c1; ch++) {
        const h16 *xc = x + ch * IH * IW;
        h16 *yc = y + ch * OH * OW;
        for (int64_t oh = 0; oh < OH; oh++) {
            if (SW == 1) {        /* rows of the window, vector over ow */
                for (int64_t ow0 = 0; ow0 < OW;) {
                    size_t vl = __riscv_vsetvl_e16m4(OW - ow0);
                    vfloat16m4_t m = __riscv_vfmv_v_f_f16m4((h16)-INFINITY, vl);
                    for (int64_t kh = 0; kh < KH; kh++) {
                        const int64_t ih = oh * SH - PH + kh;
                        if (ih < 0 || ih >= IH) continue;
                        for (int64_t kw = 0; kw < KW; kw++) {
                            const int64_t iw0 = ow0 - PW + kw;
                            /* lanes with iw out of range: masked load (padding never wins) */
                            int64_t lo = iw0 < 0 ? -iw0 : 0, hi = (int64_t)vl;
                            if (iw0 + hi > IW) hi = IW - iw0;
                            if (hi <= lo) continue;
                            if (lo == 0 && hi == (int64_t)vl) {
                                m = __riscv_vfmax_vv_f16m4(m, __riscv_vle16_v_f16m4(xc + ih * IW + iw0, vl), vl);
                            } else {
                                vbool4_t msk = __riscv_vmand_mm_b4(
                                    __riscv_vmsgeu_vx_u16m4_b4(__riscv_vid_v_u16m4(vl), (uint16_t)lo, vl),
                                    __riscv_vmsltu_vx_u16m4_b4(__riscv_vid_v_u16m4(vl), (uint16_t)hi, vl), vl);
                                vfloat16m4_t ld = __riscv_vle16_v_f16m4_mu(msk, __riscv_vfmv_v_f_f16m4((h16)-INFINITY, vl),
                                                                          xc + ih * IW + iw0, vl);
                                m = __riscv_vfmax_vv_f16m4(m, ld, vl);
                            }
                        }
                    }
                    __riscv_vse16_v_f16m4(yc + oh * OW + ow0, m, vl);
                    ow0 += (int64_t)vl;
                }
            } else {
                for (int64_t ow = 0; ow < OW; ow++) {
                    float m = -INFINITY;
                    for (int64_t kh = 0; kh < KH; kh++) {
                        const int64_t ih = oh * SH - PH + kh;
                        if (ih < 0 || ih >= IH) continue;
                        for (int64_t kw = 0; kw < KW; kw++) {
                            const int64_t iw = ow * SW - PW + kw;
                            if (iw < 0 || iw >= IW) continue;
                            const float v = (float)xc[ih * IW + iw];
                            m = v > m ? v : m;
                        }
                    }
                    yc[oh * OW + ow] = (h16)m;
                }
            }
        }
    }
}

/* ---- maxpool2d over NHWC rows [IH*IW, C] -> [OH*OW, C] (binary16, exact): vector over channels */
static void hmaxpool_nhwc_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t C = P(1), IH = P(2), IW = P(3), OW = P(5), KH = P(6), KW = P(7), SH = P(8), SW = P(9),
                  PH = P(10), PW = P(11), DH = P(12), DW = P(13);
    const h16 *x = IN(0);
    h16 *y = OUT(0);
    for (int64_t r = r0; r < r1; r++) {
        const int64_t oh = r / OW, ow = r % OW;
        for (int64_t c0 = 0; c0 < C;) {
            size_t vl = __riscv_vsetvl_e16m4(C - c0);
            vfloat16m4_t m = __riscv_vfmv_v_f_f16m4((h16)-INFINITY, vl);
            for (int64_t kh = 0; kh < KH; kh++) {
                const int64_t ih = oh * SH - PH + kh * DH;
                if (ih < 0 || ih >= IH) continue;
                for (int64_t kw = 0; kw < KW; kw++) {
                    const int64_t iw = ow * SW - PW + kw * DW;
                    if (iw < 0 || iw >= IW) continue;
                    m = __riscv_vfmax_vv_f16m4(m, __riscv_vle16_v_f16m4(x + (ih * IW + iw) * C + c0, vl), vl);
                }
            }
            __riscv_vse16_v_f16m4(y + r * C + c0, m, vl);
            c0 += (int64_t)vl;
        }
    }
}

/* ---- depthwise conv2d (G = IC = OC, N = 1, no padding: ViNT pads with explicit gathers): vector over output
 * columns, vfwmacc in the reference's kh, kw order, bias after, one rounding: byte-exact */
static int hdw_ok(mbpi_op *op)
{
    return P(0) == 1 && P(15) == P(1) && P(4) == P(1) && (P(K3_IP_WF16) & 1) &&
           (!op->wp[1] || ((P(K3_IP_WF16) >> 1) & 1));
}

int k3_dw_s2 = 2;     /* --dw-s2 0/1/2 (Q427): stride-2 depthwise interior loads, see hdw_pad_range; default 2 (K3 board) */
int k3_i2c1 = 2;      /* --i2c1 0/1/2 (Q427): 1 x 1 NCHW im2col as a blocked transpose, see him2col_range; default 2 */
static __thread h16 *dws2_p;
static __thread size_t dws2_n;

/* (A9) padded depthwise (FastDepth's MobileNet, 3 x 3 / 5 x 5, pad 1 / 2): rows take only the in-range kh taps and
 * the interior columns (every kw tap in range) the vector loop below; border columns are scalar, skipping the
 * out-of-range taps exactly as the reference does (no 0 * w terms, so -0 / +0 stay as in the reference): byte-exact */
static void hdw_pad_range(void *vc, int64_t c0, int64_t c1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IH = P(2), IW = P(3), OH = P(5), OW = P(6), KH = P(7), KW = P(8), SH = P(9), SW = P(10),
                  PH = P(11), PW = P(12), DH = P(13), DW = P(14);
    const h16 *x = IN(0), *W = op->wp[0], *bias = op->wp[1];
    h16 *y = OUT(0);
    int64_t lo = (PW + SW - 1) / SW, hi = (IW - 1 + PW - (KW - 1) * DW) / SW + 1;   /* interior [lo, hi) */
    if (IW - 1 + PW - (KW - 1) * DW < 0) hi = 0;
    if (hi > OW) hi = OW;
    if (lo > hi) lo = hi;
    /* (Q427) stride-2 interior loads: --dw-s2 0 strided (vlse16), 1 two-field segment load (reads one element
     * past the last tap: vectors that would leave the row fall back to vlse16), 2 per-channel parity planes.
     * Same elements, same vfwmacc order: byte-identical. */
    int s2 = (SW == 2) ? k3_dw_s2 : 0;
    const int64_t segnum = IW - 2 + PW - (KW - 1) * DW;
    const int64_t hiseg = segnum < 0 ? 0 : segnum / 2 + 1;                      /* ow < hiseg: tap + 1 in the row */
    const int64_t PWD = (IW + 1) / 2, phw = IH * PWD;
    h16 *pp = NULL;
    if (s2 == 2) {
        if ((int64_t)dws2_n < 2 * phw) { free(dws2_p); dws2_n = (size_t)(2 * phw); dws2_p = malloc(dws2_n * sizeof(h16)); }
        pp = dws2_p;
        if (!pp) { dws2_n = 0; s2 = 0; }
    }
    for (int64_t ch = c0; ch < c1; ch++) {
        const h16 *wc = W + ch * KH * KW, *xc = x + ch * IH * IW;
        const float bb = bias ? (float)bias[ch] : 0.0f;
        if (s2 == 2 && hi > lo)                     /* split the channel's rows into even / odd columns */
            for (int64_t r = 0; r < IH; r++) {
                const h16 *src = xc + r * IW;
                h16 *ev = pp + r * PWD, *od = pp + phw + r * PWD;
                const int64_t npair = IW / 2;
                for (int64_t j = 0; j < npair;) {
                    size_t v = __riscv_vsetvl_e16m2((size_t)(npair - j));
                    vfloat16m2x2_t t = __riscv_vlseg2e16_v_f16m2x2(src + 2 * j, v);
                    __riscv_vse16_v_f16m2(ev + j, __riscv_vget_v_f16m2x2_f16m2(t, 0), v);
                    __riscv_vse16_v_f16m2(od + j, __riscv_vget_v_f16m2x2_f16m2(t, 1), v);
                    j += (int64_t)v;
                }
                if (IW & 1) ev[npair] = src[IW - 1];
            }
        for (int64_t oh = 0; oh < OH; oh++) {
            h16 *yr = y + (ch * OH + oh) * OW;
            for (int64_t ow = 0; ow < OW; ow++) {
                if (ow == lo && hi > lo) { ow = hi - 1; continue; }
                float acc = 0.0f;
                for (int64_t kh = 0; kh < KH; kh++) {
                    const int64_t ih = oh * SH - PH + kh * DH;
                    if (ih < 0 || ih >= IH) continue;
                    for (int64_t kw = 0; kw < KW; kw++) {
                        const int64_t iw = ow * SW - PW + kw * DW;
                        if (iw < 0 || iw >= IW) continue;
                        acc += (float)xc[ih * IW + iw] * (float)wc[kh * KW + kw];
                    }
                }
                yr[ow] = (h16)(bias ? acc + bb : acc);
            }
            for (int64_t ow0 = lo; ow0 < hi;) {
                size_t vl = __riscv_vsetvl_e32m4(hi - ow0);
                vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                for (int64_t kh = 0; kh < KH; kh++) {
                    const int64_t ih = oh * SH - PH + kh * DH;
                    if (ih < 0 || ih >= IH) continue;
                    const h16 *xr = xc + ih * IW + ow0 * SW - PW;
                    for (int64_t kw = 0; kw < KW; kw++) {
                        vfloat16m2_t v;
                        if (SW == 1) v = __riscv_vle16_v_f16m2(xr + kw * DW, vl);
                        else if (s2 == 1 && ow0 + (int64_t)vl <= hiseg)
                            /* (Q427) segment load, field 0 = the even elements: unit-stride access */
                            v = __riscv_vget_v_f16m2x2_f16m2(__riscv_vlseg2e16_v_f16m2x2(xr + kw * DW, vl), 0);
                        else if (s2 == 2) {
                            /* (Q427) parity planes: column iw = 2*ow - PW + kw*DW sits in plane (iw & 1) at iw >> 1 */
                            const int64_t iw0 = ow0 * 2 - PW + kw * DW;
                            v = __riscv_vle16_v_f16m2(pp + (iw0 & 1) * phw + ih * PWD + (iw0 >> 1), vl);
                        } else
                            v = __riscv_vlse16_v_f16m2(xr + kw * DW, SW * 2, vl);
                        acc = __riscv_vfwmacc_vf_f32m4(acc, wc[kh * KW + kw], v, vl);
                    }
                }
                if (bias) acc = __riscv_vfadd_vf_f32m4(acc, bb, vl);
                st16(yr + ow0, acc, vl);
                ow0 += (int64_t)vl;
            }
        }
    }
}

static void hdw_range(void *vc, int64_t c0, int64_t c1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IH = P(2), IW = P(3), OH = P(5), OW = P(6), KH = P(7), KW = P(8), SH = P(9), SW = P(10),
                  DH = P(13), DW = P(14);
    const h16 *x = IN(0), *W = op->wp[0], *bias = op->wp[1];
    h16 *y = OUT(0);
    for (int64_t ch = c0; ch < c1; ch++) {
        const h16 *wc = W + ch * KH * KW, *xc = x + ch * IH * IW;
        const float bb = bias ? (float)bias[ch] : 0.0f;
        for (int64_t oh = 0; oh < OH; oh++)
            for (int64_t ow0 = 0; ow0 < OW;) {
                size_t vl = __riscv_vsetvl_e32m4(OW - ow0);
                vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                for (int64_t kh = 0; kh < KH; kh++) {
                    const h16 *xr = xc + (oh * SH + kh * DH) * IW + ow0 * SW;
                    for (int64_t kw = 0; kw < KW; kw++) {
                        vfloat16m2_t v = SW == 1 ? __riscv_vle16_v_f16m2(xr + kw * DW, vl)
                                                 : __riscv_vlse16_v_f16m2(xr + kw * DW, SW * 2, vl);
                        acc = __riscv_vfwmacc_vf_f32m4(acc, wc[kh * KW + kw], v, vl);
                    }
                }
                if (bias) acc = __riscv_vfadd_vf_f32m4(acc, bb, vl);
                st16(y + (ch * OH + oh) * OW + ow0, acc, vl);
                ow0 += (int64_t)vl;
            }
    }
}

/* ---- im2col [IC, IH, IW] -> [OH*OW, IC*KH*KW] of binary16 elements */
static void him2col_range(void *vc, int64_t R0, int64_t R1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IH = P(1), IW = P(2), OW = P(4), KH = P(5), KW = P(6), SH = P(7), SW = P(8),
                  PH = P(9), PW = P(10), DH = P(11), DW = P(12), IC = P(0), KK = IC * KH * KW;
    const uint16_t *x = IN(0);
    uint16_t *y = OUT(0);
    if (P(13) == 1) {                 /* NHWC source: KH*KW contiguous IC-element copies per output row */
        for (int64_t r = R0; r < R1; r++) {
            const int64_t oh = r / OW, ow = r % OW;
            uint16_t *d = y + r * KK;
            for (int64_t kh = 0; kh < KH; kh++) {
                const int64_t ih = oh * SH - PH + kh * DH;
                for (int64_t kw = 0; kw < KW; kw++, d += IC) {
                    const int64_t iw = ow * SW - PW + kw * DW;
                    if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) memcpy(d, x + (ih * IW + iw) * IC, (size_t)IC * 2);
                    else memset(d, 0, (size_t)IC * 2);
                }
            }
        }
        return;
    }
    if (k3_i2c1 && KH == 1 && KW == 1 && SH == 1 && SW == 1 && PH == 0 && PW == 0 && OW == IW) {
        /* (Q427) 1 x 1 / s1 / p0 on an NCHW source: the im2col is the transpose [IC][HW] -> [HW][IC]. The
         * per-element loop above it gathers IC values one plane (IH*IW elements) apart per output row; here a
         * block of pixels is loaded unit-stride from each channel plane and stored into the block's rows, which
         * stay L1-resident (<= 8 KB). --i2c1 1: one strided store per channel; 2: 8 channels per strided
         * segment store (16-byte segments). Data movement only: byte-identical. */
        const int64_t HW = IH * IW;
        int64_t blk = 4096 / IC; if (blk < 1) blk = 1;
        for (int64_t r0 = R0; r0 < R1;) {
            int64_t rn = R1 - r0; if (rn > blk) rn = blk;
            for (int64_t p0 = 0; p0 < rn;) {
                size_t vl = __riscv_vsetvl_e16m1((size_t)(rn - p0));
                const uint16_t *xs = x + r0 + p0;
                uint16_t *d = y + (r0 + p0) * IC;
                int64_t ic = 0;
                if (k3_i2c1 == 2)
                    for (; ic + 8 <= IC; ic += 8) {
                        vuint16m1x8_t t = __riscv_vcreate_v_u16m1x8(
                            __riscv_vle16_v_u16m1(xs + (ic + 0) * HW, vl), __riscv_vle16_v_u16m1(xs + (ic + 1) * HW, vl),
                            __riscv_vle16_v_u16m1(xs + (ic + 2) * HW, vl), __riscv_vle16_v_u16m1(xs + (ic + 3) * HW, vl),
                            __riscv_vle16_v_u16m1(xs + (ic + 4) * HW, vl), __riscv_vle16_v_u16m1(xs + (ic + 5) * HW, vl),
                            __riscv_vle16_v_u16m1(xs + (ic + 6) * HW, vl), __riscv_vle16_v_u16m1(xs + (ic + 7) * HW, vl));
                        __riscv_vssseg8e16_v_u16m1x8(d + ic, (ptrdiff_t)(IC * 2), t, vl);
                    }
                for (; ic < IC; ic++)
                    __riscv_vsse16_v_u16m1(d + ic, (ptrdiff_t)(IC * 2), __riscv_vle16_v_u16m1(xs + ic * HW, vl), vl);
                p0 += (int64_t)vl;
            }
            r0 += rn;
        }
        return;
    }
    for (int64_t r = R0; r < R1; r++) {
        const int64_t oh = r / OW, ow = r % OW;
        uint16_t *d = y + r * KK;
        for (int64_t ic = 0; ic < IC; ic++)
            for (int64_t kh = 0; kh < KH; kh++) {
                const int64_t ih = oh * SH - PH + kh * DH;
                const uint16_t *xr = x + (ic * IH + ih) * IW;
                if (ih < 0 || ih >= IH) {
                    for (int64_t kw = 0; kw < KW; kw++) *d++ = 0;
                    continue;
                }
                for (int64_t kw = 0; kw < KW; kw++) {
                    const int64_t iw = ow * SW - PW + kw * DW;
                    *d++ = (iw >= 0 && iw < IW) ? xr[iw] : 0;
                }
            }
    }
}

/* ---- upsample nearest, integer factors (binary16 copies) */
static void hups_range(void *vc, int64_t c0, int64_t c1, int wid)
{
    (void)wid;
    opctx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t IH = P(1), IW = P(2), OH = P(3), OW = P(4);
    const uint16_t *x = IN(0);
    uint16_t *y = OUT(0);
    for (int64_t ch = c0; ch < c1; ch++)
        for (int64_t oh = 0; oh < OH; oh++) {
            const uint16_t *xr = x + (ch * IH + oh * IH / OH) * IW;
            uint16_t *yr = y + (ch * OH + oh) * OW;
            for (int64_t ow = 0; ow < OW; ow++) yr[ow] = xr[ow * IW / OW];
        }
}

/* ======================================================================== dispatch */
int k3_f16_exact_kind(int kind)
{
    switch (kind) {
    case K_LINEAR: case K_MATMUL: case K_BMM_STRIDED: case K_CONV2D: case K_CONV_T2D: case K_ADD: case K_MUL:
    case K_RELU: case K_EWISE2: case K_MUL_SCALAR: case K_ROPE_HALF: case K_QUANTIZE_ROWS_S8: case K_LINEAR_DQ_S8:
    case K_LINEAR3_DQ_S8: case K_LINEAR_DQ_ADD_S8: case K_CAST: case K_STRIDED_COPY: case K_MAXPOOL2D:
    case K_UPSAMPLE_NEAREST: case K_IM2COL: case K_CONV2D_GROUPED: case K_CATN:
        return 1;
    default: return 0;
    }
}

static int all_f16(mbpi_graph *g, mbpi_op *op)
{
    for (int j = 0; j < op->nin; j++)
        if (g->t[op->in[j]].dtype != DT_F16) return 0;
    for (int j = 0; j < op->nout; j++)
        if (g->t[op->out[j]].dtype != DT_F16) return 0;
    return 1;
}

int k3_f16_prepare(mbpi_graph *g, mbpi_op *op)
{
    switch (op->kind) {
    case K_CAST: return 1;
    case K_LINEAR: return all_f16(g, op) && hlinear_prepare(op);
    case K_MATMUL: if (!all_f16(g, op)) return 0; op->prep.wpack = hsmm_prepare(g, op); return 1;
    case K_BMM_STRIDED:
        if (!(all_f16(g, op) && hbmm_ok(op))) return 0;
#ifndef K3_NO_IME
        if (k3_hime && __riscv_vlenb() == 128 && k3_hime_bmm_ok(op)) op->hime = 1;   /* (k3_a100ime) */
#endif
        return 1;
    case K_CONV2D: return all_f16(g, op) && hconv_prepare(op);
    case K_CONV_T2D: return all_f16(g, op) && hconvt_prepare(op);
    case K_SDPA: return all_f16(g, op) && (P(3) == 0 || P(3) == P(1));   /* vq-ports: Skv != S -> kern_attn / reference */
    case K_CONV2D_GROUPED: return all_f16(g, op) && hdw_ok(op);
    case K_SOFTMAX: case K_ROPE_HALF: case K_SILU_MUL: case K_GELU_EXACT: case K_GELU: case K_ADD: case K_MUL:
    case K_MUL_SCALAR: case K_SILU: case K_TANH: case K_SOFTPLUS: case K_RELU: case K_SIGMOID: case K_STRIDED_COPY:
    case K_MAXPOOL2D: case K_UPSAMPLE_NEAREST: case K_IM2COL: case K_CATN:
        if (op->kind == K_CATN && !k3_copyfast) return 0;
        if (op->kind == K_MUL && all_f16(g, op)) qgelu_try(g, op);
        if (op->kind == K_RELU && all_f16(g, op)) relu_try(g, op);
        if (op->kind == K_SILU && all_f16(g, op)) silu_try(g, op);
        return all_f16(g, op);
    case K_LAYER_NORM: case K_RMS_NORM:
        return all_f16(g, op) && (!op->wp[0] || (P(K3_IP_WF16) & 1)) && (!op->wp[1] || ((P(K3_IP_WF16) >> 1) & 1));
    case K_EWISE1: return all_f16(g, op) && (P(0) == 14 || P(0) == 15 || rlut_prepare(g, op));
    case K_EWISE_SCALAR: return rlut_prepare(g, op);
    case K_REDUCE: if (hred_ok(g, op)) { op->prep.kpad = K3_RLUT_MARK; return 1; } return 0;
    case K_EWISE2: return all_f16(g, op) && (P(0) == 0 || P(0) == 2 || (k3_ew2x && (P(0) == 1 || P(0) == 3))) && op->fp[0] == 1.0 &&
                          (op->ip[7 + 5] == 0 || op->ip[7 + 5] == 1) && (op->ip[13 + 5] == 0 || op->ip[13 + 5] == 1);
    case K_QUANTIZE_ROWS_S8:
        if (g->t[op->in[0]].dtype != DT_F16) return 0;
        i2cq_try(g, op);
        return 1;
    case K_LINEAR_DQ_S8: case K_LINEAR3_DQ_S8: case K_LINEAR_DQ_ADD_S8: return k3_opt_prepare(g, op);
    default: return 0;
    }
}

extern int k3_rowop_w;
/* (k1-opt2, --k1sel 4096) element-wise kinds on the K1: a grain of at most n / team (multiple of 256, >= 1024) instead of
 * 8192, so a 16k-element op (the students' GELU / adds) spreads over every hart instead of two. Element splits do not
 * change any result. */
static int64_t hew_grain(int64_t n, int64_t g)
{
    if (!K1SEL(4096)) return g;
    const int nw = mbpi_pool_size();
    int64_t e = ((n + nw - 1) / nw + 255) / 256 * 256;
    if (e < 1024) e = 1024;
    return e < g ? e : g;
}
int k3_hew_w = 1;                  /* (k3_dconv) --hew-w 0/1: unary fp16 kinds split by k3_rowop_w-weighted work */
void k3_f16_run(mbpi_graph *g, mbpi_op *op)
{
    if (op->fuse3 < 0 || op->relu_to < 0) return;   /* computed by the chain's mul_scalar / the producer */
    if (op->fuse3 > 0 && op->kind == K_MUL_SCALAR) {
        opctx c0 = {g, op};
        if (!k3_check_on && hlut_run(IN(0), mbpi_ptr(g, g->ops[op->fuse3].out[0]), P(0), -1, (float)op->fp[0])) return;
        if (P(0) < k3_par_min) hqgelu_range(&c0, 0, P(0), 0); else mbpi_parallel(P(0), 8192, hqgelu_range, &c0);
        return;
    }
    opctx c = {g, op};
    switch (op->kind) {
    case K_CAST: {
        const mbpi_tensor *a = &g->t[op->in[0]], *b = &g->t[op->out[0]];
        if (a->dtype == b->dtype) memcpy(b->data, a->data, (size_t)P(0) * mbpi_esz(a->dtype));
        else convert(a->data, b->data, P(0), a->dtype == DT_F32);
        break;
    }
    case K_LINEAR: hlinear_run(g, op); break;
    case K_MATMUL:
        if (op->prep.wpack) { par((P(0) + 15) / 16, P(0) * P(2) * 4, hsmm_range, &c); break; }
        par((P(0) + 15) / 16, P(0) * P(1) * P(2) / 8, hmatmul_range, &c); break;
    case K_BMM_STRIDED:
#ifndef K3_NO_IME
        if (op->hime) { k3_hime_bmm(g, op); break; }
#endif
        hbmm_run(g, op); break;
    case K_CONV2D: hconv_run(g, op); break;
    case K_CONV_T2D: hconvt_run(g, op); break;
    case K_SDPA: hsdpa_run(g, op); break;
    case K_SOFTMAX: par(P(0), P(0) * P(1), hsoftmax_range, &c); break;
    case K_LAYER_NORM: case K_RMS_NORM: par(P(0), P(0) * P(1), hnorm_range, &c); break;
    case K_ROPE_HALF: par(P(0), P(0) * P(1) * P(2) * 2, hrope_range, &c); break;
    case K_EWISE_SCALAR: rlut_run(g, op); break;
    case K_REDUCE: hred_run(g, op); break;
    case K_EWISE1:
        if (op->prep.kpad == K3_RLUT_MARK) { rlut_run(g, op); break; }
        if (P(0) == 14 && hlut_run(IN(0), OUT(0), P(1), K_EWISE1, (float)op->fp[0])) break;
        if (P(1) < k3_par_min) hew_range(&c, 0, P(1), 0); else mbpi_parallel(P(1), 8192, hew_range, &c); break;
    case K_GELU_EXACT: case K_MUL_SCALAR: case K_SILU: case K_GELU: case K_TANH: case K_SOFTPLUS: case K_SIGMOID:
        if (hlut_run(IN(0), OUT(0), P(0), op->kind, (float)op->fp[0])) break;
        /* (k3_dconv) the rowop work weight in the split test (these kinds cost ~4 ns per element on one core of either
         * kind): element splits do not change any result */
        if (P(0) * (k3_hew_w ? k3_rowop_w : 1) < k3_par_min) hew_range(&c, 0, P(0), 0);
        else mbpi_parallel(P(0), hew_grain(P(0), P(0) * k3_rowop_w >= 8 * 8192 ? 8192 : 1024), hew_range, &c);
        break;
    case K_SILU_MUL: case K_ADD: case K_MUL: case K_RELU:
        if (P(0) < k3_par_min) hew_range(&c, 0, P(0), 0); else mbpi_parallel(P(0), hew_grain(P(0), 8192), hew_range, &c);
        break;
    case K_EWISE2: {
        const int64_t *d = op->ip + 1;
        par(d[0] * d[1] * d[2] * d[3] * d[4], d[0] * d[1] * d[2] * d[3] * d[4] * d[5], hew2_range, &c);
        break;
    }
    case K_STRIDED_COPY: {
        if (op->prep.kpad == BIL_MARK) { const bil_d *b_ = op->prep.wpack; par(b_->H2, (int64_t)b_->H2 * b_->W2 * b_->C * 4, bil_range, &c); break; }
        const int64_t *d = op->ip + 1, *s = op->ip + 7, rows = d[0] * d[1] * d[2] * d[3] * d[4];
        if (!(k3_copyfast && __riscv_vlenb() == 32 && d[5] >= 2 && d[5] <= 4) && (k3_tseg > 0 || (k3_tseg < 0 && __riscv_vlenb() == 32)) && s[5] != 1 && s[4] == 1 && d[4] >= 8 &&
            s[5] * 2 * 16 <= (1 << 20) && rows < 8 * 4 * mbpi_pool_size() && d[5] >= 4096) {
            const int64_t nu = (rows + 7) / 8 * ((d[5] + 1023) / 1024);
            par(nu, rows * d[5], hscopy_trc_range, &c);
            break;
        }
        { extern int k3_rowop_w; par(rows, rows * d[5] * (k3_copyfast && (s[5] == 1 || (s[4] == 1 && d[5] <= 4 && __riscv_vlenb() == 32)) ? k3_rowop_w : 1), hscopy_range, &c); }
        break;
    }
    case K_CATN: { extern int k3_rowop_w; par(P(1), P(1) * P(2) * 16 * k3_rowop_w, hcatn_range, &c); break; }
    case K_QUANTIZE_ROWS_S8:
        if (op->prep.kpad == I2CQ_MARK) break;          /* computed by the fused im2col (k3_f16_i2cq_run) */
        { extern int k3_rowop_w; k3_lay_par(op, P(0), P(0) * P(1) * k3_rowop_w, hqrows_range, &c); }
        break;
    case K_LINEAR_DQ_S8: case K_LINEAR3_DQ_S8: case K_LINEAR_DQ_ADD_S8: dq_run(g, op); break;
    case K_MAXPOOL2D:
        if (P(14) == 1) par(P(4) * P(5), P(1) * P(4) * P(5) * P(6) * P(7), hmaxpool_nhwc_range, &c);
        else par(P(0) * P(1), P(0) * P(1) * P(4) * P(5) * P(6) * P(7), hmaxpool_range, &c);
        break;
    case K_UPSAMPLE_NEAREST: par(P(0), P(0) * P(3) * P(4), hups_range, &c); break;
    case K_IM2COL:
        if (op->prep.kpad == BIL_MARK) { const bil_d *b_ = op->prep.wpack; par(b_->H2, (int64_t)b_->H2 * b_->W2 * b_->C * 4, bil_range, &c); break; }
        par(P(3) * P(4), P(3) * P(4) * P(0) * P(5) * P(6), him2col_range, &c); break;
    case K_CONV2D_GROUPED: par(P(1), P(1) * P(5) * P(6) * P(7) * P(8), (P(11) || P(12)) ? hdw_pad_range : hdw_range, &c);
        break;
    default: mbpi_ref_run(g, op);
    }
}

/* --dconv (kern_opt.c): input rows [r0, r1) of an NHWC binary16 map quantised per pixel (s = absmax / 127, round to
 * nearest even in the dynamic mode (no frm writes), clamp +-127) into q [nsl][Hp][Wp][16] (border offset PH, PW) and the
 * scale replicated 8 times into s8 [Hp][Wp][8]. IC <= 64 at e32 m2 (A100 reductions cost by LMUL: vfredmax m2 54 cycles,
 * m4 103) */
void k3_f16_dconv_q(const uint16_t *x, int IW, int IC, int PH, int PW, int Hp, int Wp, int nsl, int8_t *q, float *s8, int64_t r0, int64_t r1)
{
    const size_t plane = (size_t)Hp * Wp * 16;
    int8_t tmp[512] __attribute__((aligned(64)));
    for (int64_t r = r0; r < r1; r++)
        for (int iw = 0; iw < IW; iw++) {
            const _Float16 *px = (const _Float16 *)x + ((size_t)r * IW + iw) * IC;
            float s;
            if (IC <= 64 && __riscv_vsetvlmax_e32m2() >= (size_t)IC) {
                const size_t vl = __riscv_vsetvl_e32m2(IC);
                vfloat32m2_t v = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(px, vl), vl);
                const float amax = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m2_f32m1(__riscv_vfabs_v_f32m2(v, vl), __riscv_vfmv_s_f_f32m1(0.0f, 1), vl));
                s = amax > 0.0f ? amax / 127.0f : 1.0f;
                vint32m2_t qv = __riscv_vfcvt_x_f_v_i32m2(__riscv_vfmul_vf_f32m2(v, 1.0f / s, vl), vl);
                qv = __riscv_vmax_vx_i32m2(__riscv_vmin_vx_i32m2(qv, 127, vl), -127, vl);
                __riscv_vse8_v_i8mf2(tmp, __riscv_vnsra_wx_i8mf2(__riscv_vnsra_wx_i16m1(qv, 0, vl), 0, vl), vl);
            } else {
                const size_t vl = __riscv_vsetvl_e32m4(IC);
                vfloat32m4_t v = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(px, vl), vl);
                const float amax = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(v, vl), __riscv_vfmv_s_f_f32m1(0.0f, 1), vl));
                s = amax > 0.0f ? amax / 127.0f : 1.0f;
                vint32m4_t qv = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(v, 1.0f / s, vl), vl);
                qv = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(qv, 127, vl), -127, vl);
                __riscv_vse8_v_i8m1(tmp, __riscv_vnsra_wx_i8m1(__riscv_vnsra_wx_i16m2(qv, 0, vl), 0, vl), vl);
            }
            const size_t pix = (size_t)(r + PH) * Wp + iw + PW;
            const size_t v16 = __riscv_vsetvl_e8m1(16);
            for (int j = 0; j < nsl; j++) __riscv_vse8_v_i8m1(q + j * plane + pix * 16, __riscv_vle8_v_i8m1(tmp + 16 * j, v16), v16);
            const size_t v8 = __riscv_vsetvl_e32m1(8);
            __riscv_vse32_v_f32m1(s8 + pix * 8, __riscv_vfmv_v_f_f32m1(s, v8), v8);
        }
}

#include "kern_dconv.c"
/* (k3_a100ime) fp16 GEMMs on the A100 IME: compiled with this file (fp16 -march), so every build that compiles
 * kern_f16.c (this Makefile, the XPU-RT canonical walker) gets them without a build change */
#include "kern_hime.c"
