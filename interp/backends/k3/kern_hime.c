/* fp16 GEMMs on the K3 A100's IME (k3_a100ime): smt.vfwmadot, opt-in --hime 1 (any nonzero value; --hime 3 of the
 * idle-opt-k3-hgemm builds selects the same path). #included by kern_f16.c (fp16 -march), so every build that compiles
 * kern_f16.c links it.
 *
 * smt.vfwmadot vd, vs1, vs2 (funct6 100111, bit 25 = 1, funct3 100, opcode 0x2b; SEW 16, LMUL 1; A100 only, VLEN
 * 1024; the X100 raises SIGILL): C (8 x 8 fp32 in vd | vd+1, row-major) = round_f32(C + sum_k A[m][k] B[n][k]) with
 * A = vs1 (8 x 8 binary16, row-major M x K), B = vs2 (8 x 8 binary16, N x K row-major): 512 MACs, the products exact,
 * the 8-term sum plus C rounded once to fp32 (board probes k1-opt2 / k3_dconv: 0 ulp over 192000 sums), binary16
 * subnormal operands read as 0 (idle-opt fwprobe3 on the board: both operands; the Spike IME model flushes A only),
 * hence the power-of-two prescale below (--hime-scale). Peak issue 0.743 ns per instruction (689 GMAC/s per core).
 *
 * Numerics versus the RVV fp16 kernels (kern_f16.c, byte-identical to the reference C): those accumulate one exact
 * product per fp32 rounding in k order; here every 8 consecutive k are summed exactly and rounded once, the fp32
 * partial sums are the same otherwise. Not byte-identical; at least as accurate (subnormal operands are lifted
 * by the prescale; with --hime-scale 0 they contribute 0). Bias added in fp32 after the sum (the reference's position), one RNE
 * rounding to binary16 on store. --hime-check compares every IME op against the reference kernel (core/mb_interp.c).
 *
 * Layout. Weights W (N x K, any strides) packed once at load into [n-block of NR = 2 tiles][k-step][NR][8 x 8]
 * (16 output columns per block; N, K zero-padded, k-steps rounded up to even). Activations X (M x K row-major) packed
 * per call into [m-block of MR = 4 tiles][k-step][MR][8 x 8] (32 rows per block) by the k3ir vpack row network
 * (kern_opt.c; an fp16 tile row is 16 bytes, the int8 A100 tile row's geometry).
 *
 * Micro-kernel (board, k3_a100ime hime_bench): 4 x 2 tiles, 8 fp32 accumulator pairs (v16..v31), operands
 * double-buffered (vl4re16 A + vl2re16 B per step into two register sets): one core 276-302 GMAC/s from L1 / L2 /
 * TCM; the issue is serial (operand bytes at ~90-100 GB/s + 0.74 ns per vfwmadot = 287 GMAC/s model). Eight cores:
 * 287 each with both operands in TCM, ~110 with both in L1 (the cluster-shared vector-load path), 204-227 with A in
 * TCM and B streamed from memory. Hence: each worker packs its m-rows straight into its own TCM block (384 KiB,
 * kern_opt.c k3_tcm_get) and streams the packed weights.
 *
 * Work split: units (m-part h, n-group g), H x G = workers, chosen to minimise H |W| + G |X| (+ the re-reads of the
 * weights when an m-part needs several TCM chunks); consecutive workers share an n-group (same cluster, the weights
 * shared through its L2). */
#include <riscv_vector.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mb_interp.h"

typedef _Float16 h16;
int k3_hime = 1;            /* --hime 0/1 (default 1 since k3-a100-ime-default): fp16 GEMMs (linear, bmm_strided, matmul, conv2d) on the A100 IME */
int k3_hime_dbg = 0;        /* --hime-dbg: one line per IME GEMM call (first 200) */
int k3_hime_tcm = 1;        /* --hime-tcm 0/1: activations packed into the worker's TCM block */
int k3_hime_hg = 0;         /* --hime-hg H: force H m-parts (0: cost model) */
int k3_hime_epi = 1;        /* --hime-epi 0: rows staged in L1 and copied with 64-bit moves; 1: indexed vector stores */
int k3_hime_ppf = 0;        /* --hime-ppf 0/1: prefetch.r burst over the rows an operand pack reads (in-order core: the
                               vpack network's 8 row loads per 128-byte group otherwise wait one L2 / DRAM latency each) */
int k3_hime_btcm = 1;       /* --hime-btcm 0/1: weight n-block copied to a TCM slot when >= 2 m-blocks reuse it */
int k3_hime_bpf = 0;        /* --hime-bpf 0/1: prefetch.r the next weight n-block while the current one computes */
int k3_hime_fuse_epi = 1;   /* --hime-fepi 0/1: register epilogue for full binary16 blocks (kern42e) */
int k3_hime_pack2 = 1;      /* --hime-pack2 0/1: two-phase pack when several n-groups share an m-part (G > 1) */
int k3_hime_cz = 0;          /* --hime-cz 0/1: cbo.zero the output lines of a full 32-row x 32-column block pair before its
                               first store (no read-for-ownership of lines the two blocks overwrite completely); needs
                               the Zicboz block size 64 (riscv_hwprobe) and 64-byte aligned output rows */
int k3_hime_nost = 0;
int k3_hime_conv = 1;        /* --hime-conv 0/1: stride-1 conv2d on the IME through the direct path (else im2col) */        /* --hime-nost (measurement only, wrong outputs): the register epilogue stores nothing */
int k3_hime_pfw = 0;        /* --hime-pfw 0/1: prefetch.w the block's output rows before its K loop */
int k3_hime_scale = 3;      /* --hime-scale bits: 1 power-of-two prescale of 8-row A tiles that hold binary16 subnormals,
                               2 of weight n-tiles (at load) and runtime B operands (bmm); the IME reads subnormals as 0 */
long k3_hime_wscaled_ops;
long k3_hime_scaled_tiles, k3_hime_sub_tiles;
int k3_hime_mtail = 1;      /* --hime-mtail 0/1: partial last m-blocks with 1-3 m-tile kernels */
int k3_hime_prof = 0;       /* --hime-prof: ns in pack / K loop / epilogue summed over workers, printed at exit */
uint64_t k3_hime_ns[5];     /* pack, kernel, epilogue, B pack (bmm), weight n-block copies to TCM (inside kernel) */
long k3_hime_blocks, k3_hime_tcm_units, k3_hime_scr_units;

void k3_hime_prof_print(void)
{
    if (!k3_hime_prof) return;
    printf("HIME_PROF pack_ms=%.3f kernel_ms=%.3f epi_ms=%.3f bpack_ms=%.3f bcopy_ms=%.3f blocks=%ld units_tcm=%ld units_scratch=%ld scaled_tiles=%ld wscaled_ops=%ld (summed over workers)\n",
           k3_hime_ns[0] / 1e6, k3_hime_ns[1] / 1e6, k3_hime_ns[2] / 1e6, k3_hime_ns[3] / 1e6, k3_hime_ns[4] / 1e6, k3_hime_blocks, k3_hime_tcm_units,
           k3_hime_scr_units, k3_hime_scaled_tiles, k3_hime_wscaled_ops);
}
#ifndef K3_NO_IME
#define MR 4
#define NR 2
#define TB 128                        /* bytes per 8 x 8 binary16 tile */
#define TCM_BYTES ((size_t)0x60000)
int8_t *k3_tcm_get_any(void);
void k3_pack_vpack_rows_ld(const int8_t *r0, size_t ld, size_t K, int nrows, int8_t *d0, size_t dstr);

typedef struct k3_hime_w {
    int N, K, ks, nblk;               /* ks: k-steps of 8 (even) */
    h16 *wp;                          /* [nblk][ks][NR][64] */
    float *bp;                        /* [nblk][64]: the block's 16 bias values repeated 4 times (NULL: no bias) */
    float *cf;                        /* [nblk][64]: per column 2^-t of its n-tile's prescale (NULL: none) */
    int bsh;                          /* one prescale exponent for the whole operand (runtime B), 2^-bsh in the epilogue */
} k3_hime_w;

static inline void pf_rows(const void *base, int64_t ld_bytes, int nrows, size_t bytes)
{
    if (!k3_hime_ppf) return;
    for (int r = 0; r < nrows; r++) {
        const uint8_t *p = (const uint8_t *)base + (int64_t)r * ld_bytes, *e = p + bytes;
        for (p = (const uint8_t *)((uintptr_t)p & ~(uintptr_t)63); p < e; p += 64) __asm__ volatile("prefetch.r 0(%0)" ::"r"(p));
    }
}
static void *hm_xalloc(size_t n)
{
    void *p = aligned_alloc(256, (n + 511) & ~(size_t)255);
    memset(p, 0, (n + 511) & ~(size_t)255);
    return p;
}
static __thread void *hm_scr_p[4];
static __thread size_t hm_scr_n[4];
static void *hm_scratch(int i, size_t n)
{
    if (hm_scr_n[i] < n) {
        free(hm_scr_p[i]);
        hm_scr_n[i] = (n + 4095) & ~(size_t)4095;
        hm_scr_p[i] = aligned_alloc(256, hm_scr_n[i]);
    }
    return hm_scr_p[i];
}

int k3_hime_ks(int K) { int ks = (K + 7) / 8; return ks + (ks & 1); }

/* Prescale exponent of a binary16 block (rows x cols at row stride ld): 0 unless it holds a nonzero subnormal (the IME
 * reads binary16 subnormal operands, A and B, as 0); then the largest s <= 15 with max |x| 2^s <= 65504, so that x 2^s is
 * exact and normal for every element (0 if the block holds inf / NaN). Max and min-nonzero magnitudes accumulate in
 * vector registers, one reduction per block. */
static int mat_shift(const h16 *p, int64_t ld, int rows, int cols)
{
    const size_t vm = __riscv_vsetvlmax_e16m4();
    vuint16m4_t amax = __riscv_vmv_v_x_u16m4(0, vm), amin = __riscv_vmv_v_x_u16m4(0xffff, vm);
    for (int r = 0; r < rows; r++) {
        const uint16_t *x = (const uint16_t *)(p + (int64_t)r * ld);
        for (int c = 0; c < cols;) {
            const size_t vl = __riscv_vsetvl_e16m4(cols - c);
            const vuint16m4_t u = __riscv_vand_vx_u16m4(__riscv_vle16_v_u16m4(x + c, vl), 0x7fff, vl);
            amax = __riscv_vmaxu_vv_u16m4_tu(amax, amax, u, vl);
            amin = __riscv_vminu_vv_u16m4_tu(amin, amin, __riscv_vmerge_vxm_u16m4(u, 0xffff, __riscv_vmseq_vx_u16m4_b4(u, 0, vl), vl), vl);
            c += (int)vl;
        }
    }
    const uint16_t mx = (uint16_t)__riscv_vmv_x_s_u16m1_u16(__riscv_vredmaxu_vs_u16m4_u16m1(amax, __riscv_vmv_v_x_u16m1(0, 1), vm));
    const uint16_t mn = (uint16_t)__riscv_vmv_x_s_u16m1_u16(__riscv_vredminu_vs_u16m4_u16m1(amin, __riscv_vmv_v_x_u16m1(0xffff, 1), vm));
    if (mx >= 0x7c00 || mn > 0x3ff) return 0;
    _Float16 hv;
    memcpy(&hv, &mx, 2);
    const float m = (float)hv;
    int sh = 0;
    while (sh < 15 && m * __builtin_ldexpf(1.0f, sh + 1) <= 65504.0f) sh++;
    return sh;
}

/* pack W(n, k) = W[n * sn + k * sk] into w (allocated by the caller when buf != NULL) */
static void pack_w(k3_hime_w *w, const h16 *W, int64_t sn, int64_t sk, const signed char *tsh)
{
    const int N = w->N, K = w->K, ks = w->ks;
    for (int nb = 0; nb < w->nblk; nb++)
        for (int s = 0; s < ks; s++)
            for (int j = 0; j < NR; j++) {
                h16 *t = w->wp + (((size_t)nb * ks + s) * NR + j) * 64;
                for (int r = 0; r < 8; r++) {
                    const int n = nb * 16 + j * 8 + r;
                    for (int c = 0; c < 8; c++) {
                        const int k = s * 8 + c;
                        h16 v = (n < N && k < K) ? W[(int64_t)n * sn + (int64_t)k * sk] : (h16)0;
                        if (tsh && tsh[nb * NR + j]) v = (h16)((float)v * __builtin_ldexpf(1.0f, tsh[nb * NR + j]));   /* exact */
                        t[r * 8 + c] = v;
                    }
                }
            }
}

k3_hime_w *k3_hime_pack(const void *W, int64_t sn, int64_t sk, int N, int K, const void *bias)
{
    k3_hime_w *w = calloc(1, sizeof *w);
    w->N = N; w->K = K; w->ks = k3_hime_ks(K); w->nblk = (N + 15) / 16;
    w->wp = hm_xalloc((size_t)w->nblk * w->ks * NR * TB);
    /* (prescale) per n-tile exponent t: binary16 subnormal weights would be read as 0 */
    signed char *tsh = calloc((size_t)w->nblk * NR, 1);
    int any = 0;
    if (k3_hime_scale & 2)
        for (int nt = 0; nt < w->nblk * NR; nt++) {
            const int n0 = nt * 8, nr = N - n0 < 0 ? 0 : N - n0 > 8 ? 8 : N - n0;
            if (nr <= 0) continue;
            if (sk == 1) tsh[nt] = (signed char)mat_shift((const h16 *)W + (int64_t)n0 * sn, sn, nr, K);
            else {                                       /* strided k: scalar scan */
                float mx = 0.0f; int sub = 0, bad = 0;
                for (int r = 0; r < nr; r++) for (int k = 0; k < K; k++) {
                    const float v = (float)((const h16 *)W)[(int64_t)(n0 + r) * sn + (int64_t)k * sk], a = v < 0 ? -v : v;
                    if (!(a <= 65504.0f)) bad = 1;
                    if (a > 0 && a < 6.103515625e-05f) sub = 1;
                    if (a > mx) mx = a;
                }
                int t = 0;
                if (sub && !bad) while (t < 15 && mx * __builtin_ldexpf(1.0f, t + 1) <= 65504.0f) t++;
                tsh[nt] = (signed char)t;
            }
            any |= tsh[nt] != 0;
        }
    pack_w(w, W, sn, sk, any ? tsh : NULL);
    if (any) {
        w->cf = hm_xalloc(sizeof(float) * (size_t)w->nblk * 64);
        for (int nb = 0; nb < w->nblk; nb++)
            for (int q = 0; q < 64; q++) w->cf[(size_t)nb * 64 + q] = __builtin_ldexpf(1.0f, -tsh[nb * NR + (q & 15) / 8]);
        __atomic_add_fetch(&k3_hime_wscaled_ops, 1, __ATOMIC_RELAXED);
    }
    free(tsh);
    if (bias) {
        w->bp = hm_xalloc(sizeof(float) * (size_t)w->nblk * 64);
        const h16 *b = bias;
        for (int nb = 0; nb < w->nblk; nb++)
            for (int q = 0; q < 64; q++) {
                const int n = nb * 16 + (q & 15);
                w->bp[(size_t)nb * 64 + q] = n < N ? (float)b[n] : 0.0f;
            }
    }
    return w;
}
static void pack_rows_scaled(const h16 *r0, int64_t ld, int K, int nrows, int8_t *d0, size_t dstr, int s);
size_t k3_hime_wbytes(int N, int K) { return (size_t)((N + 15) / 16) * k3_hime_ks(K) * NR * TB; }
/* runtime operand (bmm / matmul B): pack into a caller buffer of k3_hime_wbytes(N, K) bytes, no bias */
void k3_hime_pack_into(k3_hime_w *w, void *buf, const void *W, int64_t sn, int64_t sk, int N, int K)
{
    w->N = N; w->K = K; w->ks = k3_hime_ks(K); w->nblk = (N + 15) / 16; w->wp = buf; w->bp = NULL; w->cf = NULL; w->bsh = 0;
    if (sk == 1 && (N & 7) == 0) {                     /* rows of contiguous k: the vpack row network */
        pf_rows(W, sn * 2, N, (size_t)K * 2);
        if (k3_hime_scale & 2) w->bsh = mat_shift(W, sn, N, K);
        const size_t dstr = (size_t)NR * TB, kb = (size_t)K * 2;
        for (int nb = 0; nb < w->nblk; nb++)
            for (int j = 0; j < NR; j++) {
                const int n0 = nb * 16 + j * 8, nr = N - n0 < 0 ? 0 : N - n0 > 8 ? 8 : N - n0;
                int8_t *d = (int8_t *)w->wp + (size_t)nb * w->ks * dstr + (size_t)j * TB;
                if (nr > 0 && w->bsh) pack_rows_scaled((const h16 *)W + (int64_t)n0 * sn, sn, K, nr, d, dstr, w->bsh);
                else if (nr > 0) k3_pack_vpack_rows_ld((const int8_t *)((const h16 *)W + (int64_t)n0 * sn), (size_t)sn * 2, kb, nr, d, dstr);
                else for (int s = 0; s < (K + 7) / 8; s++) memset(d + (size_t)s * dstr, 0, TB);
                if (w->ks > (K + 7) / 8) memset(d + (size_t)(w->ks - 1) * dstr, 0, TB);
            }
        return;
    }
    pack_w(w, W, sn, sk, NULL);
}
k3_hime_w *k3_hime_wdesc(void) { return calloc(1, sizeof(k3_hime_w)); }
int k3_hime_nblk(const k3_hime_w *w) { return w->nblk; }

/* ------------------------------------------------------------------ micro-kernel: one 32 x 16 block over all k */
#define W_(rd, rs1, rs2) ((0x27u << 26) | (1u << 25) | ((rs2) << 20) | ((rs1) << 15) | (4u << 12) | ((rd) << 7) | 0x2bu)
#define S_(x) #x
#define SS(x) S_(x)
#define MD(rd, a, b) ".word " SS(W_(rd, a, b)) "\n"
#define VCLOB "memory", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", \
    "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", \
    "v28", "v29", "v30", "v31"
/* a: [ks][4][64], b: [ks][2][64], ks even; cb: [4][2][64] fp32 tiles out */
static void kern42(const h16 *a, const h16 *b, float *cb, long ks)
{
    long h = ks / 2;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n"
        "vmv.v.i v16, 0\n vmv.v.i v18, 0\n vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "vsetvli t0, zero, e16, m1, ta, ma\n"
        "vl4re16.v v4, (%[a])\n vl2re16.v v0, (%[b])\n"
        "1:\n addi t1, %[a], 512\n vl4re16.v v8, (t1)\n addi t1, %[b], 256\n vl2re16.v v2, (t1)\n"
        MD(16, 4, 0) MD(18, 4, 1) MD(20, 5, 0) MD(22, 5, 1) MD(24, 6, 0) MD(26, 6, 1) MD(28, 7, 0) MD(30, 7, 1)
        "addi %[a], %[a], 1024\n addi %[b], %[b], 512\n addi %[k], %[k], -1\n"
        "beqz %[k], 2f\n vl4re16.v v4, (%[a])\n vl2re16.v v0, (%[b])\n 2:\n"
        MD(16, 8, 2) MD(18, 8, 3) MD(20, 9, 2) MD(22, 9, 3) MD(24, 10, 2) MD(26, 10, 3) MD(28, 11, 2) MD(30, 11, 3)
        "bnez %[k], 1b\n"
        "vs8r.v v16, (%[c])\n addi t1, %[c], 1024\n vs8r.v v24, (t1)\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(h) : [c] "r"(cb) : VCLOB);
}


/* m-tail kernels: the last m-block's first mr tiles only (A step stride stays 4 tiles = 512 B), same 2 n-tiles,
 * double-buffered; accumulators stored as tiles [i][j] from cb */
static void kern32(const h16 *a, const h16 *b, float *cb, long ks)
{
    long h = ks / 2;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n"
        "vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "vsetvli t0, zero, e16, m1, ta, ma\n"
        "vl2re16.v v4, (%[a])\n addi t1, %[a], 256\n vl1re16.v v6, (t1)\n vl2re16.v v0, (%[b])\n"
        "1:\n addi t1, %[a], 512\n vl2re16.v v8, (t1)\n addi t1, %[a], 768\n vl1re16.v v10, (t1)\n addi t1, %[b], 256\n vl2re16.v v2, (t1)\n"
        MD(20, 4, 0) MD(22, 4, 1) MD(24, 5, 0) MD(26, 5, 1) MD(28, 6, 0) MD(30, 6, 1)
        "addi %[a], %[a], 1024\n addi %[b], %[b], 512\n addi %[k], %[k], -1\n"
        "beqz %[k], 2f\n vl2re16.v v4, (%[a])\n addi t1, %[a], 256\n vl1re16.v v6, (t1)\n vl2re16.v v0, (%[b])\n 2:\n"
        MD(20, 8, 2) MD(22, 8, 3) MD(24, 9, 2) MD(26, 9, 3) MD(28, 10, 2) MD(30, 10, 3)
        "bnez %[k], 1b\n"
        "vs4r.v v20, (%[c])\n addi t1, %[c], 512\n vs8r.v v24, (t1)\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(h) : [c] "r"(cb) : VCLOB);
}
static void kern22(const h16 *a, const h16 *b, float *cb, long ks)
{
    long h = ks / 2;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n"
        "vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "vsetvli t0, zero, e16, m1, ta, ma\n"
        "vl2re16.v v4, (%[a])\n vl2re16.v v0, (%[b])\n"
        "1:\n addi t1, %[a], 512\n vl2re16.v v8, (t1)\n addi t1, %[b], 256\n vl2re16.v v2, (t1)\n"
        MD(24, 4, 0) MD(26, 4, 1) MD(28, 5, 0) MD(30, 5, 1)
        "addi %[a], %[a], 1024\n addi %[b], %[b], 512\n addi %[k], %[k], -1\n"
        "beqz %[k], 2f\n vl2re16.v v4, (%[a])\n vl2re16.v v0, (%[b])\n 2:\n"
        MD(24, 8, 2) MD(26, 8, 3) MD(28, 9, 2) MD(30, 9, 3)
        "bnez %[k], 1b\n"
        "vs8r.v v24, (%[c])\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(h) : [c] "r"(cb) : VCLOB);
}
static void kern12(const h16 *a, const h16 *b, float *cb, long ks)
{
    long h = ks / 2;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n"
        "vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "vsetvli t0, zero, e16, m1, ta, ma\n"
        "vl1re16.v v4, (%[a])\n vl2re16.v v0, (%[b])\n"
        "1:\n addi t1, %[a], 512\n vl1re16.v v8, (t1)\n addi t1, %[b], 256\n vl2re16.v v2, (t1)\n"
        MD(28, 4, 0) MD(30, 4, 1)
        "addi %[a], %[a], 1024\n addi %[b], %[b], 512\n addi %[k], %[k], -1\n"
        "beqz %[k], 2f\n vl1re16.v v4, (%[a])\n vl2re16.v v0, (%[b])\n 2:\n"
        MD(28, 8, 2) MD(30, 8, 3)
        "bnez %[k], 1b\n"
        "vs4r.v v28, (%[c])\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(h) : [c] "r"(cb) : VCLOB);
}
static inline void kern_mr(const h16 *a, const h16 *b, float *cb, long ks, int mr)
{
    if (mr >= 4 || !k3_hime_mtail) kern42(a, b, cb, ks);
    else if (mr == 3) kern32(a, b, cb, ks);
    else if (mr == 2) kern22(a, b, cb, ks);
    else kern12(a, b, cb, ks);
}


/* 4 x 2 block with the epilogue in registers (full 32 x 16 block, binary16 output): after the K loop the accumulator pairs
 * are zipped (smt.vpack 32-byte chunks) into v0..v15 = output rows 0..31 of 16 fp32 (two rows per register), then
 * y = acc cf (column prescale) f_i (row-tile prescale) + bias (relu) at e32 m8 / m4, narrowed to binary16 (the
 * destination overlaps the lowest part of the source group) and stored with four 32-element indexed stores (8 rows
 * of 4 64-bit chunks each). Same values and roundings as epi42: one fp32 add, one RNE narrowing. */
#define ZP(vd, a, b) ".word " SS((0x2bu | ((vd) << 7) | (2u << 12) | ((a) << 15) | ((b) << 20) | (0x33u << 25))) "\n"
static const float g_zero64[64] __attribute__((aligned(64)));
static void kern42e(const h16 *a, const h16 *b, long ks, const float *bias, const float *cf, const float *fr, long flags,
                    void *y, long P, const uint64_t *idx)
{
    long h = ks / 2;
    uint8_t *y8 = (uint8_t *)y + 8 * P, *y16 = (uint8_t *)y + 16 * P, *y24 = (uint8_t *)y + 24 * P;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n"
        "vmv.v.i v16, 0\n vmv.v.i v18, 0\n vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "vsetvli t0, zero, e16, m1, ta, ma\n"
        "vl4re16.v v4, (%[a])\n vl2re16.v v0, (%[b])\n"
        "1:\n addi t1, %[a], 512\n vl4re16.v v8, (t1)\n addi t1, %[b], 256\n vl2re16.v v2, (t1)\n"
        MD(16, 4, 0) MD(18, 4, 1) MD(20, 5, 0) MD(22, 5, 1) MD(24, 6, 0) MD(26, 6, 1) MD(28, 7, 0) MD(30, 7, 1)
        "addi %[a], %[a], 1024\n addi %[b], %[b], 512\n addi %[k], %[k], -1\n"
        "beqz %[k], 2f\n vl4re16.v v4, (%[a])\n vl2re16.v v0, (%[b])\n 2:\n"
        MD(16, 8, 2) MD(18, 8, 3) MD(20, 9, 2) MD(22, 9, 3) MD(24, 10, 2) MD(26, 10, 3) MD(28, 11, 2) MD(30, 11, 3)
        "bnez %[k], 1b\n"
        /* zips: m-tile i = tiles (i,0) v16+4i | v17+4i, (i,1) v18+4i | v19+4i */
        "li t0, 128\n vsetvli zero, t0, e8, m1, ta, ma\n"
        ZP(0, 16, 18) ZP(2, 17, 19) ZP(4, 20, 22) ZP(6, 21, 23) ZP(8, 24, 26) ZP(10, 25, 27) ZP(12, 28, 30) ZP(14, 29, 31)
        "li t0, 64\n vsetvli zero, t0, e32, m2, ta, ma\n vle32.v v16, (%[bias])\n"
        "vmv2r.v v18, v16\n vmv2r.v v20, v16\n vmv2r.v v22, v16\n"
        "andi t1, %[fl], 2\n beqz t1, 3f\n"
        "vle32.v v24, (%[cf])\n vmv2r.v v26, v24\n vmv2r.v v28, v24\n vmv2r.v v30, v24\n"
        "li t0, 256\n vsetvli zero, t0, e32, m8, ta, ma\n vfmul.vv v0, v0, v24\n vfmul.vv v8, v8, v24\n"
        "3:\n andi t1, %[fl], 4\n beqz t1, 4f\n"
        "li t0, 128\n vsetvli zero, t0, e32, m4, ta, ma\n"
        "flw ft0, 0(%[fr])\n flw ft1, 4(%[fr])\n flw ft2, 8(%[fr])\n flw ft3, 12(%[fr])\n"
        "vfmul.vf v0, v0, ft0\n vfmul.vf v4, v4, ft1\n vfmul.vf v8, v8, ft2\n vfmul.vf v12, v12, ft3\n"
        "4:\n li t0, 256\n vsetvli zero, t0, e32, m8, ta, ma\n vfadd.vv v0, v0, v16\n vfadd.vv v8, v8, v16\n"
        "andi t1, %[fl], 1\n beqz t1, 5f\n fmv.w.x ft0, zero\n vfmax.vf v0, v0, ft0\n vfmax.vf v8, v8, ft0\n"
        "5:\n vsetvli zero, t0, e16, m4, ta, ma\n vfncvt.f.f.w v0, v0\n vfncvt.f.f.w v8, v8\n"
        "andi t1, %[fl], 8\n bnez t1, 6f\n"
        "li t0, 32\n vsetvli zero, t0, e64, m2, ta, ma\n vle64.v v16, (%[idx])\n"
        "vsuxei64.v v0, (%[y0]), v16\n vsuxei64.v v2, (%[y8]), v16\n vsuxei64.v v8, (%[y16]), v16\n vsuxei64.v v10, (%[y24]), v16\n"
        "6:\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(h)
        : [bias] "r"(bias), [cf] "r"(cf), [fr] "r"(fr), [fl] "r"(flags), [idx] "r"(idx), [y0] "r"(y), [y8] "r"(y8), [y16] "r"(y16), [y24] "r"(y24)
        : VCLOB, "ft0", "ft1", "ft2", "ft3");
}

/* smt.vpack.vv vd, vs1, vs2, 2 (A100): vd | vd+1 = vs1[32 B chunk 0] vs2[chunk 0] vs1[chunk 1] ... */
__asm__(".macro k3h_vpack32 vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (2<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x33<<25))\n"
        ".endm\n"
        ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
        " .set v\\n, \\n\n"
        ".endr\n");
#define HZIP32(d, a, b) __asm__ volatile("k3h_vpack32 %0, %1, %2" : "=&vr"(d) : "vr"(a), "vr"(b))

typedef struct {
    const k3_hime_w *w;
    const h16 *x; int64_t ldx; int M;
    void *y; int64_t ldy; int out16, relu;
} hg_args;


/* per-thread m-tile exponents of the packed chunk (scale 2^s applied in the pack, 2^-s in the epilogue) */
static __thread signed char *g_ts;
static __thread size_t g_tsn;
static __thread uint64_t g_idx_p;                    /* row pitch the index vectors were built for */
static __thread uint64_t g_idx16[16] __attribute__((aligned(64))), g_idx32[32] __attribute__((aligned(64))), g_idx32h[32] __attribute__((aligned(64)));

/* epilogue of block (mb, nb): tiles cb [i][j][8 x 8] -> rows of 16 columns (two 32-byte zips per m-tile),
 * y = acc 2^-s + bias (one rounding: the product is exact), relu, binary16 RNE (or fp32); full 8-row x 16-column
 * tiles leave with one indexed store per 4 rows (--hime-epi 1), the rest through an L1 stage and 64-bit moves */
static void epi42(const hg_args *g, const float *cb, int mb, int nb, const signed char *ts)
{
    const int m0 = mb * 32, n0 = nb * 16, rows = g->M - m0 < 32 ? g->M - m0 : 32;
    const int ncol = g->w->N - n0 < 16 ? g->w->N - n0 : 16;
    const float *bp = g->w->bp ? g->w->bp + (size_t)nb * 64 : NULL;
    const float *cfp = g->w->cf ? g->w->cf + (size_t)nb * 64 : NULL;
    uint64_t st[32 * 8] __attribute__((aligned(64)));  /* 32 rows x 64 B (fp32) or 32 B (fp16) */
    const size_t vl64 = __riscv_vsetvl_e32m2(64);
    vfloat32m2_t bv = bp ? __riscv_vle32_v_f32m2(bp, vl64) : __riscv_vfmv_v_f_f32m2(0.0f, vl64);
    vfloat32m2_t cv = cfp ? __riscv_vle32_v_f32m2(cfp, vl64) : bv;
    const int idx = k3_hime_epi == 1 && ncol == 16;
    int staged = 0;
    for (int i = 0; i < 4 && i * 8 < rows; i++) {
        const int8_t *t0 = (const int8_t *)(cb + (size_t)(i * 2 + 0) * 64), *t1 = (const int8_t *)(cb + (size_t)(i * 2 + 1) * 64);
        __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"(128L));
        vint8m1_t lo0 = __riscv_vle8_v_i8m1(t0, 128), hi0 = __riscv_vle8_v_i8m1(t0 + 128, 128);
        vint8m1_t lo1 = __riscv_vle8_v_i8m1(t1, 128), hi1 = __riscv_vle8_v_i8m1(t1 + 128, 128);
        vint8m2_t r03, r47;
        HZIP32(r03, lo0, lo1);
        HZIP32(r47, hi0, hi1);
        const size_t vl = __riscv_vsetvl_e32m2(64);
        vfloat32m2_t a0 = __riscv_vreinterpret_v_i32m2_f32m2(__riscv_vreinterpret_v_i8m2_i32m2(r03));
        vfloat32m2_t a1 = __riscv_vreinterpret_v_i32m2_f32m2(__riscv_vreinterpret_v_i8m2_i32m2(r47));
        vfloat32m2_t y0, y1;
        if (cfp) { a0 = __riscv_vfmul_vv_f32m2(a0, cv, vl); a1 = __riscv_vfmul_vv_f32m2(a1, cv, vl); }   /* exact: 2^-t */
        const int sh = (ts ? ts[i] : 0) + g->w->bsh;
        if (sh) {
            const float f = __builtin_ldexpf(1.0f, -sh);
            y0 = __riscv_vfmadd_vf_f32m2(a0, f, bv, vl);
            y1 = __riscv_vfmadd_vf_f32m2(a1, f, bv, vl);
        } else { y0 = __riscv_vfadd_vv_f32m2(a0, bv, vl); y1 = __riscv_vfadd_vv_f32m2(a1, bv, vl); }
        if (g->relu) { y0 = __riscv_vfmax_vf_f32m2(y0, 0.0f, vl); y1 = __riscv_vfmax_vf_f32m2(y1, 0.0f, vl); }
        const int full = idx && rows - i * 8 >= 8;
        if (g->out16) {
            vfloat16m1_t h0 = __riscv_vfncvt_f_f_w_f16m1(y0, vl), h1 = __riscv_vfncvt_f_f_w_f16m1(y1, vl);
            if (full) {
                uint8_t *d = (uint8_t *)((h16 *)g->y + (size_t)(m0 + i * 8) * g->ldy + n0);
                const size_t v16 = __riscv_vsetvl_e64m1(16);
                const vuint64m1_t ix = __riscv_vle64_v_u64m1(g_idx16, v16);
                __riscv_vsuxei64_v_u64m1((uint64_t *)d, ix, __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(h0)), v16);
                __riscv_vsuxei64_v_u64m1((uint64_t *)(d + 4 * g->ldy * 2), ix, __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(h1)), v16);
            } else {
                h16 *s16 = (h16 *)st + (size_t)i * 8 * 16;
                __riscv_vse16_v_f16m1(s16, h0, vl);
                __riscv_vse16_v_f16m1(s16 + 64, h1, vl);
                staged |= 1 << i;
            }
        } else {
            if (full) {
                uint8_t *d = (uint8_t *)((float *)g->y + (size_t)(m0 + i * 8) * g->ldy + n0);
                const size_t v32 = __riscv_vsetvl_e64m2(32);
                const vuint64m2_t ix = __riscv_vle64_v_u64m2(g_idx32, v32);
                __riscv_vsuxei64_v_u64m2((uint64_t *)d, ix, __riscv_vreinterpret_v_u32m2_u64m2(__riscv_vreinterpret_v_f32m2_u32m2(y0)), v32);
                __riscv_vsuxei64_v_u64m2((uint64_t *)(d + 4 * g->ldy * 4), ix, __riscv_vreinterpret_v_u32m2_u64m2(__riscv_vreinterpret_v_f32m2_u32m2(y1)), v32);
            } else {
                float *s32 = (float *)st + (size_t)i * 8 * 16;
                __riscv_vse32_v_f32m2(s32, y0, vl);
                __riscv_vse32_v_f32m2(s32 + 64, y1, vl);
                staged |= 1 << i;
            }
        }
    }
    if (!staged) return;
    for (int r = 0; r < rows; r++) {
        if (!(staged >> (r / 8) & 1)) continue;
        if (g->out16) {
            const uint64_t *s = st + (size_t)r * 4;
            h16 *d = (h16 *)g->y + (size_t)(m0 + r) * g->ldy + n0;
            if (ncol == 16 && !((uintptr_t)d & 7)) {
                uint64_t *dd = (uint64_t *)d;
                const uint64_t a = s[0], b = s[1], c = s[2], e = s[3];
                dd[0] = a; dd[1] = b; dd[2] = c; dd[3] = e;
            } else memcpy(d, s, (size_t)ncol * 2);
        } else {
            const uint64_t *s = st + (size_t)r * 8;
            float *d = (float *)g->y + (size_t)(m0 + r) * g->ldy + n0;
            if (ncol == 16 && !((uintptr_t)d & 7)) {
                uint64_t *dd = (uint64_t *)d;
                for (int q = 0; q < 8; q++) dd[q] = s[q];
            } else memcpy(d, s, (size_t)ncol * 4);
        }
    }
}
static void build_idx(const hg_args *g)
{
    const uint64_t P = (uint64_t)g->ldy * (g->out16 ? 2 : 4);
    if (g_idx_p == P + (g->out16 ? 1 : 0)) return;
    for (int i = 0; i < 16; i++) g_idx16[i] = (uint64_t)(i >> 2) * P + (uint64_t)(i & 3) * 8;
    for (int i = 0; i < 32; i++) g_idx32[i] = (uint64_t)(i >> 3) * P + (uint64_t)(i & 7) * 8;
    for (int i = 0; i < 32; i++) g_idx32h[i] = (uint64_t)(i >> 2) * P + (uint64_t)(i & 3) * 8;
    g_idx_p = P + (g->out16 ? 1 : 0);
}

/* smt.vpack.vv vd, vs1, vs2, 1: 16-byte chunk zip (the k3ir row network, kern_opt.c pack_vpack_rows_ld) */
__asm__(".macro k3h_vpack16 vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (1<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x33<<25))\n"
        ".endm\n");
#define HZIP16(d, a, b) __asm__ volatile("k3h_vpack16 %0, %1, %2" : "=&vr"(d) : "vr"(a), "vr"(b))
/* nrows (<= 8) binary16 rows at stride ld elements, K elements each, times 2^s (exact: s keeps every value finite) ->
 * [k-step][dstr bytes][8 x 8] tiles (rows past nrows and k past K zero) */
static void pack_rows_scaled(const h16 *r0, int64_t ld, int K, int nrows, int8_t *d0, size_t dstr, int s)
{
    const h16 *rp[8];
    for (int r = 0; r < 8; r++) rp[r] = r < nrows ? r0 + (size_t)r * ld : NULL;
    const size_t ksr = (size_t)(K + 7) / 8;
    const _Float16 f = (_Float16)__builtin_ldexpf(1.0f, s);
    for (int kb = 0; kb < K; kb += 64) {
        const size_t rem = K - kb < 64 ? (size_t)(K - kb) : 64, vl = __riscv_vsetvl_e16m1(rem);
        vfloat16m1_t z = __riscv_vfmv_v_f_f16m1((_Float16)0.0f, __riscv_vsetvl_e16m1(64));
#define LR(r) (rp[r] ? __riscv_vfmul_vf_f16m1_tu(z, __riscv_vle16_v_f16m1_tu(z, rp[r] + kb, vl), f, vl) : z)
        vfloat16m1_t f0 = LR(0), f1 = LR(1), f2 = LR(2), f3 = LR(3), f4 = LR(4), f5 = LR(5), f6 = LR(6), f7 = LR(7);
#undef LR
        __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"(128L));
#define B8(v) __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vreinterpret_v_u16m1_u8m1(__riscv_vreinterpret_v_f16m1_u16m1(v)))
        vint8m1_t a0 = B8(f0), a1 = B8(f1), a2 = B8(f2), a3 = B8(f3), a4 = B8(f4), a5 = B8(f5), a6 = B8(f6), a7 = B8(f7);
#undef B8
        vint8m2_t p0, p1, p2, p3, q0, q1, q2, q3, o0, o1, o2, o3;
        HZIP16(p0, a0, a4); HZIP16(p1, a1, a5); HZIP16(p2, a2, a6); HZIP16(p3, a3, a7);
        HZIP16(q0, __riscv_vget_v_i8m2_i8m1(p0, 0), __riscv_vget_v_i8m2_i8m1(p2, 0));
        HZIP16(q1, __riscv_vget_v_i8m2_i8m1(p0, 1), __riscv_vget_v_i8m2_i8m1(p2, 1));
        HZIP16(q2, __riscv_vget_v_i8m2_i8m1(p1, 0), __riscv_vget_v_i8m2_i8m1(p3, 0));
        HZIP16(q3, __riscv_vget_v_i8m2_i8m1(p1, 1), __riscv_vget_v_i8m2_i8m1(p3, 1));
        HZIP16(o0, __riscv_vget_v_i8m2_i8m1(q0, 0), __riscv_vget_v_i8m2_i8m1(q2, 0));
        HZIP16(o1, __riscv_vget_v_i8m2_i8m1(q0, 1), __riscv_vget_v_i8m2_i8m1(q2, 1));
        HZIP16(o2, __riscv_vget_v_i8m2_i8m1(q1, 0), __riscv_vget_v_i8m2_i8m1(q3, 0));
        HZIP16(o3, __riscv_vget_v_i8m2_i8m1(q1, 1), __riscv_vget_v_i8m2_i8m1(q3, 1));
        int8_t *d = d0 + (size_t)(kb / 8) * dstr;
        const size_t ns = ksr - kb / 8 < 8 ? ksr - kb / 8 : 8, v128 = __riscv_vsetvl_e8m1(128);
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
/* pack m-blocks [mb0, mb1) of X into dst ([mb][ks][4][64]); ts[m-tile - 4 mb0] = the m-tile's prescale exponent */
static void pack_x(const hg_args *g, int mb0, int mb1, int8_t *dst, signed char *ts)
{
    const int K = g->w->K, ks = g->w->ks, ksr = (K + 7) / 8;
    const size_t dstr = (size_t)MR * TB, mbb = (size_t)ks * dstr;
    for (int mb = mb0; mb < mb1; mb++) {
        int8_t *d = dst + (size_t)(mb - mb0) * mbb;
        {
            const int r0 = mb * 32, nr = g->M - r0 > 32 ? 32 : g->M - r0;
            pf_rows(g->x + (size_t)r0 * g->ldx, g->ldx * 2, nr, (size_t)K * 2);
        }
        for (int i = 0; i < MR; i++) {
            const int r0 = mb * 32 + i * 8, nr = g->M - r0 < 0 ? 0 : g->M - r0 > 8 ? 8 : g->M - r0;
            int sh = 0;
            if (nr > 0 && (k3_hime_scale & 1)) {
                sh = mat_shift(g->x + (size_t)r0 * g->ldx, g->ldx, nr, K);
                if (k3_hime_prof && sh) __atomic_add_fetch(&k3_hime_scaled_tiles, 1, __ATOMIC_RELAXED);
            }
            ts[(mb - mb0) * MR + i] = (signed char)sh;
            if (nr > 0 && sh) pack_rows_scaled(g->x + (size_t)r0 * g->ldx, g->ldx, K, nr, d + (size_t)i * TB, dstr, sh);
            else if (nr > 0) k3_pack_vpack_rows_ld((const int8_t *)(g->x + (size_t)r0 * g->ldx), (size_t)g->ldx * 2, (size_t)K * 2, nr,
                                                   d + (size_t)i * TB, dstr);
            else for (int s = 0; s < ksr; s++) memset(d + (size_t)s * dstr + (size_t)i * TB, 0, TB);
        }
        if (ks > ksr) memset(d + (size_t)ksr * dstr, 0, dstr);
    }
}

typedef struct { hg_args a; int H, G, mpp, npg, mblk; const int8_t *xp; const signed char *xts; } hg_ctx;   /* xp: X packed once (two-phase) */

/* Zicboz block size from riscv_hwprobe (key 6), 0 when the kernel does not report Zicboz (key 4 bit 6) */
#include <unistd.h>
#include <sys/syscall.h>
static int cz_block(void)
{
    static int bs = -1;
    if (bs >= 0) return bs;
    struct { int64_t key; uint64_t value; } pr[2] = {{4, 0}, {6, 0}};
    bs = 0;
    if (syscall(258, pr, 2, 0, NULL, 0) == 0 && pr[0].key == 4 && (pr[0].value >> 6 & 1) && pr[1].key == 6) bs = (int)pr[1].value;
    return bs;
}
static void hg_unit(const hg_ctx *c, int h, int gi)
{
    const k3_hime_w *w = c->a.w;
    const int mb0 = h * c->mpp, mb1 = mb0 + c->mpp < c->mblk ? mb0 + c->mpp : c->mblk;
    const int nb0 = gi * c->npg, nb1 = nb0 + c->npg < w->nblk ? nb0 + c->npg : w->nblk;
    if (mb0 >= mb1 || nb0 >= nb1) return;
    const size_t mbb = (size_t)w->ks * MR * TB, nbb = (size_t)w->ks * NR * TB;
    int8_t *ab = NULL;
    int cap = 0;
    int8_t *bslot = NULL;
    if (k3_hime_tcm) {
        ab = k3_tcm_get_any();
        cap = ab ? (int)(TCM_BYTES / mbb) : 0;
        if (ab && k3_hime_btcm && mb1 - mb0 >= 2 && TCM_BYTES >= 2 * mbb + nbb) {   /* A chunk + one B slot */
            cap = (int)((TCM_BYTES - nbb) / mbb);
            bslot = ab + (size_t)cap * mbb;
        }
    }
    if (cap < 1) {                                      /* no TCM (or one m-block larger than it): L2 hm_scratch */
        cap = (int)(((size_t)256 << 10) / mbb);
        if (cap < 1) cap = 1;
        if (cap > mb1 - mb0) cap = mb1 - mb0;
        ab = hm_scratch(0, (size_t)cap * mbb);
    }
    float *cb = hm_scratch(1, 8 * 64 * sizeof(float));
    if (g_tsn < (size_t)cap * MR) { free(g_ts); g_tsn = (size_t)cap * MR; g_ts = malloc(g_tsn); }
    build_idx(&c->a);
    const int pr = k3_hime_prof;
    uint64_t tp = 0, tk = 0, te = 0, tb = 0, t0 = 0, t1;
    const int cz = k3_hime_cz && c->a.out16 && cz_block() == 64 && !((uintptr_t)c->a.y & 63) && !((c->a.ldy * 2) & 63);
    if (pr) __atomic_add_fetch(ab == hm_scr_p[0] ? &k3_hime_scr_units : &k3_hime_tcm_units, 1, __ATOMIC_RELAXED);
    for (int c0 = mb0; c0 < mb1; c0 += cap) {
        const int c1 = c0 + cap < mb1 ? c0 + cap : mb1;
        if (pr) t0 = mbpi_now_ns();
        int8_t *ac = ab;
        if (c->xp) {                                   /* two-phase: the shared packed chunk copied to TCM (1 KB moves) */
            const int8_t *src = c->xp + (size_t)c0 * mbb;
            const size_t nbyt = (size_t)(c1 - c0) * mbb;
            if (ab == hm_scr_p[0]) ac = (int8_t *)src;     /* no TCM: read the shared buffer in place */
            else for (size_t o = 0; o < nbyt; o += 1024)
                __asm__ volatile("vl8re8.v v0, (%0)\n vs8r.v v0, (%1)" ::"r"(src + o), "r"(ab + o) : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
            memcpy(g_ts, c->xts + (size_t)c0 * MR, (size_t)(c1 - c0) * MR);
        } else
        pack_x(&c->a, c0, c1, ab, g_ts);
        if (pr) { t1 = mbpi_now_ns(); tp += t1 - t0; t0 = t1; }
        for (int nb = nb0; nb < nb1; nb++) {
            const h16 *bb = w->wp + (size_t)nb * (nbb / 2);
            if (bslot && c1 - c0 >= 2) {             /* copy to TCM (1 KB whole-register moves), prefetch the next n-block */
                if (pr) t0 = mbpi_now_ns();
                const int8_t *src = (const int8_t *)bb;
                for (size_t o = 0; o < nbb; o += 1024)
                    __asm__ volatile("vl8re8.v v0, (%0)\n vs8r.v v0, (%1)" ::"r"(src + o), "r"(bslot + o) : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
                bb = (const h16 *)bslot;
                if (nb + 1 < nb1) pf_rows(w->wp + (size_t)(nb + 1) * (nbb / 2), 0, 1, nbb);
                if (pr) { t1 = mbpi_now_ns(); tb += t1 - t0; t0 = t1; }
            } else if (k3_hime_bpf && nb + 1 < nb1)      /* streamed weights: the next n-block's lines in flight */
                pf_rows(w->wp + (size_t)(nb + 1) * (nbb / 2), 0, 1, nbb);
            for (int mb = c0; mb < c1; mb++) {
                if (k3_hime_pfw) {                      /* write-allocate misses overlap the K loop */
                    const int rows = c->a.M - mb * 32 < 32 ? c->a.M - mb * 32 : 32;
                    const size_t es = c->a.out16 ? 2 : 4;
                    const uint8_t *o = (const uint8_t *)c->a.y + ((size_t)mb * 32 * c->a.ldy + (size_t)nb * 16) * es;
                    for (int r = 0; r < rows; r++, o += c->a.ldy * es) __asm__ volatile("prefetch.w 0(%0)" ::"r"(o));
                }
                const signed char *tsb = g_ts + (size_t)(mb - c0) * MR;
                if (k3_hime_fuse_epi && c->a.out16 && c->a.M - mb * 32 >= 32 && w->N - nb * 16 >= 16 && !(c->a.ldy & 3)) {
                    float fr[4];
                    long fl = c->a.relu ? 1 : 0;
                    if (w->cf) fl |= 2;
                    if (k3_hime_nost) fl |= 8;
                    if (cz && !(nb & 1) && nb + 1 < nb1 && (nb + 2) * 16 <= w->N) {   /* the pair (nb, nb + 1) covers the lines */
                        uint8_t *o = (uint8_t *)((h16 *)c->a.y + (size_t)mb * 32 * c->a.ldy + (size_t)nb * 16);
                        for (int r = 0; r < 32; r++, o += c->a.ldy * 2) __asm__ volatile("cbo.zero (%0)" ::"r"(o) : "memory");
                    }
                    for (int i = 0; i < 4; i++) {
                        const int sh = tsb[i] + w->bsh;
                        fr[i] = __builtin_ldexpf(1.0f, -sh);
                        if (sh) fl |= 4;
                    }
                    kern42e((const h16 *)(ac + (size_t)(mb - c0) * mbb), bb, w->ks, w->bp ? w->bp + (size_t)nb * 64 : g_zero64,
                            w->cf ? w->cf + (size_t)nb * 64 : g_zero64, fr, fl,
                            (h16 *)c->a.y + (size_t)mb * 32 * c->a.ldy + (size_t)nb * 16, c->a.ldy * 2, g_idx32h);
                    if (pr) { t1 = mbpi_now_ns(); tk += t1 - t0; t0 = t1; }
                    continue;
                }
                kern_mr((const h16 *)(ac + (size_t)(mb - c0) * mbb), bb, cb, w->ks, (c->a.M - mb * 32 + 7) / 8);
                if (pr) { t1 = mbpi_now_ns(); tk += t1 - t0; t0 = t1; }
                epi42(&c->a, cb, mb, nb, tsb);
                if (pr) { t1 = mbpi_now_ns(); te += t1 - t0; t0 = t1; }
            }
        }
    }
    if (pr) {
        __atomic_add_fetch(&k3_hime_ns[0], tp, __ATOMIC_RELAXED);
        __atomic_add_fetch(&k3_hime_ns[1], tk, __ATOMIC_RELAXED);
        __atomic_add_fetch(&k3_hime_ns[2], te, __ATOMIC_RELAXED);
        __atomic_add_fetch(&k3_hime_ns[4], tb, __ATOMIC_RELAXED);
        __atomic_add_fetch(&k3_hime_blocks, (long)(mb1 - mb0) * (nb1 - nb0), __ATOMIC_RELAXED);
    }
}
typedef struct { const hg_args *a; int8_t *dst; signed char *ts; size_t mbb; } hp_ctx;
static void hp_range(void *vc, int64_t m0, int64_t m1, int wid)
{
    (void)wid;
    const hp_ctx *c = vc;
    const uint64_t t0 = k3_hime_prof ? mbpi_now_ns() : 0;
    for (int64_t mb = m0; mb < m1; mb++) pack_x(c->a, (int)mb, (int)mb + 1, c->dst + (size_t)mb * c->mbb, c->ts + (size_t)mb * MR);
    if (k3_hime_prof) __atomic_add_fetch(&k3_hime_ns[0], mbpi_now_ns() - t0, __ATOMIC_RELAXED);
}
static __thread int8_t *g_xp; static __thread size_t g_xpn;
static __thread signed char *g_xts; static __thread size_t g_xtsn;
static void hg_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    const hg_ctx *c = vc;
    for (int64_t u = u0; u < u1; u++) hg_unit(c, (int)(u % c->H), (int)(u / c->H));
}

/* H m-parts x G n-groups for nw workers: minimise the operand traffic H x |W| x (TCM chunks per part) + G x |X| */
static void choose_split(const k3_hime_w *w, int M, int nw, int *Ho, int *Go)
{
    const int mblk = (M + 31) / 32;
    const double wb = (double)w->nblk * w->ks * NR * TB, xb = (double)mblk * w->ks * MR * TB;
    const size_t mbb = (size_t)w->ks * MR * TB;
    const int cap = (int)(TCM_BYTES / mbb) > 0 ? (int)(TCM_BYTES / mbb) : 1;
    double best = 1e300;
    int bh = 1, bg = nw;
    for (int H = 1; H <= nw; H++) {
        if (nw % H) continue;
        const int G = nw / H;
        if (H > mblk || G > w->nblk) continue;
        const int mpp = (mblk + H - 1) / H, chunks = (mpp + cap - 1) / cap;
        /* load balance: the slowest worker's blocks */
        const int npg = (w->nblk + G - 1) / G;
        const double cost = (double)mpp * npg * 1e4 + H * wb * chunks + G * xb;
        if (cost < best) { best = cost; bh = H; bg = G; }
    }
    if (k3_hime_hg > 0 && nw % k3_hime_hg == 0) { bh = k3_hime_hg; bg = nw / bh; }
    *Ho = bh; *Go = bg;
}

static int g_dbg_n;
/* Y[M x N] (row stride ldy, binary16 if out16 else fp32) = X[M x K] (row stride ldx) . W^T (+ bias) (relu) */
void k3_hime_gemm(const k3_hime_w *w, const void *x, int64_t ldx, int M, void *y, int64_t ldy, int out16, int relu)
{
    if (M <= 0) return;
    hg_ctx c;
    c.a.w = w; c.a.x = x; c.a.ldx = ldx; c.a.M = M; c.a.y = y; c.a.ldy = ldy; c.a.out16 = out16; c.a.relu = relu;
    c.mblk = (M + 31) / 32;
    const int nw = mbpi_pool_size();
    int H = 1, G = 1;
    const double macs = (double)M * w->N * w->K;
    if (nw > 1 && macs >= 2e5) choose_split(w, M, nw, &H, &G);
    c.H = H; c.G = G;
    c.mpp = (c.mblk + H - 1) / H;
    c.npg = (w->nblk + G - 1) / G;
    if (k3_hime_dbg && g_dbg_n < 200) {
        g_dbg_n++;
        fprintf(stderr, "HIME gemm M %d N %d K %d nw %d H %d G %d mpp %d npg %d\n", M, w->N, w->K, nw, H, G, c.mpp, c.npg);
    }
    c.xp = NULL; c.xts = NULL;
    if (k3_hime_pack2 && G > 1 && nw > 1) {
        const size_t mbb = (size_t)w->ks * MR * TB, need = (size_t)c.mblk * mbb;
        if (g_xpn < need) { free(g_xp); g_xpn = (need + 4095) & ~(size_t)4095; g_xp = aligned_alloc(4096, g_xpn); }
        if (g_xtsn < (size_t)c.mblk * MR) { free(g_xts); g_xtsn = (size_t)c.mblk * MR; g_xts = malloc(g_xtsn); }
        hp_ctx pc = {&c.a, g_xp, g_xts, mbb};
        mbpi_parallel(c.mblk, 1, hp_range, &pc);
        c.xp = g_xp; c.xts = g_xts;
    }
    if (H * G == 1) hg_range(&c, 0, 1, 0);
    else mbpi_parallel(H * G, 1, hg_range, &c);
}
/* single-threaded (the caller already parallelises, e.g. over the batches of a bmm) */
void k3_hime_gemm_st(const k3_hime_w *w, const void *x, int64_t ldx, int M, void *y, int64_t ldy, int out16, int relu)
{
    if (M <= 0) return;
    hg_ctx c;
    c.a.w = w; c.a.x = x; c.a.ldx = ldx; c.a.M = M; c.a.y = y; c.a.ldy = ldy; c.a.out16 = out16; c.a.relu = relu;
    c.mblk = (M + 31) / 32; c.H = 1; c.G = 1; c.mpp = c.mblk; c.npg = w->nblk; c.xp = NULL; c.xts = NULL;
    hg_unit(&c, 0, 0);
}

/* ------------------------------------------------------------------ B with unit n-stride (B(k, n) = B[k * sk + n]):
 * transpose-pack through a 2-byte smt.vpack network. 8 k-rows x 64 n (128 B each) -> 3 rounds of element zips
 * pairing registers (i, i + 4) (the k3ir 16-byte row network at SEW 16, imm 0: chunk = SEW / 8) -> register j holds
 * n = 8j .. 8j + 7, each with its 8 k in order: the 8 x 8 tile of n-tile j for this k-step */
__asm__(".macro k3h_vpacke vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (0<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x33<<25))\n"
        ".endm\n");
#define HZIPE(d, a, b) __asm__ volatile("k3h_vpacke %0, %1, %2" : "=&vr"(d) : "vr"(a), "vr"(b))
static void pack_bn(k3_hime_w *w, const h16 *B, int64_t sk)
{
    const int N = w->N, K = w->K, ks = w->ks;
    pf_rows(B, sk * 2, K, (size_t)N * 2);
    w->cf = NULL; w->bsh = (k3_hime_scale & 2) ? mat_shift(B, sk, K, N) : 0;
    const _Float16 fb = (_Float16)__builtin_ldexpf(1.0f, w->bsh);
    const size_t dstr = (size_t)NR * TB;
    const vuint16m1_t z = __riscv_vmv_v_x_u16m1(0, __riscv_vsetvl_e16m1(64));
    for (int s = 0; s < ks; s++) {
        const int k0 = s * 8;
        for (int n0 = 0; n0 < w->nblk * 16; n0 += 64) {
            const int rem = N - n0 > 64 ? 64 : N - n0 > 0 ? N - n0 : 0;
            const size_t vl = __riscv_vsetvl_e16m1(rem ? (size_t)rem : 1);
#define LK(r) (k0 + (r) < K && rem ? __riscv_vle16_v_u16m1_tu(z, (const uint16_t *)B + (int64_t)(k0 + (r)) * sk + n0, vl) : z)
            vuint16m1_t a0 = LK(0), a1 = LK(1), a2 = LK(2), a3 = LK(3), a4 = LK(4), a5 = LK(5), a6 = LK(6), a7 = LK(7);
#undef LK
            if (w->bsh) {                                 /* exact: no overflow by the choice of bsh */
                const size_t v64 = __riscv_vsetvl_e16m1(64);
#define SC(a) a = __riscv_vreinterpret_v_f16m1_u16m1(__riscv_vfmul_vf_f16m1(__riscv_vreinterpret_v_u16m1_f16m1(a), fb, v64))
                SC(a0); SC(a1); SC(a2); SC(a3); SC(a4); SC(a5); SC(a6); SC(a7);
#undef SC
            }
            __asm__ volatile("vsetvli zero, %0, e16, m1, ta, ma" ::"r"(64L));
            vuint16m2_t p0, p1, p2, p3, q0, q1, q2, q3, o0, o1, o2, o3;
            HZIPE(p0, a0, a4); HZIPE(p1, a1, a5); HZIPE(p2, a2, a6); HZIPE(p3, a3, a7);
            HZIPE(q0, __riscv_vget_v_u16m2_u16m1(p0, 0), __riscv_vget_v_u16m2_u16m1(p2, 0));
            HZIPE(q1, __riscv_vget_v_u16m2_u16m1(p0, 1), __riscv_vget_v_u16m2_u16m1(p2, 1));
            HZIPE(q2, __riscv_vget_v_u16m2_u16m1(p1, 0), __riscv_vget_v_u16m2_u16m1(p3, 0));
            HZIPE(q3, __riscv_vget_v_u16m2_u16m1(p1, 1), __riscv_vget_v_u16m2_u16m1(p3, 1));
            HZIPE(o0, __riscv_vget_v_u16m2_u16m1(q0, 0), __riscv_vget_v_u16m2_u16m1(q2, 0));
            HZIPE(o1, __riscv_vget_v_u16m2_u16m1(q0, 1), __riscv_vget_v_u16m2_u16m1(q2, 1));
            HZIPE(o2, __riscv_vget_v_u16m2_u16m1(q1, 0), __riscv_vget_v_u16m2_u16m1(q3, 0));
            HZIPE(o3, __riscv_vget_v_u16m2_u16m1(q1, 1), __riscv_vget_v_u16m2_u16m1(q3, 1));
            const size_t v64 = __riscv_vsetvl_e16m1(64);
#define ST(j, reg) do { const int nt = n0 / 8 + (j);                                                                   \
                        if (nt < w->nblk * NR)                                                                       \
                            __riscv_vse16_v_u16m1((uint16_t *)w->wp + (((size_t)(nt / NR) * ks + s) * NR + (nt % NR)) * 64, reg, v64); \
                    } while (0)
            ST(0, __riscv_vget_v_u16m2_u16m1(o0, 0)); ST(1, __riscv_vget_v_u16m2_u16m1(o0, 1));
            ST(2, __riscv_vget_v_u16m2_u16m1(o1, 0)); ST(3, __riscv_vget_v_u16m2_u16m1(o1, 1));
            ST(4, __riscv_vget_v_u16m2_u16m1(o2, 0)); ST(5, __riscv_vget_v_u16m2_u16m1(o2, 1));
            ST(6, __riscv_vget_v_u16m2_u16m1(o3, 0)); ST(7, __riscv_vget_v_u16m2_u16m1(o3, 1));
#undef ST
        }
    }
    (void)dstr;
}

/* ------------------------------------------------------------------ bmm_strided on the IME (kern_f16.c hbmm_ok shapes):
 * C[x, y] = A[x, y] (M x K, unit k-stride) . B[x, y] (K x N, unit k- or n-stride); units (batch, m-group), each packs
 * its batch's B into thread hm_scratch (a unit-k-stride B with the row network, a unit-n-stride B with pack_bn) */
typedef struct { mbpi_graph *g; mbpi_op *op; int mg, mper; } hb_ctx;
static void hb_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    const hb_ctx *c = vc;
    mbpi_graph *g = c->g;
    const mbpi_op *op = c->op;
    const int64_t *p = op->ip;
    const int64_t B1 = p[1], M = p[2], K = p[3], N = p[4];
    const h16 *a = mbpi_ptr(g, op->in[0]), *b = mbpi_ptr(g, op->in[1]);
    h16 *cc = mbpi_ptr(g, op->out[0]);
    k3_hime_w wd;
    int64_t last = -1;
    void *buf = hm_scratch(2, k3_hime_wbytes((int)N, (int)K));
    for (int64_t u = u0; u < u1; u++) {
        const int64_t bt = u / c->mg, mgi = u % c->mg, x = bt / B1, yy = bt % B1;
        const h16 *Bm = b + p[10] + x * p[11] + yy * p[12];
        if (bt != last) {
            const uint64_t tb0 = k3_hime_prof ? mbpi_now_ns() : 0;
            if (p[14] == 1 && p[13] != 1) {             /* unit n-stride */
                wd.N = (int)N; wd.K = (int)K; wd.ks = k3_hime_ks((int)K); wd.nblk = (int)((N + 15) / 16); wd.wp = buf; wd.bp = NULL;
                pack_bn(&wd, Bm, p[13]);
            } else k3_hime_pack_into(&wd, buf, Bm, p[14], p[13], (int)N, (int)K);
            last = bt;
            if (k3_hime_prof) __atomic_add_fetch(&k3_hime_ns[3], mbpi_now_ns() - tb0, __ATOMIC_RELAXED);
        }
        const int64_t m0 = mgi * c->mper, m1 = m0 + c->mper < M ? m0 + c->mper : M;
        if (m0 >= m1) continue;
        const h16 *A = a + p[5] + x * p[6] + yy * p[7] + m0 * p[8];
        h16 *C = cc + p[15] + x * p[16] + yy * p[17] + m0 * p[18];
        k3_hime_gemm_st(&wd, A, p[8], (int)(m1 - m0), C, p[18], 1, 0);
    }
}
int k3_hime_bmm_ok(const mbpi_op *op)
{
    const int64_t *p = op->ip;
    return p[9] == 1 && p[19] == 1 && (p[14] == 1 || p[13] == 1) && p[3] >= 8 && p[3] <= 4096 && p[4] <= 8192;
}
void k3_hime_bmm(mbpi_graph *g, mbpi_op *op)
{
    const int64_t *p = op->ip;
    const int64_t nb = p[0] * p[1], M = p[2];
    const int nw = mbpi_pool_size(), mblk = (int)((M + 31) / 32);
    hb_ctx c = {g, op, 1, (int)M};
    if (nw > 1) {
        int mg = (int)((2 * nw + nb - 1) / nb);
        if (mg > mblk) mg = mblk;
        if (mg < 1) mg = 1;
        c.mg = mg;
        c.mper = (int)(((M + mg - 1) / mg + 31) / 32 * 32);
        c.mg = (int)((M + c.mper - 1) / c.mper);
    }
    const int64_t nu = nb * c.mg;
    if (nw == 1 || nu < 2) hb_range(&c, 0, nu, 0);
    else mbpi_parallel(nu, 1, hb_range, &c);
}

/* runtime B with unit n-stride (B(k, n) = B[k * sk + n]) into a caller buffer of k3_hime_wbytes(N, K) bytes */
void k3_hime_pack_bn_into(k3_hime_w *w, void *buf, const void *B, int64_t sk, int N, int K)
{
    w->N = N; w->K = K; w->ks = k3_hime_ks(K); w->nblk = (N + 15) / 16; w->wp = buf; w->bp = NULL;
    pack_bn(w, B, sk);
}
/* conv2d / any GEMM on an n-range [n0, n0 + nn) of packed weights (n0 a multiple of 16): a view descriptor */
void k3_hime_view(k3_hime_w *v, const k3_hime_w *w, int n0, int nn)
{
    *v = *w;
    v->N = nn; v->nblk = (nn + 15) / 16;
    v->wp = w->wp + (size_t)(n0 / 16) * w->ks * NR * 64;
    v->bp = w->bp ? w->bp + (size_t)(n0 / 16) * 64 : NULL;
    v->cf = w->cf ? w->cf + (size_t)(n0 / 16) * 64 : NULL;
}
size_t k3_hime_wsize(void) { return sizeof(k3_hime_w); }

/* ------------------------------------------------------------------ conv2d, stride 1, dilation 1, N = 1 (--hime-conv 1)
 * GEMM with M = output pixels (m-blocks of 32 inside one output row), N = OC, K = (kh, kw, ic), IC % 8 == 0:
 * A(m, k) = Xp[ic][(oh + kh) IWp + ow + kw], Xp = the input zero-padded to IHp x IWp (exact prescale 2^s when it holds
 * binary16 subnormals), packed per m-block straight from Xp by the 2-byte vpack transpose network (8 planes x 64
 * pixels per round); B = W reordered to [OC][kh][kw][ic], packed at load (bias, n-tile prescale). The micro-kernel runs
 * with the operands swapped (tile = B_j A_i^T = C^T: 8 channels x 8 pixels), so the epilogue zips the tiles into rows
 * of 16 pixels per channel and stores them NCHW with 64-bit indexed stores (row ends / unaligned rows through a stage).
 * Replaces the scalar im2col and the scalar transposed fp32 -> binary16 stores of kern_f16.c's hconv. */
typedef struct k3_hime_conv_d {
    k3_hime_w *w;
    int IC, OC, KH, KW, KK;
    float *rb, *rc;                   /* [nblk][4][64]: bias / column prescale per channel row of the transposed groups */
    h16 *xp; size_t xpn;              /* padded input (per op, interior rewritten per call, pads stay 0) */
    int xIH, xIW, xPH, xPW;           /* geometry xp was zeroed for */
} k3_hime_conv_d;
#define MDT(rd, b, a) MD(rd, b, a)
/* kern42 with vs1 = B tile, vs2 = A tile: cb tiles [i][j] hold C^T (8 n x 8 m) */
static void kern42t(const h16 *a, const h16 *b, float *cb, long ks)
{
    long h = ks / 2;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n"
        "vmv.v.i v16, 0\n vmv.v.i v18, 0\n vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "vsetvli t0, zero, e16, m1, ta, ma\n"
        "vl4re16.v v4, (%[a])\n vl2re16.v v0, (%[b])\n"
        "1:\n addi t1, %[a], 512\n vl4re16.v v8, (t1)\n addi t1, %[b], 256\n vl2re16.v v2, (t1)\n"
        MDT(16, 0, 4) MDT(18, 1, 4) MDT(20, 0, 5) MDT(22, 1, 5) MDT(24, 0, 6) MDT(26, 1, 6) MDT(28, 0, 7) MDT(30, 1, 7)
        "addi %[a], %[a], 1024\n addi %[b], %[b], 512\n addi %[k], %[k], -1\n"
        "beqz %[k], 2f\n vl4re16.v v4, (%[a])\n vl2re16.v v0, (%[b])\n 2:\n"
        MDT(16, 2, 8) MDT(18, 3, 8) MDT(20, 2, 9) MDT(22, 3, 9) MDT(24, 2, 10) MDT(26, 3, 10) MDT(28, 2, 11) MDT(30, 3, 11)
        "bnez %[k], 1b\n"
        "vs8r.v v16, (%[c])\n addi t1, %[c], 1024\n vs8r.v v24, (t1)\n"
        : [a] "+r"(a), [b] "+r"(b), [k] "+r"(h) : [c] "r"(cb) : VCLOB);
}

k3_hime_conv_d *k3_hime_conv_prep(const void *W, const void *bias, int IC, int OC, int KH, int KW)
{
    k3_hime_conv_d *c = calloc(1, sizeof *c);
    c->IC = IC; c->OC = OC; c->KH = KH; c->KW = KW; c->KK = IC * KH * KW;
    const h16 *w0 = W;
    h16 *wr = malloc(sizeof(h16) * (size_t)OC * c->KK);          /* [oc][ic][kh][kw] -> [oc][kh][kw][ic] */
    for (int oc = 0; oc < OC; oc++)
        for (int ic = 0; ic < IC; ic++)
            for (int q = 0; q < KH * KW; q++) wr[(size_t)oc * c->KK + (size_t)q * IC + ic] = w0[((size_t)oc * IC + ic) * KH * KW + q];
    c->w = k3_hime_pack(wr, c->KK, 1, OC, c->KK, bias);
    free(wr);
    const int nblk = c->w->nblk;
    c->rb = hm_xalloc(sizeof(float) * (size_t)nblk * 256);
    c->rc = hm_xalloc(sizeof(float) * (size_t)nblk * 256);
    for (int nb = 0; nb < nblk; nb++)
        for (int g = 0; g < 4; g++)                          /* group g: n-tile g / 2, channel rows (g % 2) * 4 .. + 3 */
            for (int q = 0; q < 64; q++) {
                const int col = (g / 2) * 8 + (g % 2) * 4 + q / 16;   /* column inside the 16-wide n-block */
                c->rb[((size_t)nb * 4 + g) * 64 + q] = c->w->bp ? c->w->bp[(size_t)nb * 64 + col] : 0.0f;
                c->rc[((size_t)nb * 4 + g) * 64 + q] = c->w->cf ? c->w->cf[(size_t)nb * 64 + col] : 1.0f;
            }
    return c;
}

typedef struct {
    const k3_hime_conv_d *c;
    const h16 *x; h16 *y;
    int IH, IW, OH, OW, PH, PW, IHp, IWp, nmr, mb_total, cap, sh;
    size_t plane;
    uint16_t amax[16], amin[16];
} hcv_ctx;

/* pad copy of input rows [r0, r1) (r = ic * IH + ih) into the interior of xp; per-worker |x| max / min-nonzero */
static void hcv_pad(void *vc, int64_t r0, int64_t r1, int wid)
{
    hcv_ctx *c = vc;
    const size_t vm = __riscv_vsetvlmax_e16m4();
    vuint16m4_t amax = __riscv_vmv_v_x_u16m4(0, vm), amin = __riscv_vmv_v_x_u16m4(0xffff, vm);
    for (int64_t r = r0; r < r1; r++) {
        const int ic = (int)(r / c->IH), ih = (int)(r % c->IH);
        const uint16_t *s = (const uint16_t *)(c->x + (size_t)r * c->IW);
        uint16_t *d = (uint16_t *)(c->c->xp + (size_t)ic * c->plane + (size_t)(ih + c->PH) * c->IWp + c->PW);
        for (int i = 0; i < c->IW;) {
            const size_t vl = __riscv_vsetvl_e16m4(c->IW - i);
            const vuint16m4_t v = __riscv_vle16_v_u16m4(s + i, vl);
            __riscv_vse16_v_u16m4(d + i, v, vl);
            const vuint16m4_t u = __riscv_vand_vx_u16m4(v, 0x7fff, vl);
            amax = __riscv_vmaxu_vv_u16m4_tu(amax, amax, u, vl);
            amin = __riscv_vminu_vv_u16m4_tu(amin, amin, __riscv_vmerge_vxm_u16m4(u, 0xffff, __riscv_vmseq_vx_u16m4_b4(u, 0, vl), vl), vl);
            i += (int)vl;
        }
    }
    const uint16_t mx = (uint16_t)__riscv_vmv_x_s_u16m1_u16(__riscv_vredmaxu_vs_u16m4_u16m1(amax, __riscv_vmv_v_x_u16m1(0, 1), vm));
    const uint16_t mn = (uint16_t)__riscv_vmv_x_s_u16m1_u16(__riscv_vredminu_vs_u16m4_u16m1(amin, __riscv_vmv_v_x_u16m1(0xffff, 1), vm));
    const int w = wid & 15;
    if (mx > c->amax[w]) c->amax[w] = mx;
    if (mn < c->amin[w]) c->amin[w] = mn;
}
static void hcv_scale(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    hcv_ctx *c = vc;
    const _Float16 f = (_Float16)__builtin_ldexpf(1.0f, c->sh);
    for (int64_t r = r0; r < r1; r++) {
        const int ic = (int)(r / c->IH), ih = (int)(r % c->IH);
        h16 *d = c->c->xp + (size_t)ic * c->plane + (size_t)(ih + c->PH) * c->IWp + c->PW;
        for (int i = 0; i < c->IW;) {
            const size_t vl = __riscv_vsetvl_e16m4(c->IW - i);
            __riscv_vse16_v_f16m4(d + i, __riscv_vfmul_vf_f16m4(__riscv_vle16_v_f16m4(d + i, vl), f, vl), vl);
            i += (int)vl;
        }
    }
}

/* A tiles of m-blocks (oh, ow0) and, when nmb == 2, (oh, ow0 + 32), into d0 / d1 ([ks][4][64]) */
static void hcv_pack(const hcv_ctx *c, int oh, int ow0, int nmb, int8_t *d0, int8_t *d1)
{
    const k3_hime_conv_d *cv = c->c;
    const int IC = cv->IC, KW = cv->KW, KK = cv->KK, ks = cv->w->ks;
    const vuint16m1_t z = __riscv_vmv_v_x_u16m1(0, __riscv_vsetvl_e16m1(64));
    const size_t vl = __riscv_vsetvl_e16m1((size_t)nmb * 32);
    for (int s = 0; s < ks; s++) {
        const int k0 = s * 8;
        vuint16m1_t a0 = z, a1 = z, a2 = z, a3 = z, a4 = z, a5 = z, a6 = z, a7 = z;
        if (k0 < KK) {
            const int q = k0 / IC, ic0 = k0 % IC, kh = q / KW, kw = q % KW;
            const uint16_t *src = (const uint16_t *)(cv->xp + (size_t)ic0 * c->plane + (size_t)(oh + kh) * c->IWp + ow0 + kw);
            const size_t pl = c->plane;
            a0 = __riscv_vle16_v_u16m1_tu(z, src, vl); a1 = __riscv_vle16_v_u16m1_tu(z, src + pl, vl);
            a2 = __riscv_vle16_v_u16m1_tu(z, src + 2 * pl, vl); a3 = __riscv_vle16_v_u16m1_tu(z, src + 3 * pl, vl);
            a4 = __riscv_vle16_v_u16m1_tu(z, src + 4 * pl, vl); a5 = __riscv_vle16_v_u16m1_tu(z, src + 5 * pl, vl);
            a6 = __riscv_vle16_v_u16m1_tu(z, src + 6 * pl, vl); a7 = __riscv_vle16_v_u16m1_tu(z, src + 7 * pl, vl);
        }
        __asm__ volatile("vsetvli zero, %0, e16, m1, ta, ma" ::"r"(64L));
        vuint16m2_t p0, p1, p2, p3, q0, q1, q2, q3, o0, o1, o2, o3;
        HZIPE(p0, a0, a4); HZIPE(p1, a1, a5); HZIPE(p2, a2, a6); HZIPE(p3, a3, a7);
        HZIPE(q0, __riscv_vget_v_u16m2_u16m1(p0, 0), __riscv_vget_v_u16m2_u16m1(p2, 0));
        HZIPE(q1, __riscv_vget_v_u16m2_u16m1(p0, 1), __riscv_vget_v_u16m2_u16m1(p2, 1));
        HZIPE(q2, __riscv_vget_v_u16m2_u16m1(p1, 0), __riscv_vget_v_u16m2_u16m1(p3, 0));
        HZIPE(q3, __riscv_vget_v_u16m2_u16m1(p1, 1), __riscv_vget_v_u16m2_u16m1(p3, 1));
        HZIPE(o0, __riscv_vget_v_u16m2_u16m1(q0, 0), __riscv_vget_v_u16m2_u16m1(q2, 0));
        HZIPE(o1, __riscv_vget_v_u16m2_u16m1(q0, 1), __riscv_vget_v_u16m2_u16m1(q2, 1));
        HZIPE(o2, __riscv_vget_v_u16m2_u16m1(q1, 0), __riscv_vget_v_u16m2_u16m1(q3, 0));
        HZIPE(o3, __riscv_vget_v_u16m2_u16m1(q1, 1), __riscv_vget_v_u16m2_u16m1(q3, 1));
        const size_t v64 = __riscv_vsetvl_e16m1(64);
        uint16_t *t0 = (uint16_t *)(d0 + (size_t)s * MR * TB);
        __riscv_vse16_v_u16m1(t0, __riscv_vget_v_u16m2_u16m1(o0, 0), v64); __riscv_vse16_v_u16m1(t0 + 64, __riscv_vget_v_u16m2_u16m1(o0, 1), v64);
        __riscv_vse16_v_u16m1(t0 + 128, __riscv_vget_v_u16m2_u16m1(o1, 0), v64); __riscv_vse16_v_u16m1(t0 + 192, __riscv_vget_v_u16m2_u16m1(o1, 1), v64);
        if (nmb == 2) {
            uint16_t *t1 = (uint16_t *)(d1 + (size_t)s * MR * TB);
            __riscv_vse16_v_u16m1(t1, __riscv_vget_v_u16m2_u16m1(o2, 0), v64); __riscv_vse16_v_u16m1(t1 + 64, __riscv_vget_v_u16m2_u16m1(o2, 1), v64);
            __riscv_vse16_v_u16m1(t1 + 128, __riscv_vget_v_u16m2_u16m1(o3, 0), v64); __riscv_vse16_v_u16m1(t1 + 192, __riscv_vget_v_u16m2_u16m1(o3, 1), v64);
        }
    }
}

/* epilogue of block (m-block at (oh, ow0), n-block nb): cb = tiles [i][j] of C^T (8 channels x 8 pixels, fp32) */
static __thread uint64_t g_cidx[16] __attribute__((aligned(64)));
static __thread uint64_t g_cidx_p;
static void hcv_epi(const hcv_ctx *c, const float *cb, int oh, int ow0, int nb)
{
    const k3_hime_conv_d *cv = c->c;
    const int OC = cv->OC, OW = c->OW, OHW = c->OH * c->OW;
    const size_t P = (size_t)OHW * 2;
    if (g_cidx_p != P) { for (int i = 0; i < 16; i++) g_cidx[i] = (uint64_t)(i >> 2) * P + (uint64_t)(i & 3) * 8; g_cidx_p = P; }
    const int pw = OW - ow0 < 32 ? OW - ow0 : 32;
    const int fast = pw == 32 && !(P & 7) && !((size_t)OW * 2 & 7) && !((uintptr_t)c->y & 7);
    const float fr = __builtin_ldexpf(1.0f, -c->sh);
    const size_t vl = __riscv_vsetvl_e32m2(64);
    for (int g = 0; g < 4; g++) {                          /* n-tile j = g / 2, channel rows hh = g % 2 */
        const int j = g / 2, hh = g % 2, oc0 = nb * 16 + j * 8 + hh * 4;
        if (oc0 >= OC) continue;
        const vfloat32m2_t bv = __riscv_vle32_v_f32m2(cv->rb + ((size_t)nb * 4 + g) * 64, vl);
        const vfloat32m2_t cfv = __riscv_vle32_v_f32m2(cv->rc + ((size_t)nb * 4 + g) * 64, vl);
        for (int half = 0; half < 2; half++) {             /* pixels 0-15 (m-tiles 0, 1), 16-31 (2, 3) */
            const int8_t *ta = (const int8_t *)(cb + (size_t)((2 * half) * 2 + j) * 64) + hh * 128;
            const int8_t *tb = (const int8_t *)(cb + (size_t)((2 * half + 1) * 2 + j) * 64) + hh * 128;
            __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"(128L));
            const vint8m1_t va = __riscv_vle8_v_i8m1(ta, 128), vb = __riscv_vle8_v_i8m1(tb, 128);
            vint8m2_t zz;
            HZIP32(zz, va, vb);
            vfloat32m2_t a = __riscv_vreinterpret_v_i32m2_f32m2(__riscv_vreinterpret_v_i8m2_i32m2(zz));
            a = __riscv_vfmul_vv_f32m2(a, cfv, vl);
            const vfloat32m2_t yv = c->sh ? __riscv_vfmadd_vf_f32m2(a, fr, bv, vl) : __riscv_vfadd_vv_f32m2(a, bv, vl);
            const vfloat16m1_t hv = __riscv_vfncvt_f_f_w_f16m1(yv, vl);
            const int p0 = ow0 + half * 16;
            h16 *d = c->y + (size_t)oc0 * OHW + (size_t)oh * OW + p0;
            if (fast && oc0 + 4 <= OC) {
                const size_t v16 = __riscv_vsetvl_e64m1(16);
                __riscv_vsuxei64_v_u64m1((uint64_t *)d, __riscv_vle64_v_u64m1(g_cidx, v16),
                                         __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(hv)), v16);
            } else {
                h16 st[64] __attribute__((aligned(64)));
                __riscv_vse16_v_f16m1(st, hv, vl);
                const int np = pw - half * 16 > 16 ? 16 : pw - half * 16;
                if (np > 0)
                    for (int r = 0; r < 4 && oc0 + r < OC; r++) memcpy(d + (size_t)r * OHW, st + r * 16, (size_t)np * 2);
            }
        }
    }
}

static void hcv_unit(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    const hcv_ctx *c = vc;
    const k3_hime_w *w = c->c->w;
    const size_t mbb = (size_t)w->ks * MR * TB, nbb = (size_t)w->ks * NR * TB;
    int8_t *ab = k3_tcm_get_any();
    if (!ab || (size_t)c->cap * mbb > TCM_BYTES) ab = hm_scratch(0, (size_t)c->cap * mbb);
    float *cb = hm_scratch(1, 8 * 64 * sizeof(float));
    const int pr = k3_hime_prof;
    uint64_t t0 = pr ? mbpi_now_ns() : 0, t1, tp = 0, tk = 0, te = 0;
    for (int64_t u = u0; u < u1; u++) {
        const int m0 = (int)u * c->cap, m1 = m0 + c->cap < c->mb_total ? m0 + c->cap : c->mb_total;
        for (int m = m0; m < m1;) {                      /* pack: pairs of m-blocks of one row per round */
            const int oh = m / c->nmr, ow0 = (m % c->nmr) * 32;
            const int two = m + 1 < m1 && (m + 1) / c->nmr == oh;
            hcv_pack(c, oh, ow0, two ? 2 : 1, ab + (size_t)(m - m0) * mbb, two ? ab + (size_t)(m + 1 - m0) * mbb : NULL);
            m += two ? 2 : 1;
        }
        if (pr) { t1 = mbpi_now_ns(); tp += t1 - t0; t0 = t1; }
        for (int nb = 0; nb < w->nblk; nb++) {
            const h16 *bb = w->wp + (size_t)nb * (nbb / 2);
            for (int m = m0; m < m1; m++) {
                kern42t((const h16 *)(ab + (size_t)(m - m0) * mbb), bb, cb, w->ks);
                if (pr) { t1 = mbpi_now_ns(); tk += t1 - t0; t0 = t1; }
                hcv_epi(c, cb, m / c->nmr, (m % c->nmr) * 32, nb);
                if (pr) { t1 = mbpi_now_ns(); te += t1 - t0; t0 = t1; }
            }
        }
    }
    if (pr) {
        __atomic_add_fetch(&k3_hime_ns[0], tp, __ATOMIC_RELAXED);
        __atomic_add_fetch(&k3_hime_ns[1], tk, __ATOMIC_RELAXED);
        __atomic_add_fetch(&k3_hime_ns[2], te, __ATOMIC_RELAXED);
    }
}

/* y [OC][OH][OW] = conv(x [IC][IH][IW]) (+ bias), stride 1, dilation 1, padding PH / PW */
void k3_hime_conv_run(k3_hime_conv_d *cv, const void *x, int IH, int IW, int PH, int PW, int OH, int OW, void *y)
{
    hcv_ctx c;
    memset(&c, 0, sizeof c);
    c.c = cv; c.x = x; c.y = y; c.IH = IH; c.IW = IW; c.OH = OH; c.OW = OW; c.PH = PH; c.PW = PW;
    c.IHp = IH + 2 * PH + 1; c.IWp = IW + 2 * PW;                /* + 1 row: reads of discarded pixels past the end */
    c.plane = (size_t)c.IHp * c.IWp;
    const size_t need = (size_t)cv->IC * c.plane + 128;
    if (cv->xpn < need || cv->xIH != IH || cv->xIW != IW || cv->xPH != PH || cv->xPW != PW) {
        free(cv->xp);
        cv->xp = hm_xalloc(need * sizeof(h16));                  /* zeroed: the pads stay 0 */
        cv->xpn = need; cv->xIH = IH; cv->xIW = IW; cv->xPH = PH; cv->xPW = PW;
    }
    for (int i = 0; i < 16; i++) { c.amax[i] = 0; c.amin[i] = 0xffff; }
    const int nw = mbpi_pool_size();
    const uint64_t tq = k3_hime_prof ? mbpi_now_ns() : 0;
    const int64_t rows = (int64_t)cv->IC * IH;
    if (nw > 1 && rows >= 16) mbpi_parallel(rows, 1, hcv_pad, &c); else hcv_pad(&c, 0, rows, 0);
    uint16_t mx = 0, mn = 0xffff;
    for (int i = 0; i < 16; i++) { if (c.amax[i] > mx) mx = c.amax[i]; if (c.amin[i] < mn) mn = c.amin[i]; }
    c.sh = 0;
    if ((k3_hime_scale & 1) && mx < 0x7c00 && mn <= 0x3ff) {
        _Float16 hv; memcpy(&hv, &mx, 2);
        const float m = (float)hv;
        while (c.sh < 15 && m * __builtin_ldexpf(1.0f, c.sh + 1) <= 65504.0f) c.sh++;
        if (c.sh) { if (nw > 1 && rows >= 16) mbpi_parallel(rows, 1, hcv_scale, &c); else hcv_scale(&c, 0, rows, 0); }
        if (k3_hime_prof && c.sh) __atomic_add_fetch(&k3_hime_scaled_tiles, 1, __ATOMIC_RELAXED);
    }
    if (k3_hime_prof) __atomic_add_fetch(&k3_hime_ns[3], mbpi_now_ns() - tq, __ATOMIC_RELAXED);
    c.nmr = (OW + 31) / 32;
    c.mb_total = OH * c.nmr;
    const size_t mbb = (size_t)cv->w->ks * MR * TB;
    int cap = (int)(TCM_BYTES / mbb);
    if (cap < 1) cap = 1;
    const int bal = (c.mb_total + 4 * nw - 1) / (4 * nw);         /* >= 4 units per worker when possible */
    if (cap > bal) cap = bal > 0 ? bal : 1;
    if (cap > 2 && (cap & 1)) cap--;                               /* pairs pack together */
    c.cap = cap;
    const int64_t nu = (c.mb_total + cap - 1) / cap;
    if (nw > 1 && nu > 1) mbpi_parallel(nu, 1, hcv_unit, &c); else hcv_unit(&c, 0, nu, 0);
}
#endif
