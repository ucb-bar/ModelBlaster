/* source: curated */
/* algorithm: rvv_blis */
/* accuracy_class: bit_exact */
/* origin: BLIS-style cache-blocked linear_s8 for Saturn RVV (Chipyard), the
 *   backport of the K3 blocking (harness_k3ir --blis). One loop nest
 *
 *     for jc in N step NC            (no L3: NC = N unless K is split)
 *       for pc in K step KC          (B micro-panel NR x KC in L1)
 *         for ic in M step MC        (A block MC x KC in the hart's L2 share)
 *           for jr in NC step NR
 *             for ir in MC step MR   micro-kernel MR x NR x KC
 *
 *   with KC / MC / NC from mb_blis_derive (runtime/mb_hwdesc.h) on the
 *   saturn row of mb_hw_table, the k step (KR) = VLEN / 8 read at run time.
 *
 *   NO PACKING. linear's operands are [M,K] and [N,K]: both reduce along their
 *   contiguous axis, so an MR x KC (A) or NR x KC (B) micro-panel is MR / NR
 *   contiguous row segments already. The micro-kernel vectorises over k
 *   (e8 m1 loads sign-extended to int16, vwmacc into int32 m4 accumulators, one
 *   vredsum per output at the end of a KC chunk; a short last chunk is loaded
 *   onto zeros so all arithmetic runs at VLMAX); packing would copy the
 *   weights once per call for no locality gain. Tiles: 2x2 (M >= 2) and 1x4
 *   (the M = 1 dispatches every Chipyard model in this tree issues, and odd
 *   M tails); N tails use 1x1. LMUL m1 / m4 only: no fractional LMUL and no
 *   segment loads (Saturn V256D128 vlsseg bug, chipyard-fsim
 *   SATURN_RVV_VLSSEG_BUG.md).
 *
 *   EXACTNESS. Integer sums, any order; the zero-padded last chunk adds 0.
 *   input_offset / filter_offset by the standard
 *   decomposition (sum(a w) + ia sum w + iw sum a + K ia iw, mod 2^32), bias
 *   before the Q0.31 multiply; the requantize tail is the reference's scalar
 *   code. Bit-exact to the linear_s8 reference (and to rvv_linear_s8_direct,
 *   which assumes zero offsets).
 *
 *   M = 1 (GEMV) degenerates to jr over N in register-blocked groups of 4
 *   rows with the input row reused from registers: blocking cannot add reuse
 *   of the weights (each is read once), so the gain over the direct kernel is
 *   bounded by the input-row reloads it saves. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>
#include "mb_hwdesc.h"

#ifndef MB_SATURN_L2_SHARE
#define MB_SATURN_L2_SHARE 0       /* 0: the row's l2_share */
#endif
#define MB_BLIS_RVV_CBUF 2048      /* int32 partial sums kept across KC chunks (stack) */

static inline int32_t mb_blis_rvv_red(vint32m4_t v, size_t vlmax)
{
    return __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m4_i32m1(v, __riscv_vmv_s_x_i32m1(0, 1), vlmax));
}

/* k chunk at p: a full vector, or the last short chunk loaded onto zeros so the products past kc are 0 and every
 * arithmetic op runs at VLMAX, tail-agnostic (no merge copies of the int32 accumulators) */
#define MB_BLIS_RVV_LD(p) (vl == vlm ? __riscv_vle8_v_i8m1((p), vlm) : __riscv_vle8_v_i8m1_tu(z, (p), vl))
/* int8 operands sign-extended once to int16 (shared by the tile), then vwmacc int16 x int16 -> int32: the
 * accumulator is the instruction's destination (vwmul + vwadd.wv made GCC copy every accumulator) */
#define MB_BLIS_RVV_X(v) __riscv_vsext_vf2_i16m2((v), vlm)
#define MB_BLIS_RVV_MAC(c, x, y) c = __riscv_vwmacc_vv_i32m4(c, (x), (y), vlm)

/* 2 rows of A x 2 rows of B over kc elements -> s[0..3] = (a0b0, a0b1, a1b0, a1b1) */
static __attribute__((noinline)) void mb_blis_rvv_k22(const int8_t *a0, const int8_t *a1, const int8_t *b0, const int8_t *b1,
                                   int kc, int32_t *s)
{
    const size_t vm = __riscv_vsetvlmax_e32m4(), vlm = __riscv_vsetvlmax_e8m1();
    const vint8m1_t z = __riscv_vmv_v_x_i8m1(0, vlm);
    vint32m4_t c00 = __riscv_vmv_v_x_i32m4(0, vm), c01 = c00, c10 = c00, c11 = c00;
    for (int k = 0; k < kc; k += (int)vlm) {
        const size_t vl = (size_t)(kc - k) < vlm ? (size_t)(kc - k) : vlm;
        vint16m2_t x0 = MB_BLIS_RVV_X(MB_BLIS_RVV_LD(a0 + k)), x1 = MB_BLIS_RVV_X(MB_BLIS_RVV_LD(a1 + k));
        vint16m2_t y0 = MB_BLIS_RVV_X(MB_BLIS_RVV_LD(b0 + k)), y1 = MB_BLIS_RVV_X(MB_BLIS_RVV_LD(b1 + k));
        MB_BLIS_RVV_MAC(c00, x0, y0); MB_BLIS_RVV_MAC(c01, x0, y1);
        MB_BLIS_RVV_MAC(c10, x1, y0); MB_BLIS_RVV_MAC(c11, x1, y1);
    }
    s[0] = mb_blis_rvv_red(c00, vm); s[1] = mb_blis_rvv_red(c01, vm);
    s[2] = mb_blis_rvv_red(c10, vm); s[3] = mb_blis_rvv_red(c11, vm);
}

/* 1 row of A x 4 rows of B */
static __attribute__((noinline)) void mb_blis_rvv_k14(const int8_t *a0, const int8_t *b0, const int8_t *b1, const int8_t *b2,
                                   const int8_t *b3, int kc, int32_t *s)
{
    const size_t vm = __riscv_vsetvlmax_e32m4(), vlm = __riscv_vsetvlmax_e8m1();
    const vint8m1_t z = __riscv_vmv_v_x_i8m1(0, vlm);
    vint32m4_t c0 = __riscv_vmv_v_x_i32m4(0, vm), c1 = c0, c2 = c0, c3 = c0;
    for (int k = 0; k < kc; k += (int)vlm) {
        const size_t vl = (size_t)(kc - k) < vlm ? (size_t)(kc - k) : vlm;
        vint16m2_t x = MB_BLIS_RVV_X(MB_BLIS_RVV_LD(a0 + k));
        MB_BLIS_RVV_MAC(c0, x, MB_BLIS_RVV_X(MB_BLIS_RVV_LD(b0 + k)));
        MB_BLIS_RVV_MAC(c1, x, MB_BLIS_RVV_X(MB_BLIS_RVV_LD(b1 + k)));
        MB_BLIS_RVV_MAC(c2, x, MB_BLIS_RVV_X(MB_BLIS_RVV_LD(b2 + k)));
        MB_BLIS_RVV_MAC(c3, x, MB_BLIS_RVV_X(MB_BLIS_RVV_LD(b3 + k)));
    }
    s[0] = mb_blis_rvv_red(c0, vm); s[1] = mb_blis_rvv_red(c1, vm);
    s[2] = mb_blis_rvv_red(c2, vm); s[3] = mb_blis_rvv_red(c3, vm);
}

static __attribute__((noinline)) int32_t mb_blis_rvv_k11(const int8_t *a0, const int8_t *b0, int kc)
{
    const size_t vm = __riscv_vsetvlmax_e32m4(), vlm = __riscv_vsetvlmax_e8m1();
    const vint8m1_t z = __riscv_vmv_v_x_i8m1(0, vlm);
    vint32m4_t c = __riscv_vmv_v_x_i32m4(0, vm);
    for (int k = 0; k < kc; k += (int)vlm) {
        const size_t vl = (size_t)(kc - k) < vlm ? (size_t)(kc - k) : vlm;
        MB_BLIS_RVV_MAC(c, MB_BLIS_RVV_X(MB_BLIS_RVV_LD(a0 + k)), MB_BLIS_RVV_X(MB_BLIS_RVV_LD(b0 + k)));
    }
    return mb_blis_rvv_red(c, vm);
}

static inline int8_t mb_blis_rvv_requant(int32_t acc, int output_multiplier, int output_shift, int output_offset,
                                         int activation_min, int activation_max)
{
    int64_t prod = (int64_t)acc * (int64_t)output_multiplier;
    prod = (prod + (1LL << 30)) >> 31;
    int32_t scaled = (int32_t)prod;
    if (output_shift > 0) {
        scaled = (int32_t)(((int64_t)scaled + ((int64_t)1 << (output_shift - 1))) >> output_shift);
    } else if (output_shift < 0) {
        scaled = scaled << (-output_shift);
    }
    scaled += output_offset;
    if (scaled < activation_min) scaled = activation_min;
    if (scaled > activation_max) scaled = activation_max;
    return (int8_t)scaled;
}

/* sums of the micro-tile rows [m0, m0 + mr) x [n0, n0 + nr) over k in [k0, k0 + kc): add into c (ldc = nr) */
static void mb_blis_rvv_tile(const int8_t *input, const int8_t *weight, int K, int m0, int mr, int n0, int nr,
                             int k0, int kc, int32_t *c, int ldc, int first)
{
    int32_t s[4];
    if (first)
        for (int i = 0; i < mr; i++) for (int j = 0; j < nr; j++) c[i * ldc + j] = 0;
    const int8_t *a0 = input + (size_t)m0 * K + k0;
    const int8_t *b = weight + (size_t)n0 * K + k0;
    if (mr == 2 && nr == 2) {
        mb_blis_rvv_k22(a0, a0 + K, b, b + K, kc, s);
        c[0] += s[0]; c[1] += s[1]; c[ldc] += s[2]; c[ldc + 1] += s[3];
        return;
    }
    for (int i = 0; i < mr; i++) {
        const int8_t *ai = a0 + (size_t)i * K;
        int j = 0;
        for (; j + 4 <= nr; j += 4) {
            const int8_t *bj = b + (size_t)j * K;
            mb_blis_rvv_k14(ai, bj, bj + K, bj + 2 * (size_t)K, bj + 3 * (size_t)K, kc, s);
            c[i * ldc + j] += s[0]; c[i * ldc + j + 1] += s[1]; c[i * ldc + j + 2] += s[2]; c[i * ldc + j + 3] += s[3];
        }
        for (; j < nr; j++) c[i * ldc + j] += mb_blis_rvv_k11(ai, b + (size_t)j * K, kc);
    }
}

/* one block (both operands fit L1, the small M = 1 dispatches): the jr / ir loops alone, the epilogue per tile */
static void mb_blis_rvv_flat(const int8_t *input, const int8_t *weight, const int32_t *bias, int8_t *output, int M,
                             int K, int N, int output_offset, int output_multiplier, int output_shift,
                             int activation_min, int activation_max, int MR, int NR)
{
    int32_t c[2 * 4];
    for (int jr = 0; jr < N; jr += NR) {
        const int nr = N - jr < NR ? N - jr : NR;
        for (int ir = 0; ir < M; ir += MR) {
            const int mr = M - ir < MR ? M - ir : MR;
            const int8_t *a = input + (size_t)ir * K, *b = weight + (size_t)jr * K;
            if (mr == 1 && nr == 4) mb_blis_rvv_k14(a, b, b + K, b + 2 * (size_t)K, b + 3 * (size_t)K, K, c);
            else if (mr == 2 && nr == 2) mb_blis_rvv_k22(a, a + K, b, b + K, K, c);   /* c = 2 x NR(2) */
            else mb_blis_rvv_tile(input, weight, K, ir, mr, jr, nr, 0, K, c, NR, 1);
            for (int i = 0; i < mr; i++)
                for (int j = 0; j < nr; j++)
                    output[(size_t)(ir + i) * N + jr + j] =
                        mb_blis_rvv_requant(c[i * NR + j] + (bias ? bias[jr + j] : 0), output_multiplier,
                                            output_shift, output_offset, activation_min, activation_max);
        }
    }
}

/* the loop nest; cbuf: the MC x NC partial sums when K is split (KC < K), else NULL. The vector code stays in the
 * noinline micro-kernels, so this frame has no vlenb-scaled spill area (its scalar stack accesses stay cheap). */
static void mb_blis_rvv_nest(const int8_t *input, const int8_t *weight, const int32_t *bias, int8_t *output, int M,
                             int K, int N, int input_offset, int filter_offset, int output_offset, int output_multiplier,
                             int output_shift, int activation_min, int activation_max, int KC, int MC, int NC, int MR,
                             int NR, int32_t *cbuf)
{
    const int split = cbuf != NULL;
    int32_t tile[2 * 4];
    for (int jc = 0; jc < N; jc += NC) {
        const int nc = N - jc < NC ? N - jc : NC;
        for (int ic = 0; ic < M; ic += MC) {      /* ic outside pc when K is split: the partial sums are MC x NC */
            const int mc = M - ic < MC ? M - ic : MC;
            for (int pc = 0; pc < (K > 0 ? K : 1); pc += KC) {
                const int kc = K - pc < KC ? K - pc : KC, first = pc == 0, last = pc + KC >= K;
                for (int jr = 0; jr < nc; jr += NR) {
                    const int nr = nc - jr < NR ? nc - jr : NR;
                    for (int ir = 0; ir < mc; ir += MR) {
                        const int mr = mc - ir < MR ? mc - ir : MR;
                        int32_t *c = split ? cbuf + (size_t)ir * nc + jr : tile;
                        const int ldc = split ? nc : NR;
                        mb_blis_rvv_tile(input, weight, K, ic + ir, mr, jc + jr, nr, pc, kc > 0 ? kc : 0, c, ldc,
                                         first);
                        if (!last) continue;
                        for (int i = 0; i < mr; i++)
                            for (int j = 0; j < nr; j++) {
                                const int m = ic + ir + i, n = jc + jr + j;
                                int32_t acc = c[i * ldc + j];
                                if (bias) acc += bias[n];
                                if (input_offset != 0 || filter_offset != 0) {   /* never taken by the models */
                                    int32_t sa = 0, sw = 0;
                                    for (int k = 0; k < K; k++) {
                                        sa += input[(size_t)m * K + k];
                                        sw += weight[(size_t)n * K + k];
                                    }
                                    acc = (int32_t)((uint32_t)acc + (uint32_t)input_offset * (uint32_t)sw +
                                                    (uint32_t)filter_offset * (uint32_t)sa +
                                                    (uint32_t)K * (uint32_t)input_offset * (uint32_t)filter_offset);
                                }
                                output[(size_t)m * N + n] = mb_blis_rvv_requant(acc, output_multiplier, output_shift,
                                                                                output_offset, activation_min,
                                                                                activation_max);
                            }
                    }
                }
            }
        }
    }
}

static __attribute__((noinline)) void mb_blis_rvv_nest_split(const int8_t *input, const int8_t *weight,
                                                             const int32_t *bias, int8_t *output, int M, int K, int N,
                                                             int ia, int iw, int oo, int om, int os, int amin,
                                                             int amax, int KC, int MC, int NC, int MR, int NR)
{
    int32_t cbuf[MB_BLIS_RVV_CBUF];
    mb_blis_rvv_nest(input, weight, bias, output, M, K, N, ia, iw, oo, om, os, amin, amax, KC, MC, NC, MR, NR, cbuf);
}

void kernel_linear_s8(const int8_t *input, const int8_t *weight, const int32_t *bias, int8_t *output, int M, int K,
                      int N, int input_offset, int filter_offset, int output_offset, int output_multiplier,
                      int output_shift, int activation_min, int activation_max)
{
    if (M <= 0 || N <= 0) return;
    /* the target row with this micro-kernel's tile and the run-time vector length */
    mb_hwdesc h = mb_hw_table[MB_HW_SATURN];
    const int MR = M >= 2 ? 2 : 1, NR = M >= 2 ? 2 : 4;
    h.mr = MR; h.nr = NR; h.kr = (int)__riscv_vsetvlmax_e8m1();
    h.a_elem = h.b_elem = 1; h.c_elem = 4;
    if (MB_SATURN_L2_SHARE > 0) h.l2_share = MB_SATURN_L2_SHARE;
    int KC = K > 0 ? K : 1, MC = M, NC = N;
    if ((double)(M + N) * KC > MB_BLIS_F1 * h.l1d) {   /* else both operands fit L1: one block, no derive cost */
        const mb_blis_blocks bk = mb_blis_derive(&h, M, N, KC, 1);
        KC = bk.kc; MC = bk.mc; NC = bk.nc;
    }
    if (K > KC) {         /* partial sums of an MC x NC block wait in a stack buffer between KC chunks */
        if (MC * NR > MB_BLIS_RVV_CBUF) MC = MB_BLIS_RVV_CBUF / NR / MR * MR;
        if (MC * NC > MB_BLIS_RVV_CBUF) NC = MB_BLIS_RVV_CBUF / MC / NR * NR;
        if (NC < NR) NC = NR;
        mb_blis_rvv_nest_split(input, weight, bias, output, M, K, N, input_offset, filter_offset, output_offset,
                               output_multiplier, output_shift, activation_min, activation_max, KC, MC, NC, MR, NR);
        return;
    }
    if (MC >= M && NC >= N && input_offset == 0 && filter_offset == 0)
        mb_blis_rvv_flat(input, weight, bias, output, M, K, N, output_offset, output_multiplier, output_shift,
                         activation_min, activation_max, MR, NR);
    else
        mb_blis_rvv_nest(input, weight, bias, output, M, K, N, input_offset, filter_offset, output_offset,
                         output_multiplier, output_shift, activation_min, activation_max, KC, MC, NC, MR, NR, NULL);
}
