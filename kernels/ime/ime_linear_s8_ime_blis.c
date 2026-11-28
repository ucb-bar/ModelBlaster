/* source: curated */
/* algorithm: ime_blis */
/* accuracy_class: bit_exact */
/* origin: BLIS-style blocked linear_s8 for the SpacemiT K1 X60 IME (cluster 0), the backport of the K3 blocking
 *   (harness_k3ir --blis, runtime/mb_hwdesc.h). Same smt.vmadot 4x4x8 engine as ime_linear_s8_ime_vmadot_4x4x8.c
 *   (read its header for the instruction facts); three differences:
 *
 *   REGISTER BLOCKING. A 2x4 block of vmadot tiles (MR x NR = 8 x 16): 8 accumulator pairs, 6 operand loads per
 *   8 vmadots instead of 2 loads per vmadot (the 1x1 kernel reloads both operands for every 4x4 tile).
 *
 *   WEIGHTS PACKED ONCE. weight[N,K] goes to [n-block of 4 tiles][k-slab][4][4 x 8] on the first call and is kept in
 *   a small cache keyed by (weight pointer, N, K) (the pipeline's weights are static); the 1x1 kernel re-packs a
 *   4-column panel per call with a scalar loop.
 *
 *   CACHE BLOCKING. The BLIS loop nest (jc, pc, ic, jr, ir) with MC from the k1_x60 row of mb_hw_table (half of
 *   this core's share of the 512 KiB cluster L2) and KC = K: the row's split_k = 0, because splitting K was a
 *   measured loss on the K1 (k3_hwchar logs/k1g_6.log: 0.74-0.92x at K 1152-4608 on 4 harts; a full-K B micro-panel
 *   of 16 columns is 16 K bytes, L1-resident up to K = 1024 and streamed from L2 beyond). The A block (MC x K) is
 *   packed per ic, reused over every n-block.
 *
 *   EXACTNESS. The int32 sums are exact in any order; the requant tail (bias, offset correction, Q0.31 multiply,
 *   rounding shift, clamp) is the 1x1 kernel's code: byte-identical output.
 *   Cluster 0 (harts 0-3) only: vmadot traps on harts 4-7.
 */
#include <riscv_vector.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "mb_hwdesc.h"

__asm__(".macro mb_vmadot_s8 vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (3<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x71<<25))\n"
        ".endm\n"
        ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
        " .set v\\n, \\n\n"
        ".endr\n");
#define MB_VMADOT(c, a, b) __asm__ volatile("mb_vmadot_s8 %0, %1, %2" : "+vr"(c) : "vr"(a), "vr"(b))

#define IB_TM 4
#define IB_TN 4
#define IB_TK 8
#define IB_TT (IB_TM * IB_TK) /* bytes per operand tile */
#define IB_MBT 2
#define IB_NBT 4

typedef struct { const int8_t *w; int N, K; int8_t *bp; int32_t *wsum; } ib_wslot;
static ib_wslot ib_cache[16];

static const ib_wslot *ib_pack_w(const int8_t *weight, int N, int K)
{
    for (int i = 0; i < 16; i++)
        if (ib_cache[i].w == weight && ib_cache[i].N == N && ib_cache[i].K == K) return &ib_cache[i];
    static int next;
    ib_wslot *s = &ib_cache[next++ & 15];
    free(s->bp); free(s->wsum);
    const int ks = (K + IB_TK - 1) / IB_TK, nblk = (N + IB_NBT * IB_TN - 1) / (IB_NBT * IB_TN);
    s->bp = aligned_alloc(64, ((size_t)nblk * ks * IB_NBT * IB_TT + 63) & ~(size_t)63);
    s->wsum = calloc((size_t)nblk * IB_NBT * IB_TN, sizeof(int32_t));
    for (int nb = 0; nb < nblk; nb++)
        for (int k = 0; k < ks; k++)
            for (int j = 0; j < IB_NBT; j++) {
                int8_t *d = s->bp + (((size_t)nb * ks + k) * IB_NBT + j) * IB_TT;
                for (int c = 0; c < IB_TN; c++) {
                    const int n = (nb * IB_NBT + j) * IB_TN + c;
                    for (int q = 0; q < IB_TK; q++) {
                        const int kk = k * IB_TK + q;
                        const int8_t v = (n < N && kk < K) ? weight[(size_t)n * K + kk] : 0;
                        d[c * IB_TK + q] = v;
                        if (n < N) s->wsum[n] += v;
                    }
                }
            }
    s->w = weight; s->N = N; s->K = K;
    return s;
}

/* 2x4 block, full K: 8 int32 tiles [i][j][4x4] to acc */
static inline void ib_ukr(const int8_t *ap, const int8_t *bp, int ks, int32_t *acc)
{
    size_t vl32 = __riscv_vsetvl_e32m2(16);
    vint32m2_t c00 = __riscv_vmv_v_x_i32m2(0, vl32), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00,
               c13 = c00;
    for (int s = 0; s < ks; s++, ap += IB_MBT * IB_TT, bp += IB_NBT * IB_TT) {
        size_t vl8 = __riscv_vsetvl_e8m1(IB_TT);
        vint8m1_t a0 = __riscv_vle8_v_i8m1(ap, vl8), a1 = __riscv_vle8_v_i8m1(ap + IB_TT, vl8);
        vint8m1_t b0 = __riscv_vle8_v_i8m1(bp, vl8), b1 = __riscv_vle8_v_i8m1(bp + IB_TT, vl8);
        MB_VMADOT(c00, a0, b0); MB_VMADOT(c10, a1, b0); MB_VMADOT(c01, a0, b1); MB_VMADOT(c11, a1, b1);
        vint8m1_t b2 = __riscv_vle8_v_i8m1(bp + 2 * IB_TT, vl8), b3 = __riscv_vle8_v_i8m1(bp + 3 * IB_TT, vl8);
        MB_VMADOT(c02, a0, b2); MB_VMADOT(c12, a1, b2); MB_VMADOT(c03, a0, b3); MB_VMADOT(c13, a1, b3);
    }
    vl32 = __riscv_vsetvl_e32m2(16);
    __riscv_vse32_v_i32m2(acc + 0 * 16, c00, vl32); __riscv_vse32_v_i32m2(acc + 1 * 16, c01, vl32);
    __riscv_vse32_v_i32m2(acc + 2 * 16, c02, vl32); __riscv_vse32_v_i32m2(acc + 3 * 16, c03, vl32);
    __riscv_vse32_v_i32m2(acc + 4 * 16, c10, vl32); __riscv_vse32_v_i32m2(acc + 5 * 16, c11, vl32);
    __riscv_vse32_v_i32m2(acc + 6 * 16, c12, vl32); __riscv_vse32_v_i32m2(acc + 7 * 16, c13, vl32);
}

void kernel_linear_s8(const int8_t *input, const int8_t *weight, const int32_t *bias, int8_t *output, int M, int K, int N, int input_offset, int filter_offset, int output_offset, int output_multiplier, int output_shift, int activation_min, int activation_max) {
    if (M <= 0 || N <= 0) return;
    const int ks = K > 0 ? (K + IB_TK - 1) / IB_TK : 1;
    const int MR = IB_MBT * IB_TM, NR = IB_NBT * IB_TN;
    const int mblk = (M + MR - 1) / MR, nblk = (N + NR - 1) / NR;
    const ib_wslot *W = ib_pack_w(weight, N, K);
    mb_hwdesc h = *mb_hw_row("k1_x60");
    h.mr = MR; h.nr = NR; h.kr = IB_TK;
    const mb_blis_blocks bk = mb_blis_derive(&h, M, N, ks * IB_TK, 1);   /* k1_x60: split_k 0, KC = K */
    int mcb = bk.mc / MR;
    if (mcb < 1) mcb = 1;
    const size_t mbb = (size_t)ks * IB_MBT * IB_TT;
    static int8_t *abuf; static size_t abn;
    static int32_t *asum; static size_t asn;
    if (abn < mbb * mcb) { free(abuf); abn = mbb * mcb; abuf = aligned_alloc(64, (abn + 63) & ~(size_t)63); }
    if (asn < (size_t)mcb * MR) { free(asum); asn = (size_t)mcb * MR; asum = malloc(asn * sizeof(int32_t)); }
    int32_t acc[IB_MBT * IB_NBT * 16];
    for (int ic = 0; ic < mblk; ic += mcb) {
        const int ic1 = ic + mcb < mblk ? ic + mcb : mblk;
        for (int mb = ic; mb < ic1; mb++) {                /* pack A~: [mb][slab][2][4 x 8], row sums */
            int8_t *d0 = abuf + (size_t)(mb - ic) * mbb;
            for (int i = 0; i < IB_MBT; i++)
                for (int r = 0; r < IB_TM; r++) {
                    const int row = (mb * IB_MBT + i) * IB_TM + r;
                    int32_t sum = 0;
                    for (int s = 0; s < ks; s++) {
                        int8_t *d = d0 + ((size_t)s * IB_MBT + i) * IB_TT + r * IB_TK;
                        const int k0 = s * IB_TK;
                        if (row < M && k0 + IB_TK <= K) {
                            memcpy(d, input + (size_t)row * K + k0, IB_TK);
                            for (int q = 0; q < IB_TK; q++) sum += d[q];
                        } else
                            for (int q = 0; q < IB_TK; q++) {
                                const int8_t v = (row < M && k0 + q < K) ? input[(size_t)row * K + k0 + q] : 0;
                                d[q] = v;
                                sum += v;
                            }
                    }
                    asum[(mb - ic) * MR + i * IB_TM + r] = sum;
                }
        }
        for (int nb = 0; nb < nblk; nb++) {                /* jr: B micro-panel reused over the ic block (ir) */
            const int8_t *bp = W->bp + (size_t)nb * ks * IB_NBT * IB_TT;
            for (int mb = ic; mb < ic1; mb++) {
                ib_ukr(abuf + (size_t)(mb - ic) * mbb, bp, ks, acc);
                for (int i = 0; i < IB_MBT; i++)
                    for (int j = 0; j < IB_NBT; j++)
                        for (int r = 0; r < IB_TM; r++) {
                            const int m = (mb * IB_MBT + i) * IB_TM + r;
                            if (m >= M) break;
                            for (int c = 0; c < IB_TN; c++) {
                                const int n = (nb * IB_NBT + j) * IB_TN + c;
                                if (n >= N) break;
                                int32_t a = acc[(i * IB_NBT + j) * 16 + r * IB_TN + c];
                                if (bias != NULL) a += bias[n];
                                if (input_offset != 0 || filter_offset != 0) {
                                    int64_t correction = (int64_t)input_offset * (int64_t)W->wsum[n] +
                                                         (int64_t)filter_offset * (int64_t)asum[(mb - ic) * MR + i * IB_TM + r] +
                                                         (int64_t)K * (int64_t)input_offset * (int64_t)filter_offset;
                                    a = (int32_t)((int64_t)a + correction);
                                }
                                int64_t prod = (int64_t)a * (int64_t)output_multiplier;
                                prod = (prod + (1LL << 30)) >> 31;
                                int32_t scaled = (int32_t)prod;
                                if (output_shift > 0)
                                    scaled = (int32_t)(((int64_t)scaled + ((int64_t)1 << (output_shift - 1))) >> output_shift);
                                else if (output_shift < 0)
                                    scaled = scaled << (-output_shift);
                                scaled += output_offset;
                                if (scaled < activation_min) scaled = activation_min;
                                if (scaled > activation_max) scaled = activation_max;
                                output[(size_t)m * N + n] = (int8_t)scaled;
                            }
                        }
            }
        }
    }
}
