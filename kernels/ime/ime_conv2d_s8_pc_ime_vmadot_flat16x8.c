/* source: curated */
/* algorithm: ime_vmadot_flat16x8 */
/* accuracy_class: bit_exact */
/* weight_layout: ihwoc */
/* origin: k1_kernels round (2026-12-01). conv2d_s8_pc on the SpaceMiT K1 IME (smt.vmadot, 4x4x8 int8 -> int32,
 *   cluster 0 harts 0-3 only; harts 4-7 raise SIGILL). Backend ime_x60, opt-in (--pin-algorithm
 *   conv2d_s8_pc=ime_vmadot_flat16x8); the default K1 path stays on rvv.
 *
 *   Board facts this kernel is built on (k1_kernels probe_k1 / imebench2, 2026-11-30): vmadot vd += A . B^T with
 *   A = vs1 (4 rows x 8 int8), B = vs2 (4 rows x 8 int8), C row-major over the pair (vd, vd+1); 0.64 ns per
 *   vmadot with 8 independent accumulators (200 GMAC/s per hart), 0.95 ns with 4; the operand loads, not the
 *   MACs, bound a GEMM loop; misaligned e32 vector accesses fault.
 *
 *   Numerics: every K1 cell conv is symmetric int8 (input and filter offsets 0). The int32 accumulator is then
 *   bias + sum of int8 x int8 products, exact in any summation order, and the requantize below is the rvv kernel's
 *   (rvv_vsmul_vnclip_pc) vector sequence lane for lane: vsmul.vv RNU by the per-OC multiplier, vsll.vv by
 *   max(-shift, 0), vnclip.wv RNU by max(shift, 0) to int16, saturating + output_offset, clamp, narrow. The output
 *   is byte-identical to the rvv kernel and the reference. Non-zero offsets, N, stride > 2 go to the rvv code
 *   (copied below, renamed).
 *
 *   Data flow per call:
 *   1. Input packing (once per call): the NCHW input is copied, zero-padded, into NHWC8 "phase planes"
 *      plane[rp][cp][icg][R][Wq][8]: 8 channels of group icg per pixel, padded row r*SH + rp, padded column
 *      c*SW + cp, Wq = OW + (KW-1)/SW, R = OH + (KH-1)/SH. Output pixel (oh, ow) lies at flat index
 *      q = oh*Wq + ow, and tap (kh, kw) of it at plane[kh%SH][kw%SW][icg] + q + (kh/SH)*Wq + kw/SW: contiguous in
 *      q for every tap and both strides, so the B operand of 16 consecutive q (4 registers) is one 128-byte
 *      whole-register load. No im2col. Columns ow >= OW of the flat grid are computed and dropped
 *      ((KW-1)/SW per row).
 *   2. Weights (once per weight pointer, cached): A[ocb][slab][8 oc][8 ch], slab = (icg, kh, kw), zero-padded to
 *      8 channels and 8 output channels, plus 64-lane per-OC vectors (bias, multiplier, shifts) for the epilogue.
 *      The cache is keyed by the (weight, bias, multiplier, shift) pointers and the shape, so it requires those
 *      arrays to be immutable for the life of the process: true of the generated weights.c const arrays,
 *      including the per-shard weight arrays of the sharded pool entry.
 *   3. Tiles of 16 q x 8 OC: accumulators v8..v23 start at the bias, one 64-byte A load (vl2re8) and one
 *      128-byte B load (vl4re8) per slab feed 8 vmadot; loads for slab s+1 are issued before the vmadots of s.
 *   4. Epilogue: requantize 64 lanes per 4-OC group, narrow, transpose through a segment load (one OC's 16 q
 *      contiguous) and store into an aligned staging buffer; then the valid columns are copied to the NCHW
 *      output. */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <riscv_vector.h>

/* The core below (through mb_ifp_conv) is shared verbatim with ime_conv2d_s8_ime_vmadot_flat16x8.c (per-tensor
 * conv2d_s8); kernels.c concatenates every selected kernel, so one copy is compiled, whichever comes first. */
#ifndef MB_IFP_CORE
#define MB_IFP_CORE
#define MB_IFP_W(f3, f7, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n"
#define MB_IFP_VMA(vd, a, b) MB_IFP_W(3, 0x71, vd, a, b)
#ifndef MB_IFP_ZIP
#define MB_IFP_ZIP 1     /* NHWC8 interleave by a widening zip tree + one vse64 (1) or by vsseg8e8 (0) */
#endif
/* 8 int8 channel vectors -> vl pixels x 8 bytes (pixel-major), as one e64 vector: a + 2^k b computed as
 * (a + b) + (2^k - 1) b with the widening multiply-adds' SEW-wide scalars. Same bytes as vsseg8e8. */
static inline void mb_ifp_put8(int8_t *dst, vint8m1_t c0, vint8m1_t c1, vint8m1_t c2, vint8m1_t c3,
                               vint8m1_t c4, vint8m1_t c5, vint8m1_t c6, vint8m1_t c7, size_t vl)
{
#if MB_IFP_ZIP
#define MB_U8(x) __riscv_vreinterpret_v_i8m1_u8m1(x)
    vuint16m2_t z01 = __riscv_vwmaccu_vx_u16m2(__riscv_vwaddu_vv_u16m2(MB_U8(c0), MB_U8(c1), vl), 255, MB_U8(c1), vl);
    vuint16m2_t z23 = __riscv_vwmaccu_vx_u16m2(__riscv_vwaddu_vv_u16m2(MB_U8(c2), MB_U8(c3), vl), 255, MB_U8(c3), vl);
    vuint16m2_t z45 = __riscv_vwmaccu_vx_u16m2(__riscv_vwaddu_vv_u16m2(MB_U8(c4), MB_U8(c5), vl), 255, MB_U8(c5), vl);
    vuint16m2_t z67 = __riscv_vwmaccu_vx_u16m2(__riscv_vwaddu_vv_u16m2(MB_U8(c6), MB_U8(c7), vl), 255, MB_U8(c7), vl);
#undef MB_U8
    vuint32m4_t y0 = __riscv_vwmaccu_vx_u32m4(__riscv_vwaddu_vv_u32m4(z01, z23, vl), 65535, z23, vl);
    vuint32m4_t y1 = __riscv_vwmaccu_vx_u32m4(__riscv_vwaddu_vv_u32m4(z45, z67, vl), 65535, z67, vl);
    __riscv_vse64_v_u64m8((uint64_t *)dst, __riscv_vwmaccu_vx_u64m8(__riscv_vwaddu_vv_u64m8(y0, y1, vl), 0xFFFFFFFFu, y1, vl), vl);
#else
    __riscv_vsseg8e8_v_i8m1x8(dst, __riscv_vcreate_v_i8m1x8(c0, c1, c2, c3, c4, c5, c6, c7), vl);
#endif
}
#ifdef MB_IFP_PROF   /* bench-only phase timers (rdtime, 24 MHz): pack, tiles + epilogue, compaction, calls */
unsigned long mb_ifp_prof[4];
static inline unsigned long mb_ifp_rdtime(void) { unsigned long t; __asm__ volatile("rdtime %0" : "=r"(t)); return t; }
#define MB_IFP_T(v) unsigned long v = mb_ifp_rdtime()
#else
#define MB_IFP_T(v)
#endif


/* ---------------- packed weights, cached by (weight, bias, multiplier, shift, shape) ---------------- */
typedef struct mb_ifp_wpack {
    const int8_t *w; const int32_t *b, *m, *sh; int32_t ms, ss; int IC, KH, KW, OC, mode;   /* m == NULL: per-tensor (ms, ss) */
    int OCB, S2;            /* 8-OC blocks; slabs per block, even, + 2 zero slabs of read-ahead */
    int8_t *A;              /* [OCB][S2 + 2][8][8] */
    int32_t *bias64, *mult64;
    uint32_t *lsh64;
    uint16_t *rsh64;        /* [2*OCB][64] each */
    uint8_t *gneg;          /* [2*OCB]: the 4-channel group has a negative shift (needs the vsll step) */
} mb_ifp_wpack;

/* Open-addressed table of published packs: lookups are lock-free (an entry is written once, published with a release
 * store and never removed), the mutex only serialises inserts. A model has ~60-300 conv calls (with shards). */
#define MB_IFP_CACHE_SLOTS 2048
static mb_ifp_wpack *mb_ifp_cache[MB_IFP_CACHE_SLOTS];
static pthread_mutex_t mb_ifp_lock = PTHREAD_MUTEX_INITIALIZER;
static inline unsigned mb_ifp_hash(const void *w, const void *b)
{
    uintptr_t h = (uintptr_t)w * 0x9E3779B97F4A7C15ull ^ ((uintptr_t)b >> 4) * 0xC2B2AE3D27D4EB4Full;
    return (unsigned)(h >> 40) & (MB_IFP_CACHE_SLOTS - 1);
}
static inline int mb_ifp_match(const mb_ifp_wpack *p, const int8_t *w, const int32_t *bias, const int32_t *mult,
                               const int32_t *shift, int32_t mult_s, int32_t shift_s, int IC, int KH, int KW, int OC, int mode)
{
    return p->w == w && p->b == bias && p->m == mult && p->sh == shift && (mult || (p->ms == mult_s && p->ss == shift_s)) &&
           p->IC == IC && p->KH == KH && p->KW == KW && p->OC == OC && p->mode == mode;
}

static const mb_ifp_wpack *mb_ifp_weights(const int8_t *w, const int32_t *bias, const int32_t *mult, const int32_t *shift,
                                          int32_t mult_s, int32_t shift_s, int IC, int KH, int KW, int OC, int mode)
{
    const unsigned h0 = mb_ifp_hash(w, bias);
    for (unsigned i = 0; i < MB_IFP_CACHE_SLOTS; i++) {       /* lock-free probe */
        mb_ifp_wpack *q = __atomic_load_n(&mb_ifp_cache[(h0 + i) & (MB_IFP_CACHE_SLOTS - 1)], __ATOMIC_ACQUIRE);
        if (!q) break;
        if (mb_ifp_match(q, w, bias, mult, shift, mult_s, shift_s, IC, KH, KW, OC, mode)) return q;
    }
    pthread_mutex_lock(&mb_ifp_lock);
    unsigned slot = MB_IFP_CACHE_SLOTS;
    for (unsigned i = 0; i < MB_IFP_CACHE_SLOTS; i++) {       /* re-probe under the lock (another thread may have inserted) */
        const unsigned j = (h0 + i) & (MB_IFP_CACHE_SLOTS - 1);
        mb_ifp_wpack *q = mb_ifp_cache[j];
        if (!q) { slot = j; break; }
        if (mb_ifp_match(q, w, bias, mult, shift, mult_s, shift_s, IC, KH, KW, OC, mode)) { pthread_mutex_unlock(&mb_ifp_lock); return q; }
    }
    if (slot == MB_IFP_CACHE_SLOTS) { pthread_mutex_unlock(&mb_ifp_lock); return 0; }   /* table full: rvv fallback */
    mb_ifp_wpack *p = (mb_ifp_wpack *)calloc(1, sizeof *p);
    if (!p) { pthread_mutex_unlock(&mb_ifp_lock); return 0; }
    const int ICG = (IC + 7) / 8, S = mode ? (IC * KH * KW + 7) / 8 : ICG * KH * KW, S2 = (S + 1) & ~1, OCB = (OC + 7) / 8;
    p->w = w; p->b = bias; p->m = mult; p->sh = shift; p->ms = mult_s; p->ss = shift_s; p->IC = IC; p->KH = KH; p->KW = KW; p->OC = OC; p->mode = mode;
    p->OCB = OCB; p->S2 = S2;
    p->A = (int8_t *)aligned_alloc(64, (size_t)OCB * (S2 + 2) * 64);
    p->bias64 = (int32_t *)aligned_alloc(64, (size_t)OCB * 2 * 64 * 4);
    p->mult64 = (int32_t *)aligned_alloc(64, (size_t)OCB * 2 * 64 * 4);
    p->lsh64 = (uint32_t *)aligned_alloc(64, (size_t)OCB * 2 * 64 * 4);
    p->rsh64 = (uint16_t *)aligned_alloc(64, (size_t)OCB * 2 * 64 * 2);
    p->gneg = (uint8_t *)calloc((size_t)OCB * 2, 1);
    if (!p->A || !p->bias64 || !p->mult64 || !p->lsh64 || !p->rsh64 || !p->gneg) {
        free(p->A); free(p->bias64); free(p->mult64); free(p->lsh64); free(p->rsh64); free(p->gneg); free(p);
        pthread_mutex_unlock(&mb_ifp_lock);
        return 0;
    }
    memset(p->A, 0, (size_t)OCB * (S2 + 2) * 64);
    if (mode) {   /* im2col: k = (kh*KW + kw)*IC + ic, slab s = k / 8, lane c = k % 8 */
        const int K = IC * KH * KW;
        for (int ocb = 0; ocb < OCB; ocb++)
            for (int k = 0; k < K; k++) {
                const int kh = k / (KW * IC), kw = (k / IC) % KW, ic = k % IC;
                int8_t *d = p->A + ((size_t)ocb * (S2 + 2) + k / 8) * 64 + (k % 8);
                for (int o = 0; o < 8; o++) {
                    const int oc = ocb * 8 + o;
                    if (oc < OC) d[o * 8] = w[((size_t)(ic * KH + kh) * KW + kw) * OC + oc];
                }
            }
    } else
    for (int ocb = 0; ocb < OCB; ocb++)
        for (int icg = 0; icg < ICG; icg++)
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++) {
                    const int s = (icg * KH + kh) * KW + kw;
                    int8_t *d = p->A + ((size_t)ocb * (S2 + 2) + s) * 64;
                    for (int o = 0; o < 8; o++) {
                        const int oc = ocb * 8 + o;
                        if (oc >= OC) continue;
                        for (int c = 0; c < 8; c++) {
                            const int ic = icg * 8 + c;
                            if (ic < IC) d[o * 8 + c] = w[((size_t)(ic * KH + kh) * KW + kw) * OC + oc];
                        }
                    }
                }
    for (int g = 0; g < 2 * OCB; g++)
        for (int l = 0; l < 64; l++) {
            const int oc = g * 4 + (l & 15) / 4;
            const int ok = oc < OC;
            const int32_t sh = !ok ? 0 : mult ? shift[oc] : shift_s;
            p->bias64[g * 64 + l] = (ok && bias) ? bias[oc] : 0;
            p->mult64[g * 64 + l] = !ok ? 0 : mult ? mult[oc] : mult_s;
            p->lsh64[g * 64 + l] = (uint32_t)(-sh > 0 ? -sh : 0);
            if (sh < 0) p->gneg[g] = 1;
            p->rsh64[g * 64 + l] = (uint16_t)(uint32_t)(sh > 0 ? sh : 0);
        }
    __atomic_store_n(&mb_ifp_cache[slot], p, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&mb_ifp_lock);
    return p;
}

/* ---------------- per-thread scratch ---------------- */
static void *mb_ifp_scratch(int slot, size_t n)
{
    static _Thread_local void *buf[3];
    static _Thread_local size_t cap[3];
    if (n > cap[slot]) {
        free(buf[slot]);
        size_t c = (n + 4095) & ~(size_t)4095;
        buf[slot] = aligned_alloc(64, c);
        cap[slot] = buf[slot] ? c : 0;
        if (!buf[slot]) return 0;
    }
    return buf[slot];
}

/* ---------------- 16 q x 8 OC tile over S2 slabs (asm) ----------------
 * A: weights of this 8-OC block, 64 B per slab (+ 2 zero slabs); boff: byte offsets of each slab's B (+ 2 zeros);
 * bq: packed input + q0*8; bias: 2 x 64 int32 lane patterns; acc: 128 int32 out (v8..v15, v16..v23). */
/* noinline: the asm changes vtype; a call is a vl/vtype barrier for GCC, so the epilogue's intrinsics re-emit
 * their vsetvli after it. */
static __attribute__((noinline)) void mb_ifp_tile(const int8_t *A, const int64_t *boff, const int8_t *bq, long pairs,
                               const int32_t *bias, int32_t *acc)
{
    __asm__ volatile(
        "vl8re32.v v8, (%[b0])\n\t"
        "vl8re32.v v16, (%[b1])\n\t"
        "vsetvli t0, zero, e8, m1, ta, ma\n\t"
        "ld t1, 0(%[bo])\n\t add t1, t1, %[bq]\n\t vl4re8.v v4, (t1)\n\t vl2re8.v v0, (%[a])\n\t"
        "1:\n\t"
        "ld t1, 8(%[bo])\n\t add t1, t1, %[bq]\n\t vl4re8.v v24, (t1)\n\t addi t2, %[a], 64\n\t vl2re8.v v2, (t2)\n\t"
        MB_IFP_VMA(8, 0, 4) MB_IFP_VMA(10, 0, 5) MB_IFP_VMA(12, 0, 6) MB_IFP_VMA(14, 0, 7)
        MB_IFP_VMA(16, 1, 4) MB_IFP_VMA(18, 1, 5) MB_IFP_VMA(20, 1, 6) MB_IFP_VMA(22, 1, 7)
        "ld t1, 16(%[bo])\n\t add t1, t1, %[bq]\n\t vl4re8.v v4, (t1)\n\t addi %[a], %[a], 128\n\t vl2re8.v v0, (%[a])\n\t"
        MB_IFP_VMA(8, 2, 24) MB_IFP_VMA(10, 2, 25) MB_IFP_VMA(12, 2, 26) MB_IFP_VMA(14, 2, 27)
        MB_IFP_VMA(16, 3, 24) MB_IFP_VMA(18, 3, 25) MB_IFP_VMA(20, 3, 26) MB_IFP_VMA(22, 3, 27)
        "addi %[bo], %[bo], 16\n\t addi %[np], %[np], -1\n\t bnez %[np], 1b\n\t"
        "vs8r.v v8, (%[acc])\n\t"
        "addi t1, %[acc], 256\n\t vs8r.v v16, (t1)\n\t"
        : [a] "+r"(A), [bo] "+r"(boff), [np] "+r"(pairs)
        : [bq] "r"(bq), [b0] "r"(bias), [b1] "r"(bias + 64), [acc] "r"(acc)
        : "t0", "t1", "t2", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27");
}

/* ntiles consecutive 16-q tiles of one 8-OC block (B base + 128 bytes per tile), raw accumulators to acc[t][128].
 * Per slab: 6 x vl1re8 (A 2 registers, B 4) and 8 vmadot, the next slab's operands loaded before this slab's
 * vmadots, the B offset of the slab after that read one slab ahead (k1_kernels tilebench: 1.67 ns per vmadot on a
 * 72-slab tile, against 1.89 with one vl4re8 + one vl2re8 and the offset read right before its load). */
static __attribute__((noinline)) void mb_ifp_tiles(const int8_t *A, const int64_t *boff, const int8_t *bq, long pairs,
                                                   const int32_t *bias, int32_t *acc, long ntiles)
{
    __asm__ volatile(
        "vsetvli t0, zero, e8, m1, ta, ma\n\t"
        "2:\n\t"
        "mv t3, %[a]\n\t mv t4, %[bo]\n\t mv t5, %[np]\n\t"
        "vl8re32.v v8, (%[b0])\n\t"
        "vl8re32.v v16, (%[b1])\n\t"
        "ld t1, 0(t4)\n\t ld t6, 8(t4)\n\t add t1, t1, %[bq]\n\t"
        "vl1re8.v v4, (t1)\n\t addi t2, t1, 32\n\t vl1re8.v v5, (t2)\n\t addi t2, t1, 64\n\t vl1re8.v v6, (t2)\n\t addi t2, t1, 96\n\t vl1re8.v v7, (t2)\n\t"
        "vl1re8.v v0, (t3)\n\t addi t2, t3, 32\n\t vl1re8.v v1, (t2)\n\t"
        "1:\n\t"
        "add t1, t6, %[bq]\n\t ld t6, 16(t4)\n\t"
        "vl1re8.v v24, (t1)\n\t addi t2, t1, 32\n\t vl1re8.v v25, (t2)\n\t addi t2, t1, 64\n\t vl1re8.v v26, (t2)\n\t addi t2, t1, 96\n\t vl1re8.v v27, (t2)\n\t"
        "addi t2, t3, 64\n\t vl1re8.v v2, (t2)\n\t addi t2, t3, 96\n\t vl1re8.v v3, (t2)\n\t"
        MB_IFP_VMA(8, 0, 4) MB_IFP_VMA(10, 0, 5) MB_IFP_VMA(12, 0, 6) MB_IFP_VMA(14, 0, 7)
        MB_IFP_VMA(16, 1, 4) MB_IFP_VMA(18, 1, 5) MB_IFP_VMA(20, 1, 6) MB_IFP_VMA(22, 1, 7)
        "add t1, t6, %[bq]\n\t ld t6, 24(t4)\n\t addi t3, t3, 128\n\t"
        "vl1re8.v v4, (t1)\n\t addi t2, t1, 32\n\t vl1re8.v v5, (t2)\n\t addi t2, t1, 64\n\t vl1re8.v v6, (t2)\n\t addi t2, t1, 96\n\t vl1re8.v v7, (t2)\n\t"
        "vl1re8.v v0, (t3)\n\t addi t2, t3, 32\n\t vl1re8.v v1, (t2)\n\t"
        MB_IFP_VMA(8, 2, 24) MB_IFP_VMA(10, 2, 25) MB_IFP_VMA(12, 2, 26) MB_IFP_VMA(14, 2, 27)
        MB_IFP_VMA(16, 3, 24) MB_IFP_VMA(18, 3, 25) MB_IFP_VMA(20, 3, 26) MB_IFP_VMA(22, 3, 27)
        "addi t4, t4, 16\n\t addi t5, t5, -1\n\t bnez t5, 1b\n\t"
        "vs8r.v v8, (%[acc])\n\t"
        "addi t1, %[acc], 256\n\t vs8r.v v16, (t1)\n\t"
        "addi %[acc], %[acc], 512\n\t addi %[bq], %[bq], 128\n\t addi %[nt], %[nt], -1\n\t bnez %[nt], 2b\n\t"
        : [acc] "+r"(acc), [bq] "+r"(bq), [nt] "+r"(ntiles)
        : [a] "r"(A), [bo] "r"(boff), [np] "r"(pairs), [b0] "r"(bias), [b1] "r"(bias + 64)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27");
}


#ifndef MB_IFP_BATCH
#define MB_IFP_BATCH 8   /* tiles per asm call / epilogue pass (0: one tile per call, the first version) */
#endif
#ifndef MB_IFP_QB
#define MB_IFP_QB 128    /* output pixels per q block (multiple of 16 * MB_IFP_BATCH) */
#endif

/* Returns 0 (nothing written) when the shape / offsets are outside this kernel; the caller then runs its rvv code.
 * mult == NULL: one (mult_s, shift_s) for every channel (per-tensor conv2d_s8; the caller checks the equivalence). */
static int mb_ifp_conv(const int8_t *input, const int8_t *weight, const int32_t *bias, int8_t *output,
                       int N, int IC, int IH, int IW, int OC, int KH, int KW, int SH, int SW, int PH, int PW,
                       int input_offset, int filter_offset, int output_offset,
                       const int32_t *output_multiplier, const int32_t *output_shift, int32_t mult_s, int32_t shift_s,
                       int activation_min, int activation_max)
{
    const int OH = (IH + 2 * PH - KH) / SH + 1, OW = (IW + 2 * PW - KW) / SW + 1;
    if (input_offset != 0 || filter_offset != 0 || N < 1 || IC < 1 || OC < 1 || OH < 1 || OW < 1 ||
        SH < 1 || SH > 2 || SW < 1 || SW > 2 || PH < 0 || PW < 0)
        return 0;
    /* im2col mode for small IC (the stems: IC = 3): K = IC*KH*KW packed tap-major into ceil(K/8) slabs instead of
     * KH*KW slabs of 8 channels each (27 -> 32 instead of 72 for a 3x3 stem), and no padded flat-grid columns. */
    const int mode = (IC < 8 && KH * KW > 1 && IC * KH * KW <= 64);
    const mb_ifp_wpack *wp = mb_ifp_weights(weight, bias, output_multiplier, output_shift, mult_s, shift_s, IC, KH, KW, OC, mode);
    const int ICG = (IC + 7) / 8, S = mode ? (IC * KH * KW + 7) / 8 : ICG * KH * KW, S2 = wp ? wp->S2 : 0;
    const int Wq = mode ? OW : OW + (KW - 1) / SW, R = OH + (KH - 1) / SH;
    const size_t Mq = (size_t)OH * Wq, Mt = (Mq + 15) & ~(size_t)15;
    /* Pixels per plane. Planes sit back to back (idle-opt, 2026-12-02): a valid output (ow < OW) reads only flat
     * pixels q + reach <= R*Wq - 1 of its own plane, so a plane needs no read-ahead margin of its own; reads past a
     * plane's end come only from discarded outputs (padded columns ow >= OW, tile rounding q >= Mq) and land in the
     * next plane or in the readable tail after the last one. Halves the plane footprint of the small-plane deep layers
     * (yolov8 128->256 s2 at 10x10: 39 -> 18 KB, within L1). -DMB_IFP_PLANE_MARGIN restores the +40-pixel margin. */
#ifdef MB_IFP_PLANE_MARGIN
    size_t PP = mode ? Mt + 40 : (size_t)R * Wq + 40;
    const size_t tailm = 0;
#else
    size_t PP = mode ? Mt + 40 : (size_t)R * Wq;
    const size_t tailm = (Mt - Mq + (mode ? 0 : (size_t)((KH - 1) / SH) * Wq + (KW - 1) / SW) + 48) * 8;
#endif
    const size_t PP0 = PP;   /* pixels written (and zeroed) per plane */
#ifdef MB_IFP_4K
    /* Opt-in: plane stride within 384 B of a multiple of 4 KB puts the per-plane operand windows of a tile on the same L1
     * sets (isolated tile loop 1.68 ns / vmadot at a 4800 B stride, 2.44 at 4192 B, 3.97 at 8192 B; idle-opt tb2); pad
     * the stride to 1024 B past the multiple (pad pixels are never read by a valid output). With the planes back to
     * back the whole-network effect was mixed (yolov8_nano +1 %, _sc +6 % vs no pad; idle-opt ab1), so it is off. */
    { const size_t d = (PP * 8) % 4096; if (d < 384 || d > 4096 - 384) PP += ((1024 + 4096 - d) % 4096) / 8; }
#endif
    const int nplanes = mode ? S : SH * SW * ICG;
    /* im2col mode builds its slab planes from zero-padded int8 column-phase copies of the input: [cp][ic][Hp][Wc] */
    const int Hp = IH + 2 * PH, Wc = (IW + 2 * PW + SW - 1) / SW + 2;
    const size_t phsz = mode ? (size_t)SW * IC * Hp * Wc : 0;
    int8_t *planes = wp ? (int8_t *)mb_ifp_scratch(0, (size_t)nplanes * PP * 8 + tailm + phsz + 64) : 0;
    int8_t *phase = planes ? planes + (size_t)nplanes * PP * 8 + tailm : 0;
    /* no padded columns and whole 16-pixel tiles: the tiles write the NCHW output directly (no staging copy) */
    const size_t M = (size_t)OH * OW;
    const int direct = (Wq == OW && (M & 15) == 0 && ((uintptr_t)output & 7) == 0);
    int8_t *stage = !wp ? 0 : direct ? output : (int8_t *)mb_ifp_scratch(1, (size_t)wp->OCB * 8 * Mt + 64);
    int64_t *boff = wp ? (int64_t *)mb_ifp_scratch(2, (size_t)(S2 + 2) * 8 + 64 + 512 * (MB_IFP_BATCH > 0 ? MB_IFP_BATCH : 1) + 64) : 0;
    if (!wp || !planes || !stage || !boff)
        return 0;
    int32_t *acc = (int32_t *)(boff + S2 + 2);               /* 128 int32, 64-aligned below */
    acc = (int32_t *)(((uintptr_t)acc + 63) & ~(uintptr_t)63);
    int8_t *tmp = (int8_t *)(acc + 128 * (MB_IFP_BATCH > 0 ? MB_IFP_BATCH : 1));   /* 64 bytes */
    /* slab -> byte offset of its B data (relative to q0 * 8) */
    if (mode)
        for (int s = 0; s < S; s++) boff[s] = (int64_t)((size_t)s * PP * 8);
    else
    for (int icg = 0; icg < ICG; icg++)
        for (int kh = 0; kh < KH; kh++)
            for (int kw = 0; kw < KW; kw++) {
                const int s = (icg * KH + kh) * KW + kw;
                const size_t pl = ((size_t)((kh % SH) * SW + (kw % SW)) * ICG + icg) * PP;
                boff[s] = (int64_t)((pl + (size_t)(kh / SH) * Wq + (size_t)(kw / SW)) * 8);
            }
    for (int s = S; s < S2 + 2; s++) boff[s] = 0;

    for (int n = 0; n < N; n++) {
        const int8_t *in = input + (size_t)n * IC * IH * IW;
        int8_t *out = output + (size_t)n * OC * M;
        if (direct) stage = out;
        /* ---- 1. pack ---- */
        MB_IFP_T(t_start);
        if (mode) {
            /* (a) zero-padded int8 column-phase copies: padded column pc -> phase pc % SW, column pc / SW */
            memset(phase, 0, phsz);
            for (int ic = 0; ic < IC; ic++)
                for (int ih = 0; ih < IH; ih++) {
                    const int8_t *src = in + ((size_t)ic * IH + ih) * IW;
                    const size_t prow = (size_t)(ih + PH) * Wc;
                    if (SW == 1) { memcpy(phase + (size_t)ic * Hp * Wc + prow + PW, src, (size_t)IW); continue; }
                    const int ph_e = PW & 1, col_e = PW >> 1, ph_o = (PW + 1) & 1, col_o = (PW + 1) >> 1;
                    int8_t *de = phase + ((size_t)ph_e * IC + ic) * Hp * Wc + prow + col_e;
                    int8_t *dodd = phase + ((size_t)ph_o * IC + ic) * Hp * Wc + prow + col_o;
                    const int ne = (IW + 1) / 2, no = IW / 2;
                    size_t vl;
                    for (int t = 0; t < ne; t += (int)vl) {
                        vl = __riscv_vsetvl_e8m2((size_t)(ne - t));
                        size_t nb = (size_t)IW - 2 * (size_t)t; if (nb > 2 * vl) nb = 2 * vl;
                        vuint16m4_t w16 = __riscv_vreinterpret_v_u8m4_u16m4(__riscv_vle8_v_u8m4((const uint8_t *)src + 2 * (size_t)t, nb));
                        __riscv_vse8_v_u8m2((uint8_t *)de + t, __riscv_vnsrl_wx_u8m2(w16, 0, vl), vl);
                        size_t vo = (t < no) ? ((size_t)(no - t) < vl ? (size_t)(no - t) : vl) : 0;
                        if (vo) __riscv_vse8_v_u8m2((uint8_t *)dodd + t, __riscv_vnsrl_wx_u8m2(w16, 8, vl), vo);
                    }
                }
            /* (b) slab planes: plane s, pixel q = oh*OW + ow, lane c = tap-major k = 8s + c */
            const int K = IC * KH * KW;
            for (int oh = 0; oh < OH; oh++)
                for (int s = 0; s < S; s++) {
                    const int8_t *src[8];
                    for (int c = 0; c < 8; c++) {
                        const int k = 8 * s + c;
                        if (k >= K) { src[c] = 0; continue; }
                        const int kh = k / (KW * IC), kw = (k / IC) % KW, ic = k % IC;
                        src[c] = phase + ((size_t)(kw % SW) * IC + ic) * Hp * Wc + (size_t)(oh * SH + kh) * Wc + kw / SW;
                    }
                    int8_t *dst = planes + ((size_t)s * PP + (size_t)oh * OW) * 8;
                    size_t vl;
                    for (int x = 0; x < OW; x += (int)vl) {
                        vl = __riscv_vsetvl_e8m1((size_t)(OW - x));
                        vint8m1_t z = __riscv_vmv_v_x_i8m1(0, vl);
                        vint8m1_t c0 = src[0] ? __riscv_vle8_v_i8m1(src[0] + x, vl) : z, c1 = src[1] ? __riscv_vle8_v_i8m1(src[1] + x, vl) : z;
                        vint8m1_t c2 = src[2] ? __riscv_vle8_v_i8m1(src[2] + x, vl) : z, c3 = src[3] ? __riscv_vle8_v_i8m1(src[3] + x, vl) : z;
                        vint8m1_t c4 = src[4] ? __riscv_vle8_v_i8m1(src[4] + x, vl) : z, c5 = src[5] ? __riscv_vle8_v_i8m1(src[5] + x, vl) : z;
                        vint8m1_t c6 = src[6] ? __riscv_vle8_v_i8m1(src[6] + x, vl) : z, c7 = src[7] ? __riscv_vle8_v_i8m1(src[7] + x, vl) : z;
                        mb_ifp_put8(dst + (size_t)x * 8, c0, c1, c2, c3, c4, c5, c6, c7, vl);
                    }
                }
            /* tail tile read-ahead: pixels [Mq, Mt + 40) of every plane are read by the last tile: keep them defined */
            for (int s2 = 0; s2 < S; s2++) memset(planes + ((size_t)s2 * PP + Mq) * 8, 0, (PP0 - Mq) * 8);
        } else if (PH == 0 && PW == 0 && SH == 1 && SW == 1) {
            /* no padding: plane rows are contiguous (Wq == IW), so each channel group is one flat run of IH*IW
             * pixels; only the read-ahead margin past them needs zeros */
            const int np = IH * IW;
            for (int icg = 0; icg < ICG; icg++) {
                const int8_t *src[8];
                for (int c = 0; c < 8; c++) src[c] = (icg * 8 + c < IC) ? in + (size_t)(icg * 8 + c) * IH * IW : 0;
                int8_t *dst = planes + (size_t)icg * PP * 8;
                size_t vl;
                for (int x = 0; x < np; x += (int)vl) {
                    vl = __riscv_vsetvl_e8m1((size_t)(np - x));
                    vint8m1_t z = __riscv_vmv_v_x_i8m1(0, vl);
                    vint8m1_t c0 = src[0] ? __riscv_vle8_v_i8m1(src[0] + x, vl) : z, c1 = src[1] ? __riscv_vle8_v_i8m1(src[1] + x, vl) : z;
                    vint8m1_t c2 = src[2] ? __riscv_vle8_v_i8m1(src[2] + x, vl) : z, c3 = src[3] ? __riscv_vle8_v_i8m1(src[3] + x, vl) : z;
                    vint8m1_t c4 = src[4] ? __riscv_vle8_v_i8m1(src[4] + x, vl) : z, c5 = src[5] ? __riscv_vle8_v_i8m1(src[5] + x, vl) : z;
                    vint8m1_t c6 = src[6] ? __riscv_vle8_v_i8m1(src[6] + x, vl) : z, c7 = src[7] ? __riscv_vle8_v_i8m1(src[7] + x, vl) : z;
                    mb_ifp_put8(dst + (size_t)x * 8, c0, c1, c2, c3, c4, c5, c6, c7, vl);
                }
                memset(dst + (size_t)np * 8, 0, (PP0 - (size_t)np) * 8);
            }
        } else {
        if (PP == PP0) memset(planes, 0, (size_t)nplanes * PP * 8);
        else for (int pl = 0; pl < nplanes; pl++) memset(planes + (size_t)pl * PP * 8, 0, PP0 * 8);
        for (int pr = 0; pr < IH + 2 * PH; pr++) {
            const int ih = pr - PH, rp = pr % SH, r = pr / SH;
            if (ih < 0 || ih >= IH || r >= R) continue;
            for (int icg = 0; icg < ICG; icg++) {
                const int8_t *src[8];
                for (int c = 0; c < 8; c++) src[c] = (icg * 8 + c < IC) ? in + ((size_t)(icg * 8 + c) * IH + ih) * IW : 0;
                if (SW == 1) {
                    int8_t *dst = planes + ((((size_t)rp * SW) * ICG + icg) * PP + (size_t)r * Wq + PW) * 8;
                    int ncol = IW; if (PW + ncol > Wq) ncol = Wq - PW;
                    size_t vl;
                    for (int x = 0; x < ncol; x += (int)vl) {
                        vl = __riscv_vsetvl_e8m1((size_t)(ncol - x));
                        vint8m1_t z = __riscv_vmv_v_x_i8m1(0, vl);
                        vint8m1_t c0 = src[0] ? __riscv_vle8_v_i8m1(src[0] + x, vl) : z, c1 = src[1] ? __riscv_vle8_v_i8m1(src[1] + x, vl) : z;
                        vint8m1_t c2 = src[2] ? __riscv_vle8_v_i8m1(src[2] + x, vl) : z, c3 = src[3] ? __riscv_vle8_v_i8m1(src[3] + x, vl) : z;
                        vint8m1_t c4 = src[4] ? __riscv_vle8_v_i8m1(src[4] + x, vl) : z, c5 = src[5] ? __riscv_vle8_v_i8m1(src[5] + x, vl) : z;
                        vint8m1_t c6 = src[6] ? __riscv_vle8_v_i8m1(src[6] + x, vl) : z, c7 = src[7] ? __riscv_vle8_v_i8m1(src[7] + x, vl) : z;
                        mb_ifp_put8(dst + (size_t)x * 8, c0, c1, c2, c3, c4, c5, c6, c7, vl);
                    }
                } else {
                    /* SW == 2: input column iw -> padded column iw + PW -> phase (iw + PW) & 1, column (iw + PW) >> 1.
                     * Even iw (2t): phase PW & 1, column t + (PW >> 1); odd iw (2t + 1): phase (PW + 1) & 1,
                     * column t + ((PW + 1) >> 1). One contiguous load of 2*vl bytes per channel, split by vnsrl. */
                    const int ph_e = PW & 1, col_e = PW >> 1, ph_o = (PW + 1) & 1, col_o = (PW + 1) >> 1;
                    int8_t *de = planes + ((((size_t)rp * SW + ph_e) * ICG + icg) * PP + (size_t)r * Wq) * 8;
                    int8_t *dodd = planes + ((((size_t)rp * SW + ph_o) * ICG + icg) * PP + (size_t)r * Wq) * 8;
                    const int ne_all = (IW + 1) / 2, no_all = IW / 2;
                    int ne = ne_all; if (col_e + ne > Wq) ne = Wq - col_e; if (ne < 0) ne = 0;
                    int no = no_all; if (col_o + no > Wq) no = Wq - col_o; if (no < 0) no = 0;
                    const int nt = ne > no ? ne : no;
                    size_t vl;
                    for (int t = 0; t < nt; t += (int)vl) {
                        vl = __riscv_vsetvl_e8m1((size_t)(nt - t));
                        size_t nb = (size_t)IW - 2 * (size_t)t; if (nb > 2 * vl) nb = 2 * vl;   /* bytes left in the row */
                        vint8m1_t e0, e1, e2, e3, e4, e5, e6, e7, o0, o1, o2, o3, o4, o5, o6, o7;
#define MB_IFP_SPLIT(C) do { if (!src[C]) { e##C = o##C = __riscv_vmv_v_x_i8m1(0, vl); break; } \
    vuint16m2_t w16 = __riscv_vreinterpret_v_u8m2_u16m2(__riscv_vreinterpret_v_i8m2_u8m2(__riscv_vle8_v_i8m2(src[C] + 2 * (size_t)t, nb))); \
    e##C = __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vnsrl_wx_u8m1(w16, 0, vl)); \
    o##C = __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vnsrl_wx_u8m1(w16, 8, vl)); } while (0)
                        MB_IFP_SPLIT(0); MB_IFP_SPLIT(1); MB_IFP_SPLIT(2); MB_IFP_SPLIT(3);
                        MB_IFP_SPLIT(4); MB_IFP_SPLIT(5); MB_IFP_SPLIT(6); MB_IFP_SPLIT(7);
#undef MB_IFP_SPLIT
                        size_t ve = (t < ne) ? ((size_t)(ne - t) < vl ? (size_t)(ne - t) : vl) : 0;
                        size_t vo = (t < no) ? ((size_t)(no - t) < vl ? (size_t)(no - t) : vl) : 0;
                        if (ve) mb_ifp_put8(de + ((size_t)col_e + t) * 8, e0, e1, e2, e3, e4, e5, e6, e7, ve);
                        if (vo) mb_ifp_put8(dodd + ((size_t)col_o + t) * 8, o0, o1, o2, o3, o4, o5, o6, o7, vo);
                    }
                }
            }
        }
        }   /* planar packing */
        /* ---- 2/3/4. tiles + epilogue into the staging buffer [oc][Mt] (or the output, direct) ---- */
        MB_IFP_T(t_pack);
#if MB_IFP_BATCH > 0 && !defined(MB_IFP_QOUTER) && !defined(MB_IFP_NOEPI)
        /* q blocks outermost, 8-channel blocks inside: a block's slice of the packed input (QB pixels plus the tap
         * reach, every plane) stays in L1 while the weights stream; with the channel blocks outermost every block
         * re-read the whole packed input from L2 (~7 GB/s on the X60). */
        for (size_t qb = 0; qb < Mt; qb += MB_IFP_QB)
        for (int ocb = 0; ocb < wp->OCB; ocb++) {
            const int8_t *Ab = wp->A + (size_t)ocb * (S2 + 2) * 64;
            const size_t qe = qb + MB_IFP_QB < Mt ? qb + MB_IFP_QB : Mt;
            for (size_t q0 = qb; q0 < qe; q0 += 16 * MB_IFP_BATCH) {
                const long nt = (long)((qe - q0) / 16 < MB_IFP_BATCH ? (qe - q0) / 16 : MB_IFP_BATCH);
                mb_ifp_tiles(Ab, boff, planes + q0 * 8, S2 / 2, wp->bias64 + (size_t)ocb * 128, acc, nt);
#ifdef MB_IFP_TILES_ONLY   /* bench-only: time the tiles without their epilogue (output not written) */
                continue;
#endif
                for (int a = 0; a < 2; a++) {
                    const int g = ocb * 2 + a;
                    if (g * 4 >= OC) break;
                    const size_t vl = 64;
                    const vint32m8_t vm = __riscv_vle32_v_i32m8(wp->mult64 + (size_t)g * 64, vl);
                    const vuint32m8_t vls = __riscv_vle32_v_u32m8(wp->lsh64 + (size_t)g * 64, vl);
                    const vuint16m4_t vrs = __riscv_vle16_v_u16m4(wp->rsh64 + (size_t)g * 64, vl);
                    const int neg = wp->gneg[g];
#ifndef MB_IFP_NO_SATN
                    /* full int8 range: one saturating narrow (shift 0, exact) = max / min + truncating narrow (2 fewer ops
                     * in the dependent chain; yolov8 epilogue -0.8 %). -DMB_IFP_NO_SATN: always max / min / vnsra */
                    const int fullrange = activation_min <= -128 && activation_max >= 127;
#else
                    const int fullrange = 0;
#endif
                    const int nrow = OC - g * 4 < 4 ? OC - g * 4 : 4;   /* rows past OC not stored (output may be the stage) */
                    /* narrowed byte 16b + 4i + j = (pixel 4b + j, channel 4g + i); as 16 words w[4b + i]: gather
                     * [w0 w4 w1 w5 w2 w6 w3 w7 | w8 w12 w9 w13 w10 w14 w11 w15] = per channel i its 16 pixels as two
                     * 8-byte halves (field 0: pixels 0-7, field 1: pixels 8-15), stored by one strided segment store */
                    static const uint16_t mb_ifp_tix[16] = {0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15};
                    const vuint16m1_t vix = __riscv_vle16_v_u16m1(mb_ifp_tix, 16);
                    for (long t = 0; t < nt; t++) {
                        vint32m8_t v = __riscv_vle32_v_i32m8(acc + 128 * t + 64 * a, vl);
                        v = __riscv_vsmul_vv_i32m8(v, vm, __RISCV_VXRM_RNU, vl);
                        if (neg) v = __riscv_vsll_vv_i32m8(v, vls, vl);           /* lsh lanes are 0 otherwise */
                        vint16m4_t o16 = __riscv_vnclip_wv_i16m4(v, vrs, __RISCV_VXRM_RNU, vl);
                        if (output_offset) o16 = __riscv_vsadd_vx_i16m4(o16, (int16_t)output_offset, vl);
                        vint8m2_t o8;
                        if (fullrange) o8 = __riscv_vnclip_wx_i8m2(o16, 0, __RISCV_VXRM_RNU, vl);
                        else {
                            o16 = __riscv_vmax_vx_i16m4(o16, (int16_t)activation_min, vl);
                            o16 = __riscv_vmin_vx_i16m4(o16, (int16_t)activation_max, vl);
                            o8 = __riscv_vnsra_wx_i8m2(o16, 0, vl);
                        }
                        vint32m2_t w32 = __riscv_vreinterpret_v_i8m2_i32m2(o8);
                        vint64m2_t g64 = __riscv_vreinterpret_v_i32m2_i64m2(__riscv_vrgatherei16_vv_i32m2(w32, vix, 16));
                        int8_t *st = stage + (size_t)(g * 4) * Mt + q0 + 16 * (size_t)t;
                        __riscv_vssseg2e64_v_i64m1x2((int64_t *)st, (ptrdiff_t)Mt,
                            __riscv_vcreate_v_i64m1x2(__riscv_vget_v_i64m2_i64m1(g64, 0), __riscv_vget_v_i64m2_i64m1(g64, 1)), (size_t)nrow);
                    }
                }
            }
        }
#else
#if defined(MB_IFP_QOUTER)
        for (size_t q0 = 0; q0 < Mt; q0 += 16)
            for (int ocb = 0; ocb < wp->OCB; ocb++)
#else
        for (int ocb = 0; ocb < wp->OCB; ocb++)
            for (size_t q0 = 0; q0 < Mt; q0 += 16)
#endif
            {
                const int8_t *Ab = wp->A + (size_t)ocb * (S2 + 2) * 64;
                mb_ifp_tile(Ab, boff, planes + q0 * 8, S2 / 2, wp->bias64 + (size_t)ocb * 128, acc);
#ifndef MB_IFP_NOEPI
                for (int a = 0; a < 2; a++) {
                    const int g = ocb * 2 + a;
                    if (g * 4 >= OC) break;
                    const size_t vl = 64;
                    vint32m8_t v = __riscv_vle32_v_i32m8(acc + 64 * a, vl);
                    v = __riscv_vsmul_vv_i32m8(v, __riscv_vle32_v_i32m8(wp->mult64 + (size_t)g * 64, vl), __RISCV_VXRM_RNU, vl);
                    v = __riscv_vsll_vv_i32m8(v, __riscv_vle32_v_u32m8(wp->lsh64 + (size_t)g * 64, vl), vl);
                    vint16m4_t o16 = __riscv_vnclip_wv_i16m4(v, __riscv_vle16_v_u16m4(wp->rsh64 + (size_t)g * 64, vl), __RISCV_VXRM_RNU, vl);
                    o16 = __riscv_vsadd_vx_i16m4(o16, (int16_t)output_offset, vl);
                    o16 = __riscv_vmax_vx_i16m4(o16, (int16_t)activation_min, vl);
                    o16 = __riscv_vmin_vx_i16m4(o16, (int16_t)activation_max, vl);
                    __riscv_vse8_v_i8m2(tmp, __riscv_vnsra_wx_i8m2(o16, 0, vl), vl);
                    /* tmp byte 16b + 4i + j = (pixel 4b + j, oc 4g + i); field f of segment b = oc f's pixels 4b..4b+3 */
                    vint32m1x4_t rr = __riscv_vlseg4e32_v_i32m1x4((const int32_t *)tmp, 4);
                    int8_t *st = stage + (size_t)(g * 4) * Mt + q0;
                    const int nrow = OC - g * 4;   /* >= 1; rows past OC are not stored (the output may be the stage) */
                    __riscv_vse32_v_i32m1((int32_t *)st, __riscv_vget_v_i32m1x4_i32m1(rr, 0), 4);
                    if (nrow > 1) __riscv_vse32_v_i32m1((int32_t *)(st + Mt), __riscv_vget_v_i32m1x4_i32m1(rr, 1), 4);
                    if (nrow > 2) __riscv_vse32_v_i32m1((int32_t *)(st + 2 * Mt), __riscv_vget_v_i32m1x4_i32m1(rr, 2), 4);
                    if (nrow > 3) __riscv_vse32_v_i32m1((int32_t *)(st + 3 * Mt), __riscv_vget_v_i32m1x4_i32m1(rr, 3), 4);
                }
#endif
            }
#endif
        MB_IFP_T(t_main);
        /* ---- compaction: valid columns of the flat grid -> NCHW ---- */
        for (int oc = 0; oc < OC && !direct; oc++) {
            const int8_t *s = stage + (size_t)oc * Mt;
            int8_t *d = out + (size_t)oc * M;
            if (Wq == OW) { memcpy(d, s, M); continue; }
            for (int oh = 0; oh < OH; oh++) {
                const int8_t *sr = s + (size_t)oh * Wq; int8_t *dr = d + (size_t)oh * OW;
                size_t vl;
                for (int x = 0; x < OW; x += (int)vl) {
                    vl = __riscv_vsetvl_e8m2((size_t)(OW - x));
                    __riscv_vse8_v_i8m2(dr + x, __riscv_vle8_v_i8m2(sr + x, vl), vl);
                }
            }
        }
#ifdef MB_IFP_PROF
        MB_IFP_T(t_end);
        mb_ifp_prof[0] += t_pack - t_start; mb_ifp_prof[1] += t_main - t_pack; mb_ifp_prof[2] += t_end - t_main; mb_ifp_prof[3]++;
#endif
    }
    return 1;
}
#endif /* MB_IFP_CORE */

static void mb_ifp_rvv_ref(const int8_t *input, const int8_t *weight, const int32_t *bias, int8_t *output,
                           int N, int IC, int IH, int IW, int OC, int KH, int KW, int SH, int SW, int PH, int PW,
                           int input_offset, int filter_offset, int output_offset,
                           const int32_t *output_multiplier, const int32_t *output_shift,
                           int activation_min, int activation_max);

void kernel_conv2d_s8_pc(const int8_t *input, const int8_t *weight,
                         const int32_t *bias, int8_t *output,
                         int N, int IC, int IH, int IW, int OC,
                         int KH, int KW, int SH, int SW, int PH, int PW,
                         int input_offset, int filter_offset, int output_offset,
                         const int32_t *output_multiplier, const int32_t *output_shift,
                         int activation_min, int activation_max)
{
    if (!mb_ifp_conv(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                     input_offset, filter_offset, output_offset, output_multiplier, output_shift, 0, 0,
                     activation_min, activation_max))
        mb_ifp_rvv_ref(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                       input_offset, filter_offset, output_offset, output_multiplier, output_shift,
                       activation_min, activation_max);
}


/* ---- the rvv kernel (kernels/rvv/rvv_conv2d_s8_pc_rvv_vsmul_vnclip_pc.c), renamed: the fallback ---- */
#ifndef MB_CONV_TILE
#define MB_CONV_TILE 4
#endif

/* Per-oc requant vectors for the current OC block (lanes oc_base .. oc_base+vl). */
#define MB_PC_LOAD_REQ()                                                      \
    vint32m4_t _pm = __riscv_vle32_v_i32m4(output_multiplier + oc_base, vl);  \
    vint32m4_t _ps = __riscv_vle32_v_i32m4(output_shift + oc_base, vl);       \
    vuint32m4_t _psl = __riscv_vreinterpret_v_i32m4_u32m4(                    \
        __riscv_vmax_vx_i32m4(__riscv_vneg_v_i32m4(_ps, vl), 0, vl));         \
    vuint16m2_t _psr = __riscv_vncvt_x_x_w_u16m2(                             \
        __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmax_vx_i32m4(_ps, 0, vl)), vl)

#define MB_PC_STORE_PIX(ACC, OFF)                                                \
    do {                                                                      \
        vint32m4_t _sc = __riscv_vsmul_vv_i32m4((ACC), _pm, __RISCV_VXRM_RNU, vl); \
        _sc = __riscv_vsll_vv_i32m4(_sc, _psl, vl);                          \
        vint16m2_t _o16 = __riscv_vnclip_wv_i16m2(_sc, _psr, __RISCV_VXRM_RNU, vl); \
        _o16 = __riscv_vsadd_vx_i16m2(_o16, (int16_t)output_offset, vl);      \
        _o16 = __riscv_vmax_vx_i16m2(_o16, (int16_t)activation_min, vl);      \
        _o16 = __riscv_vmin_vx_i16m2(_o16, (int16_t)activation_max, vl);      \
        vint8m1_t _v = __riscv_vnsra_wx_i8m1(_o16, 0, vl);                   \
        __riscv_vsse8_v_i8m1((op) + (OFF), st, _v, vl);                       \
    } while (0)

static void mb_ifp_rvv_ref(const int8_t *input, const int8_t *weight,
                      const int32_t *bias, int8_t *output,
                      int N, int IC, int IH, int IW, int OC,
                      int KH, int KW, int SH, int SW, int PH, int PW,
                      int input_offset, int filter_offset, int output_offset,
                      const int32_t *output_multiplier, const int32_t *output_shift,
                      int activation_min, int activation_max)
{
    int OH = (IH + 2*PH - KH) / SH + 1;
    int OW = (IW + 2*PW - KW) / SW + 1;

    const ptrdiff_t oc_stride = (ptrdiff_t)IC * KH * KW;

    /* OC cache blocking, lifted from rvv_oc_blocked: keep a TILE_OC slab of
     * weights resident in L1D across the whole spatial sweep instead of
     * walking the entire weight tensor per output position. */
    enum { L1D_OC_BUDGET_BYTES = 24 * 1024 };
    const int vlmax_oc = (int)__riscv_vsetvlmax_e32m4();
    const int oc_slab_bytes = (int)oc_stride;
    int TILE_OC;
    if (oc_slab_bytes > 0 && oc_slab_bytes <= L1D_OC_BUDGET_BYTES) {
        TILE_OC = L1D_OC_BUDGET_BYTES / oc_slab_bytes;
        if (TILE_OC > vlmax_oc) TILE_OC = (TILE_OC / vlmax_oc) * vlmax_oc;
        else                    TILE_OC = vlmax_oc;
    } else {
        TILE_OC = vlmax_oc;
    }
    if (TILE_OC > OC) TILE_OC = OC;
    if (TILE_OC <= 0) TILE_OC = OC;

    for (int oc_outer = 0; oc_outer < OC; oc_outer += TILE_OC) {
        int oc_end = oc_outer + TILE_OC;
        if (oc_end > OC) oc_end = OC;

    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            int ow = 0;

            /* ---- tiled strip: MB_CONV_TILE pixels share each weight load ---- */
            for (; ow + MB_CONV_TILE <= OW; ow += MB_CONV_TILE) {
                int oc_base = oc_outer;
                while (oc_base < oc_end) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(oc_end - oc_base));

                    vint32m4_t a0, a1, a2, a3;
                    if (bias != NULL) {
                        vint32m4_t vb = __riscv_vle32_v_i32m4(bias + oc_base, vl);
                        a0 = vb; a1 = vb; a2 = vb; a3 = vb;
                    } else {
                        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
                        a0 = vz; a1 = vz; a2 = vz; a3 = vz;
                    }

                    for (int ic = 0; ic < IC; ic++) {
                        const int8_t *in_ic =
                            input + (size_t)(n*IC + ic) * IH * IW;
                        const int8_t *w_ic = weight
                            + (size_t)ic * KH * KW * OC + oc_base;

                        for (int kh = 0; kh < KH; kh++) {
                            int ih = oh * SH - PH + kh;
                            int row_in = (ih >= 0 && ih < IH);
                            const int8_t *wq = w_ic + (size_t)kh * KW * OC;
                            int iw0 = ow * SW - PW;
                            int iw_last = iw0 + (MB_CONV_TILE - 1) * SW + (KW - 1);
                            const int8_t *ip = in_ic + (size_t)ih * IW + iw0;

                            if (row_in && iw0 >= 0 && iw_last < IW) {
                                /* all taps of all TILE pixels in bounds */
                                for (int kw = 0; kw < KW; kw++) {
                                    vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                                    vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                        vw8, (int16_t)filter_offset, vl);
                                    const int8_t *q = ip + kw;
                                    a0 = __riscv_vwmacc_vx_i32m4(a0,
                                        (int16_t)((int32_t)q[0]        + input_offset), vw16, vl);
                                    a1 = __riscv_vwmacc_vx_i32m4(a1,
                                        (int16_t)((int32_t)q[SW]       + input_offset), vw16, vl);
                                    a2 = __riscv_vwmacc_vx_i32m4(a2,
                                        (int16_t)((int32_t)q[2*SW]     + input_offset), vw16, vl);
                                    a3 = __riscv_vwmacc_vx_i32m4(a3,
                                        (int16_t)((int32_t)q[3*SW]     + input_offset), vw16, vl);
                                    wq += OC;
                                }
                            } else {
                                const int8_t *in_row = in_ic + (size_t)ih * IW;
                                for (int kw = 0; kw < KW; kw++) {
                                    vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                                    vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                        vw8, (int16_t)filter_offset, vl);
                                    int8_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                                    if (row_in) {
                                        int w0 = iw0 + kw;
                                        if (w0 >= 0 && w0 < IW)             b0 = in_row[w0];
                                        if (w0+SW >= 0 && w0+SW < IW)       b1 = in_row[w0+SW];
                                        if (w0+2*SW >= 0 && w0+2*SW < IW)   b2 = in_row[w0+2*SW];
                                        if (w0+3*SW >= 0 && w0+3*SW < IW)   b3 = in_row[w0+3*SW];
                                    }
                                    a0 = __riscv_vwmacc_vx_i32m4(a0,
                                        (int16_t)((int32_t)b0 + input_offset), vw16, vl);
                                    a1 = __riscv_vwmacc_vx_i32m4(a1,
                                        (int16_t)((int32_t)b1 + input_offset), vw16, vl);
                                    a2 = __riscv_vwmacc_vx_i32m4(a2,
                                        (int16_t)((int32_t)b2 + input_offset), vw16, vl);
                                    a3 = __riscv_vwmacc_vx_i32m4(a3,
                                        (int16_t)((int32_t)b3 + input_offset), vw16, vl);
                                    wq += OC;
                                }
                            }
                        }
                    }

                    int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW
                                        + (size_t)oh * OW + ow;
                    ptrdiff_t st = (ptrdiff_t)(OH * OW);
                    MB_PC_LOAD_REQ();
                    MB_PC_STORE_PIX(a0, 0);
                    MB_PC_STORE_PIX(a1, 1);
                    MB_PC_STORE_PIX(a2, 2);
                    MB_PC_STORE_PIX(a3, 3);

                    oc_base += (int)vl;
                }
            }

            /* ---- half-width strip: 2 pixels per weight load.
             * OW=7 shapes (dronet conv_modules.4/5/6) left 3 of every
             * 7 columns on the untiled path, which is why they gained
             * least from TILE=4 (19-33% of the vwmacc ceiling vs ~50%
             * for OW=56/14). A 2-pixel tier reclaims most of it. */
            for (; ow + 2 <= OW; ow += 2) {
                int oc_base = oc_outer;
                while (oc_base < oc_end) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(oc_end - oc_base));

                    vint32m4_t a0, a1;
                    if (bias != NULL) {
                        vint32m4_t vb = __riscv_vle32_v_i32m4(bias + oc_base, vl);
                        a0 = vb; a1 = vb;
                    } else {
                        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
                        a0 = vz; a1 = vz;
                    }

                    for (int ic = 0; ic < IC; ic++) {
                        const int8_t *in_ic =
                            input + (size_t)(n*IC + ic) * IH * IW;
                        const int8_t *w_ic = weight
                            + (size_t)ic * KH * KW * OC + oc_base;

                        for (int kh = 0; kh < KH; kh++) {
                            int ih = oh * SH - PH + kh;
                            int row_in = (ih >= 0 && ih < IH);
                            const int8_t *wq = w_ic + (size_t)kh * KW * OC;
                            int iw0 = ow * SW - PW;
                            int iw_last = iw0 + 1 * SW + (KW - 1);
                            const int8_t *ip = in_ic + (size_t)ih * IW + iw0;

                            if (row_in && iw0 >= 0 && iw_last < IW) {
                                /* all taps of all TILE pixels in bounds */
                                for (int kw = 0; kw < KW; kw++) {
                                    vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                                    vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                        vw8, (int16_t)filter_offset, vl);
                                    const int8_t *q = ip + kw;
                                    a0 = __riscv_vwmacc_vx_i32m4(a0,
                                        (int16_t)((int32_t)q[0]        + input_offset), vw16, vl);
                                    a1 = __riscv_vwmacc_vx_i32m4(a1,
                                        (int16_t)((int32_t)q[SW]       + input_offset), vw16, vl);
                                    wq += OC;
                                }
                            } else {
                                const int8_t *in_row = in_ic + (size_t)ih * IW;
                                for (int kw = 0; kw < KW; kw++) {
                                    vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                                    vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                        vw8, (int16_t)filter_offset, vl);
                                    int8_t b0 = 0, b1 = 0;
                                    if (row_in) {
                                        int w0 = iw0 + kw;
                                        if (w0 >= 0 && w0 < IW)             b0 = in_row[w0];
                                        if (w0+SW >= 0 && w0+SW < IW)       b1 = in_row[w0+SW];
                                    }
                                    a0 = __riscv_vwmacc_vx_i32m4(a0,
                                        (int16_t)((int32_t)b0 + input_offset), vw16, vl);
                                    a1 = __riscv_vwmacc_vx_i32m4(a1,
                                        (int16_t)((int32_t)b1 + input_offset), vw16, vl);
                                    wq += OC;
                                }
                            }
                        }
                    }

                    int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW
                                        + (size_t)oh * OW + ow;
                    ptrdiff_t st = (ptrdiff_t)(OH * OW);
                    MB_PC_LOAD_REQ();
                    MB_PC_STORE_PIX(a0, 0);
                    MB_PC_STORE_PIX(a1, 1);

                    oc_base += (int)vl;
                }
            }

            /* ---- remainder columns: one pixel at a time ---- */
            for (; ow < OW; ow++) {
                int oc_base = oc_outer;
                while (oc_base < oc_end) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(oc_end - oc_base));
                    vint32m4_t vacc;
                    if (bias != NULL) vacc = __riscv_vle32_v_i32m4(bias + oc_base, vl);
                    else              vacc = __riscv_vmv_v_x_i32m4(0, vl);

                    for (int ic = 0; ic < IC; ic++) {
                        const int8_t *in_ic =
                            input + (size_t)(n*IC + ic) * IH * IW;
                        const int8_t *w_ic = weight
                            + (size_t)ic * KH * KW * OC + oc_base;
                        for (int kh = 0; kh < KH; kh++) {
                            int ih = oh * SH - PH + kh;
                            int row_in = (ih >= 0 && ih < IH);
                            const int8_t *in_row = in_ic + (size_t)ih * IW;
                            const int8_t *wq = w_ic + (size_t)kh * KW * OC;
                            int iw0 = ow * SW - PW;
                            for (int kw = 0; kw < KW; kw++) {
                                int iw = iw0 + kw;
                                int8_t in_byte = 0;
                                if (row_in && iw >= 0 && iw < IW)
                                    in_byte = in_row[iw];
                                vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                                vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                    vw8, (int16_t)filter_offset, vl);
                                vacc = __riscv_vwmacc_vx_i32m4(vacc,
                                    (int16_t)((int32_t)in_byte + input_offset),
                                    vw16, vl);
                                wq += OC;
                            }
                        }
                    }

                    int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW
                                        + (size_t)oh * OW + ow;
                    ptrdiff_t st = (ptrdiff_t)(OH * OW);
                    MB_PC_LOAD_REQ();
                    MB_PC_STORE_PIX(vacc, 0);
                    oc_base += (int)vl;
                }
            }
        }
    }
    }
}


#undef MB_PC_STORE_PIX
#undef MB_PC_LOAD_REQ
