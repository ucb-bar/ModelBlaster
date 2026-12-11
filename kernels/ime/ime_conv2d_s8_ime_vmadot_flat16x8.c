/* source: curated */
/* algorithm: ime_vmadot_flat16x8 */
/* accuracy_class: bit_exact */
/* weight_layout: ihwoc */
/* origin: k1_kernels round (2026-12-01). Per-tensor conv2d_s8 twin of ime_conv2d_s8_pc_ime_vmadot_flat16x8.c (SpaceMiT
 *   K1 IME implicit GEMM, cluster 0 harts only, backend ime_x60, opt-in --pin-algorithm conv2d_s8=ime_vmadot_flat16x8).
 *   The core (packing, tiles, epilogue) is that file's, verbatim, under MB_IFP_CORE; see its header for the data flow.
 *
 *   Per-tensor equivalence: with input / filter / output offsets 0 and -31 <= shift <= 31, the rvv_x60 per-tensor
 *   kernel's requantize (vsmul RNU; shift < 0: vsll by -shift then vnclip 0; else vnclip RNU by shift; + offset;
 *   clamp; narrow) is lane for lane the per-channel one with every channel given (multiplier, shift), so the core
 *   runs with one (multiplier, shift) for all channels and the output is byte-identical. Every other call (DroNet's
 *   convs are all symmetric with shifts 7-11) runs the rvv_x60 per-tensor kernel, copied below and renamed. */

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

static void mb_ifp_s8_rvv_ref(const int8_t *input, const int8_t *weight, const int32_t *bias, int8_t *output,
                              int N, int IC, int IH, int IW, int OC, int KH, int KW, int SH, int SW, int PH, int PW,
                              int input_offset, int filter_offset, int output_offset,
                              int output_multiplier, int output_shift, int activation_min, int activation_max);

void kernel_conv2d_s8(const int8_t *input, const int8_t *weight,
                      const int32_t *bias, int8_t *output,
                      int N, int IC, int IH, int IW, int OC,
                      int KH, int KW, int SH, int SW, int PH, int PW,
                      int input_offset, int filter_offset, int output_offset,
                      int output_multiplier, int output_shift,
                      int activation_min, int activation_max)
{
    if (output_offset == 0 && output_shift >= -31 && output_shift <= 31 &&
        mb_ifp_conv(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                    input_offset, filter_offset, 0, 0, 0, output_multiplier, output_shift,
                    activation_min, activation_max))
        return;
    mb_ifp_s8_rvv_ref(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                      input_offset, filter_offset, output_offset, output_multiplier, output_shift,
                      activation_min, activation_max);
}

/* ---- the rvv_x60 per-tensor kernel (kernels/rvv_x60/rvv_x60_conv2d_s8_rvv_vsmul_vnclip.c), renamed: the fallback ---- */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>

#ifndef MB_CONV_TILE
#define MB_CONV_TILE 4
#endif

static inline vint8m1_t mb_requant_i32m4(vint32m4_t vacc,
                                         int output_multiplier, int output_shift,
                                         int output_offset,
                                         int activation_min, int activation_max,
                                         size_t vl)
{
    vint32m4_t vscaled = __riscv_vsmul_vx_i32m4(
        vacc, output_multiplier, __RISCV_VXRM_RNU, vl);
    vint16m2_t vout16;
    if (output_shift < 0) {
        vint32m4_t vsh = __riscv_vsll_vx_i32m4(vscaled, (size_t)(-output_shift), vl);
        vout16 = __riscv_vnclip_wx_i16m2(vsh, 0, __RISCV_VXRM_RNU, vl);
    } else if (output_shift < 32) {
        vout16 = __riscv_vnclip_wx_i16m2(vscaled, (size_t)output_shift,
                                         __RISCV_VXRM_RNU, vl);
    } else {
        int sa2 = output_shift - 31;
        if (sa2 > 31) sa2 = 31;
        vint32m4_t v2 = __riscv_vsra_vx_i32m4(vscaled, 31, vl);
        vout16 = __riscv_vnclip_wx_i16m2(v2, (size_t)sa2, __RISCV_VXRM_RNU, vl);
    }
    vout16 = __riscv_vadd_vx_i16m2(vout16, (int16_t)output_offset, vl);
    vout16 = __riscv_vmax_vx_i16m2(vout16, (int16_t)activation_min, vl);
    vout16 = __riscv_vmin_vx_i16m2(vout16, (int16_t)activation_max, vl);
    return __riscv_vnsra_wx_i8m1(vout16, 0, vl);
}

/* Store one output pixel's vl channels.
 *
 * V9: the vsse8 strided store is reinstated. Output is NCHW so a pixel's vl
 * channels sit OH*OW apart; the _obuf form spilled the vector to the stack
 * and then ran vl scalar load/stores (on dronet conv_modules.0 that is
 * 3136 px x 32 ch = 100k pairs). vsse8 expresses the same access pattern as
 * one instruction and measured 5.8% on dronet conv.
 *
 * The V8 port dropped it only to change one variable at a time while
 * chasing correctness. The root cause turned out to be 32-bit index
 * arithmetic wrapping for BSS buffers above 0x80000000 -- the STORE FORM was
 * never implicated, only the index arithmetic, which oc_blocked's size_t
 * hoisting (kept here) fixes. So vsse8 comes back and is re-measured. */
#define MB_STORE_PIX(ACC, OFF)                                                \
    do {                                                                      \
        vint8m1_t _v = mb_requant_i32m4((ACC), output_multiplier,             \
            output_shift, output_offset, activation_min, activation_max, vl); \
        __riscv_vsse8_v_i8m1((op) + (OFF), st, _v, vl);                       \
    } while (0)


/* ==========================================================================
 * PATH A -- tiled-direct (production default; used for every KH*KW > 1 shape)
 * Verbatim body of the previous kernels/rvv/rvv_conv2d_s8_rvv_vsmul_vnclip.c
 * kernel_conv2d_s8, now a static function. Its original doc block follows.
 * ==========================================================================
 */
/* NOTE: the rvv_vsmul_vnclip ALGORITHM is retired. Measured on FPGA it is
 * wrong on yolov8n (untiled -> max_abs_err=3, tiled -> Store/AMO access fault)
 * while spike reports bit-exact, because it indexes the input with 32-bit int
 * arithmetic that wraps for BSS buffers above 0x80000000. This file now carries
 * the rvv_oc_blocked-derived tiled port so that EVERY selector path is safe:
 * rvv_vsmul_vnclip sorts before rvv_oc_blocked in spec.algorithms, so leaving
 * the old code here would keep handing models the broken kernel. Collapse the
 * two names when convenient.
 */
/* origin: rvv_oc_blocked (OC cache blocking + size_t-hoisted indexing)
 *         WITH output-pixel register tiling cascaded 4 -> 2 -> 1.
 *
 * Why this file exists
 * --------------------
 * Two separate results forced this combination.
 *
 * 1. Tiling is the big win. Amortizing one weight vle8+vwadd over several
 *    output pixels took conv2d_s8 1.64x on dronet and 1.70x on fused_full,
 *    because conv was bound by per-reduction-index scalar overhead, not by
 *    vector width. (Vectorizing over OW instead was 1.7x SLOWER -- it makes
 *    the input the vector operand, and at SW=2 that is a vlse8 gather which
 *    this vector unit serialises.)
 *
 * 2. But tiling was built on rvv_vsmul_vnclip, and that kernel is WRONG on
 *    yolov8n: measured on FPGA, oc_blocked -> err=0, untiled vsmul_vnclip
 *    -> err=3, tiled vsmul_vnclip -> Store/AMO access fault. All three are
 *    bit-exact on spike, which cannot see it. The defect predates all
 *    tiling work.
 *
 * The two kernels have byte-identical MAC and requantize sequences. They
 * differ in exactly three things, and this file takes oc_blocked's side of
 * all three rather than guessing which one matters:
 *   - the oc_outer L1D blocking loop;
 *   - the size_t-hoisted row offset. vsmul_vnclip indexes the input as
 *     input[((n*IC+ic)*IH+ih)*IW+iw], entirely in int. oc_blocked hoists it
 *     to size_t with the comment that 32-bit index arithmetic wraps when a
 *     BSS-placed buffer's low 32 bits cross the int32 sign boundary --
 *     buffers live above 0x80000000, so their low word is negative as an
 *     int32. That is layout-dependent, which is exactly why the symptom
 *     moves between err=1 / err=3 / fault as the binary shifts;
 *   - the store form (V8 took oc_blocked's _obuf round-trip; V9 below
 *     reinstates vsse8 now that the index arithmetic is proven to be the
 *     actual defect).
 *
 * Padding semantics are preserved: an out-of-bounds tap is NOT skipped, it
 * contributes input_offset*(w+filter_offset), because the quantized pad
 * value 0 still carries the input zero point. Only the all-in-bounds fast
 * path elides the per-tap checks.
 */

static __attribute__((noinline)) void mb_conv2d_s8_tiled_direct(const int8_t *input, const int8_t *weight,
                      const int32_t *bias, int8_t *output,
                      int N, int IC, int IH, int IW, int OC,
                      int KH, int KW, int SH, int SW, int PH, int PW,
                      int input_offset, int filter_offset, int output_offset,
                      int output_multiplier, int output_shift,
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
                    MB_STORE_PIX(a0, 0);
                    MB_STORE_PIX(a1, 1);
                    MB_STORE_PIX(a2, 2);
                    MB_STORE_PIX(a3, 3);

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
                    MB_STORE_PIX(a0, 0);
                    MB_STORE_PIX(a1, 1);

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
                    MB_STORE_PIX(vacc, 0);
                    oc_base += (int)vl;
                }
            }
        }
    }
    }
}

#if !defined(MB_NO_IGEMM_1X1)

/* ==========================================================================
 * PATH B -- implicit GEMM with an indirection buffer (used for KH==KW==1).
 * Verbatim body of kernels/rvv/rvv_conv2d_s8_rvv_igemm.c's kernel_conv2d_s8,
 * now a static function. Its original doc block follows.
 * ==========================================================================
 */
/* weight_layout: ihwoc  (same pre-pack as rvv_oc_blocked / rvv_vsmul_vnclip:
 *  weight[((ic*KH+kh)*KW+kw)*OC+oc], OC innermost/contiguous.) */
/*
 * conv2d_s8 as implicit GEMM (XNNPACK igemm style), adapted to this SoC's
 * hardware constraints and to ModelBlaster's NCHW/planar tensor layout.
 *
 * WHY (diagnosis this file is trying to fix)
 * -------------------------------------------
 * rvv_vsmul_vnclip / rvv_oc_blocked already vectorize over OC (the natural
 * choice: weight is OC-contiguous, so an OC-wide vle8+vwmacc is the MAC),
 * and already register-tile 4 output pixels per weight load (1.64-1.88x
 * win, because that amortizes the weight vle8+vwadd across pixels). What
 * neither does is amortize the PADDING/BOUNDS BOOKKEEPING across the
 * reduction. Their loop nest is:
 *
 *   oc_base loop:
 *     for ic in IC:                      <-- redone per oc_base slice
 *       for kh in KH:                    <-- redone per ic (IC-fold waste)
 *         ih = oh*SH-PH+kh; row_in = ...; iw0 = ...; iw_last = ...
 *         if (row_in && in-bounds) { for kw: MAC }
 *         else                     { for kw: per-pixel-masked MAC }
 *
 * `ih`, `row_in`, `iw0`, `iw_last` do not depend on `ic` at all, yet they
 * are recomputed on every one of the IC iterations, and the whole thing is
 * redone again for every oc_base slice of the OC cache-blocking loop (up
 * to OC/vl times). For a 1x1 conv (KH=KW=1, dronet has one) that bookkeeping
 * IS the entire non-MAC cost of the tap. This is exactly the
 * "per-reduction-index overhead ... address arithmetic and a branch for
 * every vwmacc" diagnosis: the address/branch work already happens at
 * per-K-step granularity (well, per-(ic,kh) granularity after tiling), but
 * K = IC*KH*KW is not the loop the bookkeeping is over.
 *
 * THE FIX: an indirection buffer (XNNPACK's own trick), adapted to NCHW.
 * -------------------------------------------------------------------
 * XNNPACK's igemm builds one pointer per (output pixel, kernel tap) into
 * NHWC input, where a fixed pixel's IC channel values are contiguous, so
 * the K-loop over IC is a `*a0++` walk. Our input is NCHW (channel-planar):
 * a fixed pixel's channels are IH*IW bytes apart, not 1 byte apart. That
 * is fine for a *scalar* load (this kernel never turns it into a vector
 * strided load -- see the "measured and refuted" note below) -- it is
 * exactly as costly as a `*a0++` walk, just with a runtime stride instead
 * of 1. So the same trick applies with an added per-tap step size:
 *
 *   for a tile of MR=4 (then 2, then 1) consecutive output columns, build
 *   ONCE (before the oc_base loop, i.e. shared across the WHOLE OC sweep,
 *   not just the WHOLE IC reduction):
 *     aptr[pixel][tap]  = &input[n, 0, ih(tap), iw(tap,pixel)]   (ic=0 base)
 *                         or &mb_igemm_zero if that tap is out of bounds
 *     astep[pixel][tap] = IH*IW   (real data: walk to the next channel)
 *                         or 0    (padding: keep re-reading the same zero
 *                                  byte every ic step -- branch-free, and
 *                                  still contributes input_offset*(w+
 *                                  filter_offset) per ic, matching the
 *                                  conv2d_s8 spec's OOB semantics exactly)
 *
 *   Then the reduction becomes, per tap, per ic:
 *     vw8  = vle8(weight_tap_base + ic*(KH*KW*OC), vl)   // still OC-contig
 *     vw16 = vwadd_vx(vw8, filter_offset, vl)
 *     a[j] = vwmacc_vx(a[j], *p[j] + input_offset, vw16, vl)   for j in MR
 *     p[j] += astep[j][tap]                                    for j in MR
 *
 *   No branch, no ih/row_in/iw0 recompute, anywhere in that loop. The
 *   bookkeeping drops from O(TILE_OC/vl * IC * KH) occurrences per output
 *   tile down to O(MR * KH*KW) occurrences -- an IC-fold (up to 512x) and
 *   oc_base-fold (up to 8x, OC/vl) reduction, done ONCE per (n,oh,ow_tile)
 *   and reused by every oc_base slice.
 *
 *   The indirection buffer itself is a small stack array (<= MB_CONV_TILE *
 *   KH*KW pointers, e.g. 4*9=36 for a 3x3 -- nowhere near a materialised
 *   im2col buffer, which would be OH*OW*KH*KW*IC bytes). This matches
 *   XNNPACK's own microkernel, which also re-walks the SAME `a[]` pointer
 *   array once per nc-tile (rewinding `a -= ks`) rather than caching input
 *   data across the N/OC sweep -- redundant A-side re-reads across OC
 *   tiles is standard GEMM microkernel practice, not a defect; L1D makes
 *   the re-read cheap. This file does the same (rebuild-not-cache across
 *   oc_base is fine; what's fixed is the address ARITHMETIC, not the data
 *   re-reads).
 *
 * MEASURED AND REFUTED -- do not repeat:
 *   - This file never turns the input access into a *vector* strided load
 *     (no vlse8 on input). Every K-step input read is one scalar load per
 *     accumulator row (exactly as many scalar loads as vsmul_vnclip does
 *     today), because Saturn serialises strided vector loads to ~1
 *     elem/cycle and OW-vectorization already measured 1.7x slower for
 *     exactly that reason.
 *   - oc_blocked (this file's OC slab strategy, unchanged) is kept because
 *     dropping it was 1.66-1.81x slower previously.
 *
 * CORRECTNESS: all pointer/index arithmetic that scales with N, IC, IH, IW
 * or OC is size_t/ptrdiff_t (see rule: 32-bit index arithmetic wraps for
 * BSS buffers above 0x80000000 -- this kernel does MORE pointer arithmetic
 * than its predecessors, via the running `p[j] += astep` walk, so this is
 * enforced even more carefully here than in oc_blocked).
 *
 * mr x nr tile: mr=4 (register-tiled output pixels, cascading 4 -> 2 -> 1
 * for OW remainders) x nr=vlmax_e32m4 (32 output channels at VLEN=256,
 * LMUL=4). mr=4 matches fmaPipeDepth=4 -- four independent i32m4
 * accumulators (16 of 32 vector registers) keep the MAC pipeline full
 * without register pressure spilling the weight/temp registers.
 */

/* Build the indirection buffer for `mr` consecutive output columns starting
 * at (oh, ow0), for one batch element (in_n0 = input + n*IC*IH*IW, i.e. the
 * ic=0 base of that batch's channel-plane stack). One (pointer, ic-step)
 * pair per (pixel, tap); a tap out of [0,IH)x[0,IW) bounds for a pixel gets
 * the zero sentinel with step=0, so the caller's ic-loop reads the same
 * zero byte every step -- no per-element branch, and it still contributes
 * input_offset*(w+filter_offset) per ic exactly as the conv2d_s8 spec
 * requires for out-of-bounds taps.
 *
 * aptr/astep are flat [mr*taps] arrays, row-major as [pixel][tap] with row
 * stride `taps` (taps = KH*KW, constant for the whole kernel call, so the
 * caller can size/index a single buffer for every mr tier).
 */
static inline void mb_igemm_build_indir(
    const int8_t *restrict in_n0, int IH, int IW,
    int oh, int ow0, int SH, int SW, int PH, int PW, int KH, int KW,
    int mr, int taps,
    const int8_t **restrict aptr, ptrdiff_t *restrict astep)
{
    static const int8_t mb_igemm_zero = 0;
    const ptrdiff_t ic_stride = (ptrdiff_t)IH * (ptrdiff_t)IW;

    for (int j = 0; j < mr; j++) {
        const int ow_j = ow0 + j;
        int t = 0;
        for (int kh = 0; kh < KH; kh++) {
            const int ih = oh * SH - PH + kh;
            const int row_ok = (ih >= 0 && ih < IH);
            for (int kw = 0; kw < KW; kw++, t++) {
                const int iw = ow_j * SW - PW + kw;
                const size_t idx = (size_t)j * (size_t)taps + (size_t)t;
                if (row_ok && iw >= 0 && iw < IW) {
                    aptr[idx]  = in_n0 + (size_t)ih * (size_t)IW + (size_t)iw;
                    astep[idx] = ic_stride;
                } else {
                    aptr[idx]  = &mb_igemm_zero;
                    astep[idx] = 0;
                }
            }
        }
    }
}

static __attribute__((noinline, noipa)) void mb_conv2d_s8_igemm(const int8_t *input, const int8_t *weight,
                      const int32_t *bias, int8_t *output,
                      int N, int IC, int IH, int IW, int OC,
                      int KH, int KW, int SH, int SW, int PH, int PW,
                      int input_offset, int filter_offset, int output_offset,
                      int output_multiplier, int output_shift,
                      int activation_min, int activation_max)
{
    int OH = (IH + 2*PH - KH) / SH + 1;
    int OW = (IW + 2*PW - KW) / SW + 1;
    const int taps = KH * KW;

    const ptrdiff_t oc_stride = (ptrdiff_t)IC * KH * KW;
    const ptrdiff_t w_ic_stride = (ptrdiff_t)KH * (ptrdiff_t)KW * (ptrdiff_t)OC;

    /* Indirection buffer, sized once for the largest tier (MB_CONV_TILE);
     * smaller tiers just use the first mr*taps entries. */
    const int8_t *aptr_buf[MB_CONV_TILE * (taps > 0 ? taps : 1)];
    ptrdiff_t     astep_buf[MB_CONV_TILE * (taps > 0 ? taps : 1)];

    /* OC cache blocking, unchanged from rvv_oc_blocked / rvv_vsmul_vnclip:
     * keep a TILE_OC slab of weights resident in L1D across the whole
     * spatial sweep instead of walking the entire weight tensor per
     * output position. */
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
        const int8_t *in_n0 = input + (size_t)n * (size_t)IC * (size_t)IH * (size_t)IW;

        for (int oh = 0; oh < OH; oh++) {
            int ow = 0;

            /* ---- tiled strip: MB_CONV_TILE pixels share the indirection
             * buffer AND every weight load across the whole oc_base sweep. */
            for (; ow + MB_CONV_TILE <= OW; ow += MB_CONV_TILE) {
                mb_igemm_build_indir(in_n0, IH, IW, oh, ow, SH, SW, PH, PW,
                                      KH, KW, MB_CONV_TILE, taps,
                                      aptr_buf, astep_buf);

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

                    for (int t = 0; t < taps; t++) {
                        const int8_t *p0 = aptr_buf[0*(size_t)taps + t];
                        const int8_t *p1 = aptr_buf[1*(size_t)taps + t];
                        const int8_t *p2 = aptr_buf[2*(size_t)taps + t];
                        const int8_t *p3 = aptr_buf[3*(size_t)taps + t];
                        const ptrdiff_t s0 = astep_buf[0*(size_t)taps + t];
                        const ptrdiff_t s1 = astep_buf[1*(size_t)taps + t];
                        const ptrdiff_t s2 = astep_buf[2*(size_t)taps + t];
                        const ptrdiff_t s3 = astep_buf[3*(size_t)taps + t];
                        const int8_t *wq = weight + (size_t)t * (size_t)OC + (size_t)oc_base;

                        for (int ic = 0; ic < IC; ic++) {
                            vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                            vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                vw8, (int16_t)filter_offset, vl);

                            a0 = __riscv_vwmacc_vx_i32m4(a0,
                                (int16_t)((int32_t)(*p0) + input_offset), vw16, vl);
                            a1 = __riscv_vwmacc_vx_i32m4(a1,
                                (int16_t)((int32_t)(*p1) + input_offset), vw16, vl);
                            a2 = __riscv_vwmacc_vx_i32m4(a2,
                                (int16_t)((int32_t)(*p2) + input_offset), vw16, vl);
                            a3 = __riscv_vwmacc_vx_i32m4(a3,
                                (int16_t)((int32_t)(*p3) + input_offset), vw16, vl);

                            p0 += s0; p1 += s1; p2 += s2; p3 += s3;
                            wq += w_ic_stride;
                        }
                    }

                    int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW
                                        + (size_t)oh * OW + ow;
                    ptrdiff_t st = (ptrdiff_t)(OH * OW);
                    MB_STORE_PIX(a0, 0);
                    MB_STORE_PIX(a1, 1);
                    MB_STORE_PIX(a2, 2);
                    MB_STORE_PIX(a3, 3);

                    oc_base += (int)vl;
                }
            }

            /* ---- half-width strip: 2 pixels. Same indirection scheme,
             * mr=2. Reclaims the OW=7-style shapes (dronet conv_modules
             * .4/5/6) that the 4-wide tile leaves 3-of-7 columns idle on. */
            for (; ow + 2 <= OW; ow += 2) {
                mb_igemm_build_indir(in_n0, IH, IW, oh, ow, SH, SW, PH, PW,
                                      KH, KW, 2, taps, aptr_buf, astep_buf);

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

                    for (int t = 0; t < taps; t++) {
                        const int8_t *p0 = aptr_buf[0*(size_t)taps + t];
                        const int8_t *p1 = aptr_buf[1*(size_t)taps + t];
                        const ptrdiff_t s0 = astep_buf[0*(size_t)taps + t];
                        const ptrdiff_t s1 = astep_buf[1*(size_t)taps + t];
                        const int8_t *wq = weight + (size_t)t * (size_t)OC + (size_t)oc_base;

                        for (int ic = 0; ic < IC; ic++) {
                            vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                            vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                vw8, (int16_t)filter_offset, vl);

                            a0 = __riscv_vwmacc_vx_i32m4(a0,
                                (int16_t)((int32_t)(*p0) + input_offset), vw16, vl);
                            a1 = __riscv_vwmacc_vx_i32m4(a1,
                                (int16_t)((int32_t)(*p1) + input_offset), vw16, vl);

                            p0 += s0; p1 += s1;
                            wq += w_ic_stride;
                        }
                    }

                    int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW
                                        + (size_t)oh * OW + ow;
                    ptrdiff_t st = (ptrdiff_t)(OH * OW);
                    MB_STORE_PIX(a0, 0);
                    MB_STORE_PIX(a1, 1);

                    oc_base += (int)vl;
                }
            }

            /* ---- remainder columns: one pixel at a time, mr=1. Still goes
             * through the same branch-free indirection scheme -- there is
             * no separate "slow path" in this kernel at all, unlike its
             * predecessors, because the padding sentinel makes the fast
             * and slow cases the same code. */
            for (; ow < OW; ow++) {
                mb_igemm_build_indir(in_n0, IH, IW, oh, ow, SH, SW, PH, PW,
                                      KH, KW, 1, taps, aptr_buf, astep_buf);

                int oc_base = oc_outer;
                while (oc_base < oc_end) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(oc_end - oc_base));
                    vint32m4_t vacc;
                    if (bias != NULL) vacc = __riscv_vle32_v_i32m4(bias + oc_base, vl);
                    else              vacc = __riscv_vmv_v_x_i32m4(0, vl);

                    for (int t = 0; t < taps; t++) {
                        const int8_t *p0 = aptr_buf[t];
                        const ptrdiff_t s0 = astep_buf[t];
                        const int8_t *wq = weight + (size_t)t * (size_t)OC + (size_t)oc_base;

                        for (int ic = 0; ic < IC; ic++) {
                            vint8m1_t vw8 = __riscv_vle8_v_i8m1(wq, vl);
                            vint16m2_t vw16 = __riscv_vwadd_vx_i16m2(
                                vw8, (int16_t)filter_offset, vl);
                            vacc = __riscv_vwmacc_vx_i32m4(vacc,
                                (int16_t)((int32_t)(*p0) + input_offset), vw16, vl);
                            p0 += s0;
                            wq += w_ic_stride;
                        }
                    }

                    int8_t *op = output + ((size_t)n * OC + oc_base) * OH * OW
                                        + (size_t)oh * OW + ow;
                    ptrdiff_t st = (ptrdiff_t)(OH * OW);
                    MB_STORE_PIX(vacc, 0);
                    oc_base += (int)vl;
                }
            }
        }
    }
    }
}

#endif /* !MB_NO_IGEMM_1X1 */


/* ==========================================================================
 * DISPATCH
 * ========================================================================== */
#if defined(MODELBLASTER_RVV_IHWOC_WEIGHTS)
#define MB_X60S8_RQ_ARGS int mult, int shift, int ooff, int amin, int amax
#define MB_X60S8_SIGP const int8_t *input, const int8_t *weight, const int32_t *bias, int8_t *output, int IC, int IH, int IW, int OC, int KH, int KW, int SH, int SW, int PH, int PW, MB_X60S8_RQ_ARGS
static inline vint8m1_t mb_x60s8_rq4(vint32m4_t acc, MB_X60S8_RQ_ARGS, size_t vl) {
    vint32m4_t s = __riscv_vsmul_vx_i32m4(acc, mult, __RISCV_VXRM_RNU, vl); vint16m2_t o;
    if (shift < 0) o = __riscv_vnclip_wx_i16m2(__riscv_vsll_vx_i32m4(s, (size_t)(-shift), vl), 0, __RISCV_VXRM_RNU, vl);
    else if (shift < 32) o = __riscv_vnclip_wx_i16m2(s, (size_t)shift, __RISCV_VXRM_RNU, vl);
    else { int sa = shift - 31; if (sa > 31) sa = 31; o = __riscv_vnclip_wx_i16m2(__riscv_vsra_vx_i32m4(s, 31, vl), (size_t)sa, __RISCV_VXRM_RNU, vl); }
    o = __riscv_vadd_vx_i16m2(o, (int16_t)ooff, vl); o = __riscv_vmax_vx_i16m2(o, (int16_t)amin, vl); o = __riscv_vmin_vx_i16m2(o, (int16_t)amax, vl);
    return __riscv_vnsra_wx_i8m1(o, 0, vl); }
static inline __attribute__((always_inline)) void mb_x60s8_flat6_t1(const int8_t*in,const int8_t*w,const int32_t*bias,int8_t*out,int IC,int OC,size_t Pp,size_t p0,size_t vl,int oc0,MB_X60S8_RQ_ARGS){
 vint32m4_t a0=__riscv_vmv_v_x_i32m4(bias?bias[oc0+0]:0,vl);
 const int8_t*xp=in+p0; const int8_t*wp=w+oc0;
 for(int ic=0;ic<IC;ic++){ if(ic+4<IC) __builtin_prefetch(xp+(size_t)4*Pp,0,3); vint16m2_t x16=__riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(xp,vl),vl); a0=__riscv_vwmacc_vx_i32m4(a0,(int16_t)wp[0],x16,vl); xp+=Pp; wp+=OC; }
 __riscv_vse8_v_i8m1(out+(size_t)(oc0+0)*Pp+p0,mb_x60s8_rq4(a0,mult,shift,ooff,amin,amax,vl),vl);
}
static inline __attribute__((always_inline)) void mb_x60s8_flat6_t6(const int8_t*in,const int8_t*w,const int32_t*bias,int8_t*out,int IC,int OC,size_t Pp,size_t p0,size_t vl,int oc0,MB_X60S8_RQ_ARGS){
 vint32m4_t a0=__riscv_vmv_v_x_i32m4(bias?bias[oc0+0]:0,vl);
 vint32m4_t a1=__riscv_vmv_v_x_i32m4(bias?bias[oc0+1]:0,vl);
 vint32m4_t a2=__riscv_vmv_v_x_i32m4(bias?bias[oc0+2]:0,vl);
 vint32m4_t a3=__riscv_vmv_v_x_i32m4(bias?bias[oc0+3]:0,vl);
 vint32m4_t a4=__riscv_vmv_v_x_i32m4(bias?bias[oc0+4]:0,vl);
 vint32m4_t a5=__riscv_vmv_v_x_i32m4(bias?bias[oc0+5]:0,vl);
 const int8_t*xp=in+p0; const int8_t*wp=w+oc0;
 for(int ic=0;ic<IC;ic++){ if(ic+4<IC) __builtin_prefetch(xp+(size_t)4*Pp,0,3); vint16m2_t x16=__riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(xp,vl),vl); a0=__riscv_vwmacc_vx_i32m4(a0,(int16_t)wp[0],x16,vl); a1=__riscv_vwmacc_vx_i32m4(a1,(int16_t)wp[1],x16,vl); a2=__riscv_vwmacc_vx_i32m4(a2,(int16_t)wp[2],x16,vl); a3=__riscv_vwmacc_vx_i32m4(a3,(int16_t)wp[3],x16,vl); a4=__riscv_vwmacc_vx_i32m4(a4,(int16_t)wp[4],x16,vl); a5=__riscv_vwmacc_vx_i32m4(a5,(int16_t)wp[5],x16,vl); xp+=Pp; wp+=OC; }
 __riscv_vse8_v_i8m1(out+(size_t)(oc0+0)*Pp+p0,mb_x60s8_rq4(a0,mult,shift,ooff,amin,amax,vl),vl);
 __riscv_vse8_v_i8m1(out+(size_t)(oc0+1)*Pp+p0,mb_x60s8_rq4(a1,mult,shift,ooff,amin,amax,vl),vl);
 __riscv_vse8_v_i8m1(out+(size_t)(oc0+2)*Pp+p0,mb_x60s8_rq4(a2,mult,shift,ooff,amin,amax,vl),vl);
 __riscv_vse8_v_i8m1(out+(size_t)(oc0+3)*Pp+p0,mb_x60s8_rq4(a3,mult,shift,ooff,amin,amax,vl),vl);
 __riscv_vse8_v_i8m1(out+(size_t)(oc0+4)*Pp+p0,mb_x60s8_rq4(a4,mult,shift,ooff,amin,amax,vl),vl);
 __riscv_vse8_v_i8m1(out+(size_t)(oc0+5)*Pp+p0,mb_x60s8_rq4(a5,mult,shift,ooff,amin,amax,vl),vl);
}
static int mb_x60s8_flat6(MB_X60S8_SIGP){ if(KH!=1||KW!=1||SH!=1||SW!=1||PH||PW) return 0; const size_t Pp=(size_t)IH*IW;
 int G=(int)(16384/IC); G=(G/6)*6; if(G<6)G=6;
 for(int g0=0;g0<OC;g0+=G){ const int g1=g0+G<OC?g0+G:OC; size_t vl;
  for(size_t p0=0;p0<Pp;p0+=vl){ vl=__riscv_vsetvl_e32m4(Pp-p0); int oc0=g0;
   for(;oc0+6<=g1;oc0+=6) mb_x60s8_flat6_t6(input,weight,bias,output,IC,OC,Pp,p0,vl,oc0,mult,shift,ooff,amin,amax);
   for(;oc0<g1;oc0++) mb_x60s8_flat6_t1(input,weight,bias,output,IC,OC,Pp,p0,vl,oc0,mult,shift,ooff,amin,amax);
 }} return 1; }
static int mb_x60s8_rows6(MB_X60S8_SIGP){ if(KW>16) return 0; const int OH=(IH+2*PH-KH)/SH+1, OW=(IW+2*PW-KW)/SW+1; const size_t oplane=(size_t)OH*OW, iplane=(size_t)IH*IW;
 uint8_t cm[16][256]; int cf[16];
 for(int oc0=0;oc0<OC;oc0+=6){ const int noc=OC-oc0<6?OC-oc0:6;
  const int c0=oc0+(0<noc?0:noc-1);
  const int c1=oc0+(1<noc?1:noc-1);
  const int c2=oc0+(2<noc?2:noc-1);
  const int c3=oc0+(3<noc?3:noc-1);
  const int c4=oc0+(4<noc?4:noc-1);
  const int c5=oc0+(5<noc?5:noc-1);
  size_t vl; for(int ow0=0;ow0<OW;ow0+=(int)vl){
   vl=__riscv_vsetvl_e32m4((size_t)(OW-ow0)); const int last=ow0+(int)vl-1;
   { vuint32m4_t lane=__riscv_vid_v_u32m4(vl);
     for(int kw=0;kw<KW;kw++){ const int off=kw-PW; int lo=(off>=0)?0:(-off+SW-1)/SW; int hi=(IW-1-off<0)?-1:(IW-1-off)/SW; if(lo<ow0)lo=ow0; if(hi>last)hi=last;
       if(lo>hi){ cf[kw]=-1; continue; } cf[kw]=(lo==ow0&&hi==last); vbool8_t m=__riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u32m4_b8(lane,(uint32_t)(lo-ow0),vl),__riscv_vmsleu_vx_u32m4_b8(lane,(uint32_t)(hi-ow0),vl),vl); __riscv_vsm_v_b8(cm[kw],m,vl); } }
   for(int oh=0;oh<OH;oh++){
    vint32m4_t a0=__riscv_vmv_v_x_i32m4(bias?bias[c0]:0,vl);
    vint32m4_t a1=__riscv_vmv_v_x_i32m4(bias?bias[c1]:0,vl);
    vint32m4_t a2=__riscv_vmv_v_x_i32m4(bias?bias[c2]:0,vl);
    vint32m4_t a3=__riscv_vmv_v_x_i32m4(bias?bias[c3]:0,vl);
    vint32m4_t a4=__riscv_vmv_v_x_i32m4(bias?bias[c4]:0,vl);
    vint32m4_t a5=__riscv_vmv_v_x_i32m4(bias?bias[c5]:0,vl);
    for(int ic=0;ic<IC;ic++){ const int8_t*pl=input+(size_t)ic*iplane;
     for(int kh=0;kh<KH;kh++){ const int ih=oh*SH-PH+kh; if(ih<0||ih>=IH) continue; const int8_t*row=pl+(size_t)ih*IW; const int8_t*wr=weight+(size_t)((ic*KH+kh)*KW)*OC;
      for(int kw=0;kw<KW;kw++){ if(cf[kw]<0) continue; const int8_t*base=row+(ptrdiff_t)ow0*SW+kw-PW; const int8_t*wk=wr+(size_t)kw*OC;
       if(cf[kw]){ vint16m2_t x16=__riscv_vsext_vf2_i16m2((SW==1?__riscv_vle8_v_i8m1(base,vl):__riscv_vlse8_v_i8m1(base,SW,vl)),vl); a0=__riscv_vwmacc_vx_i32m4(a0,(int16_t)wk[c0],x16,vl); a1=__riscv_vwmacc_vx_i32m4(a1,(int16_t)wk[c1],x16,vl); a2=__riscv_vwmacc_vx_i32m4(a2,(int16_t)wk[c2],x16,vl); a3=__riscv_vwmacc_vx_i32m4(a3,(int16_t)wk[c3],x16,vl); a4=__riscv_vwmacc_vx_i32m4(a4,(int16_t)wk[c4],x16,vl); a5=__riscv_vwmacc_vx_i32m4(a5,(int16_t)wk[c5],x16,vl); }
       else { vbool8_t m=__riscv_vlm_v_b8(cm[kw],vl); vint16m2_t x16=__riscv_vsext_vf2_i16m2_m(m,(SW==1?__riscv_vle8_v_i8m1_m(m,base,vl):__riscv_vlse8_v_i8m1_m(m,base,SW,vl)),vl); a0=__riscv_vwmacc_vx_i32m4_mu(m,a0,(int16_t)wk[c0],x16,vl); a1=__riscv_vwmacc_vx_i32m4_mu(m,a1,(int16_t)wk[c1],x16,vl); a2=__riscv_vwmacc_vx_i32m4_mu(m,a2,(int16_t)wk[c2],x16,vl); a3=__riscv_vwmacc_vx_i32m4_mu(m,a3,(int16_t)wk[c3],x16,vl); a4=__riscv_vwmacc_vx_i32m4_mu(m,a4,(int16_t)wk[c4],x16,vl); a5=__riscv_vwmacc_vx_i32m4_mu(m,a5,(int16_t)wk[c5],x16,vl); }
    }}}
    if(0<noc) __riscv_vse8_v_i8m1(output+(size_t)c0*oplane+(size_t)oh*OW+ow0,mb_x60s8_rq4(a0,mult,shift,ooff,amin,amax,vl),vl);
    if(1<noc) __riscv_vse8_v_i8m1(output+(size_t)c1*oplane+(size_t)oh*OW+ow0,mb_x60s8_rq4(a1,mult,shift,ooff,amin,amax,vl),vl);
    if(2<noc) __riscv_vse8_v_i8m1(output+(size_t)c2*oplane+(size_t)oh*OW+ow0,mb_x60s8_rq4(a2,mult,shift,ooff,amin,amax,vl),vl);
    if(3<noc) __riscv_vse8_v_i8m1(output+(size_t)c3*oplane+(size_t)oh*OW+ow0,mb_x60s8_rq4(a3,mult,shift,ooff,amin,amax,vl),vl);
    if(4<noc) __riscv_vse8_v_i8m1(output+(size_t)c4*oplane+(size_t)oh*OW+ow0,mb_x60s8_rq4(a4,mult,shift,ooff,amin,amax,vl),vl);
    if(5<noc) __riscv_vse8_v_i8m1(output+(size_t)c5*oplane+(size_t)oh*OW+ow0,mb_x60s8_rq4(a5,mult,shift,ooff,amin,amax,vl),vl);
 }}} return 1; }
#endif

static void mb_ifp_s8_rvv_ref(const int8_t *input, const int8_t *weight,
                      const int32_t *bias, int8_t *output,
                      int N, int IC, int IH, int IW, int OC,
                      int KH, int KW, int SH, int SW, int PH, int PW,
                      int input_offset, int filter_offset, int output_offset,
                      int output_multiplier, int output_shift,
                      int activation_min, int activation_max)
{
#if defined(MODELBLASTER_RVV_IHWOC_WEIGHTS)
    if (N == 1 && input_offset == 0 && filter_offset == 0) {
        const int OW_ = (IW + 2 * PW - KW) / SW + 1;
        if (mb_x60s8_flat6(input, weight, bias, output, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                           output_multiplier, output_shift, output_offset, activation_min, activation_max))
            return;
        if (IC <= 16 && OW_ >= 48 && KW <= 16 &&
            mb_x60s8_rows6(input, weight, bias, output, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                           output_multiplier, output_shift, output_offset, activation_min, activation_max))
            return;
    }
#endif
#if defined(MB_FORCE_IGEMM)
    const int use_igemm = 1;
#elif defined(MB_NO_IGEMM_1X1)
    const int use_igemm = 0;
#else
    /* Pointwise only. Stride/padding are handled correctly by the iGEMM
     * indirection buffer (OOB taps take the zero sentinel with ic-step 0), so
     * no further shape guard is needed -- but a degenerate shape that would
     * make OH/OW non-positive is sent to the direct path, which is the one
     * that has always handled it. */
    const int use_igemm = (KH == 1 && KW == 1 && SH > 0 && SW > 0 &&
                           IH > 0 && IW > 0 && IC > 0 && OC > 0);
#endif

#if !defined(MB_NO_IGEMM_1X1)
    if (use_igemm) {
        mb_conv2d_s8_igemm(input, weight, bias, output,
                           N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                           input_offset, filter_offset, output_offset,
                           output_multiplier, output_shift,
                           activation_min, activation_max);
        return;
    }
#else
    (void)use_igemm;
#endif

    mb_conv2d_s8_tiled_direct(input, weight, bias, output,
                              N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                              input_offset, filter_offset, output_offset,
                              output_multiplier, output_shift,
                              activation_min, activation_max);
}
