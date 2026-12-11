/* epib: A100 / X100 cost of the dc 16 epilogue's output stores (k3_m5). Per "m-tile" 4 n-tiles x 8 rows x 16 B chunks
 * (512 B) go from a binary16 vector result to 8 output rows at stride LD bytes.
 *   T1 vector store to a stack buffer, then scalar 64-bit copies (the current dc_epi)
 *   T2 scalar copies from a buffer that no vector store wrote
 *   T3 indexed store (vsuxei64, e64 elements, precomputed byte offsets) straight from the register group
 *   T4 strided segment store (vssseg2e64) after a de-interleave (vnsrl): lo / hi halves
 *   T5 vector store to the stack buffer, then whole-chunk vector reloads + unit-stride stores (vle64/vse64 vl 2) per chunk
 * Destination sweep: small (L1) and large (streaming) buffers. Output: ns per m-tile and per element (256 binary16). */
#define _GNU_SOURCE
#include <riscv_vector.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "mb_placement.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
int main(int argc, char **argv)
{
    int cpu = atoi(argv[1]); size_t big = (size_t)atoi(argv[2]) << 10; int LD = atoi(argv[3]);   /* bytes per output row */
    if (mb_place_current_thread(cpu)) { printf("place failed\n"); return 1; }
    uint8_t *dst = aligned_alloc(64, big + 65536); memset(dst, 0, big + 65536);
    _Float16 src[256] __attribute__((aligned(64)));
    for (int i = 0; i < 256; i++) src[i] = (_Float16)(i * 0.25f);
    uint8_t hb[512] __attribute__((aligned(64))), hb2[512] __attribute__((aligned(64)));
    memcpy(hb2, src, 512);
    int64_t idx[64];
    for (int nt = 0; nt < 4; nt++) for (int r = 0; r < 8; r++) for (int h = 0; h < 2; h++) idx[(nt * 8 + r) * 2 + h] = (int64_t)r * LD + nt * 16 + h * 8;
    const size_t mt_span = (size_t)8 * LD;
    const long N = (long)(big / mt_span); 
    const int reps = 20;
    size_t vl16 = __riscv_vsetvl_e16m4(256);
    vfloat16m4_t v = __riscv_vle16_v_f16m4(src, vl16);
    double t[6] = {0};
    for (int T = 1; T <= 5; T++) {
        double best = 1e30;
        for (int rep = 0; rep < reps; rep++) {
            double t0 = now();
            for (long m = 0; m < N; m++) {
                uint8_t *o = dst + m * mt_span;
                if (T == 1 || T == 2) {
                    const uint8_t *s = T == 1 ? hb : hb2;
                    if (T == 1) __riscv_vse16_v_f16m4((_Float16 *)hb, v, vl16);
                    for (int r = 0; r < 8; r++) for (int nt = 0; nt < 4; nt++) {
                        const uint64_t *sp = (const uint64_t *)(s + (nt * 8 + r) * 16);
                        uint64_t *dp = (uint64_t *)(o + (size_t)r * LD + nt * 16);
                        dp[0] = sp[0]; dp[1] = sp[1];
                    }
                    if (T == 2) __asm__ volatile("" ::: "memory");
                } else if (T == 3) {
                    size_t vl = __riscv_vsetvl_e64m4(64);
                    vuint64m4_t ix = __riscv_vle64_v_u64m4((const uint64_t *)idx, vl);
                    __riscv_vsuxei64_v_u64m4((uint64_t *)o, ix, __riscv_vreinterpret_v_u16m4_u64m4(__riscv_vreinterpret_v_f16m4_u16m4(v)), vl);
                } else if (T == 4) {
                    size_t vl = __riscv_vsetvl_e64m2(32);
                    vuint64m4_t w = __riscv_vreinterpret_v_u16m4_u64m4(__riscv_vreinterpret_v_f16m4_u16m4(v));
                    /* de-interleave e64 pairs: lo = even elements, hi = odd elements (via e128-like narrowing shift on e64 view as u128? use vcompress) */
                    vbool16_t ev = __riscv_vmseq_vx_u64m4_b16(__riscv_vand_vx_u64m4(__riscv_vid_v_u64m4(64), 1, 64), 0, 64);
                    vuint64m4_t lo4 = __riscv_vcompress_vm_u64m4(w, ev, 64), hi4 = __riscv_vcompress_vm_u64m4(w, __riscv_vmnot_m_b16(ev, 64), 64);
                    vuint64m2_t lo = __riscv_vlmul_trunc_v_u64m4_u64m2(lo4), hi = __riscv_vlmul_trunc_v_u64m4_u64m2(hi4);
                    /* element k = (nt, r): address r * LD + nt * 16: two strided segment stores per n-tile pair... use per-nt */
                    for (int nt = 0; nt < 4; nt++) {
                        size_t v8 = __riscv_vsetvl_e64m1(8);
                        vuint64m1x2_t tup = __riscv_vcreate_v_u64m1x2(__riscv_vget_v_u64m2_u64m1(__riscv_vslidedown_vx_u64m2(lo, nt * 8, vl), 0),
                                                                     __riscv_vget_v_u64m2_u64m1(__riscv_vslidedown_vx_u64m2(hi, nt * 8, vl), 0));
                        __riscv_vssseg2e64_v_u64m1x2((uint64_t *)(o + nt * 16), LD, tup, v8);
                    }
                } else {
                    __riscv_vse16_v_f16m4((_Float16 *)hb, v, vl16);
                    size_t v2 = __riscv_vsetvl_e64m1(2);
                    for (int r = 0; r < 8; r++) for (int nt = 0; nt < 4; nt++)
                        __riscv_vse64_v_u64m1((uint64_t *)(o + (size_t)r * LD + nt * 16), __riscv_vle64_v_u64m1((const uint64_t *)(hb + (nt * 8 + r) * 16), v2), v2);
                }
            }
            double dt = now() - t0;
            if (dt < best) best = dt;
        }
        t[T] = best / N;
        /* check */
        int bad = 0;
        for (int r = 0; r < 8; r++) for (int nt = 0; nt < 4; nt++) bad += memcmp(dst + (size_t)r * LD + nt * 16, (uint8_t *)src + (nt * 8 + r) * 16, 16) != 0;
        printf("EPIB cpu %d dstKB %zu LD %d T%d ns_per_mtile %.1f ns_per_elem %.3f bad %d\n", cpu, big >> 10, LD, T, t[T], t[T] / 256, bad);
        memset(dst, 0, big);
    }
    return 0;
}
