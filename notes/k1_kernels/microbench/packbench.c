/* packbench.c (k1_kernels): cost of interleaving 8 int8 channel rows into NHWC8 (8 bytes per pixel), 32 pixels per
 * step: (a) vsseg8e8 m1; (b) widening zip tree (u8 -> u16 -> u32 -> u64 by vwaddu + vwmaccu / shifts), one vse64 m8;
 * plus the 8 channel loads alone. ns per 256-byte step, L1-resident; result check (b) == (a). */
#define _GNU_SOURCE
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <riscv_vector.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t src[8][4096] __attribute__((aligned(64))), d1[32768] __attribute__((aligned(64))), d2[32768] __attribute__((aligned(64)));
/* a + 2^k * b with the widening ops' SEW-wide scalar: a + b + (2^k - 1) * b */
static inline vuint64m8_t zip8(vuint8m1_t c0, vuint8m1_t c1, vuint8m1_t c2, vuint8m1_t c3, vuint8m1_t c4, vuint8m1_t c5, vuint8m1_t c6, vuint8m1_t c7, size_t vl)
{
    vuint16m2_t z01 = __riscv_vwmaccu_vx_u16m2(__riscv_vwaddu_vv_u16m2(c0, c1, vl), 255, c1, vl);
    vuint16m2_t z23 = __riscv_vwmaccu_vx_u16m2(__riscv_vwaddu_vv_u16m2(c2, c3, vl), 255, c3, vl);
    vuint16m2_t z45 = __riscv_vwmaccu_vx_u16m2(__riscv_vwaddu_vv_u16m2(c4, c5, vl), 255, c5, vl);
    vuint16m2_t z67 = __riscv_vwmaccu_vx_u16m2(__riscv_vwaddu_vv_u16m2(c6, c7, vl), 255, c7, vl);
    vuint32m4_t y0 = __riscv_vwmaccu_vx_u32m4(__riscv_vwaddu_vv_u32m4(z01, z23, vl), 65535, z23, vl);
    vuint32m4_t y1 = __riscv_vwmaccu_vx_u32m4(__riscv_vwaddu_vv_u32m4(z45, z67, vl), 65535, z67, vl);
    return __riscv_vwmaccu_vx_u64m8(__riscv_vwaddu_vv_u64m8(y0, y1, vl), 0xFFFFFFFFu, y1, vl);
}
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int cpu = argc > 1 ? atoi(argv[1]) : 0;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s);
    for (int c = 0; c < 8; c++) for (int i = 0; i < 4096; i++) src[c][i] = (uint8_t)(i * 7 + c * 31);
    const long R = 20000; const size_t vl = 32; double t0;
    for (int rep = 0; rep < 2; rep++) {
    t0 = now();
    for (long r = 0; r < R; r++) for (int x = 0; x < 4096; x += 32) {
        vuint8m1_t c0 = __riscv_vle8_v_u8m1(src[0] + x, vl), c1 = __riscv_vle8_v_u8m1(src[1] + x, vl), c2 = __riscv_vle8_v_u8m1(src[2] + x, vl), c3 = __riscv_vle8_v_u8m1(src[3] + x, vl);
        vuint8m1_t c4 = __riscv_vle8_v_u8m1(src[4] + x, vl), c5 = __riscv_vle8_v_u8m1(src[5] + x, vl), c6 = __riscv_vle8_v_u8m1(src[6] + x, vl), c7 = __riscv_vle8_v_u8m1(src[7] + x, vl);
        __riscv_vsseg8e8_v_u8m1x8(d1 + (size_t)(x & 1023) * 8, __riscv_vcreate_v_u8m1x8(c0, c1, c2, c3, c4, c5, c6, c7), vl);
    }
    printf("vsseg8e8 m1 vl32        %.1f ns / 256 B\n", (now() - t0) / R / 128 * 1e9);
    t0 = now();
    for (long r = 0; r < R; r++) for (int x = 0; x < 4096; x += 32) {
        vuint8m1_t c0 = __riscv_vle8_v_u8m1(src[0] + x, vl), c1 = __riscv_vle8_v_u8m1(src[1] + x, vl), c2 = __riscv_vle8_v_u8m1(src[2] + x, vl), c3 = __riscv_vle8_v_u8m1(src[3] + x, vl);
        vuint8m1_t c4 = __riscv_vle8_v_u8m1(src[4] + x, vl), c5 = __riscv_vle8_v_u8m1(src[5] + x, vl), c6 = __riscv_vle8_v_u8m1(src[6] + x, vl), c7 = __riscv_vle8_v_u8m1(src[7] + x, vl);
        __riscv_vse64_v_u64m8((uint64_t *)(d2 + (size_t)(x & 1023) * 8), zip8(c0, c1, c2, c3, c4, c5, c6, c7, vl), vl);
    }
    printf("zip tree + vse64 m8     %.1f ns / 256 B\n", (now() - t0) / R / 128 * 1e9);
    t0 = now();
    for (long r = 0; r < R; r++) for (int x = 0; x < 4096; x += 32) {
        vuint8m1_t c0 = __riscv_vle8_v_u8m1(src[0] + x, vl), c1 = __riscv_vle8_v_u8m1(src[1] + x, vl), c2 = __riscv_vle8_v_u8m1(src[2] + x, vl), c3 = __riscv_vle8_v_u8m1(src[3] + x, vl);
        vuint8m1_t c4 = __riscv_vle8_v_u8m1(src[4] + x, vl), c5 = __riscv_vle8_v_u8m1(src[5] + x, vl), c6 = __riscv_vle8_v_u8m1(src[6] + x, vl), c7 = __riscv_vle8_v_u8m1(src[7] + x, vl);
        vuint8m1_t o = __riscv_vor_vv_u8m1(__riscv_vor_vv_u8m1(__riscv_vor_vv_u8m1(c0, c1, vl), __riscv_vor_vv_u8m1(c2, c3, vl), vl), __riscv_vor_vv_u8m1(__riscv_vor_vv_u8m1(c4, c5, vl), __riscv_vor_vv_u8m1(c6, c7, vl), vl), vl);
        __riscv_vse8_v_u8m1(d2 + (size_t)(x & 1023), o, vl);
    }
    printf("8 loads only (+or/store) %.1f ns / 256 B\n", (now() - t0) / R / 128 * 1e9);
    }
    /* check */
    memset(d1, 0, sizeof d1); memset(d2, 0, sizeof d2);
    for (int x = 0; x < 1024; x += 32) {
        vuint8m1_t c0 = __riscv_vle8_v_u8m1(src[0] + x, vl), c1 = __riscv_vle8_v_u8m1(src[1] + x, vl), c2 = __riscv_vle8_v_u8m1(src[2] + x, vl), c3 = __riscv_vle8_v_u8m1(src[3] + x, vl);
        vuint8m1_t c4 = __riscv_vle8_v_u8m1(src[4] + x, vl), c5 = __riscv_vle8_v_u8m1(src[5] + x, vl), c6 = __riscv_vle8_v_u8m1(src[6] + x, vl), c7 = __riscv_vle8_v_u8m1(src[7] + x, vl);
        __riscv_vsseg8e8_v_u8m1x8(d1 + (size_t)x * 8, __riscv_vcreate_v_u8m1x8(c0, c1, c2, c3, c4, c5, c6, c7), vl);
        __riscv_vse64_v_u64m8((uint64_t *)(d2 + (size_t)x * 8), zip8(c0, c1, c2, c3, c4, c5, c6, c7, vl), vl);
    }
    printf("zip == vsseg8: %s\n", memcmp(d1, d2, 8192) ? "NO" : "yes");
    return 0;
}
