/* imebench2.c (k1_kernels): K1 IME inner-loop costs, cluster 0.
 *  1. vmadot1 / vmadot2 with an ODD vs1 (pair v3|v4): row-slide semantics, or not.
 *  2. one K slab of an 8-pixel x 16-channel tile (8 vmadot) with its operands loaded by
 *     (a) 6 x vle8.v m1, (b) 6 x vl1re8.v, (c) vl2re8 (A pair) + vl4re8 (B), (d) vle8 e8m2 + vle8 e8m4,
 *     L1-resident operands, unrolled 8 slabs per trip; ns per vmadot and GMAC/s.
 *  3. sliding 3x3 stride-1 step (one (kh, 8-channel group)): A pairs for 8 output pixels (pixels 0-7, 4-11 as two
 *     vl2re8), B for kw = 0, 1, 2 (3 x vl4re8, 16 channels), 24 vmadot (vmadot, vmadot1, vmadot2).
 *  4. the same with 16 output pixels x 8 channels (4 A pairs, 3 x vl2re8 B, 24 vmadot). */
#define _GNU_SOURCE
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <signal.h>
#include <sys/wait.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#define W(f3, f7, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n"
static int8_t A8[64] __attribute__((aligned(64))), B8[32] __attribute__((aligned(64)));
static int32_t C0[16] __attribute__((aligned(64))), C1[16] __attribute__((aligned(64)));
#define PRE3 "vsetvli t0, zero, e8, m1, ta, ma\n vle8.v v3, (%[a])\n addi t1, %[a], 32\n vle8.v v4, (t1)\n vle8.v v6, (%[b])\n" \
             "vle8.v v8, (%[ci])\n addi t1, %[ci], 32\n vle8.v v9, (t1)\n"
#define POST "vse8.v v8, (%[co])\n addi t1, %[co], 32\n vse8.v v9, (t1)\n"
#define RUN3(INS) __asm__ volatile(PRE3 INS POST : : [a] "r"(A8), [b] "r"(B8), [ci] "r"(C0), [co] "r"(C1) : "t0", "t1", "memory", "v3", "v4", "v6", "v8", "v9")
static void odd(int s) { if (s == 1) RUN3(W(3, 0x73, 8, 3, 6)); else RUN3(W(7, 0x73, 8, 3, 6)); }
static int8_t L[1 << 16] __attribute__((aligned(64)));
#define CLOB "memory", "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"
#define MA8 W(3,0x71,8,0,2) W(3,0x71,10,0,3) W(3,0x71,12,0,4) W(3,0x71,14,0,5) W(3,0x71,16,1,2) W(3,0x71,18,1,3) W(3,0x71,20,1,4) W(3,0x71,22,1,5)
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int cpu = argc > 1 ? atoi(argv[1]) : 0;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s);
    printf("== imebench2 cpu %d\n", cpu);
    for (int sl = 1; sl <= 1; sl++) {   /* vmadot2 with odd vs1: not probed again (2026-11-30 run hung after it) */
        uint64_t r = 88172645463325252ull; int bad = 0;
        for (int t = 0; t < 200; t++) {
            for (int j = 0; j < 64; j++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; A8[j] = (int8_t)r; }
            for (int j = 0; j < 32; j++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; B8[j] = (int8_t)r; }
            for (int j = 0; j < 16; j++) C0[j] = j * 1000 - 7000;
            odd(sl);
            for (int c = 0; c < 16; c++) { int i = c / 4, j = c % 4; int32_t want = C0[c]; for (int q = 0; q < 8; q++) want += A8[(i + sl) * 8 + q] * B8[j * 8 + q]; if (C1[c] != want) bad++; }
        }
        printf("ODD_VS1 vmadot%d (pair v3|v4): mismatches vs row-slide model %d / 3200\n", sl, bad);
    }
    memset(L, 1, sizeof L);
    const long RR = 1 << 16;
    double t0, t;
#define CHILD_BEGIN { pid_t _p = fork(); if (_p == 0) { alarm(20);
#define CHILD_END _exit(0); } int _st; waitpid(_p, &_st, 0); if (!WIFEXITED(_st)) printf("CHILD killed by signal %d\n", WTERMSIG(_st)); }
    /* (a) vle8 m1 x6 per slab */
    CHILD_BEGIN
    t0 = now();
    for (long q = 0; q < RR; q++) __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n mv t1, %[p]\n li t2, 8\n"
        "1: vle8.v v0, (t1)\n addi t3, t1, 32\n vle8.v v1, (t3)\n addi t3, t1, 64\n vle8.v v2, (t3)\n addi t3, t1, 96\n vle8.v v3, (t3)\n addi t3, t1, 128\n vle8.v v4, (t3)\n addi t3, t1, 160\n vle8.v v5, (t3)\n"
        MA8 "addi t1, t1, 192\n addi t2, t2, -1\n bnez t2, 1b\n" :: [p] "r"(L) : "t0", "t1", "t2", "t3", CLOB);
    t = (now() - t0) / RR / 64 * 1e9; printf("SLAB (a) 6x vle8 m1      %.3f ns/vmadot %6.1f GMAC/s\n", t, 128 / t);
    CHILD_END
    /* (b) vl1re8 x6 */
    CHILD_BEGIN
    t0 = now();
    for (long q = 0; q < RR; q++) __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n mv t1, %[p]\n li t2, 8\n"
        "1: vl1re8.v v0, (t1)\n addi t3, t1, 32\n vl1re8.v v1, (t3)\n addi t3, t1, 64\n vl1re8.v v2, (t3)\n addi t3, t1, 96\n vl1re8.v v3, (t3)\n addi t3, t1, 128\n vl1re8.v v4, (t3)\n addi t3, t1, 160\n vl1re8.v v5, (t3)\n"
        MA8 "addi t1, t1, 192\n addi t2, t2, -1\n bnez t2, 1b\n" :: [p] "r"(L) : "t0", "t1", "t2", "t3", CLOB);
    t = (now() - t0) / RR / 64 * 1e9; printf("SLAB (b) 6x vl1re8       %.3f ns/vmadot %6.1f GMAC/s\n", t, 128 / t);
    CHILD_END
    /* (c) vl2re8 + vl4re8 */
    CHILD_BEGIN
    t0 = now();
    for (long q = 0; q < RR; q++) __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n mv t1, %[p]\n li t2, 8\n"
        "1: vl2re8.v v0, (t1)\n addi t3, t1, 64\n vl4re8.v v4, (t3)\n"
        W(3,0x71,8,0,4) W(3,0x71,10,0,5) W(3,0x71,12,0,6) W(3,0x71,14,0,7) W(3,0x71,16,1,4) W(3,0x71,18,1,5) W(3,0x71,20,1,6) W(3,0x71,22,1,7)
        "addi t1, t1, 192\n addi t2, t2, -1\n bnez t2, 1b\n" :: [p] "r"(L) : "t0", "t1", "t2", "t3", CLOB);
    t = (now() - t0) / RR / 64 * 1e9; printf("SLAB (c) vl2re8+vl4re8   %.3f ns/vmadot %6.1f GMAC/s\n", t, 128 / t);
    CHILD_END
    /* (c2) same, double-buffered: next slab's loads into v24..v29 before this slab's vmadots */
    CHILD_BEGIN
    t0 = now();
    for (long q = 0; q < RR; q++) __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n mv t1, %[p]\n li t2, 4\n vl2re8.v v0, (t1)\n addi t3, t1, 64\n vl4re8.v v4, (t3)\n addi t1, t1, 192\n"
        "1: vl2re8.v v24, (t1)\n addi t3, t1, 64\n vl4re8.v v28, (t3)\n"
        W(3,0x71,8,0,4) W(3,0x71,10,0,5) W(3,0x71,12,0,6) W(3,0x71,14,0,7) W(3,0x71,16,1,4) W(3,0x71,18,1,5) W(3,0x71,20,1,6) W(3,0x71,22,1,7)
        "addi t1, t1, 192\n vl2re8.v v0, (t1)\n addi t3, t1, 64\n vl4re8.v v4, (t3)\n"
        W(3,0x71,8,24,28) W(3,0x71,10,24,29) W(3,0x71,12,24,30) W(3,0x71,14,24,31) W(3,0x71,16,25,28) W(3,0x71,18,25,29) W(3,0x71,20,25,30) W(3,0x71,22,25,31)
        "addi t1, t1, 192\n addi t2, t2, -1\n bnez t2, 1b\n" :: [p] "r"(L) : "t0", "t1", "t2", "t3", CLOB);
    t = (now() - t0) / RR / 64 * 1e9; printf("SLAB (c2) dbuf vl2+vl4   %.3f ns/vmadot %6.1f GMAC/s\n", t, 128 / t);
    CHILD_END
    /* (d) vle8 e8m2 + e8m4 */
    CHILD_BEGIN
    t0 = now();
    for (long q = 0; q < RR; q++) __asm__ volatile("li t4, 64\n li t5, 128\n mv t1, %[p]\n li t2, 8\n"
        "1: vsetvli zero, t4, e8, m2, ta, ma\n vle8.v v0, (t1)\n addi t3, t1, 64\n vsetvli zero, t5, e8, m4, ta, ma\n vle8.v v4, (t3)\n vsetvli t0, zero, e8, m1, ta, ma\n"
        W(3,0x71,8,0,4) W(3,0x71,10,0,5) W(3,0x71,12,0,6) W(3,0x71,14,0,7) W(3,0x71,16,1,4) W(3,0x71,18,1,5) W(3,0x71,20,1,6) W(3,0x71,22,1,7)
        "addi t1, t1, 192\n addi t2, t2, -1\n bnez t2, 1b\n" :: [p] "r"(L) : "t0", "t1", "t2", "t3", "t4", "t5", CLOB);
    t = (now() - t0) / RR / 64 * 1e9; printf("SLAB (d) vle8 m2+m4      %.3f ns/vmadot %6.1f GMAC/s\n", t, 128 / t);
    CHILD_END
    /* 3: sliding 3x3, 8 px x 16 ch: A pairs v0|v1 (px 0-7) and v2|v3 (px 4-11); B v4-7 (kw0), v12... use v24-v27 (kw1), v28-31 (kw2) */
    CHILD_BEGIN
    t0 = now();
    for (long q = 0; q < RR; q++) __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n mv t1, %[p]\n li t2, 4\n"
        "1: vl2re8.v v0, (t1)\n addi t3, t1, 32\n vl2re8.v v2, (t3)\n addi t3, t1, 128\n vl4re8.v v4, (t3)\n addi t3, t1, 256\n vl4re8.v v24, (t3)\n addi t3, t1, 384\n vl4re8.v v28, (t3)\n"
        W(3,0x71,8,0,4) W(3,0x71,10,0,5) W(3,0x71,12,0,6) W(3,0x71,14,0,7) W(3,0x71,16,2,4) W(3,0x71,18,2,5) W(3,0x71,20,2,6) W(3,0x71,22,2,7)
        W(3,0x73,8,0,24) W(3,0x73,10,0,25) W(3,0x73,12,0,26) W(3,0x73,14,0,27) W(3,0x73,16,2,24) W(3,0x73,18,2,25) W(3,0x73,20,2,26) W(3,0x73,22,2,27)
        W(7,0x73,8,0,28) W(7,0x73,10,0,29) W(7,0x73,12,0,30) W(7,0x73,14,0,31) W(7,0x73,16,2,28) W(7,0x73,18,2,29) W(7,0x73,20,2,30) W(7,0x73,22,2,31)
        "addi t1, t1, 512\n addi t2, t2, -1\n bnez t2, 1b\n" :: [p] "r"(L) : "t0", "t1", "t2", "t3", CLOB);
    t = (now() - t0) / RR / 96 * 1e9; printf("SLIDE 8px x16ch          %.3f ns/vmadot %6.1f GMAC/s\n", t, 128 / t);
    CHILD_END
    /* 4: sliding 3x3, 16 px x 8 ch: A pairs v0|v1 v2|v3 v4|v5 v6|v7 (px 0-7, 4-11, 8-15, 12-19), B v24|v25 kw0, v26|v27 kw1, v28|v29 kw2;
       acc v8..v23 = 8 pairs: (a pair p, b reg q) -> v8 + 2*(2p + q) */
#define T16(F3, F7, B0) W(F3,F7,8,0,B0) W(F3,F7,10,0,B0+1) W(F3,F7,12,2,B0) W(F3,F7,14,2,B0+1) W(F3,F7,16,4,B0) W(F3,F7,18,4,B0+1) W(F3,F7,20,6,B0) W(F3,F7,22,6,B0+1)
    CHILD_BEGIN
    t0 = now();
    for (long q = 0; q < RR; q++) __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n mv t1, %[p]\n li t2, 4\n"
        "1: vl2re8.v v0, (t1)\n addi t3, t1, 32\n vl2re8.v v2, (t3)\n addi t3, t1, 64\n vl2re8.v v4, (t3)\n addi t3, t1, 96\n vl2re8.v v6, (t3)\n"
        "addi t3, t1, 256\n vl2re8.v v24, (t3)\n addi t3, t1, 320\n vl2re8.v v26, (t3)\n addi t3, t1, 384\n vl2re8.v v28, (t3)\n"
        T16(3, 0x71, 24) T16(3, 0x73, 26) T16(7, 0x73, 28)
        "addi t1, t1, 512\n addi t2, t2, -1\n bnez t2, 1b\n" :: [p] "r"(L) : "t0", "t1", "t2", "t3", CLOB);
    t = (now() - t0) / RR / 96 * 1e9; printf("SLIDE 16px x8ch          %.3f ns/vmadot %6.1f GMAC/s\n", t, 128 / t);
    CHILD_END
    return 0;
}
