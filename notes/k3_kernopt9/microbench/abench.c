/* abench.c (k3_kernopt9): X100 IME K-loop variants for the attention shapes, one core, operands L1-resident.
 *   abench NS [reps]      NS slabs per call (Q K: 8, P V: 62); every variant: zero accumulators, NS slabs, store
 * Variants (A = 4 x 8 int8 tiles, B = 4 x 8 int8 tiles, acc = 4 x 4 int32 = e32 m2):
 *   v1 2x4, 6 m1 loads (kern_attn.c IME_BLOCK on the X100)        8 vmadots / slab
 *   v2 2x4, A m2 + B m4 (IME_BLOCK_G)                             8
 *   v3 4x3, A 2 x m2 + B 3 x m1 (x43)                             12
 *   v4 4x3, 7 m1 loads, no vsetvli in the loop                    12
 *   v5 2x6, A m2 + B m4 + B m2 (x26)                              12
 *   v6 2x6, 8 m1 loads, no vsetvli in the loop                    12
 *   v7 3x4, A m2 + A m1 + B m4 (x34)                              12
 *   v8 3x4, 7 m1 loads                                            12
 * Output: cycles per slab and vmadot / cycle at 2.2 GHz (clock_gettime). */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
__asm__(".macro vmd vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (1<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x71<<25))\n"
        ".endm\n"
        ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
        " .set v\\n, \\n\n"
        ".endr\n");
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#define CLOB "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", \
    "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory"
#define Z12 "vsetivli zero, 16, e32, m2, ta, ma\n vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n" \
    "vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
#define S12 "vsetivli zero, 16, e32, m2, ta, ma\n vse32.v v8, (%[c])\n addi t0, %[c], 64\n vse32.v v10, (t0)\n addi t0, %[c], 128\n vse32.v v12, (t0)\n" \
    "addi t0, %[c], 192\n vse32.v v14, (t0)\n addi t0, %[c], 256\n vse32.v v16, (t0)\n addi t0, %[c], 320\n vse32.v v18, (t0)\n" \
    "addi t0, %[c], 384\n vse32.v v20, (t0)\n addi t0, %[c], 448\n vse32.v v22, (t0)\n addi t0, %[c], 512\n vse32.v v24, (t0)\n" \
    "addi t0, %[c], 576\n vse32.v v26, (t0)\n addi t0, %[c], 640\n vse32.v v28, (t0)\n addi t0, %[c], 704\n vse32.v v30, (t0)\n"
#define S8 "vsetivli zero, 16, e32, m2, ta, ma\n vse32.v v8, (%[c])\n addi t0, %[c], 64\n vse32.v v10, (t0)\n addi t0, %[c], 128\n vse32.v v12, (t0)\n" \
    "addi t0, %[c], 192\n vse32.v v14, (t0)\n addi t0, %[c], 256\n vse32.v v16, (t0)\n addi t0, %[c], 320\n vse32.v v18, (t0)\n" \
    "addi t0, %[c], 384\n vse32.v v20, (t0)\n addi t0, %[c], 448\n vse32.v v22, (t0)\n"
#define IO : [a] "+r"(a), [b] "+r"(b), [n] "+r"(n) : [c] "r"(c) : CLOB
/* a: A tiles of a slab contiguous (4 tiles = 128 B per slab), b: B tiles of a slab contiguous (8 tiles = 256 B) */
static void kv1(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t1, 32\n vsetvli zero, t1, e8, m1, ta, ma\n"
        "1:\n vle8.v v2, (%[a])\n addi t0, %[a], 32\n vle8.v v3, (t0)\n vle8.v v4, (%[b])\n addi t0, %[b], 32\n vle8.v v5, (t0)\n"
        "vmd v8, v2, v4\n vmd v10, v3, v4\n vmd v12, v2, v5\n vmd v14, v3, v5\n"
        "addi t0, %[b], 64\n vle8.v v6, (t0)\n addi t0, %[b], 96\n vle8.v v7, (t0)\n"
        "vmd v16, v2, v6\n vmd v18, v3, v6\n vmd v20, v2, v7\n vmd v22, v3, v7\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S8 IO);
}
static void kv2(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t1, 64\n li t2, 128\n li t3, 32\n"
        "1:\n vsetvli zero, t1, e8, m2, ta, ma\n vle8.v v2, (%[a])\n vsetvli zero, t2, e8, m4, ta, ma\n vle8.v v4, (%[b])\n"
        "vsetvli zero, t3, e8, m1, ta, ma\n"
        "vmd v8, v2, v4\n vmd v10, v3, v4\n vmd v12, v2, v5\n vmd v14, v3, v5\n"
        "vmd v16, v2, v6\n vmd v18, v3, v6\n vmd v20, v2, v7\n vmd v22, v3, v7\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S8 IO);
}
static void kv3(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t1, 64\n li t2, 32\n"
        "1:\n vsetvli zero, t1, e8, m2, ta, ma\n vle8.v v2, (%[a])\n addi t0, %[a], 64\n vle8.v v4, (t0)\n"
        "vsetvli zero, t2, e8, m1, ta, ma\n vle8.v v1, (%[b])\n addi t0, %[b], 32\n vle8.v v6, (t0)\n addi t0, %[b], 64\n vle8.v v7, (t0)\n"
        "vmd v8, v2, v1\n vmd v10, v2, v6\n vmd v12, v2, v7\n vmd v14, v3, v1\n vmd v16, v3, v6\n vmd v18, v3, v7\n"
        "vmd v20, v4, v1\n vmd v22, v4, v6\n vmd v24, v4, v7\n vmd v26, v5, v1\n vmd v28, v5, v6\n vmd v30, v5, v7\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S12 IO);
}
static void kv4(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t2, 32\n vsetvli zero, t2, e8, m1, ta, ma\n"
        "1:\n vle8.v v2, (%[a])\n addi t0, %[a], 32\n vle8.v v3, (t0)\n vle8.v v1, (%[b])\n addi t0, %[b], 32\n vle8.v v6, (t0)\n"
        "addi t0, %[b], 64\n vle8.v v7, (t0)\n"
        "vmd v8, v2, v1\n vmd v10, v2, v6\n vmd v12, v2, v7\n vmd v14, v3, v1\n vmd v16, v3, v6\n vmd v18, v3, v7\n"
        "addi t0, %[a], 64\n vle8.v v4, (t0)\n addi t0, %[a], 96\n vle8.v v5, (t0)\n"
        "vmd v20, v4, v1\n vmd v22, v4, v6\n vmd v24, v4, v7\n vmd v26, v5, v1\n vmd v28, v5, v6\n vmd v30, v5, v7\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S12 IO);
}
static void kv5(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t1, 64\n li t2, 32\n li t3, 128\n"
        "1:\n vsetvli zero, t3, e8, m4, ta, ma\n vle8.v v4, (%[b])\n vsetvli zero, t1, e8, m2, ta, ma\n vle8.v v2, (%[a])\n"
        "addi t0, %[b], 128\n vle8.v v0, (t0)\n vsetvli zero, t2, e8, m1, ta, ma\n"
        "vmd v8, v2, v4\n vmd v10, v3, v4\n vmd v12, v2, v5\n vmd v14, v3, v5\n"
        "vmd v16, v2, v6\n vmd v18, v3, v6\n vmd v20, v2, v7\n vmd v22, v3, v7\n"
        "vmd v24, v2, v0\n vmd v26, v3, v0\n vmd v28, v2, v1\n vmd v30, v3, v1\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S12 IO);
}
static void kv6(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t2, 32\n vsetvli zero, t2, e8, m1, ta, ma\n"
        "1:\n vle8.v v2, (%[a])\n addi t0, %[a], 32\n vle8.v v3, (t0)\n vle8.v v4, (%[b])\n addi t0, %[b], 32\n vle8.v v5, (t0)\n"
        "vmd v8, v2, v4\n vmd v10, v3, v4\n vmd v12, v2, v5\n vmd v14, v3, v5\n"
        "addi t0, %[b], 64\n vle8.v v6, (t0)\n addi t0, %[b], 96\n vle8.v v7, (t0)\n"
        "vmd v16, v2, v6\n vmd v18, v3, v6\n vmd v20, v2, v7\n vmd v22, v3, v7\n"
        "addi t0, %[b], 128\n vle8.v v0, (t0)\n addi t0, %[b], 160\n vle8.v v1, (t0)\n"
        "vmd v24, v2, v0\n vmd v26, v3, v0\n vmd v28, v2, v1\n vmd v30, v3, v1\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S12 IO);
}
static void kv7(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t1, 64\n li t2, 32\n li t3, 128\n"
        "1:\n vsetvli zero, t3, e8, m4, ta, ma\n vle8.v v4, (%[b])\n vsetvli zero, t1, e8, m2, ta, ma\n vle8.v v2, (%[a])\n"
        "addi t0, %[a], 64\n vsetvli zero, t2, e8, m1, ta, ma\n vle8.v v1, (t0)\n"
        "vmd v8, v2, v4\n vmd v10, v3, v4\n vmd v12, v1, v4\n vmd v14, v2, v5\n vmd v16, v3, v5\n vmd v18, v1, v5\n"
        "vmd v20, v2, v6\n vmd v22, v3, v6\n vmd v24, v1, v6\n vmd v26, v2, v7\n vmd v28, v3, v7\n vmd v30, v1, v7\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S12 IO);
}
static void kv8(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t2, 32\n vsetvli zero, t2, e8, m1, ta, ma\n"
        "1:\n vle8.v v2, (%[a])\n addi t0, %[a], 32\n vle8.v v3, (t0)\n addi t0, %[a], 64\n vle8.v v1, (t0)\n vle8.v v4, (%[b])\n"
        "vmd v8, v2, v4\n vmd v10, v3, v4\n vmd v12, v1, v4\n"
        "addi t0, %[b], 32\n vle8.v v5, (t0)\n"
        "vmd v14, v2, v5\n vmd v16, v3, v5\n vmd v18, v1, v5\n"
        "addi t0, %[b], 64\n vle8.v v6, (t0)\n"
        "vmd v20, v2, v6\n vmd v22, v3, v6\n vmd v24, v1, v6\n"
        "addi t0, %[b], 96\n vle8.v v7, (t0)\n"
        "vmd v26, v2, v7\n vmd v28, v3, v7\n vmd v30, v1, v7\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S12 IO);
}
/* v9: 4x3, A one m4 load (hi0 hi1 lo0 lo1 interleaved, 128 B), B one m4 load (3 tiles contiguous + 32 B unused), 2 loads */
static void kv9(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t1, 128\n li t2, 32\n"
        "1:\n vsetvli zero, t1, e8, m4, ta, ma\n vle8.v v4, (%[a])\n vle8.v v0, (%[b])\n vsetvli zero, t2, e8, m1, ta, ma\n"
        "vmd v8, v4, v0\n vmd v10, v4, v1\n vmd v12, v4, v2\n vmd v14, v5, v0\n vmd v16, v5, v1\n vmd v18, v5, v2\n"
        "vmd v20, v6, v0\n vmd v22, v6, v1\n vmd v24, v6, v2\n vmd v26, v7, v0\n vmd v28, v7, v1\n vmd v30, v7, v2\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S12 IO);
}
/* v10: 4x3, A m4, B m2 + m1 (3 loads) */
static void kv10(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t1, 128\n li t2, 32\n li t3, 64\n"
        "1:\n vsetvli zero, t1, e8, m4, ta, ma\n vle8.v v4, (%[a])\n vsetvli zero, t3, e8, m2, ta, ma\n vle8.v v0, (%[b])\n"
        "addi t0, %[b], 64\n vsetvli zero, t2, e8, m1, ta, ma\n vle8.v v2, (t0)\n"
        "vmd v8, v4, v0\n vmd v10, v4, v1\n vmd v12, v4, v2\n vmd v14, v5, v0\n vmd v16, v5, v1\n vmd v18, v5, v2\n"
        "vmd v20, v6, v0\n vmd v22, v6, v1\n vmd v24, v6, v2\n vmd v26, v7, v0\n vmd v28, v7, v1\n vmd v30, v7, v2\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S12 IO);
}
/* v11: 4x3, A m4, B 3 x m1 */
static void kv11(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t1, 128\n li t2, 32\n"
        "1:\n vsetvli zero, t1, e8, m4, ta, ma\n vle8.v v4, (%[a])\n vsetvli zero, t2, e8, m1, ta, ma\n"
        "vle8.v v0, (%[b])\n addi t0, %[b], 32\n vle8.v v1, (t0)\n addi t0, %[b], 64\n vle8.v v2, (t0)\n"
        "vmd v8, v4, v0\n vmd v10, v4, v1\n vmd v12, v4, v2\n vmd v14, v5, v0\n vmd v16, v5, v1\n vmd v18, v5, v2\n"
        "vmd v20, v6, v0\n vmd v22, v6, v1\n vmd v24, v6, v2\n vmd v26, v7, v0\n vmd v28, v7, v1\n vmd v30, v7, v2\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S12 IO);
}
/* v12: 2x6 with B one m8 load (8 tiles, 6 used: v0..v7 would clash with A) -> A m2 in v2? no: B m4 (v4-v7) + B m2 (v0 v1) + A m2 (v2 v3) = v5; here B m4 + A m2 + B tiles 4-5 by two m1 */
static void kv12(const int8_t *a, const int8_t *b, long n, int32_t *c)
{
    __asm__ volatile(Z12 "li t1, 64\n li t2, 32\n li t3, 128\n"
        "1:\n vsetvli zero, t3, e8, m4, ta, ma\n vle8.v v4, (%[b])\n vsetvli zero, t2, e8, m1, ta, ma\n vle8.v v2, (%[a])\n"
        "addi t0, %[a], 32\n vle8.v v3, (t0)\n addi t0, %[b], 128\n vle8.v v0, (t0)\n addi t0, %[b], 160\n vle8.v v1, (t0)\n"
        "vmd v8, v2, v4\n vmd v10, v3, v4\n vmd v12, v2, v5\n vmd v14, v3, v5\n"
        "vmd v16, v2, v6\n vmd v18, v3, v6\n vmd v20, v2, v7\n vmd v22, v3, v7\n"
        "vmd v24, v2, v0\n vmd v26, v3, v0\n vmd v28, v2, v1\n vmd v30, v3, v1\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 256\n addi %[n], %[n], -1\n bnez %[n], 1b\n" S12 IO);
}
typedef void (*kf)(const int8_t *, const int8_t *, long, int32_t *);
int main(int argc, char **argv)
{
    const int ns = argc > 1 ? atoi(argv[1]) : 8;
    const long reps = argc > 2 ? atol(argv[2]) : 200000;
    int8_t *A = aligned_alloc(64, 128 * (size_t)ns), *B = aligned_alloc(64, 256 * (size_t)ns);
    int32_t *C = aligned_alloc(64, 4096);
    for (int i = 0; i < 128 * ns; i++) A[i] = (int8_t)(i * 7);
    for (int i = 0; i < 256 * ns; i++) B[i] = (int8_t)(i * 13);
    kf f[13] = {0, kv1, kv2, kv3, kv4, kv5, kv6, kv7, kv8, kv9, kv10, kv11, kv12};
    const int nv[13] = {0, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12};
    for (int k = 1; k <= 12; k++) {
        for (int w = 0; w < 1000; w++) f[k](A, B, ns, C);
        double t0 = now();
        for (long r = 0; r < reps; r++) f[k](A, B, ns, C);
        double cyc = (now() - t0) * 2.2e9 / reps;
        printf("AB ns %d v%d cycles_per_call %.1f per_slab %.2f vmadot_per_cycle %.3f\n", ns, k, cyc, cyc / ns, nv[k] * ns / cyc);
    }
    return 0;
}
