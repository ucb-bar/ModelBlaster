/* rvvmac.c (k1_kernels): X60 RVV MAC throughput, ns per instruction (vl = 32 lanes unless noted), 6 independent
 * accumulators, operands in registers, then the conv tap loop shape (1 input vector load + 6 MACs with 6 scalar
 * weight loads). Asm only (nothing for the compiler to fold). */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int16_t X[4096] __attribute__((aligned(64))); static int8_t Wt[4096];
#define R6(I) I(v8) I(v12) I(v16) I(v20) I(v24) I(v28)
#define CL "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"
#define BENCH(NAME, SETUP, BODY) do { const long R = 1 << 20; double t0 = now(); \
    __asm__ volatile(SETUP "li t2, %[r]\n 1:\n" BODY BODY "addi t2, t2, -1\n bnez t2, 1b\n" :: [r] "i"(R / 2), [x] "r"(X), [w] "r"(Wt) : "t0","t1","t2","t3","t4","t5","t6","a6","a7","memory", CL); \
    double t = now() - t0; long n = (R / 2) * 2 * 6; printf("%-34s %.3f ns/insn\n", NAME, t / n * 1e9); } while (0)
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int cpu = argc > 1 ? atoi(argv[1]) : 0;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s);
    printf("== rvvmac cpu %d\n", cpu);
    for (int rep = 0; rep < 2; rep++) {
#define WM(v) "vwmacc.vx " #v ", t3, v4\n"
    BENCH("vwmacc.vx e16m2->e32m4 vl32", "li t3, 3\n li t0, 32\n vsetvli zero, t0, e16, m2, ta, ma\n vmv.v.i v4, 1\n", R6(WM));
#define FWM(v) "vfwmacc.vf " #v ", fa0, v4\n"
    BENCH("vfwmacc.vf f16m2->f32m4 vl32", "li t0, 32\n vsetvli zero, t0, e16, m2, ta, ma\n vmv.v.i v4, 1\n fmv.h.x fa0, zero\n", R6(FWM));
#define FM(v) "vfmacc.vf " #v ", fa0, v4\n"
    BENCH("vfmacc.vf f32m4 vl32", "li t0, 32\n vsetvli zero, t0, e32, m4, ta, ma\n vmv.v.i v4, 1\n fmv.w.x fa0, zero\n", R6(FM));
#define WM8(v) "vwmacc.vx " #v ", t3, v4\n"
    BENCH("vwmacc.vx e8m1->e16m2 vl32", "li t3, 3\n li t0, 32\n vsetvli zero, t0, e8, m1, ta, ma\n vmv.v.i v4, 1\n", R6(WM8));
#define M32(v) "vmacc.vx " #v ", t3, v4\n"
    BENCH("vmacc.vx e32m4 vl32", "li t3, 3\n li t0, 32\n vsetvli zero, t0, e32, m4, ta, ma\n vmv.v.i v4, 1\n", R6(M32));
    BENCH("vwmacc.vx e16m4->e32m8 vl64 (6 acc in 3 groups)", "li t3, 3\n li t0, 64\n vsetvli zero, t0, e16, m4, ta, ma\n vmv.v.i v4, 1\n",
          "vwmacc.vx v8, t3, v4\n vwmacc.vx v16, t3, v4\n vwmacc.vx v24, t3, v4\n vwmacc.vx v8, t3, v4\n vwmacc.vx v16, t3, v4\n vwmacc.vx v24, t3, v4\n");
    BENCH("vwmacc.vx e16m1->e32m2 vl16", "li t3, 3\n li t0, 16\n vsetvli zero, t0, e16, m1, ta, ma\n vmv.v.i v4, 1\n", R6(WM));
    /* tap loop: vle16 x (32 lanes) + 6 x (lb w; vwmacc.vx) */
#define TAPI(v, off) "lb t3, " #off "(%[w])\n vwmacc.vx " #v ", t3, v4\n"
    BENCH("tap loop int: vle16 + 6x(lb+vwmacc)", "li t0, 32\n vsetvli zero, t0, e16, m2, ta, ma\n",
          "vle16.v v4, (%[x])\n" TAPI(v8,0) TAPI(v12,1) TAPI(v16,2) TAPI(v20,3) TAPI(v24,4) TAPI(v28,5));
#define TAPF(v, off) "flh fa0, " #off "(%[w])\n vfwmacc.vf " #v ", fa0, v4\n"
    BENCH("tap loop fp16: vle16 + 6x(flh+vfwmacc)", "li t0, 32\n vsetvli zero, t0, e16, m2, ta, ma\n",
          "vle16.v v4, (%[x])\n" TAPF(v8,0) TAPF(v12,2) TAPF(v16,4) TAPF(v20,6) TAPF(v24,8) TAPF(v28,10));
    }
    return 0;
}
