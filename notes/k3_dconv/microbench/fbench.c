/* fbench.c (k3_dconv): per-instruction cost of the fp32 ops in the fp16 silu (vfdiv, vfrdiv, vfrec7, vfmul, vfmacc,
 * vfcvt) at e32 m4 VLMAX, 4 independent groups, on one core. fbench CPU GHZ */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
int mb_place_current_thread(int cpu);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#define N 65536
static float buf[4096] __attribute__((aligned(64)));
#define B(name, body) do { double t0 = now(); \
    for (long i = 0; i < N; i++) __asm__ volatile("vsetvli zero,%0,e32,m4,ta,ma\n" body : : "r"(vl), "r"(buf), "f"(1.5f) : "memory","v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"); \
    double t = (now() - t0) / N / 4 * 1e9; printf("%-22s vl=%lu %.2f ns %.1f cyc/insn %.3f ns/elem\n", name, vl, t, t * ghz, t / vl); } while (0)
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int cpu = atoi(argv[1]); double ghz = atof(argv[2]);
    if (mb_place_current_thread(cpu)) return 2;
    unsigned long vl; __asm__ volatile("vsetvli %0,zero,e32,m4,ta,ma" : "=r"(vl));
    for (int i = 0; i < 4096; i++) buf[i] = 1.0f + (i % 100) * 0.01f;
    __asm__ volatile("vsetvli zero,%0,e32,m4,ta,ma\n vle32.v v0,(%1)\n vle32.v v4,(%1)\n vle32.v v8,(%1)\n vle32.v v12,(%1)\n vle32.v v16,(%1)\n vle32.v v20,(%1)\n vle32.v v24,(%1)\n vle32.v v28,(%1)" : : "r"(vl), "r"(buf) : "memory","v0","v4","v8","v12","v16","v20","v24","v28");
    printf("cpu %d vlmax e32m4 %lu\n", cpu, vl);
    B("vfmul.vv", "vfmul.vv v0,v16,v20\n vfmul.vv v4,v16,v20\n vfmul.vv v8,v16,v20\n vfmul.vv v12,v16,v20");
    B("vfmacc.vv", "vfmacc.vv v0,v16,v20\n vfmacc.vv v4,v16,v20\n vfmacc.vv v8,v16,v20\n vfmacc.vv v12,v16,v20");
    B("vfdiv.vv", "vfdiv.vv v0,v16,v20\n vfdiv.vv v4,v16,v20\n vfdiv.vv v8,v16,v20\n vfdiv.vv v12,v16,v20");
    B("vfrdiv.vf", "vfrdiv.vf v0,v16,%2\n vfrdiv.vf v4,v16,%2\n vfrdiv.vf v8,v16,%2\n vfrdiv.vf v12,v16,%2");
    B("vfrec7.v", "vfrec7.v v0,v16\n vfrec7.v v4,v20\n vfrec7.v v8,v24\n vfrec7.v v12,v28");
    B("vfcvt.x.f.v", "vfcvt.x.f.v v0,v16\n vfcvt.x.f.v v4,v20\n vfcvt.x.f.v v8,v24\n vfcvt.x.f.v v12,v28");
    B("vfsqrt.v", "vfsqrt.v v0,v16\n vfsqrt.v v4,v20\n vfsqrt.v v8,v24\n vfsqrt.v v12,v28");
    B("vle32+vse32", "vle32.v v0,(%1)\n vse32.v v0,(%1)\n vle32.v v4,(%1)\n vse32.v v4,(%1)");
    return 0;
}
