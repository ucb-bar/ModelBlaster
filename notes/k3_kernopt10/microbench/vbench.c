/* vbench.c (k3_kernopt10): per-instruction throughput of the i2px quantize ops on one core.
 * vbench CPU GHZ: pins itself (mb_place_current_thread), runs each op 2^20 times on L1-resident data with 4
 * independent register groups, prints ns and cycles per instruction (at GHZ) and elements per cycle */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
int mb_place_current_thread(int cpu);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#define N 262144
static float buf[4096] __attribute__((aligned(64)));
static int8_t ob[8192] __attribute__((aligned(64)));
#define BENCH(name, setup, body) do { unsigned long vl = VL; double t0 = now(); \
    for (long i = 0; i < N; i++) { __asm__ volatile(body : : "r"(vl), "r"(buf), "r"(ob), "f"(1.5f), "r"(-127L) : "memory", "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","t1","t2"); } \
    double t = (now() - t0) / N / 4 * 1e9; printf("%-28s vl=%lu %.2f ns %.1f cyc/insn %.2f elem/cyc\n", name, vl, t, t * ghz, vl / (t * ghz)); } while (0)
int main(int argc, char **argv)
{
    int cpu = atoi(argv[1]); double ghz = atof(argv[2]);
    if (mb_place_current_thread(cpu)) return 2;
    unsigned long VL; __asm__ volatile("vsetvli %0,zero,e32,m8,ta,ma" : "=r"(VL));
    if (argc > 3) VL = atol(argv[3]);
    for (int i = 0; i < 4096; i++) buf[i] = (float)(i % 200) - 100.f;
    printf("cpu %d vlmax e32m8 %lu\n", cpu, VL);
    BENCH("vle32 m8", "", "vsetvli zero,%0,e32,m8,ta,ma\n vle32.v v0,(%1)\n vle32.v v8,(%1)\n vle32.v v16,(%1)\n vle32.v v24,(%1)");
    BENCH("vfmul.vf e32 m8", "", "vsetvli zero,%0,e32,m8,ta,ma\n vfmul.vf v0,v0,%3\n vfmul.vf v8,v8,%3\n vfmul.vf v16,v16,%3\n vfmul.vf v24,v24,%3");
    BENCH("vfncvt.x.f.w e16 m4", "", "vsetvli zero,%0,e16,m4,ta,ma\n vfncvt.x.f.w v0,v8\n vfncvt.x.f.w v4,v16\n vfncvt.x.f.w v24,v8\n vfncvt.x.f.w v28,v16");
    BENCH("vmax.vx e16 m4", "", "vsetvli zero,%0,e16,m4,ta,ma\n vmax.vx v0,v0,%4\n vmax.vx v4,v4,%4\n vmax.vx v8,v8,%4\n vmax.vx v12,v12,%4");
    BENCH("vnclip.wi e8 m2", "", "vsetvli zero,%0,e8,m2,ta,ma\n vnclip.wi v0,v8,0\n vnclip.wi v2,v12,0\n vnclip.wi v4,v16,0\n vnclip.wi v6,v20,0");
    BENCH("vmax.vx e8 m2", "", "vsetvli zero,%0,e8,m2,ta,ma\n vmax.vx v0,v0,%4\n vmax.vx v2,v2,%4\n vmax.vx v4,v4,%4\n vmax.vx v6,v6,%4");
    BENCH("vse8 m2", "", "vsetvli zero,%0,e8,m2,ta,ma\n vse8.v v0,(%2)\n vse8.v v2,(%2)\n vse8.v v4,(%2)\n vse8.v v6,(%2)");
    BENCH("vse8 m2 4 addrs", "", "vsetvli zero,%0,e8,m2,ta,ma\n vse8.v v0,(%2)\n addi t0,%2,256\n vse8.v v2,(t0)\n addi t0,%2,512\n vse8.v v4,(t0)\n addi t0,%2,768\n vse8.v v6,(t0)");
    { unsigned long v8 = VL / 8; double t0 = now();
      for (long i = 0; i < N; i++) __asm__ volatile("vsetvli zero,%0,e64,m2,ta,ma\n vse64.v v0,(%1)\n addi t0,%1,256\n vse64.v v2,(t0)\n addi t0,%1,512\n vse64.v v4,(t0)\n addi t0,%1,768\n vse64.v v6,(t0)" : : "r"(v8), "r"(ob) : "memory","t0","v0","v1","v2","v3","v4","v5","v6","v7");
      double t = (now() - t0) / N / 4 * 1e9; printf("%-28s vl=%lu %.2f ns %.1f cyc/insn (%lu bytes)\n", "vse64 m2 (same bytes)", v8, t, t * ghz, VL); }
    { unsigned long v4 = VL / 4; double t0 = now();
      for (long i = 0; i < N; i++) __asm__ volatile("vsetvli zero,%0,e32,m2,ta,ma\n vse32.v v0,(%1)\n addi t0,%1,256\n vse32.v v2,(t0)\n addi t0,%1,512\n vse32.v v4,(t0)\n addi t0,%1,768\n vse32.v v6,(t0)" : : "r"(v4), "r"(ob) : "memory","t0","v0","v1","v2","v3","v4","v5","v6","v7");
      double t = (now() - t0) / N / 4 * 1e9; printf("%-28s vl=%lu %.2f ns %.1f cyc/insn (%lu bytes)\n", "vse32 m2 (same bytes)", v4, t, t * ghz, VL); }
    BENCH("vse32 m8", "", "vsetvli zero,%0,e32,m8,ta,ma\n vse32.v v0,(%1)\n vse32.v v8,(%1)\n vse32.v v16,(%1)\n vse32.v v24,(%1)");
    BENCH("fsrmi4+fsrmi0 (x2)", "", "fsrmi 4\n fsrmi 0\n fsrmi 4\n fsrmi 0");
    BENCH("vfmul m8 + fsrm pair (x4)", "", "vsetvli zero,%0,e32,m8,ta,ma\n vfmul.vf v0,v0,%3\n fsrmi 4\n fsrmi 0\n vfmul.vf v8,v8,%3\n vfmul.vf v16,v16,%3\n vfmul.vf v24,v24,%3");
    /* k3_kernopt10: the whole k3_q8r_tri2 row (3 x 192 values, 3 stores at distinct addresses): cycles per row = cyc/insn x 4 */
    BENCH("tri2 row (x4 = cyc/row)", "", "vsetvli zero,%0,e32,m8,ta,ma\n vle32.v v8,(%1)\n vfmul.vf v8,v8,%3\n addi t1,%1,768\n vle32.v v16,(t1)\n vfmul.vf v16,v16,%3\n addi t1,%1,1536\n vle32.v v24,(t1)\n vfmul.vf v24,v24,%3\n"
          " frrm t2\n fsrmi 4\n vsetvli zero,%0,e16,m4,ta,ma\n vfncvt.x.f.w v0,v8\n vfncvt.x.f.w v4,v16\n vfncvt.x.f.w v8,v24\n fsrm t2\n"
          " vsetvli zero,%0,e8,m2,ta,ma\n vnclip.wi v16,v0,0\n vmax.vx v16,v16,%4\n vse8.v v16,(%2)\n vnclip.wi v18,v4,0\n vmax.vx v18,v18,%4\n addi t1,%2,192\n vse8.v v18,(t1)\n"
          " vnclip.wi v20,v8,0\n vmax.vx v20,v20,%4\n addi t1,%2,384\n vse8.v v20,(t1)");
    BENCH("vle32 m8 + vse8 m2 (x2 pairs)", "", "vsetvli zero,%0,e32,m8,ta,ma\n vle32.v v8,(%1)\n vsetvli zero,%0,e8,m2,ta,ma\n vse8.v v0,(%2)\n vsetvli zero,%0,e32,m8,ta,ma\n addi t1,%1,768\n vle32.v v16,(t1)\n vsetvli zero,%0,e8,m2,ta,ma\n addi t1,%2,256\n vse8.v v2,(t1)");
    BENCH("fdiv.s chain x4", "", "fdiv.s ft0,%3,%3\n fdiv.s ft0,ft0,%3\n fdiv.s ft0,ft0,%3\n fdiv.s ft0,ft0,%3");
    return 0;
}
