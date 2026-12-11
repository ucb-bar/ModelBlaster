/* imescale.c (k1_kernels): does the K1 IME scale across cluster-0 harts? N threads pinned to harts 0..N-1 (N = 1, 2, 4)
 * each run the same vmadot loop (8 independent accumulators, operands in registers) for a fixed count, started
 * together on a barrier; per-thread ns per vmadot. Control: the same with vwmacc.vx e16->e32 m4 (RVV), and the IME
 * tile loop with operand loads (L1). Linear scaling = same ns per instruction at every N. */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define W(f3, f7, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static pthread_barrier_t bar;
static int kind;
static double res[8];
static int8_t L[8][4096] __attribute__((aligned(64)));
static void *worker(void *arg)
{
    long id = (long)arg;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET((int)id, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    const long R = 1 << 18;
    pthread_barrier_wait(&bar);
    double t0 = now();
    if (kind == 0) {
        for (long q = 0; q < R; q++) __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n"
            W(3,0x71,8,2,4) W(3,0x71,10,2,5) W(3,0x71,12,2,6) W(3,0x71,14,2,7) W(3,0x71,16,2,4) W(3,0x71,18,2,5) W(3,0x71,20,2,6) W(3,0x71,22,2,7)
            ::: "t0", "v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23");
        res[id] = (now() - t0) / R / 8 * 1e9;
    } else if (kind == 1) {
        for (long q = 0; q < R; q++) __asm__ volatile("li t0, 32\n vsetvli zero, t0, e16, m2, ta, ma\n li t1, 3\n"
            "vwmacc.vx v8, t1, v4\n vwmacc.vx v12, t1, v4\n vwmacc.vx v16, t1, v4\n vwmacc.vx v20, t1, v4\n vwmacc.vx v24, t1, v4\n vwmacc.vx v28, t1, v4\n"
            ::: "t0", "t1", "v4","v5","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
        res[id] = (now() - t0) / R / 6 * 1e9;
    } else {
        const int8_t *p = L[id];
        for (long q = 0; q < R / 8; q++) __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n mv t1, %[p]\n li t2, 8\n"
            "1: vl1re8.v v0, (t1)\n addi t3, t1, 32\n vl1re8.v v1, (t3)\n addi t3, t1, 64\n vl1re8.v v2, (t3)\n addi t3, t1, 96\n vl1re8.v v3, (t3)\n addi t3, t1, 128\n vl1re8.v v4, (t3)\n addi t3, t1, 160\n vl1re8.v v5, (t3)\n"
            W(3,0x71,8,0,2) W(3,0x71,10,0,3) W(3,0x71,12,0,4) W(3,0x71,14,0,5) W(3,0x71,16,1,2) W(3,0x71,18,1,3) W(3,0x71,20,1,4) W(3,0x71,22,1,5)
            "addi t1, t1, 192\n addi t2, t2, -1\n bnez t2, 1b\n" :: [p] "r"(p) : "t0", "t1", "t2", "t3", "memory", "v0","v1","v2","v3","v4","v5","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23");
        res[id] = (now() - t0) / (R / 8) / 64 * 1e9;
    }
    return 0;
}
int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *names[] = {"vmadot (regs, 8 acc)", "vwmacc.vx e16->e32 m4", "IME tile loop (6 vl1re8 + 8 vmadot)"};
    for (kind = 0; kind < 3; kind++)
        for (int n = 1; n <= 4; n *= 2) {
            pthread_t th[8]; pthread_barrier_init(&bar, 0, (unsigned)n);
            for (long i = 0; i < n; i++) pthread_create(&th[i], 0, worker, (void *)i);
            for (int i = 0; i < n; i++) pthread_join(th[i], 0);
            pthread_barrier_destroy(&bar);
            printf("%-38s N=%d harts 0..%d: ns/insn per thread:", names[kind], n, n - 1);
            for (int i = 0; i < n; i++) printf(" %.3f", res[i]);
            printf("\n");
        }
    return 0;
}
