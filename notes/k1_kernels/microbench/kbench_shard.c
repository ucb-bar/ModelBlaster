/* kbench_shard.c (k1_kernels): IME conv2d_s8_pc under OC shards without the ModelBlaster pool. Per yolov8_nano shape:
 * (a) one thread, all OC; (b) one thread, one OC/w slice alone; (c) w threads on harts 0..w-1, each its OC/w slice
 * with its own weight / bias / requant arrays (as the sharded pool entry passes them), started on a barrier: wall time
 * of the slowest. If (c) ~ (b), the kernel scales and in-model losses come from elsewhere (pool, cache-cold weights).
 *   kbench_shard W [reps] */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <riscv_vector.h>
#define kernel_conv2d_s8_pc ime_conv2d_s8_pc
#include "ime/ime_conv2d_s8_pc_ime_vmadot_flat16x8.c"
#undef kernel_conv2d_s8_pc
#include "shapes/conv_shapes.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs = 0x2545F4914F6CDD1Dull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 11); }
static int dcmp(const void *x, const void *y) { double a = *(const double *)x, b = *(const double *)y; return a < b ? -1 : a > b; }
typedef struct { const conv_shape_t *c; int8_t *in, *out; int8_t *w[8]; int32_t *b[8], *m[8], *s[8]; int W, ocp, reps; double t[64]; } job_t;
static job_t J;
static pthread_barrier_t bar;
static void call(int t)
{
    const conv_shape_t *c = J.c;
    const int OH = (c->IH + 2 * c->PH - c->KH) / c->SH + 1, OW = (c->IW + 2 * c->PW - c->KW) / c->SW + 1;
    ime_conv2d_s8_pc(J.in, J.w[t], J.b[t], J.out + (size_t)t * J.ocp * OH * OW, 1, c->IC, c->IH, c->IW, J.ocp, c->KH, c->KW, c->SH, c->SW, c->PH, c->PW,
                     0, 0, 0, J.m[t], J.s[t], -128, 127);
}
static void *worker(void *arg)
{
    long t = (long)arg;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET((int)t, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    call((int)t);   /* warm (packs weights) */
    for (int r = 0; r < J.reps; r++) {
        pthread_barrier_wait(&bar);
        double t0 = now();
        call((int)t);
        pthread_barrier_wait(&bar);
        if (t == 0) J.t[r] = now() - t0;
    }
    return 0;
}
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const int W = argc > 1 ? atoi(argv[1]) : 4, reps = argc > 2 ? atoi(argv[2]) : 9;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(0, &s); sched_setaffinity(0, sizeof s, &s);
    double sa = 0, sb = 0, sc = 0;
    J.in = aligned_alloc(64, 1 << 20); J.out = aligned_alloc(64, 1 << 20);
    printf("== kbench_shard W=%d reps %d\n", W, reps);
    for (int k = 0; k < (int)N_CONV_SHAPES; k++) {
        const conv_shape_t *c = &conv_shapes[k];
        if (strcmp(c->net, "yolov8_nano") || c->OC % W) continue;
        J.c = c; J.W = W; J.reps = reps > 64 ? 64 : reps;
        const size_t ni = (size_t)c->IC * c->IH * c->IW;
        for (size_t i = 0; i < ni; i++) J.in[i] = (int8_t)rnd();
        /* full-OC arrays + per-shard slices (IHWOC weights: shard t = channels [t*ocp, (t+1)*ocp), repacked) */
        const int K = c->IC * c->KH * c->KW;
        int8_t *wf = aligned_alloc(64, (size_t)K * c->OC + 64); int32_t *bf = malloc(4 * c->OC), *mf = malloc(4 * c->OC), *sf = malloc(4 * c->OC);
        for (size_t i = 0; i < (size_t)K * c->OC; i++) wf[i] = (int8_t)(rnd() % 255) - 127;
        for (int o = 0; o < c->OC; o++) { bf[o] = (int32_t)(rnd() % 200001) - 100000; mf[o] = (int32_t)(0x40000000u + rnd() % 0x3fffffffu); sf[o] = (int)(rnd() % 10); }
        double ta, tb, tc;
        { /* (a) one thread, all OC */
            J.ocp = c->OC; J.w[0] = wf; J.b[0] = bf; J.m[0] = mf; J.s[0] = sf;
            double ts[64]; call(0);
            for (int r = 0; r < J.reps; r++) { double t0 = now(); call(0); ts[r] = now() - t0; }
            qsort(ts, J.reps, sizeof(double), dcmp); ta = ts[J.reps / 2] * 1e6;
        }
        J.ocp = c->OC / W;
        for (int t = 0; t < W; t++) {
            J.w[t] = aligned_alloc(64, (size_t)K * J.ocp + 64); J.b[t] = bf + t * J.ocp; J.m[t] = mf + t * J.ocp; J.s[t] = sf + t * J.ocp;
            for (int kk = 0; kk < K; kk++) memcpy(J.w[t] + (size_t)kk * J.ocp, wf + (size_t)kk * c->OC + t * J.ocp, J.ocp);
        }
        { /* (b) one thread, slice 0 alone */
            double ts[64]; call(0);
            for (int r = 0; r < J.reps; r++) { double t0 = now(); call(0); ts[r] = now() - t0; }
            qsort(ts, J.reps, sizeof(double), dcmp); tb = ts[J.reps / 2] * 1e6;
        }
        { /* (c) W threads concurrently */
            pthread_t th[8]; pthread_barrier_init(&bar, 0, (unsigned)W);
            for (long t = 0; t < W; t++) pthread_create(&th[t], 0, worker, (void *)t);
            for (int t = 0; t < W; t++) pthread_join(th[t], 0);
            pthread_barrier_destroy(&bar);
            qsort(J.t, J.reps, sizeof(double), dcmp); tc = J.t[J.reps / 2] * 1e6;
        }
        sa += ta; sb += tb; sc += tc;
        printf("SHARD %3d IC%4d %3dx%-3d OC%4d %dx%d s%d | 1 thread all OC %7.1f us | 1 slice alone %7.1f | %d slices together %7.1f (x%.2f vs all-OC)\n",
               c->id, c->IC, c->IH, c->IW, c->OC, c->KH, c->KW, c->SH, ta, tb, W, tc, ta / tc);
    }
    printf("SUM all-OC %.0f us | one slice alone %.0f | %d together %.0f (x%.2f)\n", sa, sb, W, sc, sa / sc);
    return 0;
}
