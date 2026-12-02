/* bw: streaming read bandwidth of T threads pinned to the given cpus (each its own 32 MB slice, NEON loads).
 * Build: aarch64-linux-gnu-gcc-10 -O2 -march=armv8.2-a+fp16 -static -o bw bw.c -lpthread; run: ./bw 0 1 2 3 */
#define _GNU_SOURCE
#include <arm_neon.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define SL (32u << 20)
static int ncpu, cpus[8]; static uint8_t *buf; static pthread_barrier_t bar; static double tt[8]; static float sink[8];
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void *run(void *arg)
{
    const int i = (int)(long)arg; cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[i], &s); sched_setaffinity(0, sizeof s, &s);
    const uint8_t *p = buf + (size_t)i * SL; float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (size_t o = 0; o < SL; o += 4096) ((volatile uint8_t *)p)[o];
    pthread_barrier_wait(&bar); double t0 = now();
    for (int r = 0; r < 4; r++)
        for (size_t o = 0; o < SL; o += 64) {
            a0 = vaddq_f32(a0, vld1q_f32((const float *)(p + o))); a1 = vaddq_f32(a1, vld1q_f32((const float *)(p + o + 16)));
            a2 = vaddq_f32(a2, vld1q_f32((const float *)(p + o + 32))); a3 = vaddq_f32(a3, vld1q_f32((const float *)(p + o + 48)));
        }
    tt[i] = now() - t0; sink[i] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    return NULL;
}
int main(int argc, char **argv)
{
    ncpu = argc - 1; for (int i = 0; i < ncpu; i++) cpus[i] = atoi(argv[i + 1]);
    buf = aligned_alloc(4096, (size_t)SL * ncpu); memset(buf, 1, (size_t)SL * ncpu);
    pthread_barrier_init(&bar, NULL, ncpu); pthread_t th[8];
    for (int i = 0; i < ncpu; i++) pthread_create(&th[i], NULL, run, (void *)(long)i);
    double mx = 0; for (int i = 0; i < ncpu; i++) { pthread_join(th[i], NULL); if (tt[i] > mx) mx = tt[i]; }
    printf("BW cpus=%d", ncpu); for (int i = 0; i < ncpu; i++) printf(",%d", cpus[i]);
    printf(" GB/s=%.1f per_thread=%.1f [%d]\n", 4.0 * SL * ncpu / mx / 1e9, 4.0 * SL / mx / 1e9, sink[0] > 1e30);
    return 0;
}
