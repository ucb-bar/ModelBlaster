/* kbench_nc.c (k1_kernels): byte-compare + timing of the rvv_x60 non-conv kernels against the current rvv kernels
 * (old = kernels/rvv/*, new = kernels/rvv_x60/*), on yolov8_nano's real shapes (160 x 160) plus edge shapes.
 *   kbench_nc CPU [reps]
 * Prints MISMATCH lines (must be none) and per-op old / new times (median over reps of the per-call time; silu as a
 * whole-model cycle through 57 calls with distinct scales, which is how a model run sees it). */
#define _GNU_SOURCE
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <riscv_vector.h>
#include "mb_rvv_vxrm_compat.h"

#define kernel_silu_s8 old_silu_s8
#include "rvv/rvv_silu_s8_direct.c"
#undef kernel_silu_s8
#define kernel_maxpool2d_s8 old_maxpool2d_s8
#include "rvv/rvv_maxpool2d_s8_direct.c"
#undef kernel_maxpool2d_s8
#define kernel_upsample_nearest_s8 old_upsample_nearest_s8
#include "rvv/rvv_upsample_nearest_s8_direct.c"
#undef kernel_upsample_nearest_s8
#define kernel_cat2_c1_s8 old_cat2_c1_s8
#include "rvv/rvv_cat2_c1_s8_direct.c"
#undef kernel_cat2_c1_s8
#define kernel_cat3_c1_s8 old_cat3_c1_s8
#include "rvv/rvv_cat3_c1_s8_direct.c"
#undef kernel_cat3_c1_s8
#define kernel_cat4_c1_s8 old_cat4_c1_s8
#include "rvv/rvv_cat4_c1_s8_direct.c"
#undef kernel_cat4_c1_s8

#include "rvv_x60/rvv_x60_silu_s8_direct.c"
#include "rvv_x60/rvv_x60_maxpool2d_s8_direct.c"
#include "rvv_x60/rvv_x60_upsample_nearest_s8_direct.c"
#include "rvv_x60/rvv_x60_cat2_c1_s8_direct.c"
#include "rvv_x60/rvv_x60_cat3_c1_s8_direct.c"
#include "rvv_x60/rvv_x60_cat4_c1_s8_direct.c"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 11); }
static float frnd(float lo, float hi) { return lo + (hi - lo) * (rnd() & 0xffffff) / 16777216.0f; }
static void fill(int8_t *p, size_t n) { for (size_t i = 0; i < n; i++) p[i] = (int8_t)rnd(); }
static int mism = 0;
static void cmp(const char *what, const int8_t *a, const int8_t *b, size_t n)
{
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < n; i++) if (a[i] != b[i]) { if (!bad) first = i; bad++; }
    if (bad) { mism++; printf("MISMATCH %s: %zu / %zu (first %zu: old %d new %d)\n", what, bad, n, first, a[first], b[first]); }
}
static int dcmp(const void *x, const void *y) { double a = *(const double *)x, b = *(const double *)y; return a < b ? -1 : a > b; }
#define TIME(REPS, OUT, CODE) do { double _t[64]; int _r = (REPS) > 64 ? 64 : (REPS); \
    for (int _i = 0; _i < _r; _i++) { double _t0 = now(); CODE; _t[_i] = now() - _t0; } \
    qsort(_t, _r, sizeof(double), dcmp); OUT = _t[_r / 2] * 1e6; } while (0)

static int8_t *A, *B, *C, *D, *E;

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int cpu = argc > 1 ? atoi(argv[1]) : 0, reps = argc > 2 ? atoi(argv[2]) : 21;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s);
    const size_t MX = 1 << 21;
    A = malloc(MX); B = malloc(MX); C = malloc(MX); D = malloc(MX); E = malloc(MX);
    fill(A, MX); fill(B, MX); fill(E, MX);
    printf("== kbench_nc cpu %d reps %d\n", cpu, reps);

    /* ---- silu: yolov8_nano's 57 calls (n), distinct scales per call ---- */
    {
        static const int ns[57] = {102400,51200,51200,25600,25600,51200,25600,25600,12800,12800,12800,12800,25600,12800,12800,6400,6400,6400,6400,12800,6400,6400,3200,3200,6400,3200,6400,12800,6400,6400,12800,25600,12800,12800,25600,6400,12800,6400,6400,12800,3200,6400,3200,3200,6400,25600,25600,32000,32000,6400,6400,8000,8000,1600,1600,2000,2000};
        float si[57], so[57]; int lo[57], hi[57];
        long tot = 0;
        for (int k = 0; k < 57; k++) { si[k] = frnd(0.01f, 0.4f); so[k] = si[k] * frnd(0.4f, 1.1f); lo[k] = (k % 7 == 3) ? -100 : -128; hi[k] = (k % 11 == 5) ? 100 : 127; tot += ns[k]; }
        for (int k = 0; k < 57; k++) {
            old_silu_s8(A, C, ns[k], si[k], so[k], lo[k], hi[k]);
            kernel_silu_s8(A, D, ns[k], si[k], so[k], lo[k], hi[k]);
            char w[64]; snprintf(w, sizeof w, "silu call %d n %d", k, ns[k]); cmp(w, C, D, (size_t)ns[k]);
        }
        /* edge: odd n */
        for (int n = 1; n < 300; n += 37) { old_silu_s8(A, C, n, 0.1f, 0.07f, -128, 127); kernel_silu_s8(A + 1, D, n, 0.1f, 0.07f, -128, 127); old_silu_s8(A + 1, C, n, 0.1f, 0.07f, -128, 127); cmp("silu odd n", C, D, (size_t)n); }
        double to, tn;
        TIME(reps, to, for (int k = 0; k < 57; k++) old_silu_s8(A, C, ns[k], si[k], so[k], lo[k], hi[k]));
        TIME(reps, tn, for (int k = 0; k < 57; k++) kernel_silu_s8(A, D, ns[k], si[k], so[k], lo[k], hi[k]));
        printf("TIME silu_s8 57-call cycle (%ld elems): old %.1f us new %.1f us (%.2fx)\n", tot, to, tn, to / tn);
    }

    /* ---- maxpool ---- */
    {
        struct { int N, C, IH, IW, K, S, P; } sh[] = {{1,128,5,5,5,1,2},{1,128,10,10,5,1,2},{1,64,20,20,5,1,2},{2,7,9,13,3,1,1},{1,3,10,10,5,1,2},{1,5,4,6,7,1,3},{1,16,11,11,3,2,1},{1,32,20,20,2,2,0},{1,9,1,1,5,1,2}};
        for (unsigned i = 0; i < sizeof sh / sizeof sh[0]; i++) {
            int N = sh[i].N, Cc = sh[i].C, IH = sh[i].IH, IW = sh[i].IW, K = sh[i].K, S = sh[i].S, P = sh[i].P;
            int OH = (IH + 2 * P - K) / S + 1, OW = (IW + 2 * P - K) / S + 1; size_t on = (size_t)N * Cc * OH * OW;
            memset(C, 0x55, on); memset(D, 0x33, on);
            old_maxpool2d_s8(A, C, N, Cc, IH, IW, K, K, S, S, P, P, 1, 1);
            kernel_maxpool2d_s8(A, D, N, Cc, IH, IW, K, K, S, S, P, P, 1, 1);
            char w[96]; snprintf(w, sizeof w, "maxpool N%d C%d %dx%d k%d s%d p%d", N, Cc, IH, IW, K, S, P); cmp(w, C, D, on);
            double to, tn;
            TIME(reps, to, old_maxpool2d_s8(A, C, N, Cc, IH, IW, K, K, S, S, P, P, 1, 1));
            TIME(reps, tn, kernel_maxpool2d_s8(A, D, N, Cc, IH, IW, K, K, S, S, P, P, 1, 1));
            printf("TIME %-36s old %8.1f us new %8.1f us (%.2fx)\n", w, to, tn, to / tn);
        }
    }

    /* ---- upsample ---- */
    {
        struct { int N, C, IH, IW, s; } sh[] = {{1,256,5,5,2},{1,128,10,10,2},{1,128,20,20,2},{2,3,7,13,2},{1,5,1,70,2},{1,4,5,5,3}};
        for (unsigned i = 0; i < sizeof sh / sizeof sh[0]; i++) {
            int N = sh[i].N, Cc = sh[i].C, IH = sh[i].IH, IW = sh[i].IW, sc = sh[i].s; size_t on = (size_t)N * Cc * IH * IW * sc * sc;
            memset(C, 0x55, on + 64); memset(D, 0x55, on + 64);
            old_upsample_nearest_s8(A, C, N, Cc, IH, IW, sc);
            kernel_upsample_nearest_s8(A, D, N, Cc, IH, IW, sc);
            char w[96]; snprintf(w, sizeof w, "upsample N%d C%d %dx%d x%d", N, Cc, IH, IW, sc); cmp(w, C, D, on + 64);
            double to, tn;
            TIME(reps, to, old_upsample_nearest_s8(A, C, N, Cc, IH, IW, sc));
            TIME(reps, tn, kernel_upsample_nearest_s8(A, D, N, Cc, IH, IW, sc));
            printf("TIME %-36s old %8.1f us new %8.1f us (%.2fx)\n", w, to, tn, to / tn);
        }
    }

    /* ---- cats: yolov8_nano shapes; scales: first two equal to the output's (ratio 1) or not, random ranges ---- */
    {
        struct { int k, H, W, c[4]; } sh[] = {{3,40,40,{16,16,16}},{4,20,20,{32,32,32,32}},{4,10,10,{64,64,64,64}},{3,5,5,{128,128,128}},{4,5,5,{128,128,128,128}},
            {2,10,10,{256,128}},{3,10,10,{64,64,64}},{2,20,20,{128,64}},{3,20,20,{32,32,32}},{2,10,10,{64,128}},{2,5,5,{128,256}},{2,20,20,{64,80}},{2,10,10,{64,80}},{2,5,5,{64,80}},{2,3,7,{5,9}},{3,1,1,{3,1,7}}};
        double sto = 0, stn = 0;
        for (unsigned i = 0; i < sizeof sh / sizeof sh[0]; i++) for (int var = 0; var < 3; var++) {
            int k = sh[i].k, H = sh[i].H, W = sh[i].W, N = (var == 2) ? 2 : 1; int *c = sh[i].c; int ct = 0; for (int j = 0; j < k; j++) ct += c[j];
            float so = frnd(0.02f, 0.3f), sc[4]; for (int j = 0; j < 4; j++) sc[j] = (var == 0 && j < 2) ? so : so * frnd(0.5f, 1.6f);
            int lo = (var == 1) ? -90 : -128, hi = (var == 1) ? 100 : 127;
            const int8_t *in[4] = {A, B, E, A + 7};
            size_t on = (size_t)N * ct * H * W;
            memset(C, 0x55, on); memset(D, 0x33, on);
            double to = 0, tn = 0;
            if (k == 2) { old_cat2_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], C, N, H, W, so, lo, hi); kernel_cat2_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], D, N, H, W, so, lo, hi);
                TIME(reps, to, old_cat2_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], C, N, H, W, so, lo, hi)); TIME(reps, tn, kernel_cat2_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], D, N, H, W, so, lo, hi)); }
            if (k == 3) { old_cat3_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], in[2], c[2], sc[2], C, N, H, W, so, lo, hi); kernel_cat3_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], in[2], c[2], sc[2], D, N, H, W, so, lo, hi);
                TIME(reps, to, old_cat3_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], in[2], c[2], sc[2], C, N, H, W, so, lo, hi)); TIME(reps, tn, kernel_cat3_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], in[2], c[2], sc[2], D, N, H, W, so, lo, hi)); }
            if (k == 4) { old_cat4_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], in[2], c[2], sc[2], in[3], c[3], sc[3], C, N, H, W, so, lo, hi); kernel_cat4_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], in[2], c[2], sc[2], in[3], c[3], sc[3], D, N, H, W, so, lo, hi);
                TIME(reps, to, old_cat4_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], in[2], c[2], sc[2], in[3], c[3], sc[3], C, N, H, W, so, lo, hi)); TIME(reps, tn, kernel_cat4_c1_s8(in[0], c[0], sc[0], in[1], c[1], sc[1], in[2], c[2], sc[2], in[3], c[3], sc[3], D, N, H, W, so, lo, hi)); }
            char w[96]; snprintf(w, sizeof w, "cat%d %dx%d C%d var%d", k, H, W, ct, var); cmp(w, C, D, on);
            if (var == 0 && i < 14) { sto += to; stn += tn; }
            if (var == 0) printf("TIME %-36s old %8.1f us new %8.1f us (%.2fx)\n", w, to, tn, to / tn);
        }
        printf("TIME cats yolov8_nano sum (var0)          old %8.1f us new %8.1f us (%.2fx)\n", sto, stn, sto / stn);
    }
    printf("RESULT mismatches %d\n", mism);
    return mism != 0;
}
