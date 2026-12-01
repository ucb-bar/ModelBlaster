/* kbench_conv.c (k1_kernels): conv2d_s8_pc candidates vs the current rvv kernel (rvv_vsmul_vnclip_pc), byte compare
 * and timing, on the profiled K1 shapes (shapes/conv_shapes.h) plus edge shapes.
 *   kbench_conv CPU [reps] [net-filter] [kinds]      kinds: string of letters, r = new rvv_x60, i = ime (cluster 0 only)
 * Old and new run on identical random inputs / weights (IHWOC) / bias / per-OC multiplier and shift; outputs must
 * be byte-identical. Times: median of reps calls after one warm-up call (weights packed / cached on the warm-up). */
#define _GNU_SOURCE
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <riscv_vector.h>

#define kernel_conv2d_s8_pc old_conv2d_s8_pc
#include "rvv/rvv_conv2d_s8_pc_rvv_vsmul_vnclip_pc.c"
#undef kernel_conv2d_s8_pc
#ifdef WITH_IME
#define kernel_conv2d_s8_pc ime_conv2d_s8_pc
#include "ime/ime_conv2d_s8_pc_ime_vmadot_flat16x8.c"
#undef kernel_conv2d_s8_pc
#endif
#ifdef WITH_RVVNEW
#define kernel_conv2d_s8_pc new_conv2d_s8_pc
#include "rvv_x60/rvv_x60_conv2d_s8_pc_rvv_vsmul_vnclip_pc.c"
#undef kernel_conv2d_s8_pc
#endif
#include "shapes/conv_shapes.h"
#ifdef MB_IFP_PROF
extern unsigned long mb_ifp_prof[4];
#endif

typedef void (*conv_fn)(const int8_t *, const int8_t *, const int32_t *, int8_t *, int, int, int, int, int, int, int, int, int, int, int,
                        int, int, int, const int32_t *, const int32_t *, int, int);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs = 0x2545F4914F6CDD1Dull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 11); }
static int dcmp(const void *x, const void *y) { double a = *(const double *)x, b = *(const double *)y; return a < b ? -1 : a > b; }

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int cpu = argc > 1 ? atoi(argv[1]) : 0, reps = argc > 2 ? atoi(argv[2]) : 11;
    const char *filt = argc > 3 ? argv[3] : "yolov8_nano";
    const char *kinds = argc > 4 ? argv[4] : "ri";
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpu, &cs); sched_setaffinity(0, sizeof cs, &cs);
    struct { const char *k; conv_fn f; } cand[4]; int nc = 0;
#ifdef WITH_RVVNEW
    if (strchr(kinds, 'r')) { cand[nc].k = "rvv_new"; cand[nc].f = new_conv2d_s8_pc; nc++; }
#endif
#ifdef WITH_IME
    if (strchr(kinds, 'i')) { cand[nc].k = "ime"; cand[nc].f = ime_conv2d_s8_pc; nc++; }
#endif
    printf("== kbench_conv cpu %d reps %d filter %s kinds %s\n", cpu, reps, filt, kinds);
    /* edge shapes after the profiled ones */
    static const conv_shape_t edge[] = {
        {"edge", 0, 64, 10, 10, 4, 3, 3, 1, 1, 1, 1, 0}, {"edge", 1, 32, 20, 20, 12, 3, 3, 2, 2, 1, 1, 0}, {"edge", 2, 3, 33, 17, 16, 3, 3, 2, 2, 1, 1, 0},
        {"edge", 3, 20, 7, 9, 24, 1, 1, 1, 1, 0, 0, 0}, {"edge", 4, 9, 11, 13, 8, 5, 5, 1, 1, 2, 2, 0}, {"edge", 5, 16, 12, 12, 8, 1, 1, 2, 2, 0, 0, 0},
        {"edge", 6, 8, 6, 6, 20, 3, 3, 1, 1, 0, 0, 0}, {"edge", 7, 17, 5, 5, 36, 3, 3, 1, 1, 1, 1, 0}, {"edge", 8, 64, 3, 3, 64, 3, 3, 2, 2, 1, 1, 0},
        {"edge", 9, 5, 9, 31, 7, 3, 1, 1, 2, 1, 0, 0}};
    const int nprof = (int)N_CONV_SHAPES, nedge = (int)(sizeof edge / sizeof edge[0]);
    size_t MX = 1 << 22;
    int8_t *in = aligned_alloc(64, MX), *w = aligned_alloc(64, MX), *o0 = aligned_alloc(64, MX), *o1 = aligned_alloc(64, MX);
    int32_t *bias = aligned_alloc(64, 1 << 16), *mult = aligned_alloc(64, 1 << 16), *shift = aligned_alloc(64, 1 << 16);
    double sum_old = 0, sum_new[4] = {0}; long mism = 0, nrun = 0;
    for (int t = 0; t < nprof + nedge; t++) {
        const conv_shape_t *c = t < nprof ? &conv_shapes[t] : &edge[t - nprof];
        if (t < nprof && strcmp(filt, "all") && strcmp(filt, c->net)) continue;
        if (t >= nprof && strcmp(filt, "all") && strcmp(filt, "edge") && strcmp(filt, c->net) && strcmp(filt, "yolov8_nano")) continue;
        const int N = (t >= nprof && (t - nprof) % 3 == 1) ? 2 : 1;
        const int OH = (c->IH + 2 * c->PH - c->KH) / c->SH + 1, OW = (c->IW + 2 * c->PW - c->KW) / c->SW + 1;
        const size_t ni = (size_t)N * c->IC * c->IH * c->IW, nw = (size_t)c->IC * c->KH * c->KW * c->OC, no = (size_t)N * c->OC * OH * OW;
        /* fresh weight / bias / requant arrays per shape: the IME kernel caches packed weights by these pointers,
         * which in a generated model are distinct const arrays */
        w = aligned_alloc(64, (nw + 63) & ~(size_t)63); bias = aligned_alloc(64, 4 * (size_t)(c->OC + 16));
        mult = aligned_alloc(64, 4 * (size_t)(c->OC + 16)); shift = aligned_alloc(64, 4 * (size_t)(c->OC + 16));
        for (size_t i = 0; i < ni; i++) in[i] = (int8_t)rnd();
        for (size_t i = 0; i < nw; i++) w[i] = (int8_t)(rnd() % 255) - 127;
        for (int o = 0; o < c->OC; o++) { bias[o] = (int32_t)(rnd() % 200001) - 100000; mult[o] = (int32_t)(0x40000000u + rnd() % 0x3fffffffu); shift[o] = (int)(rnd() % 13) - 2; }
        if (t == nprof + 7) for (int o = 0; o < c->OC; o++) shift[o] = (o % 3 == 0) ? -3 : 31;   /* extreme shifts */
        const int amin = (t % 5 == 2) ? -100 : -128, amax = (t % 7 == 3) ? 90 : 127, ooff = (t % 4 == 1) ? 3 : 0;
        double to;
        {
            double ts[64]; int r = reps > 64 ? 64 : reps;
            old_conv2d_s8_pc(in, w, bias, o0, N, c->IC, c->IH, c->IW, c->OC, c->KH, c->KW, c->SH, c->SW, c->PH, c->PW, 0, 0, ooff, mult, shift, amin, amax);
            for (int i = 0; i < r; i++) { double t0 = now(); old_conv2d_s8_pc(in, w, bias, o0, N, c->IC, c->IH, c->IW, c->OC, c->KH, c->KW, c->SH, c->SW, c->PH, c->PW, 0, 0, ooff, mult, shift, amin, amax); ts[i] = now() - t0; }
            qsort(ts, r, sizeof(double), dcmp); to = ts[r / 2] * 1e6;
        }
        printf("SHAPE %-14s %3d IC%4d %3dx%-3d OC%4d %dx%d s%d p%d N%d | old %8.1f us", c->net, c->id, c->IC, c->IH, c->IW, c->OC, c->KH, c->KW, c->SH, c->PH, N, to);
        if (t < nprof) sum_old += to;
        for (int k = 0; k < nc; k++) {
            memset(o1, 0x5a, no);
            cand[k].f(in, w, bias, o1, N, c->IC, c->IH, c->IW, c->OC, c->KH, c->KW, c->SH, c->SW, c->PH, c->PW, 0, 0, ooff, mult, shift, amin, amax);
            size_t bad = 0, first = 0; for (size_t i = 0; i < no; i++) if (o0[i] != o1[i]) { if (!bad) first = i; bad++; }
            double ts[64]; int r = reps > 64 ? 64 : reps;
#ifdef MB_IFP_PROF
            memset(mb_ifp_prof, 0, sizeof mb_ifp_prof);
#endif
            for (int i = 0; i < r; i++) { double t0 = now(); cand[k].f(in, w, bias, o1, N, c->IC, c->IH, c->IW, c->OC, c->KH, c->KW, c->SH, c->SW, c->PH, c->PW, 0, 0, ooff, mult, shift, amin, amax); ts[i] = now() - t0; }
            qsort(ts, r, sizeof(double), dcmp); double tn = ts[r / 2] * 1e6;
            if (t < nprof) sum_new[k] += tn;
            const double mac = (double)N * c->OC * OH * OW * c->IC * c->KH * c->KW;
            printf(" | %s %8.1f us (%5.2fx, %6.1f GMAC/s)%s", cand[k].k, tn, to / tn, mac / tn / 1e3, bad ? " MISMATCH" : "");
#ifdef MB_IFP_PROF
            if (!strcmp(cand[k].k, "ime") && mb_ifp_prof[3]) printf(" [pack %.1f main %.1f compact %.1f us]", mb_ifp_prof[0] / 24.0 / mb_ifp_prof[3] * N, mb_ifp_prof[1] / 24.0 / mb_ifp_prof[3] * N, mb_ifp_prof[2] / 24.0 / mb_ifp_prof[3] * N);
#endif
            if (bad) { mism++; printf(" [%zu/%zu first %zu old %d new %d]", bad, no, first, o0[first], o1[first]); }
        }
        printf("\n"); nrun++;
    }
    printf("SUM profiled shapes: old %.1f us", sum_old);
    for (int k = 0; k < nc; k++) printf(" | %s %.1f us (%.2fx)", cand[k].k, sum_new[k], sum_old / sum_new[k]);
    printf("\nRESULT shapes %ld mismatches %ld\n", nrun, mism);
    return mism != 0;
}
