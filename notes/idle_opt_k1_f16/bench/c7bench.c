/* c7bench.c (idle-opt K1, session 9): IC-blocked 1x1 (mb_cf16_kb1x1) with G pixel chunks sharing each IC block (weight
 * rows reused from L1) vs the deployed flat path, byte for byte; sweep (KB, G).   c7bench CPU ITERS */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <riscv_vector.h>
#include <unistd.h>
#include <sys/syscall.h>
static void ai_reg(int cpu) { if (cpu < 8) return; FILE *f = fopen("/proc/set_ai_thread", "w"); if (f) { fprintf(f, "%ld\n", (long)syscall(SYS_gettid)); fclose(f); } }
int mb_g = 1;
#include "rvv_f16_conv2d_f16_ow_vec.c"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
typedef struct { int IC, OC, H; const char *nm; } shp;
int main(int argc, char **argv)
{
    ai_reg(atoi(argv[1])); cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs);
    if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]);
    shp S[] = {{1280, 512, 14, "dec1.3"}, {512, 256, 28, "dec2.3"}, {256, 128, 56, "dec3.3"}, {128, 64, 112, "dec4.3"},
               {576, 96, 14, "enc12/13.2"}, {96, 512, 14, "skip0"}};
    const int cfg[][2] = {{256, 1}, {128, 2}, {256, 2}, {64, 4}, {128, 4}, {32, 7}, {64, 7}};
    long bad = 0;
    for (int si = 0; si < (int)(sizeof S / sizeof S[0]); si++) {
        const int IC = S[si].IC, OC = S[si].OC, H = S[si].H; const size_t P = (size_t)H * H;
        _Float16 *x = aligned_alloc(65536, IC * P * 2 + 65536), *w = aligned_alloc(65536, (size_t)OC * IC * 2 + 65536), *b = aligned_alloc(64, OC * 2 + 64);
        _Float16 *y0 = aligned_alloc(65536, OC * P * 2 + 65536), *y1 = aligned_alloc(65536, OC * P * 2 + 65536);
        uint32_t r = 12345 + si;
        for (size_t i = 0; i < IC * P; i++) { r = r * 1664525u + 1013904223u; x[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 900.0f); }
        for (size_t i = 0; i < (size_t)OC * IC; i++) { r = r * 1664525u + 1013904223u; w[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 9000.0f); }
        for (int i = 0; i < OC; i++) b[i] = (_Float16)(i * 0.01f);
        const double mac = (double)IC * OC * P;
        double best = 1e9;
        for (int it = 0; it < iters; it++) { double t = now(); mb_cf16_body(x, w, b, y0, 1, IC, H, H, OC, 1, 1, 1, 1, 0, 0, 1, 1); t = now() - t; if (t < best) best = t; }
        printf("SHAPE %-10s IC %4d OC %4d HW %3d: flat %8.3f ms (%.2f GMAC/s)\n", S[si].nm, IC, OC, H, best * 1e3, mac / best * 1e-9);
        double base = 0;
        for (int ci = 0; ci < (int)(sizeof cfg / sizeof cfg[0]); ci++) {
            mb_g = cfg[ci][1]; double bk = 1e9;
            for (int it = 0; it < iters; it++) { memset(y1, 0x55, OC * P * 2); double t = now(); mb_cf16_kb1x1(x, w, b, y1, 1, IC, OC, P, cfg[ci][0], 1, mb_g); t = now() - t; if (t < bk) bk = t; }
            const int same = !memcmp(y0, y1, OC * P * 2); bad += !same;
            if (!ci) base = bk;
            printf("   kb %4d G %d: %8.3f ms (%.2f GMAC/s) %+6.1f %% vs G1  %s\n", cfg[ci][0], mb_g, bk * 1e3, mac / bk * 1e-9, (bk / base - 1) * 100, same ? "SAME" : "DIFF");
            mb_cf16_body(x, w, NULL, y0, 1, IC, H, H, OC, 1, 1, 1, 1, 0, 0, 1, 1); memset(y1, 0x55, OC * P * 2); mb_cf16_kb1x1(x, w, NULL, y1, 1, IC, OC, P, cfg[ci][0], 1, mb_g);
            if (memcmp(y0, y1, OC * P * 2)) { bad++; printf("   nobias DIFF\n"); }
            mb_cf16_body(x, w, b, y0, 1, IC, H, H, OC, 1, 1, 1, 1, 0, 0, 1, 1);
        }
        free(x); free(w); free(b); free(y0); free(y1);
    }
    printf("RESULT diffs %ld\n", bad);
    return bad != 0;
}
