/* dw3ab.c (idle-opt, session 5): kernel_depthwise_conv2d_f16 of the working tree (3x3 s1 ring) vs HEAD 7e3dd9ce (old_dw, built
 * from c4/ow_vec_7e3dd9ce.c in its own unit), 3x3 stride-1 pad-1 shapes, byte for byte with and without bias.  dw3ab CPU ITERS */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
void kernel_depthwise_conv2d_f16(const _Float16 *, const _Float16 *, const _Float16 *, _Float16 *, int, int, int, int, int, int, int, int, int, int, int);
void old_dw(const _Float16 *, const _Float16 *, const _Float16 *, _Float16 *, int, int, int, int, int, int, int, int, int, int, int);
static void ai_reg(int cpu) { if (cpu < 8) return; FILE *f = fopen("/proc/set_ai_thread", "w"); if (f) { fprintf(f, "%ld\n", (long)syscall(SYS_gettid)); fclose(f); } }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv)
{
    ai_reg(atoi(argv[1])); cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs); if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]); setvbuf(stdout, NULL, _IOLBF, 0);
    struct { int C, Hh, W; } S[] = {{32, 112, 112}, {144, 56, 56}, {192, 28, 28}, {384, 14, 14}, {576, 14, 14}, {960, 7, 7},
        {8, 20, 15}, {8, 20, 16}, {8, 20, 20}, {8, 20, 24}, {8, 20, 31}, {8, 20, 32}, {8, 20, 33}, {8, 20, 48}, {8, 20, 49}, {8, 20, 64},
        {8, 20, 65}, {8, 20, 96}, {8, 20, 97}, {8, 20, 128}, {8, 20, 129}, {8, 20, 192}, {8, 20, 256}, {8, 20, 257},
        {2, 1, 40}, {2, 2, 65}, {2, 3, 50}, {3, 200, 170}, {2, 65, 300}, {2, 300, 300}, {1, 97, 513}};
    const int NS = (int)(sizeof S / sizeof S[0]); int bad = 0;
    for (int si = 0; si < NS; si++) {
        const int C = S[si].C, Hh = S[si].Hh, W = S[si].W; const size_t n = (size_t)C * Hh * W;
        _Float16 *x = aligned_alloc(65536, n * 2 + 65536), *w = aligned_alloc(64, C * 18 + 64), *b = aligned_alloc(64, C * 2 + 64);
        _Float16 *y0 = aligned_alloc(65536, n * 2 + 65536), *y1 = aligned_alloc(65536, n * 2 + 65536);
        uint32_t r = 99 + si;
        for (size_t i = 0; i < n; i++) { r = r * 1664525u + 1013904223u; x[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 300.0f); }
        for (int i = 0; i < C * 9; i++) { r = r * 1664525u + 1013904223u; w[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 1000.0f); }
        for (int i = 0; i < C; i++) b[i] = (_Float16)((i % 7) * -0.25f);
        if (si == 0) x[5] = (_Float16)0.0f, w[0] = (_Float16)-0.0f;   /* signed zeros in play */
        double t0 = 1e9, t1 = 1e9;
        for (int it = 0; it < iters; it++) {
            double t = now(); old_dw(x, w, b, y0, 1, C, Hh, W, C, 3, 3, 1, 1, 1, 1); t = now() - t; if (t < t0) t0 = t;
            memset(y1, 0x33, n * 2); t = now(); kernel_depthwise_conv2d_f16(x, w, b, y1, 1, C, Hh, W, C, 3, 3, 1, 1, 1, 1); t = now() - t; if (t < t1) t1 = t;
        }
        int same = !memcmp(y0, y1, n * 2);
        old_dw(x, w, NULL, y0, 1, C, Hh, W, C, 3, 3, 1, 1, 1, 1); memset(y1, 0x55, n * 2); kernel_depthwise_conv2d_f16(x, w, NULL, y1, 1, C, Hh, W, C, 3, 3, 1, 1, 1, 1);
        int same2 = !memcmp(y0, y1, n * 2); if (!same || !same2) bad++;
        printf("dw3 s1 C %4d %3dx%3d: old %8.3f ms  new %8.3f ms  %+6.1f %%  %.2f GMAC/s  %s%s\n", C, Hh, W, t0 * 1e3, t1 * 1e3, (t1 / t0 - 1) * 100,
               9.0 * n / t1 * 1e-9, same ? "SAME" : "DIFF", same2 ? "" : " (nobias DIFF)");
        free(x); free(w); free(b); free(y0); free(y1);
    }
    printf("BAD %d\n", bad); fflush(stdout); _exit(0);
}
