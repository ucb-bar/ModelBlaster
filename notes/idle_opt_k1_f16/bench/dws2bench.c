/* dws2bench.c (idle-opt, session 4): 3x3 stride-2 depthwise (FastDepth encoder.2/4/7/14) - deployed kernel vs mb_dw3s2
 * (c4/dws2.c), byte for byte.   dws2bench CPU ITERS */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <riscv_vector.h>
#include "rvv_f16_depthwise_conv2d_f16_ow_vec.c"
#include "../c4/dws2.c"
static void ai_reg(int cpu) { if (cpu < 8) return; FILE *f = fopen("/proc/set_ai_thread", "w"); if (f) { fprintf(f, "%ld\n", (long)syscall(SYS_gettid)); fclose(f); } }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv)
{
    ai_reg(atoi(argv[1])); cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs); if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]); setvbuf(stdout, NULL, _IOLBF, 0);
    struct { int C, H; } S[] = {{96, 112}, {144, 56}, {192, 28}, {576, 14}, {8, 6}, {3, 130}, {2, 300}};
    for (int si = 0; si < 7; si++) {
        const int C = S[si].C, H = S[si].H, O = H / 2; const size_t in_n = (size_t)C * H * H, out_n = (size_t)C * O * O;
        _Float16 *x = aligned_alloc(65536, in_n * 2 + 65536), *w = aligned_alloc(64, C * 18 + 64), *b = aligned_alloc(64, C * 2 + 64);
        _Float16 *y0 = aligned_alloc(65536, out_n * 2 + 65536), *y1 = aligned_alloc(65536, out_n * 2 + 65536);
        uint32_t r = 777 + si;
        for (size_t i = 0; i < in_n; i++) { r = r * 1664525u + 1013904223u; x[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 300.0f); }
        for (int i = 0; i < C * 9; i++) { r = r * 1664525u + 1013904223u; w[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 1000.0f); }
        for (int i = 0; i < C; i++) b[i] = (_Float16)((i % 7) * -0.25f);
        double b0 = 1e9, b1 = 1e9;
        for (int it = 0; it < iters; it++) {
            double t = now(); kernel_depthwise_conv2d_f16(x, w, b, y0, 1, C, H, H, C, 3, 3, 2, 2, 1, 1); t = now() - t; if (t < b0) b0 = t;
            memset(y1, 0x33, out_n * 2); t = now(); mb_dw3s2(x, w, b, y1, C, H, H); t = now() - t; if (t < b1) b1 = t;
        }
        int same = !memcmp(y0, y1, out_n * 2);
        kernel_depthwise_conv2d_f16(x, w, NULL, y0, 1, C, H, H, C, 3, 3, 2, 2, 1, 1); mb_dw3s2(x, w, NULL, y1, C, H, H);
        printf("dw3 s2 C %4d %3d -> %3d: deployed %7.3f ms  new %7.3f ms  %+6.1f %%  %s%s\n", C, H, O, b0 * 1e3, b1 * 1e3, (b1 / b0 - 1) * 100,
               same ? "SAME" : "DIFF", memcmp(y0, y1, out_n * 2) ? " (nobias DIFF)" : "");
        free(x); free(w); free(b); free(y0); free(y1);
    }
    fflush(stdout); _exit(0);   /* K3 A100: this binary segfaulted after main returned (all canaries intact) */
}
