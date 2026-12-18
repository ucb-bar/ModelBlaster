/* upbench2.c (idle-opt, session 4): the kernel file's scale-2 path (new default) vs the same file built with
 * -DMB_UPS_F16_NODUP2 (gather path), byte for byte, FastDepth shapes + odd widths; timing of both.  upbench2 CPU ITERS */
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
#define MB_UPS_F16_NODUP2
#define kernel_upsample_nearest_f16 ref_upsample
#define mb_ups_f16_off ref_off
#include "rvv_f16_upsample_nearest_f16_direct.c"
#undef MB_UPS_F16_NODUP2
#undef kernel_upsample_nearest_f16
#undef mb_ups_f16_off
#undef MB_UPS_F16_MAX_OW
#undef MB_UPS_F16_TLS
#include "rvv_f16_upsample_nearest_f16_direct.c"
static void ai_reg(int cpu) { if (cpu < 8) return; FILE *f = fopen("/proc/set_ai_thread", "w"); if (f) { fprintf(f, "%ld\n", (long)syscall(SYS_gettid)); fclose(f); } }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv)
{
    ai_reg(atoi(argv[1])); cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs); if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]);
    struct { int C, H, W; } S[] = {{1280, 7, 7}, {512, 14, 14}, {256, 28, 28}, {128, 56, 56}, {64, 112, 112}, {3, 5, 33}, {2, 3, 65}, {4, 1, 1}, {2, 7, 129}, {1, 2, 300}};
    for (int si = 0; si < 10; si++) {
        const int C = S[si].C, H = S[si].H, W = S[si].W; const size_t in_n = (size_t)C * H * W, out_n = in_n * 4;
        _Float16 *x = aligned_alloc(65536, in_n * 2 + 65536), *y0 = aligned_alloc(65536, out_n * 2 + 65536), *y1 = aligned_alloc(65536, out_n * 2 + 65536);
        for (size_t i = 0; i < in_n; i++) ((uint16_t *)x)[i] = (uint16_t)(i * 2654435761u >> 7);
        double b0 = 1e9, b1 = 1e9;
        for (int it = 0; it < iters; it++) {
            memset(y0, 0x11, out_n * 2); double t = now(); ref_upsample(x, y0, 1, C, H, W, 2); t = now() - t; if (t < b0) b0 = t;
            memset(y1, 0x22, out_n * 2); t = now(); kernel_upsample_nearest_f16(x, y1, 1, C, H, W, 2); t = now() - t; if (t < b1) b1 = t;
        }
        printf("up x2 C %4d %3dx%3d: gather %7.3f ms  new %7.3f ms  %+6.1f %%  %s\n", C, H, W, b0 * 1e3, b1 * 1e3, (b1 / b0 - 1) * 100, memcmp(y0, y1, out_n * 2) ? "DIFF" : "SAME");
        free(x); free(y0); free(y1);
    }
    return 0;
}
