/* c6bench.c (idle-opt K1, session 4): the IC-blocked 1x1 (mb_cf16_kb1x1, ModelBlaster kernel file) vs the deployed
 * flat path (mb_cf16_body) on every FastDepth fp16 1x1 shape; byte-for-byte check against the deployed output.
 *   c6bench CPU ITERS [shape index ...] */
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
/* K3: an A100 CPU (8-15) is reachable only after the thread registers with /proc/set_ai_thread */
static void ai_reg(int cpu) { if (cpu < 8) return; FILE *f = fopen("/proc/set_ai_thread", "w"); if (f) { fprintf(f, "%ld\n", (long)syscall(SYS_gettid)); fclose(f); } }
#include "rvv_f16_conv2d_f16_ow_vec.c"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
typedef struct { int IC, OC, H; const char *nm; } shp;
int main(int argc, char **argv)
{
    ai_reg(atoi(argv[1])); cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs);
    if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]);
    shp S[] = {{1280, 512, 14, "dec1.3"}, {512, 256, 28, "dec2.3"}, {256, 128, 56, "dec3.3"}, {128, 64, 112, "dec4.3"}, {64, 32, 224, "dec5.3"},
               {576, 96, 14, "enc12/13.2"}, {576, 160, 7, "enc14.2"}, {160, 960, 7, "enc15-17.0"}, {960, 160, 7, "enc15/16.2"},
               {960, 320, 7, "enc17.2"}, {96, 512, 14, "skip0"}, {32, 256, 28, "skip1"}, {24, 128, 56, "skip2"}, {16, 64, 112, "skip3"},
               {32, 16, 112, "enc1.1"}, {32, 1, 224, "head"}};
    const int NS = sizeof S / sizeof S[0];
    int sel[32], ns = 0; for (int i = 3; i < argc && ns < 32; i++) sel[ns++] = atoi(argv[i]); if (!ns) for (int i = 0; i < NS; i++) sel[ns++] = i;
    for (int q = 0; q < ns; q++) {
        const int si = sel[q]; const int IC = S[si].IC, OC = S[si].OC, H = S[si].H; const size_t P = (size_t)H * H;
        _Float16 *x = aligned_alloc(65536, IC * P * 2 + 65536), *w = aligned_alloc(65536, (size_t)OC * IC * 2 + 65536), *b = aligned_alloc(64, OC * 2 + 64);
        _Float16 *y0 = aligned_alloc(65536, OC * P * 2 + 65536), *y1 = aligned_alloc(65536, OC * P * 2 + 65536);
        uint32_t r = 12345 + si;
        for (size_t i = 0; i < IC * P; i++) { r = r * 1664525u + 1013904223u; x[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 900.0f); }
        for (size_t i = 0; i < (size_t)OC * IC; i++) { r = r * 1664525u + 1013904223u; w[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 9000.0f); }
        for (int i = 0; i < OC; i++) b[i] = (_Float16)(i * 0.01f);
        const double mac = (double)IC * OC * P;
        double best = 1e9;
        for (int it = 0; it < iters; it++) { double t = now(); mb_cf16_body(x, w, b, y0, 1, IC, H, H, OC, 1, 1, 1, 1, 0, 0, 1, 1); t = now() - t; if (t < best) best = t; }
        const double tdep = best;
        printf("SHAPE %-11s IC %4d OC %4d HW %3d: deployed %8.3f ms (%.2f GMAC/s)\n", S[si].nm, IC, OC, H, best * 1e3, mac / best * 1e-9);
        const int KBs[] = {128, 256, 512, 100000};
        for (int ki = 0; ki < 4; ki++) for (int pfw = 0; pfw < 2; pfw++) {
            if (KBs[ki] > IC && ki < 3 && KBs[ki] != 128) continue;
            best = 1e9;
            for (int it = 0; it < iters; it++) { memset(y1, 0x55, OC * P * 2); double t = now(); mb_cf16_kb1x1(x, w, b, y1, 1, IC, OC, P, KBs[ki], pfw, 1); t = now() - t; if (t < best) best = t; }
            printf("   kb %5d pfw %d: %8.3f ms (%.2f GMAC/s) %+6.1f %% %s\n", KBs[ki] > IC ? IC : KBs[ki], pfw, best * 1e3, mac / best * 1e-9, (best / tdep - 1) * 100,
                   memcmp(y0, y1, OC * P * 2) ? "DIFF" : "SAME");
        }
        /* no-bias case once (bias NULL) at KB 256 */
        mb_cf16_body(x, w, NULL, y0, 1, IC, H, H, OC, 1, 1, 1, 1, 0, 0, 1, 1); memset(y1, 0x55, OC * P * 2); mb_cf16_kb1x1(x, w, NULL, y1, 1, IC, OC, P, 256, 1, 1);
        printf("   nobias kb 256: %s\n", memcmp(y0, y1, OC * P * 2) ? "DIFF" : "SAME");
        free(x); free(w); free(b); free(y0); free(y1);
    }
    return 0;
}
