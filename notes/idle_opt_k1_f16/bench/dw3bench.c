/* dw3bench.c (idle-opt, session 5): 3x3 stride-1 pad-1 "same" depthwise, OW > 32 (FastDepth encoder.1 32 @112^2, encoder.3
 * 144 @56^2): deployed kernel (mb_dw_2row) vs the dw3t.h variants, byte for byte (with and without bias).  dw3bench CPU ITERS [MASK] */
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
#define NAME dw3_rm4t
#define L m4
#define H m2
#define BN 8
#define G 0
#define SL 0
#define IL 1
#define BAND 32
#define PF 64
#include "dw3t.h"
#define NAME dw3_rm4t2
#define L m4
#define H m2
#define BN 8
#define G 0
#define SL 0
#define IL 2
#define BAND 32
#define PF 64
#include "dw3t.h"
#define NAME dw3_rm8t2
#define L m8
#define H m4
#define BN 4
#define G 0
#define SL 0
#define IL 2
#define BAND 32
#define PF 64
#include "dw3t.h"
#define NAME dw3_rm8t2w
#define L m8
#define H m4
#define BN 4
#define G 0
#define SL 0
#define IL 2
#define BAND 32
#define PF 96
#include "dw3t.h"
#define NAME dw3_g2m8t
#define L m8
#define H m4
#define BN 4
#define G 2
#define SL 0
#define IL 0
#define BAND 0
#define PF 64
#include "dw3t.h"
#define NAME dw3_g2m8tw
#define L m8
#define H m4
#define BN 4
#define G 2
#define SL 0
#define IL 0
#define BAND 0
#define PF 96
#include "dw3t.h"
#define NAME dw3_g4m4t
#define L m4
#define H m2
#define BN 8
#define G 4
#define SL 0
#define IL 0
#define BAND 0
#define PF 64
#include "dw3t.h"
#define NAME dw3_g4m4tw
#define L m4
#define H m2
#define BN 8
#define G 4
#define SL 0
#define IL 0
#define BAND 0
#define PF 96
#include "dw3t.h"
#define NAME dw3_rm4tw
#define L m4
#define H m2
#define BN 8
#define G 0
#define SL 0
#define IL 1
#define BAND 32
#define PF 96
#include "dw3t.h"
/* diagnostics: rm4ib per channel with the input (dI) or the output (dO) plane shared by all channels (cache-resident) */
__attribute__((noinline)) static void dw3_dI(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int Hh, int W)
{ for (int c = 0; c < C; c++) dw3_rm4t(in, w + 9 * c, bias ? bias + c : 0, out + (size_t)c * Hh * W, 1, Hh, W); }
__attribute__((noinline)) static void dw3_dO(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int Hh, int W)
{ for (int c = 0; c < C; c++) dw3_rm4t(in + (size_t)c * Hh * W, w + 9 * c, bias ? bias + c : 0, out, 1, Hh, W); }
__attribute__((noinline)) static void dw3_dIO(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int Hh, int W)
{ for (int c = 0; c < C; c++) dw3_rm4t(in, w + 9 * c, bias ? bias + c : 0, out, 1, Hh, W); }
__attribute__((noinline)) static void dw3_copy(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int Hh, int W)
{ (void)w; (void)bias; size_t n = (size_t)C * Hh * W; for (size_t i = 0; i < n;) { size_t vl = __riscv_vsetvl_e16m4(n - i); __riscv_vse16_v_f16m4(out + i, __riscv_vle16_v_f16m4(in + i, vl), vl); i += vl; } }
__attribute__((noinline)) static void dw3_rd(const _Float16 *in, const _Float16 *w, const _Float16 *bias, _Float16 *out, int C, int Hh, int W)
{ (void)w; (void)bias; size_t n = (size_t)C * Hh * W; vfloat16m4_t a = __riscv_vfmv_v_f_f16m4(0, 64); for (size_t i = 0; i < n;) { size_t vl = __riscv_vsetvl_e16m4(n - i); a = __riscv_vfadd_vv_f16m4_tu(a, a, __riscv_vle16_v_f16m4(in + i, vl), vl); i += vl; } __riscv_vse16_v_f16m4(out, a, 64); }
typedef void (*fn_t)(const _Float16 *, const _Float16 *, const _Float16 *, _Float16 *, int, int, int);
static const struct { const char *n; fn_t f; } V[] = {{"rm4t", dw3_rm4t}, {"rm4t2", dw3_rm4t2}, {"rm8t2", dw3_rm8t2}, {"rm8t2w", dw3_rm8t2w}, {"g2m8t", dw3_g2m8t}, {"g2m8tw", dw3_g2m8tw}, {"g4m4t", dw3_g4m4t}, {"g4m4tw", dw3_g4m4tw}, {"rm4tw", dw3_rm4tw}, {"dI", dw3_dI}, {"dO", dw3_dO}, {"dIO", dw3_dIO}, {"copy", dw3_copy}, {"rd", dw3_rd}};
#define NV ((int)(sizeof V / sizeof V[0]))
static void ai_reg(int cpu) { if (cpu < 8) return; FILE *f = fopen("/proc/set_ai_thread", "w"); if (f) { fprintf(f, "%ld\n", (long)syscall(SYS_gettid)); fclose(f); } }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv)
{
    ai_reg(atoi(argv[1])); cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs); if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]); const unsigned vmask = argc > 3 ? (unsigned)strtoul(argv[3], 0, 0) : ~0u; setvbuf(stdout, NULL, _IOLBF, 0);
    struct { int C, Hh, W; } S[] = {{32, 112, 112}, {144, 56, 56}, {3, 33, 33}, {2, 1, 40}, {2, 2, 65}, {4, 17, 70}, {3, 13, 97}, {2, 8, 64}, {5, 9, 129}, {2, 300, 300}, {16, 56, 56}, {4, 112, 112}, {192, 28, 28}, {384, 14, 14}, {960, 7, 7}, {576, 14, 14}};
    const int NS = (int)(sizeof S / sizeof S[0]);
    int bad = 0;
    for (int si = 0; si < NS; si++) {
        const int C = S[si].C, Hh = S[si].Hh, W = S[si].W; const size_t n = (size_t)C * Hh * W;
        _Float16 *x = aligned_alloc(65536, n * 2 + 65536), *w = aligned_alloc(64, C * 18 + 64), *b = aligned_alloc(64, C * 2 + 64);
        _Float16 *y0 = aligned_alloc(65536, n * 2 + 65536), *y1 = aligned_alloc(65536, n * 2 + 65536);
        uint32_t r = 4242 + si;
        for (size_t i = 0; i < n; i++) { r = r * 1664525u + 1013904223u; x[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 300.0f); }
        for (int i = 0; i < C * 9; i++) { r = r * 1664525u + 1013904223u; w[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 1000.0f); }
        for (int i = 0; i < C; i++) b[i] = (_Float16)((i % 7) * -0.25f);
        double b0 = 1e9;
        b0 = 1e9;
        for (int it = 0; it < iters; it++) { double t = now(); kernel_depthwise_conv2d_f16(x, w, b, y0, 1, C, Hh, W, C, 3, 3, 1, 1, 1, 1); t = now() - t; if (t < b0) b0 = t; }
        printf("dw3 s1 C %4d %3dx%3d: deployed %7.3f ms (%.2f GMAC/s)\n", C, Hh, W, b0 * 1e3, 9.0 * n / b0 * 1e-9);
        for (int v = 0; v < NV; v++) {
            if (!(vmask >> v & 1)) continue;
            double b1 = 1e9;
            for (int it = 0; it < iters; it++) { memset(y1, 0x33, n * 2); double t = now(); V[v].f(x, w, b, y1, C, Hh, W); t = now() - t; if (t < b1) b1 = t; }
            int same = !memcmp(y0, y1, n * 2);
            _Float16 *z0 = aligned_alloc(65536, n * 2 + 65536);
            kernel_depthwise_conv2d_f16(x, w, NULL, z0, 1, C, Hh, W, C, 3, 3, 1, 1, 1, 1); memset(y1, 0x33, n * 2); V[v].f(x, w, NULL, y1, C, Hh, W);
            int same2 = !memcmp(z0, y1, n * 2); free(z0);
            if ((!same || !same2) && v < NV - 5) bad++;
            printf("   %-6s %7.3f ms  %+6.1f %%  %.2f GMAC/s  %s%s\n", V[v].n, b1 * 1e3, (b1 / b0 - 1) * 100, 9.0 * n / b1 * 1e-9,
                   same ? "SAME" : "DIFF", same2 ? "" : " (nobias DIFF)");
        }
        free(x); free(w); free(b); free(y0); free(y1);
    }
    printf("BAD %d\n", bad);
    fflush(stdout); _exit(0);
}
