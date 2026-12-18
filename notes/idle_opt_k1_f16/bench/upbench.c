/* upbench.c (idle-opt K1, session 4): fp16 nearest upsample x2 (FastDepth decoder 'up' ops). deployed = per-row
 * indexed gather (vluxei16) + row copy; dup = for scale 2, one unit-stride load of the input row, each u16 widened to
 * u32 times 0x10001 (= the value in both halves) and stored as 2x u16 to both output rows (no gather, no reload).
 * Pure data movement: compared byte for byte.   upbench CPU ITERS */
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
#include "rvv_f16_upsample_nearest_f16_direct.c"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void up2_dup(const _Float16 *input, _Float16 *output, int N, int C, int IH, int IW, int lm)
{
    const int OW = IW * 2; const size_t planes = (size_t)N * C;
    for (size_t p = 0; p < planes; p++) {
        const uint16_t *ip = (const uint16_t *)input + p * (size_t)IH * IW;
        uint32_t *op = (uint32_t *)((uint16_t *)output + p * (size_t)IH * 2 * OW);
        for (int ih = 0; ih < IH; ih++) {
            const uint16_t *ir = ip + (size_t)ih * IW; uint32_t *r0 = op + (size_t)ih * OW, *r1 = r0 + IW;
            size_t vl;
            if (lm == 4) for (int iw = 0; iw < IW; iw += (int)vl) {
                vl = __riscv_vsetvl_e16m4((size_t)(IW - iw));
                vuint32m8_t z = __riscv_vzext_vf2_u32m8(__riscv_vle16_v_u16m4(ir + iw, vl), vl); vuint32m8_t d = __riscv_vor_vv_u32m8(z, __riscv_vsll_vx_u32m8(z, 16, vl), vl);
                __riscv_vse32_v_u32m8(r0 + iw, d, vl); __riscv_vse32_v_u32m8(r1 + iw, d, vl);
            } else for (int iw = 0; iw < IW; iw += (int)vl) {
                vl = __riscv_vsetvl_e16m2((size_t)(IW - iw));
                vuint32m4_t z = __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(ir + iw, vl), vl); vuint32m4_t d = __riscv_vor_vv_u32m4(z, __riscv_vsll_vx_u32m4(z, 16, vl), vl);
                __riscv_vse32_v_u32m4(r0 + iw, d, vl); __riscv_vse32_v_u32m4(r1 + iw, d, vl);
            }
        }
    }
}
/* whole-plane form for small planes: rows are contiguous, so a plane of IH rows is one run; widen in chunks and
 * store each chunk's rows twice (needs row-aligned chunks: process row by row inside a vector of whole rows) */
static void up2_seg(const _Float16 *input, _Float16 *output, int N, int C, int IH, int IW)
{
    const int OW = IW * 2; const size_t planes = (size_t)N * C;
    for (size_t p = 0; p < planes; p++) {
        const uint16_t *ip = (const uint16_t *)input + p * (size_t)IH * IW;
        uint16_t *op = (uint16_t *)output + p * (size_t)IH * 2 * OW;
        for (int ih = 0; ih < IH; ih++) {
            const uint16_t *ir = ip + (size_t)ih * IW; uint16_t *r0 = op + (size_t)ih * 2 * OW, *r1 = r0 + OW;
            size_t vl;
            for (int iw = 0; iw < IW; iw += (int)vl) {
                vl = __riscv_vsetvl_e16m4((size_t)(IW - iw));
                vuint16m4_t v = __riscv_vle16_v_u16m4(ir + iw, vl);
                vuint16m4x2_t t = __riscv_vcreate_v_u16m4x2(v, v);
                __riscv_vsseg2e16_v_u16m4x2(r0 + 2 * iw, t, vl); __riscv_vsseg2e16_v_u16m4x2(r1 + 2 * iw, t, vl);
            }
        }
    }
}
int main(int argc, char **argv)
{
    ai_reg(atoi(argv[1])); cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs); if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]);
    struct { int C, H; } S[] = {{1280, 7}, {512, 14}, {256, 28}, {128, 56}, {64, 112}};
    for (int si = 0; si < 5; si++) {
        const int C = S[si].C, H = S[si].H; const size_t in_n = (size_t)C * H * H, out_n = in_n * 4;
        _Float16 *x = aligned_alloc(65536, in_n * 2 + 65536), *y0 = aligned_alloc(65536, out_n * 2 + 65536), *y1 = aligned_alloc(65536, out_n * 2 + 65536);
        for (size_t i = 0; i < in_n; i++) ((uint16_t *)x)[i] = (uint16_t)(i * 2654435761u >> 7);
        double best = 1e9;
        for (int it = 0; it < iters; it++) { double t = now(); kernel_upsample_nearest_f16(x, y0, 1, C, H, H, 2); t = now() - t; if (t < best) best = t; }
        const double tdep = best;
        printf("up x2 C %4d %3d -> %3d: deployed %7.3f ms (%.2f GB/s written)\n", C, H, 2 * H, best * 1e3, out_n * 2 / best * 1e-9);
        for (int lm = 2; lm <= 4; lm += 2) {
            best = 1e9;
            for (int it = 0; it < iters; it++) { memset(y1, 0x5a, out_n * 2); double t = now(); up2_dup(x, y1, 1, C, H, H, lm); t = now() - t; if (t < best) best = t; }
            printf("   dup m%d: %7.3f ms (%.2f GB/s) %+6.1f %% %s\n", lm, best * 1e3, out_n * 2 / best * 1e-9, (best / tdep - 1) * 100, memcmp(y0, y1, out_n * 2) ? "DIFF" : "SAME");
        }
        best = 1e9;
        for (int it = 0; it < iters; it++) { memset(y1, 0x5a, out_n * 2); double t = now(); up2_seg(x, y1, 1, C, H, H); t = now() - t; if (t < best) best = t; }
        printf("   seg2 m4: %7.3f ms (%.2f GB/s) %+6.1f %% %s\n", best * 1e3, out_n * 2 / best * 1e-9, (best / tdep - 1) * 100, memcmp(y0, y1, out_n * 2) ? "DIFF" : "SAME");
        best = 1e9;   /* store-bandwidth reference: memset of the output */
        for (int it = 0; it < iters; it++) { double t = now(); memset(y1, it, out_n * 2); t = now() - t; if (t < best) best = t; }
        printf("   memset ref: %7.3f ms (%.2f GB/s)\n", best * 1e3, out_n * 2 / best * 1e-9);
        free(x); free(y0); free(y1);
    }
    return 0;
}
