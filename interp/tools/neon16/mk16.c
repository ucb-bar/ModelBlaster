/* mk16: A78C / A55 fp16 FMLA ceilings next to SDOT / fp32 FMLA, and the kern_neon.c binary16 GEMM tiles (--neon-h16
 * modes) from L1 and in a whole linear (one thread). Build (garden): clang --target=aarch64-linux-gnu -O2
 * -ffp-contract=off -march=armv8.2-a+dotprod+fp16 -mcpu=cortex-a78 -I ../../src -I ../../../runtime -c mk16.c &&
 * aarch64-linux-gnu-gcc-10 -static -o mk16 mk16.o -lm -lpthread. Run pinned: taskset -c N ./mk16 */
#define _GNU_SOURCE
#include "../../src/kern_neon.c"
#include <sched.h>
#include <time.h>
__thread void *mbpi_cur_team;
int k3_check_on;
int mbpi_team_size(void *t) { (void)t; return 1; }
int mbpi_pool_size(void) { return 1; }
void mbpi_parallel(int64_t n, int64_t grain, mbpi_range_fn fn, void *ctx) { (void)grain; fn(ctx, 0, n, 0); }
void mbpi_ref_run(mbpi_graph *g, mbpi_op *op) { (void)g; (void)op; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double freq_ghz(void)
{
    char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", sched_getcpu());
    FILE *f = fopen(p, "r"); long k = 0; if (f) { if (fscanf(f, "%ld", &k) != 1) k = 0; fclose(f); } return k / 1e6;
}
static double F;
static void rep(const char *what, double macs, double t)
{
    printf("cpu%d %-34s MAC/ns %6.2f  MAC/cycle %5.2f  (%.2f GHz)\n", sched_getcpu(), what, macs / t / 1e9, macs / t / 1e9 / F, F);
}
int main(int argc, char **argv)
{
    const long IT = argc > 1 ? atol(argv[1]) : 20000000;
    { double t0 = now(); volatile double x = 1; while (now() - t0 < 0.4) x = x * 1.0000001; }
    F = freq_ghz();
    { /* SDOT reg-only */
        int32x4_t acc[24]; int8x16_t x = vdupq_n_s8(1), y = vdupq_n_s8(2);
        for (int i = 0; i < 24; i++) acc[i] = vdupq_n_s32(i);
        double t0 = now();
        for (long i = 0; i < IT; i++) {
#pragma GCC unroll 24
            for (int r = 0; r < 24; r++) acc[r] = vdotq_s32(acc[r], x, y);
            __asm__ volatile("" : "+w"(acc[0]), "+w"(acc[5]), "+w"(acc[11]), "+w"(acc[17]), "+w"(acc[23]));
        }
        double t = now() - t0; int s = 0; for (int i = 0; i < 24; i++) s += vgetq_lane_s32(acc[i], 0);
        rep(s ? "int8 SDOT reg-only" : "int8 SDOT reg-only ", 16.0 * 24 * IT, t);
    }
    { /* fp32 FMLA reg-only */
        float32x4_t acc[24]; float32x4_t x = vdupq_n_f32(1.0001f), y = vdupq_n_f32(0.9999f);
        __asm__ volatile("" : "+w"(x), "+w"(y));
        for (int i = 0; i < 24; i++) acc[i] = vdupq_n_f32(i);
        double t0 = now();
        for (long i = 0; i < IT; i++) {
#pragma GCC unroll 24
            for (int r = 0; r < 24; r++) acc[r] = vfmaq_f32(acc[r], x, y);
            __asm__ volatile("" : "+w"(acc[0]), "+w"(acc[5]), "+w"(acc[11]), "+w"(acc[17]), "+w"(acc[23]));
        }
        double t = now() - t0; float s = 0; for (int i = 0; i < 24; i++) s += vgetq_lane_f32(acc[i], 0);
        rep(s > -1 ? "fp32 FMLA .4s reg-only" : "x", 4.0 * 24 * IT, t);
    }
    { /* fp16 FMLA reg-only (vector) */
        float16x8_t acc[24]; float16x8_t x = vdupq_n_f16(1.0f), y = vdupq_n_f16(0.0f);
        __asm__ volatile("" : "+w"(x), "+w"(y));
        for (int i = 0; i < 24; i++) acc[i] = vdupq_n_f16(i);
        double t0 = now();
        for (long i = 0; i < IT; i++) {
#pragma GCC unroll 24
            for (int r = 0; r < 24; r++) acc[r] = vfmaq_f16(acc[r], x, y);
            __asm__ volatile("" : "+w"(acc[0]), "+w"(acc[5]), "+w"(acc[11]), "+w"(acc[17]), "+w"(acc[23]));
        }
        double t = now() - t0; float s = 0; for (int i = 0; i < 24; i++) s += (float)vgetq_lane_f16(acc[i], 0);
        rep(s > -1 ? "fp16 FMLA .8h reg-only" : "x", 8.0 * 24 * IT, t);
    }
    { /* fp16 FMLA by element reg-only */
        float16x8_t acc[24]; float16x8_t x = vdupq_n_f16(1.0f), y = vdupq_n_f16(0.0f);
        __asm__ volatile("" : "+w"(x), "+w"(y));
        for (int i = 0; i < 24; i++) acc[i] = vdupq_n_f16(i);
        double t0 = now();
        for (long i = 0; i < IT; i++) {
#pragma GCC unroll 24
            for (int r = 0; r < 24; r++) acc[r] = vfmaq_laneq_f16(acc[r], x, y, 3);
            __asm__ volatile("" : "+w"(acc[0]), "+w"(acc[5]), "+w"(acc[11]), "+w"(acc[17]), "+w"(acc[23]));
        }
        double t = now() - t0; float s = 0; for (int i = 0; i < 24; i++) s += (float)vgetq_lane_f16(acc[i], 0);
        rep(s > -1 ? "fp16 FMLA .8h by-element reg-only" : "x", 8.0 * 24 * IT, t);
    }
    /* binary16 GEMM tiles from L1: 8 rows x 16 cols, K = 256 */
    const int64_t K = 256;
    uint16_t *a = amalloc(8 * K * 2), *bw = amalloc(HN * K * 2);
    for (int64_t i = 0; i < 8 * K; i++) { __fp16 h = (__fp16)(((i * 37) % 101) * 0.01f - 0.5f); memcpy(a + i, &h, 2); }
    for (int64_t i = 0; i < HN * K; i++) { __fp16 h = (__fp16)(((i * 53) % 97) * 0.01f - 0.48f); memcpy(bw + i, &h, 2); }
    hlin_t L = {(__fp16 *)bw, amalloc(HN * 4), HN, HN, K, 32, 1};
    memset(L.bias, 0, HN * 4);
    __fp16 *y = amalloc(8 * HN * 2);
    hlin_run_t c = {(const __fp16 *)a, y, &L, 8, 8, 1};
    const int modes[5] = {1, 2, 2, 2, 3}, kbs[5] = {0, 32, 64, 128, 0};
    for (int mi = 0; mi < 5; mi++) {
        L.mode = modes[mi]; L.kb = kbs[mi] ? kbs[mi] : 32;
        const long it = (long)(4e8 / (8 * HN * K)) + 1; double t0 = now();
        for (long i = 0; i < it; i++) { htile(&c, 0, 0, 8); __asm__ volatile("" :: "r"(y) : "memory"); }
        char w[64]; snprintf(w, sizeof w, "htile 8x16 K=256 mode %d kb %d", L.mode, (int)L.kb);
        rep(w, 8.0 * HN * K * it, now() - t0);
    }
    /* whole linears, one thread: M x K x N with weights cycling over NB copies (cold: > L3) */
    const int64_t shp[3][3] = {{16, 256, 256}, {16, 1024, 256}, {16, 256, 1024}};
    for (int si = 0; si < 3; si++) {
        const int64_t M = shp[si][0], KK = shp[si][1], N = shp[si][2];
        for (int cold = 0; cold < 2; cold++) {
            const int NB = cold ? 24 : 1;
            hlin_t *Ls = calloc(NB, sizeof *Ls);
            for (int bI = 0; bI < NB; bI++) {
                Ls[bI].K = KK; Ls[bI].N = N; Ls[bI].Np = N; Ls[bI].bias = amalloc(N * 4); memset(Ls[bI].bias, 0, N * 4);
                Ls[bI].bp = amalloc(KK * N * 2); memset(Ls[bI].bp, 0x2c, KK * N * 2);
            }
            __fp16 *A = amalloc(M * KK * 2), *Y = amalloc(M * N * 2); memset(A, 0x2c, M * KK * 2);
            for (int mi = 0; mi < 5; mi++) {
                const long it = (long)(2e8 / (M * N * KK)) * NB / NB + 8; double t0 = now();
                for (long i = 0; i < it; i++) {
                    hlin_t *Lb = &Ls[i % NB]; Lb->mode = modes[mi]; Lb->kb = kbs[mi] ? kbs[mi] : 32;
                    hlin_run_t cc = {A, Y, Lb, M, M, 1};
                    hlin_range(&cc, 0, N / HN, 0);
                }
                char w[80]; snprintf(w, sizeof w, "linear %ldx%ldx%ld %s mode %d kb %d", (long)M, (long)KK, (long)N, cold ? "cold" : "warm", modes[mi], kbs[mi]);
                rep(w, (double)M * N * KK * it, now() - t0);
            }
        }
    }
    return 0;
}
