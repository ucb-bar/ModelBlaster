/* imeprobe.c (k3_dconv): K3 IME fp16 (vfwmadot, f7 0x4f, f3 4 + slide) semantics and throughput of vmadot / vmadot1-3 /
 * vfwmadot / vfwmadot1-3. imeprobe CPU: pins itself (mb_place_current_thread).
 * Semantics: single-hot scans on A (fp16 1.0 at one element, B all 1.0) and on B; random trials vs models:
 *   C[i*N+j] += sum_k A[(i+s)*K+k] * B[j*K+k] over the A rows of vs1|vs1+1 slid by s, fp32 accumulation
 *   in (a) exact (double) then one rounding, (b) sequential fp32 k order, (c) fp32 products then pairwise tree;
 *   reports the max ulp error of each model. Throughput: 8 independent accumulator pairs, L1 operands in registers. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
int mb_place_current_thread(int cpu);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static size_t VB;
static uint16_t A16[512] __attribute__((aligned(128))), B16[256] __attribute__((aligned(128)));
static float C0[128] __attribute__((aligned(128))), C1[128] __attribute__((aligned(128)));
#define W(f3, f7, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n"
#define PRE "vsetvli t0, zero, e8, m1, ta, ma\n vle8.v v2, (%[a])\n add t1, %[a], %[vb]\n vle8.v v3, (t1)\n vle8.v v4, (%[b])\n" \
            "vle8.v v8, (%[ci])\n add t1, %[ci], %[vb]\n vle8.v v9, (t1)\n vsetvli t0, zero, e16, m1, ta, ma\n"
#define POST "vsetvli t0, zero, e8, m1, ta, ma\n vse8.v v8, (%[co])\n add t1, %[co], %[vb]\n vse8.v v9, (t1)\n"
#define RUN(INS) __asm__ volatile(PRE INS POST : : [a] "r"(A16), [b] "r"(B16), [ci] "r"(C0), [co] "r"(C1), [vb] "r"(VB) \
                                  : "t0", "t1", "memory", "v2", "v3", "v4", "v8", "v9")
static void fw(int s)
{
    switch (s) {
    case 0: RUN(W(4, 0x4f, 8, 2, 4)); break;
    case 1: RUN(W(5, 0x4f, 8, 2, 4)); break;
    case 2: RUN(W(6, 0x4f, 8, 2, 4)); break;
    default: RUN(W(7, 0x4f, 8, 2, 4)); break;
    }
}
static float h2f(uint16_t h) { _Float16 x; memcpy(&x, &h, 2); return (float)x; }
static uint16_t f2h(float f) { _Float16 x = (_Float16)f; uint16_t h; memcpy(&h, &x, 2); return h; }
static int64_t ulpd(float a, float b) { int32_t x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4); if (x < 0) x = INT32_MIN - x; if (y < 0) y = INT32_MIN - y; return llabs((int64_t)x - y); }
static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int cpu = atoi(argv[1]);
    if (mb_place_current_thread(cpu)) { printf("place failed\n"); return 2; }
    __asm__ volatile("csrr %0, vlenb" : "=r"(VB));
    const int M = 8, K = (int)VB / 16, N = 8;   /* hypothesis: rows of 16 bytes = 8 fp16 at vlenb 128 */
    printf("cpu %d vlenb %zu hypothesis M %d K %d N %d (fp16)\n", cpu, VB, M, K, N);
    if (VB != 128) { printf("fp16 IME probed only on the A100\n"); }
    else {
    /* scan A: A element e = 1.0, B all 1.0, C0 0 -> which C elements become nonzero */
    for (int s = 0; s < 4; s++) {
        int bad = 0;
        for (int e = 0; e < 2 * M * K; e++) {
            memset(A16, 0, sizeof A16); memset(C0, 0, sizeof C0);
            for (int j = 0; j < N * K; j++) B16[j] = f2h(1.0f);
            A16[e] = f2h(1.0f);
            fw(s);
            int row = e / K - s;            /* model */
            for (int c = 0; c < M * N; c++) {
                float want = (row >= 0 && row < M && c / N == row) ? 1.0f : 0.0f;
                if (C1[c] != want) bad++;
            }
        }
        printf("SCAN_A slide %d: mismatches vs row-slide model %d\n", s, bad);
    }
    {   /* scan B */
        int bad = 0;
        for (int e = 0; e < N * K; e++) {
            memset(B16, 0, sizeof B16); memset(C0, 0, sizeof C0);
            for (int j = 0; j < 2 * M * K; j++) A16[j] = f2h(1.0f);
            B16[e] = f2h(1.0f);
            fw(0);
            for (int c = 0; c < M * N; c++) if (C1[c] != (c % N == e / K ? 1.0f : 0.0f)) bad++;
        }
        printf("SCAN_B: mismatches vs B[j*K+k] model %d\n", bad);
    }
    /* random trials: three accumulation models */
    for (int s = 0; s < 4; s++) {
        int64_t mx[4] = {0}; long ex[4] = {0}; const int T = 3000;
        for (int t = 0; t < T; t++) {
            const int sc = (int)(rnd() % 3);
            for (int j = 0; j < 2 * M * K; j++) { float v = ((int)(rnd() % 2001) - 1000) / (sc == 0 ? 100.f : sc == 1 ? 1.f : 0.01f); A16[j] = f2h(v); }
            for (int j = 0; j < N * K; j++) { float v = ((int)(rnd() % 2001) - 1000) / 37.f; B16[j] = f2h(v); }
            for (int j = 0; j < M * N; j++) C0[j] = ((int)(rnd() % 2001) - 1000) / 7.f * (t & 1);
            fw(s);
            for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) {
                double d = C0[i * N + j]; float seq = C0[i * N + j], pr[16]; float sq2 = 0;
                for (int k = 0; k < K; k++) { float p = h2f(A16[(i + s) * K + k]) * h2f(B16[j * K + k]); d += (double)h2f(A16[(i + s) * K + k]) * h2f(B16[j * K + k]); seq += p; pr[k] = p; }
                for (int w = K; w > 1; w /= 2) for (int k = 0; k < w / 2; k++) pr[k] = pr[2 * k] + pr[2 * k + 1];
                sq2 = C0[i * N + j] + pr[0];
                double ds = 0; for (int k = 0; k < K; k++) ds += (double)h2f(A16[(i + s) * K + k]) * h2f(B16[j * K + k]);
                float m3 = C0[i * N + j] + (float)ds;           /* exact dot, rounded, then + C */
                float got = C1[i * N + j];
                int64_t u[4] = {ulpd(got, (float)d), ulpd(got, seq), ulpd(got, sq2), ulpd(got, m3)};
                for (int q = 0; q < 4; q++) { if (u[q] > mx[q]) mx[q] = u[q]; ex[q] += u[q] == 0; }
            }
        }
        printf("RAND slide %d (%d trials x 64): max ulp / exact-match count: exact-then-round %lld/%ld  seq-fp32 %lld/%ld  "
               "tree-fp32 %lld/%ld  dot-round+C %lld/%ld\n", s, T, (long long)mx[0], ex[0], (long long)mx[1], ex[1],
               (long long)mx[2], ex[2], (long long)mx[3], ex[3]);
    }
    }
    /* throughput: 8 independent accumulator pairs v8..v23, A v2|v3, B v4..v7 */
    const long R = 1 << 20;
#define TP(name, sew, I0, I1, I2, I3, I4, I5, I6, I7) do { double t0 = now(); \
    for (long r = 0; r < R; r++) __asm__ volatile("vsetvli t0, zero, " sew ", m1, ta, ma\n" I0 I1 I2 I3 I4 I5 I6 I7 ::: "t0", "v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23"); \
    double t = (now() - t0) / R / 8 * 1e9; printf("TPUT %-10s %.3f ns/insn\n", name, t); } while (0)
    __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n vmv.v.i v2, 1\n vmv.v.i v3, 1\n vmv.v.i v4, 1\n vmv.v.i v5, 1\n vmv.v.i v6, 1\n vmv.v.i v7, 1" ::: "t0", "v2", "v3", "v4", "v5", "v6", "v7");
    TP("vmadot", "e8", W(3,0x71,8,2,4), W(3,0x71,10,2,5), W(3,0x71,12,2,6), W(3,0x71,14,2,7), W(3,0x71,16,2,4), W(3,0x71,18,2,5), W(3,0x71,20,2,6), W(3,0x71,22,2,7));
    TP("vmadot1", "e8", W(3,0x73,8,2,4), W(3,0x73,10,2,5), W(3,0x73,12,2,6), W(3,0x73,14,2,7), W(3,0x73,16,2,4), W(3,0x73,18,2,5), W(3,0x73,20,2,6), W(3,0x73,22,2,7));
    TP("vmadot2", "e8", W(7,0x73,8,2,4), W(7,0x73,10,2,5), W(7,0x73,12,2,6), W(7,0x73,14,2,7), W(7,0x73,16,2,4), W(7,0x73,18,2,5), W(7,0x73,20,2,6), W(7,0x73,22,2,7));
    TP("mix0123", "e8", W(3,0x71,8,2,4), W(3,0x73,10,2,4), W(7,0x73,12,2,4), W(3,0x73,14,3,4), W(3,0x71,16,2,5), W(3,0x73,18,2,5), W(7,0x73,20,2,5), W(3,0x73,22,3,5));
    if (VB == 128) {
    TP("vfwmadot", "e16", W(4,0x4f,8,2,4), W(4,0x4f,10,2,5), W(4,0x4f,12,2,6), W(4,0x4f,14,2,7), W(4,0x4f,16,2,4), W(4,0x4f,18,2,5), W(4,0x4f,20,2,6), W(4,0x4f,22,2,7));
    TP("vfwmadot1", "e16", W(5,0x4f,8,2,4), W(5,0x4f,10,2,5), W(5,0x4f,12,2,6), W(5,0x4f,14,2,7), W(5,0x4f,16,2,4), W(5,0x4f,18,2,5), W(5,0x4f,20,2,6), W(5,0x4f,22,2,7));
    TP("fwmix0123", "e16", W(4,0x4f,8,2,4), W(5,0x4f,10,2,4), W(6,0x4f,12,2,4), W(7,0x4f,14,2,4), W(4,0x4f,16,2,5), W(5,0x4f,18,2,5), W(6,0x4f,20,2,5), W(7,0x4f,22,2,5));
    TP("fw4acc", "e16", W(4,0x4f,8,2,4), W(4,0x4f,10,2,5), W(4,0x4f,12,2,6), W(4,0x4f,14,2,7), W(4,0x4f,8,2,4), W(4,0x4f,10,2,5), W(4,0x4f,12,2,6), W(4,0x4f,14,2,7));
    }
    return 0;
}
