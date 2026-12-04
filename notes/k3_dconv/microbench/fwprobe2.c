/* fwprobe2.c (k3_dconv): how vfwmadot adds the accumulator C when C is much smaller than the product sum S.
 * A moderate binary16 (normal), B int8 integers; C0 = +-S 2^-e (1 + u) for e = 0..44. Models of C' = round(S' + C'):
 *   E: exact;  P<W>: C truncated (toward 0) below 2^(e_maxprod - W) (e_maxprod = exponent of the largest |product|);
 *   S<W>: C truncated below 2^(e_S - W) (e_S = exponent of the exact product sum); R<W>: as S<W> but C rounded to
 *   nearest instead of truncated. fwprobe2 CPU */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
int mb_place_current_thread(int cpu);
static uint16_t A16[256] __attribute__((aligned(128))), B16[64] __attribute__((aligned(128)));
static float C0[64] __attribute__((aligned(128))), C1[64] __attribute__((aligned(128)));
#define W(f3, f7, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n"
static void fw0(void)
{
    __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n vle8.v v2, (%[a])\n add t1, %[a], %[vb]\n vle8.v v3, (t1)\n vle8.v v4, (%[b])\n"
                     "vle8.v v8, (%[ci])\n add t1, %[ci], %[vb]\n vle8.v v9, (t1)\n vsetvli t0, zero, e16, m1, ta, ma\n" W(4, 0x4f, 8, 2, 4)
                     "vsetvli t0, zero, e8, m1, ta, ma\n vse8.v v8, (%[co])\n add t1, %[co], %[vb]\n vse8.v v9, (t1)\n"
                     : : [a] "r"(A16), [b] "r"(B16), [ci] "r"(C0), [co] "r"(C1), [vb] "r"(128L) : "t0", "t1", "memory", "v2", "v3", "v4", "v8", "v9");
}
static double h2d(uint16_t h) { const int e = (h >> 10) & 31, m = h & 1023; double v = e == 0 ? 0.0 : (1024 + m) * ldexp(1.0, e - 25); return (h & 0x8000) ? -v : v; }
static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double tq(double c, int e, int W, int nearest) { const double q = ldexp(1.0, e - W); return (nearest ? nearbyint(c / q) : trunc(c / q)) * q; }
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (mb_place_current_thread(atoi(argv[1]))) return 2;
    const int Ws[] = {23, 24, 25, 26, 27, 28, 30, 32, 36, 40, 48};
    const int NW = sizeof Ws / sizeof Ws[0];
    for (int eb = 0; eb <= 44; eb += 4) {
        long tot = 0, okE = 0, okP[16] = {0}, okS[16] = {0}, okR[16] = {0};
        for (int tr = 0; tr < 400; tr++) {
            for (int j = 0; j < 128; j++) A16[j] = (uint16_t)((rnd() & 0x8000) | ((12 + rnd() % 8) << 10) | (rnd() & 1023));
            for (int j = 0; j < 64; j++) { int v = (int)(rnd() % 255) - 127; _Float16 x = (_Float16)(float)v; memcpy(&B16[j], &x, 2); }
            double S[64], PM[64];
            for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) {
                long double s = 0; double pm = 0;
                for (int k = 0; k < 8; k++) { double p = h2d(A16[i * 8 + k]) * h2d(B16[j * 8 + k]); s += p; if (fabs(p) > pm) pm = fabs(p); }
                S[i * 8 + j] = (double)s; PM[i * 8 + j] = pm;
                const int e = eb + (int)(rnd() % 4);
                C0[i * 8 + j] = (float)(S[i * 8 + j] * ldexp(1.0, -e) * (1.0 + (rnd() % 1000) / 1000.0) * ((rnd() & 1) ? 1 : -1));
            }
            fw0();
            for (int c = 0; c < 64; c++) {
                const double C = C0[c];
                int eP, eS; frexp(PM[c], &eP); frexp(S[c], &eS);
                const float got = C1[c], mE = (float)((long double)S[c] + C);
                tot++; okE += !memcmp(&got, &mE, 4);
                for (int w = 0; w < NW; w++) {
                    float a = (float)((long double)S[c] + tq(C, eP, Ws[w], 0)), b = (float)((long double)S[c] + tq(C, eS, Ws[w], 0)), r = (float)((long double)S[c] + tq(C, eS, Ws[w], 1));
                    okP[w] += !memcmp(&got, &a, 4); okS[w] += !memcmp(&got, &b, 4); okR[w] += !memcmp(&got, &r, 4);
                }
            }
        }
        printf("e %2d..%2d n %ld E %ld |", eb, eb + 3, tot, okE);
        for (int w = 0; w < NW; w++) printf(" P%d %ld S%d %ld R%d %ld", Ws[w], okP[w], Ws[w], okS[w], Ws[w], okR[w]);
        printf("\n");
    }
    return 0;
}
