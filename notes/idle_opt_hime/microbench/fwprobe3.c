/* fwprobe3.c (idle-opt, from k3_dconv fwprobe.c): B-operand subnormals: vfwmadot (A100 fp16 IME) numerics beyond imeprobe.c's moderate ranges: wide exponent spreads,
 * binary16 subnormals in A / B, tiny / huge C. Per test: exact-match counts of candidate models over 3000 x 64 sums:
 *   E   C' = round_f32(C + exact sum)                    (imeprobe: 0 ulp on moderate data)
 *   DA  E with subnormal A inputs flushed to 0           DB  E with subnormal B inputs flushed to 0
 *   W<n> the 8 products and C aligned to the largest exponent and truncated below 2^(emax - n), then round
 * fwprobe CPU */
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
static double h2d(uint16_t h, int daz)
{
    const int e = (h >> 10) & 31, m = h & 1023;
    double v = e == 0 ? (daz ? 0.0 : m * ldexp(1.0, -24)) : (1024 + m) * ldexp(1.0, e - 25);
    return (h & 0x8000) ? -v : v;
}
static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static uint16_t rh(int kind)            /* 0 normal wide, 1 subnormal, 2 int8 integer, 3 normal moderate */
{
    if (kind == 1) return (uint16_t)((rnd() & 0x8000) | (1 + rnd() % 1023));
    if (kind == 2) { int v = (int)(rnd() % 255) - 127; _Float16 x = (_Float16)(float)v; uint16_t h; memcpy(&h, &x, 2); return h; }
    if (kind == 3) return (uint16_t)((rnd() & 0x8000) | ((12 + rnd() % 8) << 10) | (rnd() & 1023));
    return (uint16_t)((rnd() & 0x8000) | ((1 + rnd() % 30) << 10) | (rnd() & 1023));
}
static float trunc_model(const double *t, int n, int bits)
{   /* align to the largest exponent among the terms, drop bits below 2^(emax - bits), sum exactly, round once */
    int emax = -2000;
    for (int i = 0; i < n; i++) if (t[i] != 0) { int e; frexp(t[i], &e); if (e > emax) emax = e; }
    long double s = 0;
    const double q = ldexp(1.0, emax - bits);
    for (int i = 0; i < n; i++) s += (long double)(trunc(t[i] / q) * q);
    return (float)s;
}
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (mb_place_current_thread(atoi(argv[1]))) return 2;
    const char *tn[] = {"A moderate x B subnormal mix", "A subnormal mix x B subnormal mix", "A moderate x B all-subnormal", "A normal wide x B normal wide",
                        "A moderate x B moderate", "A all-subnormal x B moderate"};
    for (int test = 0; test < 6; test++) {
        long ok[8] = {0}, tot = 0;
        for (int tr = 0; tr < 3000; tr++) {
            for (int j = 0; j < 128; j++) A16[j] = rh(test == 1 ? (rnd() % 3 ? 3 : 1) : test == 5 ? 1 : test == 3 ? 0 : 3);
            for (int j = 0; j < 64; j++) B16[j] = rh(test == 0 || test == 1 ? (rnd() % 3 ? 3 : 1) : test == 2 ? 1 : test == 3 ? 0 : 3);
            for (int j = 0; j < 64; j++) C0[j] = ((float)(rnd() % 2001) - 1000) / 7.f * (tr & 1);
            fw0();
            for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) {
                double t[9]; long double e = C0[i * 8 + j], da = e, db = e;
                for (int k = 0; k < 8; k++) {
                    t[k] = h2d(A16[i * 8 + k], 0) * h2d(B16[j * 8 + k], 0);
                    e += (long double)t[k];
                    da += (long double)(h2d(A16[i * 8 + k], 1) * h2d(B16[j * 8 + k], 0));
                    db += (long double)(h2d(A16[i * 8 + k], 0) * h2d(B16[j * 8 + k], 1));
                }
                t[8] = C0[i * 8 + j];
                const float got = C1[i * 8 + j];
                float m[8] = {(float)e, (float)da, (float)db, trunc_model(t, 9, 24), trunc_model(t, 9, 26), trunc_model(t, 9, 28), trunc_model(t, 9, 32), trunc_model(t, 9, 40)};
                for (int q = 0; q < 8; q++) ok[q] += !memcmp(&got, &m[q], 4);
                tot++;
            }
        }
        printf("FW test %d (%s): of %ld: E %ld DA %ld DB %ld W24 %ld W26 %ld W28 %ld W32 %ld W40 %ld\n", test, tn[test], tot,
               ok[0], ok[1], ok[2], ok[3], ok[4], ok[5], ok[6], ok[7]);
    }
    /* a few printed examples of the subnormal test */
    for (int j = 0; j < 128; j++) A16[j] = 0; for (int j = 0; j < 64; j++) B16[j] = 0; memset(C0, 0, sizeof C0);
    A16[0] = 0x0001; B16[0] = 0x3c00;  /* 2^-24 x 1 */
    A16[8] = 0x0200; B16[8] = 0x5bf0;  /* 2^-15 x 254 (row 1, col 1) */
    A16[16] = 0x0400; B16[16] = 0x3c00; /* smallest normal x 1 */
    fw0();
    printf("EX subnormal 2^-24 x 1 -> %a ; 2^-15 x 254 -> %a ; 2^-14 x 1 -> %a\n", C1[0], C1[9], C1[18]);
    return 0;
}
