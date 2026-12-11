/* hchain.c (idle-opt): vfwmadot chained over K/8 slabs into one 8x8 fp32 accumulator pair, board vs models.
 * Mode R: accumulator kept in registers across the chain. Mode M: C stored and reloaded (vse8/vle8) around every
 * instruction. Models: E_chain = per instruction round_f32(C + exact sum of 8) (the single-instruction probe model),
 * X = exact dot product rounded once. Reports exact-match counts and max |diff| in fp32 ulps.  hchain CPU K TRIALS */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
int mb_place_current_thread(int cpu);
#define W(f3, f7, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n"
static _Float16 A[8 * 4096] __attribute__((aligned(128))), B[8 * 4096] __attribute__((aligned(128)));
static _Float16 Ap[8 * 4096] __attribute__((aligned(128))), Bp[8 * 4096] __attribute__((aligned(128)));
static float C[64] __attribute__((aligned(128)));
static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static float gauss(void) { double u = (rnd() >> 11) * 0x1p-53, v = (rnd() >> 11) * 0x1p-53; return (float)(sqrt(-2 * log(u + 1e-300)) * cos(6.283185307 * v)); }
static void chain_r(int nsl)
{
    long n = nsl; const _Float16 *a = Ap, *b = Bp;
    __asm__ volatile("vsetvli t0, zero, e32, m8, ta, ma\n vmv.v.i v8, 0\n vsetvli t0, zero, e16, m1, ta, ma\n"
                     "1:\n vl1re8.v v24, (%[a])\n vl1re8.v v4, (%[b])\n" W(4, 0x4f, 8, 24, 4)
                     "addi %[a], %[a], 128\n addi %[b], %[b], 128\n addi %[n], %[n], -1\n bnez %[n], 1b\n"
                     "vsetvli t0, zero, e32, m2, ta, ma\n vse32.v v8, (%[c])\n"
                     : [a] "+r"(a), [b] "+r"(b), [n] "+r"(n) : [c] "r"(C) : "t0", "memory", "v4", "v8", "v9", "v24");
}
static void chain_m(int nsl)
{
    memset(C, 0, sizeof C);
    for (int s = 0; s < nsl; s++)
        __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n vle8.v v24, (%[a])\n vle8.v v4, (%[b])\n vle8.v v8, (%[c])\n add t1, %[c], %[vb]\n vle8.v v9, (t1)\n"
                         "vsetvli t0, zero, e16, m1, ta, ma\n" W(4, 0x4f, 8, 24, 4)
                         "vsetvli t0, zero, e8, m1, ta, ma\n vse8.v v8, (%[c])\n add t1, %[c], %[vb]\n vse8.v v9, (t1)\n"
                         : : [a] "r"(Ap + s * 64), [b] "r"(Bp + s * 64), [c] "r"(C), [vb] "r"(128L) : "t0", "t1", "memory", "v4", "v8", "v9", "v24");
}
static int32_t ulpd(float x, float y) { int32_t a, b; memcpy(&a, &x, 4); memcpy(&b, &y, 4); if (a < 0) a = INT32_MIN - a; if (b < 0) b = INT32_MIN - b; return abs(a - b); }
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (atoi(argv[1]) >= 0 && mb_place_current_thread(atoi(argv[1]))) return 2;
    const int K = atoi(argv[2]), T = atoi(argv[3]), nsl = K / 8;
    for (int mode = 0; mode < 2; mode++) {
        long eqE = 0, eqEB = 0, eqX = 0, tot = 0; int32_t mE = 0, mX = 0; double sE = 0, sX = 0;
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < 8 * K; i++) { A[i] = (_Float16)(gauss() * 0.5f); B[i] = (_Float16)(gauss() * 0.05f); }
            for (int s = 0; s < nsl; s++) for (int r = 0; r < 8; r++) for (int k = 0; k < 8; k++) {
                Ap[s * 64 + r * 8 + k] = A[r * K + s * 8 + k]; Bp[s * 64 + r * 8 + k] = B[r * K + s * 8 + k]; }
            if (mode == 0) chain_r(nsl); else chain_m(nsl);
            for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) {
                float e = 0, eb = 0; double x = 0;
                for (int s = 0; s < nsl; s++) {
                    double q = e, qb = eb;
                    for (int k = 0; k < 8; k++) {
                        float av = (float)A[i * K + s * 8 + k], bv = (float)B[j * K + s * 8 + k];
                        x += (double)av * bv;
                        if (fabsf(av) < 0x1p-14f) av = 0;
                        q += (double)av * bv;
                        if (fabsf(bv) < 0x1p-14f) bv = 0;
                        qb += (double)av * bv;
                    }
                    e = (float)q; eb = (float)qb;
                }
                eqEB += ulpd(C[i * 8 + j], eb) == 0;
                const float got = C[i * 8 + j];
                const int32_t dE = ulpd(got, e), dX = ulpd(got, (float)x);
                eqE += dE == 0; eqX += dX == 0; if (dE > mE) mE = dE; if (dX > mX) mX = dX; sE += dE; sX += dX; tot++;
            }
        }
        printf("HCHAIN mode %s K %d: of %ld: E_chain(A flush) exact %ld (max %d ulp, mean %.2f) E_chain(A+B flush) exact %ld X exact %ld (max %d ulp, mean %.2f)\n",
               mode ? "M" : "R", K, tot, eqE, mE, sE / tot, eqEB, eqX, mX, sX / tot);
    }
    return 0;
}
