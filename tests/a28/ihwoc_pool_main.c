/* A28 IHWOC pool-path gate: the wrappers emitted for an rvv backend
 * (parallel_conv2d_s8 / parallel_conv2d_s8_pc on runtime-repacked IHWOC
 * chunks, generate_skeleton._IHWOC_ZEPHYR_HELPER) against the serial call,
 * at pool widths 1..4, over random and network-shaped convolutions.
 * Included after: the IHWOC kernels kernel_conv2d_s8_t / kernel_conv2d_s8_pc_t,
 * a pool (real modelblaster_pool or a mock), and the emitted wrapper text.
 * Prints RESULT lines; exit status 0 iff every output byte matches. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static unsigned long long rs_ = 88172645463325252ull;
static unsigned rnd_(void) { rs_ ^= rs_ << 13; rs_ ^= rs_ >> 7; rs_ ^= rs_ << 17; return (unsigned)(rs_ >> 11); }

#ifndef MB_TEST_POOL
#error define MB_TEST_POOL(T) -> a modelblaster_pool_t of T threads
#endif

struct shape_ { int IC, IH, IW, OC, K, S; };
static const struct shape_ fixed_[] = {
    {3, 20, 20, 16, 3, 2}, {16, 10, 10, 32, 3, 2}, {32, 8, 8, 32, 1, 1},   /* yolov8-like (scaled) */
    {64, 5, 5, 64, 3, 1}, {32, 7, 7, 64, 1, 2}, {3, 14, 14, 32, 3, 2},     /* dronet-like (scaled) */
    {8, 6, 6, 5, 3, 1}, {5, 9, 7, 7, 3, 2}, {17, 4, 4, 3, 1, 1},           /* odd OC: uneven chunks */
};

int main(void)
{
    long bad = 0, tot = 0, cases = 0;
    int late_ok = 1;
    for (int op = 0; op < 2; op++) {
        for (int k = 0; k < 30; k++) {
            int IC, IH, IW, OC, K, S;
            if (k < (int)(sizeof fixed_ / sizeof fixed_[0])) {
                IC = fixed_[k].IC; IH = fixed_[k].IH; IW = fixed_[k].IW;
                OC = fixed_[k].OC; K = fixed_[k].K; S = fixed_[k].S;
            } else {
                IC = 1 + rnd_() % 24; IH = 1 + rnd_() % 10; IW = 1 + rnd_() % 10;
                OC = 1 + rnd_() % 70; K = 1 + 2 * (rnd_() % 2); S = 1 + rnd_() % 2;
            }
            int P = K / 2;
            int OH = (IH + 2 * P - K) / S + 1, OW = (IW + 2 * P - K) / S + 1;
            if (OH <= 0 || OW <= 0) continue;
            size_t nin = (size_t)IC * IH * IW, nw = (size_t)OC * IC * K * K, nout = (size_t)OC * OH * OW;
            int8_t *in = malloc(nin + 64), *w = malloc(nw + 64);   /* never freed: the cache keys on w */
            int8_t *o1 = malloc(nout + 64), *o2 = malloc(nout + 64);
            int32_t *b = malloc(sizeof(int32_t) * OC), *m = malloc(sizeof(int32_t) * OC),
                    *sh = malloc(sizeof(int32_t) * OC);
            for (size_t i = 0; i < nin; i++) in[i] = (int8_t)rnd_();
            for (size_t i = 0; i < nw; i++) w[i] = (int8_t)rnd_();   /* IHWOC as the codegen packs it */
            for (int i = 0; i < OC; i++) {
                b[i] = (int)(rnd_() % 20001) - 10000;
                m[i] = 0x40000000 + (int)(rnd_() & 0x3fffffff);
                sh[i] = (int)(rnd_() % 12) - 1;
            }
            int in_off = (int)(rnd_() % 7) - 3, out_off = (int)(rnd_() % 7) - 3;
            int mult = 0x40000000 + (int)(rnd_() & 0x3fffffff), shift = (int)(rnd_() % 10) - 1;
            if (op == 0)
                kernel_conv2d_s8_t(in, w, b, o1, 1, IC, IH, IW, OC, K, K, S, S, P, P,
                                   in_off, 0, out_off, mult, shift, -128, 127);
            else
                kernel_conv2d_s8_pc_t(in, w, b, o1, 1, IC, IH, IW, OC, K, K, S, S, P, P,
                                      in_off, 0, out_off, m, sh, -128, 127);
            for (int T = 1; T <= 4; T++) {
                modelblaster_pool_t pool = MB_TEST_POOL(T);
                /* even cases: prepack before the window (as model_<m>_pool_prepare
                 * does); odd cases: first use inside the window must be counted */
                int pre = (k % 2) == 0;
                if (pre && T > 1 && OC >= T)
                    (void)mb_ihwoc_shards_t(w, (size_t)IC * K * K, OC, T);
                unsigned lp0 = modelblaster_pool_late_packs();
                modelblaster_pool_set_run_window(1);
                memset(o2, 0x5a, nout);
                if (op == 0)
                    parallel_conv2d_s8((void *)pool, in, w, b, o2, 1, IC, IH, IW, OC, K, K, S, S, P, P,
                                       in_off, 0, out_off, mult, shift, -128, 127);
                else
                    parallel_conv2d_s8_pc((void *)pool, in, w, b, o2, 1, IC, IH, IW, OC, K, K, S, S, P, P,
                                          in_off, 0, out_off, m, sh, -128, 127);
                modelblaster_pool_set_run_window(0);
                unsigned dl = modelblaster_pool_late_packs() - lp0;
                unsigned want = (T > 1 && OC >= T && !pre) ? 1u : 0u;
                if (dl != want) {
                    late_ok = 0;
                    printf("LATE op=%d k=%d T=%d late=%u want=%u\n", op, k, T, dl, want);
                }
                for (size_t i = 0; i < nout; i++) { tot++; if (o1[i] != o2[i]) bad++; }
            }
            cases++;
            free(o1); free(o2);
        }
    }
    printf("RESULT cases=%ld mismatches=%ld total=%ld late_ok=%d\n", cases, bad, tot, late_ok);
    return (bad != 0 || !late_ok);
}
