/* htp-qnn252-r4-clip: host side of probe 40 (the hexp_neg lookup table, dsp/mbhtp_hexp.c).
 * htp eprobe [OUT]          exhaustive: all 65536 binary16 bit patterns, hexp_neg vs the lookup (DSP), OUT = 3 x 128 KB
 * htp eprobe t NV SET       timing of the sm2-style loop: hexp_neg, the table gather, hexp_neg2 (1 thread / 3 workers)
 * htp eprobe u NV           hexp_neg / hexp_neg2 loops unrolled 4 and 8 (1 thread)
 * htp eprobe s NV SET       the sm2_one loop as it was against the round-4 loop (hexp_neg3 + hsum2): values, sums, ns/vector
 * htp eprobe a NV SEED      vmpyacc(acc, h, +-1) against vadd / vsub(acc, fp32(h)) on random operands (rounding check) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "htp.h"
int htp_hexp_probe(int argc, char **argv)
{
    int64_t st[8] = { 0 };
    if (argc > 2 && !strcmp(argv[2], "s")) {
        int32_t prm[3] = { 4, argc > 3 ? atoi(argv[3]) : 7776, argc > 4 ? atoi(argv[4]) : 0 };
        uint8_t S[1024];
        int e = htp_probe(40, prm, 12, S, 1024, st, 8);
        if (e) { fprintf(stderr, "eprobe: probe 40 failed 0x%x\n", e); return 3; }
        const double k = 1e3 / 19.2 / (prm[1] & ~3);
        const float *f = (const float *)S;
        printf("eprobe s nv=%d set=%d: ns/vec ref %.2f new %.2f | mismatches e %lld sums %lld | sum lane0 %.9g %.9g\n", prm[1], prm[2],
               st[1] * k, st[2] * k, (long long)st[3], (long long)st[4], f[0], f[128]);
        return 0;
    }
    if (argc > 2 && !strcmp(argv[2], "a")) {
        int32_t prm[3] = { 5, argc > 3 ? atoi(argv[3]) : 16384, argc > 4 ? atoi(argv[4]) : 0 };
        uint32_t d[8] = { 0 };
        int e = htp_probe(40, prm, 12, d, 32, st, 8);
        if (e) { fprintf(stderr, "eprobe: probe 40 failed 0x%x\n", e); return 3; }
        printf("eprobe a: lanes %lld: vmpyacc(+1) vs vadd mismatches %lld, vmpyacc(-1) vs vsub mismatches %lld; first %lld: acc %08x h %04x"
               " ref %08x got %08x (%s)\n", (long long)st[3], (long long)st[1], (long long)st[2], (long long)st[4], d[0], d[1], d[2], d[3],
               d[4] ? "sub" : "add");
        return 0;
    }
    if (argc > 2 && !strcmp(argv[2], "u")) {
        int32_t prm[3] = { 2, argc > 3 ? atoi(argv[3]) : 4800, 0 };
        float sum[4];
        int e = htp_probe(40, prm, 12, sum, 16, st, 8);
        if (e) { fprintf(stderr, "eprobe: probe 40 failed 0x%x\n", e); return 3; }
        const double k = 1e3 / 19.2 / (double)st[7];
        printf("eprobe u nv=%lld 1 thread ns/vec: U4 ref %.2f exp2 %.2f | U8 ref %.2f exp2 %.2f | orig-loop exp2 %.2f ref %.2f\n",
               (long long)st[7], st[1] * k, st[2] * k, st[3] * k, st[4] * k, st[5] * k, st[6] * k);
        return 0;
    }
    if (argc > 2 && !strcmp(argv[2], "t")) {
        int32_t prm[3] = { 1, argc > 3 ? atoi(argv[3]) : 4096, argc > 4 ? atoi(argv[4]) : 0 };
        float sum[4];
        int e = htp_probe(40, prm, 12, sum, 16, st, 8);
        if (e) { fprintf(stderr, "eprobe: probe 40 failed 0x%x\n", e); return 3; }
        const double us = 1.0 / 19.2, nv = prm[1];
        printf("eprobe t nv=%d set=%d: 1 thread ns/vec: ref %.2f lut %.2f exp2 %.2f | 3 workers us: ref %.1f lut %.1f exp2 %.1f"
               " | tabcopy %.2f us | sums %g %g\n", prm[1], prm[2], st[1] * us * 1e3 / nv, st[2] * us * 1e3 / nv,
               st[5] * us * 1e3 / nv, st[3] * us, st[4] * us, st[7] * us, st[6] * us, sum[1], sum[2]);
        return 0;
    }
    int32_t prm[3] = { 0, 0, 0 };
    uint16_t *o = malloc(3 * 131072);
    int e = htp_probe(40, prm, 12, o, 3 * 131072, st, 8);
    if (e) { fprintf(stderr, "eprobe: probe 40 failed 0x%x\n", e); return 3; }
    long mm = 0, neq = 0;
    long m3 = 0, m3neg = 0, m3le = 0;
    for (int i = 0; i < 65536; i++) if (o[65536 + i] != o[i]) { m3++; m3neg += i >= 0x8000; m3le += i >= 0x8000 || i < 0x418c; }
    mm = m3;
    printf("eprobe exp3: mismatches all %ld, sign set %ld, sign set or x < 2.1875 %ld\n", m3, m3neg, m3le);
    for (int i = 0; i < 32768; i++) neq += o[i] != o[32768 + i];
    long m2 = 0, m2neg = 0, m2le1 = 0;
    for (int i = 0; i < 65536; i++) if (o[131072 + i] != o[i]) { m2++; m2neg += i >= 0x8000; m2le1 += i >= 0x8000 || i <= 0x3C00; }
    printf("eprobe exp2: mismatches all %ld, sign set %ld, x <= 1.0 %ld; smallest positive differing pattern 0x%04llx (DSP: %lld, %lld)\n",
           m2, m2neg, m2le1, (long long)st[4], (long long)st[2], (long long)st[5]);
    printf("eprobe exhaustive: DSP mismatches exp3 %lld exp2 %lld table %lld gather %lld; host recount exp3 %ld; tabcopy %.2f us;"
           " e(+0)=%04x e(-0)=%04x e(-17)=%04x e(-inf)=%04x e(nan)=%04x e(0.25)=%04x\n", (long long)st[1], (long long)st[2],
           (long long)st[3], (long long)st[7], mm, st[6] / 19.2, o[0], o[0x8000], o[0xCC40], o[0xFC00], o[0xFE00], o[0x3400]);
    (void)neq;
    if (argc > 2) { FILE *f = fopen(argv[2], "wb"); if (f) { fwrite(o, 2, 3 * 65536, f); fclose(f); } }
    free(o);
    return 0;
}
