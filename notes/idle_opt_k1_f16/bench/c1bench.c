/* c1bench.c (idle-opt K1): fp16 1x1 conv (FastDepth shapes) - the deployed ow_vec flat path vs pixel-chunk-blocked
 * variants; outputs compared byte for byte with the deployed kernel (bit-exact contract: acc = bias, ic in order).
 *   c1bench CPU ITERS */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <riscv_vector.h>
#include "rvv_f16_conv2d_f16_ow_vec.c"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* V2/V3: 1x1 conv, OC groups as deployed (weights <= 32 KB); per group, pixel chunks of CH (a multiple of the e32m4
 * vector length); inside a chunk the OC tiles run over the chunk's vectors (input chunk IC x CH x 2 B reused from L1).
 * pf: 0 = the deployed in-loop prefetch only; 1 = also, in the chunk's first OC tile, prefetch.r of the next chunk's
 * lines of that input plane. */
#define T6(NOC) do { \
 const int c0=oc0, c1=oc0+(1<NOC?1:0), c2=oc0+(2<NOC?2:0), c3=oc0+(3<NOC?3:0), c4=oc0+(4<NOC?4:0), c5=oc0+(5<NOC?5:0); \
 vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c0]:0.0f,vl), a1=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c1]:0.0f,vl), \
   a2=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c2]:0.0f,vl), a3=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c3]:0.0f,vl), \
   a4=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c4]:0.0f,vl), a5=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c5]:0.0f,vl); \
 const _Float16 *q0=weight+(size_t)c0*IC,*q1=weight+(size_t)c1*IC,*q2=weight+(size_t)c2*IC,*q3=weight+(size_t)c3*IC,*q4=weight+(size_t)c4*IC,*q5=weight+(size_t)c5*IC; \
 const _Float16 *xp=in+p0; \
 if (pfn) { for (int ic=0; ic<IC; ic++) { for (int l=0; l<pfn; l++) __builtin_prefetch(xp+CH+l*32,0,3); \
   vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,vlh); \
   a0=__riscv_vfwmacc_vf_f32m4(a0,q0[ic],x,vl); if(NOC>1)a1=__riscv_vfwmacc_vf_f32m4(a1,q1[ic],x,vl); if(NOC>2)a2=__riscv_vfwmacc_vf_f32m4(a2,q2[ic],x,vl); \
   if(NOC>3)a3=__riscv_vfwmacc_vf_f32m4(a3,q3[ic],x,vl); if(NOC>4)a4=__riscv_vfwmacc_vf_f32m4(a4,q4[ic],x,vl); if(NOC>5)a5=__riscv_vfwmacc_vf_f32m4(a5,q5[ic],x,vl); xp+=P; } } \
 else { for (int ic=0; ic<IC; ic++) { if (ic+4<IC) __builtin_prefetch(xp+4*P,0,3); \
   vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,vlh); \
   a0=__riscv_vfwmacc_vf_f32m4(a0,q0[ic],x,vl); if(NOC>1)a1=__riscv_vfwmacc_vf_f32m4(a1,q1[ic],x,vl); if(NOC>2)a2=__riscv_vfwmacc_vf_f32m4(a2,q2[ic],x,vl); \
   if(NOC>3)a3=__riscv_vfwmacc_vf_f32m4(a3,q3[ic],x,vl); if(NOC>4)a4=__riscv_vfwmacc_vf_f32m4(a4,q4[ic],x,vl); if(NOC>5)a5=__riscv_vfwmacc_vf_f32m4(a5,q5[ic],x,vl); xp+=P; } } \
 _Float16 *op=out+(size_t)oc0*P+p0; \
 __riscv_vse16_v_f16m2(op,__riscv_vfncvt_f_f_w_f16m2(a0,vlh),vlh); if(NOC>1)__riscv_vse16_v_f16m2(op+P,__riscv_vfncvt_f_f_w_f16m2(a1,vlh),vlh); \
 if(NOC>2)__riscv_vse16_v_f16m2(op+2*P,__riscv_vfncvt_f_f_w_f16m2(a2,vlh),vlh); if(NOC>3)__riscv_vse16_v_f16m2(op+3*P,__riscv_vfncvt_f_f_w_f16m2(a3,vlh),vlh); \
 if(NOC>4)__riscv_vse16_v_f16m2(op+4*P,__riscv_vfncvt_f_f_w_f16m2(a4,vlh),vlh); if(NOC>5)__riscv_vse16_v_f16m2(op+5*P,__riscv_vfncvt_f_f_w_f16m2(a5,vlh),vlh); \
} while (0)

static void flat_v2(const _Float16 *in, const _Float16 *weight, const _Float16 *bias, _Float16 *out, int IC, int OC, size_t P, int CHv, int pf)
{
    const size_t VL = __riscv_vsetvlmax_e32m4();
    int G = (int)(32768 / ((size_t)IC * 2)); G = (G / 6) * 6; if (G < 6) G = 6;
    const size_t CH = (size_t)CHv * VL;
    for (int g0 = 0; g0 < OC; g0 += G) {
        const int g1 = g0 + G < OC ? g0 + G : OC;
        for (size_t pc = 0; pc < P; pc += CH) {
            const size_t pe = pc + CH < P ? pc + CH : P;
            for (int oc0 = g0; oc0 < g1;) {
                const int noc = g1 - oc0 >= 6 ? 6 : g1 - oc0 >= 4 ? 4 : 1;
                for (size_t p0 = pc; p0 < pe;) {
                    const size_t vl = __riscv_vsetvl_e32m4(pe - p0), vlh = __riscv_vsetvl_e16m2(pe - p0);
                    /* prefetch the next chunk while the first tile of this chunk runs (one vector's worth of lines per p0) */
                    const int pfn = pf && oc0 == g0 && pe < P ? (int)((vl * 2 + 63) / 64) : 0;
                    if (noc == 6) T6(6); else if (noc == 4) T6(4); else T6(1);
                    p0 += vl;
                }
                oc0 += noc;
            }
        }
    }
}


/* V4 (deep small-plane 1x1): output channels as the vector (32 OC, e32m4), 6 output pixels per tile; weights repacked
 * [oc block][ic][32] (wp); per ic one unit-stride weight load and 6 scalar input loads + 6 vfwmacc.vf. Per output the
 * accumulator starts at the bias and adds ic = 0..IC-1 in order: bit-exact. */
static void pack_v4(const _Float16 *w, _Float16 *wp, int IC, int OC)
{
    const int nob = (OC + 31) / 32;
    for (int ob = 0; ob < nob; ob++)
        for (int ic = 0; ic < IC; ic++)
            for (int j = 0; j < 32; j++) { const int oc = ob * 32 + j; wp[((size_t)ob * IC + ic) * 32 + j] = oc < OC ? w[(size_t)oc * IC + ic] : (_Float16)0; }
}
static void flat_v4(const _Float16 *in, const _Float16 *wp, const _Float16 *bias, _Float16 *out, int IC, int OC, size_t P, int pf)
{
    const int nob = (OC + 31) / 32;
    for (int ob = 0; ob < nob; ob++) {
        const int oc0 = ob * 32, noc = OC - oc0 < 32 ? OC - oc0 : 32;
        const size_t vl = __riscv_vsetvl_e32m4(noc);
        vfloat32m4_t bv = bias ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(bias + oc0, vl), vl) : __riscv_vfmv_v_f_f32m4(0.0f, vl);
        const _Float16 *wb = wp + (size_t)ob * IC * 32;
        size_t p = 0;
        for (; p + 6 <= P; p += 6) {
            vfloat32m4_t a0 = bv, a1 = bv, a2 = bv, a3 = bv, a4 = bv, a5 = bv;
            const _Float16 *xp = in + p, *wq = wb;
            for (int ic = 0; ic < IC; ic++) {
                if (pf && ic + 8 < IC) __builtin_prefetch(xp + 8 * P, 0, 3);
                vfloat16m2_t wv = __riscv_vle16_v_f16m2(wq, vl);
                a0 = __riscv_vfwmacc_vf_f32m4(a0, xp[0], wv, vl); a1 = __riscv_vfwmacc_vf_f32m4(a1, xp[1], wv, vl);
                a2 = __riscv_vfwmacc_vf_f32m4(a2, xp[2], wv, vl); a3 = __riscv_vfwmacc_vf_f32m4(a3, xp[3], wv, vl);
                a4 = __riscv_vfwmacc_vf_f32m4(a4, xp[4], wv, vl); a5 = __riscv_vfwmacc_vf_f32m4(a5, xp[5], wv, vl);
                xp += P; wq += 32;
            }
            const ptrdiff_t os = (ptrdiff_t)P * 2;
            _Float16 *o = out + (size_t)oc0 * P + p;
            __riscv_vsse16_v_f16m2(o + 0, os, __riscv_vfncvt_f_f_w_f16m2(a0, vl), vl); __riscv_vsse16_v_f16m2(o + 1, os, __riscv_vfncvt_f_f_w_f16m2(a1, vl), vl);
            __riscv_vsse16_v_f16m2(o + 2, os, __riscv_vfncvt_f_f_w_f16m2(a2, vl), vl); __riscv_vsse16_v_f16m2(o + 3, os, __riscv_vfncvt_f_f_w_f16m2(a3, vl), vl);
            __riscv_vsse16_v_f16m2(o + 4, os, __riscv_vfncvt_f_f_w_f16m2(a4, vl), vl); __riscv_vsse16_v_f16m2(o + 5, os, __riscv_vfncvt_f_f_w_f16m2(a5, vl), vl);
        }
        for (; p < P; p++) {
            vfloat32m4_t a0 = bv;
            const _Float16 *xp = in + p, *wq = wb;
            for (int ic = 0; ic < IC; ic++) { a0 = __riscv_vfwmacc_vf_f32m4(a0, xp[0], __riscv_vle16_v_f16m2(wq, vl), vl); xp += P; wq += 32; }
            __riscv_vsse16_v_f16m2(out + (size_t)oc0 * P + p, (ptrdiff_t)P * 2, __riscv_vfncvt_f_f_w_f16m2(a0, vl), vl);
        }
    }
}
typedef struct { int IC, OC, H; } shp;
int main(int argc, char **argv)
{
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs);
    if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]);
    shp S[] = {{64, 32, 224}, {1280, 512, 14}, {128, 64, 112}, {256, 128, 56}, {512, 256, 28}, {32, 1, 224}};
    const int CHs[] = {1, 8};
    for (int si = 0; si < 6; si++) {
        const int IC = S[si].IC, OC = S[si].OC; const size_t P = (size_t)S[si].H * S[si].H;
        _Float16 *x = aligned_alloc(64, IC * P * 2 + 64), *w = aligned_alloc(64, (size_t)OC * IC * 2 + 64), *b = aligned_alloc(64, OC * 2 + 64);
        _Float16 *y0 = aligned_alloc(64, OC * P * 2 + 64), *y1 = aligned_alloc(64, OC * P * 2 + 64);
        uint32_t r = 12345;
        for (size_t i = 0; i < IC * P; i++) { r = r * 1664525u + 1013904223u; x[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 900.0f); }
        for (size_t i = 0; i < (size_t)OC * IC; i++) { r = r * 1664525u + 1013904223u; w[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 9000.0f); }
        for (int i = 0; i < OC; i++) b[i] = (_Float16)(i * 0.01f);
        const double mac = (double)IC * OC * P;
        double best = 1e9;
        for (int it = 0; it < iters; it++) { double t = now(); kernel_conv2d_f16(x, w, b, y0, 1, IC, S[si].H, S[si].H, OC, 1, 1, 1, 1, 0, 0, 1, 1); t = now() - t; if (t < best) best = t; }
        printf("SHAPE IC %d OC %d HW %d: deployed %.3f ms (%.2f GMAC/s)\n", IC, OC, S[si].H, best * 1e3, mac / best * 1e-9);
        for (int pf = 0; pf < 1; pf++)
            for (int ci = 0; ci < 2; ci++) {
                best = 1e9;
                for (int it = 0; it < iters; it++) { memset(y1, 0, OC * P * 2); double t = now(); flat_v2(x, w, b, y1, IC, OC, P, CHs[ci], pf); t = now() - t; if (t < best) best = t; }
                printf("   v2 CH %d vec pf %d: %.3f ms (%.2f GMAC/s) %s\n", CHs[ci], pf, best * 1e3, mac / best * 1e-9, memcmp(y0, y1, OC * P * 2) ? "DIFF" : "SAME");
            }
        _Float16 *wp = aligned_alloc(64, (size_t)((OC + 31) / 32) * 32 * IC * 2 + 64);
        double tp = now(); pack_v4(w, wp, IC, OC); tp = now() - tp;
        for (int pf = 0; pf < 2; pf++) {
            best = 1e9;
            for (int it = 0; it < iters; it++) { memset(y1, 0, OC * P * 2); double t = now(); flat_v4(x, wp, b, y1, IC, OC, P, pf); t = now() - t; if (t < best) best = t; }
            printf("   v4 ocvec pf %d: %.3f ms (%.2f GMAC/s) pack %.3f ms %s\n", pf, best * 1e3, mac / best * 1e-9, tp * 1e3, memcmp(y0, y1, OC * P * 2) ? "DIFF" : "SAME");
        }
        free(wp);
        free(x); free(w); free(b); free(y0); free(y1);
    }
    return 0;
}
