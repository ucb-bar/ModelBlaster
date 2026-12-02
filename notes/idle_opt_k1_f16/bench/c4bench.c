/* c4bench.c (idle-opt K1, 2026-12-02 session 4): fp16 1x1 conv, deep small-plane shapes (FastDepth dec1.3 1280->512 @14^2,
 * encoder 7x7 / 14x14 1x1s). Deployed flat path = OC group (weights <= 32 KB) outer, pixel chunks, then IC in full:
 * the whole input (IC x P x 2 B, 500 KB at 1280 x 196) is re-read once per OC group, which cycles through an LRU L2
 * of 512 KB. Variants (all bit-exact by construction: per output acc = bias, then ic = 0..IC-1 in order; partial
 * accumulators spilled as fp32 and reloaded unchanged between IC blocks):
 *   kb  KB pack pfw : pixel chunk (one e32m4 vector) outer, IC blocks of KB, all OC tiles of 6 inner; pack = copy the
 *                     chunk's KB input vectors to a contiguous scratch first; pfw = prefetch the next tile's weight rows.
 *   diag dx / dw    : timing-only (outputs wrong): dx = every IC block reads the first block's packed input (no X misses
 *                     after the first), dw = every OC tile reads tile 0's weight rows (no W misses).
 *   c4bench CPU ITERS [shape index ...] */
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

#define TILE(NOC) do { \
 const int c0=oc0, c1=oc0+(1<NOC?1:0), c2=oc0+(2<NOC?2:0), c3=oc0+(3<NOC?3:0), c4=oc0+(4<NOC?4:0), c5=oc0+(5<NOC?5:0); \
 vfloat32m4_t a0,a1,a2,a3,a4,a5; \
 if (first) { a0=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c0]:0.0f,vl); a1=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c1]:0.0f,vl); \
   a2=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c2]:0.0f,vl); a3=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c3]:0.0f,vl); \
   a4=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c4]:0.0f,vl); a5=__riscv_vfmv_v_f_f32m4(bias?(float)bias[c5]:0.0f,vl); } \
 else { a0=__riscv_vle32_v_f32m4(pb+(size_t)c0*VL,vl); a1=__riscv_vle32_v_f32m4(pb+(size_t)c1*VL,vl); a2=__riscv_vle32_v_f32m4(pb+(size_t)c2*VL,vl); \
   a3=__riscv_vle32_v_f32m4(pb+(size_t)c3*VL,vl); a4=__riscv_vle32_v_f32m4(pb+(size_t)c4*VL,vl); a5=__riscv_vle32_v_f32m4(pb+(size_t)c5*VL,vl); } \
 const int wo=dw?0:oc0; \
 const _Float16 *q0=weight+(size_t)(wo+(c0-oc0))*IC+kb0,*q1=weight+(size_t)(wo+(c1-oc0))*IC+kb0,*q2=weight+(size_t)(wo+(c2-oc0))*IC+kb0, \
   *q3=weight+(size_t)(wo+(c3-oc0))*IC+kb0,*q4=weight+(size_t)(wo+(c4-oc0))*IC+kb0,*q5=weight+(size_t)(wo+(c5-oc0))*IC+kb0; \
 const _Float16 *xp=XB; \
 for (int k=0; k<nk; k++) { if (pfx && k+4<nk) __builtin_prefetch(xp+4*XS,0,3); \
   vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,vlh); \
   a0=__riscv_vfwmacc_vf_f32m4(a0,q0[k],x,vl); if(NOC>1)a1=__riscv_vfwmacc_vf_f32m4(a1,q1[k],x,vl); if(NOC>2)a2=__riscv_vfwmacc_vf_f32m4(a2,q2[k],x,vl); \
   if(NOC>3)a3=__riscv_vfwmacc_vf_f32m4(a3,q3[k],x,vl); if(NOC>4)a4=__riscv_vfwmacc_vf_f32m4(a4,q4[k],x,vl); if(NOC>5)a5=__riscv_vfwmacc_vf_f32m4(a5,q5[k],x,vl); xp+=XS; } \
 if (last) { _Float16 *op=out+(size_t)oc0*P+p0; \
   __riscv_vse16_v_f16m2(op,__riscv_vfncvt_f_f_w_f16m2(a0,vlh),vlh); if(NOC>1)__riscv_vse16_v_f16m2(op+P,__riscv_vfncvt_f_f_w_f16m2(a1,vlh),vlh); \
   if(NOC>2)__riscv_vse16_v_f16m2(op+2*P,__riscv_vfncvt_f_f_w_f16m2(a2,vlh),vlh); if(NOC>3)__riscv_vse16_v_f16m2(op+3*P,__riscv_vfncvt_f_f_w_f16m2(a3,vlh),vlh); \
   if(NOC>4)__riscv_vse16_v_f16m2(op+4*P,__riscv_vfncvt_f_f_w_f16m2(a4,vlh),vlh); if(NOC>5)__riscv_vse16_v_f16m2(op+5*P,__riscv_vfncvt_f_f_w_f16m2(a5,vlh),vlh); } \
 else { __riscv_vse32_v_f32m4(pb+(size_t)c0*VL,a0,vl); if(NOC>1)__riscv_vse32_v_f32m4(pb+(size_t)c1*VL,a1,vl); if(NOC>2)__riscv_vse32_v_f32m4(pb+(size_t)c2*VL,a2,vl); \
   if(NOC>3)__riscv_vse32_v_f32m4(pb+(size_t)c3*VL,a3,vl); if(NOC>4)__riscv_vse32_v_f32m4(pb+(size_t)c4*VL,a4,vl); if(NOC>5)__riscv_vse32_v_f32m4(pb+(size_t)c5*VL,a5,vl); } \
} while (0)

static float *pbuf; static _Float16 *xsb;
static void flat_kb(const _Float16 *in, const _Float16 *weight, const _Float16 *bias, _Float16 *out, int IC, int OC, size_t P,
                    int KB, int pack, int pfw, int dx, int dw)
{
    const size_t VL = __riscv_vsetvlmax_e32m4();
    float *pb = pbuf; _Float16 *xs = xsb;
    for (size_t p0 = 0; p0 < P;) {
        const size_t vl = __riscv_vsetvl_e32m4(P - p0), vlh = __riscv_vsetvl_e16m2(P - p0);
        for (int kb0 = 0; kb0 < IC; kb0 += KB) {
            const int nk = IC - kb0 < KB ? IC - kb0 : KB, first = kb0 == 0, last = kb0 + nk == IC;
            const _Float16 *XB; size_t XS; int pfx;
            if (pack) {
                if (!(dx && kb0)) for (int k = 0; k < nk; k++) {
                    if (k + 4 < nk) __builtin_prefetch(in + (size_t)(kb0 + k + 4) * P + p0, 0, 3);
                    __riscv_vse16_v_f16m2(xs + (size_t)k * VL, __riscv_vle16_v_f16m2(in + (size_t)(kb0 + k) * P + p0, vlh), vlh);
                }
                XB = xs; XS = VL; pfx = 0;
            } else { XB = in + (size_t)kb0 * P + p0; XS = P; pfx = 1; }
            for (int oc0 = 0; oc0 < OC;) {
                const int noc = OC - oc0 >= 6 ? 6 : OC - oc0 >= 4 ? 4 : 1;
                if (pfw && oc0 + noc < OC) { const int nx = oc0 + noc, ne = nx + 6 < OC ? nx + 6 : OC;
                    for (int c = nx; c < ne; c++) for (int l = 0; l < nk; l += 32) __builtin_prefetch(weight + (size_t)c * IC + kb0 + l, 0, 3); }
                if (noc == 6) TILE(6); else if (noc == 4) TILE(4); else TILE(1);
                oc0 += noc;
            }
        }
        p0 += vl;
    }
}

typedef struct { int IC, OC, H; const char *nm; } shp;
int main(int argc, char **argv)
{
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs);
    if (sched_setaffinity(0, sizeof cs, &cs)) { perror("affinity"); return 2; }
    const int iters = atoi(argv[2]);
    /* FastDepth deep / small-plane 1x1s (mobilenet encoder + dec1.3 / dec2.3), plus one large-plane control */
    shp S[] = {{1280, 512, 14, "dec1.3"}, {512, 256, 28, "dec2.3"}, {960, 160, 7, "enc 960->160@7"}, {960, 320, 7, "enc 960->320@7"},
               {576, 96, 14, "enc 576->96@14"}, {384, 64, 14, "enc 384->64@14"}, {256, 128, 56, "dec3.3"}};
    const int NS = sizeof S / sizeof S[0];
    int sel[16], ns = 0; for (int i = 3; i < argc && ns < 16; i++) sel[ns++] = atoi(argv[i]); if (!ns) for (int i = 0; i < NS; i++) sel[ns++] = i;
    pbuf = aligned_alloc(64, (size_t)2048 * 64 * 4); xsb = aligned_alloc(64, (size_t)2048 * 64 * 2);
    for (int q = 0; q < ns; q++) {
        const int si = sel[q]; const int IC = S[si].IC, OC = S[si].OC; const size_t P = (size_t)S[si].H * S[si].H;
        _Float16 *x = aligned_alloc(65536, IC * P * 2 + 65536), *w = aligned_alloc(65536, (size_t)OC * IC * 2 + 65536), *b = aligned_alloc(64, OC * 2 + 64);
        _Float16 *y0 = aligned_alloc(65536, OC * P * 2 + 65536), *y1 = aligned_alloc(65536, OC * P * 2 + 65536);
        uint32_t r = 12345;
        for (size_t i = 0; i < IC * P; i++) { r = r * 1664525u + 1013904223u; x[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 900.0f); }
        for (size_t i = 0; i < (size_t)OC * IC; i++) { r = r * 1664525u + 1013904223u; w[i] = (_Float16)(((int)(r >> 16) % 2001 - 1000) / 9000.0f); }
        for (int i = 0; i < OC; i++) b[i] = (_Float16)(i * 0.01f);
        const double mac = (double)IC * OC * P;
        double best = 1e9;
        for (int it = 0; it < iters; it++) { double t = now(); kernel_conv2d_f16(x, w, b, y0, 1, IC, S[si].H, S[si].H, OC, 1, 1, 1, 1, 0, 0, 1, 1); t = now() - t; if (t < best) best = t; }
        printf("SHAPE %s IC %d OC %d HW %d: deployed %.3f ms (%.2f GMAC/s)\n", S[si].nm, IC, OC, S[si].H, best * 1e3, mac / best * 1e-9);
        struct { int KB, pack, pfw, dx, dw; } V[] = {
            {100000, 0, 0, 0, 0}, {100000, 0, 1, 0, 0}, {64, 0, 1, 0, 0}, {128, 0, 1, 0, 0}, {256, 0, 1, 0, 0},
            {128, 1, 1, 0, 0}, {256, 1, 1, 0, 0}, {512, 1, 1, 0, 0}, {128, 1, 0, 0, 0}, {256, 1, 0, 0, 0},
            {256, 1, 1, 1, 0}, {256, 1, 1, 0, 1}, {256, 1, 1, 1, 1}};
        for (unsigned v = 0; v < sizeof V / sizeof V[0]; v++) {
            best = 1e9;
            for (int it = 0; it < iters; it++) { memset(y1, 0, OC * P * 2); double t = now(); flat_kb(x, w, b, y1, IC, OC, P, V[v].KB, V[v].pack, V[v].pfw, V[v].dx, V[v].dw); t = now() - t; if (t < best) best = t; }
            printf("   kb %6d pack %d pfw %d%s%s: %.3f ms (%.2f GMAC/s) %s\n", V[v].KB > IC ? IC : V[v].KB, V[v].pack, V[v].pfw, V[v].dx ? " DIAG-dx" : "", V[v].dw ? " DIAG-dw" : "",
                   best * 1e3, mac / best * 1e-9, (V[v].dx || V[v].dw) ? "(timing only)" : memcmp(y0, y1, OC * P * 2) ? "DIFF" : "SAME");
        }
        free(x); free(w); free(b); free(y0); free(y1);
    }
    return 0;
}
