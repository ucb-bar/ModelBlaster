/* Probes of the arithmetic the exact kernels rely on (run on the executor thread, HVX locked). The host compares
 * the results with its own IEEE arithmetic (htp_main.c "probe"). */
#include <stdlib.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_vmath.h"
#include "mbhtp_q8.h"

int mbh_f16x_dmaprobe(int64_t *st, int ns);
static inline HVX_Vector ld(const void *p) { return *(const HVX_UVector *)p; }
static inline void st(void *p, HVX_Vector v) { *(HVX_UVector *)p = v; }

typedef struct { uint8_t *s, *d; int mode, n; } cp_ctx;
static void cp_task(void *vc, int w, int nw)
{
    (void)nw;
    cp_ctx *c = vc;
    uint8_t *s = c->s + (size_t)w * c->n, *d = c->d - (size_t)0 + (size_t)w * 0;
    d = c->d + (size_t)w * c->n;
    (void)nw;
    if (c->mode == 0)
        for (int i = 0; i < c->n; i += 128) *(HVX_Vector *)(d + i) = *(const HVX_Vector *)(s + i);
    else if (c->mode == 1)
        for (int i = 0; i < c->n; i += 128) *(HVX_UVector *)(d + i) = *(const HVX_UVector *)(s + i);
    else if (c->mode == 2)
        for (int i = 0; i < c->n - 128; i += 128) *(HVX_UVector *)(d + i + 64) = *(const HVX_UVector *)(s + i + 64);
    else {                         /* mode 3: aligned copy whose source offset is a scalar load from a stack table */
        int tbl[8];
        for (int j = 0; j < 8; j++) tbl[j] = 128 * j;
        __asm__ volatile("" ::"r"(tbl) : "memory");
        for (int i = 0; i < c->n; i += 1024)
            for (int j = 0; j < 8; j++) *(HVX_Vector *)(d + i + 128 * j) = *(const HVX_Vector *)(s + i + tbl[j]);
    }
}
static void noop_task(void *vc, int w, int nw) { (void)vc; (void)w; (void)nw; }
extern void mbh_launch(mbh_task_fn fn, void *ctx, int nw);
extern void mbh_join(mbh_task_fn fn, void *ctx);
extern void mbh_spin(int on);
int mbh_test(int which, const uint8_t *src, int n, uint8_t *dst, int m, int64_t *stt, int ns)
{
    UT_PROBE(which, src, n, dst, m, stt, ns); uint64_t t0 = mbh_qt();
    if (which != 9 && which != 17 && which != 20 && which != 23 && which != 40 && which != 41) { extern void mbh_pf_res_drop(void); mbh_pf_res_drop(); }   /* r4-stu: probes may use VTCM */
    switch (which) {
    case 0: break;
    case 1: {                    /* HVX sf mul / add / sub: src = a[N] b[N]; dst = mul[N] add[N] sub[N] */
        int N = n / 8;
        if (N % 32 || m < 12 * N) return AEE_EBADPARM;
        const float *a = (const float *)src, *b = a + N;
        float *o = (float *)dst;
        for (int i = 0; i < N; i += 32) {
            HVX_Vector x = ld(a + i), y = ld(b + i);
            st(o + i, Q6_Vsf_vmpy_VsfVsf(x, y));
            st(o + N + i, Q6_Vsf_vadd_VsfVsf(x, y));
            st(o + 2 * N + i, Q6_Vsf_vsub_VsfVsf(x, y));
        }
        break;
    }
    case 2: {                    /* hf = vcvt(u.sf, v.sf): src = 64 floats per step (u = first 32, v = next 32) */
        int N = n / 4;
        if (N % 64 || m < 2 * N) return AEE_EBADPARM;
        const float *a = (const float *)src;
        for (int i = 0; i < N; i += 64) st(dst + 2 * i, Q6_Vhf_vcvt_VsfVsf(ld(a + i), ld(a + i + 32)));
        break;
    }
    case 3: {                    /* W.sf = vcvt(hf): src 64 halves per step -> 64 floats (lo then hi) */
        int N = n / 2;
        if (N % 64 || m < 4 * N) return AEE_EBADPARM;
        for (int i = 0; i < N; i += 64) {
            HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(ld(src + 2 * i));
            st(dst + 4 * i, Q6_V_lo_W(w));
            st(dst + 4 * i + 128, Q6_V_hi_W(w));
        }
        break;
    }
    case 4: {                    /* sf = conv(w) on src[0:N], w = conv(sf) on src[N:2N] */
        int N = n / 8;
        if (N % 32 || m < 8 * N) return AEE_EBADPARM;
        for (int i = 0; i < N; i += 32) {
            st(dst + 4 * i, Q6_Vsf_equals_Vw(ld(src + 4 * i)));
            st(dst + 4 * (N + i), Q6_Vw_equals_Vsf(ld(src + 4 * (N + i))));
        }
        break;
    }
    case 5: {                    /* vshuff probe: v0 = src[0:128], v1 = src[128:256]; dst = shuff(v1,v0,-1) | shuff(v1,v0,-2) */
        if (n < 256 || m < 512) return AEE_EBADPARM;
        HVX_Vector v0 = ld(src), v1 = ld(src + 128);
        HVX_VectorPair a = Q6_W_vshuff_VVR(v1, v0, -1), b = Q6_W_vshuff_VVR(v1, v0, -2);
        st(dst, Q6_V_lo_W(a)); st(dst + 128, Q6_V_hi_W(a));
        st(dst + 256, Q6_V_lo_W(b)); st(dst + 384, Q6_V_hi_W(b));
        break;
    }
    case 6: {                    /* scalar reference arithmetic: src records {int acc; float rs, ws, b} ->
                                    {float y = (float)((double)acc * ((double)rs * ws)); float y + b; float rs / ws;
                                     uint16 (f16)(y + b); uint16 pad} */
        int R = n / 16;
        if (m < 16 * R) return AEE_EBADPARM;
        for (int i = 0; i < R; i++) {
            int32_t acc; float rs, ws, b;
            memcpy(&acc, src + 16 * i, 4); memcpy(&rs, src + 16 * i + 4, 4);
            memcpy(&ws, src + 16 * i + 8, 4); memcpy(&b, src + 16 * i + 12, 4);
            const double s = (double)rs * (double)ws;
            float y = (float)((double)acc * s);
            float z = y + b, q = rs / ws;
            _Float16 hz = (_Float16)z;
            uint16_t u; memcpy(&u, &hz, 2);
            memcpy(dst + 16 * i, &y, 4); memcpy(dst + 16 * i + 4, &z, 4); memcpy(dst + 16 * i + 8, &q, 4);
            memcpy(dst + 16 * i + 12, &u, 2); memset(dst + 16 * i + 14, 0, 2);
        }
        break;
    }
    case 7: {                    /* VTCM + DMA round trip: src -> VTCM (UDMA) -> dst (UDMA), verifies the ring */
        if (n > (int)g_vtcm_size || m < n) return AEE_EBADPARM;
        mbh_inval(dst, n);
        mbh_dma_wait(mbh_dma_1d(g_vtcm, src, n));
        mbh_dma_wait(mbh_dma_1d(dst, g_vtcm, n));
        break;
    }
    case 8: {                    /* vpack probe: 4 vectors of int32 (src) -> dst = vpack(v1,v0) h:sat | vpack(v3,v2) |
                                    vpack(h1,h0) b:sat (h0, h1 = the two halfword results) | vdeal_h(v0) | vdeal_b(v0) */
        if (n < 512 || m < 640) return AEE_EBADPARM;
        HVX_Vector v0 = ld(src), v1 = ld(src + 128), v2 = ld(src + 256), v3 = ld(src + 384);
        HVX_Vector h0 = Q6_Vh_vpack_VwVw_sat(v1, v0), h1 = Q6_Vh_vpack_VwVw_sat(v3, v2);
        st(dst, h0); st(dst + 128, h1); st(dst + 256, Q6_Vb_vpack_VhVh_sat(h1, h0));
        st(dst + 384, Q6_Vh_vdeal_Vh(v0)); st(dst + 512, Q6_Vb_vdeal_Vb(v0));
        break;
    }
    case 10: {                   /* mbh_dq_exact / mbh_f2h / mbh_h2f vs the double / _Float16 expressions:
                                    src records {int acc; float rs, ws; uint32 h}; st[1..3] = mismatch counts */
        int R = n / 16, b1 = 0, b2 = 0, b3 = 0;
        uint64_t te = 0, td = 0;
        for (int i = 0; i < R; i++) {
            int32_t acc; float rs, ws; uint32_t hh;
            memcpy(&acc, src + 16 * i, 4); memcpy(&rs, src + 16 * i + 4, 4);
            memcpy(&ws, src + 16 * i + 8, 4); memcpy(&hh, src + 16 * i + 12, 4);
            uint64_t a0 = mbh_qt();
            float y1 = mbh_dq_exact(acc, rs, ws);
            uint64_t a1 = mbh_qt();
            float y2 = (float)((double)acc * ((double)rs * (double)ws));
            uint64_t a2 = mbh_qt();
            te += a1 - a0; td += a2 - a1;
            uint32_t u1, u2; memcpy(&u1, &y1, 4); memcpy(&u2, &y2, 4);
            b1 += u1 != u2;
            _Float16 h2 = (_Float16)y2; uint16_t hb2; memcpy(&hb2, &h2, 2);
            b2 += mbh_f2h(y2) != hb2;
            uint16_t hv = (uint16_t)hh; _Float16 hx; memcpy(&hx, &hv, 2);
            float g1 = mbh_h2f(hv), g2 = (float)hx; uint32_t v1, v2; memcpy(&v1, &g1, 4); memcpy(&v2, &g2, 4);
            b3 += v1 != v2 && !(g1 != g1 && g2 != g2);
        }
        if (ns > 5) { stt[1] = b1; stt[2] = b2; stt[3] = b3; stt[4] = (int64_t)te; stt[5] = (int64_t)td; }
        break;
    }
    case 11: {                   /* set g_ldbg = src[0] */
        extern int g_ldbg;
        if (n < 4) return AEE_EBADPARM;
        memcpy(&g_ldbg, src, 4);
        break;
    }
    case 12: {                   /* scalar access costs: st[1] VTCM byte loads (1024, stride 97), st[2] HVX store -> scalar load
                                    of the same line (256 pairs, stack), st[3] DDR-heap scalar loads, st[4] double dq (256),
                                    st[5] VTCM scalar stores (1024) */
        if (ns < 6) return AEE_EBADPARM;
        volatile uint8_t *vt = g_vtcm;
        uint32_t acc = 0;
        uint64_t a0 = mbh_qt();
        for (int i = 0; i < 1024; i++) acc += vt[(i * 97) & 0xfffff];
        uint64_t a1 = mbh_qt();
        HVX_Vector buf[4] __attribute__((aligned(128)));
        HVX_Vector v = Q6_V_vsplat_R(7);
        for (int i = 0; i < 256; i++) {
            v = Q6_Vw_vadd_VwVw(v, Q6_V_vsplat_R(i));
            buf[i & 3] = v;
            acc += ((volatile uint32_t *)buf)[(i & 3) * 32 + (i & 31)];
        }
        uint64_t a2 = mbh_qt();
        static uint8_t heap[1 << 20];
        for (int i = 0; i < 1024; i++) acc += ((volatile uint8_t *)heap)[(i * 97 * 13) & 0xfffff];
        uint64_t a3 = mbh_qt();
        float fy = 0;
        for (int i = 0; i < 256; i++) fy += (float)((double)(i * 12345) * ((double)1.1f * (double)(0.3f + i)));
        uint64_t a4 = mbh_qt();
        for (int i = 0; i < 1024; i++) vt[(i * 97) & 0xfffff] = (uint8_t)i;
        uint64_t a5 = mbh_qt();
        stt[1] = (int64_t)(a1 - a0); stt[2] = (int64_t)(a2 - a1); stt[3] = (int64_t)(a3 - a2); stt[4] = (int64_t)(a4 - a3);
        stt[5] = (int64_t)(a5 - a4);
        stt[0] = acc + (int)fy;
        return 0;
    }
    case 13: {                   /* HVX op throughput, one thread, 8 independent chains x iters: st[1] vmpyacc sf_hf,
                                    st[2] vmpy sf, st[3] vadd sf, st[4] vadd w, st[5] vrmpy (int8) -- qtimer ticks */
        if (ns < 6) return AEE_EBADPARM;
        const int it = 4096;
        HVX_Vector x = Q6_V_vsplat_R(0x3c003c00), y = Q6_V_vsplat_R(0x3c013c01);
        HVX_VectorPair a[8];
        HVX_Vector v[8];
        for (int i = 0; i < 8; i++) { a[i] = Q6_W_vcombine_VV(x, y); v[i] = Q6_V_vsplat_R(0x3f800000 + i); }
        uint64_t t0 = mbh_qt();
        for (int k = 0; k < it; k++) {
            for (int i = 0; i < 8; i++) a[i] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[i], x, y);
            __asm__ volatile("" : "+v"(x));
        }
        uint64_t t1 = mbh_qt();
        for (int k = 0; k < it; k++) {
            for (int i = 0; i < 8; i++) v[i] = Q6_Vsf_vmpy_VsfVsf(v[i], y);
            __asm__ volatile("" : "+v"(y));
        }
        uint64_t t2 = mbh_qt();
        for (int k = 0; k < it; k++) {
            for (int i = 0; i < 8; i++) v[i] = Q6_Vsf_vadd_VsfVsf(v[i], y);
            __asm__ volatile("" : "+v"(y));
        }
        uint64_t t3 = mbh_qt();
        for (int k = 0; k < it; k++) {
            for (int i = 0; i < 8; i++) v[i] = Q6_Vw_vadd_VwVw(v[i], y);
            __asm__ volatile("" : "+v"(y));
        }
        uint64_t t4 = mbh_qt();
        for (int k = 0; k < it; k++) {
            for (int i = 0; i < 8; i++) v[i] = Q6_Vw_vrmpyacc_VwVbVb(v[i], x, y);
            __asm__ volatile("" : "+v"(y));
        }
        uint64_t t5 = mbh_qt();
        HVX_Vector sum = Q6_V_lo_W(a[0]);
        for (int i = 0; i < 8; i++) sum = Q6_V_vor_VV(sum, Q6_V_vor_VV(v[i], Q6_V_hi_W(a[i])));
        *(HVX_UVector *)dst = sum;
        stt[1] = (int64_t)(t1 - t0); stt[2] = (int64_t)(t2 - t1); stt[3] = (int64_t)(t3 - t2); stt[4] = (int64_t)(t4 - t3); stt[5] = (int64_t)(t5 - t4);
        return 0;
    }
    case 14: {                   /* VTCM copy throughput (qtimer ticks): st[1..3] aligned / HVX_UVector aligned / unaligned+64,
                                    one thread, 1 MB; st[4..6] the same on all HVX threads (4 MB total); st[7] 1-thread vmpy sf
                                    dependent chain x4096 */
        if (ns < 8) return AEE_EBADPARM;
        extern uint8_t *g_vtcm;
        static struct { uint8_t *s, *d; int mode, n; } cc;
        cc.s = g_vtcm; cc.d = g_vtcm + (4u << 20);
        for (int t = 0; t < 2; t++)
            for (int mode = 0; mode < 3; mode++) {
                if (!t && mode == 2) {     /* replaces the 1-thread unaligned slot: mode 3 (scalar table load per copy) */
                    cc.mode = 3; cc.n = 1 << 20;
                    uint64_t a1 = mbh_qt();
                    cp_task(&cc, 0, 1);
                    stt[3] = (int64_t)(mbh_qt() - a1);
                    continue;
                }
                cc.mode = mode; cc.n = 1 << 20;
                uint64_t a0 = mbh_qt();
                if (!t) cp_task(&cc, 0, 1);
                else mbh_parallel(cp_task, &cc, mbh_nworkers());
                stt[1 + 3 * t + mode] = (int64_t)(mbh_qt() - a0);
            }
        HVX_Vector y = Q6_V_vsplat_R(0x3f800001), v = y;
        uint64_t a0 = mbh_qt();
        for (int k = 0; k < 4096; k++) v = Q6_Vsf_vmpy_VsfVsf(v, y);
        stt[7] = (int64_t)(mbh_qt() - a0);
        *(HVX_UVector *)dst = v;
        return 0;
    }
    case 15: {                   /* HMX fp16, one 32 x 32 x 32 tile product: src = A tile | W tile | bias (2048 | 2048 | 256 bytes,
                                    host-packed layouts); dst = output tile (2048 bytes); m >= 2048. src[4352..4355] = number of
                                    k tiles to accumulate (the same A / W repeated, default 1) */
        extern uint8_t *g_vtcm;
        if (n < 4352 || m < 2048) return AEE_EBADPARM;
        uint8_t *V = g_vtcm;
        memcpy(V, src, 4096);
        memcpy(V + 4096, src + 4096, 256);
        int rep = 1;
        if (n >= 4356) memcpy(&rep, src + 4352, 4);
        if (rep < 1 || rep > 32) rep = 1;
        for (int i = 1; i < rep; i++) { memcpy(V + 8192 + (i - 1) * 2048, src, 2048); }
        uint8_t *A = V, *W = V + 2048, *S = V + 4096, *O = V + 6144;
        uint8_t *Ab = V + 8192 - 2048 * 0;
        /* rep > 1: A tiles at V (first) and V + 8192.. (copies); W tiles: the same W repeated at V + 2048 + .. -> lay out
           contiguous kt tiles for both */
        uint8_t *AA = V + 131072, *WW = V + 262144;
        for (int i = 0; i < rep; i++) { memcpy(AA + i * 2048, src, 2048); memcpy(WW + i * 2048, src + 2048, 2048); }
        (void)A; (void)W; (void)Ab;
        __asm__ volatile("bias = mxmem2(%0)\n" ::"r"((uint32_t)(uintptr_t)S) : "memory");
        __asm__ volatile("mxclracc.hf\n" ::: "memory");
        const uint32_t rng = 2048u * (uint32_t)rep - 1;
        __asm__ volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n" ::"r"(rng), "r"(AA), "r"(WW) : "memory");
        __asm__ volatile("mxmem(%0, %1):after.hf = acc\n" ::"r"(O), "r"(0) : "memory");
        __asm__ volatile("syncht\n" ::: "memory");
        memcpy(dst, O, 2048);
        return 0;
    }
    case 16: {                   /* mbh_qscale vs scalar IEEE: src = n floats (n % 32 == 0); st[1] s mismatches, st[2] inv
                                    mismatches, st[3] bad lanes, st[4] first mismatching index (or -1) */
        if (ns < 5) return AEE_EBADPARM;
        const float *a = (const float *)src;
        int64_t ms = 0, mi = 0, nb = 0, first = -1;
        for (int i = 0; i + 32 <= n / 4; i += 32) {
            HVX_Vector av = *(const HVX_UVector *)(a + i), sv, iv;
            HVX_VectorPred bad;
            mbh_qscale(av, &sv, &iv, &bad);
            float so[32] __attribute__((aligned(128))), io[32] __attribute__((aligned(128)));
            int32_t bo[32] __attribute__((aligned(128)));
            *(HVX_Vector *)so = sv; *(HVX_Vector *)io = iv; *(HVX_Vector *)bo = Q6_V_vand_QR(bad, -1);
            for (int j = 0; j < 32; j++) {
                if (bo[j]) { nb++; continue; }
                const float sr = a[i + j] / 127.0f, ir = 1.0f / sr;
                if (memcmp(&sr, &so[j], 4)) { ms++; if (first < 0) first = i + j; }
                if (memcmp(&ir, &io[j], 4)) { mi++; if (first < 0) first = i + j; }
            }
        }
        stt[1] = ms; stt[2] = mi; stt[3] = nb; stt[4] = first;
        return 0;
    }
    case 30: case 31: return mbh_q8_test(which, src, n, dst, m, stt, ns);   /* static W8A8 kinds (mbhtp_q8.c) */
    case 9: {                    /* linear debug counters (read and reset) */
        extern uint64_t g_lstat[24];
        if (m < 64) return AEE_EBADPARM;
        memcpy(dst, g_lstat, m >= 192 ? 192 : (m >= 128 ? 128 : 64));
        memset(g_lstat, 0, 192);
        break;
    }
    case 18: {                   /* HVX fp op throughput, one thread, 8 chains x 4096: st[1] vmpy sf, st[2] vmpy qf32 (qf32 x qf32),
                                    st[3] vadd qf32, st[4] vmpy hf (IEEE), st[5] vmpy qf16, st[6] vadd hf -- qtimer ticks */
        if (ns < 7) return AEE_EBADPARM;
        const int it = 4096;
        HVX_Vector y = Q6_V_vsplat_R(0x3f800001), yh = Q6_V_vsplat_R(0x3c013c01), v[8];
        uint64_t t[7];
        for (int i = 0; i < 8; i++) v[i] = Q6_V_vsplat_R(0x3f800000 + i);
        t[0] = mbh_qt();
        for (int k = 0; k < it; k++) { for (int i = 0; i < 8; i++) v[i] = Q6_Vsf_vmpy_VsfVsf(v[i], y); __asm__ volatile("" : "+v"(y)); }
        t[1] = mbh_qt();
        for (int i = 1; i < 8; i++) v[0] = Q6_V_vxor_VV(v[0], v[i]);
        __asm__ volatile("" : "+v"(v[0]));
        for (int k = 0; k < it; k++) { for (int i = 0; i < 8; i++) v[i] = Q6_Vqf32_vmpy_Vqf32Vqf32(v[i], y); __asm__ volatile("" : "+v"(y)); }
        t[2] = mbh_qt();
        for (int i = 1; i < 8; i++) v[0] = Q6_V_vxor_VV(v[0], v[i]);
        __asm__ volatile("" : "+v"(v[0]));
        for (int k = 0; k < it; k++) { for (int i = 0; i < 8; i++) v[i] = Q6_Vqf32_vadd_Vqf32Vqf32(v[i], y); __asm__ volatile("" : "+v"(y)); }
        t[3] = mbh_qt();
        for (int i = 1; i < 8; i++) v[0] = Q6_V_vxor_VV(v[0], v[i]);
        __asm__ volatile("" : "+v"(v[0]));
        for (int i = 0; i < 8; i++) v[i] = Q6_V_vsplat_R(0x3c003c00 + i);
        for (int k = 0; k < it; k++) { for (int i = 0; i < 8; i++) v[i] = Q6_Vhf_vmpy_VhfVhf(v[i], yh); __asm__ volatile("" : "+v"(yh)); }
        t[4] = mbh_qt();
        for (int i = 1; i < 8; i++) v[0] = Q6_V_vxor_VV(v[0], v[i]);
        __asm__ volatile("" : "+v"(v[0]));
        for (int k = 0; k < it; k++) { for (int i = 0; i < 8; i++) v[i] = Q6_Vqf16_vmpy_Vqf16Vqf16(v[i], yh); __asm__ volatile("" : "+v"(yh)); }
        t[5] = mbh_qt();
        for (int i = 1; i < 8; i++) v[0] = Q6_V_vxor_VV(v[0], v[i]);
        __asm__ volatile("" : "+v"(v[0]));
        for (int k = 0; k < it; k++) { for (int i = 0; i < 8; i++) v[i] = Q6_Vhf_vadd_VhfVhf(v[i], yh); __asm__ volatile("" : "+v"(yh)); }
        t[6] = mbh_qt();
        for (int i = 1; i < 8; i++) v[0] = Q6_V_vxor_VV(v[0], v[i]);
        __asm__ volatile("" : "+v"(v[0]));
        for (int i = 0; i < 6; i++) stt[1 + i] = (int64_t)(t[i + 1] - t[i]);
        st((uint8_t *)dst, v[0]);
        if (ns >= 11) {           /* st[7] hexp_neg, st[8] hsigmoid, st[9] vexp_fast (sf), st[10] hgelu: 8 chains x 512 */
            uint64_t u[5];
            for (int i = 0; i < 8; i++) v[i] = Q6_Vh_vsplat_R(0xBC00 + 16 * i);      /* -1 .. */
            u[0] = mbh_qt();
            for (int k = 0; k < 512; k++) for (int i = 0; i < 8; i++) v[i] = Q6_Vhf_vsub_VhfVhf(hexp_neg(v[i]), Q6_Vh_vsplat_R(0x3C00));
            u[1] = mbh_qt();
            for (int i = 1; i < 8; i++) v[0] = Q6_V_vxor_VV(v[0], v[i]);
            for (int k = 0; k < 512; k++) for (int i = 0; i < 8; i++) v[i] = hsigmoid(v[i]);
            u[2] = mbh_qt();
            for (int i = 1; i < 8; i++) v[0] = Q6_V_vxor_VV(v[0], v[i]);
            for (int i = 0; i < 8; i++) v[i] = Q6_V_vsplat_R(0xBF800000 + i);
            for (int k = 0; k < 512; k++) for (int i = 0; i < 8; i++) v[i] = Q6_Vsf_vsub_VsfVsf(vexp_fast(v[i]), Q6_V_vsplat_R(0x3f800000));
            u[3] = mbh_qt();
            for (int i = 1; i < 8; i++) v[0] = Q6_V_vxor_VV(v[0], v[i]);
            for (int i = 0; i < 8; i++) v[i] = Q6_Vh_vsplat_R(0x3C00 + 16 * i);
            for (int k = 0; k < 512; k++) for (int i = 0; i < 8; i++) v[i] = hgelu(v[i]);
            u[4] = mbh_qt();
            for (int i = 1; i < 8; i++) v[0] = Q6_V_vxor_VV(v[0], v[i]);
            st((uint8_t *)dst + 128, v[0]);
            for (int i = 0; i < 4; i++) stt[7 + i] = (int64_t)(u[i + 1] - u[i]);
        }
        break;
    }
    case 19:                     /* UDMA 2D throughput vs row size (dsp/mbhtp_f16x.c) */
        return mbh_f16x_dmaprobe(stt, ns);
    case 22: {                   /* fixed costs, 100 reps each (qtimer ticks): st[1] mbh_parallel(noop) spinning, st[2] UDMA 128 B
                                    DDR -> VTCM + wait, st[3] 8 KB DDR -> VTCM, st[4] 8 KB VTCM -> VTCM, st[5] 8 KB VTCM -> DDR,
                                    st[6] cache clean 16 B, st[7] launch + join (noop) spinning, st[8] mbh_parallel sleeping */
        if (ns < 9 || n < 8192 || m < 8192) return AEE_EBADPARM;
        uint64_t t[9];
        const int nw = mbh_nworkers();
        mbh_spin(1);
        for (int i = 0; i < 10; i++) mbh_parallel(noop_task, NULL, nw);
        t[0] = mbh_qt();
        for (int i = 0; i < 100; i++) mbh_parallel(noop_task, NULL, nw);
        t[1] = mbh_qt();
        for (int i = 0; i < 100; i++) mbh_dma_wait(mbh_dma_1d(g_vtcm, src, 128));
        t[2] = mbh_qt();
        for (int i = 0; i < 100; i++) mbh_dma_wait(mbh_dma_1d(g_vtcm, src, 8192));
        t[3] = mbh_qt();
        for (int i = 0; i < 100; i++) mbh_dma_wait(mbh_dma_1d(g_vtcm + 65536, g_vtcm, 8192));
        t[4] = mbh_qt();
        for (int i = 0; i < 100; i++) mbh_dma_wait(mbh_dma_1d(dst, g_vtcm, 8192));
        t[5] = mbh_qt();
        for (int i = 0; i < 100; i++) mbh_clean(dst + 64 * (i & 15), 16);
        t[6] = mbh_qt();
        for (int i = 0; i < 100; i++) { mbh_launch(noop_task, NULL, nw); mbh_join(noop_task, NULL); }
        t[7] = mbh_qt();
        mbh_spin(0);
        for (int i = 0; i < 100; i++) mbh_parallel(noop_task, NULL, nw);
        t[8] = mbh_qt();
        for (int i = 1; i < 9; i++) stt[i] = (int64_t)(t[i] - t[i - 1]);
        break;
    }
    case 42: case 43: { extern int mbh_stu_probe(int, const uint8_t *, int, uint8_t *, int, int64_t *, int); return mbh_stu_probe(which, src, n, dst, m, stt, ns); }   /* r4-stu */
    case 23: {                   /* trace: src[0] = enable; dst = n | n x {op | kind << 16} | n x 8 stamps (read and reset) */
        int en = 0;
        if (n >= 4) memcpy(&en, src, 4);
        const uint32_t k = g_tr_n;
        if ((uint32_t)m >= 4 + k * 4 + k * 64) {
            memcpy(dst, &k, 4);
            memcpy(dst + 4, g_tr_op, k * 4);
            memcpy(dst + 4 + k * 4, g_tr, k * 64);
        }
        g_tr_n = 0;
        g_tron = en;
        break;
    }
    case 24: {                   /* mailbox on / off (src[0]); the host mapped it in slot MBH_MB_SLOT */
        extern void mbh_mb_set(int on);
        int on = 0;
        if (n >= 4) memcpy(&on, src, 4);
        mbh_mb_set(on);
        break;
    }
    case 20: {                   /* cross-op weight prefetch counters (read and reset) */
        extern uint64_t g_pfstat[8];
        if (m < 64) return AEE_EBADPARM;
        memcpy(dst, g_pfstat, 64);
        memset(g_pfstat, 0, 64);
        break;
    }
    case 21: {                   /* set the prefetch descriptor chunk (bytes, src[0]) */
        extern uint32_t g_pf_chunk;
        uint32_t c;
        if (n < 4) return AEE_EBADPARM;
        memcpy(&c, src, 4);
        if (c >= 4096) g_pf_chunk = c & ~127u;
        if (n >= 8) { extern uint32_t g_pf_cap; memcpy(&c, src + 4, 4); if (c) g_pf_cap = c; }
        break;
    }
    case 25: { extern int mbh_fd_stat(uint8_t *, int); if (mbh_fd_stat(dst, m)) return AEE_EBADPARM; break; }   /* fd per-call counters */
    case 17: {                   /* fp16 HMX kind counters (read and reset) */
        extern uint64_t g_f16stat[8];
        if (m < 64) return AEE_EBADPARM;
        memcpy(dst, g_f16stat, 64);
        memset(g_f16stat, 0, 64);
        break;
    }
    case 40: { extern int mbh_hexp_probe(const uint8_t *, int, uint8_t *, int, int64_t *, int); return mbh_hexp_probe(src, n, dst, m, stt, ns); }   /* r4-clip: hexp table */
    default: return AEE_EBADPARM;
    }
    if (ns > 0) stt[0] = (int64_t)(mbh_qt() - t0);
    return 0;
}
