/* fp16 HMX kinds (opt-in plan variant: the K3 fp16 plans, bounded error).
 *
 * MBH_LIN16: y = act(x W^T + b) [+ addend], binary16 in and out, on HMX fp16. The K3 fp16 contract (fp32 accumulation
 * in k order, one rounding) is not reproducible on HMX (15-bit significand, round-to-odd accumulator, REPORT 16b.3);
 * this kind is the QAIRT-FP16-like path and is used only for plans run with HTP_F16HMX=1. The bias (rounded to
 * binary16) is added inside the accumulator by the per-column convert bias before the one binary16 rounding; the fused
 * activation / addend (graph fusion of the following relu / gelu / sigmoid / silu / add) are applied to the rounded
 * linear output in fp32 and rounded once more, as the unfused ops would.
 *
 * Layouts (REPORT 12.3): 32 x 32 binary16 tiles, element (r, c) at half (r/2)*64 + c*2 + r%2; activation tiles (r = row,
 * c = k), weight tiles (r = k, c = output column), output tiles (r = row, c = column). Weights are packed at prepare as
 * [nt][kt] tiles (column-tile major), bias blocks [nt][256 bytes] (word c = {1.0, b_c}).
 *
 * Per row block (MB rows): rows staged by UDMA in 64-row chunks (double-buffered) and packed by HVX shuffles into
 * activation tiles; weights resident in VTCM or streamed in double-buffered column panels; per panel of pc column
 * tiles the executor runs HMX while the HVX workers unpack the previous panel (vdeal), apply the epilogue and the
 * executor UDMAs the rows out. */
#include <stdlib.h>
#include <math.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_vmath.h"

#define T16 2048u
extern void mbh_launch(mbh_task_fn fn, void *ctx, int nw);
extern void mbh_join(mbh_task_fn fn, void *ctx);
uint64_t g_f16stat[8];                     /* qtimer ticks: 0 stage+pack, 1 hmx, 2 epilogue join, 3 weight wait, 4 calls, 5 conv phase split */

static inline void hmx_bias(const void *b) { __asm__ volatile("bias = mxmem2(%0)\n" ::"r"((uint32_t)(uintptr_t)b) : "memory"); }
static inline void hmx_tile(const uint8_t *A, const uint8_t *W, int n, uint8_t *O)
{
    __asm__ volatile("mxclracc.hf\n" ::: "memory");
    for (int k = 0; k < n; k += 32) {
        const int m = n - k < 32 ? n - k : 32;
        const uint32_t rng = 2048u * (uint32_t)m - 1;
        __asm__ volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n" ::"r"(rng),
                         "r"(A + (size_t)k * T16), "r"(W + (size_t)k * T16) : "memory");
    }
    __asm__ volatile("mxmem(%0, %1):after.hf = acc\n" ::"r"(O), "r"(0) : "memory");
}

/* ---- pack: rows [r0, r0 + n) of a staging chunk (row stride sstr bytes, Kp columns) -> activation tiles [rt][kt] ---- */
/* htp-qnn252-tf2 rzmm (htp_tf.c): the rows of a resize W-matmul computed from the resize's input (VTCM copy, row stride
 * sstr) by rszh's 2-tap fp32 arithmetic (rz_task in mbhtp_f16x.c: y = RN16((0 + x_a w_a) + x_b w_b)) instead of staged */
typedef struct { const uint8_t *X; const int32_t *tab; int H, OH, M, m0; } rz16;
typedef struct { const uint8_t *stg; uint32_t sstr; uint8_t *tiles; int kt, r0, npair, nseg; atomic_int next; const rz16 *rz; } pk16;
typedef struct { const uint8_t *x0, *x1; HVX_Vector va, vb; int z; } rzrow;
static inline void rz_row(const rz16 *z, int m, uint32_t sstr, rzrow *r)
{
    r->z = m >= z->M;
    if (r->z) return;
    const int ch = m / z->OH, oh = m - ch * z->OH;
    const int32_t *t = z->tab + 4 * oh;
    float fa, fb;
    memcpy(&fa, &t[2], 4);
    memcpy(&fb, &t[3], 4);
    r->x0 = z->X + ((size_t)ch * z->H + t[0]) * sstr; r->x1 = z->X + ((size_t)ch * z->H + t[1]) * sstr;
    r->va = fsplat(fa); r->vb = fsplat(fb);
}
static inline HVX_Vector rz_seg(const rzrow *r, int s)
{
    if (r->z) return Q6_V_vzero();
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_VectorPair p0 = Q6_Wsf_vcvt_Vhf(vld(r->x0 + 128 * s)), p1 = Q6_Wsf_vcvt_Vhf(vld(r->x1 + 128 * s));
    HVX_Vector lo = Q6_Vsf_vadd_VsfVsf(zero, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p0), r->va));
    HVX_Vector hi = Q6_Vsf_vadd_VsfVsf(zero, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p0), r->va));
    lo = Q6_Vsf_vadd_VsfVsf(lo, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p1), r->vb));
    hi = Q6_Vsf_vadd_VsfVsf(hi, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p1), r->vb));
    return Q6_Vhf_vcvt_VsfVsf(lo, hi);
}
static void pk16_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    pk16 *p = vc;
    if (p->rz)
        for (;;) {
            const int k = atomic_fetch_add(&p->next, 4);
            if (k >= p->npair) return;
            const int ke = k + 4 < p->npair ? k + 4 : p->npair;
            for (int pr = k; pr < ke; pr++) {
                const int gr = p->r0 + 2 * pr, rt = gr >> 5, off = ((gr & 31) >> 1) * 128, m = p->rz->m0 + 2 * pr;
                uint8_t *d = p->tiles + (size_t)rt * p->kt * T16 + off;
                rzrow ra, rb;
                rz_row(p->rz, m, p->sstr, &ra);
                rz_row(p->rz, m + 1, p->sstr, &rb);
                for (int s = 0; s < p->nseg; s++) {
                    HVX_VectorPair q = Q6_W_vshuff_VVR(rz_seg(&rb, s), rz_seg(&ra, s), -2);
                    vst(d + (size_t)(2 * s) * T16, Q6_V_lo_W(q));
                    vst(d + (size_t)(2 * s + 1) * T16, Q6_V_hi_W(q));
                }
            }
        }
    for (;;) {
        const int k = atomic_fetch_add(&p->next, 4);
        if (k >= p->npair) break;
        const int ke = k + 4 < p->npair ? k + 4 : p->npair;
        for (int pr = k; pr < ke; pr++) {
            const uint8_t *r0 = p->stg + (size_t)(2 * pr) * p->sstr, *r1 = r0 + p->sstr;
            const int gr = p->r0 + 2 * pr, rt = gr >> 5, off = ((gr & 31) >> 1) * 128;
            uint8_t *d = p->tiles + (size_t)rt * p->kt * T16 + off;
            for (int s = 0; s < p->nseg; s++) {
                HVX_VectorPair q = Q6_W_vshuff_VVR(vld(r1 + 128 * s), vld(r0 + 128 * s), -2);
                vst(d + (size_t)(2 * s) * T16, Q6_V_lo_W(q));
                vst(d + (size_t)(2 * s + 1) * T16, Q6_V_hi_W(q));
            }
        }
    }
}

/* ---- epilogue: unpack C tiles [rt][pc] of one panel -> out rows [rows][pc*32] (+ act, + addend rows) ---- */
typedef struct {
    const uint8_t *C;
    uint16_t *out;
    const uint16_t *add;
    int pc, npair, act;
    atomic_int next;
    const uint16_t *ls;                      /* EPI_LSADD: per-column scale of this panel (VTCM) */
    uint16_t *lnout;                         /* layer norm of the output rows or NULL (htp-dav2 lsadd: pc = all columns; MBH_F_LN) */
    const float *gam, *bet;                  /* its gamma / beta (NULL = none), eps */
    float eps;
    int ln4;                                 /* htp-qnn252-tf: layer norm four rows interleaved (ln_rows4; C % 64 == 0) */
    const uint16_t *add2;                    /* r4-dav2 conv16k add2: a second addend after the first rounding (or NULL) */
    int ar, ost, ast, ast2, aout;            /* r4-dav2 VTCM arena unpack (cj16_unpack_ar): row strides of out / add / add2 */
    const HVX_Vector *msk;                   /* per-vector pixel masks (0xffff: ow < OW), index cp % nmsk */
    int nmsk;
} ep16;
/* erf by Abramowitz-Stegun 7.1.28 (|err| <= 3e-7, no exp): 1 - (1 + a1 z + ... + a6 z^6)^-16, odd */
static inline HVX_Vector verf_as28(HVX_Vector x)
{
    const HVX_Vector sgn = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x80000000));
    const HVX_Vector z = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff)), fsplat(6.0f));
    HVX_Vector p = fsplat(0.0000430638f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, z), fsplat(0.0002765672f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, z), fsplat(0.0001520143f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, z), fsplat(0.0092705272f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, z), fsplat(0.0422820123f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, z), fsplat(0.0705230784f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, z), fsplat(1.0f));
    p = Q6_Vsf_vmpy_VsfVsf(p, p); p = Q6_Vsf_vmpy_VsfVsf(p, p); p = Q6_Vsf_vmpy_VsfVsf(p, p); p = Q6_Vsf_vmpy_VsfVsf(p, p);
    return Q6_V_vor_VV(Q6_Vsf_vsub_VsfVsf(fsplat(1.0f), vrecip2(p)), sgn);
}
/* elementwise kind of a fused epilogue on fp32 lanes (order-free: hf -> sf pairs -> hf keeps lane order) */
#define EPI_QGELU 20
#define EPI_MISH 23                          /* x tanh(softplus(x)), fp32 lanes */
#define EPI_SF 100                           /* act + EPI_SF: fp32 math (HTP_EPI_SF, debug / reference) */
static float g_epi_c;                        /* EPI_QGELU constant of the running op */
static inline __attribute__((always_inline)) HVX_Vector epi_act(int act, HVX_Vector a)
{
    if (act == EPI_MISH) {                   /* x tanh(softplus(x)) = x n / (n + 2), n = e^x (e^x + 2); = x for x > 20 */
        const HVX_Vector ex = vexp_fast(Q6_Vsf_vmin_VsfVsf(a, fsplat(20.0f)));
        const HVX_Vector n = Q6_Vsf_vmpy_VsfVsf(ex, Q6_Vsf_vadd_VsfVsf(ex, fsplat(2.0f)));
        return Q6_Vsf_vmpy_VsfVsf(a, Q6_Vsf_vmpy_VsfVsf(n, vrecip2(Q6_Vsf_vadd_VsfVsf(n, fsplat(2.0f)))));
    }
    if (act == EPI_MISH + EPI_SF) return Q6_Vsf_vmpy_VsfVsf(a, vtanh(vsoftplus(a)));     /* HTP_EPI_SF reference math */
    if (act == EPI_QGELU) return Q6_Vsf_vmpy_VsfVsf(a, vsigmoid_fast(Q6_Vsf_vmpy_VsfVsf(a, fsplat(g_epi_c))));
    if (act == EW_SIGMOID) return vsigmoid_fast(a);
    if (act == EW_SILU) return Q6_Vsf_vmpy_VsfVsf(a, vsigmoid_fast(a));
    if (act == EW_GELU)
        return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fsplat(0.5f), a),
                                  Q6_Vsf_vadd_VsfVsf(fsplat(1.0f), verf_as28(Q6_Vsf_vmpy_VsfVsf(a, fsplat(0.70710678118654752f)))));
    return ew(act, a, a, a);
}
static uint16_t g_epi_ch;                    /* EPI_QGELU constant as binary16 bits */
#define EPI_SWA 21                           /* swiglu, the linear is the gate: y = silu(h) * addend */
#define EPI_SWB 22                           /* swiglu, the linear is the up projection: y = silu(addend) * h */
static inline __attribute__((always_inline)) HVX_Vector act16(HVX_Vector h, const uint16_t *ad, const int act)
{
    HVX_Vector y;
    switch (act) {
    case 0: y = h; break;
    case EW_RELU: y = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(h, Q6_V_vzero()), h, Q6_V_vzero()); break;
    case 56: y = Q6_Vhf_vmin_VhfVhf(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(h, Q6_V_vzero()), h, Q6_V_vzero()), Q6_Vh_vsplat_R(0x4600)); break;   /* EPI_RELU6 (FastDepth variant, src/htp_fd.c) */
    case EPI_QGELU: y = hmul(h, hsigmoid(hmul(h, Q6_Vh_vsplat_R(g_epi_ch)))); break;
    case EW_SIGMOID: y = hsigmoid(h); break;
    case EW_SILU: y = hmul(h, hsigmoid(h)); break;
    case EW_GELU: y = hgelu(h); break;
    case EPI_SWA: if (!ad) return h; return hmul(hmul(h, hsigmoid(h)), vld(ad));
    case EPI_SWB: { if (!ad) return h; const HVX_Vector g = vld(ad); return hmul(hmul(g, hsigmoid(g)), h); }
    case EW_GELU_TANH:                         /* x sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3)) */
        y = hmul(h, hsigmoid(hmul(h, hadd(Q6_Vh_vsplat_R(0x3E62), hmul(hmul(h, h), Q6_Vh_vsplat_R(0x2C91))))));
        break;
    default: {                                 /* fp32 lanes: lo = even, hi = odd; vcvt(lo, hi) interleaves back */
        HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(h);
        const int a2 = act == EPI_MISH + EPI_SF ? act : act >= EPI_SF ? act - EPI_SF : act;
        y = Q6_Vhf_vcvt_VsfVsf(epi_act(a2, Q6_V_lo_W(w)), epi_act(a2, Q6_V_hi_W(w)));
    }
    }
    return ad ? hadd(y, vld(ad)) : y;
}
/* MBH_F_LN: layer norm of one binary16 row of C (multiple of 64) elements, the arithmetic of the glue norm_task (fp32
 * vector sums, pairwise tree, mean, centred variance, scalar sqrt / division), so the fused result equals the unfused
 * hvx_norm op's */
static inline float ln_hsum(HVX_Vector v)
{
    for (int sh = 64; sh >= 4; sh >>= 1) v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, sh));
    int32_t i = Q6_R_vextract_VR(v, 0);
    float f;
    memcpy(&f, &i, 4);
    return f;
}
static inline void ln_row(const ep16 *e, const uint8_t *pa, uint8_t *po, int C)
{
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector s = zero, s2 = zero;
    for (int k = 0; k < C; k += 64) {
        HVX_Vector a0, a1;
        ld64(pa + (size_t)k * 2, 1, &a0, &a1);
        s = Q6_Vsf_vadd_VsfVsf(s, a0);
        s2 = Q6_Vsf_vadd_VsfVsf(s2, a1);
    }
    const float mean = ln_hsum(Q6_Vsf_vadd_VsfVsf(s, s2)) / (float)C;
    HVX_Vector mv = fsplat(mean), v = zero, v2 = zero;
    for (int k = 0; k < C; k += 64) {
        HVX_Vector a0, a1;
        ld64(pa + (size_t)k * 2, 1, &a0, &a1);
        a0 = Q6_Vsf_vsub_VsfVsf(a0, mv);
        a1 = Q6_Vsf_vsub_VsfVsf(a1, mv);
        v = Q6_Vsf_vadd_VsfVsf(v, Q6_Vsf_vmpy_VsfVsf(a0, a0));
        v2 = Q6_Vsf_vadd_VsfVsf(v2, Q6_Vsf_vmpy_VsfVsf(a1, a1));
    }
    const float rstd = 1.0f / sqrtf(ln_hsum(Q6_Vsf_vadd_VsfVsf(v, v2)) / (float)C + e->eps);
    mv = fsplat(mean);
    const HVX_Vector rv = fsplat(rstd);
    for (int k = 0; k < C; k += 64) {
        HVX_Vector a0, a1;
        ld64(pa + (size_t)k * 2, 1, &a0, &a1);
        a0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a0, mv), rv);
        a1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a1, mv), rv);
        if (e->gam) { a0 = Q6_Vsf_vmpy_VsfVsf(a0, vld(e->gam + k)); a1 = Q6_Vsf_vmpy_VsfVsf(a1, vld(e->gam + k + 32)); }
        if (e->bet) { a0 = Q6_Vsf_vadd_VsfVsf(a0, vld(e->bet + k)); a1 = Q6_Vsf_vadd_VsfVsf(a1, vld(e->bet + k + 32)); }
        st64(po + (size_t)k * 2, 1, a0, a1);
    }
}
static void ln_rows4(const uint16_t *x0, int xs, uint16_t *o0, int os, int C, const float *gam, const float *bet, float eps);
static void ln_rows4_2p(const uint16_t *x0, int xs, uint16_t *o0, int os, int C, const float *gam, const float *bet, float eps);
static inline __attribute__((always_inline)) void ep16_units(ep16 *e, const int ACT, const int ADD)
{
    /* work items: two row pairs, all column pairs (no integer division in the loop: Hexagon divides in software) */
    const int ncp = e->pc / 2, ostr = e->pc * 32;
    for (;;) {
        const int k = atomic_fetch_add(&e->next, 2);
        if (k >= e->npair) break;
        const int ke = k + 2 < e->npair ? k + 2 : e->npair;
        for (int rp = k; rp < ke; rp++) {
            const int rt = rp >> 4, pr = rp & 15;
            const uint8_t *c = e->C + (size_t)rt * e->pc * T16 + pr * 128;
            uint16_t *o0 = e->out + (size_t)(2 * rp) * ostr, *o1 = o0 + ostr;
            const uint16_t *a0 = ADD ? e->add + (size_t)(2 * rp) * ostr : NULL;
            int cp = 0;
            for (; cp + 2 <= ncp; cp += 2, c += 4 * T16, o0 += 128, o1 += 128) {   /* four independent chains */
                HVX_VectorPair d = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                HVX_VectorPair f = Q6_W_vdeal_VVR(vld(c + 3 * T16), vld(c + 2 * T16), -2);
                const HVX_Vector y0 = act16(Q6_V_lo_W(d), ADD ? a0 + cp * 64 : NULL, ACT);
                const HVX_Vector y1 = act16(Q6_V_hi_W(d), ADD ? a0 + ostr + cp * 64 : NULL, ACT);
                const HVX_Vector y2 = act16(Q6_V_lo_W(f), ADD ? a0 + cp * 64 + 64 : NULL, ACT);
                const HVX_Vector y3 = act16(Q6_V_hi_W(f), ADD ? a0 + ostr + cp * 64 + 64 : NULL, ACT);
                vst(o0, y0);
                vst(o1, y1);
                vst(o0 + 64, y2);
                vst(o1 + 64, y3);
            }
            for (; cp < ncp; cp++, c += 2 * T16, o0 += 64, o1 += 64) {
                HVX_VectorPair d = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                const HVX_Vector y0 = act16(Q6_V_lo_W(d), ADD ? a0 + cp * 64 : NULL, ACT);
                const HVX_Vector y1 = act16(Q6_V_hi_W(d), ADD ? a0 + ostr + cp * 64 : NULL, ACT);
                vst(o0, y0);
                vst(o1, y1);
            }
            if (e->lnout && !(e->ln4 && ke - k == 2)) {    /* the panel is the whole row (MBH_F_LN) */
                const size_t r0 = (size_t)(2 * rp) * ostr;
                ln_row(e, (const uint8_t *)(e->out + r0), (uint8_t *)(e->lnout + r0), ostr);
                ln_row(e, (const uint8_t *)(e->out + r0 + ostr), (uint8_t *)(e->lnout + r0 + ostr), ostr);
            }
        }
        if (e->lnout && e->ln4 && ke - k == 2)
            (e->ln4 == 2 ? ln_rows4_2p : ln_rows4)(e->out + (size_t)(2 * k) * ostr, ostr, e->lnout + (size_t)(2 * k) * ostr, ostr, ostr, e->gam, e->bet, e->eps);
    }
}
#define EPI_LSADD 30
static void ep16_lsadd(ep16 *e);
static void ep16_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    ep16 *e = vc;
    const int ad = e->add != NULL;
    switch (e->act) {
    case 0: if (ad) ep16_units(e, 0, 1); else ep16_units(e, 0, 0); break;
    case EW_RELU: if (ad) ep16_units(e, EW_RELU, 1); else ep16_units(e, EW_RELU, 0); break;
    case 56: if (ad) ep16_units(e, 56, 1); else ep16_units(e, 56, 0); break;        /* EPI_RELU6 (src/htp_fd.c) */
    case EW_GELU: ep16_units(e, EW_GELU, 0); break;
    case EW_GELU_TANH: ep16_units(e, EW_GELU_TANH, 0); break;
    case EPI_SWA: ep16_units(e, EPI_SWA, 1); break;
    case EPI_SWB: ep16_units(e, EPI_SWB, 1); break;
    case EW_SIGMOID: ep16_units(e, EW_SIGMOID, 0); break;
    case EW_SILU: ep16_units(e, EW_SILU, 0); break;
    case EPI_QGELU: ep16_units(e, EPI_QGELU, 0); break;
    case EPI_LSADD: ep16_lsadd(e); break;
    case EPI_MISH: if (ad) ep16_units(e, EPI_MISH, 1); else ep16_units(e, EPI_MISH, 0); break;
    default: ep16_units(e, e->act, ad); break;          /* rare: act + addend, fp32 kinds */
    }
}

/* EPI_LSADD (htp-dav2, src/htp_fuse16.c): y = RN16(RN16(h ls) + x), the unfused ewise2 mul (layer scale, a constant
 * row) and add (residual) on the rounded linear output h, fp32 lane math with the same two roundings: byte-identical */
static inline __attribute__((always_inline)) HVX_Vector lsadd16(HVX_Vector h, HVX_Vector l, HVX_Vector x)
{
    const HVX_VectorPair hw = Q6_Wsf_vcvt_Vhf(h), lw = Q6_Wsf_vcvt_Vhf(l);
    const HVX_Vector m = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(hw), Q6_V_lo_W(lw)), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(hw), Q6_V_hi_W(lw)));
    const HVX_VectorPair mw = Q6_Wsf_vcvt_Vhf(m), xw = Q6_Wsf_vcvt_Vhf(x);
    return Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(mw), Q6_V_lo_W(xw)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(mw), Q6_V_hi_W(xw)));
}
/* layer norm of one binary16 row, the arithmetic of mbhtp_glue.c norm_task (a16 = o16 = 1): byte-identical */
static inline HVX_Vector ln_tail(HVX_Vector v, int n, HVX_Vector fill)
{
    if (n >= 32) return v;
    if (n <= 0) return fill;
    return Q6_V_vmux_QVV(Q6_Q_vsetq_R(n * 4), v, fill);
}
static void ln_row16(const uint16_t *x, uint16_t *o, int C, const float *gam, const float *bet, float eps)
{
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector s = zero, s2 = zero;
    for (int k = 0; k < C; k += 64) {
        HVX_Vector a0, a1;
        ld64((const uint8_t *)(x + k), 1, &a0, &a1);
        s = Q6_Vsf_vadd_VsfVsf(s, ln_tail(a0, C - k, zero));
        s2 = Q6_Vsf_vadd_VsfVsf(s2, ln_tail(a1, C - k - 32, zero));
    }
    const float mean = ln_hsum(Q6_Vsf_vadd_VsfVsf(s, s2)) / (float)C;
    const HVX_Vector mv = fsplat(mean);
    HVX_Vector v = zero, v2 = zero;
    for (int k = 0; k < C; k += 64) {
        HVX_Vector a0, a1;
        ld64((const uint8_t *)(x + k), 1, &a0, &a1);
        a0 = ln_tail(Q6_Vsf_vsub_VsfVsf(a0, mv), C - k, zero);
        a1 = ln_tail(Q6_Vsf_vsub_VsfVsf(a1, mv), C - k - 32, zero);
        v = Q6_Vsf_vadd_VsfVsf(v, Q6_Vsf_vmpy_VsfVsf(a0, a0));
        v2 = Q6_Vsf_vadd_VsfVsf(v2, Q6_Vsf_vmpy_VsfVsf(a1, a1));
    }
    const float rstd = 1.0f / sqrtf(ln_hsum(Q6_Vsf_vadd_VsfVsf(v, v2)) / (float)C + eps);
    const HVX_Vector rv = fsplat(rstd);
    for (int k = 0; k < C; k += 64) {
        HVX_Vector a0, a1;
        ld64((const uint8_t *)(x + k), 1, &a0, &a1);
        a0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a0, mv), rv);
        a1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a1, mv), rv);
        if (gam) { a0 = Q6_Vsf_vmpy_VsfVsf(a0, vld(gam + k)); a1 = Q6_Vsf_vmpy_VsfVsf(a1, vld(gam + k + 32)); }
        if (bet) { a0 = Q6_Vsf_vadd_VsfVsf(a0, vld(bet + k)); a1 = Q6_Vsf_vadd_VsfVsf(a1, vld(bet + k + 32)); }
        st64((uint8_t *)(o + k), 1, a0, a1);
    }
}
/* htp-qnn252-tf: four rows of ln_row16 interleaved (C % 64 == 0: no tails), per row the same vector sums, scalar mean /
 * rstd and per-lane arithmetic, so the outputs are byte-identical to four ln_row16 / ln_row calls; the four dependent
 * reduction / scalar chains overlap instead of running back to back */
static inline __attribute__((always_inline)) float ln_hsum2(HVX_Vector a, HVX_Vector b) { return ln_hsum(Q6_Vsf_vadd_VsfVsf(a, b)); }
/* pre (r5-stu): the first pass's per-row lane sums s0, t0, s1, t1, ... already accumulated by the producer (the same
 * adds in the same order), so only the variance and normalisation passes read the rows */
static inline __attribute__((always_inline)) void ln_rows4_x(const uint16_t *x0, int xs, uint16_t *o0, int os, int C, const float *gam,
                                                              const float *bet, float eps, const HVX_Vector *pre)
{
    const HVX_Vector zero = Q6_V_vzero();
    const uint8_t *x[4] = {(const uint8_t *)x0, (const uint8_t *)(x0 + xs), (const uint8_t *)(x0 + 2 * xs), (const uint8_t *)(x0 + 3 * xs)};
    uint8_t *o[4] = {(uint8_t *)o0, (uint8_t *)(o0 + os), (uint8_t *)(o0 + 2 * os), (uint8_t *)(o0 + 3 * os)};
    HVX_Vector s0 = zero, s1 = zero, s2 = zero, s3 = zero, t0 = zero, t1 = zero, t2 = zero, t3 = zero, a0, a1;
    if (pre) { s0 = pre[0]; t0 = pre[1]; s1 = pre[2]; t1 = pre[3]; s2 = pre[4]; t2 = pre[5]; s3 = pre[6]; t3 = pre[7]; }
    else for (int k = 0; k < C; k += 64) {
        const size_t b = (size_t)k * 2;
        ld64(x[0] + b, 1, &a0, &a1); s0 = Q6_Vsf_vadd_VsfVsf(s0, a0); t0 = Q6_Vsf_vadd_VsfVsf(t0, a1);
        ld64(x[1] + b, 1, &a0, &a1); s1 = Q6_Vsf_vadd_VsfVsf(s1, a0); t1 = Q6_Vsf_vadd_VsfVsf(t1, a1);
        ld64(x[2] + b, 1, &a0, &a1); s2 = Q6_Vsf_vadd_VsfVsf(s2, a0); t2 = Q6_Vsf_vadd_VsfVsf(t2, a1);
        ld64(x[3] + b, 1, &a0, &a1); s3 = Q6_Vsf_vadd_VsfVsf(s3, a0); t3 = Q6_Vsf_vadd_VsfVsf(t3, a1);
    }
    const float m0 = ln_hsum2(s0, t0) / (float)C, m1 = ln_hsum2(s1, t1) / (float)C, m2 = ln_hsum2(s2, t2) / (float)C,
                m3 = ln_hsum2(s3, t3) / (float)C;
    const HVX_Vector mv0 = fsplat(m0), mv1 = fsplat(m1), mv2 = fsplat(m2), mv3 = fsplat(m3);
    s0 = s1 = s2 = s3 = t0 = t1 = t2 = t3 = zero;
    for (int k = 0; k < C; k += 64) {
        const size_t b = (size_t)k * 2;
        ld64(x[0] + b, 1, &a0, &a1); a0 = Q6_Vsf_vsub_VsfVsf(a0, mv0); a1 = Q6_Vsf_vsub_VsfVsf(a1, mv0);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(a0, a0)); t0 = Q6_Vsf_vadd_VsfVsf(t0, Q6_Vsf_vmpy_VsfVsf(a1, a1));
        ld64(x[1] + b, 1, &a0, &a1); a0 = Q6_Vsf_vsub_VsfVsf(a0, mv1); a1 = Q6_Vsf_vsub_VsfVsf(a1, mv1);
        s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(a0, a0)); t1 = Q6_Vsf_vadd_VsfVsf(t1, Q6_Vsf_vmpy_VsfVsf(a1, a1));
        ld64(x[2] + b, 1, &a0, &a1); a0 = Q6_Vsf_vsub_VsfVsf(a0, mv2); a1 = Q6_Vsf_vsub_VsfVsf(a1, mv2);
        s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(a0, a0)); t2 = Q6_Vsf_vadd_VsfVsf(t2, Q6_Vsf_vmpy_VsfVsf(a1, a1));
        ld64(x[3] + b, 1, &a0, &a1); a0 = Q6_Vsf_vsub_VsfVsf(a0, mv3); a1 = Q6_Vsf_vsub_VsfVsf(a1, mv3);
        s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vmpy_VsfVsf(a0, a0)); t3 = Q6_Vsf_vadd_VsfVsf(t3, Q6_Vsf_vmpy_VsfVsf(a1, a1));
    }
    const float r0 = 1.0f / sqrtf(ln_hsum2(s0, t0) / (float)C + eps), r1 = 1.0f / sqrtf(ln_hsum2(s1, t1) / (float)C + eps),
                r2 = 1.0f / sqrtf(ln_hsum2(s2, t2) / (float)C + eps), r3 = 1.0f / sqrtf(ln_hsum2(s3, t3) / (float)C + eps);
    const HVX_Vector mv[4] = {mv0, mv1, mv2, mv3}, rv[4] = {fsplat(r0), fsplat(r1), fsplat(r2), fsplat(r3)};
    for (int k = 0; k < C; k += 64) {
        const size_t b = (size_t)k * 2;
        HVX_Vector g0 = zero, g1 = zero, b0 = zero, b1 = zero;
        if (gam) { g0 = vld(gam + k); g1 = vld(gam + k + 32); }
        if (bet) { b0 = vld(bet + k); b1 = vld(bet + k + 32); }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            ld64(x[r] + b, 1, &a0, &a1);
            a0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a0, mv[r]), rv[r]);
            a1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a1, mv[r]), rv[r]);
            if (gam) { a0 = Q6_Vsf_vmpy_VsfVsf(a0, g0); a1 = Q6_Vsf_vmpy_VsfVsf(a1, g1); }
            if (bet) { a0 = Q6_Vsf_vadd_VsfVsf(a0, b0); a1 = Q6_Vsf_vadd_VsfVsf(a1, b1); }
            st64(o[r] + b, 1, a0, a1);
        }
    }
}
static void ln_rows4(const uint16_t *x0, int xs, uint16_t *o0, int os, int C, const float *gam, const float *bet, float eps)
{
    ln_rows4_x(x0, xs, o0, os, C, gam, bet, eps, NULL);
}
static void ln_rows4p(const uint16_t *x0, int xs, uint16_t *o0, int os, int C, const float *gam, const float *bet, float eps, const HVX_Vector *pre)
{
    ln_rows4_x(x0, xs, o0, os, C, gam, bet, eps, pre);
}
/* htp-qnn252-tf2 opt-in (lin16 ip[22] bit 1, HTP_TF_LN2P=1): four rows, two passes: sum and sum of squares in one pass,
 * var = E[x^2] - mean^2 (fp32), then the normalisation pass. A numerics change (not the hvx_norm arithmetic). */
static void ln_rows4_2p(const uint16_t *x0, int xs, uint16_t *o0, int os, int C, const float *gam, const float *bet, float eps)
{
    const HVX_Vector zero = Q6_V_vzero();
    const uint8_t *x[4] = {(const uint8_t *)x0, (const uint8_t *)(x0 + xs), (const uint8_t *)(x0 + 2 * xs), (const uint8_t *)(x0 + 3 * xs)};
    uint8_t *o[4] = {(uint8_t *)o0, (uint8_t *)(o0 + os), (uint8_t *)(o0 + 2 * os), (uint8_t *)(o0 + 3 * os)};
    HVX_Vector sm[4] = {zero, zero, zero, zero}, sq[4] = {zero, zero, zero, zero}, a0, a1;
    for (int k = 0; k < C; k += 64) {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(vld(x[r] + (size_t)k * 2));     /* lane order irrelevant for the sums */
            a0 = Q6_V_lo_W(w); a1 = Q6_V_hi_W(w);
            sm[r] = Q6_Vsf_vadd_VsfVsf(sm[r], Q6_Vsf_vadd_VsfVsf(a0, a1));
            sq[r] = Q6_Vsf_vadd_VsfVsf(sq[r], Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a0, a0), Q6_Vsf_vmpy_VsfVsf(a1, a1)));
        }
    }
    HVX_Vector mv[4], rv[4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        const float m = ln_hsum(sm[r]) / (float)C;
        float v = ln_hsum(sq[r]) / (float)C - m * m;
        if (v < 0.0f) v = 0.0f;
        mv[r] = fsplat(m); rv[r] = fsplat(1.0f / sqrtf(v + eps));
    }
    for (int k = 0; k < C; k += 64) {
        const size_t b = (size_t)k * 2;
        HVX_Vector g0 = zero, g1 = zero, b0 = zero, b1 = zero;
        if (gam) { g0 = vld(gam + k); g1 = vld(gam + k + 32); }
        if (bet) { b0 = vld(bet + k); b1 = vld(bet + k + 32); }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            ld64(x[r] + b, 1, &a0, &a1);
            a0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a0, mv[r]), rv[r]);
            a1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a1, mv[r]), rv[r]);
            if (gam) { a0 = Q6_Vsf_vmpy_VsfVsf(a0, g0); a1 = Q6_Vsf_vmpy_VsfVsf(a1, g1); }
            if (bet) { a0 = Q6_Vsf_vadd_VsfVsf(a0, b0); a1 = Q6_Vsf_vadd_VsfVsf(a1, b1); }
            st64(o[r] + b, 1, a0, a1);
        }
    }
}
static void ep16_lsadd(ep16 *e)
{
    const int ncp = e->pc / 2, ostr = e->pc * 32;
    for (;;) {
        const int k = atomic_fetch_add(&e->next, 2);
        if (k >= e->npair) break;
        const int ke = k + 2 < e->npair ? k + 2 : e->npair;
        for (int rp = k; rp < ke; rp++) {
            const int rt = rp >> 4, pr = rp & 15;
            const uint8_t *c = e->C + (size_t)rt * e->pc * T16 + pr * 128;
            uint16_t *o0 = e->out + (size_t)(2 * rp) * ostr, *o1 = o0 + ostr;
            const uint16_t *a0 = e->add + (size_t)(2 * rp) * ostr, *a1 = a0 + ostr, *l = e->ls;
            for (int cp = 0; cp < ncp; cp++, c += 2 * T16, o0 += 64, o1 += 64, a0 += 64, a1 += 64, l += 64) {
                const HVX_VectorPair d = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                const HVX_Vector lv = vld(l);
                vst(o0, lsadd16(Q6_V_lo_W(d), lv, vld(a0)));
                vst(o1, lsadd16(Q6_V_hi_W(d), lv, vld(a1)));
            }
            if (e->lnout && !(e->ln4 && ke - k == 2)) {      /* the rows are complete (pc = all column tiles) */
                const uint16_t *y0 = e->out + (size_t)(2 * rp) * ostr;
                uint16_t *l0 = e->lnout + (size_t)(2 * rp) * ostr;
                ln_row16(y0, l0, e->pc * 32, e->gam, e->bet, e->eps);
                ln_row16(y0 + ostr, l0 + ostr, e->pc * 32, e->gam, e->bet, e->eps);
            }
        }
        if (e->lnout && e->ln4 && ke - k == 2)
            (e->ln4 == 2 ? ln_rows4_2p : ln_rows4)(e->out + (size_t)(2 * k) * ostr, ostr, e->lnout + (size_t)(2 * k) * ostr, ostr, ostr, e->gam, e->bet, e->eps);
    }
}

static inline int getenv_noresident(void) { return 0; }
/* merged linear (htp_tf.c merge): sub-linear j's rows -> its own tensor (arena offset ip[j], N_j = mw * 32), registered for
 * forwarding when staged in a handoff slot */
static int mo_out(const mbh_op *op, uint8_t *base, int j, int mw, int rb, int rows, const uint16_t *out, const uint8_t *ho)
{
    const uint32_t nj = (uint32_t)mw * 32;
    uint16_t *Yj = (uint16_t *)(base + (uint32_t)op->ip[j]);
    const int d = mbh_dma_2d(Yj + (size_t)rb * nj, out, nj * 2, (uint32_t)rows, nj * 2, nj * 2);
    if (ho) mbh_fwd_put(Yj, nj * 2, (uint32_t)rows, (const uint8_t *)out, nj * 2);
    return d;
}
static int mbh_lin16p(const mbh_op *op, uint8_t *base);
static int mbh_lin16s(const mbh_op *op, uint8_t *base);
/* r6-stu pack fusion (dsp/mbhtp_pf.c) */
int mbh_pk_on(void);
uint8_t *mbh_pk_slot(uint32_t bytes, int pin, int *slot);
void mbh_pk_put(const void *ddr, uint32_t rowb, uint32_t rows, const uint8_t *t, int slot);
const uint8_t *mbh_pk_get(const void *ddr, uint32_t rowb, uint32_t rows);
int mbh_pk_want(const mbh_op *op, const void *ddr, uint32_t rowb, uint32_t rows, int pin);
int mbh_lin16(const mbh_op *op, uint8_t *base)
{
    { extern int g_stu_flags; if (g_stu_flags & 0x20) { const int e = mbh_lin16s(op, base); if (e != AEE_EUNSUPPORTED) return e; } }   /* r4-stu */
    if (op->ip[22] & 1) {                                    /* row-chunk pipelined variant (htp-dav2): resident weights */
        const int e = mbh_lin16p(op, base);
        if (e != AEE_ENOMEMORY || (op->ip[22] & 0x900)) return e;   /* a fused layer norm exists only in the pipelined kernel */
    }
    const int M = op->M, K = op->K, N = op->N, kt = op->kt, nt = op->nt;      /* nt even, kt even (Kp % 64 == 0) */
    const int Kp = kt * 32;
    if ((nt & 1) || (kt & 1) || Kp < K || nt * 32 < N) return AEE_EBADPARM;
    const int add = (op->flags & MBH_F_ADD) != 0, act = op->ip[16], ln = (op->flags & MBH_F_LN) != 0;
    if (ln && (nt > 16 || (op->N & 63) || M > 64)) return AEE_EBADPARM;     /* one panel = the whole row (host checks) */
    /* htp-qnn252-tf merged linears (ip[22] bit 14, htp_tf.c merge): mo sub-linears sharing the input, mw column tiles each,
     * outputs at arena offsets ip[0..mo-1]; one panel per sub-linear, each with its own output staging */
    const int mo = (op->ip[22] & 0x4000) ? op->ip[4] : 0, mw = op->ip[5];
    if (mo && (mo > 4 || mw < 2 || (mw & 1) || mo * mw != nt || add || ln || act || M > 64)) return AEE_EBADPARM;
    g_epi_c = op->fp[2];
    g_epi_ch = (uint16_t)op->ip[17];

    if (op->flags & MBH_F_PRE) {                             /* im2col by a host-built UDMA list (htp-dav2 patch embedding) */
        mbh_op l;
        memset(&l, 0, sizeof l);
        l.kind = MBH_COPY2D;
        l.cs = (uint32_t)op->ip[23];
        const int e = mbh_glue(&l, base);
        if (e) return e;
    }
    const uint16_t *Ad = (const uint16_t *)(base + op->in0);
    const uint16_t *addd = add ? (const uint16_t *)(base + op->in2) : NULL;
    const uint8_t *Wd = base + op->w, *Bd = base + op->bank;
    uint16_t *Y = (uint16_t *)(base + op->out0);
    g_f16stat[4]++;
    /* cross-op prefetch (MBH_F_WPF, dsp/mbhtp_pf.c): weights + banks already on their way into the VTCM ring */
    const uint8_t *pfB = NULL, *pfW = (op->flags & MBH_F_WPF) ? mbh_pf_cur(&pfB) : NULL;

    /* ---- VTCM plan: weights streamed in double-buffered column panels (overlapping HMX with the weight traffic);
     * resident instead when they fit and the op has more than one row block ---- */
    uint8_t *V = g_vtcm;
    const uint32_t wtile = (uint32_t)kt * T16, wall = (uint32_t)nt * wtile;
    const uint32_t sstr = (uint32_t)Kp * 2, CH = Kp > 4096 ? 32 : 64;
    const int Mp = (M + 63) & ~63;
    uint32_t off;
    uint8_t *banks, *Wb[2], *stg[2], *lsv = NULL;
    int resident = 0, pw = 0, pc = 0, MB = 0;
    uint32_t pcb = 0;
    for (int attempt = 0; attempt < 2; attempt++) {
        off = 0;
        banks = NULL;
        if (act == EPI_LSADD) { lsv = V + off; off = al(off + (uint32_t)nt * 64, 2048); }
        if (pfW) {
            banks = (uint8_t *)pfB;
            pw = nt;
            Wb[0] = Wb[1] = (uint8_t *)pfW;
        } else {
            banks = V + off; off = al(off + (uint32_t)nt * 256, 2048);
            if (resident) {
                pw = nt;
                Wb[0] = Wb[1] = V + off; off = al(off + wall, 2048);
            } else {
                pw = (int)((384u << 10) / wtile) & ~1;
                if (pw < 2) pw = 2;
                if (pw > nt || ln || mo) pw = nt;
                Wb[0] = V + off; off = al(off + (uint32_t)pw * wtile, 2048);
                Wb[1] = V + off; off = al(off + (uint32_t)pw * wtile, 2048);
            }
        }
        pc = resident || pfW ? 8 : pw;
        if (ln) pc = nt;
        if (mo) pc = mw;
        if (pc > 16) pc = 16;
        if (pc > nt) pc = nt;
        pc &= ~1;
        stg[0] = V + off; off = al(off + CH * sstr, 2048);
        stg[1] = V + off; off = al(off + CH * sstr, 2048);
        pcb = (uint32_t)pc * 32 * 2;                             /* bytes per row of a panel */
        const uint32_t rowb = (uint32_t)Kp * 2 + 2 * pcb + 2 * pcb + (add ? 2 * pcb : 0) + (ln ? 2 * pcb : 0);
        const uint32_t avail = g_vtcm_size > off + 8192 ? g_vtcm_size - off - 8192 : 0;
        MB = (int)(avail / rowb) & ~63;
        if (MB > Mp) MB = Mp;
        if (MB > 4096) MB = 4096;
        if (pfW || resident || MB >= M || wall > (3u << 20) + (1u << 19) || getenv_noresident()) break;
        resident = 1;
    }
    if (MB < 64) return AEE_ENOMEMORY;
    uint8_t *tiles = V + off; off = al(off + (uint32_t)MB * Kp * 2, 2048);
    uint8_t *Cb[2];
    Cb[0] = V + off; off = al(off + (uint32_t)MB * pcb, 2048);
    Cb[1] = V + off; off = al(off + (uint32_t)MB * pcb, 2048);
    uint16_t *ob[4], *ab[2] = {NULL, NULL};
    /* one row block: output staging in the range's handoff region, the op returns without waiting for its output */
    const uint32_t hb = al((uint32_t)((M + 31) & ~31) * pcb, 2048);
    const int nob = mo ? mo : 2;
    uint8_t *ho = M <= MB ? mbh_handoff((ln ? 4 : nob) * hb) : NULL;
    if (ho) {
        for (int j = 0; j < nob; j++) ob[j] = (uint16_t *)(ho + (size_t)j * hb);
    } else {
        for (int j = 0; j < nob; j++) { ob[j] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pcb, 2048); }
    }
    if (add) {
        ab[0] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pcb, 2048);
        ab[1] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pcb, 2048);
    }
    uint16_t *lb[2] = {NULL, NULL};
    float *lgam = NULL, *lbet = NULL;
    if (ln && ho) {
        lb[0] = (uint16_t *)(ho + 2 * hb); lb[1] = (uint16_t *)(ho + 3 * hb);
    }
    if (ln) {
        if (!ho) {
            lb[0] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pcb, 2048);
            lb[1] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pcb, 2048);
        }
        lgam = (float *)(V + off); lbet = lgam + N; off = al(off + (uint32_t)N * 8, 2048);   /* N % 64 == 0 */
    }
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    if (ln && !(op->ip[21] & 3)) mbh_dma_1d(lgam, base + op->ip[20], (uint32_t)N * 8);     /* gamma | beta, before the rows */
    else if (ln && !(op->ip[21] & 1)) mbh_dma_1d(lgam, base + op->ip[20], (uint32_t)N * 4);
    else if (ln && !(op->ip[21] & 2)) mbh_dma_1d(lbet, base + op->ip[20] + (uint32_t)N * 4, (uint32_t)N * 4);
    uint16_t *Y2 = ln ? (uint16_t *)(base + op->out1) : NULL;

    /* pad columns K..Kp of the staging stay zero (UDMA writes K columns); weights are zero there too */
    if (Kp != K)
        for (uint32_t i = 0; i < 2 * CH * sstr; i += 128) vst(stg[0] + i, Q6_V_vzero());   /* stg[1] follows stg[0] */
    int wlast = pfW ? -1 : mbh_dma_1d(banks, Bd, (uint32_t)nt * 256);
    if (act == EPI_LSADD) {                                  /* layer-scale row (binary16, N) */
        if (!addd) return AEE_EBADPARM;
        wlast = mbh_dma_1d(lsv, base + op->cs, (uint32_t)N * 2);
        mbh_dma_wait(wlast);
    }
    if (resident && !pfW) wlast = mbh_dma_1d(Wb[0], Wd, wall);       /* waited before the first HMX panel */
    if (pfW) resident = 1;
    const int nw = mbh_nworkers();
    const int npw = (nt + pw - 1) / pw;
    int odma[2] = {-1, -1};
    ep16 ec[2];

    int wnext = -1;
    for (int rb = 0; rb < M; rb += MB) {
        const int rows = M - rb < MB ? M - rb : MB, rp = (rows + 31) & ~31, nrt = rp / 32;

        /* ---- stage + pack the block ---- */
        uint64_t t0 = mbh_qt();
        const int nch = (rows + CH - 1) / CH;
        /* forwarded input: the producer's output rows are still in a VTCM handoff slot (one chunk, no padding) */
        uint32_t fstr = 0;
        const uint8_t *fw = (M <= (int)CH && K == Kp && !(K & 63)) ? mbh_fwd_get(Ad, (uint32_t)K * 2, (uint32_t)M, &fstr) : NULL;
        if (fw) {
            if (!resident) wnext = mbh_dma_1d(Wb[0], Wd, (uint32_t)(pw < nt ? pw : nt) * wtile);
            mbh_tr(6);
            pk16 p = {fw, fstr, tiles, kt, 0, (rows + 1) / 2, Kp / 64};
            atomic_store(&p.next, 0);
            mbh_parallel(pk16_task, &p, nw);
            g_f16stat[0] += mbh_qt() - t0;
            goto staged;
        }
        int dsl = mbh_dma_2d(stg[0], Ad + (size_t)rb * K, (uint32_t)K * 2, (uint32_t)(rows < (int)CH ? rows : (int)CH), sstr, (uint32_t)K * 2);
        if (!resident) wnext = mbh_dma_1d(Wb[0], Wd, (uint32_t)(pw < nt ? pw : nt) * wtile);   /* behind the first chunk */
        for (int c = 0; c < nch; c++) {
            mbh_dma_wait(dsl);
            if (!c) mbh_tr(6);
            if (c + 1 < nch) {
                const int r1 = (c + 1) * CH, n1 = rows - r1 < (int)CH ? rows - r1 : (int)CH;
                dsl = mbh_dma_2d(stg[(c + 1) & 1], Ad + (size_t)(rb + r1) * K, (uint32_t)K * 2, (uint32_t)n1, sstr, (uint32_t)K * 2);
            }
            const int nrc = rows - c * (int)CH < (int)CH ? rows - c * (int)CH : (int)CH;   /* valid rows of the chunk */
            pk16 p = {stg[c & 1], sstr, tiles, kt, c * (int)CH, (nrc + 1) / 2, Kp / 64};
            atomic_store(&p.next, 0);
            mbh_parallel(pk16_task, &p, nw);
        }
        g_f16stat[0] += mbh_qt() - t0;
    staged:
        mbh_tr(1);
        /* ---- panels (the first weight panel was issued before staging) ---- */
        if (pfW) mbh_pf_wait_cur();
        else if (resident) { mbh_dma_wait(wlast); wlast = -1; }
        mbh_tr(2);
        int pending = -1, jc = 0;
        int pcol[2] = {0, 0}, pcw[2] = {0, 0};
        for (int p = 0; p < npw; p++) {
            const int ct0 = p * pw, pwn = nt - ct0 < pw ? nt - ct0 : pw;
            uint8_t *W = Wb[resident ? 0 : (p & 1)];
            if (!resident) {
                uint64_t tw = mbh_qt();
                mbh_dma_wait(wnext);
                g_f16stat[3] += mbh_qt() - tw;
                if (p + 1 < npw) {
                    const int n2 = nt - (p + 1) * pw < pw ? nt - (p + 1) * pw : pw;
                    wnext = mbh_dma_1d(Wb[(p + 1) & 1], Wd + (size_t)(p + 1) * pw * wtile, (uint32_t)n2 * wtile);
                }
            }
            for (int q = 0; q < pwn; q += pc, jc++) {
                const int ct = ct0 + q, pcn = pwn - q < pc ? pwn - q : pc, b = jc & 1;
                const int c0 = ct * 32, cw = c0 + pcn * 32 <= N ? pcn * 32 : N - c0;
                if (add)                                   /* addend rows of this panel (row stride pcn * 32) */
                    mbh_dma_2d(ab[b], addd + (size_t)rb * N + c0, (uint32_t)cw * 2, (uint32_t)rows, (uint32_t)pcn * 64, (uint32_t)N * 2);
                uint64_t th = mbh_qt();
                for (int j = 0; j < pcn; j++) {
                    hmx_bias(banks + (size_t)(ct + j) * 256);
                    for (int rt = 0; rt < nrt; rt++)
                        hmx_tile(tiles + (size_t)rt * wtile, W + (size_t)(q + j) * wtile, kt, Cb[b] + ((size_t)rt * pcn + j) * T16);
                }
                __asm__ volatile("syncht\n" ::: "memory");
                g_f16stat[1] += mbh_qt() - th;
                if (pending >= 0) {                        /* finish the previous panel, stage it out */
                    th = mbh_qt();
                    mbh_join(ep16_task, &ec[pending]);
                    g_f16stat[2] += mbh_qt() - th;
                    const int pb = pending, pcc0 = pcol[pb] * 32, pcwn = pcw[pb];
                    const int ccw = pcc0 + pcwn * 32 <= N ? pcwn * 32 : N - pcc0;
                    if (mo) odma[pb] = mo_out(op, base, pcol[pb] / mw, mw, rb, rows, ec[pb].out, ho);
                    else
                    odma[pb] = mbh_dma_2d(Y + (size_t)rb * N + pcc0, ec[pb].out, (uint32_t)ccw * 2, (uint32_t)rows, (uint32_t)N * 2,
                                          (uint32_t)pcwn * 64);
                    if (ln) odma[pb] = mbh_dma_2d(Y2 + (size_t)rb * N + pcc0, ec[pb].lnout, (uint32_t)ccw * 2, (uint32_t)rows, (uint32_t)N * 2,
                                                  (uint32_t)pcwn * 64);
                    pending = -1;
                }
                if (!mo) mbh_dma_wait(odma[b]);            /* out staging b free; also completes the addend DMA */
                if (add) mbh_dma_drain();
                ep16 *e = &ec[b];
                e->C = Cb[b]; e->out = ob[mo ? jc : b]; e->add = add ? ab[b] : NULL;
                e->pc = pcn; e->npair = (rows + 1) / 2;            /* pad rows of the last tile are not unpacked */
                e->act = op->ip[18] && act && act != EPI_LSADD ? act + EPI_SF : act;
                e->ls = lsv ? (const uint16_t *)lsv + c0 : NULL;
                e->lnout = ln ? lb[b] : NULL; e->ln4 = ln && !(op->ip[22] & 0x8000) && !((nt * 32) & 63);
                e->gam = ln && !(op->ip[21] & 1) ? lgam : NULL;
                e->bet = ln && !(op->ip[21] & 2) ? lbet : NULL;
                e->eps = op->fp[4];
                atomic_store(&e->next, 0);
                pcol[b] = ct; pcw[b] = pcn;
                if (op->ip[19]) {                          /* debug: epilogue after HMX, not overlapped */
                    uint64_t ts = mbh_qt();
                    mbh_parallel(ep16_task, e, nw);
                    g_f16stat[6] += mbh_qt() - ts;
                    const int ccw = c0 + pcn * 32 <= N ? pcn * 32 : N - c0;
                    odma[b] = mbh_dma_2d(Y + (size_t)rb * N + c0, e->out, (uint32_t)ccw * 2, (uint32_t)rows, (uint32_t)N * 2, (uint32_t)pcn * 64);
                    if (ln) odma[b] = mbh_dma_2d(Y2 + (size_t)rb * N + c0, e->lnout, (uint32_t)ccw * 2, (uint32_t)rows, (uint32_t)N * 2, (uint32_t)pcn * 64);
                    continue;
                }
                mbh_launch(ep16_task, e, nw);
                pending = b;
            }
        }
        mbh_tr(3);
        if (pending >= 0) {
            uint64_t th = mbh_qt();
            mbh_join(ep16_task, &ec[pending]);
            g_f16stat[2] += mbh_qt() - th;
            mbh_tr(4);
            const int pb = pending, pcc0 = pcol[pb] * 32, pcwn = pcw[pb];
            const int ccw = pcc0 + pcwn * 32 <= N ? pcwn * 32 : N - pcc0;
            if (mo) {
                odma[pb] = mo_out(op, base, pcol[pb] / mw, mw, rb, rows, ec[pb].out, ho);
                if (ho) mbh_handoff_done(ho, odma[pb]);
                if (!ho) mbh_dma_drain();
                continue;
            }
            odma[pb] = mbh_dma_2d(Y + (size_t)rb * N + pcc0, ec[pb].out, (uint32_t)ccw * 2, (uint32_t)rows, (uint32_t)N * 2, (uint32_t)pcwn * 64);
            if (ln) odma[pb] = mbh_dma_2d(Y2 + (size_t)rb * N + pcc0, ec[pb].lnout, (uint32_t)ccw * 2, (uint32_t)rows, (uint32_t)N * 2,
                                          (uint32_t)pcwn * 64);
            if (ho) {
                mbh_handoff_done(ho, odma[pb]);
                if (jc == 1 && pcc0 == 0 && ccw == N) {   /* one panel: whole rows in the slot */
                    if (op->flags & MBH_F_PIN) mbh_fwd_pin(Y, (uint32_t)N * 2, (uint32_t)rows, (const uint8_t *)ec[pb].out, (uint32_t)pcwn * 64);
                    else mbh_fwd_put(Y, (uint32_t)N * 2, (uint32_t)rows, (const uint8_t *)ec[pb].out, (uint32_t)pcwn * 64);
                    if (ln) mbh_fwd_put(Y2, (uint32_t)N * 2, (uint32_t)rows, (const uint8_t *)ec[pb].lnout, (uint32_t)pcwn * 64);
                }
            }
        }
        if (!ho) mbh_dma_drain();                          /* staging and tiles are reused by the next block */
    }
    if (!ho) mbh_dma_drain();
    mbh_tr(5);
    return 0;
}

/* ---- generic pack: rows [0, 2 npair) of a row-major binary16 matrix (row stride sstr bytes, nseg * 64 columns) ->
 * tiles at rt * rs + ct * cs (r = row, c = column within the tile) ---- */
typedef struct { const uint8_t *src; uint32_t sstr; uint8_t *tiles; uint32_t rs, cs; int npair, nseg; atomic_int next; } pkg;
static void pkg_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    pkg *p = vc;
    for (;;) {
        const int k = atomic_fetch_add(&p->next, 4);
        if (k >= p->npair) break;
        const int ke = k + 4 < p->npair ? k + 4 : p->npair;
        for (int pr = k; pr < ke; pr++) {
            const uint8_t *r0 = p->src + (size_t)(2 * pr) * p->sstr, *r1 = r0 + p->sstr;
            uint8_t *d = p->tiles + (size_t)(pr >> 4) * p->rs + (pr & 15) * 128;
            for (int s = 0; s < p->nseg; s++) {
                HVX_VectorPair q = Q6_W_vshuff_VVR(vld(r1 + 128 * s), vld(r0 + 128 * s), -2);
                vst(d + (size_t)(2 * s) * p->cs, Q6_V_lo_W(q));
                vst(d + (size_t)(2 * s + 1) * p->cs, Q6_V_hi_W(q));
            }
        }
    }
}

/* store bytes [0, len) of v at p (any alignment, 1 <= len <= 128): two predicated aligned stores */
static inline __attribute__((always_inline)) void st_bytes(uint8_t *p, HVX_Vector v, int len)
{
    const int off = (int)((uintptr_t)p & 127);
    uint8_t *b = p - off;
    const HVX_Vector r = Q6_V_vror_VR(v, 128 - off);
    const int e = off + len;
    const HVX_VectorPred q1 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(e < 128 ? e : 128), Q6_Q_vsetq_R(off));
    Q6_vmem_QRIV(q1, (HVX_Vector *)b, r);
    if (e > 128) Q6_vmem_QRIV(Q6_Q_vsetq_R(e - 128), (HVX_Vector *)(b + 128), r);
}
/* deal rows of IW binary16 (staged contiguously) into even / odd column planes of row length IWs */
typedef struct { const uint16_t *src; uint16_t *ph; int r0, n, IW, IWs, nrows; atomic_int next; } dl16;
static void dl16_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    dl16 *d = vc;
    for (;;) {
        const int k = atomic_fetch_add(&d->next, 16);
        if (k >= d->n) break;
        const int ke = k + 16 < d->n ? k + 16 : d->n;
        for (int r = k; r < ke; r++) {
            const uint16_t *s = d->src + (size_t)r * d->IW;
            uint8_t *e0 = (uint8_t *)(d->ph + (size_t)(d->r0 + r) * d->IWs);
            uint8_t *e1 = (uint8_t *)(d->ph + ((size_t)d->nrows + d->r0 + r) * d->IWs);
            for (int c0 = 0; c0 < d->IW; c0 += 64) {
                const int m = d->IW - c0 < 64 ? d->IW - c0 : 64, ne = (m + 1) / 2, no = m / 2;
                const HVX_Vector v = Q6_Vh_vdeal_Vh(*(const HVX_UVector *)(s + c0));
                st_bytes(e0 + c0, v, ne * 2);
                if (no) st_bytes(e1 + c0, Q6_V_vror_VR(v, 64), no * 2);
            }
        }
    }
}

/* htp-qnn252-r4-dav2 (conv16 ip[19] bit 0, SH = SW = 2): deal input rows (ic, ih) of IW binary16 (staged contiguously)
 * into four space-to-depth planes per ic, plane (ic, ih & 1, column phase) row (ih >> 1) + Mt at column Mg, row stride
 * OWq (the slab row stride), zero margins left by the caller's clear. Same element moves as dl16_task. */
typedef struct { const uint16_t *src; uint16_t *ph; int n, IH, IW, OWq, PS, Mt, Mg; atomic_int next; } dl16s;
static void dl16s_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    dl16s *d = vc;
    for (;;) {
        const int k = atomic_fetch_add(&d->next, 16);
        if (k >= d->n) break;
        const int ke = k + 16 < d->n ? k + 16 : d->n;
        int ic = k / d->IH, ih = k - ic * d->IH;
        for (int r = k; r < ke; r++) {
            const uint16_t *s = d->src + (size_t)r * d->IW;
            uint8_t *e0 = (uint8_t *)(d->ph + ((size_t)(ic * 2 + (ih & 1)) * 2) * d->PS + (size_t)((ih >> 1) + d->Mt) * d->OWq + d->Mg);
            uint8_t *e1 = e0 + (size_t)d->PS * 2;
            for (int c0 = 0; c0 < d->IW; c0 += 64) {
                const int m = d->IW - c0 < 64 ? d->IW - c0 : 64, ne = (m + 1) / 2, no = m / 2;
                const HVX_Vector v = Q6_Vh_vdeal_Vh(*(const HVX_UVector *)(s + c0));
                st_bytes(e0 + c0, v, ne * 2);
                if (no) st_bytes(e1 + c0, Q6_V_vror_VR(v, 64), no * 2);
            }
            if (++ih == d->IH) { ih = 0; ic++; }
        }
    }
}

/* the same planes built as whole aligned vectors when RPV = 64 / OWq plane rows share a vector and IW <= 64: per unit
 * (ic, row phase, vector q) the dealt input rows are rotated into place and merged (vmux) over zeros, both column
 * phases at once; margins come out zero, no clear and no partial stores (dl16s_task measured ~70 cycles per row) */
typedef struct { const uint16_t *src, *zrow; uint16_t *ph; int nu, nq, IH, IW, OWq, PS, Mt, Mg, rpv; atomic_int next; } dl16v;
static void dl16v_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    dl16v *d = vc;
    const int ne = (d->IW + 1) / 2, no = d->IW / 2, rb = d->OWq * 2;
    /* byte masks (vectors, not predicates): even elements = bytes [0, 2 ne), odd = [64, 64 + 2 no) of the dealt row */
    const HVX_Vector ones8 = Q6_Vb_vsplat_R(-1), z = Q6_V_vzero();
    const HVX_Vector me = Q6_V_vmux_QVV(Q6_Q_vsetq2_R(2 * ne), ones8, z);
    const HVX_Vector mo = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(64 + 2 * no), Q6_Q_vsetq_R(64)), ones8, z);
    for (;;) {                                            /* one ic per claim: no divisions (software on Hexagon) */
        const int ic = atomic_fetch_add(&d->next, 1);
        if (ic >= d->nu) break;
        const uint16_t *xc = d->src + (size_t)ic * d->IH * d->IW;
        uint16_t *pc = d->ph + (size_t)ic * 4 * d->PS;
        if (d->rpv == 4) {                                /* OWq = 16: four independent rows per vector, unrolled */
            const int s0e = (128 - 2 * d->Mg) & 127, s0o = (64 + 128 - 2 * d->Mg) & 127;
            for (int rp = 0; rp < 2; rp++)
                for (int q = 0; q < d->nq; q++) {
                    const uint16_t *r[4];
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int ih = 2 * (q * 4 + i - d->Mt) + rp;
                        r[i] = ih >= 0 && ih < d->IH ? xc + (size_t)ih * d->IW : d->zrow;
                    }
                    const HVX_Vector v0 = Q6_Vh_vdeal_Vh(*(const HVX_UVector *)r[0]), v1 = Q6_Vh_vdeal_Vh(*(const HVX_UVector *)r[1]);
                    const HVX_Vector v2 = Q6_Vh_vdeal_Vh(*(const HVX_UVector *)r[2]), v3 = Q6_Vh_vdeal_Vh(*(const HVX_UVector *)r[3]);
                    const HVX_Vector e0 = Q6_V_vor_VV(Q6_V_vror_VR(Q6_V_vand_VV(v0, me), s0e), Q6_V_vror_VR(Q6_V_vand_VV(v1, me), (s0e - rb) & 127));
                    const HVX_Vector e1 = Q6_V_vor_VV(Q6_V_vror_VR(Q6_V_vand_VV(v2, me), (s0e - 2 * rb) & 127), Q6_V_vror_VR(Q6_V_vand_VV(v3, me), (s0e - 3 * rb) & 127));
                    const HVX_Vector o0 = Q6_V_vor_VV(Q6_V_vror_VR(Q6_V_vand_VV(v0, mo), s0o), Q6_V_vror_VR(Q6_V_vand_VV(v1, mo), (s0o - rb) & 127));
                    const HVX_Vector o1 = Q6_V_vor_VV(Q6_V_vror_VR(Q6_V_vand_VV(v2, mo), (s0o - 2 * rb) & 127), Q6_V_vror_VR(Q6_V_vand_VV(v3, mo), (s0o - 3 * rb) & 127));
                    uint16_t *p0 = pc + (size_t)rp * 2 * d->PS + (size_t)q * 64;
                    *(HVX_Vector *)p0 = Q6_V_vor_VV(e0, e1);
                    *(HVX_Vector *)(p0 + d->PS) = Q6_V_vor_VV(o0, o1);
                }
            continue;
        }
        for (int rp = 0; rp < 2; rp++)
            for (int q = 0; q < d->nq; q++) {
                HVX_Vector a0 = z, a1 = z;
                for (int i = 0; i < d->rpv; i++) {
                    const int ih = 2 * (q * d->rpv + i - d->Mt) + rp;
                    const uint16_t *rs = ih >= 0 && ih < d->IH ? xc + (size_t)ih * d->IW : d->zrow;
                    const HVX_Vector v = Q6_Vh_vdeal_Vh(*(const HVX_UVector *)rs);
                    const int o = i * rb + 2 * d->Mg;
                    a0 = Q6_V_vor_VV(a0, Q6_V_vror_VR(Q6_V_vand_VV(v, me), (128 - o) & 127));
                    a1 = Q6_V_vor_VV(a1, Q6_V_vror_VR(Q6_V_vand_VV(v, mo), (64 + 128 - o) & 127));
                }
                uint16_t *p0 = pc + (size_t)rp * 2 * d->PS + (size_t)q * 64;
                *(HVX_Vector *)p0 = a0;
                *(HVX_Vector *)(p0 + d->PS) = a1;
            }
    }
}

/* MBH_CONV16: conv2d NCHW -> NCHW, binary16, SW in {1, 2}, DW = 1, on HMX fp16 (opt-in, bounded error).
 * Transposed GEMM: Y^T[OC][pixels] = W[OC][K] X^T[K][pixels], K = (ic, kh, kw) + one bias row of ones (the bias is
 * column K-1 of W, inside the accumulator). W is packed at prepare as activation tiles [OCt][kt].
 * X^T is never built: per block of R output rows, one slab per (ic, kh, column phase) holds the R input rows the block
 * needs with zero margins, row stride OWq (pixel p = r OWq + ow); X^T row (ic, kh, kw) is that slab read at a fixed
 * element offset (the kw shift), so the pack into weight tiles [Pt][kt] reads the slabs directly (unaligned loads).
 * SW = 2: the input is first dealt into even / odd column planes (one slab per phase). Pixels ow >= OW of each row
 * are computed and dropped at the output (2D UDMA of R rows x OW per channel).
 * Pipeline per block b: the workers pack block b+1 and unpack block b-1 while the executor runs HMX on block b; slab
 * UDMA two blocks ahead, output UDMA one block behind. */
typedef struct {
    /* pack of one block: K rows (koff = byte offsets into the slab buffer, -1 = ones row, -2 = zero row) */
    const uint8_t *slab;
    const int32_t *koff;
    const uint8_t *ones, *zeros;
    uint8_t *Xw;
    int npk, nseg, kt;                 /* k pairs, 64-pixel segments */
    /* unpack of the previous block */
    ep16 *ep;
    int nup;                           /* row pairs to unpack (0: none) */
    atomic_int next;
    int relu;                          /* htp-dav2 conv16k: relu on the packed input (fused relu op) */
} cj16;
/* C558: the unpack of a block whose pixel-tile count pc is odd. Rows are pc * 64 bytes, so odd rows start 64 bytes off a
 * vector boundary (unaligned stores / addend loads) and the last tile of each row is unpacked alone (vdeal against zero,
 * 64-byte masked stores). Per element the same operations as the paired loops below: same outputs. */
static inline __attribute__((always_inline)) HVX_Vector cj_y(const ep16 *e, HVX_Vector h, const uint16_t *a)
{
    if (e->add && e->act == 0) {
        const HVX_VectorPair h0 = Q6_Wsf_vcvt_Vhf(h), x0 = Q6_Wsf_vcvt_Vhf(*(const HVX_UVector *)a);
        const HVX_Vector y = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(h0), Q6_V_lo_W(x0)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(h0), Q6_V_hi_W(x0)));
        if (!e->add2) return y;
        const uint16_t *a2 = e->add2 + (a - e->add);                    /* same layout as the first addend */
        const HVX_VectorPair y0 = Q6_Wsf_vcvt_Vhf(y), z0 = Q6_Wsf_vcvt_Vhf(*(const HVX_UVector *)a2);
        return Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(y0), Q6_V_lo_W(z0)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(y0), Q6_V_hi_W(z0)));
    }
    if (e->act == EW_RELU) return act16(h, NULL, EW_RELU);
    if (e->act == 0) return h;
    return act16(h, NULL, e->act + EPI_SF);
}
static inline void st64m(uint16_t *p, HVX_Vector v)       /* the first 64 bytes of v at p (p 64-byte aligned) */
{
    const HVX_VectorPred q = Q6_Q_vsetq_R(64);
    if (((uintptr_t)p & 127) == 0) Q6_vmem_QRIV(q, (HVX_Vector *)p, v);
    else Q6_vmem_QRIV(Q6_Q_not_Q(q), (HVX_Vector *)((uintptr_t)p - 64), Q6_V_vror_VR(v, 64));
}
static void cj16_unpack_odd(const ep16 *e, int rp)
{
    const int rt = rp >> 4, pr = rp & 15, ostr = e->pc * 32, ncp = e->pc / 2;
    const uint8_t *c = e->C + (size_t)rt * e->pc * T16 + pr * 128;
    uint16_t *o0 = e->out + (size_t)(2 * rp) * ostr, *o1 = o0 + ostr;
    const uint16_t *a0 = e->add ? e->add + (size_t)(2 * rp) * ostr : NULL, *a1 = a0 ? a0 + ostr : NULL;
    const int ad = e->add && e->act == 0;
    for (int cp = 0; cp < ncp; cp++, c += 2 * T16) {
        const HVX_VectorPair dd = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
        *(HVX_UVector *)(o0 + cp * 64) = cj_y(e, Q6_V_lo_W(dd), ad ? a0 + cp * 64 : NULL);
        *(HVX_UVector *)(o1 + cp * 64) = cj_y(e, Q6_V_hi_W(dd), ad ? a1 + cp * 64 : NULL);
    }
    const HVX_VectorPair dd = Q6_W_vdeal_VVR(Q6_V_vzero(), vld(c), -2);      /* last tile: 32 pixels of rows 2rp, 2rp+1 */
    st64m(o0 + ncp * 64, cj_y(e, Q6_V_lo_W(dd), ad ? a0 + ncp * 64 : NULL));
    st64m(o1 + ncp * 64, cj_y(e, Q6_V_hi_W(dd), ad ? a1 + ncp * 64 : NULL));
}
/* r4-dav2 VTCM arena unpack: the output rows go to a padded [C][OH + 2][OWq] arena tensor (row stride ost, the block
 * already offset to (oh0 + 1, 1)) or to the output staging; addends at their own strides (arena tensors: unaligned);
 * pixels with ow >= OW are zeroed (they land in the arena tensor's margins); the per-element arithmetic is cj_y's. */
static inline __attribute__((always_inline)) HVX_Vector ar_y(const ep16 *e, HVX_Vector h, const uint16_t *a, const uint16_t *b)
{
    if (e->add && e->act == 0) {
        const HVX_VectorPair h0 = Q6_Wsf_vcvt_Vhf(h), x0 = Q6_Wsf_vcvt_Vhf(*(const HVX_UVector *)a);
        const HVX_Vector y = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(h0), Q6_V_lo_W(x0)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(h0), Q6_V_hi_W(x0)));
        if (!b) return y;
        const HVX_VectorPair y0 = Q6_Wsf_vcvt_Vhf(y), z0 = Q6_Wsf_vcvt_Vhf(*(const HVX_UVector *)b);
        return Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(y0), Q6_V_lo_W(z0)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(y0), Q6_V_hi_W(z0)));
    }
    if (e->act == EW_RELU) return act16(h, NULL, EW_RELU);
    if (e->act == 0) return h;
    return act16(h, NULL, e->act + EPI_SF);
}
static inline __attribute__((always_inline)) HVX_Vector add16v(HVX_Vector h, HVX_Vector x)   /* RN16(h + x) in fp32 lanes */
{
    const HVX_VectorPair h0 = Q6_Wsf_vcvt_Vhf(h), x0 = Q6_Wsf_vcvt_Vhf(x);
    return Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(h0), Q6_V_lo_W(x0)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(h0), Q6_V_hi_W(x0)));
}
static void cj16_unpack_ar(const ep16 *e, int rp)
{
    const int rt = rp >> 4, pr = rp & 15, ncp = (e->pc + 1) / 2, full = e->pc / 2;
    const uint8_t *c = e->C + (size_t)rt * e->pc * T16 + pr * 128;
    uint16_t *o0 = e->out + (size_t)(2 * rp) * e->ost, *o1 = o0 + e->ost;
    const uint16_t *a0 = e->add ? e->add + (size_t)(2 * rp) * e->ast : NULL, *a1 = a0 ? a0 + e->ast : NULL;
    const uint16_t *b0 = e->add2 ? e->add2 + (size_t)(2 * rp) * e->ast2 : NULL, *b1 = b0 ? b0 + e->ast2 : NULL;
    const int mode = e->add && e->act == 0 ? (b0 ? 2 : 1) : 0;
    int mi = 0;
    /* full vectors: one loop per mode (no per-vector branches, mask index by counter) */
    if (mode == 2)
        for (int cp = 0; cp < full; cp++, c += 2 * T16) {
            const HVX_VectorPair dd = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
            const HVX_Vector m = e->msk[mi];
            if (++mi == e->nmsk) mi = 0;
            *(HVX_UVector *)(o0 + cp * 64) = Q6_V_vand_VV(add16v(add16v(Q6_V_lo_W(dd), *(const HVX_UVector *)(a0 + cp * 64)), *(const HVX_UVector *)(b0 + cp * 64)), m);
            *(HVX_UVector *)(o1 + cp * 64) = Q6_V_vand_VV(add16v(add16v(Q6_V_hi_W(dd), *(const HVX_UVector *)(a1 + cp * 64)), *(const HVX_UVector *)(b1 + cp * 64)), m);
        }
    else if (mode == 1)
        for (int cp = 0; cp < full; cp++, c += 2 * T16) {
            const HVX_VectorPair dd = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
            const HVX_Vector m = e->msk[mi];
            if (++mi == e->nmsk) mi = 0;
            *(HVX_UVector *)(o0 + cp * 64) = Q6_V_vand_VV(add16v(Q6_V_lo_W(dd), *(const HVX_UVector *)(a0 + cp * 64)), m);
            *(HVX_UVector *)(o1 + cp * 64) = Q6_V_vand_VV(add16v(Q6_V_hi_W(dd), *(const HVX_UVector *)(a1 + cp * 64)), m);
        }
    else if (e->act == EW_RELU)
        for (int cp = 0; cp < full; cp++, c += 2 * T16) {
            const HVX_VectorPair dd = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
            const HVX_Vector m = e->msk[mi];
            if (++mi == e->nmsk) mi = 0;
            *(HVX_UVector *)(o0 + cp * 64) = Q6_V_vand_VV(act16(Q6_V_lo_W(dd), NULL, EW_RELU), m);
            *(HVX_UVector *)(o1 + cp * 64) = Q6_V_vand_VV(act16(Q6_V_hi_W(dd), NULL, EW_RELU), m);
        }
    else
        for (int cp = 0; cp < full; cp++, c += 2 * T16) {
            const HVX_VectorPair dd = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
            const HVX_Vector m = e->msk[mi];
            if (++mi == e->nmsk) mi = 0;
            *(HVX_UVector *)(o0 + cp * 64) = Q6_V_vand_VV(ar_y(e, Q6_V_lo_W(dd), a0 ? a0 + cp * 64 : NULL, b0 ? b0 + cp * 64 : NULL), m);
            *(HVX_UVector *)(o1 + cp * 64) = Q6_V_vand_VV(ar_y(e, Q6_V_hi_W(dd), a1 ? a1 + cp * 64 : NULL, b1 ? b1 + cp * 64 : NULL), m);
        }
    if (ncp > full) {                                                  /* odd tile count: the last vector holds 32 pixels */
        const int cp = full;
        const HVX_VectorPair dd = Q6_W_vdeal_VVR(Q6_V_vzero(), vld(c), -2);
        const HVX_Vector m = Q6_V_vand_VV(e->msk[mi], Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), Q6_Vb_vsplat_R(-1), Q6_V_vzero()));
        const HVX_Vector y0 = Q6_V_vand_VV(ar_y(e, Q6_V_lo_W(dd), a0 ? a0 + cp * 64 : NULL, b0 ? b0 + cp * 64 : NULL), m);
        const HVX_Vector y1 = Q6_V_vand_VV(ar_y(e, Q6_V_hi_W(dd), a1 ? a1 + cp * 64 : NULL, b1 ? b1 + cp * 64 : NULL), m);
        if (!e->aout) { st64m(o0 + cp * 64, y0); st64m(o1 + cp * 64, y1); }   /* staging rows: 64-byte aligned */
        else { *(HVX_UVector *)(o0 + cp * 64) = y0; *(HVX_UVector *)(o1 + cp * 64) = y1; }
    }
}
static void cj16_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    cj16 *j = vc;
    const int tot = j->npk + (j->nup + 1) / 2;
    for (;;) {
        const int u = atomic_fetch_add(&j->next, 1);
        if (u >= tot) break;
        if (u < j->npk) {                                  /* k pair u: rows 2u, 2u+1 -> tiles (kt index u/16) */
            const int k0 = 2 * u, k1 = k0 + 1;
            const int32_t o0 = j->koff[k0], o1 = j->koff[k1];
            const uint8_t *r0 = o0 >= 0 ? j->slab + o0 : o0 == -1 ? j->ones : j->zeros;
            const uint8_t *r1 = o1 >= 0 ? j->slab + o1 : o1 == -1 ? j->ones : j->zeros;
            const int s0 = o0 >= 0 ? 128 : 0, s1 = o1 >= 0 ? 128 : 0;     /* the ones / zero rows are one vector */
            uint8_t *d = j->Xw + (size_t)(u >> 4) * T16 + (u & 15) * 128;
            const size_t cs = (size_t)j->kt * T16;
            if (j->relu) {                                 /* relu as act16 EW_RELU: x > 0 ? x : +0 (byte-identical) */
                const HVX_Vector z = Q6_V_vzero();
                for (int s = 0; s < j->nseg; s++) {
                    HVX_Vector a = *(const HVX_UVector *)(r0 + s0 * s), b = *(const HVX_UVector *)(r1 + s1 * s);
                    a = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(a, z), a, z);
                    b = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(b, z), b, z);
                    HVX_VectorPair q = Q6_W_vshuff_VVR(b, a, -2);
                    vst(d + (size_t)(2 * s) * cs, Q6_V_lo_W(q));
                    vst(d + (size_t)(2 * s + 1) * cs, Q6_V_hi_W(q));
                }
            } else
            for (int s = 0; s < j->nseg; s++) {
                HVX_VectorPair q = Q6_W_vshuff_VVR(*(const HVX_UVector *)(r1 + s1 * s), *(const HVX_UVector *)(r0 + s0 * s), -2);
                vst(d + (size_t)(2 * s) * cs, Q6_V_lo_W(q));
                vst(d + (size_t)(2 * s + 1) * cs, Q6_V_hi_W(q));
            }
        } else {                                           /* unpack: two row pairs of the previous block */
            ep16 *e = j->ep;
            const int rp0 = 2 * (u - j->npk);
            if (e->ar) {                                   /* r4-dav2 VTCM arena unpack */
                for (int rp = rp0; rp < rp0 + 2 && rp < j->nup; rp++) cj16_unpack_ar(e, rp);
                continue;
            }
            if (e->pc & 1) {                               /* odd pixel-tile count (C558): rows of pc * 64 bytes */
                for (int rp = rp0; rp < rp0 + 2 && rp < j->nup; rp++) cj16_unpack_odd(e, rp);
                continue;
            }
            for (int rp = rp0; rp < rp0 + 2 && rp < j->nup; rp++) {
                const int rt = rp >> 4, pr = rp & 15, ostr = e->pc * 32;
                const uint8_t *c = e->C + (size_t)rt * e->pc * T16 + pr * 128;
                uint16_t *o0 = e->out + (size_t)(2 * rp) * ostr, *o1 = o0 + ostr;
                const int ncp = e->pc / 2;
                if (e->add && e->act == 0) {               /* fused residual add: RN16(RN16(conv) + x), fp32 lanes */
                    const uint16_t *a0 = e->add + (size_t)(2 * rp) * ostr, *a1 = a0 + ostr;
                    if (e->add2) {                         /* r4 add2: RN16(RN16(RN16(conv) + x) + x2), the unfused adds' roundings */
                        const uint16_t *b0 = e->add2 + (size_t)(2 * rp) * ostr, *b1 = b0 + ostr;
                        for (int cp = 0; cp < ncp; cp++, c += 2 * T16, o0 += 64, o1 += 64, a0 += 64, a1 += 64, b0 += 64, b1 += 64) {
                            HVX_VectorPair dd = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                            const HVX_VectorPair h0 = Q6_Wsf_vcvt_Vhf(Q6_V_lo_W(dd)), x0 = Q6_Wsf_vcvt_Vhf(vld(a0));
                            const HVX_VectorPair h1 = Q6_Wsf_vcvt_Vhf(Q6_V_hi_W(dd)), x1 = Q6_Wsf_vcvt_Vhf(vld(a1));
                            const HVX_Vector y0 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(h0), Q6_V_lo_W(x0)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(h0), Q6_V_hi_W(x0)));
                            const HVX_Vector y1 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(h1), Q6_V_lo_W(x1)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(h1), Q6_V_hi_W(x1)));
                            const HVX_VectorPair g0 = Q6_Wsf_vcvt_Vhf(y0), z0 = Q6_Wsf_vcvt_Vhf(vld(b0));
                            const HVX_VectorPair g1 = Q6_Wsf_vcvt_Vhf(y1), z1 = Q6_Wsf_vcvt_Vhf(vld(b1));
                            vst(o0, Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(g0), Q6_V_lo_W(z0)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(g0), Q6_V_hi_W(z0))));
                            vst(o1, Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(g1), Q6_V_lo_W(z1)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(g1), Q6_V_hi_W(z1))));
                        }
                    } else
                    for (int cp = 0; cp < ncp; cp++, c += 2 * T16, o0 += 64, o1 += 64, a0 += 64, a1 += 64) {
                        HVX_VectorPair dd = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                        const HVX_VectorPair h0 = Q6_Wsf_vcvt_Vhf(Q6_V_lo_W(dd)), x0 = Q6_Wsf_vcvt_Vhf(vld(a0));
                        const HVX_VectorPair h1 = Q6_Wsf_vcvt_Vhf(Q6_V_hi_W(dd)), x1 = Q6_Wsf_vcvt_Vhf(vld(a1));
                        vst(o0, Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(h0), Q6_V_lo_W(x0)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(h0), Q6_V_hi_W(x0))));
                        vst(o1, Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(h1), Q6_V_lo_W(x1)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(h1), Q6_V_hi_W(x1))));
                    }
                } else
                if (e->act == EW_RELU)
                    for (int cp = 0; cp < ncp; cp++, c += 2 * T16, o0 += 64, o1 += 64) {
                        HVX_VectorPair dd = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                        vst(o0, act16(Q6_V_lo_W(dd), NULL, EW_RELU));
                        vst(o1, act16(Q6_V_hi_W(dd), NULL, EW_RELU));
                    }
                else if (e->act == 0)
                    for (int cp = 0; cp < ncp; cp++, c += 2 * T16, o0 += 64, o1 += 64) {
                        HVX_VectorPair dd = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                        vst(o0, Q6_V_lo_W(dd));
                        vst(o1, Q6_V_hi_W(dd));
                    }
                else
                    for (int cp = 0; cp < ncp; cp++, c += 2 * T16, o0 += 64, o1 += 64) {
                        HVX_VectorPair dd = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                        vst(o0, act16(Q6_V_lo_W(dd), NULL, e->act + EPI_SF));
                        vst(o1, act16(Q6_V_hi_W(dd), NULL, e->act + EPI_SF));
                    }
            }
        }
    }
}
static int32_t g_koff[8192];               /* conv16 per-k slab offsets (cached DSP memory: scalar loads stay cheap) */

static int mbh_conv16k(const mbh_op *op, uint8_t *base);
int mbh_conv16(const mbh_op *op, uint8_t *base)
{
    if (op->ip[20]) return mbh_conv16k(op, base);        /* kh-offset variant (htp-dav2, src/htp_fuse16.c pass_convk) */
    const int32_t *q = op->ip;
    const int IC = q[1], IH = q[2], IW = q[3], OC = q[4], OH = q[5], OW = q[6], KH = q[7], KW = q[8], SH = q[9], SW = q[10],
              PH = q[11], PW = q[12], DH = q[13], DW = q[14];
    const int act = op->ip[16], K = op->K, kt = op->kt, Kp = kt * 32, oct = op->nt;
    if ((SW != 1 && SW != 2) || DW != 1 || K != IC * KH * KW + 1 || Kp < K || (kt & 1) || Kp > 8192) return AEE_EBADPARM;
    const int NPH = SW;                                   /* column phases (planes) */
    const int IWs = SW == 2 ? (IW + 1) / 2 : IW;          /* plane row length */
    /* per kw: phase and shift: plane column = ow + sft */
    int phk[64], sftk[64], smin = 0, smax = 0;
    if (KW > 64) return AEE_EBADPARM;
    for (int kw = 0; kw < KW; kw++) {
        const int o = kw * DW - PW;
        phk[kw] = SW == 2 ? (o & 1) : 0;
        sftk[kw] = SW == 2 ? (o - phk[kw]) / 2 : o;
        if (sftk[kw] < smin) smin = sftk[kw];
        if (sftk[kw] > smax) smax = sftk[kw];
    }
    const int Mg = -smin;                                 /* left margin of a slab row */
    const int OWq = (OW + Mg + smax + 1) & ~1;            /* slab row stride (elements) */
    /* r4 s2d planes (ip[19] bit 0, SH = SW = 2): X^T row (ic, kh, kw) of block b is plane (ic, rph(kh), phk(kw)) read at
     * element (b R + Mt + rsft(kh)) OWq + Mg + sftk(kw): the planes are the slabs of every block at once (no slab UDMA) */
    int rphk[64], rsftk[64], Mt = 0, rsmax = 0, PR = 0;
    const int s2d = (op->ip[19] & 1) && SW == 2 && SH == 2 && DH == 1 && KH <= 64 && Mg + IWs <= OWq;
    if (s2d) {
        for (int kh = 0; kh < KH; kh++) {
            const int o = kh - PH;
            rphk[kh] = o & 1; rsftk[kh] = (o - rphk[kh]) / 2;
            if (-rsftk[kh] > Mt) Mt = -rsftk[kh];
            if (rsftk[kh] > rsmax) rsmax = rsftk[kh];
        }
        PR = Mt + ((IH + 1) / 2 > OH + rsmax ? (IH + 1) / 2 : OH + rsmax);
    }
    const int dv = s2d && OWq <= 64 && 64 % OWq == 0 && IW <= 64 && !(op->ip[19] & 2);   /* whole-vector deal (bit 1: off) */
    if (dv) PR = (PR + 64 / OWq - 1) / (64 / OWq) * (64 / OWq);
    const int PS = PR * OWq;                              /* plane elements */
    const uint32_t phB = s2d ? al((uint32_t)IC * 4 * PS * 2 + 2048, 2048) : 0;
    const uint16_t *X = (const uint16_t *)(base + op->in0);
    uint16_t *Y = (uint16_t *)(base + op->out0);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *Wa = V + off; off = al(off + (uint32_t)oct * kt * T16, 2048);
    uint8_t *Bz = V + off; off = al(off + 256, 2048);
    uint8_t *ones = V + off; off = al(off + 256, 256);
    uint8_t *zeros = V + off; off = al(off + 256, 2048);
    uint16_t *Ph = NULL;
    uint8_t *Pst = NULL;
    if (s2d) {
        Ph = (uint16_t *)(V + off); off += phB;
    } else if (SW == 2) {
        Ph = (uint16_t *)(V + off); off = al(off + 2u * IC * IH * IWs * 2 + 256, 2048);
        Pst = V + off; off = al(off + (64u << 10) + 256, 2048);
    }
    const int nsl = IC * KH * NPH;                        /* slabs per block */
    /* per block of R rows: 2 slab buffers, 2 packed X^T, 2 C, 2 output staging */
    const uint32_t avail = g_vtcm_size > off + 16384 ? g_vtcm_size - off - 16384 : 0;
    int R = OH;
    for (; R >= 1; R--) {
        const uint32_t Pp = (uint32_t)((R * OWq + 63) & ~63);
        const uint32_t need = (s2d ? 0 : 2 * al((uint32_t)nsl * R * OWq * 2 + 256, 2048)) + 2 * Pp * Kp * 2 + 4 * Pp * oct * 32 * 2;
        if (need <= avail) break;
    }
    if (R < 1) return AEE_ENOMEMORY;
    {                                                             /* htp-qnn252-tf2: at least ip[23] bits 8-15 row blocks */
        const int nbmin = (op->ip[23] >> 8) & 0xff, rc = nbmin > 1 ? (OH + nbmin - 1) / nbmin : R;
        if (rc >= 1 && rc < R) R = rc;
    }
    const uint32_t Ppm = (uint32_t)((R * OWq + 63) & ~63), slabB = s2d ? 0 : al((uint32_t)nsl * R * OWq * 2 + 256, 2048);
    uint8_t *Sl[2], *Xw[2], *Ct[2];
    uint16_t *Os[2];
    for (int b = 0; b < 2; b++) { Sl[b] = V + off; off += slabB; }
    for (int b = 0; b < 2; b++) { Xw[b] = V + off; off = al(off + Ppm * Kp * 2, 2048); }
    for (int b = 0; b < 2; b++) { Ct[b] = V + off; off = al(off + Ppm * oct * 32 * 2, 2048); }
    for (int b = 0; b < 2; b++) { Os[b] = (uint16_t *)(V + off); off = al(off + Ppm * oct * 32 * 2, 2048); }
    uint8_t *St = NULL;                                   /* s2d: whole-input staging (dead before the first pack) */
    const uint32_t inB = (uint32_t)IC * IH * IW * 2;
    if (s2d) {
        if (inB + 256 <= (uint32_t)(Xw[1] - Xw[0]) * 2) St = Xw[0];
        else { St = V + off; off = al(off + inB + 256, 2048); }
    }
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    g_f16stat[4]++;
    const int idma = s2d ? mbh_dma_1d(St, X, inB) : -1;   /* s2d: input first, weights behind it (waited before HMX) */
    /* s2d: weights per output-channel tile ([oct][kt] tiles: contiguous), block 0's HMX runs o-tile major and waits for
     * each piece (the same tiles into the same accumulators: identical outputs) */
    int wl[64], last = -1;
    const int wpc = s2d && oct <= 64;
    if (wpc) for (int o = 0; o < oct; o++) last = wl[o] = mbh_dma_1d(Wa + (size_t)o * kt * T16, base + op->w + (size_t)o * kt * T16, (uint32_t)kt * T16);
    else last = mbh_dma_1d(Wa, base + op->w, (uint32_t)oct * kt * T16);
    for (int i = 0; i < 64; i++) ((uint16_t *)Bz)[i] = (i & 1) ? 0 : 0x3c00;
    for (int i = 64; i < 128; i++) ((uint16_t *)Bz)[i] = 0;
    vst(ones, Q6_Vh_vsplat_R(0x3c00)); vst(ones + 128, Q6_Vh_vsplat_R(0x3c00));
    vst(zeros, Q6_V_vzero()); vst(zeros + 128, Q6_V_vzero());
    for (int b = 0; b < 2; b++) for (uint32_t i = 0; i < slabB; i += 128) vst(Sl[b] + i, Q6_V_vzero());
    /* per-k offsets into a slab buffer: slab (ic, kh, ph) at ((ic * KH + kh) * NPH + ph) * R * OWq elements */
    if (s2d)
        for (int ic = 0, k = 0; ic < IC; ic++)
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++, k++)
                    g_koff[k] = (int32_t)((((size_t)(ic * 2 + rphk[kh]) * 2 + phk[kw]) * PS + (size_t)(Mt + rsftk[kh]) * OWq + Mg + sftk[kw]) * 2);
    else
    for (int ic = 0, k = 0; ic < IC; ic++)
        for (int kh = 0; kh < KH; kh++)
            for (int kw = 0; kw < KW; kw++, k++)
                g_koff[k] = (int32_t)(((((size_t)ic * KH + kh) * NPH + phk[kw]) * R * OWq + Mg + sftk[kw]) * 2);
    g_koff[K - 1] = -1;
    for (int k = K; k < Kp; k++) g_koff[k] = -2;
    if (!s2d) mbh_dma_wait(last);
    const int nw = mbh_nworkers();
    if (s2d) {                                            /* clear the planes (margins), deal the staged input into them */
        uint64_t tp = mbh_qt();
        if (dv) {
            mbh_dma_wait(idma);
            dl16v d = {(const uint16_t *)St, (const uint16_t *)zeros, Ph, IC, PR / (64 / OWq), IH, IW, OWq, PS, Mt, Mg, 64 / OWq};
            atomic_store(&d.next, 0);
            const uint64_t td = mbh_qt();
            mbh_parallel(dl16v_task, &d, (op->ip[19] & 4) ? 1 : nw);   /* bit 2: debug, executor alone */
            g_f16stat[7] += mbh_qt() - td;
        } else {
            for (uint32_t i = 0; i < phB; i += 128) vst((uint8_t *)Ph + i, Q6_V_vzero());
            mbh_dma_wait(idma);
            dl16s d = {(const uint16_t *)St, Ph, IC * IH, IH, IW, OWq, PS, Mt, Mg};
            atomic_store(&d.next, 0);
            const uint64_t td = mbh_qt();
            mbh_parallel(dl16s_task, &d, nw);
            g_f16stat[7] += mbh_qt() - td;
        }
        g_f16stat[5] += mbh_qt() - tp;
    } else if (SW == 2) {                                        /* deal the input columns into even / odd planes */
        uint64_t tp = mbh_qt();
        const int nrows = IC * IH, crow = (int)((64u << 10) / ((uint32_t)IW * 2));
        if (crow < 1) return AEE_ENOMEMORY;
        for (int r0 = 0; r0 < nrows; r0 += crow) {
            const int n = nrows - r0 < crow ? nrows - r0 : crow;
            mbh_dma_wait(mbh_dma_1d(Pst, X + (size_t)r0 * IW, (uint32_t)n * IW * 2));
            dl16 d = {(const uint16_t *)Pst, Ph, r0, n, IW, IWs, IC * IH};
            atomic_store(&d.next, 0);
            mbh_parallel(dl16_task, &d, nw);
        }
        g_f16stat[5] += mbh_qt() - tp;
    }
    const int nb = (OH + R - 1) / R;
    /* slab UDMA of block bi into buffer Sl[bi & 1]; returns the last descriptor */
    #define SLB(bi) (s2d ? (const uint8_t *)Ph + (size_t)(bi) * R * OWq * 2 : (const uint8_t *)Sl[(bi) & 1])
    #define SLABS(bi) (s2d ? -1 : SLABS_(bi))
    #define SLABS_(bi) ({                                                                                              \
        const int oh0_ = (bi) * R, rr_ = OH - oh0_ < R ? OH - oh0_ : R;                                                \
        uint8_t *sb_ = Sl[(bi) & 1];                                                                                   \
        const int edge_ = oh0_ * SH - PH < 0 || (oh0_ + rr_ - 1) * SH - PH + (KH - 1) * DH >= IH || rr_ < R;          \
        if (edge_) for (uint32_t i_ = 0; i_ < slabB; i_ += 128) vst(sb_ + i_, Q6_V_vzero());                           \
        int l_ = -1;                                                                                                   \
        for (int ic_ = 0; ic_ < IC; ic_++)                                                                            \
            for (int kh_ = 0; kh_ < KH; kh_++) {                                                                       \
                int a_ = 0, e_ = rr_;                                                                                  \
                while (a_ < e_ && (oh0_ + a_) * SH - PH + kh_ * DH < 0) a_++;                                          \
                while (e_ > a_ && (oh0_ + e_ - 1) * SH - PH + kh_ * DH >= IH) e_--;                                    \
                if (e_ <= a_) continue;                                                                                \
                const int ih_ = (oh0_ + a_) * SH - PH + kh_ * DH;                                                       \
                for (int ph_ = 0; ph_ < NPH; ph_++) {                                                                  \
                    const int wl_ = SW == 2 ? (IW + 1 - ph_) / 2 : IW;                                                  \
                    const int nc_ = wl_ < OWq - Mg ? wl_ : OWq - Mg;                                                    \
                    const uint16_t *src_ = SW == 2 ? Ph + (((size_t)ph_ * IC + ic_) * IH + ih_) * IWs                   \
                                                   : X + ((size_t)ic_ * IH + ih_) * IW;                                \
                    uint8_t *dst_ = sb_ + (((((size_t)ic_ * KH + kh_) * NPH + ph_) * R + a_) * OWq + Mg) * 2;           \
                    l_ = mbh_dma_2d(dst_, src_, (uint32_t)nc_ * 2, (uint32_t)(e_ - a_), (uint32_t)OWq * 2,              \
                                    (uint32_t)SH * (SW == 2 ? IWs : IW) * 2);                                          \
                }                                                                                                      \
            }                                                                                                          \
        l_; })
    int sdma[2] = {-1, -1}, odma[2] = {-1, -1};
    ep16 ec[2];
    uint64_t t0 = mbh_qt();
    sdma[0] = SLABS(0);
    mbh_dma_wait(sdma[0]);
    {
        const int Pt0 = (int)(((R < OH ? R : OH) * OWq + 63) & ~63) / 32;
        cj16 j = {SLB(0), g_koff, ones, zeros, Xw[0], Kp / 2, Pt0 / 2, kt, NULL, 0};
        atomic_store(&j.next, 0);
        mbh_parallel(cj16_task, &j, nw);
    }
    if (nb > 1) sdma[1] = SLABS(1);
    if (nb > 2) sdma[0] = SLABS(2);                       /* block 0's buffer is free after its pack */
    g_f16stat[0] += mbh_qt() - t0;
    if (s2d && !wpc) { const uint64_t tw = mbh_qt(); mbh_dma_wait(last); g_f16stat[6] += mbh_qt() - tw; }
    hmx_bias(Bz);
    for (int b = 0; b < nb; b++) {
        const int oh0 = b * R, rr = OH - oh0 < R ? OH - oh0 : R, P = rr * OWq, Pt = ((P + 63) & ~63) / 32;
        /* workers: pack block b+1, unpack block b-1 */
        cj16 j = {NULL, g_koff, ones, zeros, NULL, 0, 0, kt, NULL, 0};
        if (b + 1 < nb) {
            mbh_dma_wait(sdma[(b + 1) & 1]);
            const int rr1 = OH - (b + 1) * R < R ? OH - (b + 1) * R : R, Pt1 = ((rr1 * OWq + 63) & ~63) / 32;
            j.slab = SLB(b + 1); j.Xw = Xw[(b + 1) & 1]; j.npk = Kp / 2; j.nseg = Pt1 / 2;
        }
        if (b >= 1) {
            const int pb = (b - 1) & 1;
            mbh_dma_wait(odma[pb]);
            ec[pb].C = Ct[pb]; ec[pb].out = Os[pb]; ec[pb].add = NULL; ec[pb].add2 = NULL; ec[pb].ar = 0; ec[pb].act = act;
            j.ep = &ec[pb]; j.nup = oct * 16;
        }
        atomic_store(&j.next, 0);
        mbh_launch(cj16_task, &j, nw);
        uint64_t th = mbh_qt();
        if (wpc && b == 0)
            for (int o = 0; o < oct; o++) {
                mbh_dma_wait(wl[o]);
                for (int pt = 0; pt < Pt; pt++) hmx_tile(Wa + (size_t)o * kt * T16, Xw[0] + (size_t)pt * kt * T16, kt, Ct[0] + ((size_t)o * Pt + pt) * T16);
            }
        else
        for (int pt = 0; pt < Pt; pt++)
            for (int o = 0; o < oct; o++) hmx_tile(Wa + (size_t)o * kt * T16, Xw[b & 1] + (size_t)pt * kt * T16, kt, Ct[b & 1] + ((size_t)o * Pt + pt) * T16);
        __asm__ volatile("syncht\n" ::: "memory");
        g_f16stat[1] += mbh_qt() - th;
        th = mbh_qt();
        mbh_join(cj16_task, &j);
        g_f16stat[2] += mbh_qt() - th;
        ec[b & 1].pc = Pt; ec[b & 1].npair = oct * 16;
        if (b >= 1) {                                    /* output of block b-1: per channel, R rows of OW */
            const int pb = (b - 1) & 1, poh = (b - 1) * R, prr = OH - poh < R ? OH - poh : R;
            const int ppt = ec[pb].pc;
            for (int oc = 0; oc < OC; oc++)
                odma[pb] = mbh_dma_2d(Y + (size_t)oc * OH * OW + (size_t)poh * OW, Os[pb] + (size_t)oc * ppt * 32, (uint32_t)OW * 2,
                                      (uint32_t)prr, (uint32_t)OW * 2, (uint32_t)OWq * 2);
        }
        if (b + 3 < nb) sdma[(b + 1) & 1] = SLABS(b + 3);  /* into block b+1's buffer (packed above): one iteration of slack */
    }
    {                                                    /* last block */
        const int b = nb - 1, pb = b & 1, poh = b * R, prr = OH - poh < R ? OH - poh : R;
        mbh_dma_wait(odma[pb]);
        ec[pb].C = Ct[pb]; ec[pb].out = Os[pb]; ec[pb].add = NULL; ec[pb].add2 = NULL; ec[pb].ar = 0; ec[pb].act = act;
        cj16 j = {NULL, g_koff, ones, zeros, NULL, 0, 0, kt, &ec[pb], oct * 16};
        atomic_store(&j.next, 0);
        mbh_parallel(cj16_task, &j, nw);
        const int ppt = ec[pb].pc;
        for (int oc = 0; oc < OC; oc++)
            mbh_dma_2d(Y + (size_t)oc * OH * OW + (size_t)poh * OW, Os[pb] + (size_t)oc * ppt * 32, (uint32_t)OW * 2, (uint32_t)prr,
                       (uint32_t)OW * 2, (uint32_t)OWq * 2);
    }
    #undef SLABS
    #undef SLABS_
    #undef SLB
    mbh_dma_drain();
    return 0;
}

/* MBH_CONV16, kh-offset variant (ip[20] = per-kh weight tiles [KH][oct][ktx], ip[21] = ktx; SH = SW = DH = DW = 1).
 * X^T rows are (ic, kw) + one ones row (Kx = IC KW + 1); per block of R output rows one slab per ic holds the R + KH - 1
 * input rows (row stride OWq, a multiple of 32, zero margins), packed once into weight tiles [Pt'][ktx]. Output pixel
 * tile pt and kh read the X^T tiles at pt + kh OWq / 32 (the next input row is exactly OWq / 32 tiles further), so the
 * KH taps accumulate inside one HMX accumulator; the ones row (bias) is only in kh = 0, and for kh > 0 a last K tile
 * that holds nothing but the ones row is skipped. Slab UDMA: one descriptor per ic (conv16: one per (ic, kh)). */
static inline void hmx_tile_kh(const uint8_t *A, uint32_t astr, const uint8_t *X, uint32_t xstr, int KH, int k0, int k1, uint8_t *O)
{
    __asm__ volatile("mxclracc.hf\n" ::: "memory");
    for (int kh = 0; kh < KH; kh++) {
        const int n = kh ? k1 : k0;
        const uint8_t *a = A + (size_t)kh * astr, *x = X + (size_t)kh * xstr;
        for (int k = 0; k < n; k += 32) {
            const int m = n - k < 32 ? n - k : 32;
            const uint32_t rng = 2048u * (uint32_t)m - 1;
            __asm__ volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n" ::"r"(rng),
                             "r"(a + (size_t)k * T16), "r"(x + (size_t)k * T16) : "memory");
        }
    }
    __asm__ volatile("mxmem(%0, %1):after.hf = acc\n" ::"r"(O), "r"(0) : "memory");
}
static int32_t g_koffk[4096];
static int mbh_conv16k(const mbh_op *op, uint8_t *base)
{
    const int32_t *q = op->ip;
    const int IC = q[1], IH = q[2], IW = q[3], OC = q[4], OH = q[5], OW = q[6], KH = q[7], KW = q[8], PH = q[11], PW = q[12];
    const int act = op->ip[16], ktx = op->ip[21], oct = op->nt, Kx = IC * KW + 1;
    const int reluin = op->ip[23] & 1, addf = (op->flags & MBH_F_ADD) && act == 0;   /* htp-dav2 fusions (pass_convres) */
    const uint16_t *Xa = addf ? (const uint16_t *)(base + op->in2) : NULL;
    const int add2 = addf && (op->ip[19] & 16);                       /* r4 add2: second addend in1 (src/htp_dav4.c) */
    const uint16_t *Xa2 = add2 ? (const uint16_t *)(base + op->in1) : NULL;
    if (q[9] != 1 || q[10] != 1 || q[13] != 1 || q[14] != 1 || ktx * 32 < Kx || ktx * 32 > 4096 || KW > 64) return AEE_EBADPARM;
    const int k1 = (Kx - 1) % 32 == 0 ? ktx - 1 : ktx;          /* kh > 0: skip a K tile holding only the ones row */
    int OWq = (IW + 2 * PW + 31) & ~31;
    if (OWq < ((OW + 31) & ~31)) OWq = (OW + 31) & ~31;
    const int tpr = OWq / 32;                                     /* pixel tiles per row */
    const uint16_t *X = (const uint16_t *)(base + op->in0);
    uint16_t *Y = (uint16_t *)(base + op->out0);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    /* r4-dav2 VTCM arena (ip[19] bit 5, src/htp_dav4.c pass_arena): nout bytes at the top of VTCM hold padded tensors
     * [C][H + 2][OWq] (zero margins, data at (1 + h, 1 + w)) at offsets n0 - 1 (input: the slabs are views of it, no
     * slab UDMA), n1 - 1 (output: the unpack writes it, no output UDMA), n2 - 1 (residual addend read in place) */
    const uint32_t arA = (op->ip[19] & 32) ? (uint32_t)op->nout : 0;
    uint8_t *AR = arA ? V + g_vtcm_size - arA : NULL;
    const int ain = arA && op->n0 > 0, aout = arA && op->n1 > 0, aadd = arA && op->n2 > 0 && addf;
    if (arA && (PH != 1 || PW != 1 || OH != IH || OW != IW || arA >= g_vtcm_size)) return AEE_EBADPARM;
    uint16_t *Tin = ain ? (uint16_t *)(AR + op->n0 - 1) : NULL, *Tout = aout ? (uint16_t *)(AR + op->n1 - 1) : NULL;
    const uint16_t *Tadd = aadd ? (const uint16_t *)(AR + op->n2 - 1) : NULL;
    const int PST = (OH + 2) * OWq;                               /* arena tensor channel stride (elements) */
    const uint32_t wb = (uint32_t)KH * oct * ktx * T16;
    uint8_t *Wa = V + off; off = al(off + wb, 2048);
    uint8_t *Bz = V + off; off = al(off + 256, 2048);
    uint8_t *ones = V + off; off = al(off + 256, 256);
    uint8_t *zeros = V + off; off = al(off + 256, 2048);
    const uint32_t avail = g_vtcm_size > off + 16384 + arA + 1024 ? g_vtcm_size - arA - off - 16384 - 1024 : 0;
    int R = OH;
    for (; R >= 1; R--) {
        const uint32_t rows = (uint32_t)(R + KH - 1), Ptx = rows * tpr + 1, Pt = (uint32_t)R * tpr;   /* + 1: pack pairs */
        const uint32_t need = (ain ? 0 : 2 * al((uint32_t)IC * rows * OWq * 2 + 512, 2048)) + 2 * Ptx * ktx * T16 + (addf ? (add2 ? 8 : 6) : 4) * Pt * oct * T16;
        if (need <= avail) break;
    }
    if (R < 1) return AEE_ENOMEMORY;
    {                                                             /* htp-qnn252-tf: at least ip[23] bits 8-15 row blocks */
        const int nbmin = (op->ip[23] >> 8) & 0xff;
        int rc = (OH + nbmin - 1) / nbmin;
        if (nbmin > 1 && rc >= 1 && rc < R) R = rc;
    }
    const int rowsx = R + KH - 1;
    const uint32_t Ptxm = (uint32_t)rowsx * tpr + 1, Ptm = (uint32_t)R * tpr;
    const uint32_t slabB = ain ? 0 : al((uint32_t)IC * rowsx * OWq * 2 + 512, 2048);
    uint8_t *Sl[2], *Xw[2], *Ct[2];
    uint16_t *Os[2];
    for (int b = 0; b < 2; b++) { Sl[b] = V + off; off += slabB; }
    for (int b = 0; b < 2; b++) { Xw[b] = V + off; off = al(off + Ptxm * ktx * T16, 2048); }
    for (int b = 0; b < 2; b++) { Ct[b] = V + off; off = al(off + Ptm * oct * T16, 2048); }
    for (int b = 0; b < 2; b++) { Os[b] = (uint16_t *)(V + off); off = al(off + Ptm * oct * T16, 2048); }
    uint16_t *Ad[2] = {NULL, NULL};
    if (addf) for (int b = 0; b < 2; b++) { Ad[b] = (uint16_t *)(V + off); off = al(off + Ptm * oct * T16, 2048); }
    uint16_t *Ad2[2] = {NULL, NULL};
    if (add2) for (int b = 0; b < 2; b++) { Ad2[b] = (uint16_t *)(V + off); off = al(off + Ptm * oct * T16, 2048); }
    HVX_Vector *msk = (HVX_Vector *)(V + off);                    /* arena unpack pixel masks */
    const int nmsk = OWq >= 64 ? OWq / 64 : 1;
    off = al(off + (uint32_t)nmsk * 128, 2048);
    if (off + arA > g_vtcm_size) return AEE_ENOMEMORY;
    const int arun = aout || aadd;                                /* unpack through cj16_unpack_ar */
    if (arun)
        for (int i = 0; i < nmsk; i++) {
            uint16_t mm[64] __attribute__((aligned(128)));
            for (int l = 0; l < 64; l++) mm[l] = ((64 * i + l) % OWq) < OW ? 0xffff : 0;
            msk[i] = *(const HVX_Vector *)mm;
        }
    if (aout)                                                     /* margins the unpack does not write: rows 0 and OH + 1, (1, 0) */
        for (int oc = 0; oc < OC; oc++) {
            uint16_t *t = Tout + (size_t)oc * PST;
            for (int i = 0; i < OWq; i += 64) { *(HVX_UVector *)(t + i) = Q6_V_vzero(); *(HVX_UVector *)(t + (size_t)(OH + 1) * OWq + i) = Q6_V_vzero(); }
            t[OWq] = 0;
        }
    g_f16stat[4]++;
    int last = mbh_dma_1d(Wa, base + (uint32_t)op->ip[20], wb);
    for (int i = 0; i < 64; i++) ((uint16_t *)Bz)[i] = (i & 1) ? 0 : 0x3c00;
    for (int i = 64; i < 128; i++) ((uint16_t *)Bz)[i] = 0;
    vst(ones, Q6_Vh_vsplat_R(0x3c00)); vst(ones + 128, Q6_Vh_vsplat_R(0x3c00));
    vst(zeros, Q6_V_vzero()); vst(zeros + 128, Q6_V_vzero());
    for (int b = 0; b < 2; b++) for (uint32_t i = 0; i < slabB; i += 128) vst(Sl[b] + i, Q6_V_vzero());
    /* k = ic * KW + kw: slab ic, element offset kw (slab element j <-> iw = j - PW) */
    for (int ic = 0, k = 0; ic < IC; ic++)
        for (int kw = 0; kw < KW; kw++, k++) g_koffk[k] = (int32_t)(((size_t)ic * (ain ? OH + 2 : rowsx) * OWq + kw) * 2);
    g_koffk[Kx - 1] = -1;
    for (int k = Kx; k < ktx * 32; k++) g_koffk[k] = -2;
    mbh_dma_wait(last);
    const int nw = mbh_nworkers();
    const int nb = (OH + R - 1) / R;
    /* slabs of block bi: input rows ih = oh0 - PH + j, j < R + KH - 1 (clipped to the image; the rest stays zero) */
    #define SLK(bi) (ain ? (const uint8_t *)Tin + (size_t)(bi) * R * OWq * 2 : (const uint8_t *)Sl[(bi) & 1])
    #define SLABSK(bi) (ain ? -1 : SLABSK_(bi))
    #define SLABSK_(bi) ({                                                                                             \
        const int oh0_ = (bi) * R, rr_ = OH - oh0_ < R ? OH - oh0_ : R, nr_ = rr_ + KH - 1;                            \
        uint8_t *sb_ = Sl[(bi) & 1];                                                                                   \
        int j0_ = 0, j1_ = nr_;                                                                                        \
        while (j0_ < j1_ && oh0_ - PH + j0_ < 0) j0_++;                                                                \
        while (j1_ > j0_ && oh0_ - PH + j1_ - 1 >= IH) j1_--;                                                          \
        if (j0_ > 0 || j1_ < rowsx) for (uint32_t i_ = 0; i_ < slabB; i_ += 128) vst(sb_ + i_, Q6_V_vzero());          \
        int l_ = -1;                                                                                                   \
        if (j1_ > j0_)                                                                                                 \
            for (int ic_ = 0; ic_ < IC; ic_++)                                                                         \
                l_ = mbh_dma_2d(sb_ + (((size_t)ic_ * rowsx + j0_) * OWq + PW) * 2,                                     \
                                X + ((size_t)ic_ * IH + (oh0_ - PH + j0_)) * IW, (uint32_t)IW * 2, (uint32_t)(j1_ - j0_),  \
                                (uint32_t)OWq * 2, (uint32_t)IW * 2);                                                  \
        l_; })
    int sdma[2] = {-1, -1}, odma[2] = {-1, -1}, adma[2] = {-1, -1};
    /* addend rows of block bi: per oc, rr rows of OW at row stride OWq (the output staging layout) */
    #define ADDK(bi) (aadd ? -1 : ADDK_(bi))
    #define ADDK_(bi) ({ const int o0_ = (bi) * R, r_ = OH - o0_ < R ? OH - o0_ : R; int l_ = -1;                       \
        const int pt_ = r_ * tpr;                                                                                      \
        for (int oc_ = 0; oc_ < OC; oc_++)                                                                             \
            l_ = mbh_dma_2d(Ad[(bi) & 1] + (size_t)oc_ * pt_ * 32, Xa + (size_t)oc_ * OH * OW + (size_t)o0_ * OW,      \
                            (uint32_t)OW * 2, (uint32_t)r_, (uint32_t)OWq * 2, (uint32_t)OW * 2);                      \
        if (add2)                                                                                                      \
            for (int oc_ = 0; oc_ < OC; oc_++)                                                                         \
                l_ = mbh_dma_2d(Ad2[(bi) & 1] + (size_t)oc_ * pt_ * 32, Xa2 + (size_t)oc_ * OH * OW + (size_t)o0_ * OW,\
                                (uint32_t)OW * 2, (uint32_t)r_, (uint32_t)OWq * 2, (uint32_t)OW * 2);                  \
        l_; })
    /* arena fields of block oh0's unpack (staging strides = the block's pixel count pc * 32, set after its HMX) */
    #define AREP(pb_, oh0_) do { ep16 *E_ = &ec[pb_]; const int ps_ = E_->pc * 32;                                     \
        E_->ar = arun; E_->aout = aout; E_->msk = msk; E_->nmsk = nmsk; E_->ost = ps_; E_->ast = ps_; E_->ast2 = ps_;   \
        if (aout) { E_->out = Tout + (size_t)((oh0_) + 1) * OWq + 1; E_->ost = PST; }                                  \
        if (aadd) { E_->add = Tadd + (size_t)((oh0_) + 1) * OWq + 1; E_->ast = PST; } } while (0)
    ep16 ec[2];
    ec[0].add2 = ec[1].add2 = NULL; ec[0].ar = ec[1].ar = 0;
    uint64_t t0 = mbh_qt();
    sdma[0] = SLABSK(0);
    mbh_dma_wait(sdma[0]);
    {
        const int rr0 = OH < R ? OH : R, Ptx0 = (rr0 + KH - 1) * tpr;
        cj16 j = {SLK(0), g_koffk, ones, zeros, Xw[0], ktx * 16, (Ptx0 + 1) / 2, ktx, NULL, 0};
        j.relu = reluin;
        atomic_store(&j.next, 0);
        mbh_parallel(cj16_task, &j, nw);
    }
    if (nb > 1) sdma[1] = SLABSK(1);
    int spend = -1;                                       /* slab of block 2: its buffer (block 0's) is free now */
    if (nb > 2) spend = SLABSK(2);
    if (addf) adma[0] = ADDK(0);
    g_f16stat[0] += mbh_qt() - t0;
    hmx_bias(Bz);
    const uint32_t astr = (uint32_t)oct * ktx * T16, xstr = (uint32_t)tpr * ktx * T16;
    for (int b = 0; b < nb; b++) {
        const int oh0 = b * R, rr = OH - oh0 < R ? OH - oh0 : R, Pt = rr * tpr;
        cj16 j = {NULL, g_koffk, ones, zeros, NULL, 0, 0, ktx, NULL, 0};
        j.relu = reluin;
        uint64_t tw = mbh_qt();
        if (spend >= 0) { sdma[0] = spend; spend = -1; }  /* block 2 lives in buffer 0 */
        if (b + 1 < nb) {
            mbh_dma_wait(sdma[(b + 1) & 1]);
            const int rr1 = OH - (b + 1) * R < R ? OH - (b + 1) * R : R, Ptx1 = (rr1 + KH - 1) * tpr;
            j.slab = SLK(b + 1); j.Xw = Xw[(b + 1) & 1]; j.npk = ktx * 16; j.nseg = (Ptx1 + 1) / 2;
        }
        if (b >= 1) {
            const int pb = (b - 1) & 1;
            mbh_dma_wait(odma[pb]);
            if (addf) mbh_dma_wait(adma[pb]);
            ec[pb].C = Ct[pb]; ec[pb].out = Os[pb]; ec[pb].add = addf ? Ad[pb] : NULL; ec[pb].add2 = Ad2[pb]; ec[pb].act = act;
            AREP(pb, (b - 1) * R);
            j.ep = &ec[pb]; j.nup = oct * 16;
        }
        g_f16stat[5] += mbh_qt() - tw;
        atomic_store(&j.next, 0);
        mbh_launch(cj16_task, &j, nw);
        uint64_t th = mbh_qt();
        const uint8_t *Xb = Xw[b & 1];
        for (int pt = 0; pt < Pt; pt++)
            for (int o = 0; o < oct; o++)
                hmx_tile_kh(Wa + (size_t)o * ktx * T16, astr, Xb + (size_t)pt * ktx * T16, xstr, KH, ktx, k1, Ct[b & 1] + ((size_t)o * Pt + pt) * T16);
        __asm__ volatile("syncht\n" ::: "memory");
        g_f16stat[1] += mbh_qt() - th;
        th = mbh_qt();
        mbh_join(cj16_task, &j);
        g_f16stat[2] += mbh_qt() - th;
        ec[b & 1].pc = Pt; ec[b & 1].npair = oct * 16;
        tw = mbh_qt();
        if (b >= 1) {
            const int pb = (b - 1) & 1, poh = (b - 1) * R, prr = OH - poh < R ? OH - poh : R, ppt = ec[pb].pc;
            if (!aout)
            for (int oc = 0; oc < OC; oc++)
                odma[pb] = mbh_dma_2d(Y + (size_t)oc * OH * OW + (size_t)poh * OW, Os[pb] + (size_t)oc * ppt * 32, (uint32_t)OW * 2,
                                      (uint32_t)prr, (uint32_t)OW * 2, (uint32_t)OWq * 2);
        }
        /* the slab of block b + 3 goes into block b + 1's buffer, packed during this iteration: one full iteration of
         * slack before it is waited for (issuing b + 2 here left none) */
        if (b + 3 < nb) sdma[(b + 1) & 1] = SLABSK(b + 3);
        if (addf && b + 1 < nb) adma[(b + 1) & 1] = ADDK(b + 1);   /* its buffer held block b-1's addend (unpacked above) */
        g_f16stat[6] += mbh_qt() - tw;
    }
    uint64_t tl = mbh_qt();
    {
        const int b = nb - 1, pb = b & 1, poh = b * R, prr = OH - poh < R ? OH - poh : R;
        mbh_dma_wait(odma[pb]);
        if (addf) mbh_dma_wait(adma[pb]);
        ec[pb].C = Ct[pb]; ec[pb].out = Os[pb]; ec[pb].add = addf ? Ad[pb] : NULL; ec[pb].add2 = Ad2[pb]; ec[pb].act = act;
        AREP(pb, poh);
        cj16 j = {NULL, g_koffk, ones, zeros, NULL, 0, 0, ktx, &ec[pb], oct * 16};
        atomic_store(&j.next, 0);
        mbh_parallel(cj16_task, &j, nw);
        const int ppt = ec[pb].pc;
        if (!aout)
        for (int oc = 0; oc < OC; oc++)
            mbh_dma_2d(Y + (size_t)oc * OH * OW + (size_t)poh * OW, Os[pb] + (size_t)oc * ppt * 32, (uint32_t)OW * 2, (uint32_t)prr,
                       (uint32_t)OW * 2, (uint32_t)OWq * 2);
    }
    #undef SLABSK
    #undef SLABSK_
    #undef SLK
    #undef ADDK
    #undef ADDK_
    #undef AREP
    mbh_dma_drain();
    g_f16stat[7] += mbh_qt() - tl;
    return 0;
}

/* MBH_LIN16, row-chunk pipelined variant (ip[21] bit 0, set by src/htp_fuse16.c): weights resident in VTCM, rows in
 * chunks of RC (64 or 256): the workers pack chunk c+1 and run the epilogue of chunk c-1 while the executor runs HMX
 * on chunk c (all column tiles); row staging UDMA two chunks ahead, output UDMA one chunk behind. Same arithmetic as
 * mbh_lin16 (same tiles, bias in the convert, same epilogue code): byte-identical outputs. */
typedef struct { pk16 *p; ep16 *e; } lp16;
static void lp16_task(void *vc, int w, int nw)
{
    lp16 *l = vc;
    if (l->p) pk16_task(l->p, w, nw);
    if (l->e) ep16_task(l->e, w, nw);
}
/* merged linear in the row-pipelined kernel (htp_tf.c merge): rows r0.. of the staged output (row stride pcb) -> each
 * sub-linear's own tensor (arena offset ip[j], ip[5] column tiles each) */
static int mop_out(const mbh_op *op, uint8_t *base, int mo, int r0, int rows, const uint16_t *ob, uint32_t pcb)
{
    const uint32_t nj = (uint32_t)op->ip[5] * 32;
    int d = -1;
    for (int j = 0; j < mo; j++)
        d = mbh_dma_2d((uint16_t *)(base + (uint32_t)op->ip[j]) + (size_t)r0 * nj, (const uint8_t *)ob + (size_t)j * nj * 2, nj * 2,
                       (uint32_t)rows, nj * 2, pcb);
    return d;
}
static int mbh_lin16p(const mbh_op *op, uint8_t *base)
{
    const int M = op->M, K = op->K, N = op->N, kt = op->kt, nt = op->nt;
    const int Kp = kt * 32;
    if ((nt & 1) || (kt & 1) || Kp < K || nt * 32 < N) return AEE_EBADPARM;
    const int mo = (op->ip[22] & 0x4000) ? op->ip[4] : 0;
    if (mo && (mo > 4 || mo * op->ip[5] != nt || N != nt * 32 || op->ip[16] || (op->flags & MBH_F_ADD) || (op->ip[22] & 0x100)))
        return AEE_EBADPARM;
    const int add = (op->flags & MBH_F_ADD) != 0, act = op->ip[16];
    const int rzm = (op->ip[22] & 0x800) != 0;                  /* htp_tf.c rzmm: A rows computed from the resize input */
    if (rzm && (add || act || mo || (op->ip[22] & 0x100))) return AEE_EBADPARM;
    uint8_t *Xv = NULL;
    if (op->ip[19]) return AEE_ENOMEMORY;                   /* debug serial epilogue: the plain kernel */
    g_epi_c = op->fp[2];
    g_epi_ch = (uint16_t)op->ip[17];
    const uint32_t wtile = (uint32_t)kt * T16, wall = (uint32_t)nt * wtile, sstr = (uint32_t)Kp * 2, pcb = (uint32_t)nt * 64;
    int RC = M > 2048 ? 256 : 64;
    uint8_t *V = g_vtcm, *banks, *lsv = NULL, *Wr, *stg[2], *tiles[2], *Cb[2];
    uint16_t *ob[2], *ab[2] = {NULL, NULL}, *lb[2] = {NULL, NULL};
    float *lng = NULL, *lnb = NULL;
    /* fused layer norm of the output (ip[22] bit 8; out2 = its output, in1 = gamma | beta f32 [N] each, fp[5] eps,
     * ip[22] bits 9 / 10 = no gamma / no beta; htp-student's MBH_F_LN is the same idea on other fields, 16e): only with a full-row epilogue (EPI_LSADD, all columns per unit) */
    const int lnf = (op->ip[22] & 0x100) && (act == EPI_LSADD || (act == 0 && add && !(N & 63))) && N == nt * 32;   /* act 0 + add: htp_tf.c lnfa */
    uint32_t off;
    for (;;) {
        off = 0;
        banks = V + off; off = al(off + (uint32_t)nt * 256, 2048);
        if (act == EPI_LSADD) { lsv = V + off; off = al(off + pcb, 2048); }
        Wr = V + off; off = al(off + wall, 2048);
        for (int b = 0; b < 2; b++) { stg[b] = V + off; off = al(off + (uint32_t)RC * sstr, 2048); }
        for (int b = 0; b < 2; b++) { tiles[b] = V + off; off = al(off + (uint32_t)RC * sstr, 2048); }
        for (int b = 0; b < 2; b++) { Cb[b] = V + off; off = al(off + (uint32_t)RC * pcb, 2048); }
        for (int b = 0; b < 2; b++) { ob[b] = (uint16_t *)(V + off); off = al(off + (uint32_t)RC * pcb, 2048); }
        if (add) for (int b = 0; b < 2; b++) { ab[b] = (uint16_t *)(V + off); off = al(off + (uint32_t)RC * pcb, 2048); }
        if (lnf) {
            for (int b = 0; b < 2; b++) { lb[b] = (uint16_t *)(V + off); off = al(off + (uint32_t)RC * pcb, 2048); }
            lng = (float *)(V + off); off = al(off + (uint32_t)nt * 128, 2048);
            lnb = (float *)(V + off); off = al(off + (uint32_t)nt * 128, 2048);
        }
        if (rzm) { Xv = V + off; off = al(off + (uint32_t)(op->M / op->ip[21]) * (uint32_t)op->ip[20] * sstr, 2048); }
        if (off + 8192 <= g_vtcm_size) break;
        if (RC == 64) return AEE_ENOMEMORY;
        RC = 64;
    }
    if (op->flags & MBH_F_PRE) {                             /* patch-embedding im2col (UDMA list) */
        mbh_op l;
        memset(&l, 0, sizeof l);
        l.kind = MBH_COPY2D;
        l.cs = (uint32_t)op->ip[23];
        const int e = mbh_glue(&l, base);
        if (e) return e;
    }
    const uint16_t *Ad = (const uint16_t *)(base + op->in0);
    const uint16_t *addd = add ? (const uint16_t *)(base + op->in2) : NULL;
    uint16_t *Y = (uint16_t *)(base + op->out0);
    g_f16stat[4]++;
    uint64_t t0 = mbh_qt();
    if (Kp != K)
        for (int b = 0; b < 2; b++) for (uint32_t i = 0; i < (uint32_t)RC * sstr; i += 128) vst(stg[b] + i, Q6_V_vzero());
    const int nch = (M + RC - 1) / RC;
    #define CROWS(c) (M - (c) * RC < RC ? M - (c) * RC : RC)
    #define STAGE(c) (rzm ? -1 : mbh_dma_2d(stg[(c) & 1], Ad + (size_t)(c) * RC * K, (uint32_t)K * 2, (uint32_t)CROWS(c), sstr, (uint32_t)K * 2))
    #define ADDEND(c) mbh_dma_2d(ab[(c) & 1], addd + (size_t)(c) * RC * N, (uint32_t)N * 2, (uint32_t)CROWS(c), pcb, (uint32_t)N * 2)
    int sdma[2] = {-1, -1}, adma[2] = {-1, -1}, odma[2] = {-1, -1};
    rz16 rzc[2];
    if (rzm) {                                                   /* the resize input once, rows padded to Kp with zeros */
        const int C = op->M / op->ip[21], H = op->ip[20];
        if (Kp != K) for (uint32_t i = 0; i < (uint32_t)C * H * sstr; i += 128) vst(Xv + i, Q6_V_vzero());
        const int32_t *tb = (const int32_t *)(base + (uint32_t)op->ip[17]);
        mbh_inval(tb, (uint32_t)op->ip[21] * 16);
        sdma[0] = mbh_dma_2d(Xv, Ad, (uint32_t)K * 2, (uint32_t)(C * H), sstr, (uint32_t)K * 2);
        for (int j = 0; j < 2; j++) rzc[j] = (rz16){Xv, tb, H, op->ip[21], M, 0};
    }
    if (!rzm) sdma[0] = STAGE(0);
    if (nch > 1) sdma[1] = STAGE(1);
    int wl = mbh_dma_1d(banks, base + op->bank, (uint32_t)nt * 256);
    if (lsv) { if (!addd) return AEE_EBADPARM; wl = mbh_dma_1d(lsv, base + op->cs, (uint32_t)N * 2); }
    /* ip[22] bit 12 (htp_tf.c wes): weights in pieces of whole column tiles, chunk 0's HMX waits per piece (scheduling only) */
    const int wes = (op->ip[22] & 0x1000) != 0;
    int wpc[33], wps = (nt + 31) / 32;
    if (wes) {
        if (add) adma[0] = ADDEND(0);
        if (lnf) { mbh_dma_1d(lng, base + op->in1, (uint32_t)N * 4); wl = mbh_dma_1d(lnb, base + op->in1 + (uint32_t)N * 4, (uint32_t)N * 4); }
        if (wps < 1) wps = 1;
        for (int p = 0; p * wps < nt; p++) {
            const int c1 = (p + 1) * wps < nt ? (p + 1) * wps : nt;
            wpc[p] = mbh_dma_1d(Wr + (size_t)p * wps * wtile, base + op->w + (size_t)p * wps * wtile, (uint32_t)(c1 - p * wps) * wtile);
        }
    } else {
    wl = mbh_dma_1d(Wr, base + op->w, wall);
    if (add) adma[0] = ADDEND(0);
    if (lnf) { mbh_dma_1d(lng, base + op->in1, (uint32_t)N * 4); wl = mbh_dma_1d(lnb, base + op->in1 + (uint32_t)N * 4, (uint32_t)N * 4); }
    }
    uint16_t *Yl = lnf ? (uint16_t *)(base + op->out2) : NULL;
    const float *gm = lnf && !(op->ip[22] & 0x200) ? lng : NULL, *bt = lnf && !(op->ip[22] & 0x400) ? lnb : NULL;
    const int nw = mbh_nworkers();
    pk16 pk[2];
    ep16 ec[2];
    mbh_dma_wait(sdma[0]);
    {
        pk16 *p = &pk[0];
        p->stg = stg[0]; p->sstr = sstr; p->tiles = tiles[0]; p->kt = kt; p->r0 = 0; p->npair = (CROWS(0) + 1) / 2; p->nseg = Kp / 64;
        p->rz = rzm ? &rzc[0] : NULL;
        atomic_store(&p->next, 0);
        mbh_parallel(pk16_task, p, nw);
    }
    if (nch > 2) sdma[0] = STAGE(2);
    mbh_dma_wait(wl);
    g_f16stat[0] += mbh_qt() - t0;
    for (int c = 0; c < nch; c++) {
        lp16 l = {NULL, NULL};
        if (c + 1 < nch) {                                   /* pack chunk c+1 */
            mbh_dma_wait(sdma[(c + 1) & 1]);
            pk16 *p = &pk[(c + 1) & 1];
            p->stg = stg[(c + 1) & 1]; p->sstr = sstr; p->tiles = tiles[(c + 1) & 1]; p->kt = kt; p->r0 = 0;
            p->npair = (CROWS(c + 1) + 1) / 2; p->nseg = Kp / 64;
            if (rzm) { rzc[(c + 1) & 1].m0 = (c + 1) * RC; p->rz = &rzc[(c + 1) & 1]; } else p->rz = NULL;
            atomic_store(&p->next, 0);
            l.p = p;
        }
        if (c >= 1) {                                        /* epilogue of chunk c-1 */
            const int b = (c - 1) & 1;
            mbh_dma_wait(odma[b]);                           /* its output staging was last drained for chunk c-3 */
            if (add) mbh_dma_wait(adma[b]);
            ep16 *e = &ec[b];
            e->C = Cb[b]; e->out = ob[b]; e->add = add ? ab[b] : NULL; e->pc = nt; e->npair = ((CROWS(c - 1) + 31) & ~31) / 2;
            e->act = op->ip[18] && act && act != EPI_LSADD ? act + EPI_SF : act;
            e->ls = (const uint16_t *)lsv;
            e->lnout = lnf ? lb[b] : NULL; e->gam = gm; e->bet = bt; e->eps = op->fp[5]; e->ln4 = lnf && !(op->ip[22] & 0x8000) && !(N & 63) ? ((op->ip[22] & 2) ? 2 : 1) : 0;
            atomic_store(&e->next, 0);
            l.e = e;
        }
        mbh_launch(lp16_task, &l, nw);
        uint64_t th = mbh_qt();
        {
            const int nrt = (CROWS(c) + 31) / 32;
            const uint8_t *Tl = tiles[c & 1];
            uint8_t *Cc = Cb[c & 1];
            const int band = (op->ip[22] & 0x2000) != 0;       /* htp_tf.c band: k-tile range per column tile in ip[ct] */
            for (int ct = 0; ct < nt; ct++) {
                if (wes && c == 0 && ct % wps == 0) mbh_dma_wait(wpc[ct / wps]);
                hmx_bias(banks + (size_t)ct * 256);
                const int k0 = band ? (op->ip[ct] & 0xffff) : 0, nk = band ? (op->ip[ct] >> 16) - k0 : kt;
                for (int rt = 0; rt < nrt; rt++)
                    hmx_tile(Tl + (size_t)rt * wtile + (size_t)k0 * T16, Wr + (size_t)ct * wtile + (size_t)k0 * T16, nk, Cc + ((size_t)rt * nt + ct) * T16);
            }
            __asm__ volatile("syncht\n" ::: "memory");
        }
        g_f16stat[1] += mbh_qt() - th;
        th = mbh_qt();
        mbh_join(lp16_task, &l);
        g_f16stat[2] += mbh_qt() - th;
        if (c >= 1) {
            const int b = (c - 1) & 1;
            if (mo) odma[b] = mop_out(op, base, mo, (c - 1) * RC, CROWS(c - 1), ob[b], pcb);
            else
            odma[b] = mbh_dma_2d(Y + (size_t)(c - 1) * RC * N, ob[b], (uint32_t)N * 2, (uint32_t)CROWS(c - 1), (uint32_t)N * 2, pcb);
            if (lnf) odma[b] = mbh_dma_2d(Yl + (size_t)(c - 1) * RC * N, lb[b], (uint32_t)N * 2, (uint32_t)CROWS(c - 1), (uint32_t)N * 2, pcb);
        }
        if (c + 3 < nch) sdma[(c + 1) & 1] = STAGE(c + 3);   /* into chunk c+1's staging (packed above) */
        if (add && c + 1 < nch) adma[(c + 1) & 1] = ADDEND(c + 1);
    }
    {
        const int c = nch, b = (c - 1) & 1;
        mbh_dma_wait(odma[b]);
        if (add) mbh_dma_wait(adma[b]);
        ep16 *e = &ec[b];
        e->C = Cb[b]; e->out = ob[b]; e->add = add ? ab[b] : NULL; e->pc = nt; e->npair = ((CROWS(c - 1) + 31) & ~31) / 2;
        e->act = op->ip[18] && act && act != EPI_LSADD ? act + EPI_SF : act;
        e->ls = (const uint16_t *)lsv;
        e->lnout = lnf ? lb[b] : NULL; e->gam = gm; e->bet = bt; e->eps = op->fp[5]; e->ln4 = lnf && !(op->ip[22] & 0x8000) && !(N & 63) ? ((op->ip[22] & 2) ? 2 : 1) : 0;
        atomic_store(&e->next, 0);
        mbh_parallel(ep16_task, e, nw);
        if (mo) mop_out(op, base, mo, (c - 1) * RC, CROWS(c - 1), ob[b], pcb);
        else
        mbh_dma_2d(Y + (size_t)(c - 1) * RC * N, ob[b], (uint32_t)N * 2, (uint32_t)CROWS(c - 1), (uint32_t)N * 2, pcb);
        if (lnf) mbh_dma_2d(Yl + (size_t)(c - 1) * RC * N, lb[b], (uint32_t)N * 2, (uint32_t)CROWS(c - 1), (uint32_t)N * 2, pcb);
    }
    #undef CROWS
    #undef STAGE
    #undef ADDEND
    mbh_dma_drain();
    return 0;
}

/* ---- r4-stu (g_stu_flags bit 5, HTP_STU=0x20): one-row-block linear for decode-like graphs (the student step) ----
 * Prefetched weights (MBH_F_WPF), M <= 32 (one 32-row tile), output handoff on. Same HMX tiles, biases, epilogue
 * arithmetic (act16 / ln_row / ln_rows4) and panel split as mbh_lin16, so the outputs are the same bits; what changes:
 * - plain linears write their output as whole rows [rows][N] in the handoff slot (each panel's epilogue at its column
 *   offset), DMA them out once and register them for forwarding, so multi-panel outputs (the FFN up projection,
 *   N = 1024) are forwarded to the next linear too;
 * - the addend is read from a forwarded VTCM copy when one exists (no UDMA, no drain), else staged and waited for alone;
 * - no VTCM planning loop (fixed layout for one row tile). Anything else falls back to mbh_lin16. */
typedef struct { ep16 e; int ostr, astr; uint8_t *pk; int c0; } ep16s;   /* r6-stu: pk = consumer tile layout of the rows
                                                                        * (out, or lnout with a layer norm) or NULL; c0 = panel column */
/* r6-stu pack fusion: rows r0, r1 (= row pair rp), 64 columns at column col -> the two HMX activation tiles of a
 * consumer linear (the stores of pk16_task) */
static inline __attribute__((always_inline)) void pk_pair(uint8_t *pk, int rp, int col, HVX_Vector r0, HVX_Vector r1)
{
    uint8_t *d = pk + (size_t)(col >> 5) * T16 + (size_t)(rp & 15) * 128;
    const HVX_VectorPair q = Q6_W_vshuff_VVR(r1, r0, -2);
    vst(d, Q6_V_lo_W(q));
    vst(d + T16, Q6_V_hi_W(q));
}
/* r5-stu: the ln_rows4 first-pass step for one produced 64-element chunk (= ld64 of the stored vector + the adds) */
static inline __attribute__((always_inline)) void ln_acc(HVX_Vector y, HVX_Vector *s, HVX_Vector *t)
{
    HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(y);
    HVX_VectorPair o = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4);
    *s = Q6_Vsf_vadd_VsfVsf(*s, Q6_V_lo_W(o));
    *t = Q6_Vsf_vadd_VsfVsf(*t, Q6_V_hi_W(o));
}
static inline __attribute__((always_inline)) void ep16s_units(ep16s *s, const int ACT, const int ADD)
{
    ep16 *e = &s->e;
    const int ncp = e->pc / 2, ostr = s->ostr, astr = s->astr;
    uint8_t *const pk = s->pk;                                /* r6-stu pack fusion */
    uint8_t *const pko = e->lnout ? NULL : pk;                /* the plain output rows go to the tiles as produced */
    if (!e->lnout && (e->npair & 3) && !(ncp & 3)) {
        /* no layer norm, a row-pair count that does not split evenly over 4 workers (M = 17: 9 pairs): work items of
         * one row pair x half the column pairs (same per-element arithmetic, finer balance) */
        const int hc = ncp / 2;
        for (;;) {
            const int k = atomic_fetch_add(&e->next, 1);
            if (k >= 2 * e->npair) break;
            const int rp = k >> 1, h = k & 1, pr = rp & 15, rt = rp >> 4;
            const uint8_t *c = e->C + (size_t)rt * e->pc * T16 + pr * 128 + (size_t)h * hc * 2 * T16;
            uint16_t *o0 = e->out + (size_t)(2 * rp) * ostr + h * hc * 64, *o1 = o0 + ostr;
            const uint16_t *a0 = ADD ? e->add + (size_t)(2 * rp) * astr + h * hc * 64 : NULL;
            for (int cp = 0; cp + 2 <= hc; cp += 2, c += 4 * T16, o0 += 128, o1 += 128) {
                HVX_VectorPair d = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                HVX_VectorPair f = Q6_W_vdeal_VVR(vld(c + 3 * T16), vld(c + 2 * T16), -2);
                const HVX_Vector y0 = act16(Q6_V_lo_W(d), ADD ? a0 + cp * 64 : NULL, ACT);
                const HVX_Vector y1 = act16(Q6_V_hi_W(d), ADD ? a0 + astr + cp * 64 : NULL, ACT);
                const HVX_Vector y2 = act16(Q6_V_lo_W(f), ADD ? a0 + cp * 64 + 64 : NULL, ACT);
                const HVX_Vector y3 = act16(Q6_V_hi_W(f), ADD ? a0 + astr + cp * 64 + 64 : NULL, ACT);
                vst(o0, y0);
                vst(o1, y1);
                vst(o0 + 64, y2);
                vst(o1 + 64, y3);
            }
            if (pk) {                                           /* r6-stu: the stored rows -> consumer tiles (own pass) */
                const uint16_t *r0 = e->out + (size_t)(2 * rp) * ostr + h * hc * 64;
                for (int c = 0; c < hc * 64; c += 64) pk_pair(pk, rp, s->c0 + h * hc * 64 + c, vld(r0 + c), vld(r0 + ostr + c));
            }
        }
        return;
    }
    /* r5-stu: four-row layer norm (ln_rows4) with its first pass (per-lane fp32 sums of each row, in column order) taken
     * from the rows as they are produced: the same adds in the same order (g_stu_flags bit 12 = off) */
    extern int g_stu_flags;
    const int lnf = e->lnout && e->ln4 == 1 && !(g_stu_flags & 0x1000);
    for (;;) {
        const int k = atomic_fetch_add(&e->next, 2);
        if (k >= e->npair) break;
        const int ke = k + 2 < e->npair ? k + 2 : e->npair;
        HVX_Vector pre[8];
        for (int rp = k; rp < ke; rp++) {
            const int rt = rp >> 4, pr = rp & 15;
            const uint8_t *c = e->C + (size_t)rt * e->pc * T16 + pr * 128;
            uint16_t *o0 = e->out + (size_t)(2 * rp) * ostr, *o1 = o0 + ostr;
            const uint16_t *a0 = ADD ? e->add + (size_t)(2 * rp) * astr : NULL;
            HVX_Vector sa = Q6_V_vzero(), ta = sa, sb = sa, tb = sa;
            int cp = 0;
            for (; cp + 2 <= ncp; cp += 2, c += 4 * T16, o0 += 128, o1 += 128) {
                HVX_VectorPair d = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                HVX_VectorPair f = Q6_W_vdeal_VVR(vld(c + 3 * T16), vld(c + 2 * T16), -2);
                const HVX_Vector y0 = act16(Q6_V_lo_W(d), ADD ? a0 + cp * 64 : NULL, ACT);
                const HVX_Vector y1 = act16(Q6_V_hi_W(d), ADD ? a0 + astr + cp * 64 : NULL, ACT);
                const HVX_Vector y2 = act16(Q6_V_lo_W(f), ADD ? a0 + cp * 64 + 64 : NULL, ACT);
                const HVX_Vector y3 = act16(Q6_V_hi_W(f), ADD ? a0 + astr + cp * 64 + 64 : NULL, ACT);
                vst(o0, y0);
                vst(o1, y1);
                vst(o0 + 64, y2);
                vst(o1 + 64, y3);
                if (lnf) { ln_acc(y0, &sa, &ta); ln_acc(y2, &sa, &ta); ln_acc(y1, &sb, &tb); ln_acc(y3, &sb, &tb); }
            }
            for (; cp < ncp; cp++, c += 2 * T16, o0 += 64, o1 += 64) {
                HVX_VectorPair d = Q6_W_vdeal_VVR(vld(c + T16), vld(c), -2);
                const HVX_Vector y0 = act16(Q6_V_lo_W(d), ADD ? a0 + cp * 64 : NULL, ACT);
                const HVX_Vector y1 = act16(Q6_V_hi_W(d), ADD ? a0 + astr + cp * 64 : NULL, ACT);
                vst(o0, y0);
                vst(o1, y1);
                if (lnf) { ln_acc(y0, &sa, &ta); ln_acc(y1, &sb, &tb); }
            }
            if (lnf && rp - k < 2) { const int q = 4 * (rp - k); pre[q] = sa; pre[q + 1] = ta; pre[q + 2] = sb; pre[q + 3] = tb; }
            if (pko) {                                          /* r6-stu: the stored rows -> consumer tiles (own pass) */
                const uint16_t *r0 = e->out + (size_t)(2 * rp) * ostr;
                for (int c = 0; c < ncp * 64; c += 64) pk_pair(pko, rp, s->c0 + c, vld(r0 + c), vld(r0 + ostr + c));
            }
            if (e->lnout && !(e->ln4 && ke - k == 2)) {    /* LN only with one panel = the whole row (ostr = pc * 32) */
                const size_t r0 = (size_t)(2 * rp) * ostr;
                ln_row(e, (const uint8_t *)(e->out + r0), (uint8_t *)(e->lnout + r0), ostr);
                ln_row(e, (const uint8_t *)(e->out + r0 + ostr), (uint8_t *)(e->lnout + r0 + ostr), ostr);
                if (pk)                                         /* the layer norm rows (one panel: c0 = 0) */
                    for (int c = 0; c < ostr; c += 64)
                        pk_pair(pk, rp, c, vld(e->lnout + r0 + c), vld(e->lnout + r0 + ostr + c));
            }
        }
        if (e->lnout && e->ln4 && ke - k == 2) {
            if (lnf) ln_rows4p(e->out + (size_t)(2 * k) * ostr, ostr, e->lnout + (size_t)(2 * k) * ostr, ostr, ostr, e->gam, e->bet, e->eps, pre);
            else (e->ln4 == 2 ? ln_rows4_2p : ln_rows4)(e->out + (size_t)(2 * k) * ostr, ostr, e->lnout + (size_t)(2 * k) * ostr, ostr, ostr, e->gam, e->bet, e->eps);
            if (pk)                                             /* the four layer norm rows -> two row pairs of tiles */
                for (int q = 0; q < 2; q++) {
                    const uint16_t *l0 = e->lnout + (size_t)(2 * (k + q)) * ostr;
                    for (int c = 0; c < ostr; c += 64) pk_pair(pk, k + q, c, vld(l0 + c), vld(l0 + ostr + c));
                }
        }
    }
}
static void ep16s_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    ep16s *s = vc;
    const int ad = s->e.add != NULL;
    switch (s->e.act) {                                 /* the cases of ep16_task (EPI_LSADD excluded) */
    case 0: if (ad) ep16s_units(s, 0, 1); else ep16s_units(s, 0, 0); break;
    case EW_RELU: if (ad) ep16s_units(s, EW_RELU, 1); else ep16s_units(s, EW_RELU, 0); break;
    case 56: if (ad) ep16s_units(s, 56, 1); else ep16s_units(s, 56, 0); break;
    case EW_GELU: ep16s_units(s, EW_GELU, 0); break;
    case EW_GELU_TANH: ep16s_units(s, EW_GELU_TANH, 0); break;
    case EPI_SWA: ep16s_units(s, EPI_SWA, 1); break;
    case EPI_SWB: ep16s_units(s, EPI_SWB, 1); break;
    case EW_SIGMOID: ep16s_units(s, EW_SIGMOID, 0); break;
    case EW_SILU: ep16s_units(s, EW_SILU, 0); break;
    case EPI_QGELU: ep16s_units(s, EPI_QGELU, 0); break;
    case EPI_MISH: if (ad) ep16s_units(s, EPI_MISH, 1); else ep16s_units(s, EPI_MISH, 0); break;
    default: ep16s_units(s, s->e.act, ad); break;
    }
}
/* r5-stu: a small activation pack (M <= 32: npair x nseg vector pairs) runs on the executor alone: no worker wake /
 * done wait (the same stores, so the same tiles). g_stu_flags bits 8-11: v = 0 -> limit 32 pairs x segments, 15 -> off
 * (always the workers), else 1 << v */
static void pk16s_run(pk16 *p, int nw)
{
    extern int g_stu_flags;
    const int v = (g_stu_flags >> 8) & 15, lim = v == 0 ? 32 : v == 15 ? 0 : 1 << v;
    if (p->npair * p->nseg <= lim) pk16_task(p, 0, 1);
    else mbh_parallel(pk16_task, p, nw);
}
static int mbh_lin16s(const mbh_op *op, uint8_t *base)
{
    if ((op->ip[22] & 1) || (op->flags & MBH_F_PRE) || !(op->flags & MBH_F_WPF)) return AEE_EUNSUPPORTED;
    const int M = op->M, K = op->K, N = op->N, kt = op->kt, nt = op->nt, Kp = kt * 32;
    /* whole rows of N = nt * 32 (the epilogue writes full column pairs: a narrower last panel would overlap rows) */
    if (M < 1 || M > 32 || (nt & 1) || (kt & 1) || Kp < K || nt * 32 != N || N * 2 * 32 > (int)(64u << 10)) return AEE_EUNSUPPORTED;
    const int add = (op->flags & MBH_F_ADD) != 0, act = op->ip[16], ln = (op->flags & MBH_F_LN) != 0;
    if (act == EPI_LSADD || op->ip[19]) return AEE_EUNSUPPORTED;
    if (ln && (nt > 16 || (N & 63))) return AEE_EUNSUPPORTED;
    const int mo = (op->ip[22] & 0x4000) ? op->ip[4] : 0, mw = op->ip[5];
    if (mo && (mo > 4 || mw < 2 || (mw & 1) || mo * mw != nt || add || ln || act)) return AEE_EUNSUPPORTED;
    const uint8_t *pfB = NULL, *pfW = mbh_pf_cur(&pfB);
    if (!pfW) return AEE_EUNSUPPORTED;
    int pc = 8;
    if (ln) pc = nt;
    if (mo) pc = mw;
    if (pc > 16) pc = 16;
    if (pc > nt) pc = nt;
    pc &= ~1;
    const uint32_t pcb = (uint32_t)pc * 64, wtile = (uint32_t)kt * T16, sstr = (uint32_t)Kp * 2;
    const uint32_t hb = 32 * pcb;
    /* handoff slot: plain = rows [32][N] (+ LN rows), merged = one panel buffer per sub-linear (as mbh_lin16) */
    const uint32_t hneed = mo ? (uint32_t)mo * hb : (uint32_t)N * 64 * (ln ? 2 : 1);
    if (hneed > (64u << 10)) return AEE_EUNSUPPORTED;
    uint8_t *ho = mbh_handoff(hneed);
    if (!ho) return AEE_EUNSUPPORTED;                      /* (slot not consumed: mbh_handoff fails only without a range) */
    g_epi_c = op->fp[2];
    g_epi_ch = (uint16_t)op->ip[17];
    g_f16stat[4]++;
    const uint16_t *Ad = (const uint16_t *)(base + op->in0);
    const uint16_t *addd = add ? (const uint16_t *)(base + op->in2) : NULL;
    uint16_t *Y = (uint16_t *)(base + op->out0), *Y2 = ln ? (uint16_t *)(base + op->out1) : NULL;
    /* VTCM: tiles (32 rows), staging (32 rows), C panels x2, addend panels x2, gamma | beta */
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *tiles = V + off; off = al(off + 32 * sstr, 2048);
    uint8_t *stg = V + off; off = al(off + 32 * sstr, 2048);
    uint8_t *Cb[2];
    Cb[0] = V + off; off = al(off + hb, 2048);
    Cb[1] = V + off; off = al(off + hb, 2048);
    uint16_t *ab[2] = {NULL, NULL};
    if (add) { ab[0] = (uint16_t *)(V + off); off = al(off + hb, 2048); ab[1] = (uint16_t *)(V + off); off = al(off + hb, 2048); }
    float *lgam = NULL, *lbet = NULL;
    if (ln) { lgam = (float *)(V + off); lbet = lgam + N; off = al(off + (uint32_t)N * 8, 2048); }
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    int gdma = -1;
    if (ln && !(op->ip[21] & 3)) gdma = mbh_dma_1d(lgam, base + op->ip[20], (uint32_t)N * 8);
    else if (ln && !(op->ip[21] & 1)) gdma = mbh_dma_1d(lgam, base + op->ip[20], (uint32_t)N * 4);
    else if (ln && !(op->ip[21] & 2)) gdma = mbh_dma_1d(lbet, base + op->ip[20] + (uint32_t)N * 4, (uint32_t)N * 4);
    /* addend: forwarded rows (whole rows of N) or staged per panel */
    uint32_t fas = 0;
    const uint8_t *fa = add ? mbh_fwd_get(addd, (uint32_t)N * 2, (uint32_t)M, &fas) : NULL;
    if (fa && (fas & 127)) fa = NULL;
    const int nw = mbh_nworkers(), rows = M, nrt = 1;
    /* ---- input ---- */
    /* r6-stu pack fusion: the producer left this input in the HMX tile layout (mbhtp_pf.c): no pack */
    const uint8_t *pkt = (K == Kp && !(K & 63) && mbh_pk_on()) ? mbh_pk_get(Ad, (uint32_t)K * 2, (uint32_t)M) : NULL;
    const uint8_t *tin = pkt ? pkt : tiles;
    uint32_t fstr = 0;
    const uint8_t *fw = (!pkt && K == Kp && !(K & 63)) ? mbh_fwd_get(Ad, (uint32_t)K * 2, (uint32_t)M, &fstr) : NULL;
    uint64_t t0 = mbh_qt();
    if (pkt) mbh_tr(6);
    else if (fw) {
        mbh_tr(6);
        pk16 p = {fw, fstr, tiles, kt, 0, (rows + 1) / 2, Kp / 64};
        atomic_store(&p.next, 0);
        pk16s_run(&p, nw);
    } else {
        mbh_dma_wait(mbh_dma_2d(stg, Ad, (uint32_t)K * 2, (uint32_t)rows, sstr, (uint32_t)K * 2));
        if (Kp != K) {                                     /* pad columns K..Kp zero, written after the UDMA (no store / UDMA race) */
            const uint32_t kb = (uint32_t)K * 2, v0 = kb & ~127u;
            const HVX_VectorPred keep = Q6_Q_vsetq_R(kb & 127);
            for (int r = 0; r < 2 * ((rows + 1) / 2); r++) {
                uint8_t *row = stg + (size_t)r * sstr;
                if (r >= rows) { for (uint32_t o = 0; o < sstr; o += 128) vst(row + o, Q6_V_vzero()); continue; }
                vst(row + v0, (kb & 127) ? Q6_V_vmux_QVV(keep, vld(row + v0), Q6_V_vzero()) : Q6_V_vzero());
                for (uint32_t o = v0 + 128; o < sstr; o += 128) vst(row + o, Q6_V_vzero());
            }
        }
        mbh_tr(6);
        pk16 p = {stg, sstr, tiles, kt, 0, (rows + 1) / 2, Kp / 64};
        atomic_store(&p.next, 0);
        pk16s_run(&p, nw);
    }
    g_f16stat[0] += mbh_qt() - t0;
    /* r6-stu: our own output rows in a consumer's tile layout too, when a later linear reads them as its A */
    uint8_t *pko = NULL;
    int pkslot = -1;
    const uint16_t *pky = ln ? Y2 : Y;
    if (!mo && mbh_pk_on()) {
        const int pin = (op->flags & MBH_F_PIN) != 0;
        if (mbh_pk_want(op, pky, (uint32_t)N * 2, (uint32_t)rows, pin)) pko = mbh_pk_slot((uint32_t)N * 64, pin, &pkslot);
    }
    mbh_tr(1);
    mbh_pf_wait_cur();
    mbh_tr(2);
    const uint8_t *banks = pfB, *W = pfW;
    uint16_t *rowsb = (uint16_t *)ho, *lnb = ln ? (uint16_t *)(ho + (size_t)N * 64) : NULL;
    ep16s ec[2];
    int pending = -1, jc = 0, odma = -1, ldma = -1;
    int pcol[2] = {0, 0}, pcw[2] = {0, 0};
    for (int ct = 0; ct < nt; ct += pc, jc++) {
        const int pcn = nt - ct < pc ? nt - ct : pc, b = jc & 1;
        const int c0 = ct * 32, cw = c0 + pcn * 32 <= N ? pcn * 32 : N - c0;
        int adma = -1;
        if (add && !fa)
            adma = mbh_dma_2d(ab[b], addd + c0, (uint32_t)cw * 2, (uint32_t)rows, (uint32_t)pcn * 64, (uint32_t)N * 2);
        uint64_t th = mbh_qt();
        for (int j = 0; j < pcn; j++) {
            hmx_bias(banks + (size_t)(ct + j) * 256);
            for (int rt = 0; rt < nrt; rt++)
                hmx_tile(tin + (size_t)rt * wtile, W + (size_t)(ct + j) * wtile, kt, Cb[b] + ((size_t)rt * pcn + j) * T16);
        }
        __asm__ volatile("syncht\n" ::: "memory");
        g_f16stat[1] += mbh_qt() - th;
        if (pending >= 0) {
            th = mbh_qt();
            mbh_join(ep16s_task, &ec[pending]);
            g_f16stat[2] += mbh_qt() - th;
            if (mo) odma = mo_out(op, base, pcol[pending] / mw, mw, 0, rows, ec[pending].e.out, ho);
            pending = -1;
        }
        mbh_dma_wait(adma);
        if (jc == 0) mbh_dma_wait(gdma);
        ep16s *s = &ec[b];
        ep16 *e = &s->e;
        e->C = Cb[b];
        if (mo) { e->out = (uint16_t *)(ho + (size_t)jc * hb); s->ostr = pc * 32; }
        else { e->out = rowsb + c0; s->ostr = N; }
        e->add = add ? (fa ? (const uint16_t *)fa + c0 : ab[b]) : NULL;
        s->astr = add ? (fa ? (int)(fas / 2) : pc * 32) : 0;
        e->pc = pcn; e->npair = (rows + 1) / 2;
        e->act = op->ip[18] && act && act != EPI_LSADD ? act + EPI_SF : act;
        e->ls = NULL;
        e->lnout = ln ? lnb : NULL; e->ln4 = ln && !(op->ip[22] & 0x8000) && !((nt * 32) & 63);
        e->gam = ln && !(op->ip[21] & 1) ? lgam : NULL;
        e->bet = ln && !(op->ip[21] & 2) ? lbet : NULL;
        e->eps = op->fp[4];
        s->pk = pko; s->c0 = c0;
        atomic_store(&e->next, 0);
        pcol[b] = ct; pcw[b] = pcn;
        mbh_launch(ep16s_task, s, nw);
        pending = b;
    }
    mbh_tr(3);
    {
        uint64_t th = mbh_qt();
        mbh_join(ep16s_task, &ec[pending]);
        g_f16stat[2] += mbh_qt() - th;
    }
    mbh_tr(4);
    if (mo) {
        odma = mo_out(op, base, pcol[pending] / mw, mw, 0, rows, ec[pending].e.out, ho);
        mbh_handoff_done(ho, odma);
    } else {
        odma = mbh_dma_1d(Y, rowsb, (uint32_t)rows * N * 2);         /* rows are contiguous on both sides */
        if (ln) ldma = mbh_dma_1d(Y2, lnb, (uint32_t)rows * N * 2);
        mbh_handoff_done(ho, ln ? ldma : odma);
        if (op->flags & MBH_F_PIN) mbh_fwd_pin(Y, (uint32_t)N * 2, (uint32_t)rows, (const uint8_t *)rowsb, (uint32_t)N * 2);
        else mbh_fwd_put(Y, (uint32_t)N * 2, (uint32_t)rows, (const uint8_t *)rowsb, (uint32_t)N * 2);
        if (ln) mbh_fwd_put(Y2, (uint32_t)N * 2, (uint32_t)rows, (const uint8_t *)lnb, (uint32_t)N * 2);
        if (pko) mbh_pk_put(pky, (uint32_t)N * 2, (uint32_t)rows, pko, pkslot);
    }
    mbh_tr(5);
    return 0;
}
