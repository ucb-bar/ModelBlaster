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
typedef struct { const uint8_t *stg; uint32_t sstr; uint8_t *tiles; int kt, r0, npair, nseg; atomic_int next; } pk16;
static void pk16_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    pk16 *p = vc;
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
static float g_epi_c;                        /* EPI_QGELU constant of the running op */
static inline __attribute__((always_inline)) HVX_Vector epi_act(int act, HVX_Vector a)
{
    if (act == EPI_QGELU) return Q6_Vsf_vmpy_VsfVsf(a, vsigmoid_fast(Q6_Vsf_vmpy_VsfVsf(a, fsplat(g_epi_c))));
    if (act == EW_SIGMOID) return vsigmoid_fast(a);
    if (act == EW_SILU) return Q6_Vsf_vmpy_VsfVsf(a, vsigmoid_fast(a));
    if (act == EW_GELU)
        return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fsplat(0.5f), a),
                                  Q6_Vsf_vadd_VsfVsf(fsplat(1.0f), verf_as28(Q6_Vsf_vmpy_VsfVsf(a, fsplat(0.70710678118654752f)))));
    return ew(act, a, a, a);
}
static uint16_t g_epi_ch;                    /* EPI_QGELU constant as binary16 bits */
#define EPI_SF 100                           /* act + EPI_SF: fp32 math (HTP_EPI_SF, debug / reference) */
#define EPI_SWA 21                           /* swiglu, the linear is the gate: y = silu(h) * addend */
#define EPI_SWB 22                           /* swiglu, the linear is the up projection: y = silu(addend) * h */
static inline __attribute__((always_inline)) HVX_Vector act16(HVX_Vector h, const uint16_t *ad, const int act)
{
    HVX_Vector y;
    switch (act) {
    case 0: y = h; break;
    case EW_RELU: y = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(h, Q6_V_vzero()), h, Q6_V_vzero()); break;
    case EPI_QGELU: y = hmul(h, hsigmoid(hmul(h, Q6_Vh_vsplat_R(g_epi_ch)))); break;
    case EW_SIGMOID: y = hsigmoid(h); break;
    case EW_SILU: y = hmul(h, hsigmoid(h)); break;
    case EW_GELU: y = hgelu(h); break;
    case EPI_SWA: return hmul(hmul(h, hsigmoid(h)), vld(ad));
    case EPI_SWB: { const HVX_Vector g = vld(ad); return hmul(hmul(g, hsigmoid(g)), h); }
    case EW_GELU_TANH:                         /* x sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3)) */
        y = hmul(h, hsigmoid(hmul(h, hadd(Q6_Vh_vsplat_R(0x3E62), hmul(hmul(h, h), Q6_Vh_vsplat_R(0x2C91))))));
        break;
    default: {                                 /* fp32 lanes: lo = even, hi = odd; vcvt(lo, hi) interleaves back */
        HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(h);
        const int a2 = act >= EPI_SF ? act - EPI_SF : act;
        y = Q6_Vhf_vcvt_VsfVsf(epi_act(a2, Q6_V_lo_W(w)), epi_act(a2, Q6_V_hi_W(w)));
    }
    }
    return ad ? hadd(y, vld(ad)) : y;
}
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
        }
    }
}
static void ep16_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    ep16 *e = vc;
    const int ad = e->add != NULL;
    switch (e->act) {
    case 0: if (ad) ep16_units(e, 0, 1); else ep16_units(e, 0, 0); break;
    case EW_RELU: if (ad) ep16_units(e, EW_RELU, 1); else ep16_units(e, EW_RELU, 0); break;
    case EW_GELU: ep16_units(e, EW_GELU, 0); break;
    case EW_GELU_TANH: ep16_units(e, EW_GELU_TANH, 0); break;
    case EPI_SWA: ep16_units(e, EPI_SWA, 1); break;
    case EPI_SWB: ep16_units(e, EPI_SWB, 1); break;
    case EW_SIGMOID: ep16_units(e, EW_SIGMOID, 0); break;
    case EW_SILU: ep16_units(e, EW_SILU, 0); break;
    case EPI_QGELU: ep16_units(e, EPI_QGELU, 0); break;
    default: ep16_units(e, e->act, ad); break;          /* rare: act + addend, fp32 kinds */
    }
}

static inline int getenv_noresident(void) { return 0; }
int mbh_lin16(const mbh_op *op, uint8_t *base)
{
    const int M = op->M, K = op->K, N = op->N, kt = op->kt, nt = op->nt;      /* nt even, kt even (Kp % 64 == 0) */
    const int Kp = kt * 32;
    if ((nt & 1) || (kt & 1) || Kp < K || nt * 32 < N) return AEE_EBADPARM;
    const int add = (op->flags & MBH_F_ADD) != 0, act = op->ip[16];
    g_epi_c = op->fp[2];
    g_epi_ch = (uint16_t)op->ip[17];

    const uint16_t *Ad = (const uint16_t *)(base + op->in0);
    const uint16_t *addd = add ? (const uint16_t *)(base + op->in2) : NULL;
    const uint8_t *Wd = base + op->w, *Bd = base + op->bank;
    uint16_t *Y = (uint16_t *)(base + op->out0);
    g_f16stat[4]++;

    /* ---- VTCM plan: weights streamed in double-buffered column panels (overlapping HMX with the weight traffic);
     * resident instead when they fit and the op has more than one row block ---- */
    uint8_t *V = g_vtcm;
    const uint32_t wtile = (uint32_t)kt * T16, wall = (uint32_t)nt * wtile;
    const uint32_t sstr = (uint32_t)Kp * 2, CH = Kp > 4096 ? 32 : 64;
    const int Mp = (M + 63) & ~63;
    uint32_t off;
    uint8_t *banks, *Wb[2], *stg[2];
    int resident = 0, pw = 0, pc = 0, MB = 0;
    uint32_t pcb = 0;
    for (int attempt = 0; attempt < 2; attempt++) {
        off = 0;
        banks = V + off; off = al(off + (uint32_t)nt * 256, 2048);
        if (resident) {
            pw = nt;
            Wb[0] = Wb[1] = V + off; off = al(off + wall, 2048);
        } else {
            pw = (int)((384u << 10) / wtile) & ~1;
            if (pw < 2) pw = 2;
            if (pw > nt) pw = nt;
            Wb[0] = V + off; off = al(off + (uint32_t)pw * wtile, 2048);
            Wb[1] = V + off; off = al(off + (uint32_t)pw * wtile, 2048);
        }
        pc = resident ? 8 : pw;
        if (pc > 16) pc = 16;
        if (pc > nt) pc = nt;
        pc &= ~1;
        stg[0] = V + off; off = al(off + CH * sstr, 2048);
        stg[1] = V + off; off = al(off + CH * sstr, 2048);
        pcb = (uint32_t)pc * 32 * 2;                             /* bytes per row of a panel */
        const uint32_t rowb = (uint32_t)Kp * 2 + 2 * pcb + 2 * pcb + (add ? 2 * pcb : 0);
        const uint32_t avail = g_vtcm_size > off + 8192 ? g_vtcm_size - off - 8192 : 0;
        MB = (int)(avail / rowb) & ~63;
        if (MB > Mp) MB = Mp;
        if (MB > 4096) MB = 4096;
        if (resident || MB >= M || wall > (3u << 20) + (1u << 19) || getenv_noresident()) break;
        resident = 1;
    }
    if (MB < 64) return AEE_ENOMEMORY;
    uint8_t *tiles = V + off; off = al(off + (uint32_t)MB * Kp * 2, 2048);
    uint8_t *Cb[2];
    Cb[0] = V + off; off = al(off + (uint32_t)MB * pcb, 2048);
    Cb[1] = V + off; off = al(off + (uint32_t)MB * pcb, 2048);
    uint16_t *ob[2], *ab[2] = {NULL, NULL};
    ob[0] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pcb, 2048);
    ob[1] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pcb, 2048);
    if (add) {
        ab[0] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pcb, 2048);
        ab[1] = (uint16_t *)(V + off); off = al(off + (uint32_t)MB * pcb, 2048);
    }
    if (off > g_vtcm_size) return AEE_ENOMEMORY;

    /* pad columns K..Kp of the staging stay zero (UDMA writes K columns); weights are zero there too */
    if (Kp != K)
        for (uint32_t i = 0; i < 2 * CH * sstr; i += 128) vst(stg[0] + i, Q6_V_vzero());   /* stg[1] follows stg[0] */
    int wlast = mbh_dma_1d(banks, Bd, (uint32_t)nt * 256);
    if (resident) wlast = mbh_dma_1d(Wb[0], Wd, wall);       /* waited before the first HMX panel */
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
        int dsl = mbh_dma_2d(stg[0], Ad + (size_t)rb * K, (uint32_t)K * 2, (uint32_t)(rows < (int)CH ? rows : (int)CH), sstr, (uint32_t)K * 2);
        if (!resident) wnext = mbh_dma_1d(Wb[0], Wd, (uint32_t)(pw < nt ? pw : nt) * wtile);   /* behind the first chunk */
        for (int c = 0; c < nch; c++) {
            mbh_dma_wait(dsl);
            if (c + 1 < nch) {
                const int r1 = (c + 1) * CH, n1 = rows - r1 < (int)CH ? rows - r1 : (int)CH;
                dsl = mbh_dma_2d(stg[(c + 1) & 1], Ad + (size_t)(rb + r1) * K, (uint32_t)K * 2, (uint32_t)n1, sstr, (uint32_t)K * 2);
            }
            pk16 p = {stg[c & 1], sstr, tiles, kt, c * (int)CH, (int)CH / 2, Kp / 64};
            atomic_store(&p.next, 0);
            mbh_parallel(pk16_task, &p, nw);
        }
        g_f16stat[0] += mbh_qt() - t0;
        /* ---- panels (the first weight panel was issued before staging) ---- */
        if (resident) { mbh_dma_wait(wlast); wlast = -1; }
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
                    odma[pb] = mbh_dma_2d(Y + (size_t)rb * N + pcc0, ec[pb].out, (uint32_t)ccw * 2, (uint32_t)rows, (uint32_t)N * 2,
                                          (uint32_t)pcwn * 64);
                    pending = -1;
                }
                mbh_dma_wait(odma[b]);                     /* out staging b free; also completes the addend DMA */
                if (add) mbh_dma_drain();
                ep16 *e = &ec[b];
                e->C = Cb[b]; e->out = ob[b]; e->add = add ? ab[b] : NULL;
                e->pc = pcn; e->npair = rp / 2; e->act = op->ip[18] && act ? act + EPI_SF : act;
                atomic_store(&e->next, 0);
                pcol[b] = ct; pcw[b] = pcn;
                if (op->ip[19]) {                          /* debug: epilogue after HMX, not overlapped */
                    uint64_t ts = mbh_qt();
                    mbh_parallel(ep16_task, e, nw);
                    g_f16stat[6] += mbh_qt() - ts;
                    const int ccw = c0 + pcn * 32 <= N ? pcn * 32 : N - c0;
                    odma[b] = mbh_dma_2d(Y + (size_t)rb * N + c0, e->out, (uint32_t)ccw * 2, (uint32_t)rows, (uint32_t)N * 2, (uint32_t)pcn * 64);
                    continue;
                }
                mbh_launch(ep16_task, e, nw);
                pending = b;
            }
        }
        if (pending >= 0) {
            uint64_t th = mbh_qt();
            mbh_join(ep16_task, &ec[pending]);
            g_f16stat[2] += mbh_qt() - th;
            const int pb = pending, pcc0 = pcol[pb] * 32, pcwn = pcw[pb];
            const int ccw = pcc0 + pcwn * 32 <= N ? pcwn * 32 : N - pcc0;
            odma[pb] = mbh_dma_2d(Y + (size_t)rb * N + pcc0, ec[pb].out, (uint32_t)ccw * 2, (uint32_t)rows, (uint32_t)N * 2, (uint32_t)pcwn * 64);
        }
        mbh_dma_drain();                                   /* staging and tiles are reused by the next block */
    }
    mbh_dma_drain();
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

/* MBH_CONV16: conv2d NCHW -> NCHW, binary16, stride-1 columns (SW = DW = 1), on HMX fp16 (opt-in, bounded error).
 * Transposed GEMM: Y^T[OC][pixels] = W[OC][K] X^T[K][pixels], K = (ic, kh, kw) + one bias row of ones (the bias is
 * column K-1 of W, inside the accumulator). W is packed at prepare as activation tiles [OCt][kt]; per block of R output
 * rows, X^T is built by UDMA (one 2D descriptor per (ic, kh, kw): R rows of a shifted input row, zero padding kept
 * zero), packed into weight tiles [Pt][kt], HMX gives output tiles (r = oc, c = pixel), unpacked to [OC][P] rows and
 * UDMA'd to the NCHW output. */
int mbh_conv16(const mbh_op *op, uint8_t *base)
{
    const int32_t *q = op->ip;
    const int IC = q[1], IH = q[2], IW = q[3], OC = q[4], OH = q[5], OW = q[6], KH = q[7], KW = q[8], SH = q[9], SW = q[10],
              PH = q[11], PW = q[12], DH = q[13], DW = q[14];
    const int act = op->ip[16], K = op->K, kt = op->kt, Kp = kt * 32, oct = op->nt;
    if ((SW != 1 && SW != 2) || DW != 1 || K != IC * KH * KW + 1 || Kp < K || (kt & 1)) return AEE_EBADPARM;
    const int IWs = SW == 2 ? (IW + 1) / 2 : IW;             /* row length of the (phase) planes the UDMA reads */
    const uint16_t *X = (const uint16_t *)(base + op->in0);
    uint16_t *Y = (uint16_t *)(base + op->out0);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *Wa = V + off; off = al(off + (uint32_t)oct * kt * T16, 2048);
    uint8_t *Bz = V + off; off = al(off + 256, 2048);
    uint16_t *Ph = NULL;                                      /* SW = 2: even / odd column planes [2][IC][IH][IWs] */
    uint8_t *Pst = NULL;
    if (SW == 2) {
        Ph = (uint16_t *)(V + off); off = al(off + 2u * IC * IH * IWs * 2 + 256, 2048);
        Pst = V + off; off = al(off + (64u << 10) + 256, 2048);
    }
    const uint32_t per_px = (uint32_t)Kp * 4 + (uint32_t)oct * 32 * 4;
    const uint32_t avail = g_vtcm_size > off + 8192 ? g_vtcm_size - off - 8192 : 0;
    int R = (int)((avail / per_px) / (uint32_t)OW);
    if (R > OH) R = OH;
    while (R > 1 && ((R * OW + 63) & ~63) * per_px > avail) R--;
    if (R < 1 || (uint32_t)((OW + 63) & ~63) * per_px > avail) return AEE_ENOMEMORY;
    const int Pmax = R * OW, Ppm = (Pmax + 63) & ~63;
    uint8_t *Xr = V + off; off = al(off + (uint32_t)Kp * Ppm * 2, 2048);
    uint8_t *Xw = V + off; off = al(off + (uint32_t)Kp * Ppm * 2, 2048);
    uint8_t *Ct = V + off; off = al(off + (uint32_t)oct * 32 * Ppm * 2, 2048);
    uint16_t *Os = (uint16_t *)(V + off); off = al(off + (uint32_t)oct * 32 * Ppm * 2, 2048);
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    g_f16stat[4]++;
    int last = mbh_dma_1d(Wa, base + op->w, (uint32_t)oct * kt * T16);
    for (int i = 0; i < 64; i++) ((uint16_t *)Bz)[i] = (i & 1) ? 0 : 0x3c00;
    for (int i = 64; i < 128; i++) ((uint16_t *)Bz)[i] = 0;
    mbh_dma_wait(last);
    const int nw = mbh_nworkers();
    if (SW == 2) {                                           /* deal the input columns into even / odd planes */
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
    const uint32_t xs = (uint32_t)Ppm * 2;                    /* X^T row stride (bytes), fixed for the op */
    int zeroed = 0;
    for (int oh0 = 0; oh0 < OH; oh0 += R) {
        const int rr = OH - oh0 < R ? OH - oh0 : R, P = rr * OW, Pt = ((P + 63) & ~63) / 32;
        uint64_t t0 = mbh_qt();
        const int edge = oh0 * SH - PH < 0 || (oh0 + rr - 1) * SH - PH + (KH - 1) * DH >= IH || rr < R;
        if (!zeroed || edge) {
            for (uint32_t i = 0; i < (uint32_t)Kp * xs; i += 128) vst(Xr + i, Q6_V_vzero());
            const HVX_Vector one = Q6_V_vsplat_R(0x3c003c00);
            for (uint32_t i = 0; i < xs; i += 128) vst(Xr + (size_t)(K - 1) * xs + i, one);
            zeroed = 1;
        }
        for (int ic = 0, k = 0; ic < IC; ic++)
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++, k++) {
                    int a = oh0, b = oh0 + rr;                     /* valid oh: 0 <= oh*SH - PH + kh*DH < IH */
                    while (a < b && a * SH - PH + kh * DH < 0) a++;
                    while (b > a && (b - 1) * SH - PH + kh * DH >= IH) b--;
                    if (b <= a) continue;
                    const int o = kw * DW - PW;                    /* iw = SW ow + o */
                    int ow0 = 0, ow1 = OW;
                    while (ow0 < OW && SW * ow0 + o < 0) ow0++;
                    while (ow1 > ow0 && SW * (ow1 - 1) + o >= IW) ow1--;
                    if (ow1 <= ow0) continue;
                    const int ih = a * SH - PH + kh * DH;
                    const int ph = SW == 2 ? (o & 1) : 0, sft = SW == 2 ? (o - ph) / 2 : o;     /* plane column = ow + sft */
                    const uint16_t *src = SW == 2 ? Ph + (((size_t)ph * IC + ic) * IH + ih) * IWs + ow0 + sft
                                                  : X + ((size_t)ic * IH + ih) * IW + ow0 + sft;
                    mbh_dma_2d(Xr + (size_t)k * xs + ((size_t)(a - oh0) * OW + ow0) * 2, src,
                               (uint32_t)(ow1 - ow0) * 2, (uint32_t)(b - a), (uint32_t)OW * 2, (uint32_t)SH * IWs * 2);
                }
        mbh_dma_drain();
        pkg p = {Xr, xs, Xw, T16, (uint32_t)kt * T16, Kp / 2, Pt / 2};
        atomic_store(&p.next, 0);
        mbh_parallel(pkg_task, &p, nw);
        g_f16stat[0] += mbh_qt() - t0;
        uint64_t th = mbh_qt();
        hmx_bias(Bz);
        for (int pt = 0; pt < Pt; pt++)
            for (int o = 0; o < oct; o++) hmx_tile(Wa + (size_t)o * kt * T16, Xw + (size_t)pt * kt * T16, kt, Ct + ((size_t)o * Pt + pt) * T16);
        __asm__ volatile("syncht\n" ::: "memory");
        g_f16stat[1] += mbh_qt() - th;
        th = mbh_qt();
        ep16 e = {Ct, Os, NULL, Pt, oct * 16, act};
        atomic_store(&e.next, 0);
        mbh_parallel(ep16_task, &e, nw);
        mbh_dma_wait(mbh_dma_2d(Y + (size_t)oh0 * OW, Os, (uint32_t)P * 2, (uint32_t)OC, (uint32_t)OH * OW * 2, (uint32_t)Pt * 64));
        g_f16stat[2] += mbh_qt() - th;
    }
    return 0;
}
