/* Tiny attention on HVX (opt-in fp16 HMX variant; REPORT 16e): the fused attention chain of the student (8 heads,
 * D = 32, Sq = 16, Sk = 16 / 17) without the HMX path's 64-padded tiles, transposes and key centring.
 *
 * Shapes: D = 32, an even number of heads at adjacent column offsets (head stride = D), Sq, Sk <= 32, rows aligned to
 * 128 bytes. q / k / v rows are staged by three 2D UDMAs; one HVX job per pair of heads (= one vector column of the
 * rows: halves 0..31 head 2c, 32..63 head 2c + 1); output rows staged and written by one 2D UDMA.
 *
 * Arithmetic, following the rounding points of the unfused reference chain (kern_ref: every op in fp32, binary16
 * tensors between ops):
 *   s = RN16(sum_d q_d k_d)      fp32 sum in d order, exact binary16 products (vmpyacc sf <- hf x hf)
 *   t = RN16(s * c)              c = the mul_scalar constant in fp32 (1 when absent)
 *   u = RN16(t + mask)           ewise2 add of the constant mask (absent: no-op)
 *   P = RN16(e / sum e), e = exp(u - max u)   fp32 (vector exp ~2 ulp, reciprocal ~1 ulp; reference expf, division)
 *   y = RN16(sum_j P_j v_j)      fp32 sum in j order (vmpyacc)
 * so it differs from the reference only by the exp / reciprocal ulps (bounded kind, more accurate than the HMX path).
 *
 * Layouts: two queries per accumulator pair. X = vsplat of the word (q_i[d], q_i+1[d]) (a vshuff of rows i, i+1 gives
 * these words), Y = K^T row d with every key duplicated, so vmpyacc's even lanes (lo) are query i over keys 0..31 and
 * the odd lanes (hi) query i+1. K^T comes from one 64 x 64 binary16 transpose per pair of heads. P pairs are the
 * vcvt(P_i, P_i+1) interleave read back as words; V rows are duplicated per lane pair the same way. */
#include <stdlib.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_vmath.h"

static inline void tt_trans64(HVX_Vector *v, HVX_Vector *tmp)   /* 64 x 64 binary16 block in v[0..63], in place */
{
    for (int round = 0; round < 6; round++) {
        HVX_Vector *s = (round & 1) ? tmp : v, *d = (round & 1) ? v : tmp;
        for (int i = 0; i < 32; i++) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(s[i + 32], s[i], -2);
            d[2 * i] = Q6_V_lo_W(p);
            d[2 * i + 1] = Q6_V_hi_W(p);
        }
    }
}
/* all 32 fp32 lanes = max / sum of the lanes */
static inline HVX_Vector tt_hmax(HVX_Vector x)
{
    for (int s = 64; s >= 4; s >>= 1) x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, s));
    return x;
}
static inline HVX_Vector tt_hsum(HVX_Vector x)
{
    for (int s = 64; s >= 4; s >>= 1) x = Q6_Vsf_vadd_VsfVsf(x, Q6_V_vror_VR(x, s));
    return x;
}
/* round two fp32 vectors to binary16 and back (lane order kept: vcvt interleaves, vcvt back de-interleaves) */
static inline void tt_rn16(HVX_Vector *a, HVX_Vector *b)
{
    const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(Q6_Vhf_vcvt_VsfVsf(*a, *b));
    *a = Q6_V_lo_W(w);
    *b = Q6_V_hi_W(w);
}

typedef struct {
    const uint8_t *Qs, *Ks, *Vs;            /* VTCM rows (staged or forwarded), row strides qst / kst / vs2 bytes */
    uint8_t *Ys;                            /* row stride rb */
    uint32_t qst, kst, vs2;
    uint8_t *scr;                           /* per job: 64 + 64 transpose, 64 kT2, 64 v2 vectors */
    const float *mtab;                      /* VTCM [mrows][32] fp32 mask rows in key order (NULL: none) */
    uint32_t rb;
    int Sq, Sk, mrows, ncol;
    float c;
    atomic_int next;
} tt_ctx;

static void tt_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    tt_ctx *t = vc;
    const HVX_Vector ninf = Q6_V_vsplat_R(0xff800000), zero = Q6_V_vzero(), cv = fsplat(t->c);
    const HVX_VectorPred kval = Q6_Q_vsetq_R(t->Sk * 4);           /* fp32 lanes j < Sk */
    uint32_t qw[2][16][32] __attribute__((aligned(128)));          /* [head][query pair][d] words (q_i, q_i+1) */
    uint32_t pw[4][32] __attribute__((aligned(128)));              /* P pair words of the current query pairs x heads */
    for (;;) {
        const int col = atomic_fetch_add(&t->next, 1);
        if (col >= t->ncol) break;
        HVX_Vector *tb = (HVX_Vector *)(t->scr + (size_t)col * 256 * 128), *tb2 = tb + 64, *kt2 = tb + 128, *v2 = tb + 192;
        const uint32_t co = (uint32_t)col * 128;
        /* K^T of both heads: rows = keys (zero beyond Sk), one 64 x 64 transpose -> row c = (head c / 32, d = c % 32) */
        for (int j = 0; j < 64; j++) tb[j] = j < t->Sk ? vld(t->Ks + (size_t)j * t->kst + co) : zero;
        tt_trans64(tb, tb2);
        for (int c = 0; c < 64; c++) kt2[c] = Q6_V_lo_W(Q6_W_vshuff_VVR(tb[c], tb[c], -2));     /* keys 0..31 doubled */
        /* V rows doubled per lane pair: v2[2j] = head A, v2[2j + 1] = head B */
        for (int j = 0; j < t->Sk; j++) {
            const HVX_Vector r = vld(t->Vs + (size_t)j * t->vs2 + co);
            const HVX_VectorPair p = Q6_W_vshuff_VVR(r, r, -2);
            v2[2 * j] = Q6_V_lo_W(p);
            v2[2 * j + 1] = Q6_V_hi_W(p);
        }
        /* query pair words */
        const int npq = (t->Sq + 1) / 2;
        for (int p = 0; p < npq; p++) {
            const HVX_Vector r0 = vld(t->Qs + (size_t)(2 * p) * t->qst + co);
            const HVX_Vector r1 = 2 * p + 1 < t->Sq ? vld(t->Qs + (size_t)(2 * p + 1) * t->qst + co) : zero;
            const HVX_VectorPair s = Q6_W_vshuff_VVR(r1, r0, -2);
            *(HVX_Vector *)qw[0][p] = Q6_V_lo_W(s);
            *(HVX_Vector *)qw[1][p] = Q6_V_hi_W(s);
        }
        /* two query pairs x two heads per step: four independent accumulator chains (vmpyacc latency), each chain
         * still summed in d / j order */
        for (int p0 = 0; p0 < npq; p0 += 2) {
            const int np = npq - p0 < 2 ? npq - p0 : 2;
            HVX_VectorPair a[2][2], y[2][2];
            for (int u = 0; u < 2; u++) for (int h = 0; h < 2; h++) a[u][h] = Q6_W_vcombine_VV(zero, zero);
            const uint32_t *q00 = qw[0][p0], *q01 = qw[1][p0], *q10 = qw[0][p0 + (np > 1)], *q11 = qw[1][p0 + (np > 1)];
            for (int d = 0; d < 32; d++) {
                a[0][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[0][0], Q6_V_vsplat_R((int32_t)q00[d]), kt2[d]);
                a[0][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[0][1], Q6_V_vsplat_R((int32_t)q01[d]), kt2[32 + d]);
                a[1][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[1][0], Q6_V_vsplat_R((int32_t)q10[d]), kt2[d]);
                a[1][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[1][1], Q6_V_vsplat_R((int32_t)q11[d]), kt2[32 + d]);
            }
            /* the four (query pair, head) softmax chains stage by stage (htp-qnn252-tf: interleaved so their dependent
             * reductions overlap; per chain the same operations in the same order: byte-identical) */
            {
                HVX_Vector S0[4], S1[4], M0[4], M1[4];
                const float *mr0[4] = {NULL, NULL, NULL, NULL}, *mr1[4] = {NULL, NULL, NULL, NULL};
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int u = k >> 1, h = k & 1;
                    S0[k] = Q6_V_lo_W(a[u][h]); S1[k] = Q6_V_hi_W(a[u][h]);
                    tt_rn16(&S0[k], &S1[k]);                                     /* bmm output */
                    S0[k] = Q6_Vsf_vmpy_VsfVsf(S0[k], cv); S1[k] = Q6_Vsf_vmpy_VsfVsf(S1[k], cv);
                    tt_rn16(&S0[k], &S1[k]);                                     /* mul_scalar output */
                }
                if (t->mtab) {
                    for (int u = 0; u < 2; u++) {
                        const int p = p0 + (u < np ? u : 0);
                        mr0[2 * u] = mr0[2 * u + 1] = t->mtab + (size_t)((2 * p) % t->mrows) * 32;
                        mr1[2 * u] = mr1[2 * u + 1] = t->mtab + (size_t)((2 * p + 1) % t->mrows) * 32;
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        S0[k] = Q6_Vsf_vadd_VsfVsf(S0[k], vld(mr0[k]));
                        S1[k] = Q6_Vsf_vadd_VsfVsf(S1[k], vld(mr1[k]));
                        tt_rn16(&S0[k], &S1[k]);                                 /* ewise2 output */
                    }
                }
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    S0[k] = Q6_V_vmux_QVV(kval, S0[k], ninf); S1[k] = Q6_V_vmux_QVV(kval, S1[k], ninf);
                    M0[k] = tt_hmax(S0[k]); M1[k] = tt_hmax(S1[k]);
                }
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    S0[k] = Q6_V_vmux_QVV(kval, vexp(Q6_Vsf_vsub_VsfVsf(S0[k], M0[k])), zero);
                    S1[k] = Q6_V_vmux_QVV(kval, vexp(Q6_Vsf_vsub_VsfVsf(S1[k], M1[k])), zero);
                }
                #pragma unroll
                for (int k = 0; k < 4; k++) { M0[k] = vrecip(tt_hsum(S0[k])); M1[k] = vrecip(tt_hsum(S1[k])); }
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const HVX_Vector e0 = Q6_Vsf_vmpy_VsfVsf(S0[k], M0[k]), e1 = Q6_Vsf_vmpy_VsfVsf(S1[k], M1[k]);
                    *(HVX_Vector *)pw[k] = Q6_Vhf_vcvt_VsfVsf(e0, e1);          /* P rounded; words (P_2p[j], P_2p+1[j]) */
                    y[k >> 1][k & 1] = Q6_W_vcombine_VV(zero, zero);
                }
            }
            for (int j = 0; j < t->Sk; j++) {
                y[0][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(y[0][0], Q6_V_vsplat_R((int32_t)pw[0][j]), v2[2 * j]);
                y[0][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(y[0][1], Q6_V_vsplat_R((int32_t)pw[1][j]), v2[2 * j + 1]);
                y[1][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(y[1][0], Q6_V_vsplat_R((int32_t)pw[2][j]), v2[2 * j]);
                y[1][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(y[1][1], Q6_V_vsplat_R((int32_t)pw[3][j]), v2[2 * j + 1]);
            }
            for (int u = 0; u < np; u++) {               /* rows 2p, 2p + 1: halves 0..31 head A, 32..63 head B */
                const int p = p0 + u;
                vst(t->Ys + (size_t)(2 * p) * t->rb + co, Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(y[u][0]), Q6_V_lo_W(y[u][1]))));
                if (2 * p + 1 < t->Sq)
                    vst(t->Ys + (size_t)(2 * p + 1) * t->rb + co, Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(Q6_V_hi_W(y[u][0]), Q6_V_hi_W(y[u][1]))));
            }
        }
    }
}

/* op: ip[0] heads, ip[1] Sq, ip[2] D, ip[14] Sk, ip[3]/[5]/[7]/[9] row strides of q / k / v / y (elements), ip[4]/[6]/
 * [8]/[10] head strides; fp[3] the mul_scalar constant (fp32); ip[19] = 1: constant mask at arena offset ip[17],
 * [mrows = ip[18]][Sk] binary16, row q % mrows for query q */
static int mbh_attn_tiny2(const mbh_op *op, uint8_t *base);
int mbh_attn_tiny(const mbh_op *op, uint8_t *base)
{
    { extern int g_stu_flags; if (g_stu_flags & 0x10) return mbh_attn_tiny2(op, base); }   /* r4-stu variant (byte-identical) */
    const int BH = op->ip[0], Sq = op->ip[1], D = op->ip[2], Sk = op->ip[14] ? op->ip[14] : op->ip[1];
    const int qrs = op->ip[3], krs = op->ip[5], vrs = op->ip[7], yrs = op->ip[9];
    const int mask = op->ip[19], mrows = op->ip[18];
    if (D != 32 || (BH & 1) || BH > 64 || Sq < 1 || Sq > 32 || Sk < 1 || Sk > 32 || op->ip[4] != D || op->ip[6] != D || op->ip[8] != D ||
        op->ip[10] != D || !qrs || !krs || !vrs || !yrs || (mask && (mrows < 1 || mrows > 32)))
        return AEE_EUNSUPPORTED;
    const int ncol = BH / 2;
    const uint32_t W = (uint32_t)BH * D * 2, rb = al(W, 128);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *Qs = V + off; off = al(off + 32 * rb, 2048);
    uint8_t *Ks = V + off; off = al(off + 32 * rb, 2048);
    uint8_t *Vs = V + off; off = al(off + 32 * rb, 2048);
    uint8_t *Ys = mbh_handoff(32 * rb);                              /* output left in flight when there is a handoff */
    const int hoy = Ys != NULL;
    if (!Ys) { Ys = V + off; off = al(off + 32 * rb, 2048); }
    uint8_t *Ms = V + off; off = al(off + 32 * 128, 2048);           /* mask rows, row stride 128 bytes */
    float *mtab = (float *)(V + off); off = al(off + 32 * 128, 2048);
    uint8_t *scr = V + off; off = al(off + (uint32_t)ncol * 256 * 128, 2048);
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    const uint16_t *q = (const uint16_t *)(base + op->in0), *k = (const uint16_t *)(base + op->in1),
                   *v = (const uint16_t *)(base + op->in2);
    uint16_t *y = (uint16_t *)(base + op->out0);
    /* q / k / v forwarded from the producers' VTCM handoff slots when they hold exactly these rows (else staged) */
    uint32_t qst = rb, kst = rb, vs2 = rb, fs;
    const uint8_t *fq = (uint32_t)qrs * 2 == W ? mbh_fwd_get(q, W, (uint32_t)Sq, &fs) : NULL;
    if (fq && !(fs & 127)) { Qs = (uint8_t *)fq; qst = fs; } else mbh_dma_2d(Qs, q, W, (uint32_t)Sq, rb, (uint32_t)qrs * 2);
    const uint8_t *fk = (uint32_t)krs * 2 == W ? mbh_fwd_get(k, W, (uint32_t)Sk, &fs) : NULL;
    if (fk && !(fs & 127)) { Ks = (uint8_t *)fk; kst = fs; } else mbh_dma_2d(Ks, k, W, (uint32_t)Sk, rb, (uint32_t)krs * 2);
    const uint8_t *fv = (uint32_t)vrs * 2 == W ? mbh_fwd_get(v, W, (uint32_t)Sk, &fs) : NULL;
    if (fv && !(fs & 127)) { Vs = (uint8_t *)fv; vs2 = fs; } else mbh_dma_2d(Vs, v, W, (uint32_t)Sk, rb, (uint32_t)vrs * 2);
    if (mask) mbh_dma_2d(Ms, base + op->ip[17], (uint32_t)Sk * 2, (uint32_t)mrows, 128, (uint32_t)Sk * 2);
    mbh_dma_drain();
    mbh_tr(1);
    if (mask)                                                         /* binary16 rows -> fp32 lanes in key order */
        for (int r = 0; r < mrows; r++) {
            const HVX_VectorPair wv = Q6_Wsf_vcvt_Vhf(vld(Ms + (size_t)r * 128));
            vst(mtab + (size_t)r * 32, Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(wv), Q6_V_lo_W(wv), -4)));
        }
    tt_ctx c = {Qs, Ks, Vs, Ys, qst, kst, vs2, scr, mask ? mtab : NULL, rb, Sq, Sk, mrows, ncol, op->fp[3] != 0.0f ? op->fp[3] : 1.0f};
    atomic_store(&c.next, 0);
    mbh_tr(2);
    mbh_parallel(tt_task, &c, mbh_nworkers());
    mbh_tr(3);
    const int ly = mbh_dma_2d(y, Ys, W, (uint32_t)Sq, (uint32_t)yrs * 2, rb);
    if (!hoy) mbh_dma_wait(ly);
    else {
        mbh_handoff_done(Ys, ly);
        if ((uint32_t)yrs * 2 == W) mbh_fwd_put(y, W, (uint32_t)Sq, Ys, rb);
    }
    mbh_tr(5);
    return 0;
}

/* ---- r4-stu variant (g_stu_flags bit 4, HTP_STU=0x10): same arithmetic, less work ----
 * - K^T: the K rows are doubled before the 64 x 64 transpose (row 2j = row 2j + 1 = key j), so the transposed rows are
 *   the keys-doubled rows directly (no second shuffle pass).
 * - Sk <= 16: two rows per fp32 vector. QK runs four queries per vmpyacc (X = query pair words of two query pairs in
 *   the two vector halves, Y = keys 0..15 doubled in both halves); lo = rows (4u | 4u + 2), hi = (4u + 1 | 4u + 3).
 *   The softmax runs on half as many vectors: max and sum by a butterfly (vdelta, lane XOR 8, 4, 2, 1) inside each
 *   16-lane half. With keys 16..31 zero, the 32-lane rotate-and-add tree of tt_hsum gives at lane j exactly this
 *   butterfly's lane j (its first round adds +0, and every later partial sum is periodic with the rotation distance),
 *   so P is the same in every bit; the P pair words of both query pairs come from one convert.
 * - The mask rows are read straight from the arena (cached loads) instead of a UDMA + drain; q / k / v that are not
 *   forwarded are staged and only those transfers are waited for. */
static inline HVX_Vector tt_xor(HVX_Vector x, int bytes) { return Q6_V_vdelta_VV(x, Q6_Vb_vsplat_R(bytes)); }
static inline HVX_Vector tt_hmax16(HVX_Vector x)               /* max of each 16-lane half, in all its lanes */
{
    for (int s = 32; s >= 4; s >>= 1) x = Q6_Vsf_vmax_VsfVsf(x, tt_xor(x, s));
    return x;
}
static inline HVX_Vector tt_hsum16(HVX_Vector x)               /* lane j: tt_hsum's lane j with keys 16..31 zero */
{
    for (int s = 32; s >= 4; s >>= 1) x = Q6_Vsf_vadd_VsfVsf(x, tt_xor(x, s));
    return x;
}
static inline void tt_kt2(const tt_ctx *t, HVX_Vector *tb, HVX_Vector *tb2, uint32_t co, int rep16)
{
    /* 32 key rows (rep16: rows 16..31 repeat keys 0..15) -> five perfect-shuffle rounds leave vector v = (T_2v | T_2v+1),
     * T_c = the 32 keys of column c in key order; a self-shuffle doubles each key: tb[c] = keys of column c doubled
     * (the rows of a 64 x 64 transpose of the doubled rows, in half the work) */
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector *in = tb + 64, *alt = tb + 128;                 /* tb2 region (64 + 64 vectors) as ping-pong buffers */
    (void)tb2;
    for (int r = 0; r < 32; r++) {
        const int j = rep16 ? r & 15 : r;
        in[r] = j < t->Sk ? vld(t->Ks + (size_t)j * t->kst + co) : zero;
    }
    HVX_Vector *s = in, *d = alt;
    for (int round = 0; round < 5; round++) {
        for (int i = 0; i < 16; i++) {
            const HVX_VectorPair p = Q6_W_vshuff_VVR(s[i + 16], s[i], -2);
            d[2 * i] = Q6_V_lo_W(p);
            d[2 * i + 1] = Q6_V_hi_W(p);
        }
        HVX_Vector *x = s; s = d; d = x;
    }
    for (int v = 0; v < 32; v++) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(s[v], s[v], -2);
        tb[2 * v] = Q6_V_lo_W(p);
        tb[2 * v + 1] = Q6_V_hi_W(p);
    }
}
/* vdelta broadcast controls (byte k of control w): full = word w to all 32 words ((k ^ 4w) & 0x7c), half = word w of
 * each 64-byte half to that half ((k ^ 4w) & 0x3c); the butterfly network then reads source byte (k & 3) | 4w (resp.
 * (k & 0x43) | 4w): one vdelta instead of a scalar load + vsplat (+ vmux) */
static inline void tt_ctrls(HVX_Vector *fctrl, HVX_Vector *hctrl)
{
    uint8_t idx[128] __attribute__((aligned(128)));
    for (int k = 0; k < 128; k++) idx[k] = (uint8_t)k;
    const HVX_Vector iv = vld(idx);
    for (int w = 0; w < 32; w++) fctrl[w] = Q6_V_vand_VV(Q6_V_vxor_VV(iv, Q6_Vb_vsplat_R(4 * w)), Q6_Vb_vsplat_R(0x7c));
    if (hctrl)
        for (int w = 0; w < 16; w++) hctrl[w] = Q6_V_vand_VV(Q6_V_vxor_VV(iv, Q6_Vb_vsplat_R(4 * w)), Q6_Vb_vsplat_R(0x3c));
}
static void tt_task2(void *vc, int w, int nw)                  /* tt_task with the doubled-row transpose (Sk 17..32) */
{
    (void)w; (void)nw;
    tt_ctx *t = vc;
    const HVX_Vector ninf = Q6_V_vsplat_R(0xff800000), zero = Q6_V_vzero(), cv = fsplat(t->c);
    const HVX_VectorPred kval = Q6_Q_vsetq_R(t->Sk * 4);
    for (;;) {
        const int col = atomic_fetch_add(&t->next, 1);
        if (col >= t->ncol) break;
        HVX_Vector *tb = (HVX_Vector *)(t->scr + (size_t)col * 256 * 128), *tb2 = tb + 64, *v2 = tb + 192;
        const uint32_t co = (uint32_t)col * 128;
        tt_kt2(t, tb, tb2, co, 0);
        const HVX_Vector *kt2 = tb;
        HVX_Vector *qwv = tb + 64, *fctrl = tb + 96;             /* [head][pair] query pair words; broadcast controls */
        tt_ctrls(fctrl, NULL);
        for (int j = 0; j < t->Sk; j++) {
            const HVX_Vector r = vld(t->Vs + (size_t)j * t->vs2 + co);
            const HVX_VectorPair p = Q6_W_vshuff_VVR(r, r, -2);
            v2[2 * j] = Q6_V_lo_W(p);
            v2[2 * j + 1] = Q6_V_hi_W(p);
        }
        const int npq = (t->Sq + 1) / 2;
        for (int p = 0; p < npq; p++) {
            const HVX_Vector r0 = vld(t->Qs + (size_t)(2 * p) * t->qst + co);
            const HVX_Vector r1 = 2 * p + 1 < t->Sq ? vld(t->Qs + (size_t)(2 * p + 1) * t->qst + co) : zero;
            const HVX_VectorPair s = Q6_W_vshuff_VVR(r1, r0, -2);
            qwv[p] = Q6_V_lo_W(s);
            qwv[16 + p] = Q6_V_hi_W(s);
        }
        for (int p0 = 0; p0 < npq; p0 += 2) {
            const int np = npq - p0 < 2 ? npq - p0 : 2;
            HVX_VectorPair a[2][2], y[2][2];
            for (int u = 0; u < 2; u++) for (int h = 0; h < 2; h++) a[u][h] = Q6_W_vcombine_VV(zero, zero);
            const HVX_Vector q00 = qwv[p0], q01 = qwv[16 + p0], q10 = qwv[p0 + (np > 1)], q11 = qwv[16 + p0 + (np > 1)];
            for (int d = 0; d < 32; d++) {
                const HVX_Vector cd = fctrl[d];
                a[0][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[0][0], Q6_V_vdelta_VV(q00, cd), kt2[d]);
                a[0][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[0][1], Q6_V_vdelta_VV(q01, cd), kt2[32 + d]);
                a[1][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[1][0], Q6_V_vdelta_VV(q10, cd), kt2[d]);
                a[1][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[1][1], Q6_V_vdelta_VV(q11, cd), kt2[32 + d]);
            }
            {
                HVX_Vector S0[4], S1[4], M0[4], M1[4];
                HVX_Vector pwv[4];
                const float *mr0[4] = {NULL, NULL, NULL, NULL}, *mr1[4] = {NULL, NULL, NULL, NULL};
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int u = k >> 1, h = k & 1;
                    S0[k] = Q6_V_lo_W(a[u][h]); S1[k] = Q6_V_hi_W(a[u][h]);
                    tt_rn16(&S0[k], &S1[k]);
                    S0[k] = Q6_Vsf_vmpy_VsfVsf(S0[k], cv); S1[k] = Q6_Vsf_vmpy_VsfVsf(S1[k], cv);
                    tt_rn16(&S0[k], &S1[k]);
                }
                if (t->mtab) {
                    for (int u = 0; u < 2; u++) {
                        const int p = p0 + (u < np ? u : 0);
                        mr0[2 * u] = mr0[2 * u + 1] = t->mtab + (size_t)((2 * p) % t->mrows) * 32;
                        mr1[2 * u] = mr1[2 * u + 1] = t->mtab + (size_t)((2 * p + 1) % t->mrows) * 32;
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        S0[k] = Q6_Vsf_vadd_VsfVsf(S0[k], vld(mr0[k]));
                        S1[k] = Q6_Vsf_vadd_VsfVsf(S1[k], vld(mr1[k]));
                        tt_rn16(&S0[k], &S1[k]);
                    }
                }
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    S0[k] = Q6_V_vmux_QVV(kval, S0[k], ninf); S1[k] = Q6_V_vmux_QVV(kval, S1[k], ninf);
                    M0[k] = tt_hmax(S0[k]); M1[k] = tt_hmax(S1[k]);
                }
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    S0[k] = Q6_V_vmux_QVV(kval, vexp(Q6_Vsf_vsub_VsfVsf(S0[k], M0[k])), zero);
                    S1[k] = Q6_V_vmux_QVV(kval, vexp(Q6_Vsf_vsub_VsfVsf(S1[k], M1[k])), zero);
                }
                #pragma unroll
                for (int k = 0; k < 4; k++) { M0[k] = vrecip(tt_hsum(S0[k])); M1[k] = vrecip(tt_hsum(S1[k])); }
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const HVX_Vector e0 = Q6_Vsf_vmpy_VsfVsf(S0[k], M0[k]), e1 = Q6_Vsf_vmpy_VsfVsf(S1[k], M1[k]);
                    pwv[k] = Q6_Vhf_vcvt_VsfVsf(e0, e1);
                    y[k >> 1][k & 1] = Q6_W_vcombine_VV(zero, zero);
                }
            for (int j = 0; j < t->Sk; j++) {
                const HVX_Vector cj = fctrl[j];
                y[0][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(y[0][0], Q6_V_vdelta_VV(pwv[0], cj), v2[2 * j]);
                y[0][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(y[0][1], Q6_V_vdelta_VV(pwv[1], cj), v2[2 * j + 1]);
                y[1][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(y[1][0], Q6_V_vdelta_VV(pwv[2], cj), v2[2 * j]);
                y[1][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(y[1][1], Q6_V_vdelta_VV(pwv[3], cj), v2[2 * j + 1]);
            }
            }
            for (int u = 0; u < np; u++) {
                const int p = p0 + u;
                vst(t->Ys + (size_t)(2 * p) * t->rb + co, Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(y[u][0]), Q6_V_lo_W(y[u][1]))));
                if (2 * p + 1 < t->Sq)
                    vst(t->Ys + (size_t)(2 * p + 1) * t->rb + co, Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(Q6_V_hi_W(y[u][0]), Q6_V_hi_W(y[u][1]))));
            }
        }
    }
}
/* Sk <= 16, Sq <= 32: four queries per accumulator (quad u = query pairs 2u, 2u + 1), two rows per softmax vector */
static void tt_task16(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    tt_ctx *t = vc;
    const HVX_Vector ninf = Q6_V_vsplat_R(0xff800000), zero = Q6_V_vzero(), cv = fsplat(t->c);
    const HVX_VectorPred lo64 = Q6_Q_vsetq_R(64);
    /* valid lanes: (lane % 16) < Sk */
    const HVX_VectorPred kval = Q6_Q_or_QQ(Q6_Q_vsetq_R(t->Sk * 4), Q6_Q_and_QQn(Q6_Q_vsetq2_R(64 + t->Sk * 4), lo64));
    const int npq = (t->Sq + 1) / 2, nquad = (npq + 1) / 2;
    for (;;) {
        const int col = atomic_fetch_add(&t->next, 1);
        if (col >= t->ncol) break;
        HVX_Vector *tb = (HVX_Vector *)(t->scr + (size_t)col * 256 * 128), *tb2 = tb + 64, *v2 = tb + 192;
        const uint32_t co = (uint32_t)col * 128;
        tt_kt2(t, tb, tb2, co, 1);                                 /* row c: keys 0..15 doubled, twice */
        const HVX_Vector *kt2 = tb;
        HVX_Vector *qwv = tb + 64, *fctrl = tb + 96, *hctrl = tb + 128;   /* [head][pair] query pair words; controls */
        tt_ctrls(fctrl, hctrl);
        for (int j = 0; j < t->Sk; j++) {
            const HVX_Vector r = vld(t->Vs + (size_t)j * t->vs2 + co);
            const HVX_VectorPair p = Q6_W_vshuff_VVR(r, r, -2);
            v2[2 * j] = Q6_V_lo_W(p);
            v2[2 * j + 1] = Q6_V_hi_W(p);
        }
        for (int p = 0; p < 2 * nquad; p++) {
            const HVX_Vector r0 = 2 * p < t->Sq ? vld(t->Qs + (size_t)(2 * p) * t->qst + co) : zero;
            const HVX_Vector r1 = 2 * p + 1 < t->Sq ? vld(t->Qs + (size_t)(2 * p + 1) * t->qst + co) : zero;
            const HVX_VectorPair s = Q6_W_vshuff_VVR(r1, r0, -2);
            qwv[p] = Q6_V_lo_W(s);
            qwv[16 + p] = Q6_V_hi_W(s);
        }
        for (int u0 = 0; u0 < nquad; u0 += 2) {
            const int nu = nquad - u0 < 2 ? nquad - u0 : 2;
            HVX_VectorPair a[2][2], y[2][2][2];
            for (int u = 0; u < 2; u++) for (int h = 0; h < 2; h++) a[u][h] = Q6_W_vcombine_VV(zero, zero);
            const int ua = u0, ub = u0 + (nu > 1);
            /* Z: pair 2u words in the low half, pair 2u + 1 words in the high half (d 0..15; the 'h' copies d 16..31) */
            HVX_Vector Z[4][2];
            {
                const HVX_Vector *qs[4][2] = {{&qwv[2 * ua], &qwv[2 * ua + 1]}, {&qwv[16 + 2 * ua], &qwv[16 + 2 * ua + 1]},
                                              {&qwv[2 * ub], &qwv[2 * ub + 1]}, {&qwv[16 + 2 * ub], &qwv[16 + 2 * ub + 1]}};
                for (int k = 0; k < 4; k++) {
                    const HVX_Vector p0v = *qs[k][0], p1v = *qs[k][1];
                    Z[k][0] = Q6_V_vmux_QVV(lo64, p0v, Q6_V_vror_VR(p1v, 64));
                    Z[k][1] = Q6_V_vmux_QVV(lo64, Q6_V_vror_VR(p0v, 64), p1v);
                }
            }
            for (int d = 0; d < 32; d++) {
                const HVX_Vector cd = hctrl[d & 15];
                const int zh = d >> 4;
                a[0][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[0][0], Q6_V_vdelta_VV(Z[0][zh], cd), kt2[d]);
                a[0][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[0][1], Q6_V_vdelta_VV(Z[1][zh], cd), kt2[32 + d]);
                a[1][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[1][0], Q6_V_vdelta_VV(Z[2][zh], cd), kt2[d]);
                a[1][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[1][1], Q6_V_vdelta_VV(Z[3][zh], cd), kt2[32 + d]);
            }
            HVX_Vector pwv[4];                                     /* k = (quad slot u, head h) = 2u + h */
            {
                /* chain k = (quad slot u, head h): L = rows (4u | 4u + 2), H = rows (4u + 1 | 4u + 3) */
                HVX_Vector L[4], H[4], ML[4], MH[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    L[k] = Q6_V_lo_W(a[k >> 1][k & 1]); H[k] = Q6_V_hi_W(a[k >> 1][k & 1]);
                    tt_rn16(&L[k], &H[k]);
                    L[k] = Q6_Vsf_vmpy_VsfVsf(L[k], cv); H[k] = Q6_Vsf_vmpy_VsfVsf(H[k], cv);
                    tt_rn16(&L[k], &H[k]);
                }
                if (t->mtab) {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const int u = (k >> 1) ? ub : ua, q0 = 4 * u;
                        const HVX_Vector mL = Q6_V_vmux_QVV(lo64, vld(t->mtab + (size_t)(q0 % t->mrows) * 32),
                                                            Q6_V_vror_VR(vld(t->mtab + (size_t)((q0 + 2) % t->mrows) * 32), 64));
                        const HVX_Vector mH = Q6_V_vmux_QVV(lo64, vld(t->mtab + (size_t)((q0 + 1) % t->mrows) * 32),
                                                            Q6_V_vror_VR(vld(t->mtab + (size_t)((q0 + 3) % t->mrows) * 32), 64));
                        L[k] = Q6_Vsf_vadd_VsfVsf(L[k], mL);
                        H[k] = Q6_Vsf_vadd_VsfVsf(H[k], mH);
                        tt_rn16(&L[k], &H[k]);
                    }
                }
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    L[k] = Q6_V_vmux_QVV(kval, L[k], ninf); H[k] = Q6_V_vmux_QVV(kval, H[k], ninf);
                    ML[k] = tt_hmax16(L[k]); MH[k] = tt_hmax16(H[k]);
                }
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    L[k] = Q6_V_vmux_QVV(kval, vexp(Q6_Vsf_vsub_VsfVsf(L[k], ML[k])), zero);
                    H[k] = Q6_V_vmux_QVV(kval, vexp(Q6_Vsf_vsub_VsfVsf(H[k], MH[k])), zero);
                }
                #pragma unroll
                for (int k = 0; k < 4; k++) { ML[k] = vrecip(tt_hsum16(L[k])); MH[k] = vrecip(tt_hsum16(H[k])); }
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const HVX_Vector e0 = Q6_Vsf_vmpy_VsfVsf(L[k], ML[k]), e1 = Q6_Vsf_vmpy_VsfVsf(H[k], MH[k]);
                    pwv[k] = Q6_Vhf_vcvt_VsfVsf(e0, e1);   /* word j: (P_4u[j], P_4u+1[j]); 16 + j: rows 4u + 2, 4u + 3 */
                }
                for (int u = 0; u < 2; u++) for (int v = 0; v < 2; v++) for (int h = 0; h < 2; h++) y[u][v][h] = Q6_W_vcombine_VV(zero, zero);
            }
            /* P v per query pair (slot u, half v = query pair 2(u0 + u) + v), heads h: the chains of tt_task */
            for (int j = 0; j < t->Sk; j++) {
                #pragma unroll
                for (int u = 0; u < 2; u++)
                    #pragma unroll
                    for (int v = 0; v < 2; v++) {
                        const HVX_Vector c = fctrl[16 * v + j];
                        y[u][v][0] = Q6_Wsf_vmpyacc_WsfVhfVhf(y[u][v][0], Q6_V_vdelta_VV(pwv[2 * u], c), v2[2 * j]);
                        y[u][v][1] = Q6_Wsf_vmpyacc_WsfVhfVhf(y[u][v][1], Q6_V_vdelta_VV(pwv[2 * u + 1], c), v2[2 * j + 1]);
                    }
            }
            for (int u = 0; u < nu; u++)
                for (int v = 0; v < 2; v++) {
                    const int p = 2 * (u0 + u) + v;
                    if (2 * p >= t->Sq) continue;
                    vst(t->Ys + (size_t)(2 * p) * t->rb + co, Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(y[u][v][0]), Q6_V_lo_W(y[u][v][1]))));
                    if (2 * p + 1 < t->Sq)
                        vst(t->Ys + (size_t)(2 * p + 1) * t->rb + co, Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(Q6_V_hi_W(y[u][v][0]), Q6_V_hi_W(y[u][v][1]))));
                }
        }
    }
}
static int tt_inarena(const uint8_t *base, const uint8_t *p, uint32_t n)
{
    for (int i = 0; i < MBH_NSLOT; i++)
        if (g_slot_va[i] == base) return p >= base && p + n <= base + g_slot_size[i];
    return 0;
}
static int mbh_attn_tiny2(const mbh_op *op, uint8_t *base)
{
    const int BH = op->ip[0], Sq = op->ip[1], D = op->ip[2], Sk = op->ip[14] ? op->ip[14] : op->ip[1];
    const int qrs = op->ip[3], krs = op->ip[5], vrs = op->ip[7], yrs = op->ip[9];
    const int mask = op->ip[19], mrows = op->ip[18];
    if (D != 32 || (BH & 1) || BH > 64 || Sq < 1 || Sq > 32 || Sk < 1 || Sk > 32 || op->ip[4] != D || op->ip[6] != D || op->ip[8] != D ||
        op->ip[10] != D || !qrs || !krs || !vrs || !yrs || (mask && (mrows < 1 || mrows > 32)))
        return AEE_EUNSUPPORTED;
    const int ncol = BH / 2;
    const uint32_t W = (uint32_t)BH * D * 2, rb = al(W, 128);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint8_t *Qs = V + off; off = al(off + 32 * rb, 2048);
    uint8_t *Ks = V + off; off = al(off + 32 * rb, 2048);
    uint8_t *Vs = V + off; off = al(off + 32 * rb, 2048);
    uint8_t *Ys = mbh_handoff(32 * rb);
    const int hoy = Ys != NULL;
    if (!Ys) { Ys = V + off; off = al(off + 32 * rb, 2048); }
    uint8_t *Ms = V + off; off = al(off + 32 * 128, 2048);
    float *mtab = (float *)(V + off); off = al(off + 32 * 128, 2048);
    uint8_t *scr = V + off; off = al(off + (uint32_t)ncol * 256 * 128, 2048);
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    const uint16_t *q = (const uint16_t *)(base + op->in0), *k = (const uint16_t *)(base + op->in1),
                   *v = (const uint16_t *)(base + op->in2);
    uint16_t *y = (uint16_t *)(base + op->out0);
    uint32_t qst = rb, kst = rb, vs2 = rb, fs;
    int last = -1;
    const uint8_t *fq = (uint32_t)qrs * 2 == W ? mbh_fwd_get(q, W, (uint32_t)Sq, &fs) : NULL;
    if (fq && !(fs & 127)) { Qs = (uint8_t *)fq; qst = fs; } else last = mbh_dma_2d(Qs, q, W, (uint32_t)Sq, rb, (uint32_t)qrs * 2);
    const uint8_t *fk = (uint32_t)krs * 2 == W ? mbh_fwd_get(k, W, (uint32_t)Sk, &fs) : NULL;
    if (fk && !(fs & 127)) { Ks = (uint8_t *)fk; kst = fs; } else last = mbh_dma_2d(Ks, k, W, (uint32_t)Sk, rb, (uint32_t)krs * 2);
    const uint8_t *fv = (uint32_t)vrs * 2 == W ? mbh_fwd_get(v, W, (uint32_t)Sk, &fs) : NULL;
    if (fv && !(fs & 127)) { Vs = (uint8_t *)fv; vs2 = fs; } else last = mbh_dma_2d(Vs, v, W, (uint32_t)Sk, rb, (uint32_t)vrs * 2);
    const uint8_t *mdd = base + op->ip[17];
    const uint32_t mrb = (uint32_t)Sk * 2;
    const int mdirect = mask && tt_inarena(base, mdd, mrb * (uint32_t)(mrows - 1) + 128);
    if (mask && !mdirect) last = mbh_dma_2d(Ms, mdd, mrb, (uint32_t)mrows, 128, mrb);
    mbh_dma_wait(last);                                        /* this op's own transfers (in-order chain) */
    mbh_tr(1);
    if (mask)                                                  /* binary16 rows -> fp32 lanes in key order (lanes >= Sk: don't care) */
        for (int r = 0; r < mrows; r++) {
            const HVX_Vector mv = mdirect ? *(const HVX_UVector *)(mdd + (size_t)r * mrb) : vld(Ms + (size_t)r * 128);
            const HVX_VectorPair wv = Q6_Wsf_vcvt_Vhf(mv);
            vst(mtab + (size_t)r * 32, Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(wv), Q6_V_lo_W(wv), -4)));
        }
    tt_ctx c = {Qs, Ks, Vs, Ys, qst, kst, vs2, scr, mask ? mtab : NULL, rb, Sq, Sk, mrows, ncol, op->fp[3] != 0.0f ? op->fp[3] : 1.0f};
    atomic_store(&c.next, 0);
    mbh_tr(2);
    mbh_parallel(Sk <= 16 ? tt_task16 : tt_task2, &c, mbh_nworkers());
    mbh_tr(3);
    const int ly = mbh_dma_2d(y, Ys, W, (uint32_t)Sq, (uint32_t)yrs * 2, rb);
    if (!hoy) mbh_dma_wait(ly);
    else {
        mbh_handoff_done(Ys, ly);
        if ((uint32_t)yrs * 2 == W) mbh_fwd_put(y, W, (uint32_t)Sq, Ys, rb);
    }
    mbh_tr(5);
    return 0;
}
