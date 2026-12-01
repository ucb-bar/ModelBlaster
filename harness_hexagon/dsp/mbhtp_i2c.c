/* im2col fused into the int8 linear (MBH_F_I2C): the float rows of a row block (output pixels rb .. rb + rows) are built
 * in VTCM from the im2col's input tensor; the im2col matrix never goes to DDR.
 *
 * Columns are in (kh, kw, ic) order for both layouts. For an NCHW source the host packs the weights and col_inv with
 * the same column permutation (htp_kern_linear_perm): the quantized values of a row are a permutation of the
 * reference's (quantize_rows_s8 is per element plus a max over the row) and the int32 dot products do not depend on
 * the order of their terms, so the linear's outputs stay byte-identical.
 *
 * Steps per block: the input rows ih the block needs are staged as an NHWC slab [nih][RS bytes][Cs] with zero margins
 * (NHWC source: one UDMA descriptor per input row; NCHW source: one 2D UDMA of [IC][nih*IW] then 64 x 64 HVX
 * transposes), then every row is assembled by HVX copies of IC channels per (kh, kw) (vector copies in increasing
 * column order; the overrun of the last copy lands in the row's slack). Out-of-range input rows read a zero row. */
#include <stdlib.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
extern uint64_t g_lstat[24];

static inline uint32_t al(uint32_t x, uint32_t a) { return (x + a - 1) & ~(a - 1); }
static inline HVX_Vector vld(const void *p) { return *(const HVX_Vector *)p; }
static inline void vst(void *p, HVX_Vector v) { *(HVX_Vector *)p = v; }
/* store bytes [0, len) of v at p (any alignment, 1 <= len <= 128), nothing else: two predicated aligned stores */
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
/* copy n bytes (any alignment) */
static inline __attribute__((always_inline)) void cp_bytes(uint8_t *__restrict d, const uint8_t *__restrict s, int n)
{
    if ((((uintptr_t)d | (uintptr_t)s | (uint32_t)n) & 127) == 0) {
        for (int i = 0; i < n; i += 128) *(HVX_Vector *)(d + i) = *(const HVX_Vector *)(s + i);
        return;
    }
    int i = 0;
    for (; i + 128 <= n; i += 128) st_bytes(d + i, *(const HVX_UVector *)(s + i), 128);
    if (i < n) st_bytes(d + i, *(const HVX_UVector *)(s + i), n - i);
}

typedef struct { int IC, IH, IW, OH, OW, KH, KW, SH, SW, PH, PW, DH, DW, nhwc; } i2cp;
static inline i2cp getp(const mbh_op *op)
{
    const int32_t *p = op->ip;
    i2cp q = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13]};
    return q;
}
/* slab pixel stride Cs (channels): IC when IC % 64 == 0 or the source is NHWC, else the next power of two (<= 64) or
 * the next multiple of 64; rows: left margin ML bytes (>= PW pixels, 128-aligned), IWp = IW rounded to 64 pixels,
 * right margin >= PW pixels, + 256 bytes of over-read slack */
static inline int cs_of(const i2cp *p)
{
    if (p->nhwc || p->IC % 64 == 0) return p->IC;
    if (p->IC > 64) return (p->IC + 63) & ~63;
    int c = 1;
    while (c < p->IC) c <<= 1;
    return c;
}
static inline int iwp_of(const i2cp *p) { return (p->IW + 63) & ~63; }
static inline uint32_t ml_of(const i2cp *p) { return al((uint32_t)p->PW * cs_of(p) * 2, 128); }
static inline uint32_t rs_of(const i2cp *p)
{
    return al(ml_of(p) + (uint32_t)(iwp_of(p) + p->PW) * cs_of(p) * 2 + 256, 128);
}
static inline int nih_max(const i2cp *p, int MB) { return ((MB + p->OW - 1) / p->OW + 1) * p->SH + (p->KH - 1) * p->DH + 1; }

/* VTCM bytes needed for row blocks of MB rows */
uint32_t mbh_i2c_scratch(const mbh_op *op, int MB)
{
    const i2cp p = getp(op);
    const int nih = nih_max(&p, MB);
    uint32_t b = rs_of(&p) + 256;                                              /* zero row */
    b += al((uint32_t)nih * rs_of(&p) + 256, 2048);                           /* slab */
    if (!p.nhwc) {
        b += al((uint32_t)((p.IC + 63) & ~63) * nih * iwp_of(&p) * 2, 2048);  /* [IC64][nih][IWp] staging */
        b += 128u * 128 * MBH_MAXW;                                           /* transpose buffers */
    }
    return b + 4096;
}

/* R x 64 binary16 block (R = 2^m vectors, row = 64 pixels) -> 64 pixels x R channels, dense: m perfect-shuffle rounds
 * (each rotates the element address left by one bit), ping-pong between a and b; returns the buffer holding the result */
static inline HVX_Vector *vtransR(HVX_Vector *a, HVX_Vector *b, int R)
{
    const int h = R >> 1;
    for (int r = 1; r < R; r <<= 1) {
        for (int i = 0; i < h; i++) {
            HVX_VectorPair q = Q6_W_vshuff_VVR(a[i + h], a[i], -2);
            b[2 * i] = Q6_V_lo_W(q);
            b[2 * i + 1] = Q6_V_hi_W(q);
        }
        HVX_Vector *t = a; a = b; b = t;
    }
    return a;
}

typedef struct {
    const uint16_t *stage;                 /* [IC64][nih][IWp] */
    uint8_t *slab;
    HVX_Vector *tb;
    int nih, IWp, IW, Cs, ncg, R;
    uint32_t ML, RS;
    atomic_int next;
} tr_ctx;

static void tr_task(void *vc, int w, int nw)
{
    (void)nw;
    tr_ctx *c = vc;
    HVX_Vector *a0 = c->tb + (size_t)w * 128, *b0 = a0 + 64;
    const int npb = c->IWp / 64, R = c->R, nb = c->nih * npb * c->ncg, IW = c->IW, Cs = c->Cs, nih = c->nih, IWp = c->IWp;
    const uint32_t ML = c->ML, RS = c->RS;
    for (;;) {
        const int t = atomic_fetch_add(&c->next, 1);
        if (t >= nb) break;
        const int cg = t % c->ncg, rp = t / c->ncg, r = rp / npb, pb = rp % npb;
        const uint16_t *s = c->stage + ((size_t)cg * 64 * nih + r) * IWp + (size_t)pb * 64;
        for (int i = 0; i < R; i++) a0[i] = vld(s + (size_t)i * nih * IWp);
        HVX_Vector *o = vtransR(a0, b0, R);
        uint8_t *rowp = c->slab + (size_t)r * RS + ML;
        if (Cs <= 64) {                    /* R == Cs: the R vectors are 64 consecutive pixels, dense */
            HVX_Vector *d = (HVX_Vector *)(rowp + (size_t)pb * 64 * Cs * 2);
            for (int i = 0; i < R; i++) d[i] = o[i];
        } else {                           /* R == 64: vector j = pixel pb*64 + j, channels cg*64 .. */
            const int n = IW - pb * 64 < 64 ? IW - pb * 64 : 64;
            uint8_t *d = rowp + (size_t)pb * 64 * Cs * 2 + cg * 128;
            for (int j = 0; j < n; j++, d += Cs * 2) *(HVX_Vector *)d = o[j];
        }
    }
}

typedef struct {
    const uint8_t *slab, *zrow;
    uint8_t *xst;
    uint32_t xstr;
    i2cp p;
    int Cs, ih0, nih, rb, rows;
    uint32_t ML, RS;
    atomic_int next;
} row_ctx;

/* Work unit = a run of up to 64 output pixels inside one output row. For each chunk (kh, or (kh, kw) when DW != 1) and
 * each 128-byte piece of it, the destination offset inside the 128-byte vector is the same for every pixel (xstr is a
 * multiple of 128), so the rotation and the store predicates are hoisted and the per-pixel loop is an unaligned load,
 * a rotate and one or two predicated stores (aligned plain store when the piece is aligned and whole). Chunks write
 * disjoint bytes; the bytes after K are never written (the quantize masks them). */
static void row_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    row_ctx *c = vc;
    const i2cp P = c->p;
    const int pxb = c->Cs * 2, cb = P.IC * 2, OW = P.OW, KH = P.KH, KW = P.KW, SH = P.SH, SW = P.SW, PH = P.PH, PW = P.PW,
              DH = P.DH, DW = P.DW, IH = P.IH, rb = c->rb, rows = c->rows, ih0 = c->ih0;
    const uint32_t xstr = c->xstr, RS = c->RS;
    uint8_t *const xst = c->xst;
    const uint8_t *const zr = c->zrow + c->ML, *const slab = c->slab + c->ML;
    const int merge = DW == 1 && c->Cs == P.IC;
    const int clen = merge ? KW * cb : cb, nch = merge ? 1 : KW;
    const int sst = SW * pxb;
    const int oh_a = rb / OW, oh_b = (rb + rows - 1) / OW;
    const int nseg = (OW + 63) / 64, nu = (oh_b - oh_a + 1) * nseg;
    atomic_int *nx = &c->next;
    for (;;) {
        const int u = atomic_fetch_add(nx, 1);
        if (u >= nu) break;
        const int oh = oh_a + u / nseg, sg = u % nseg;
        int p0 = oh * OW + sg * 64, p1 = p0 + 64 < (oh + 1) * OW ? p0 + 64 : (oh + 1) * OW;
        if (p0 < rb) p0 = rb;
        if (p1 > rb + rows) p1 = rb + rows;
        const int n = p1 - p0;
        if (n <= 0) continue;
        const int ow0 = p0 - oh * OW;
        uint8_t *const d0 = xst + (size_t)(p0 - rb) * xstr;
        for (int kh = 0; kh < KH; kh++) {
            const int ih = oh * SH - PH + kh * DH;
            const uint8_t *srow = (ih < 0 || ih >= IH) ? zr : slab + (size_t)(ih - ih0) * RS;
            for (int j = 0; j < nch; j++) {
                const uint8_t *s0 = srow + (ptrdiff_t)(ow0 * SW - PW + j * DW) * pxb;
                const int dbase = (kh * nch + j) * clen;
                for (int pc = 0; pc < clen; pc += 128) {
                    const int len = clen - pc < 128 ? clen - pc : 128, doff = dbase + pc, off = doff & 127;
                    const uint8_t *sp = s0 + pc;
                    uint8_t *dp = d0 + (doff - off);
                    if (off == 0 && len == 128 && !((uintptr_t)sp & 127) && !(sst & 127)) {
                        for (int i = 0; i < n; i++, sp += sst, dp += xstr) *(HVX_Vector *)dp = *(const HVX_Vector *)sp;
                        continue;
                    }
                    const int e = off + len, rot = (128 - off) & 127;
                    const HVX_VectorPred q1 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(e < 128 ? e : 128), Q6_Q_vsetq_R(off));
                    if (e > 128) {
                        const HVX_VectorPred q2 = Q6_Q_vsetq_R(e - 128);
                        for (int i = 0; i < n; i++, sp += sst, dp += xstr) {
                            const HVX_Vector r = Q6_V_vror_VR(*(const HVX_UVector *)sp, rot);
                            Q6_vmem_QRIV(q1, (HVX_Vector *)dp, r);
                            Q6_vmem_QRIV(q2, (HVX_Vector *)(dp + 128), r);
                        }
                    } else
                        for (int i = 0; i < n; i++, sp += sst, dp += xstr)
                            Q6_vmem_QRIV(q1, (HVX_Vector *)dp, Q6_V_vror_VR(*(const HVX_UVector *)sp, rot));
                }
            }
        }
    }
}

/* build rows rb .. rb + rows of the im2col matrix (binary16, (kh, kw, ic) columns) into xst (row stride xstr) */
int mbh_i2c_rows(const mbh_op *op, uint8_t *base, int rb, int rows, uint8_t *xst, uint32_t xstr, uint8_t *scr, int MB)
{
    const uint64_t t0 = mbh_qt();
    const i2cp p = getp(op);
    const int Cs = cs_of(&p), nmax = nih_max(&p, MB), IWp = iwp_of(&p);
    const uint32_t ML = ml_of(&p), RS = rs_of(&p);
    uint8_t *zrow = scr;
    uint32_t off = RS + 256;
    uint8_t *slab = scr + off;
    off += al((uint32_t)nmax * RS + 256, 2048);
    const int oh_a = rb / p.OW, oh_b = (rb + rows - 1) / p.OW;
    int ih0 = oh_a * p.SH - p.PH, ih1 = oh_b * p.SH - p.PH + (p.KH - 1) * p.DH;   /* inclusive */
    if (ih0 < 0) ih0 = 0;
    if (ih1 > p.IH - 1) ih1 = p.IH - 1;
    const int nih = ih1 - ih0 + 1;
    if (nih > nmax) return AEE_ENOMEMORY;
    if (rb == 0)                           /* margins and the zero row stay zero for the whole op */
        for (uint32_t i = 0; i < off; i += 128) vst(scr + i, Q6_V_vzero());
    const uint16_t *X = (const uint16_t *)(base + op->in0);
    if (nih > 0) {
        if (p.nhwc) {
            for (int r = 0; r < nih; r++)
                mbh_dma_2d(slab + (size_t)r * RS + ML, X + (size_t)(ih0 + r) * p.IW * p.IC, (uint32_t)p.IW * p.IC * 2, 1,
                           (uint32_t)p.IW * p.IC * 2, (uint32_t)p.IW * p.IC * 2);
            mbh_dma_drain();
        } else {
            uint16_t *stage = (uint16_t *)(scr + off);
            const int ic64 = (p.IC + 63) & ~63;
            off += al((uint32_t)ic64 * nih * IWp * 2, 2048);
            HVX_Vector *tb = (HVX_Vector *)(scr + off);
            for (int r = 0; r < nih; r++)
                mbh_dma_2d(stage + (size_t)r * IWp, X + (size_t)(ih0 + r) * p.IW, (uint32_t)p.IW * 2, (uint32_t)p.IC,
                           (uint32_t)nih * IWp * 2, (uint32_t)p.IH * p.IW * 2);
            mbh_dma_drain();
            const int R = Cs <= 64 ? Cs : 64;
            tr_ctx t = {stage, slab, tb, nih, IWp, p.IW, Cs, Cs <= 64 ? 1 : Cs / 64, R, ML, RS};
            atomic_store(&t.next, 0);
            mbh_parallel(tr_task, &t, mbh_nworkers());
            if (Cs <= 64 && (p.IW & 63))   /* the last block of each row wrote garbage pixels into the right margin */
                for (int r = 0; r < nih; r++) {
                    uint8_t *z = slab + (size_t)r * RS + ML + (size_t)p.IW * Cs * 2;
                    const uint32_t n = (uint32_t)(IWp - p.IW) * Cs * 2;
                    for (uint32_t i = 0; i < n; i += 128) st_bytes(z + i, Q6_V_vzero(), n - i < 128 ? (int)(n - i) : 128);
                }
        }
    }
    const uint64_t t1 = mbh_qt();
    g_lstat[8] += t1 - t0;
    row_ctx c = {slab, zrow, xst, xstr, p, Cs, ih0, nih, rb, rows, ML, RS};
    atomic_store(&c.next, 0);
    mbh_parallel(row_task, &c, mbh_nworkers());
    g_lstat[9] += mbh_qt() - t1;
    return 0;
}
