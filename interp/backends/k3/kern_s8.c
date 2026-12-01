/* kern_s8.c (k3_m5, Q481): optimised K3 kernels of the static per-tensor int8 path (s8_pack.py; reference and
 * bit-exact host golden: kern_s8_ref.c). Opt-in (a separate plan), byte-identical to kern_s8_ref.c (--check).
 *
 * conv_s8 is a direct NHWC convolution on the IME (A100 tile 8x16x8, X100 4x8x4, same code): the int8 input is
 * copied once into phase planes [S*S][slab][Hq Wq + slack][TKB] (as kern_dconv.c; slab = TKB channels of a pixel,
 * borders zero), every tap of a TM-row tile is one unit-stride load, and for KW 3 the sliding vmadot1 / vmadot2
 * (smt funct7 0x73) read the next two taps from the same register pair. Accumulators start at the bias and take every
 * tap and slab in int32 (exact: int8 x int8 sums, any order). Epilogue in registers, 256 (A100) / 64 (X100) lanes:
 * vsmul (RNU) by the per-channel multiplier = (acc m + 2^30) >> 31, vsll / vssra (RNU) by the shift = the golden's
 * (prod + 2^(s-1)) >> s (exact: the prepare step bounds |acc| so that no add can wrap; else the op stays on the
 * reference), clamp, narrow, then the optional 256-entry table (A100: vrgather from two registers, vluxei8 costs
 * 9.6 ns per byte there; X100: vluxei8). Board microbenchmark k3_m5 microbench/epi8b.c. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <riscv_vector.h>

#include "mb_interp.h"

#define P(i) (op->ip[i])
#define SW8(f3, f7, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n\t"

int k3_s8 = 1;                     /* --s8 0: the static int8 kinds run the reference kernels */
extern int k3_par_min;

static void *s8_alloc(size_t n)
{
    void *p = aligned_alloc(64, (n + 127) & ~(size_t)63);
    memset(p, 0, (n + 127) & ~(size_t)63);
    return p;
}

typedef struct {
    int IC, IH, IW, OC, OH, OW, KH, KW, S, PH, PW, amin, amax, ldo, ooff, ldx, xoff, nchw, nchw_out;
    int TM, TKB, TN, NT, nsl, np, Hq, Wq, mtiles, nblk, ord, lsh_any;
    size_t plen;
    uint8_t *q;                    /* planes */
    int8_t *wp;                    /* packed weights */
    int32_t *bp, *mp, *lp, *rp;    /* [nblk][NT][TM][TN] patterns: bias, multiplier, left shift, right shift */
    const int8_t *lut;
    /* producer-side plane layout (as kern_dconv.c --dc-pw): this conv's epilogue also writes its TN-channel chunks
     * into the planes of up to 4 consumer convs (channel n -> consumer channel n + delta); a consumer whose planes are
     * all written so skips its input pass (in_skip); nonhwc: every reader is such a consumer, no NHWC store */
    int npw, nonhwc, in_skip;
    uint8_t *cov;                  /* consumer: slab fully written by producers (input pass skips it) */
    struct { uint8_t *q; size_t sstr, pstr; int S, PH, PW, Wq, n0, n1, delta; } pw[4];
    uint64_t t_in, t_cv, ncall;
} s8c;

static int s8c_prepare(mbpi_graph *g, mbpi_op *op)
{
    const int vb = (int)__riscv_vlenb();
    if (vb != 128 && vb != 32) return 0;
    if (P(8) != P(9) || P(8) < 1 || P(8) > 2 || P(14) != 0 || P(6) > 7 || P(7) > 7) return 0;
    s8c *d = calloc(1, sizeof(s8c));
    d->IC = (int)P(0); d->IH = (int)P(1); d->IW = (int)P(2); d->OC = (int)P(3); d->OH = (int)P(4); d->OW = (int)P(5);
    d->KH = (int)P(6); d->KW = (int)P(7); d->S = (int)P(8); d->PH = (int)P(10); d->PW = (int)P(11);
    d->amin = (int)P(12); d->amax = (int)P(13); d->ldo = (int)P(15); d->ooff = (int)P(16); d->ldx = (int)P(17);
    d->xoff = (int)P(18); d->nchw = (int)P(19); d->nchw_out = (int)P(20);
    d->TM = vb == 128 ? 8 : 4; d->TKB = vb == 128 ? 16 : 8; d->TN = vb == 128 ? 8 : 4; d->NT = 4;
    if (d->OC % d->TN || (d->nchw && d->IC > 8)) { free(d); return 0; }
    const int8_t *w = op->wp[0];
    const int32_t *bias = op->wp[1], *mul = op->wp[2], *sft = op->wp[3];
    d->lut = op->wp[4];
    /* exactness bound: |acc| <= |bias| + 128 * 128 * K; vsmul gives |prod| <= |acc| + 1, and the shift's rounding add
     * must stay below 2^31 (the golden wraps there, vssra does not); vsmul saturates only for INT32_MIN^2 */
    const int64_t K = (int64_t)d->IC * d->KH * d->KW;
    for (int oc = 0; oc < d->OC; oc++) {
        const int64_t am = llabs((long long)bias[oc]) + 128LL * 128 * K + 2;
        const int s = sft[oc];
        if (mul[oc] <= 0 || s > 30 || s < -30) { free(d); return 0; }
        if (s > 0 && am + (1LL << (s - 1)) >= (1LL << 31)) { free(d); return 0; }
        if (s < 0 && (am << (-s)) >= (1LL << 31)) { free(d); return 0; }
        d->lsh_any |= s < 0;
    }
    const int Hp = d->IH + 2 * d->PH, Wp = d->IW + 2 * d->PW;
    d->nsl = (d->IC + d->TKB - 1) / d->TKB;
    d->np = d->S * d->S;
    d->Wq = (Wp + d->S - 1) / d->S;
    d->Hq = (Hp + d->S - 1) / d->S;
    d->mtiles = (d->OH * d->Wq + d->TM - 1) / d->TM;
    d->mtiles += d->mtiles & 1;
    d->plen = (size_t)d->Hq * d->Wq + (size_t)d->mtiles * d->TM + 4 * d->TM + (size_t)d->Wq * 4;
    d->nblk = (d->OC + d->NT * d->TN - 1) / (d->NT * d->TN);
    d->ord = d->KW == 3 ? 1 : 0;
    d->q = s8_alloc((size_t)d->np * d->nsl * d->plen * d->TKB);
    /* weights: ord 1 [nb][kh][slab][kw][NT][TN][TKB], ord 0 [nb][tap][slab][NT][TN][TKB] */
    const int T = d->KH * d->KW, tile = d->TN * d->TKB;
    d->wp = s8_alloc((size_t)d->nblk * T * d->nsl * d->NT * tile);
    int8_t *wpp = d->wp;
    for (int nb = 0; nb < d->nblk; nb++)
        for (int a = 0; a < (d->ord ? d->KH : T); a++)
            for (int sl = 0; sl < d->nsl; sl++)
                for (int b = 0; b < (d->ord ? d->KW : 1); b++) {
                    const int t = d->ord ? a * d->KW + b : a;
                    for (int nt = 0; nt < d->NT; nt++, wpp += tile)
                        for (int c = 0; c < d->TN; c++) {
                            const int oc = (nb * d->NT + nt) * d->TN + c;
                            for (int k = 0; k < d->TKB; k++) {
                                const int ic = sl * d->TKB + k;
                                wpp[c * d->TKB + k] = (oc < d->OC && ic < d->IC) ? w[((size_t)oc * T + t) * d->IC + ic] : 0;
                            }
                        }
                }
    const int tsz = d->TM * d->TN, np_ = d->nblk * d->NT * tsz;
    d->bp = s8_alloc(4 * (size_t)np_); d->mp = s8_alloc(4 * (size_t)np_);
    d->lp = s8_alloc(4 * (size_t)np_); d->rp = s8_alloc(4 * (size_t)np_);
    for (int t = 0; t < d->nblk * d->NT; t++)
        for (int e = 0; e < tsz; e++) {
            const int oc = t * d->TN + e % d->TN, ok = oc < d->OC;
            const size_t i = (size_t)t * tsz + e;
            d->bp[i] = ok ? bias[oc] : 0;
            d->mp[i] = ok ? mul[oc] : 1;
            d->lp[i] = ok && sft[oc] < 0 ? -sft[oc] : 0;
            d->rp[i] = ok && sft[oc] > 0 ? sft[oc] : 0;
        }
    op->s8 = d;
    (void)g;
    return 1;
}

typedef struct { mbpi_graph *g; mbpi_op *op; s8c *d; const int8_t *x; int8_t *y; } s8ctx;

/* input rows -> planes: pixel ix of padded row py -> plane (py % S, px % S) at flat (py / S) Wq + px / S */
static void s8_in_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    const s8ctx *c = vc;
    const s8c *d = c->d;
    const int S = d->S, TKB = d->TKB, nsl = d->nsl, IW = d->IW, IC = d->IC;
    const size_t sstr = d->plen * TKB, pstr = (size_t)nsl * sstr;
    for (int64_t iy = r0; iy < r1; iy++) {
        const int py = (int)iy + d->PH;
        uint8_t *rowp[2];
        for (int q = 0; q < S; q++) {
            const int ix0 = ((q - d->PW) % S + S) % S, px0 = ix0 + d->PW, p = (py % S) * S + q;
            rowp[q] = d->q + (size_t)p * pstr + ((size_t)(py / S) * d->Wq + px0 / S) * TKB;
        }
        if (d->nchw) {                             /* NCHW graph input (stem, IC <= 8) */
            const size_t HW = (size_t)d->IH * IW;
            const int8_t *x0 = c->x + (size_t)iy * IW;
            for (int ix = 0, q = d->PW % S; ix < IW; ix++, q = S == 1 ? 0 : q ^ 1) {
                uint64_t lo = 0;
                for (int k = 0; k < IC; k++) lo |= (uint64_t)(uint8_t)x0[k * HW + ix] << (8 * k);
                *(uint64_t *)rowp[q] = lo;
                rowp[q] += TKB;
            }
            continue;
        }
        const int8_t *xr = c->x + (size_t)iy * IW * d->ldx + d->xoff;
        for (int ix = 0, q = d->PW % S; ix < IW; ix++, q = S == 1 ? 0 : q ^ 1) {
            uint8_t *dst = rowp[q];
            rowp[q] += TKB;
            const int8_t *xp = xr + (size_t)ix * d->ldx;
            if (IC % TKB == 0) {
                if (TKB == 16)
                    for (int sl = 0; sl < nsl; sl++) {
                        if (d->cov && d->cov[sl]) continue;
                        const uint64_t *sp = (const uint64_t *)(xp + sl * 16);
                        uint64_t *dp = (uint64_t *)(dst + sl * sstr);
                        dp[0] = sp[0]; dp[1] = sp[1];
                    }
                else
                    for (int sl = 0; sl < nsl; sl++)
                        if (!d->cov || !d->cov[sl]) *(uint64_t *)(dst + sl * sstr) = *(const uint64_t *)(xp + sl * 8);
            } else
                for (int sl = 0; sl < nsl; sl++)
                    for (int k = 0; k < TKB && sl * TKB + k < IC; k++) dst[sl * sstr + k] = (uint8_t)xp[sl * TKB + k];
        }
    }
}

/* epilogue of one m-tile: v8..v15 (mt 0) or v16..v23 (mt 1) hold [NT][TM][TN] int32 accumulators (bias included);
 * result int8 [NT][TM][TN] into hb */
#define EPI_CL "t0", "memory", "v2", "v3", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"
#define EPI_ASM(R, L1, L2, H)                                                                                          \
    "vsetvli t0, zero, e32, m8, ta, ma\n\t"                                                                            \
    "vle32.v v24, (%[mp])\n\t vsmul.vv v" #R ", v" #R ", v24\n\t"                                                     \
    "beqz %[la], " #L1 "f\n\t vle32.v v24, (%[lp])\n\t vsll.vv v" #R ", v" #R ", v24\n\t " #L1 ":\n\t"                \
    "vle32.v v24, (%[rp])\n\t vssra.vv v" #R ", v" #R ", v24\n\t"                                                      \
    "vmax.vx v" #R ", v" #R ", %[mn]\n\t vmin.vx v" #R ", v" #R ", %[mx]\n\t"                                         \
    "vsetvli t0, zero, e16, m4, ta, ma\n\t vncvt.x.x.w v24, v" #R "\n\t"                                              \
    "vsetvli t0, zero, e8, m2, ta, ma\n\t vncvt.x.x.w v28, v24\n\t"                                                    \
    "beqz %[lut], " #L2 "f\n\t vxor.vx v30, v28, %[x80]\n\t beqz %[vr], 9" #L2 "f\n\t"                              \
    "vle8.v v2, (%[lut])\n\t vrgather.vv v28, v2, v30\n\t j " #L2 "f\n\t 9" #L2 ":\n\t vluxei8.v v28, (%[lut]), v30\n\t " #L2 ":\n\t" \
    "vse8.v v28, (%[" #H "])\n\t"
#define EPI_IN [mp] "r"(mp), [lp] "r"(lp), [rp] "r"(rp), [la] "r"((long)d->lsh_any), [mn] "r"((long)d->amin), \
               [mx] "r"((long)d->amax), [lut] "r"(d->lut), [x80] "r"(0x80L), [hb] "r"(hb), \
               [vr] "r"((long)(d->TM == 8))

static void s8_store(const s8c *d, int8_t *y, const int8_t *hb, int o0, int nb)
{
    const int TM = d->TM, TN = d->TN, NT = d->NT, tsz = TM * TN, nl = (d->OC - nb * NT * TN + TN - 1) / TN;
    const int ntl = nl < NT ? nl : NT;
    const int h0 = o0 / d->Wq;
    if (h0 >= d->OH) return;
    for (int i = 0, h = h0, w = o0 - h0 * d->Wq; i < TM; i++, w++) {
        if (w == d->Wq) { w = 0; h++; }
        if (h >= d->OH || w >= d->OW) continue;
        if (d->nchw_out) {                         /* NCHW output (graph-output heads): one byte per channel */
            int8_t *col = y + ((size_t)d->ooff + nb * NT * TN) * d->OH * d->OW + (size_t)h * d->OW + w;
            for (int nt = 0; nt < ntl; nt++)
                for (int cc = 0; cc < TN; cc++) col[((size_t)nt * TN + cc) * d->OH * d->OW] = hb[nt * tsz + i * TN + cc];
            continue;
        }
        if (!d->nonhwc) {
            int8_t *row = y + (size_t)(h * d->OW + w) * d->ldo + d->ooff + nb * NT * TN;
            for (int nt = 0; nt < ntl; nt++) {
                const int8_t *src = hb + nt * tsz + i * TN;
                if (TN == 8) memcpy(row + nt * 8, src, 8);
                else memcpy(row + nt * 4, src, 4);
            }
        }
        for (int p = 0; p < d->npw; p++) {
            const int py = h + d->pw[p].PH, px = w + d->pw[p].PW, S = d->pw[p].S;
            const int pl = S == 1 ? 0 : (py & 1) * 2 + (px & 1), fy = S == 1 ? py : py >> 1, fx = S == 1 ? px : px >> 1;
            uint8_t *pb = d->pw[p].q + (size_t)pl * d->pw[p].pstr + ((size_t)fy * d->pw[p].Wq + fx) * d->TKB;
            for (int nt = 0; nt < ntl; nt++) {
                const int n0 = nb * NT * TN + nt * TN;
                if (n0 < d->pw[p].n0 || n0 >= d->pw[p].n1) continue;
                const int cc = n0 + d->pw[p].delta;
                uint8_t *dp = pb + (size_t)(TN == 8 ? cc >> 4 : cc >> 3) * d->pw[p].sstr + (TN == 8 ? cc & 15 : cc & 7);
                if (TN == 8) memcpy(dp, hb + nt * tsz + i * TN, 8);
                else memcpy(dp, hb + nt * tsz + i * TN, 4);
            }
        }
    }
}

/* (--s8-vst 1) the same stores as vector stores: the TM positions of the m-tile split into runs of valid positions
 * of one image row; per run and n-tile one unit-stride load from hb ([nt][TM][TN]) and one strided store (NHWC rows
 * at stride ldo; consumer planes at stride TKB, S 2 consumers per column parity: a stride-2 load from hb) */
int k3_s8_vst = 1;
static inline void s8_vrun(const int8_t *src, int64_t sstride, uint8_t *dst, int64_t dstride, int n, int TN)
{
    if (TN == 8) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)n);
        vuint64m1_t v = sstride == 8 ? __riscv_vle64_v_u64m1((const uint64_t *)src, vl)
                                     : __riscv_vlse64_v_u64m1((const uint64_t *)src, sstride, vl);
        __riscv_vsse64_v_u64m1((uint64_t *)dst, dstride, v, vl);
    } else {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vuint32m1_t v = sstride == 4 ? __riscv_vle32_v_u32m1((const uint32_t *)src, vl)
                                     : __riscv_vlse32_v_u32m1((const uint32_t *)src, sstride, vl);
        __riscv_vsse32_v_u32m1((uint32_t *)dst, dstride, v, vl);
    }
}
static void s8_store_v(const s8c *d, int8_t *y, const int8_t *hb, int o0, int nb)
{
    const int TM = d->TM, TN = d->TN, NT = d->NT, tsz = TM * TN, nl = (d->OC - nb * NT * TN + TN - 1) / TN;
    const int ntl = nl < NT ? nl : NT;
    int h = o0 / d->Wq, w = o0 - h * d->Wq;
    for (int i = 0; i < TM;) {                    /* run: positions i .. i + n - 1, image row h, columns w .. w + n - 1 */
        if (w >= d->Wq) { w -= d->Wq; h++; }
        if (h >= d->OH) break;
        if (w >= d->OW) { const int sk = d->Wq - w; i += sk; w += sk; continue; }
        int n = d->OW - w;
        if (n > TM - i) n = TM - i;
        if (!d->nonhwc) {
            int8_t *row = y + (size_t)(h * d->OW + w) * d->ldo + d->ooff + nb * NT * TN;
            for (int nt = 0; nt < ntl; nt++) s8_vrun(hb + nt * tsz + i * TN, TN, (uint8_t *)row + nt * TN, d->ldo, n, TN);
        }
        for (int p = 0; p < d->npw; p++) {
            const int S = d->pw[p].S, py = h + d->pw[p].PH;
            for (int par = 0; par < S; par++) {   /* S 2: the run's positions of one column parity */
                const int i0 = S == 1 ? 0 : ((par - (w + d->pw[p].PW)) % 2 + 2) % 2;
                const int cnt = S == 1 ? n : (n - i0 + 1) / 2;
                if (cnt <= 0) continue;
                const int px = w + i0 + d->pw[p].PW;
                const int pl = S == 1 ? 0 : (py & 1) * 2 + (px & 1), fy = S == 1 ? py : py >> 1, fx = S == 1 ? px : px >> 1;
                uint8_t *pb = d->pw[p].q + (size_t)pl * d->pw[p].pstr + ((size_t)fy * d->pw[p].Wq + fx) * d->TKB;
                for (int nt = 0; nt < ntl; nt++) {
                    const int n0 = nb * NT * TN + nt * TN;
                    if (n0 < d->pw[p].n0 || n0 >= d->pw[p].n1) continue;
                    const int cc = n0 + d->pw[p].delta;
                    uint8_t *dp = pb + (size_t)(TN == 8 ? cc >> 4 : cc >> 3) * d->pw[p].sstr + (TN == 8 ? cc & 15 : cc & 7);
                    s8_vrun(hb + nt * tsz + (i + i0) * TN, (int64_t)S * TN, dp, d->TKB, cnt, TN);
                }
            }
        }
        i += n; w += n;
    }
}

#define VMA(vd, a, b) SW8(3, 0x71, vd, a, b)
#define VMS1(vd, a, b) SW8(3, 0x73, vd, a, b)
#define VMS2(vd, a, b) SW8(7, 0x73, vd, a, b)
/* 8 vmadots of one B group (v4..v7 = 4 n-tiles) on the A pairs a0 (mt 0) / a1 (mt 1), slide 0 / 1 / 2 */
#define MM0(a0, a1) VMA(8, a0, 4) VMA(10, a0, 5) VMA(12, a0, 6) VMA(14, a0, 7) \
                    VMA(16, a1, 4) VMA(18, a1, 5) VMA(20, a1, 6) VMA(22, a1, 7)
#define MM1(a0, a1) VMS1(8, a0, 4) VMS1(10, a0, 5) VMS1(12, a0, 6) VMS1(14, a0, 7) \
                    VMS1(16, a1, 4) VMS1(18, a1, 5) VMS1(20, a1, 6) VMS1(22, a1, 7)
#define MM2(a0, a1) VMS2(8, a0, 4) VMS2(10, a0, 5) VMS2(12, a0, 6) VMS2(14, a0, 7) \
                    VMS2(16, a1, 4) VMS2(18, a1, 5) VMS2(20, a1, 6) VMS2(22, a1, 7)
#define LDB "vl4re8.v v4, (%[bp])\n\t add %[bp], %[bp], %[bstep]\n\t"
#define ACC_CL "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23"

__attribute__((optimize("no-tree-vectorize"))) static void s8_conv_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    const s8ctx *c = vc;
    const s8c *d = c->d;
    const int nsl = d->nsl, TM = d->TM, TKB = d->TKB, T = d->KH * d->KW, tsz = d->NT * TM * d->TN;
    const size_t sstr = d->plen * TKB, bstep = (size_t)d->NT * d->TN * TKB, mtb = (size_t)TM * TKB;
    int8_t hb[512] __attribute__((aligned(64)));
    const uint8_t *ab[49];
    const int64_t np2 = d->mtiles / 2;
    __asm__ volatile("csrwi vxrm, 0");      /* RNU (per hart): vsmul / vssra round half up */
    for (int64_t u = u0; u < u1; u++) {
        const int mp_ = (int)(u % np2), nb = (int)(u / np2), o0 = mp_ * 2 * TM;
        const int8_t *bp = d->wp + (size_t)nb * T * nsl * bstep;
        const int32_t *bias = d->bp + (size_t)nb * tsz;
        __asm__ volatile("vsetvli t0, zero, e32, m8, ta, ma\n\t vle32.v v8, (%[b])\n\t vle32.v v16, (%[b])\n\t"
                         "vsetvli t0, zero, e8, m1, ta, ma" :: [b] "r"(bias) : "t0", "memory", ACC_CL);
        if (d->ord && d->S == 1) {
            for (int kh = 0; kh < d->KH; kh++) {
                const uint8_t *a = d->q + ((size_t)o0 + (size_t)kh * d->Wq) * TKB;
                for (int sl = 0; sl < nsl; sl++, a += sstr)
                    __asm__ volatile("vl2re8.v v24, (%[a])\n\t add t1, %[a], %[mtb]\n\t vl2re8.v v26, (t1)\n\t"
                                     LDB MM0(24, 26) LDB MM1(24, 26) LDB MM2(24, 26)
                                     : [bp] "+r"(bp) : [a] "r"(a), [mtb] "r"(mtb), [bstep] "r"(bstep)
                                     : "t1", "memory", "v4", "v5", "v6", "v7", "v24", "v25", "v26", "v27", ACC_CL);
            }
        } else if (d->ord && d->S == 2) {
            for (int kh = 0; kh < d->KH; kh++) {
                const size_t f = (size_t)o0 + (size_t)(kh / 2) * d->Wq;
                const uint8_t *ae = d->q + ((size_t)((kh % 2) * 2) * nsl * sstr) + f * TKB;
                const uint8_t *ao = ae + (size_t)nsl * sstr;
                for (int sl = 0; sl < nsl; sl++, ae += sstr, ao += sstr)
                    __asm__ volatile("vl2re8.v v24, (%[ae])\n\t add t1, %[ae], %[mtb]\n\t vl2re8.v v26, (t1)\n\t"
                                     "vl2re8.v v28, (%[ao])\n\t add t1, %[ao], %[mtb]\n\t vl2re8.v v30, (t1)\n\t"
                                     LDB MM0(24, 26) LDB MM0(28, 30) LDB MM1(24, 26)
                                     : [bp] "+r"(bp) : [ae] "r"(ae), [ao] "r"(ao), [mtb] "r"(mtb), [bstep] "r"(bstep)
                                     : "t1", "memory", "v4", "v5", "v6", "v7", "v24", "v25", "v26", "v27", "v28", "v29",
                                       "v30", "v31", ACC_CL);
            }
        } else {
            for (int kh = 0, t = 0; kh < d->KH; kh++)
                for (int kw = 0; kw < d->KW; kw++, t++)
                    ab[t] = d->q + (size_t)((kh % d->S) * d->S + kw % d->S) * nsl * sstr +
                            ((size_t)o0 + (size_t)(kh / d->S) * d->Wq + kw / d->S) * TKB;
            for (int t = 0; t < T; t++) {
                const uint8_t *a = ab[t];
                for (int sl = 0; sl < nsl; sl++, a += sstr)
                    __asm__ volatile("vl1re8.v v24, (%[a])\n\t add t1, %[a], %[mtb]\n\t vl1re8.v v26, (t1)\n\t"
                                     LDB MM0(24, 26)
                                     : [bp] "+r"(bp) : [a] "r"(a), [mtb] "r"(mtb), [bstep] "r"(bstep)
                                     : "t1", "memory", "v4", "v5", "v6", "v7", "v24", "v26", ACC_CL);
            }
        }
        const int32_t *mp = d->mp + (size_t)nb * tsz, *lp = d->lp + (size_t)nb * tsz, *rp = d->rp + (size_t)nb * tsz;
        int8_t *hb1 = hb + tsz;    /* both m-tiles in one statement: no compiler code between them */
        __asm__ volatile(EPI_ASM(8, 1, 2, hb) EPI_ASM(16, 3, 4, hb1) :: EPI_IN, [hb1] "r"(hb1) : EPI_CL, ACC_CL);
        if (k3_s8_vst && !d->nchw_out) {
            s8_store_v(d, c->y, hb, o0, nb);
            s8_store_v(d, c->y, hb1, o0 + TM, nb);
        } else {
            s8_store(d, c->y, hb, o0, nb);
            s8_store(d, c->y, hb1, o0 + TM, nb);
        }
    }
}

static void s8_conv_run(mbpi_graph *g, mbpi_op *op)
{
    s8c *d = op->s8;
    s8ctx c = {g, op, d, mbpi_ptr(g, op->in[0]), mbpi_ptr(g, op->out[0])};
    static int dprof = -1;
    if (dprof < 0) dprof = getenv("K3_S8_PROF") != NULL;
    const uint64_t t0 = dprof ? mbpi_now_ns() : 0;
    const int64_t work_in = (int64_t)d->IH * d->IW * d->IC;
    if (d->in_skip) {}
    else if (work_in < k3_par_min || mbpi_pool_size() == 1) s8_in_range(&c, 0, d->IH, 0);
    else mbpi_parallel(d->IH, 1, s8_in_range, &c);
    const uint64_t t1 = dprof ? mbpi_now_ns() : 0;
    const int64_t units = (int64_t)(d->mtiles / 2) * d->nblk;
    const int64_t work = (int64_t)d->OH * d->OW * d->KH * d->KW * d->IC * d->OC / 64 + (int64_t)d->mtiles * d->TM * d->OC;
    if (work < k3_par_min || mbpi_pool_size() == 1 || units < 2) s8_conv_range(&c, 0, units, 0);
    else mbpi_parallel(units, 1, s8_conv_range, &c);
    if (dprof) { d->t_in += t1 - t0; d->t_cv += mbpi_now_ns() - t1; d->ncall++; }
}

/* ---- the other kinds: tables (vluxei8 / vluxei16 gathers) and copies, split over the pool */
typedef struct { mbpi_graph *g; mbpi_op *op; } s8ectx;
static inline void s8_copy(int8_t *yd, const int8_t *xs, int64_t C)
{
    for (int64_t k = 0; k < C;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(C - k));
        __riscv_vse8_v_i8m8(yd + k, __riscv_vle8_v_i8m8(xs + k, vl), vl);
        k += (int64_t)vl;
    }
}
/* rows p0 .. p1 of y[p ldy + k] = t[x[p ldx + k] + 128], k < C, the 256-byte table loaded once into registers
 * (vrgather: A100 e8 m2, X100 e8 m8; the indexed load costs 9.6 ns per byte on the A100); no table: copies */
static void s8_lut_rows(int8_t *y, int64_t ldy, const int8_t *x, int64_t ldx, const int8_t *t, int64_t C, int64_t p0, int64_t p1)
{
    if (!t) {
        if (ldy == C && ldx == C) { s8_copy(y + p0 * C, x + p0 * C, (p1 - p0) * C); return; }
        for (int64_t p = p0; p < p1; p++) s8_copy(y + p * ldy, x + p * ldx, C);
        return;
    }
    if (ldy == C && ldx == C) { y += p0 * C; x += p0 * C; C *= p1 - p0; p1 = p0 + 1; ldy = ldx = 0; }
    if (__riscv_vlenb() >= 128) {
        const vuint8m2_t tb = __riscv_vle8_v_u8m2((const uint8_t *)t, 256);
        for (int64_t p = p0; p < p1; p++)
            for (int64_t k = 0; k < C;) {
                size_t vl = __riscv_vsetvl_e8m2((size_t)(C - k));
                vuint8m2_t ix = __riscv_vxor_vx_u8m2(__riscv_vle8_v_u8m2((const uint8_t *)x + p * ldx + k, vl), 0x80, vl);
                __riscv_vse8_v_u8m2((uint8_t *)y + p * ldy + k, __riscv_vrgather_vv_u8m2(tb, ix, vl), vl);
                k += (int64_t)vl;
            }
    } else {
        const vuint8m8_t tb = __riscv_vle8_v_u8m8((const uint8_t *)t, 256);
        for (int64_t p = p0; p < p1; p++)
            for (int64_t k = 0; k < C;) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)(C - k));
                vuint8m8_t ix = __riscv_vxor_vx_u8m8(__riscv_vle8_v_u8m8((const uint8_t *)x + p * ldx + k, vl), 0x80, vl);
                __riscv_vse8_v_u8m8((uint8_t *)y + p * ldy + k, __riscv_vrgather_vv_u8m8(tb, ix, vl), vl);
                k += (int64_t)vl;
            }
    }
}
static void s8_map_range(void *vc, int64_t p0, int64_t p1, int wid)
{
    (void)wid;
    const s8ectx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    s8_lut_rows((int8_t *)mbpi_ptr(g, op->out[0]) + P(5), P(4), (const int8_t *)mbpi_ptr(g, op->in[0]) + P(3), P(2), op->wp[0], P(1), p0, p1);
}
static void s8_cat_range(void *vc, int64_t p0, int64_t p1, int wid)
{
    (void)wid;
    const s8ectx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    int64_t ct = 0;
    for (int j = 0; j < P(0); j++) ct += P(2 + j);
    int8_t *y = mbpi_ptr(g, op->out[0]);
    for (int j = 0, co = 0; j < P(0); co += (int)P(2 + j), j++) {     /* input-major: one table load per input */
        if (P(6) >> j & 1) continue;
        const int64_t C = P(2 + j), ld = P(7 + j), off = P(11 + j);
        const int8_t *x = (const int8_t *)mbpi_ptr(g, op->in[j]) + off;
        s8_lut_rows(y + co, ct, x, ld, op->wp[j], C, p0, p1);
    }
}
/* add_s8 in float32 as the golden (a sa + b sb) / so, round half even, clamp: every operation is IEEE-exact on both
 * sides, and the prepare step compares this vector form (and a reciprocal-multiply form) with the op's table for all
 * 65536 (a, b) pairs (op->prep.npad = 1 divide / 2 reciprocal: identical, used; 0: the table, scalar lookups) */
static inline vint8m2_t s8_add_vec(vint8m2_t a, vint8m2_t b, float sa, float sb, float so, int mn, int mx, int rcp, size_t vl)
{
    vfloat32m8_t fa = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_x_v_f32m8(__riscv_vsext_vf2_i16m4(a, vl), vl), sa, vl);
    vfloat32m8_t fb = __riscv_vfmul_vf_f32m8(__riscv_vfwcvt_f_x_v_f32m8(__riscv_vsext_vf2_i16m4(b, vl), vl), sb, vl);
    vfloat32m8_t s = __riscv_vfadd_vv_f32m8(fa, fb, vl);
    /* rcp: x (1 / so) instead of x / so (the A100 divide is ~190 cycles per m4); used only when it gives the table's
     * result for every (a, b) */
    vfloat32m8_t f = rcp ? __riscv_vfmul_vf_f32m8(s, 1.0f / so, vl) : __riscv_vfdiv_vf_f32m8(s, so, vl);
    vint32m8_t v = __riscv_vfcvt_x_f_v_i32m8_rm(f, __RISCV_FRM_RNE, vl);
    v = __riscv_vmin_vx_i32m8(__riscv_vmax_vx_i32m8(v, mn, vl), mx, vl);
    return __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(v, vl), vl);
}
/* 1: the divide form equals the table for all 65536 (a, b), 2: the reciprocal form does; 0: neither (table) */
static int s8_add_verify(mbpi_op *op)
{
    const int8_t *t = op->wp[0];
    int8_t a[256], b[256], y[256];
    for (int i = 0; i < 256; i++) b[i] = (int8_t)(i - 128);
    for (int rcp = 1; rcp >= 0; rcp--) {
        int ok = 1;
        for (int ia = 0; ia < 256 && ok; ia++) {
            memset(a, ia - 128, 256);
            for (int i = 0; i < 256;) {
                size_t vl = __riscv_vsetvl_e8m2(256 - i);
                __riscv_vse8_v_i8m2(y + i, s8_add_vec(__riscv_vle8_v_i8m2(a + i, vl), __riscv_vle8_v_i8m2(b + i, vl), (float)op->fp[0],
                                                      (float)op->fp[1], (float)op->fp[2], (int)P(1), (int)P(2), rcp, vl), vl);
                i += (int)vl;
            }
            ok = !memcmp(y, t + ia * 256, 256);
        }
        if (ok) return rcp ? 2 : 1;
    }
    return 0;
}
static void s8_add_range(void *vc, int64_t p0, int64_t p1, int wid)
{
    (void)wid;
    const s8ectx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t C = P(4), lda = P(5), ldb = P(7);
    const int8_t *a = (const int8_t *)mbpi_ptr(g, op->in[0]) + P(6), *b = (const int8_t *)mbpi_ptr(g, op->in[1]) + P(8), *t = op->wp[0];
    int8_t *y = mbpi_ptr(g, op->out[0]);
    const float sa = (float)op->fp[0], sb = (float)op->fp[1], so = (float)op->fp[2];
    for (int64_t p = p0; p < p1; p++) {
        const int8_t *ap = a + p * lda, *bq = b + p * ldb;
        int8_t *yp = y + p * C;
        if (op->prep.npad) {
            for (int64_t i = 0; i < C;) {
                size_t vl = __riscv_vsetvl_e8m2((size_t)(C - i));
                __riscv_vse8_v_i8m2(yp + i, s8_add_vec(__riscv_vle8_v_i8m2(ap + i, vl), __riscv_vle8_v_i8m2(bq + i, vl), sa, sb, so,
                                                       (int)P(1), (int)P(2), op->prep.npad == 2, vl), vl);
                i += (int64_t)vl;
            }
        } else
            for (int64_t i = 0; i < C; i++) yp[i] = t[(ap[i] + 128) * 256 + bq[i] + 128];
    }
}
static void s8_ups_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    const s8ectx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int64_t C = P(0), IW = P(2), sc = P(3), OW = IW * sc;
    const int8_t *x = mbpi_ptr(g, op->in[0]);
    int8_t *y = mbpi_ptr(g, op->out[0]);
    for (int64_t ih = r0; ih < r1; ih++) {        /* source rows: output rows ih sc .. ih sc + sc - 1 */
        int8_t *yr = y + ih * sc * OW * C;
        const int8_t *xr = x + ih * IW * C;
        for (int64_t iw = 0; iw < IW; iw++)
            for (int64_t k = 0; k < sc; k++) s8_copy(yr + (iw * sc + k) * C, xr + iw * C, C);
        for (int64_t k = 1; k < sc; k++) s8_copy(yr + k * OW * C, yr, OW * C);
    }
}
static void s8_pool_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    const s8ectx *c = vc;
    mbpi_graph *g = c->g;
    mbpi_op *op = c->op;
    const int C = (int)P(0), IH = (int)P(1), IW = (int)P(2), OW = (int)P(4), KH = (int)P(5);
    const int KW = (int)P(6), SH = (int)P(7), SW = (int)P(8), PH = (int)P(9), PW = (int)P(10);
    const int8_t *x = mbpi_ptr(g, op->in[0]);
    int8_t *y = mbpi_ptr(g, op->out[0]);
    for (int64_t oh = r0; oh < r1; oh++)
        for (int ow = 0; ow < OW; ow++)
            for (int c0 = 0; c0 < C;) {
                size_t vl = __riscv_vsetvl_e8m4((size_t)(C - c0));
                vint8m4_t m = __riscv_vmv_v_x_i8m4(INT8_MIN, vl);
                for (int kh = 0; kh < KH; kh++) {
                    const int ih = (int)oh * SH - PH + kh;
                    if (ih < 0 || ih >= IH) continue;
                    for (int kw = 0; kw < KW; kw++) {
                        const int iw = ow * SW - PW + kw;
                        if (iw < 0 || iw >= IW) continue;
                        m = __riscv_vmax_vv_i8m4(m, __riscv_vle8_v_i8m4(x + ((size_t)ih * IW + iw) * C + c0, vl), vl);
                    }
                }
                __riscv_vse8_v_i8m4(y + ((size_t)oh * OW + ow) * C + c0, m, vl);
                c0 += (int)vl;
            }
}

/* qin_s8 / dq_s8: the plan's fp32 input quantise and head dequantise (s8_pack.py --f32-io); IEEE float32 divide /
 * multiply and round-half-even conversion, the same operations as the reference */
static void s8_qin_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    const s8ectx *c = vc;
    mbpi_op *op = c->op;
    const float *x = mbpi_ptr(c->g, op->in[0]), sc = (float)op->fp[0];
    int8_t *y = mbpi_ptr(c->g, op->out[0]);
    for (int64_t i = i0; i < i1;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(i1 - i));
        vint32m8_t v = __riscv_vfcvt_x_f_v_i32m8_rm(__riscv_vfdiv_vf_f32m8(__riscv_vle32_v_f32m8(x + i, vl), sc, vl), __RISCV_FRM_RNE, vl);
        v = __riscv_vmin_vx_i32m8(__riscv_vmax_vx_i32m8(v, (int)P(1), vl), (int)P(2), vl);
        __riscv_vse8_v_i8m2(y + i, __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(v, vl), vl), vl);
        i += (int64_t)vl;
    }
}
static void s8_dq_range(void *vc, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    const s8ectx *c = vc;
    mbpi_op *op = c->op;
    const int8_t *x = mbpi_ptr(c->g, op->in[0]);
    float *y = mbpi_ptr(c->g, op->out[0]);
    const float sc = (float)op->fp[0];
    for (int64_t i = i0; i < i1;) {
        size_t vl = __riscv_vsetvl_e8m2((size_t)(i1 - i));
        vfloat32m8_t f = __riscv_vfwcvt_f_x_v_f32m8(__riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(x + i, vl), vl), vl);
        __riscv_vse32_v_f32m8(y + i, __riscv_vfmul_vf_f32m8(f, sc, vl), vl);
        i += (int64_t)vl;
    }
}

int k3_s8_pw = 1;                  /* --s8-pw 0: no producer-side plane writes */
extern int k3_check_on;
void k3_s8_plan(mbpi_graph *g)
{
    if (!k3_s8 || !k3_s8_pw) return;
    for (int ci = 0; ci < g->n_ops; ci++) {
        mbpi_op *cop = &g->ops[ci];
        s8c *C = cop->kind == K_CONV_S8 && cop->impl == 1 ? cop->s8 : NULL;
        if (!C || C->nchw) continue;
        const int base = cop->in[0], boff = C->xoff;
        int cnt[64] = {0};
        if (C->nsl > 64) continue;
        for (int pi = 0; pi < ci; pi++) {
            mbpi_op *pop = &g->ops[pi];
            s8c *Pd = pop->kind == K_CONV_S8 && pop->impl == 1 ? pop->s8 : NULL;
            if (!Pd || pop->out[0] != base || Pd->nchw_out || Pd->npw >= 4 || Pd->OH != C->IH || Pd->OW != C->IW || Pd->ldo != C->ldx)
                continue;
            const int delta = Pd->ooff - boff;
            if (delta % Pd->TN || Pd->TKB != C->TKB) continue;
            const int n0 = delta < 0 ? -delta : 0, n1 = Pd->OC < C->IC - delta ? Pd->OC : C->IC - delta;
            if (n1 <= n0) continue;
            Pd->pw[Pd->npw].q = C->q; Pd->pw[Pd->npw].sstr = C->plen * C->TKB;
            Pd->pw[Pd->npw].pstr = (size_t)C->nsl * C->plen * C->TKB; Pd->pw[Pd->npw].S = C->S;
            Pd->pw[Pd->npw].PH = C->PH; Pd->pw[Pd->npw].PW = C->PW; Pd->pw[Pd->npw].Wq = C->Wq;
            Pd->pw[Pd->npw].n0 = n0; Pd->pw[Pd->npw].n1 = n1; Pd->pw[Pd->npw].delta = delta;
            Pd->npw++;
            for (int n = n0; n < n1; n++) cnt[(n + delta) / C->TKB]++;
        }
        int all = 1;
        for (int sl = 0; sl < C->nsl; sl++) all &= cnt[sl] == (C->IC - sl * C->TKB < C->TKB ? C->IC - sl * C->TKB : C->TKB);
        C->in_skip = all;
        if (!all) {
            C->cov = calloc((size_t)C->nsl, 1);
            for (int sl = 0; sl < C->nsl; sl++) C->cov[sl] = C->IC % C->TKB == 0 && cnt[sl] == C->TKB;
        }
    }
    for (int pi = 0; pi < g->n_ops && !k3_check_on; pi++) {
        mbpi_op *pop = &g->ops[pi];
        s8c *Pd = pop->kind == K_CONV_S8 && pop->impl == 1 ? pop->s8 : NULL;
        if (!Pd || !Pd->npw || Pd->ooff || Pd->ldo != Pd->OC) continue;
        const int t = pop->out[0];
        int ok = 1;
        for (int q = 0; q < g->n_out; q++) ok &= g->outputs[q] != t;
        for (int k = 0; k < g->n_ops && ok; k++)
            for (int q = 0; q < g->ops[k].nin && ok; q++)
                if (g->ops[k].in[q] == t)
                    ok = g->ops[k].kind == K_CONV_S8 && g->ops[k].impl == 1 && ((s8c *)g->ops[k].s8)->in_skip;
        Pd->nonhwc = ok;
    }
}

int k3_s8_prepare(mbpi_graph *g, mbpi_op *op)
{
    if (!k3_s8) return 0;
    switch (op->kind) {
    case K_CONV_S8: return s8c_prepare(g, op);
    case K_ADD_S8: op->prep.npad = P(3) ? 0 : s8_add_verify(op); return 1;
    case K_MAP_S8: case K_CAT_S8: case K_MAXPOOL_S8: case K_UPS_S8: case K_QIN_S8: case K_DQ_S8: return 1;
    default: return 0;
    }
}

void k3_s8_run(mbpi_graph *g, mbpi_op *op)
{
    s8ectx c = {g, op};
    int64_t n = 0, w = 0, grain = 1;
    mbpi_range_fn fn = NULL;
    switch (op->kind) {
    case K_CONV_S8: s8_conv_run(g, op); return;
    case K_MAP_S8: n = P(0); w = P(0) * P(1); fn = s8_map_range; break;
    case K_CAT_S8: { int64_t ct = 0; for (int j = 0; j < P(0); j++) ct += P(2 + j); n = P(1); w = n * ct; fn = s8_cat_range; break; }
    case K_ADD_S8: n = P(0); w = n * P(4) * 8; fn = s8_add_range; break;
    case K_UPS_S8: n = P(1); w = n * P(2) * P(3) * P(3) * P(0); fn = s8_ups_range; break;
    case K_QIN_S8: n = P(0); w = n * 8; fn = s8_qin_range; break;
    case K_DQ_S8: n = P(0); w = n; fn = s8_dq_range; break;
    case K_MAXPOOL_S8: n = P(3); w = P(3) * P(4) * P(0) * P(5) * P(6); fn = s8_pool_range; break;
    default: k3_s8_ref(g, op); return;
    }
    if (w < k3_par_min || mbpi_pool_size() == 1 || n < 2) fn(&c, 0, n, 0);
    else mbpi_parallel(n, grain, fn, &c);
}

void k3_s8_prof_dump(mbpi_graph *g)
{
    if (!getenv("K3_S8_PROF")) return;
    for (int i = 0; i < g->n_ops; i++) {
        const mbpi_op *op = &g->ops[i];
        if (op->kind != K_CONV_S8 || op->impl != 1) continue;
        const s8c *d = op->s8;
        if (!d || !d->ncall) continue;
        printf("S8PROF op %d IC %d %dx%d S %d out %dx%d N %d pw %d in_skip %d nonhwc %d in_us %.1f conv_us %.1f\n", i, d->IC,
               d->KH, d->KW, d->S, d->OH, d->OW, d->OC, d->npw, d->in_skip, d->nonhwc, d->t_in / 1e3 / d->ncall, d->t_cv / 1e3 / d->ncall);
    }
}
