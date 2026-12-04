/* k3_dconv: direct NHWC convolution on the K3 IME for the int8_mixed conv chains
 *     im2col (NHWC binary16 source, KH x KW > 1) -> quantize_rows_s8 (column factors 1) -> linear_dq_s8 (binary16 out)
 *     [-> silu, fused by kern_f16.c silu_try]
 * Both modes are opt-in numerics candidates (--dc 8 / --dc 16, off by default, off under --check); each is byte-exact
 * against its own scalar reference below (--dc-check 1 recomputes every direct conv with it and compares).
 *
 *   --dc 8  (W8A8, per-input-pixel activation scales): every input pixel p is quantised once with the reference's
 *           quantiser on its own channel vector (s_p = absmax_c |x_pc| / 127, q = roundf(x / s_p) clamped to +-127,
 *           i.e. kernel_quantize_rows_s8 with the pixel as the row) instead of once per output patch; the int8 weights
 *           and w_scale are the linear's. Per output: f = sum over taps (kh, kw order) of fmaf(s_p(tap), acc_tap, f)
 *           (acc_tap = the exact int32 IC dot product of the tap's pixel), y = f * w_scale (fp32) + bias (fp32).
 *           Every value's quantisation step is <= the reference's (the pixel absmax is <= the patch absmax); a 1 x 1
 *           conv would be the reference exactly (not routed here). A100 (tile 8x16x8) and X100 (4x8x4).
 *   --dc 16 (W8A16, A100 only): the binary16 activations are not quantised; the int8 weight integers (exact in
 *           binary16) are multiplied on the IME fp16 unit (vfwmadot, f7 0x4f, sliding forms f3 4 + slide; board probe
 *           k3_dconv microbench/imeprobe.c, fwprobe.c: tile 8x8x8, C = round_f32(C + exact sum of the 8 products) per
 *           instruction, binary16 subnormal A operands (|x| < 2^-14) read as 0, slides 1-3 = the row-slide of
 *           vs1|vs1+1), y = C * w_scale + bias. No activation quantisation (only the subnormal flush); the int8
 *           weights are unchanged.
 *
 * Data layout: the input map is copied (dc 16) or quantised (dc 8) into phase planes [S*S][slab][Hq x Wq + slack][TKB
 * bytes]: padded pixel (py, px) -> plane (py % S, px % S) at (py / S, px / S); a slab is the TKB bytes of one pixel's
 * channel chunk (int8: TKB channels; fp16: TKB / 2). Output pixel (h, w) is the flat position o = h Wq + w of the plane
 * grid (w >= OW: computed, not stored); tap (kh, kw) reads plane (kh % S, kw % S) at o + (kh / S) Wq + kw / S, so an
 * IME A tile (TM consecutive flat positions x one slab) is one unit-stride load, and the sliding vmadot1-3 /
 * vfwmadot1-3 read the next kw taps from the same register pair. Weights are packed once at load in the kernel's
 * iteration order. Borders of the planes stay zero (allocated zeroed, never written). */

#ifndef K3_NO_IME
#define DCW(f7, f3, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n\t"
#endif

int k3_dc = 0;              /* --dc 0 / 8 / 16 */
int k3_dc_check = 0;        /* --dc-check 1: every direct conv recomputed with the scalar reference and compared */
int k3_dc_cat = 1;           /* --dc-cat 0: no direct writes into catn outputs */
int k3_dc_nbmaj = 1;         /* --dc-nbmaj 0: units m-tile major (n-block minor) */
int k3_dc_nchw = 1;          /* --dc-nchw 0: stems read the NHWC transpose instead of its NCHW source */
int k3_dc_nchwim = 1;        /* (k1-vipl) --dc-nchwim 0: NCHW im2cols (stems with IC <= 4) stay on im2col + GEMM */
int k3_dc_1x1 = 1;          /* --dc-1x1 0: dc 16 leaves the 1 x 1 convs on the int8 GEMM */
int k3_dc_sl = 1;           /* --dc-sl 0: dc 16 without the sliding forms (one A load per tap; for A/B timing) */
int k3_dc_pw = 1;           /* (k3_m5) --dc-pw 0: no producer-side plane writes (dc 16) */
int k3_dc_vst = 0;          /* (k3_m5) --dc-vst 1: vector epilogue stores (A100 tiles; board d1: slower than the scalar copies for dc 16) */
const char *k3_dc_ops = NULL;   /* --dc-ops "i,j,...": only these linear op indices (default: every eligible chain) */
long k3_dc_bad = 0;

typedef struct {
    int mode;                   /* 8 or 16 */
    int IC, IH, IW, OH, OW, KH, KW, S, PH, PW, N, K;
    int TM, TKB, TN, NT, cs;    /* tile rows, slab bytes, n-tile columns, n-tiles per block, channels per slab */
    int nsl, np, Hq, Wq, nblk, mtiles, ord;
    size_t plen;                /* flat positions per plane slab (Hq Wq + slack) */
    uint8_t *q;                 /* planes [np][nsl][plen][TKB] */
    float *s;                   /* dc 8: scales [np][plen][TN] (each pixel's s_p TN times; 0 on the border) */
    uint8_t *wp;                /* packed weights */
    float *wsp, *bip;           /* [nblk][NT][TM x TN] column patterns of w_scale / bias (bias 0 when absent) */
    const int8_t *w8;           /* the linear's weights [N][K], K in (kh, kw, ic) order (nhwc_ir) */
    const float *ws, *bias;
    int xt, yt, silu, relu;     /* input tensor, output tensor (the activation's when fused), silu / relu fused */
    int lin;                    /* the linear op's index */
    int ldx, xoff;              /* input pixel stride / channel offset (a catn buffer read in place), else IC / 0 */
    int ldo, ooff;              /* output row stride / channel offset (a catn's buffer when the conv writes its slice
                                   directly, --dc-cat), else N / 0 */
    int nchw;                   /* 1: xt is the NCHW source of a skipped transpose (stems, IC <= 4): read channel planes */
    int kcm;                    /* (k1-vipl) 1: the linear's K columns in (ic, kh, kw) order (an NCHW im2col, IC <= 4) */
    int span_lo, span_hi;       /* (A43c, mb-interp mm --dc-mix) ops lo..hi form this conv's chain in the dc copy (skipped stem
                                   transpose / im2col / quantize, the conv, its fused activation, a catn written in place
                                   and the C2f slices / readers of that catn buffer): a cut before op j, lo < j <= hi, splits
                                   it, so an int8 <-> dc hand-off there is unsafe */
    /* (k3_m5, --dc-pw, dc 16) producer-side plane layout: this conv's epilogue also writes its 16-byte channel chunks
     * into the input planes of up to 4 direct-conv consumers (producer channel n -> consumer channel n + delta);
     * a consumer skips those slabs in its input pass (in_skip: all of them, no input pass); nonhwc: every reader of the
     * output is such a fully covered consumer, so the NHWC store is skipped (never under --dc-check: dc_ref reads it) */
    int npw;
    struct { uint8_t *q; size_t sstr, pstr; int S, PH, PW, Wq, n0, n1, delta; } pw[4];
    int nonhwc, in_skip;
    uint8_t *slab_cov;
    uint64_t t_in, t_cv, ncall; /* K3_DC_PROF: ns in the input pass / the conv + epilogue, calls */
} dc_d;

static inline int dc_plane(const dc_d *d, int kh, int kw) { return (kh % d->S) * d->S + (kw % d->S); }
static inline int dc_off(const dc_d *d, int kh, int kw) { return (kh / d->S) * d->Wq + kw / d->S; }
/* weight column of tap t, input channel ic: NHWC im2col (kh, kw, ic); NCHW im2col (ic, kh, kw) (k1-vipl stems) */
static inline size_t dc_wk(const dc_d *d, int t, int ic) { return d->kcm ? (size_t)ic * d->KH * d->KW + t : (size_t)t * d->IC + ic; }

/* ---- plan: eligible chains -> descriptors (called after every op is prepared, on the main pool's thread) */
static int dc_listed(int i)
{
    if (!k3_dc_ops) return 1;
    for (const char *p = k3_dc_ops; *p;) {
        if (atoi(p) == i) return 1;
        while (*p && *p != ',') p++;
        if (*p) p++;
    }
    return 0;
}

#ifndef K3_NO_IME
/* (k3_m5) producer-side plane layout for dc 16: link every direct conv C (not an NCHW stem) to the direct convs P whose
 * output channels it reads (the same tensor, or the source of a channel-slice strided copy it reads), 8-channel aligned:
 * P's epilogue writes those chunks into C's planes too. Byte-identical: the same binary16 bits land where C's input pass
 * would copy them (planes keep their zero borders). */
static int dc_chslice(mbpi_graph *g, const mbpi_op *sc, int *src, int *coff, int *pix)
{
    if (sc->kind != K_STRIDED_COPY || sc->nout != 1 || sc->impl != 5) return 0;
    const int64_t *dd = sc->ip + 1, *ss = sc->ip + 7;
    if (dd[0] * dd[1] * dd[2] * dd[3] != 1 || ss[5] != 1 || ss[4] < dd[5]) return 0;
    if (sc->ip[0] < 0 || sc->ip[0] + dd[5] > ss[4]) return 0;
    if (g->t[sc->in[0]].dtype != DT_F16 || g->t[sc->in[0]].nelem != dd[4] * ss[4]) return 0;
    *src = sc->in[0]; *coff = (int)sc->ip[0]; *pix = (int)dd[4];
    (void)ss;
    return (int)dd[5];
}
static void dc_pw_plan(mbpi_graph *g)
{
    for (int ci = 0; ci < g->n_ops; ci++) {
        dc_d *C = g->ops[ci].dc;
        if (!C || C->mode != 16 || C->nchw || C->IC % 8) continue;
        int base = C->xt, boff = C->xoff;
        if (C->ldx == C->IC && !C->xoff) {         /* see through a channel-slice copy of a direct conv's output */
            for (int j = 0; j < ci; j++) {
                const mbpi_op *sc = &g->ops[j];
                if (sc->nout != 1 || sc->out[0] != C->xt) continue;
                int src, coff, pix;
                const int cc = dc_chslice(g, sc, &src, &coff, &pix);
                if (cc == C->IC && pix == C->IH * C->IW) { base = src; boff = coff; }
                break;
            }
        }
        uint8_t *cov = calloc((size_t)C->nsl, 1);
        int ncov = 0;
        for (int pi = 0; pi < ci; pi++) {
            dc_d *P = g->ops[pi].dc;
            if (!P || P->mode != 16 || P->yt != base || P->npw >= 4 || P->OH != C->IH || P->OW != C->IW) continue;
            const int delta = P->ooff - boff;      /* producer channel n -> consumer channel n + delta */
            if (delta % 8) continue;
            const int n0 = delta < 0 ? -delta : 0, n1 = P->N < C->IC - delta ? P->N : C->IC - delta;
            if (n1 <= n0) continue;
            P->pw[P->npw++] = (typeof(P->pw[0])){C->q, C->plen * C->TKB, (size_t)C->nsl * C->plen * C->TKB, C->S, C->PH,
                                                 C->PW, C->Wq, n0, n1, delta};
            for (int n = n0; n < n1; n += 8) if (!cov[(n + delta) / 8]) { cov[(n + delta) / 8] = 1; ncov++; }
        }
        if (ncov) { C->slab_cov = cov; C->in_skip = ncov == C->nsl; } else free(cov);
    }
    /* NHWC store skipped when every reader of the output is a fully covered direct conv's (skipped) im2col */
    for (int pi = 0; pi < g->n_ops && !k3_dc_check; pi++) {
        dc_d *P = g->ops[pi].dc;
        if (!P || !P->npw || P->ldo != P->N || P->ooff) continue;
        int ok = 1;
        for (int q = 0; q < g->n_out; q++) ok &= g->outputs[q] != P->yt;
        for (int k = 0; k < g->n_ops && ok; k++)
            for (int q = 0; q < g->ops[k].nin && ok; q++) {
                if (g->ops[k].in[q] != P->yt) continue;
                const dc_d *C = k + 2 < g->n_ops ? g->ops[k + 2].dc : NULL;
                ok = g->ops[k].kind == K_IM2COL && g->ops[k].dcskip && C && C->xt == P->yt && C->in_skip;
            }
        for (int t = 0; t < g->n_tensors && ok; t++) ok = !(g->t[t].kind == TK_ALIAS && g->t[t].a == P->yt);
        P->nonhwc = ok;
    }
}
#endif

int k3_dc_plan(mbpi_graph *g)
{
#ifdef K3_NO_IME
    (void)g; return 0;
#else
    const int vb = (int)__riscv_vlenb();
    if (vb != 128 && vb != 32) return 0;
    if (k3_dc == 16 && vb != 128) return 0;         /* vfwmadot: A100 only */
    int n = 0;
    for (int i = 0; i + 2 < g->n_ops; i++) {
        mbpi_op *im = &g->ops[i], *qo = &g->ops[i + 1], *op = &g->ops[i + 2];
        if (im->kind != K_IM2COL || qo->kind != K_QUANTIZE_ROWS_S8 || op->kind != K_LINEAR_DQ_S8) continue;
        if (op->impl == 0 || op->nout != 1 || op->cl != 0 || im->cl != 0 || op->dconv) continue;
        if (op->in[0] != qo->out[0] || op->in[1] != qo->out[1] || qo->in[0] != im->out[0]) continue;
        if (!dc_listed(i + 2)) continue;
        const int64_t *ip = im->ip;
        /* (k1-vipl) an NCHW im2col (ip[13] 0: NCHW source, (ic, kh, kw) columns) is taken for IC <= 4 (stems): the input
         * pass reads the source's channel planes, the weights are packed from (ic, kh, kw) columns */
        if (!(ip[13] == 1 || (ip[13] == 0 && ip[0] <= 4 && k3_dc_nchwim)) || ip[11] != 1 || ip[12] != 1 || ip[7] != ip[8] || ip[7] < 1 || ip[7] > 2) continue;
        if ((ip[5] * ip[6] < 2 && !(k3_dc == 16 && k3_dc_1x1)) || ip[5] > 7 || ip[6] > 7) continue;
        if (g->t[im->in[0]].dtype != DT_F16 || g->t[op->out[0]].dtype != DT_F16) continue;
        if (op->ip[1] != ip[0] * ip[5] * ip[6] || op->ip[0] != ip[3] * ip[4] || op->ip[2] % (vb == 128 ? 8 : 4)) continue;
        if (qo->nin > 1) {                          /* column factors must all be 1 */
            const mbpi_tensor *ct = &g->t[qo->in[1]];
            if (ct->kind != TK_CONST || ct->dtype != DT_F32) continue;
            int ones = 1;
            for (int64_t k = 0; k < ct->nelem; k++) ones &= ((const float *)ct->data)[k] == 1.0f;
            if (!ones) continue;
        }
        dc_d *d = calloc(1, sizeof(dc_d));
        d->mode = k3_dc;
        d->IC = (int)ip[0]; d->IH = (int)ip[1]; d->IW = (int)ip[2]; d->OH = (int)ip[3]; d->OW = (int)ip[4];
        d->KH = (int)ip[5]; d->KW = (int)ip[6]; d->S = (int)ip[7]; d->PH = (int)ip[9]; d->PW = (int)ip[10];
        d->N = (int)op->ip[2]; d->K = (int)op->ip[1];
        if (d->OH != (d->IH + 2 * d->PH - d->KH) / d->S + 1 || d->OW != (d->IW + 2 * d->PW - d->KW) / d->S + 1) { free(d); continue; }
        d->TM = vb == 128 ? 8 : 4; d->TKB = vb == 128 ? 16 : 8; d->TN = vb == 128 ? 8 : 4; d->NT = 4;
        d->cs = d->mode == 16 ? d->TKB / 2 : d->TKB;
        d->nsl = (d->IC + d->cs - 1) / d->cs;
        d->np = d->S * d->S;
        const int Hp = d->IH + 2 * d->PH, Wp = d->IW + 2 * d->PW;
        d->Wq = (Wp + d->S - 1) / d->S;
        d->Hq = (Hp + d->S - 1) / d->S;
        d->mtiles = (d->OH * d->Wq + d->TM - 1) / d->TM;
        d->mtiles += d->mtiles & 1;                 /* dc 16 runs m-tile pairs */
        d->plen = (size_t)d->Hq * d->Wq + (size_t)d->mtiles * d->TM + 4 * d->TM + (size_t)d->Wq * 4;
        d->nblk = (d->N + d->NT * d->TN - 1) / (d->NT * d->TN);
        d->ord = d->mode == 16 && k3_dc_sl && d->KW == 3 ? 1 : 0;   /* 1: (kh, slab, kw) with slides */
        d->q = xalloc((size_t)d->np * d->nsl * d->plen * d->TKB);
        if (d->mode == 8) d->s = xalloc(sizeof(float) * (size_t)d->np * d->plen * d->TN);
        d->w8 = op->wp[0]; d->bias = op->wp[1]; d->ws = op->wp[2];
        d->kcm = ip[13] == 0;
        /* weights: dc 8 [nb][tap][slab][NT][TN][TKB] int8; dc 16 ord 1 [nb][kh][slab][kw][NT][TN][8] fp16, ord 0
         * [nb][tap][slab][NT][TN][8] fp16 */
        const int T = d->KH * d->KW, tile = d->TN * d->TKB;
        d->wp = xalloc((size_t)d->nblk * T * d->nsl * d->NT * tile);
        uint8_t *wpp = d->wp;
        for (int nb = 0; nb < d->nblk; nb++)
            for (int a = 0; a < (d->ord ? d->KH : T); a++)
                for (int sl = 0; sl < d->nsl; sl++)
                    for (int b = 0; b < (d->ord ? d->KW : 1); b++) {
                        const int t = d->ord ? a * d->KW + b : a;
                        for (int nt = 0; nt < d->NT; nt++, wpp += tile)
                            for (int c = 0; c < d->TN; c++) {
                                const int nn = (nb * d->NT + nt) * d->TN + c;
                                for (int k = 0; k < d->cs; k++) {
                                    const int ic = sl * d->cs + k;
                                    const int8_t w = (nn < d->N && ic < d->IC) ? d->w8[(size_t)nn * d->K + dc_wk(d, t, ic)] : 0;
                                    if (d->mode == 8) ((int8_t *)wpp)[c * d->TKB + k] = w;
                                    else ((h16 *)wpp)[c * d->cs + k] = (h16)(float)w;
                                }
                            }
                    }
        const int tsz = d->TM * d->TN;
        d->wsp = xalloc(sizeof(float) * (size_t)d->nblk * d->NT * tsz);
        d->bip = xalloc(sizeof(float) * (size_t)d->nblk * d->NT * tsz);
        for (int t = 0; t < d->nblk * d->NT; t++)
            for (int e = 0; e < tsz; e++) {
                const int nn = t * d->TN + e % d->TN;
                d->wsp[(size_t)t * tsz + e] = nn < d->N ? d->ws[nn] : 0.0f;
                d->bip[(size_t)t * tsz + e] = nn < d->N && d->bias ? d->bias[nn] : 0.0f;
            }
        d->xt = im->in[0];
        if (d->kcm) { d->nchw = 1; d->span_lo = i; }   /* (k1-vipl) the im2col's own source is NCHW: channel planes */
        /* (stems) the input is an NCHW -> NHWC transpose (nhwc_ir to_nhwc) read only by this im2col: read the NCHW
         * source's channel planes in the input pass and skip the transpose */
        if (d->IC <= 4 && k3_dc_nchw && !d->kcm) {
            for (int j = 0; j < i; j++) {
                mbpi_op *tp = &g->ops[j];
                if (tp->kind != K_STRIDED_COPY || tp->nout != 1 || tp->out[0] != d->xt || tp->impl == 2) continue;
                const int64_t *dd = tp->ip + 1, *ss = tp->ip + 7, HW = (int64_t)d->IH * d->IW;
                if (tp->ip[0] != 0 || dd[0] * dd[1] * dd[2] * dd[3] != 1 || dd[4] != HW || dd[5] != d->IC || ss[4] != 1 || ss[5] != HW) break;
                if (g->t[tp->in[0]].dtype != DT_F16 || g->t[tp->in[0]].nelem != HW * d->IC) break;
                int other = 0;
                for (int k = 0; k < g->n_ops; k++)
                    for (int q = 0; q < g->ops[k].nin; q++) other |= k != i && g->ops[k].in[q] == d->xt;
                for (int q = 0; q < g->n_out; q++) other |= g->outputs[q] == d->xt;
                if (other) break;
                d->xt = tp->in[0];
                d->nchw = 1;
                tp->impl = 2; tp->dcskip = 1;
                d->span_lo = j;
                break;
            }
        }
        /* a fused activation of the GEMM (kern_f16.c relu_try / silu_try: the activation op is skipped and the GEMM writes
         * its output): the direct conv applies it too and writes the activation's output */
        d->silu = op->relu_to > 0 && g->ops[op->relu_to].kind == K_SILU;
        d->relu = op->relu_to > 0 && g->ops[op->relu_to].kind == K_RELU;
        if (op->relu_to > 0 && !d->silu && !d->relu) { free(d->q); free(d->s); free(d->wp); free(d->wsp); free(d->bip); free(d); continue; }
        d->yt = op->relu_to > 0 ? g->ops[op->relu_to].out[0] : op->out[0];
        d->lin = i + 2;
        d->ldo = d->N; d->ooff = 0; d->ldx = d->IC; d->xoff = 0;
        d->span_lo = i; d->span_hi = op->relu_to > i + 2 ? op->relu_to : i + 2;
        op->dc = d;
        im->impl = 2; im->dcskip = 1;               /* im2col + quantize skipped */
        qo->impl = 2; qo->dcskip = 1;
        n++;
    }
    /* (--dc-cat) a direct conv whose output is read only by an NHWC catn (inner 1) writes its slice of the catn's
     * output (row stride C_total, channel offset) and the catn skips that input (bit j of ip[K3_IP_CATSKIP]); the
     * same bytes land in the same place: byte-identical */
    for (int i = 0; k3_dc_cat && i < g->n_ops; i++) {
        mbpi_op *ct = &g->ops[i];
        if (ct->kind != K_CATN || ct->impl == 0 || ct->ip[2] != 1 || ct->ip[0] > 16) continue;
        int64_t ctot = 0, coff = 0;
        for (int j = 0; j < ct->ip[0]; j++) ctot += ct->ip[3 + j];
        for (int j = 0; j < ct->ip[0]; coff += ct->ip[3 + j], j++) {
            const int t = ct->in[j];
            dc_d *d = NULL;
            for (int k = 0; k < g->n_ops && !d; k++) if (g->ops[k].dc && ((dc_d *)g->ops[k].dc)->yt == t) d = g->ops[k].dc;
            if (!d || d->ldo != d->N || ct->ip[3 + j] != d->N || g->t[ct->out[0]].dtype != DT_F16) continue;
            int other = 0;
            for (int k = 0; k < g->n_ops; k++)
                for (int q = 0; q < g->ops[k].nin; q++) other |= k != i && g->ops[k].in[q] == t;
            for (int q = 0; q < g->n_out; q++) other |= g->outputs[q] == t;
            for (int q = 0; q < ct->nin; q++) other |= q != j && ct->in[q] == t;
            if (other) continue;
            d->yt = ct->out[0]; d->ldo = (int)ctot; d->ooff = (int)coff;
            ct->ip[K3_IP_CATSKIP] |= (int64_t)1 << j;
            if (d->span_hi < i) d->span_hi = i;
        }
        /* (C2f) the catn's first two inputs are the two row slices (strided copies) of one direct conv's output T, in
         * order and covering T: the conv writes T into the catn's first channels, the first slice (read only by the
         * catn) is skipped, the second reads the catn buffer at row stride C_total; byte-identical */
        if (ct->ip[0] >= 2 && !(ct->ip[K3_IP_CATSKIP] & 3)) {
            mbpi_op *sa = NULL, *sb = NULL;
            for (int k = 0; k < i; k++) {
                if (g->ops[k].kind != K_STRIDED_COPY || g->ops[k].nout != 1) continue;
                if (g->ops[k].out[0] == ct->in[0]) sa = &g->ops[k];
                if (g->ops[k].out[0] == ct->in[1]) sb = &g->ops[k];
            }
            if (!sa || !sb || sa->in[0] != sb->in[0] || sa->impl != 5 || sb->impl != 5) continue;
            const int64_t *da = sa->ip + 1, *ssa = sa->ip + 7, *db = sb->ip + 1, *ssb = sb->ip + 7;
            const int T = sa->in[0];
            const int64_t c0 = ct->ip[3], c1 = ct->ip[4];
            if (da[0] * da[1] * da[2] * da[3] != 1 || db[0] * db[1] * db[2] * db[3] != 1 || ssa[5] != 1 || ssb[5] != 1) continue;
            if (sa->ip[0] != 0 || sb->ip[0] != c0 || da[5] != c0 || db[5] != c1 || ssa[4] != c0 + c1 || ssb[4] != c0 + c1) continue;
            dc_d *d = NULL;
            for (int k = 0; k < g->n_ops && !d; k++) if (g->ops[k].dc && ((dc_d *)g->ops[k].dc)->yt == T) d = g->ops[k].dc;
            if (!d || d->ldo != d->N || d->N != c0 + c1 || da[4] != (int64_t)d->OH * d->OW) continue;
            int other = 0, a_other = 0;
            for (int k = 0; k < g->n_ops; k++)
                for (int q = 0; q < g->ops[k].nin; q++) {
                    other |= g->ops[k].in[q] == T && &g->ops[k] != sa && &g->ops[k] != sb;
                    a_other |= g->ops[k].in[q] == sa->out[0] && &g->ops[k] != ct;
                }
            for (int q = 0; q < g->n_out; q++) other |= g->outputs[q] == T || g->outputs[q] == sa->out[0] || g->outputs[q] == sb->out[0];
            if (other) continue;
            d->yt = ct->out[0]; d->ldo = (int)ctot; d->ooff = 0;
            if (d->span_hi < i) d->span_hi = i;
            sb->in[0] = ct->out[0]; sb->ip[7 + 4] = ctot;
            if (a_other) { sa->in[0] = ct->out[0]; sa->ip[7 + 4] = ctot; } else { sa->impl = 2; sa->dcskip = 1; }
            ct->ip[K3_IP_CATSKIP] |= 3;
            /* the second slice read only by the catn and by direct convs (input pass): those read the catn buffer at
             * pixel stride C_total, channel offset c0, and the slice copy is skipped */
            int b_ok = 1;
            for (int k = 0; k < g->n_ops && b_ok; k++)
                for (int q = 0; q < g->ops[k].nin; q++) {
                    if (g->ops[k].in[q] != sb->out[0] || &g->ops[k] == ct) continue;
                    const mbpi_op *c2 = &g->ops[k];       /* must be the (skipped) im2col of a direct conv */
                    int isdc = 0;
                    if (c2->kind == K_IM2COL && c2->impl == 2 && k + 2 < g->n_ops && g->ops[k + 2].dc) {
                        const dc_d *dd = g->ops[k + 2].dc;
                        isdc = dd->xt == sb->out[0] && !dd->nchw;
                    }
                    if (!isdc) b_ok = 0;
                }
            if (b_ok) {
                for (int k = 0; k + 2 < g->n_ops; k++) {
                    dc_d *dd = g->ops[k + 2].dc;
                    if (g->ops[k].kind == K_IM2COL && dd && dd->xt == sb->out[0]) {
                        dd->xt = ct->out[0]; dd->ldx = (int)ctot; dd->xoff = (int)c0;
                        /* this reader of the catn buffer runs before or after the catn: the whole range from the
                         * writing conv to the later of the two is one chain */
                        const int far = k + 2 > i ? k + 2 : i;
                        if (d->span_hi < far) d->span_hi = far;
                        if (dd->span_lo > d->span_lo) dd->span_lo = d->span_lo;
                        if (dd->span_hi < far) dd->span_hi = far;
                    }
                }
                sb->impl = 2; sb->dcskip = 1;
            }
        }
    }
    if (k3_dc == 16 && k3_dc_pw) dc_pw_plan(g);
    return n;
#endif
}

#ifndef K3_NO_IME
/* ---- phase 1: the input map into the planes */
typedef struct { mbpi_graph *g; dc_d *d; const h16 *x; } dc_ctx;
/* per input row: pixel ix -> plane (py % S, px % S) at flat (py / S) Wq + px / S; the S column parities of a row
 * advance by TKB bytes every S pixels (no divisions per pixel) */
static void dc_in_range(void *vc, int64_t r0, int64_t r1, int wid)
{
    (void)wid;
    const dc_ctx *c = vc;
    const dc_d *d = c->d;
    const int IC = d->IC, S = d->S, TKB = d->TKB, cs = d->cs, nsl = d->nsl, IW = d->IW, TN = d->TN;
    const size_t sstr = d->plen * TKB, pstr = (size_t)nsl * sstr;
    float *fb = scratch(5, sizeof(float) * ((size_t)IW * IC + 64));
    int8_t *qb = scratch(6, (size_t)IW * nsl * cs + 64);
    float *sb = scratch(7, sizeof(float) * ((size_t)IW + 16));
    for (int64_t iy = r0; iy < r1; iy++) {
        const int py = (int)iy + d->PH;
        uint8_t *rowp[2];
        float *rows[2] = {NULL, NULL};
        for (int q = 0; q < S; q++) {                /* column parity q: first pixel ix with (ix + PW) % S == q */
            const int ix0 = ((q - d->PW) % S + S) % S, px0 = ix0 + d->PW, p = (py % S) * S + q;
            const size_t f0 = (size_t)(py / S) * d->Wq + px0 / S;
            rowp[q] = d->q + (size_t)p * pstr + f0 * TKB;
            if (d->mode == 8) rows[q] = d->s + ((size_t)p * d->plen + f0) * TN;
        }
        const h16 *xr = c->x + (size_t)iy * IW * d->ldx + d->xoff;
        if (d->nchw) {                              /* channel planes of the NCHW source, row iy */
            const size_t HW = (size_t)d->IH * IW;
            const uint16_t *c0 = (const uint16_t *)c->x + (size_t)iy * IW;
            if (d->mode == 16) {
                for (int ix = 0, q = d->PW % S; ix < IW; ix++, q = S == 1 ? 0 : q ^ 1) {
                    uint64_t lo = 0;
                    for (int k = 0; k < IC; k++) lo |= (uint64_t)c0[k * HW + ix] << (16 * k);
                    ((uint64_t *)rowp[q])[0] = lo; ((uint64_t *)rowp[q])[1] = 0;
                    rowp[q] += TKB;
                }
                continue;
            }
            /* dc 8: gather the pixel's channels, then the IC <= 4 path below */
            h16 *xg = (h16 *)scratch(3, sizeof(h16) * ((size_t)IW * IC + 16));
            for (int ix = 0; ix < IW; ix++) for (int k = 0; k < IC; k++) ((uint16_t *)xg)[ix * IC + k] = c0[k * HW + ix];
            xr = xg;
        }
        if (d->mode == 16) {
            for (int ix = 0, q = d->PW % S; ix < IW; ix++, q = S == 1 ? 0 : q ^ 1) {
                uint8_t *dst = rowp[q];
                rowp[q] += TKB;
                const h16 *xp = xr + (size_t)ix * d->ldx;
                if (IC % cs == 0) {
                    for (int sl = 0; sl < nsl; sl++) {
                        if (d->slab_cov && d->slab_cov[sl]) continue;      /* written by its producer (--dc-pw) */
                        const uint64_t *sp = (const uint64_t *)(xp + sl * cs);
                        uint64_t *dp = (uint64_t *)(dst + sl * sstr);
                        dp[0] = sp[0]; dp[1] = sp[1];
                    }
                } else if (IC < cs) {
                    const uint16_t *sp = (const uint16_t *)xp;
                    uint64_t lo = 0, hi = 0;
                    for (int k = 0; k < IC && k < 4; k++) lo |= (uint64_t)sp[k] << (16 * k);
                    for (int k = 4; k < IC; k++) hi |= (uint64_t)sp[k] << (16 * (k - 4));
                    ((uint64_t *)dst)[0] = lo; ((uint64_t *)dst)[1] = hi;
                } else {
                    h16 hb[1024 + 16] __attribute__((aligned(16)));
                    memset(hb, 0, sizeof(h16) * nsl * cs);
                    memcpy(hb, xp, sizeof(h16) * IC);
                    for (int sl = 0; sl < nsl; sl++) memcpy(dst + sl * sstr, hb + sl * cs, 16);
                }
            }
            continue;
        }
        /* dc 8: per pixel the reference quantiser's scale (scalar), x * (1 / s) in fp32 RNE for the whole row, then one
         * RMM conversion window over the row (k3_q8_rmm), then the slab scatter */
        if (IC <= 4) {
            for (int ix = 0; ix < IW; ix++) {
                const h16 *xp = xr + (size_t)ix * d->ldx;
                float amax = 0.0f;
                for (int k = 0; k < IC; k++) { const float v = fabsf((float)xp[k]); amax = v > amax ? v : amax; }
                const float s = amax > 0.0f ? amax / 127.0f : 1.0f, inv = 1.0f / s;
                sb[ix] = s;
                for (int k = 0; k < IC; k++) fb[(size_t)ix * IC + k] = (float)xp[k] * inv;
            }
        } else {
            for (int ix = 0; ix < IW; ix++) {
                const h16 *xp = xr + (size_t)ix * d->ldx;
                float amax = 0.0f;
                for (int k = 0; k < IC;) {
                    size_t vl = __riscv_vsetvl_e32m4(IC - k);
                    vfloat32m4_t v = ld16(xp + k, vl);
                    const float m = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(__riscv_vfabs_v_f32m4(v, vl), __riscv_vfmv_s_f_f32m1(0.0f, 1), vl));
                    amax = m > amax ? m : amax;
                    k += (int)vl;
                }
                const float s = amax > 0.0f ? amax / 127.0f : 1.0f, inv = 1.0f / s;
                sb[ix] = s;
                for (int k = 0; k < IC;) {
                    size_t vl = __riscv_vsetvl_e32m4(IC - k);
                    __riscv_vse32_v_f32m4(fb + (size_t)ix * IC + k, __riscv_vfmul_vf_f32m4(ld16(xp + k, vl), inv, vl), vl);
                    k += (int)vl;
                }
            }
        }
        const int pad = nsl * cs;                   /* q row with each pixel padded to nsl slabs */
        if (pad == IC) k3_q8_rmm(qb, fb, (int64_t)IW * IC);
        else {
            int8_t *qt = (int8_t *)scratch(4, (size_t)IW * IC + 64);
            k3_q8_rmm(qt, fb, (int64_t)IW * IC);
            for (int ix = 0; ix < IW; ix++) {
                memcpy(qb + (size_t)ix * pad, qt + (size_t)ix * IC, IC);
                memset(qb + (size_t)ix * pad + IC, 0, pad - IC);
            }
        }
        for (int ix = 0, q = d->PW % S; ix < IW; ix++, q = S == 1 ? 0 : q ^ 1) {
            uint8_t *dst = rowp[q];
            rowp[q] += TKB;
            const int8_t *qp = qb + (size_t)ix * pad;
            if (TKB == 16)
                for (int sl = 0; sl < nsl; sl++) {
                    const uint64_t *sp = (const uint64_t *)(qp + sl * 16);
                    uint64_t *dp = (uint64_t *)(dst + sl * sstr);
                    dp[0] = sp[0]; dp[1] = sp[1];
                }
            else
                for (int sl = 0; sl < nsl; sl++) *(uint64_t *)(dst + sl * sstr) = *(const uint64_t *)(qp + sl * 8);
            float *sd = rows[q];
            rows[q] += TN;
            for (int j = 0; j < TN; j++) sd[j] = sb[ix];
        }
    }
}

static int g_dc_dbg;
/* ---- epilogue: TM flat positions x NT n-tiles of fp32 values (IME C layout: [nt][TM][TN]) -> out rows */
static void dc_epi(const dc_d *d, h16 *y, float *fb, int o0, int nb)
{
    const int TM = d->TM, TN = d->TN, NT = d->NT, tsz = TM * TN, nl = (d->N - nb * NT * TN + TN - 1) / TN;
    const int n = (nl < NT ? nl : NT) * tsz;        /* live n-tiles only */
    const float *wsp = d->wsp + (size_t)nb * NT * tsz, *bip = d->bip + (size_t)nb * NT * tsz;
    h16 hb[256] __attribute__((aligned(64)));
    if (g_dc_dbg & 4) return;
    const int h0 = o0 / d->Wq;
    if (h0 >= d->OH) return;                        /* the whole m-tile is past the last output row */
    const int fast = d->silu && silu_fast_ok();
    for (int k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e32m4(n - k);
        vfloat32m4_t v = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(fb + k, vl), __riscv_vle32_v_f32m4(wsp + k, vl), vl);
        v = __riscv_vfadd_vv_f32m4(v, __riscv_vle32_v_f32m4(bip + k, vl), vl);
        if (d->relu) v = __riscv_vfmax_vf_f32m4(v, 0.0f, vl);   /* max(y, 0) before the rounding, as the GEMM's fused relu */
        if (d->silu && !(g_dc_dbg & 8)) {   /* the silu op's arithmetic on the binary16 value the GEMM would have stored */
            v = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vfncvt_f_f_w_f16m2(v, vl), vl);
            v = silu_vec(v, fast, vl);
        }
        st16(hb + k, v, vl);
        k += (int)vl;
    }
    if (g_dc_dbg & 16) return;
    const int ntl = nl < NT ? nl : NT;
    if (k3_dc_vst && TN == 8) {     /* (--dc-vst, k3_m5) runs of valid positions of one image row, vector stores */
        int h = h0, w = o0 - h0 * d->Wq;
        for (int i = 0; i < TM;) {
            if (w >= d->Wq) { w -= d->Wq; h++; }
            if (h >= d->OH) break;
            if (w >= d->OW) { const int sk = d->Wq - w; i += sk; w += sk; continue; }
            int n = d->OW - w;
            if (n > TM - i) n = TM - i;
            if (!d->nonhwc) {
                h16 *row = y + (size_t)(h * d->OW + w) * d->ldo + d->ooff;
                const size_t vl = __riscv_vsetvl_e64m1((size_t)n);
                for (int nt = 0; nt < ntl; nt++) {
                    const uint64_t *src = (const uint64_t *)(hb + nt * tsz + i * TN);
                    uint64_t *dst = (uint64_t *)(row + (nb * NT + nt) * TN);
                    __riscv_vsse64_v_u64m1(dst, (ptrdiff_t)d->ldo * 2, __riscv_vlse64_v_u64m1(src, 16, vl), vl);
                    __riscv_vsse64_v_u64m1(dst + 1, (ptrdiff_t)d->ldo * 2, __riscv_vlse64_v_u64m1(src + 1, 16, vl), vl);
                }
            }
            for (int p = 0; p < d->npw; p++) {
                const int S = d->pw[p].S, py = h + d->pw[p].PH;
                for (int par = 0; par < S; par++) {
                    const int i0 = S == 1 ? 0 : ((par - (w + d->pw[p].PW)) % 2 + 2) % 2;
                    const int cnt = S == 1 ? n : (n - i0 + 1) / 2;
                    if (cnt <= 0) continue;
                    const int px = w + i0 + d->pw[p].PW;
                    const int pl = S == 1 ? 0 : (py & 1) * 2 + (px & 1), fy = S == 1 ? py : py >> 1, fx = S == 1 ? px : px >> 1;
                    uint8_t *pb = d->pw[p].q + (size_t)pl * d->pw[p].pstr + ((size_t)fy * d->pw[p].Wq + fx) * 16;
                    for (int nt = 0; nt < ntl; nt++) {
                        const int n0 = (nb * NT + nt) * TN;
                        if (n0 < d->pw[p].n0 || n0 >= d->pw[p].n1) continue;
                        const uint8_t *src = (const uint8_t *)(hb + nt * tsz + (i + i0) * TN);
                        uint8_t *dst = pb + (size_t)((n0 + d->pw[p].delta) >> 3) * d->pw[p].sstr;
                        if (S == 1) {               /* contiguous 16-byte records on both sides */
                            const size_t vb = __riscv_vsetvl_e8m4((size_t)cnt * 16);
                            __riscv_vse8_v_u8m4(dst, __riscv_vle8_v_u8m4(src, vb), vb);
                        } else {
                            const size_t vl = __riscv_vsetvl_e64m1((size_t)cnt);
                            __riscv_vsse64_v_u64m1((uint64_t *)dst, 16, __riscv_vlse64_v_u64m1((const uint64_t *)src, 32, vl), vl);
                            __riscv_vsse64_v_u64m1((uint64_t *)(dst + 8), 16, __riscv_vlse64_v_u64m1((const uint64_t *)(src + 8), 32, vl), vl);
                        }
                    }
                }
            }
            i += n; w += n;
        }
        return;
    }
    for (int i = 0, h = h0, w = o0 - h0 * d->Wq; i < TM; i++, w++) {
        if (w == d->Wq) { w = 0; h++; }
        if (h >= d->OH || w >= d->OW) continue;
        if (!d->nonhwc) {
            h16 *row = y + (size_t)(h * d->OW + w) * d->ldo + d->ooff;
            for (int nt = 0; nt < ntl; nt++) {
                const int n0 = (nb * NT + nt) * TN;
                const h16 *src = hb + nt * tsz + i * TN;
                if (TN == 8) { ((uint64_t *)(row + n0))[0] = ((const uint64_t *)src)[0]; ((uint64_t *)(row + n0))[1] = ((const uint64_t *)src)[1]; }
                else *(uint64_t *)(row + n0) = *(const uint64_t *)src;
            }
        }
        for (int p = 0; p < d->npw; p++) {          /* (--dc-pw) the consumers' planes (dc 16: TN 8 = one slab) */
            const int py = h + d->pw[p].PH, px = w + d->pw[p].PW, S = d->pw[p].S;
            const int pl = S == 1 ? 0 : (py & 1) * 2 + (px & 1), fy = S == 1 ? py : py >> 1, fx = S == 1 ? px : px >> 1;
            uint8_t *pb = d->pw[p].q + (size_t)pl * d->pw[p].pstr + ((size_t)fy * d->pw[p].Wq + fx) * 16;
            for (int nt = 0; nt < ntl; nt++) {
                const int n0 = (nb * NT + nt) * TN;
                if (n0 < d->pw[p].n0 || n0 >= d->pw[p].n1) continue;
                const uint64_t *src = (const uint64_t *)(hb + nt * tsz + i * TN);
                uint64_t *dst = (uint64_t *)(pb + (size_t)((n0 + d->pw[p].delta) >> 3) * d->pw[p].sstr);
                dst[0] = src[0]; dst[1] = src[1];
            }
        }
    }
}

/* ---- dc 8 kernel: one m-tile x one n-block per unit; per tap: int32 accumulators over the slabs (vmadot),
 * then f += s_p(row) * float(acc) (vfmacc, fp32), taps in (kh, kw) order */
typedef struct { const uint8_t *a; const float *s; } dc_tap;
static void dc8_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    const dc_ctx *c = vc;
    const dc_d *d = c->d;
    const int T = d->KH * d->KW, nsl = d->nsl, TM = d->TM, TKB = d->TKB;
    const size_t sstr = d->plen * TKB, bstep = (size_t)d->NT * d->TN * TKB;
    float fb[256] __attribute__((aligned(64)));
    dc_tap tp[49];
    h16 *y = mbpi_ptr(c->g, d->yt);
    for (int64_t u = u0; u < u1; u++) {
        /* n-block major (--dc-nbmaj 1): a worker's contiguous units share an n-block, so its weights stay in L1 */
        const int64_t nm = d->mtiles;
        const int mt = k3_dc_nbmaj ? (int)(u % nm) : (int)(u / d->nblk), nb = k3_dc_nbmaj ? (int)(u / nm) : (int)(u % d->nblk), o0 = mt * TM;
        for (int kh = 0, t = 0; kh < d->KH; kh++)
            for (int kw = 0; kw < d->KW; kw++, t++) {
                const int p = dc_plane(d, kh, kw);
                const size_t f = (size_t)o0 + dc_off(d, kh, kw);
                tp[t].a = d->q + (size_t)p * nsl * sstr + f * TKB;
                tp[t].s = d->s + ((size_t)p * d->plen + f) * d->TN;
            }
        const uint8_t *bp = d->wp + (size_t)nb * T * nsl * bstep;
        long nt_ = T;
        const dc_tap *tq = tp;
        __asm__ volatile(
            "vsetvli t0, zero, e32, m8, ta, ma\n\t vmv.v.i v24, 0\n\t"
            "1:\n\t ld a4, 0(%[tq])\n\t ld a5, 8(%[tq])\n\t addi %[tq], %[tq], 16\n\t"
            "vsetvli t0, zero, e32, m8, ta, ma\n\t vmv.v.i v8, 0\n\t mv a6, %[nsl]\n\t vsetvli t0, zero, e8, m1, ta, ma\n\t"
            "2:\n\t vl1re8.v v2, (a4)\n\t vl4re8.v v4, (%[bp])\n\t"
            DCW(0x71, 3, 8, 2, 4) DCW(0x71, 3, 10, 2, 5) DCW(0x71, 3, 12, 2, 6) DCW(0x71, 3, 14, 2, 7)
            "add a4, a4, %[sstr]\n\t add %[bp], %[bp], %[bstep]\n\t addi a6, a6, -1\n\t bnez a6, 2b\n\t"
            "vsetvli t0, zero, e32, m8, ta, ma\n\t vfcvt.f.x.v v16, v8\n\t"
            "vsetvli t0, zero, e32, m2, ta, ma\n\t vle32.v v0, (a5)\n\t"
            "vfmacc.vv v24, v0, v16\n\t vfmacc.vv v26, v0, v18\n\t vfmacc.vv v28, v0, v20\n\t vfmacc.vv v30, v0, v22\n\t"
            "addi %[nt], %[nt], -1\n\t bnez %[nt], 1b\n\t"
            "vsetvli t0, zero, e32, m8, ta, ma\n\t vse32.v v24, (%[fb])\n\t"
            : [tq] "+r"(tq), [bp] "+r"(bp), [nt] "+r"(nt_)
            : [nsl] "r"((long)nsl), [sstr] "r"(sstr), [bstep] "r"(bstep), [fb] "r"(fb)
            : "t0", "a4", "a5", "a6", "memory", "v0", "v1", "v2", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31");
        dc_epi(d, y, fb, o0, nb);
    }
}

/* ---- dc 16 kernel (A100): two m-tiles x one n-block per unit, fp32 accumulators on the IME across every tap and slab.
 * ord 1 (KW 3): per (kh, slab) the A pairs are loaded once and the three kw taps use slides (S 1: slides 0 / 1 / 2 of
 * plane 0; S 2: kw 0 slide 0 and kw 2 slide 1 of the even-column plane, kw 1 slide 0 of the odd one); ord 0: one
 * A load per (tap, slab), slide 0. Accumulators: (mt, nt) -> v8 + 2 (4 mt + nt); A pairs v24 / v26 (plane a, m-tiles 0 /
 * 1), v28 / v30 (plane b). */
#define FW8(sl, a0, a1, b0, b1, b2, b3)                                                                            \
    DCW(0x4f, sl, 8, a0, b0) DCW(0x4f, sl, 10, a0, b1) DCW(0x4f, sl, 12, a0, b2) DCW(0x4f, sl, 14, a0, b3)          \
    DCW(0x4f, sl, 16, a1, b0) DCW(0x4f, sl, 18, a1, b1) DCW(0x4f, sl, 20, a1, b2) DCW(0x4f, sl, 22, a1, b3)
/* whole-register loads (vl1re8 / vl2re8 / vl4re8 ignore vtype), so vtype stays e16 m1 for the vfwmadots: no vsetvli in
 * the step loop (k3_dconv d9; the A100 pays for vsetvli switches between dependent ops) */
#define LDB "vl4re8.v v4, (%[bp])\n\t add %[bp], %[bp], %[bstep]\n\t"
__attribute__((optimize("no-tree-vectorize"))) static void dc16_range(void *vc, int64_t u0, int64_t u1, int wid)
{
    (void)wid;
    const dc_ctx *c = vc;
    const dc_d *d = c->d;
    const int nsl = d->nsl, TM = d->TM, TKB = d->TKB, T = d->KH * d->KW;
    const size_t sstr = d->plen * TKB, bstep = (size_t)d->NT * d->TN * TKB, mtb = (size_t)TM * TKB;
    float fb[512] __attribute__((aligned(64)));
    h16 *y = mbpi_ptr(c->g, d->yt);
    const uint8_t *ab[49];
    for (int64_t u = u0; u < u1; u++) {
        const int64_t np2 = d->mtiles / 2;
        const int mp = k3_dc_nbmaj ? (int)(u % np2) : (int)(u / d->nblk), nb = k3_dc_nbmaj ? (int)(u / np2) : (int)(u % d->nblk), o0 = mp * 2 * TM;
        const uint8_t *bp = d->wp + (size_t)nb * T * nsl * bstep;
        __asm__ volatile("vsetvli t0, zero, e32, m8, ta, ma\n\t vmv.v.i v8, 0\n\t vmv.v.i v16, 0\n\t vsetvli t0, zero, e16, m1, ta, ma" ::: "t0", "v8", "v9", "v10",
                         "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
        if (d->ord && d->S == 1) {
            for (int kh = 0; kh < d->KH; kh++) {
                const uint8_t *a = d->q + ((size_t)o0 + (size_t)kh * d->Wq) * TKB;
                for (int sl = 0; sl < nsl; sl++, a += sstr)
                    __asm__ volatile(
                        "vl2re8.v v24, (%[a])\n\t add t1, %[a], %[mtb]\n\t vl2re8.v v26, (t1)\n\t"
                        LDB FW8(4, 24, 26, 4, 5, 6, 7) LDB FW8(5, 24, 26, 4, 5, 6, 7) LDB FW8(6, 24, 26, 4, 5, 6, 7)
                        : [bp] "+r"(bp)
                        : [a] "r"(a), [mtb] "r"(mtb), [bstep] "r"(bstep)
                        : "t0", "t1", "memory", "v4", "v5", "v6", "v7", "v24", "v25", "v26", "v27");
            }
        } else if (d->ord && d->S == 2) {
            for (int kh = 0; kh < d->KH; kh++) {
                const size_t f = (size_t)o0 + (size_t)(kh / 2) * d->Wq;
                const uint8_t *ae = d->q + ((size_t)((kh % 2) * 2) * nsl * sstr) + f * TKB;
                const uint8_t *ao = ae + (size_t)nsl * sstr;
                for (int sl = 0; sl < nsl; sl++, ae += sstr, ao += sstr)
                    __asm__ volatile(
                        "vl2re8.v v24, (%[ae])\n\t add t1, %[ae], %[mtb]\n\t vl2re8.v v26, (t1)\n\t"
                        "vl2re8.v v28, (%[ao])\n\t add t1, %[ao], %[mtb]\n\t vl2re8.v v30, (t1)\n\t"
                        LDB FW8(4, 24, 26, 4, 5, 6, 7) LDB FW8(4, 28, 30, 4, 5, 6, 7) LDB FW8(5, 24, 26, 4, 5, 6, 7)
                        : [bp] "+r"(bp)
                        : [ae] "r"(ae), [ao] "r"(ao), [mtb] "r"(mtb), [bstep] "r"(bstep)
                        : "t0", "t1", "memory", "v4", "v5", "v6", "v7", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
            }
        } else {
            for (int kh = 0, t = 0; kh < d->KH; kh++)
                for (int kw = 0; kw < d->KW; kw++, t++)
                    ab[t] = d->q + (size_t)dc_plane(d, kh, kw) * nsl * sstr + ((size_t)o0 + dc_off(d, kh, kw)) * TKB;
            for (int t = 0; t < T; t++) {
                const uint8_t *a = ab[t];
                for (int sl = 0; sl < nsl; sl++, a += sstr)
                    __asm__ volatile(
                        "vl1re8.v v24, (%[a])\n\t add t1, %[a], %[mtb]\n\t vl1re8.v v26, (t1)\n\t"
                        LDB FW8(4, 24, 26, 4, 5, 6, 7)
                        : [bp] "+r"(bp)
                        : [a] "r"(a), [mtb] "r"(mtb), [bstep] "r"(bstep)
                        : "t0", "t1", "memory", "v4", "v5", "v6", "v7", "v24", "v25", "v26", "v27");
            }
        }
        __asm__ volatile("vsetvli t0, zero, e32, m8, ta, ma\n\t vse32.v v8, (%[f0])\n\t vse32.v v16, (%[f1])"
                         :: [f0] "r"(fb), [f1] "r"(fb + 256) : "t0", "memory");
        dc_epi(d, y, fb, o0, nb);
        dc_epi(d, y, fb + 256, o0 + TM, nb);
    }
}
#undef FW8
#undef LDB

/* ---- scalar reference of both modes (the same numerics, written from the definitions above) */
static void dc_ref(mbpi_graph *g, const dc_d *d, h16 *out)
{
    const h16 *x = mbpi_ptr(g, d->xt);
    const int IC = d->IC, M = d->IH * d->IW;
    h16 *xn = NULL;
    if (d->ldx != IC || d->xoff) {                  /* contiguous copy of the strided input */
        xn = malloc(sizeof(h16) * (size_t)M * IC);
        for (int m = 0; m < M; m++) memcpy(xn + (size_t)m * IC, x + (size_t)m * d->ldx + d->xoff, sizeof(h16) * IC);
        x = xn;
    }
    if (d->nchw) {                                  /* NHWC view of the NCHW source */
        xn = malloc(sizeof(h16) * (size_t)M * IC);
        for (int m = 0; m < M; m++) for (int k = 0; k < IC; k++) xn[(size_t)m * IC + k] = x[(size_t)k * M + m];
        x = xn;
    }
    int8_t *q = NULL;
    float *sp = NULL;
    if (d->mode == 8) {
        q = malloc((size_t)M * IC);
        sp = malloc(sizeof(float) * (size_t)M);
        for (int m = 0; m < M; m++) {
            float amax = 0.0f;
            for (int k = 0; k < IC; k++) { const float v = fabsf((float)x[(size_t)m * IC + k]); if (v > amax) amax = v; }
            const float s = amax > 0.0f ? amax / 127.0f : 1.0f, inv = 1.0f / s;
            sp[m] = s;
            for (int k = 0; k < IC; k++) {
                float v = roundf((float)x[(size_t)m * IC + k] * inv);
                if (!(v >= -127.0f)) v = -127.0f;
                if (v > 127.0f) v = 127.0f;
                q[(size_t)m * IC + k] = (int8_t)v;
            }
        }
    }
    for (int h = 0; h < d->OH; h++)
        for (int w = 0; w < d->OW; w++)
            for (int n = 0; n < d->N; n++) {
                const int8_t *wr = d->w8 + (size_t)n * d->K;
                float f = 0.0f;
#define PIX(kh, kw, iy, ix, in) const int iy = h * d->S + (kh) - d->PH, ix = w * d->S + (kw) - d->PW, \
                                in = iy >= 0 && iy < d->IH && ix >= 0 && ix < d->IW
                if (d->mode == 8) {
                    for (int kh = 0; kh < d->KH; kh++)
                        for (int kw = 0; kw < d->KW; kw++) {
                            PIX(kh, kw, iy, ix, in);
                            int32_t acc = 0;
                            float s = 0.0f;
                            if (in) {
                                const int m = iy * d->IW + ix;
                                for (int k = 0; k < IC; k++) acc += (int32_t)q[(size_t)m * IC + k] * wr[dc_wk(d, kh * d->KW + kw, k)];
                                s = sp[m];
                            }
                            f = fmaf(s, (float)acc, f);
                        }
                } else {
                    const int cs = d->cs;
                    for (int a = 0; a < (d->ord ? d->KH : d->KH * d->KW); a++)
                        for (int sl = 0; sl < d->nsl; sl++)
                            for (int b = 0; b < (d->ord ? d->KW : 1); b++) {
                                const int kh = d->ord ? a : a / d->KW, kw = d->ord ? b : a % d->KW;
                                PIX(kh, kw, iy, ix, in);
                                long double sum = (long double)f;
                                if (in)
                                    for (int k = sl * cs; k < (sl + 1) * cs && k < IC; k++) {
                                        float xv = (float)x[((size_t)iy * d->IW + ix) * IC + k];
                                        if (fabsf(xv) < 0x1p-14f) xv = 0.0f;      /* vfwmadot: binary16 subnormal A -> 0 */
                                        sum += (long double)xv * (long double)wr[dc_wk(d, kh * d->KW + kw, k)];
                                    }
                                f = (float)sum;
                            }
                }
#undef PIX
                float yv = f * d->ws[n];
                yv = yv + (d->bias ? d->bias[n] : 0.0f);
                if (d->relu) yv = yv > 0.0f ? yv : 0.0f;
                if (d->silu) {
                    const size_t v1 = __riscv_vsetvl_e32m4(1);
                    vfloat32m4_t t = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vfncvt_f_f_w_f16m2(__riscv_vfmv_v_f_f32m4(yv, v1), v1), v1);
                    yv = __riscv_vfmv_f_s_f32m4_f32(hew_vec(K_SILU, t, NULL, 0.0f, v1));
                }
                out[((size_t)h * d->OW + w) * d->N + n] = (h16)yv;
            }
    free(q); free(sp); free(xn);
}
#endif

/* run the direct conv of linear op `op` (gemm_run, kern_opt.c); returns 0 when the op has none */
int k3_dc_run(mbpi_graph *g, mbpi_op *op)
{
#ifdef K3_NO_IME
    (void)g; (void)op; return 0;
#else
    dc_d *d = op->dc;
    if (!d) return 0;
    dc_ctx c = {g, d, mbpi_ptr(g, d->xt)};
    extern int k3_rowop_w;
    static int dbg = -1;           /* K3_DC_DBG (timing only, wrong results): 1 no input pass, 2 no convs, 4 no epilogue, 8 no silu, 16 no output stores */
    if (dbg < 0) { const char *e = getenv("K3_DC_DBG"); dbg = e ? atoi(e) : 0; }
    g_dc_dbg = dbg;
    const int64_t work_in = (int64_t)d->IH * d->IW * d->IC * k3_rowop_w;
    static int dprof = -1;
    if (dprof < 0) dprof = getenv("K3_DC_PROF") != NULL;
    const uint64_t t0 = dprof ? mbpi_now_ns() : 0;
    if ((dbg & 1) || d->in_skip) {}
    else if (work_in < k3_par_min || mbpi_pool_size() == 1) dc_in_range(&c, 0, d->IH, 0);
    else mbpi_parallel(d->IH, 1, dc_in_range, &c);
    const uint64_t t1 = dprof ? mbpi_now_ns() : 0;
    const int64_t units = (int64_t)(d->mode == 16 ? d->mtiles / 2 : d->mtiles) * d->nblk;
    /* work: the MACs / 64 plus the epilogue (silu ~ 4 ns per element on one core: rowop weight per output value) */
    const int64_t work = (int64_t)d->OH * d->OW * d->K * d->N / 64 + (int64_t)d->mtiles * d->TM * d->N * k3_rowop_w;
    mbpi_range_fn fn = d->mode == 16 ? dc16_range : dc8_range;
    if (dbg & 2) {}
    else if (work < k3_par_min || mbpi_pool_size() == 1 || units < 2) fn(&c, 0, units, 0);
    else mbpi_parallel(units, 1, fn, &c);
    if (dprof) { d->t_in += t1 - t0; d->t_cv += mbpi_now_ns() - t1; d->ncall++; }
    if (k3_dc_check) {
        h16 *ref = malloc(sizeof(h16) * (size_t)d->OH * d->OW * d->N);
        dc_ref(g, d, ref);
        const h16 *y = mbpi_ptr(g, d->yt);
        long bad = 0, first = -1;
        for (size_t i = 0; i < (size_t)d->OH * d->OW * d->N; i++) {
            const size_t yi = i / d->N * d->ldo + d->ooff + i % d->N;
            if (memcmp(&ref[i], &y[yi], 2)) { if (first < 0) first = (long)i; bad++; }
        }
        if (bad) printf("DC_CHECK_MISMATCH op %d mode %d bad %ld first %ld (got %g want %g)\n", d->lin, d->mode, bad, first,
                        (double)(float)y[first / d->N * d->ldo + d->ooff + first % d->N], (double)(float)ref[first]);
        k3_dc_bad += bad;
        free(ref);
    }
    return 1;
#endif
}

void k3_dc_prof_dump(mbpi_graph *g)
{
    if (!getenv("K3_DC_PROF")) return;
    for (int i = 0; i < g->n_ops; i++) {
        const dc_d *d = g->ops[i].dc;
        if (!d || !d->ncall) continue;
        printf("DCPROF op %d mode %d IC %d %dx%d S %d out %dx%d N %d in_us %.1f conv_us %.1f\n", i, d->mode, d->IC, d->KH, d->KW, d->S,
               d->OH, d->OW, d->N, d->t_in / 1e3 / d->ncall, d->t_cv / 1e3 / d->ncall);
    }
}
/* (A43c) the chain span of op i's direct conv in this prepared copy: 1 and [*lo, *hi] if op i is a direct conv */
int k3_dc_span(const mbpi_graph *g, int i, int *lo, int *hi)
{
    const dc_d *d = g->ops[i].dc;
    if (!d) return 0;
    *lo = d->span_lo; *hi = d->span_hi;
    return 1;
}

void k3_dc_report(mbpi_graph *g, const char *tag)
{
    int n8 = 0, n16 = 0;
    for (int i = 0; i < g->n_ops; i++) {
        const dc_d *d = g->ops[i].dc;
        if (!d) continue;
        if (d->mode == 8) n8++; else n16++;
        if (getenv("K3_DC_LIST"))
            printf("DC2 %s op %d mode %d IC %d %dx%d S %d out %dx%d N %d slabs %d planes %d Wq %d mtiles %d nblk %d ord %d silu %d relu %d pw %d in_skip %d nonhwc %d\n", tag, i,
                   d->mode, d->IC, d->KH, d->KW, d->S, d->OH, d->OW, d->N, d->nsl, d->np, d->Wq, d->mtiles, d->nblk, d->ord, d->silu, d->relu,
                   d->npw, d->in_skip, d->nonhwc);
    }
    int ncat = 0;
    for (int i = 0; i < g->n_ops; i++) if (g->ops[i].kind == K_CATN) ncat += __builtin_popcountll((unsigned long long)g->ops[i].ip[K3_IP_CATSKIP]);
    int npw = 0, nskip = 0, nnon = 0;
    for (int i = 0; i < g->n_ops; i++) {
        const dc_d *d = g->ops[i].dc;
        if (d) { npw += d->npw; nskip += d->in_skip; nnon += d->nonhwc; }
    }
    printf("DC2 %s dc8=%d dc16=%d cat_inputs_in_place=%d plane_writes=%d input_passes_skipped=%d nhwc_stores_skipped=%d\n", tag,
           n8, n16, ncat, npw, nskip, nnon);
}
