/* htp: model-level fusion passes of the opt-in fp16 HMX plan variant (HTP_F16HMX=1), run at the end of htp_prepare.
 * Written for DA-V2 (ViT-S encoder + DPT head) but matched on graph patterns only. Each pass is off with its own
 * HTP_NO<PASS>=1 (and all of them with HTP_NOFUSE=1). Exactness of each pass is stated at the pass; none changes
 * the numerics class of the variant (REPORT 16c.3 / 16d).
 *
 *   rszh   transpose -> matmul (2-tap bilinear matrix along H) -> transpose  =>  MBH_RSZH (byte-identical)
 *   sdpaio strided_copy (head split) -> sdpa -> strided_copy (head merge)   =>  sdpa with strided q / k / v / y (data
 *          movement only: byte-identical)
 *   lsadd  fp16 linear -> ewise2 mul by a constant row (layer scale) -> add (residual)  =>  linear epilogue with the same
 *          two binary16 roundings (byte-identical to the unfused ops on the linear's output)
 *   pwc    1x1 conv2d with OC <= 4 [-> sigmoid [-> mul_scalar]]  =>  MBH_PWC (conv part byte-identical to the reference) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"

static int noenv(const char *k) { return getenv(k) && atoi(getenv(k)); }

static int base_of(k3_graph *g, int t) { return g->t[t].kind == TK_ALIAS ? (int)g->t[t].a : t; }
static int is_out(k3_graph *g, int t)
{
    for (int o = 0; o < g->n_out; o++) if (g->outputs[o] == t) return 1;
    return 0;
}
/* readers of tensor T: ops reading T or a full view of it (alias with offset 0 and the same size); *partial = 1 if any
 * other view of T is read. Returns the count, the first reader in *rd. */
static int readers(k3_graph *g, int T, int *rd, int *partial)
{
    int n = 0;
    *partial = 0;
    *rd = -1;
    for (int q = 0; q < g->n_ops; q++)
        for (int x = 0; x < g->ops[q].nin; x++) {
            const int t = g->ops[q].in[x];
            if (t == T || (g->t[t].kind == TK_ALIAS && g->t[t].a == T && g->t[t].b == 0 && g->t[t].nelem == g->t[T].nelem)) {
                if (*rd < 0) *rd = q;
                n++;
            } else if (g->t[t].kind == TK_ALIAS && g->t[t].a == T)
                *partial = 1;
        }
    return n;
}
static int producer(k3_graph *g, int t)
{
    t = base_of(g, t);
    for (int q = 0; q < g->n_ops; q++)
        for (int y = 0; y < g->ops[q].nout; y++)
            if (g->ops[q].out[y] == t) return q;
    return -1;
}
static int in_is(k3_graph *g, int t, int T) { return t == T || (g->t[t].kind == TK_ALIAS && g->t[t].a == T && g->t[t].b == 0); }
static void fuse_away(htp_graph *G, int i)
{
    G->tab[i].kind = MBH_NONE;
    G->oi[i].npu = 2;
    G->oi[i].impl = "fused";
}
/* single private reader of T that the NPU runs, or -1 */
static int sole_reader(htp_graph *G, int T)
{
    k3_graph *g = &G->g;
    int rd, part;
    if (is_out(g, T) || readers(g, T, &rd, &part) != 1 || part || G->oi[rd].npu != 1) return -1;
    return rd;
}

/* ---- rszh ---- */
static int pass_rszh(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *A = &g->ops[i];
        if (A->kind != K_STRIDED_COPY || G->oi[i].npu != 1 || G->tab[i].kind != MBH_TRANS) continue;
        const int64_t *d = A->ip + 1, *st = A->ip + 7;
        if (A->ip[0] || d[0] * d[1] * d[2] != 1) continue;
        const int64_t C = d[3], W = d[4], H = d[5];
        if (st[3] != H * W || st[4] != 1 || st[5] != W) continue;
        const int b = sole_reader(G, A->out[0]);
        if (b < 0) continue;
        k3_op *B = &g->ops[b];
        if (B->kind != K_MATMUL || !in_is(g, B->in[0], A->out[0]) || B->ip[0] != C * W || B->ip[1] != H) continue;
        const int Wt = B->in[1];
        const int64_t OH = B->ip[2];
        if (g->t[Wt].kind != TK_CONST || g->t[Wt].dtype != DT_F16 || g->t[Wt].nelem != H * OH || !G->tab[b].cs) continue;
        const int c = sole_reader(G, B->out[0]);
        if (c < 0) continue;
        k3_op *Cc = &g->ops[c];
        if (Cc->kind != K_STRIDED_COPY || G->tab[c].kind != MBH_TRANS || !in_is(g, Cc->in[0], B->out[0])) continue;
        const int64_t *e = Cc->ip + 1, *s2 = Cc->ip + 7;
        if (Cc->ip[0] || e[0] * e[1] * e[2] != 1 || e[3] != C || e[4] != OH || e[5] != W || s2[3] != W * OH || s2[4] != 1 || s2[5] != OH) continue;
        /* 2-tap table: per output row, the nonzero taps in k order */
        const _Float16 *Wm = (const _Float16 *)g->t[Wt].data;
        int32_t *T = (int32_t *)(G->arena + G->tab[b].cs);
        int ok = 1;
        for (int64_t o = 0; o < OH && ok; o++) {
            int r[2] = {0, 0}, nz = 0;
            float w[2] = {0.0f, 0.0f};
            for (int64_t k = 0; k < H; k++) {
                const float v = (float)Wm[k * OH + o];
                if (v == 0.0f) continue;
                if (nz == 2) { ok = 0; break; }
                r[nz] = (int)k; w[nz] = v; nz++;
            }
            if (nz == 1) r[1] = r[0];                    /* second tap weight 0: adds +-0 (sum unchanged) */
            T[4 * o] = r[0]; T[4 * o + 1] = r[1];
            memcpy(&T[4 * o + 2], &w[0], 4); memcpy(&T[4 * o + 3], &w[1], 4);
        }
        if (!ok) continue;
        mbh_op *t = &G->tab[c];
        const uint32_t out0 = t->out0;
        memset(t, 0, sizeof *t);
        t->kind = MBH_RSZH;
        t->flags = MBH_F_IN16 | MBH_F_OUT16;
        t->in0 = htp_off(G, A->in[0]);
        t->out0 = out0;
        t->ip[0] = (int)C; t->ip[1] = (int)H; t->ip[2] = (int)W; t->ip[3] = (int)OH;
        t->cs = G->tab[b].cs;
        G->oi[c].impl = "hvx_rszh";
        G->oi[c].macs = 2.0 * C * OH * W;
        G->oi[c].bytes = 2.0 * C * (H + OH) * W;
        fuse_away(G, i);
        fuse_away(G, b);
        n++;
    }
    return n;
}

/* ---- sdpaio ---- */
static int pass_sdpaio(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int s = 0; s < g->n_ops; s++) {
        k3_op *S = &g->ops[s];
        mbh_op *t = &G->tab[s];
        if (S->kind != K_SDPA || G->oi[s].npu != 1 || t->kind != MBH_SDPA || !t->ip[12] || t->ip[3] || t->ip[5] || t->ip[7] || t->ip[9]) continue;
        const int64_t BH = S->ip[0], Sq = S->ip[1], D = S->ip[2];
        int pc[3], ok = 1;
        int64_t rs[3], hs[3];
        for (int x = 0; x < 3 && ok; x++) {                  /* q, k, v: [S][BH*D]-style source, head split copy */
            const int T = S->in[x];
            const int p = producer(g, T);
            pc[x] = p;
            if (p < 0 || g->t[T].kind == TK_ALIAS || sole_reader(G, T) != s || G->oi[p].npu != 1 || G->tab[p].kind != MBH_COPY2D) { ok = 0; break; }
            k3_op *P = &g->ops[p];
            const int64_t *d = P->ip + 1, *st = P->ip + 7;
            if (P->kind != K_STRIDED_COPY || P->out[0] != T || P->ip[0] || d[0] * d[1] * d[2] != 1 || d[3] != BH || d[4] != Sq || d[5] != D ||
                st[5] != 1 || st[3] < D || st[4] < D) { ok = 0; break; }
            rs[x] = st[4]; hs[x] = st[3];
        }
        if (!ok) continue;
        const int r = sole_reader(G, S->out[0]);           /* y: head merge copy */
        if (r < 0 || G->tab[r].kind != MBH_COPY2D) continue;
        k3_op *R = &g->ops[r];
        const int64_t *d = R->ip + 1, *st = R->ip + 7;
        if (R->kind != K_STRIDED_COPY || R->in[0] != S->out[0] || R->ip[0] || d[0] * d[1] * d[2] != 1 || d[3] != Sq || d[4] != BH || d[5] != D ||
            st[3] != D || st[4] != Sq * D || st[5] != 1)
            continue;
        for (int x = 0; x < 3; x++) {
            const uint32_t src = htp_off(G, g->ops[pc[x]].in[0]);
            if (x == 0) t->in0 = src; else if (x == 1) t->in1 = src; else t->in2 = src;
            t->ip[3 + 2 * x] = (int)rs[x];
            t->ip[4 + 2 * x] = (int)hs[x];
            fuse_away(G, pc[x]);
        }
        t->out0 = G->tab[r].out0;                            /* out[s][h][d]: row stride BH*D, head stride D */
        t->ip[9] = (int)(BH * D);
        t->ip[10] = (int)D;
        fuse_away(G, r);
        G->oi[s].impl = "hmx16_sdpa+io";
        if (!noenv("HTP_NOP1HI")) t->ip[17] |= 1;
        if (!noenv("HTP_NOWT32")) t->ip[17] |= 2;            /* direct Q^T / V^T tiles (data movement only) */            /* pass-1 maxima from the hi key limb (bounded class) */
        n++;
    }
    return n;
}

/* ---- lsadd ---- */
#define EPI_LSADD 30                                         /* dsp/mbhtp_f16.c */
static int pass_lsadd(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || t->ip[16] || (t->flags & MBH_F_ADD) || t->N > 16384) continue;
        const int T = g->ops[i].out[0];
        const int e = sole_reader(G, T);
        if (e < 0) continue;
        k3_op *E = &g->ops[e];
        const int64_t *d = E->ip + 1, *sa = E->ip + 7, *sb = E->ip + 13;
        if (E->kind != K_EWISE2 || E->ip[0] != 2 || !in_is(g, E->in[0], T) || d[0] * d[1] * d[2] * d[3] != 1 || d[4] != t->M || d[5] != t->N ||
            sa[4] != t->N || sa[5] != 1 || sb[4] != 0 || sb[5] != 1)
            continue;
        const int L = E->in[1];
        if (g->t[L].kind != TK_CONST || g->t[L].dtype != DT_F16 || g->t[L].nelem != t->N || g->t[E->out[0]].dtype != DT_F16) continue;
        const int a = sole_reader(G, E->out[0]);
        if (a < 0) continue;
        k3_op *Ad = &g->ops[a];
        if (Ad->kind != K_ADD || Ad->ip[0] != (int64_t)t->M * t->N || G->tab[a].kind != MBH_EW) continue;
        const int X = in_is(g, Ad->in[0], E->out[0]) ? Ad->in[1] : in_is(g, Ad->in[1], E->out[0]) ? Ad->in[0] : -1;
        if (X < 0 || g->t[X].dtype != DT_F16 || g->t[Ad->out[0]].dtype != DT_F16 || producer(g, X) >= i) continue;
        t->ip[16] = EPI_LSADD;
        t->flags |= MBH_F_ADD | MBH_F_ADD16;
        t->in2 = htp_off(G, X);
        t->cs = htp_off(G, L);
        t->out0 = G->tab[a].out0;
        fuse_away(G, e);
        fuse_away(G, a);
        G->oi[i].impl = "hmx16_lin+lsadd";
        n++;
    }
    return n;
}

/* ---- pwc ---- */
static int pass_pwc(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        if (op->kind != K_CONV2D || G->oi[i].npu != 1 || G->tab[i].kind != MBH_CONV16 || op->nin != 1) continue;
        const int64_t *q = op->ip;     /* N IC IH IW OC OH OW KH KW SH SW PH PW DH DW G */
        if (q[0] != 1 || q[4] > 4 || q[1] > 1024 || q[7] != 1 || q[8] != 1 || q[9] != 1 || q[10] != 1 || q[11] || q[12] || q[15] > 1) continue;
        mbh_op *t = &G->tab[i];
        if (t->ip[16] && t->ip[16] != 7) continue;           /* an epilogue other than sigmoid (EW_SIGMOID) fused already */
        const int IC = (int)q[1], OC = (int)q[4], P = (int)(q[5] * q[6]);
        /* weights f32 [OC][IC] | bias f32 [OC] in the conv's packed region (>= one 2048-byte tile per oc tile) */
        if ((size_t)(OC * IC + OC) * 4 > (size_t)t->nt * t->kt * 2048) continue;
        /* sigmoid reader (fused into the conv by the epilogue pass, or not) and an optional mul_scalar after it */
        int js = -1, jm = -1, rd, part;
        if (!is_out(g, op->out[0]) && readers(g, op->out[0], &rd, &part) == 1 && !part && g->ops[rd].kind == K_SIGMOID &&
            in_is(g, g->ops[rd].in[0], op->out[0]) && g->t[g->ops[rd].out[0]].dtype == DT_F16 &&
            (G->oi[rd].npu == 2 || (G->oi[rd].npu == 1 && G->tab[rd].kind == MBH_EW)))
            js = rd;
        if (t->ip[16] && js < 0) continue;
        if (js >= 0) {
            const int m = sole_reader(G, g->ops[js].out[0]);
            if (m >= 0 && g->ops[m].kind == K_MUL_SCALAR && G->tab[m].kind == MBH_EW && in_is(g, g->ops[m].in[0], g->ops[js].out[0]) &&
                g->t[g->ops[m].out[0]].dtype == DT_F16)
                jm = m;
        }
        float *w = (float *)(G->arena + t->w);
        for (int k = 0; k < OC * IC; k++) {
            _Float16 h;
            memcpy(&h, (const uint8_t *)op->wp[0] + 2 * k, 2);
            w[k] = (float)h;
        }
        for (int o = 0; o < OC; o++) {
            float b = 0.0f;
            if (op->wp[1]) { _Float16 h; memcpy(&h, (const uint8_t *)op->wp[1] + 2 * o, 2); b = (float)h; }
            w[OC * IC + o] = b;
        }
        const uint32_t woff = t->w, in0 = t->in0;
        const int post = jm >= 0 ? 2 : js >= 0 ? 1 : 0;
        const float sc = jm >= 0 ? (float)g->ops[jm].fp[0] : 1.0f;
        const uint32_t out0 = jm >= 0 ? G->tab[jm].out0 : js >= 0 ? htp_off(G, g->ops[js].out[0]) : t->out0;
        memset(t, 0, sizeof *t);
        t->kind = MBH_PWC;
        t->flags = MBH_F_IN16 | MBH_F_OUT16;
        t->in0 = in0; t->out0 = out0; t->cs = woff;
        t->ip[0] = IC; t->ip[1] = P; t->ip[2] = OC; t->ip[3] = post;
        t->fp[0] = sc;
        G->oi[i].impl = post == 2 ? "hvx_pwc+sig+mul" : post ? "hvx_pwc+sig" : "hvx_pwc";
        G->oi[i].macs = (double)IC * OC * P;
        G->oi[i].bytes = 2.0 * (IC + OC) * P;
        if (js >= 0) fuse_away(G, js);
        if (jm >= 0) fuse_away(G, jm);
        n++;
    }
    return n;
}

/* ---- patch: conv2d with kernel == stride (patch embedding, glue MBH_CONV) -> transpose to [pixels][OC]  =>
 * MBH_LIN16 on the conv's UDMA im2col (A [M][K], (ic, kh, kw) columns) writing the transposed output directly.
 * HMX fp16 GEMM (the variant's linear class) instead of the exact HVX GEMM. */
static void pack_lin16t(const uint8_t *w16, const uint8_t *b16, int N, int K, uint8_t *dst, int kt, int nt, int kn)
{
    _Float16 *T = (_Float16 *)dst;
    memset(dst, 0, (size_t)nt * kt * 2048);
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++) {
            _Float16 h;
            memcpy(&h, w16 + 2 * (kn ? (size_t)k * N + n : (size_t)n * K + k), 2);    /* kn: B [K][N] (matmul) */
            T[((size_t)(n / 32) * kt + k / 32) * 1024 + (k % 32 / 2) * 64 + (n % 32) * 2 + (k & 1)] = h;
        }
    uint16_t *B = (uint16_t *)(dst + (size_t)nt * kt * 2048);  /* bias blocks [nt][128 halves]: word c = {1.0, b_c} */
    memset(B, 0, (size_t)nt * 256);
    for (int ct = 0; ct < nt; ct++)
        for (int c = 0; c < 32; c++) {
            const int n = ct * 32 + c;
            B[(size_t)ct * 128 + 2 * c] = 0x3c00;
            if (b16 && n < N) memcpy(&B[(size_t)ct * 128 + 2 * c + 1], b16 + 2 * n, 2);
        }
}
static void pack_lin16(const uint8_t *w16, const uint8_t *b16, int N, int K, uint8_t *dst, int kt, int nt)
{
    pack_lin16t(w16, b16, N, K, dst, kt, nt, 0);
}
static int pass_patch(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        mbh_op *t = &G->tab[i];
        if (op->kind != K_CONV2D || G->oi[i].npu != 1 || t->kind != MBH_CONV || !op->wp[0] || !((op->ip[K3_IP_WF16] >> 0) & 1)) continue;
        if (op->wp[1] && !((op->ip[K3_IP_WF16] >> 1) & 1)) continue;
        const int64_t *q = op->ip;
        const int OC = (int)q[4], K = (int)(q[1] * q[7] * q[8]), M = (int)(q[5] * q[6]);
        const int c = sole_reader(G, op->out[0]);
        if (c < 0) continue;
        k3_op *Cc = &g->ops[c];
        const int64_t *d = Cc->ip + 1, *st = Cc->ip + 7;
        if (Cc->kind != K_STRIDED_COPY || G->tab[c].kind != MBH_TRANS || !in_is(g, Cc->in[0], op->out[0]) || Cc->ip[0] ||
            d[0] * d[1] * d[2] * d[3] != 1 || d[4] != M || d[5] != OC || st[4] != 1 || st[5] != M)
            continue;
        const size_t gb = htp_kern_glue_bytes(G, i);
        if (!gb) continue;
        const int kt = (K + 63) / 64 * 2, nt = (OC + 63) / 64 * 2;
        const uint32_t doff = t->cs, woff = doff + (uint32_t)gb;
        pack_lin16(op->wp[0], op->wp[1], OC, K, G->arena + woff, kt, nt);
        const uint32_t a_off = doff + (uint32_t)t->ip[5], l_off = doff + (uint32_t)t->ip[6], out0 = G->tab[c].out0;
        memset(t, 0, sizeof *t);
        t->kind = MBH_LIN16;
        t->M = M; t->K = K; t->N = OC; t->kt = kt; t->nt = nt; t->nout = 1; t->n0 = OC;
        t->flags = MBH_F_OUT16 | MBH_F_IN16 | MBH_F_PRE;
        t->in0 = a_off;
        t->out0 = out0;
        t->w = woff;
        t->bank = woff + (uint32_t)nt * kt * 2048;
        t->ip[23] = (int32_t)l_off;
        G->oi[i].impl = "udma_im2col+hmx16_lin";
        G->oi[i].macs = (double)M * K * OC;
        fuse_away(G, c);
        n++;
    }
    return n;
}

/* ---- convt16: conv_transpose2d (kernel == stride) as a conv16 1x1 GEMM C[(oc,kh,kw)][pixels] (bias inside the HMX
 * accumulator) and a VTCM interleave (dsp/mbhtp_f16x.c mbh_convt16); HMX fp16 class instead of the HVX GEMM */
static int pass_convt16(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        mbh_op *t = &G->tab[i];
        if (op->kind != K_CONV_T2D || G->oi[i].npu != 1 || t->kind != MBH_CONVT || !op->wp[0]) continue;
        const int64_t *q = op->ip;
        const int IC = (int)q[1], OC = (int)q[4], KH = (int)q[7], KW = (int)q[8], N = OC * KH * KW, K = IC + 1;
        const int kt = (K + 63) / 64 * 2, oct = (N + 31) / 32;
        if (IC > 1024 || KW > 4) continue;
        const size_t gb = htp_kern_glue_bytes(G, i);
        if (!gb) continue;
        const uint32_t woff = t->cs + (uint32_t)gb;
        /* W as conv16 activation tiles [oct][kt]: row n = (oc, kh, kw), column ic = w[ic][oc][kh][kw]; column K-1 = b[oc] */
        _Float16 *T = (_Float16 *)(G->arena + woff);
        memset(T, 0, (size_t)oct * kt * 2048);
        const int wf = (int)((op->ip[K3_IP_WF16] >> 0) & 1), bf = (int)((op->ip[K3_IP_WF16] >> 1) & 1);
        for (int r = 0; r < N; r++) {
            const int oc = r / (KH * KW);
            for (int k = 0; k < K; k++) {
                float v;
                if (k < IC) {
                    const int64_t wi = (int64_t)k * N + r;
                    if (wf) { _Float16 h; memcpy(&h, (const uint8_t *)op->wp[0] + 2 * wi, 2); v = (float)h; } else v = ((const float *)op->wp[0])[wi];
                } else if (op->wp[1]) {
                    if (bf) { _Float16 h; memcpy(&h, (const uint8_t *)op->wp[1] + 2 * oc, 2); v = (float)h; } else v = ((const float *)op->wp[1])[oc];
                } else v = 0.0f;
                T[((size_t)(r / 32) * kt + k / 32) * 1024 + (r % 32 / 2) * 64 + (k % 32) * 2 + (r & 1)] = (_Float16)v;
            }
        }
        t->ip[20] = (int32_t)woff;
        t->ip[21] = kt;
        t->ip[22] = oct;
        G->oi[i].impl = "hmx16_convt";
        n++;
    }
    return n;
}

/* ---- convk: MBH_CONV16 with SH = SW = 1, KH > 1 -> kh-offset variant (dsp/mbhtp_f16.c mbh_conv16k): X^T packed once per
 * (ic, kw) over R + KH - 1 rows, the KH row taps applied as pixel-tile offsets inside the HMX accumulator; weights per
 * kh [KH][oct][ktx] (bias column in kh = 0 only). Same HMX fp16 class, a different accumulation order. */
static int pass_convk(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        mbh_op *t = &G->tab[i];
        if (op->kind != K_CONV2D || G->oi[i].npu != 1 || t->kind != MBH_CONV16) continue;
        const int64_t *q = op->ip;     /* N IC IH IW OC OH OW KH KW SH SW PH PW DH DW G */
        if (q[7] < 2 || q[9] != 1 || q[10] != 1 || q[13] != 1 || q[14] != 1 || q[15] > 1 || q[12] > 8) continue;
        const int IC = (int)q[1], OC = (int)q[4], KH = (int)q[7], KW = (int)q[8];
        const int Kx = IC * KW + 1, ktx = (Kx + 31) / 32, oct = (OC + 31) / 32, kt = t->kt;
        if (ktx > 32 * 4) continue;
        const uint32_t woff = t->w + (((uint32_t)oct * kt * 2048 + 4096 + 4095) & ~4095u);
        _Float16 *T = (_Float16 *)(G->arena + woff);
        memset(T, 0, (size_t)KH * oct * ktx * 2048);
        const int wf = (int)((op->ip[K3_IP_WF16] >> 0) & 1), bf = (int)((op->ip[K3_IP_WF16] >> 1) & 1);
        for (int kh = 0; kh < KH; kh++)
            for (int oc = 0; oc < OC; oc++)
                for (int k = 0; k < Kx; k++) {
                    float v = 0.0f;
                    if (k < Kx - 1) {
                        const int ic = k / KW, kw = k % KW;
                        const int64_t wi = (((int64_t)oc * IC + ic) * KH + kh) * KW + kw;
                        if (wf) { _Float16 h; memcpy(&h, (const uint8_t *)op->wp[0] + 2 * wi, 2); v = (float)h; } else v = ((const float *)op->wp[0])[wi];
                    } else if (kh == 0 && op->wp[1]) {
                        if (bf) { _Float16 h; memcpy(&h, (const uint8_t *)op->wp[1] + 2 * oc, 2); v = (float)h; } else v = ((const float *)op->wp[1])[oc];
                    }
                    const int r = oc % 32, c = k % 32;
                    T[(((size_t)kh * oct + oc / 32) * ktx + k / 32) * 1024 + (r / 2) * 64 + c * 2 + (r & 1)] = (_Float16)v;
                }
        t->ip[20] = (int32_t)woff;
        t->ip[21] = ktx;
        G->oi[i].impl = t->ip[16] ? "hmx16_convk+act" : "hmx16_convk";
        n++;
    }
    return n;
}

/* ---- mmw: matmul with a constant B [K][N] (the W-direction resize matmuls) -> MBH_LIN16 with B^T packed as weights
 * (HMX fp16 as before, through the weight-streaming linear kernel instead of the bmm GEMM) */
static int pass_mmw(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        mbh_op *t = &G->tab[i];
        if (op->kind != K_MATMUL || G->oi[i].npu != 1 || t->kind != MBH_BMM) continue;
        const int B = op->in[1];
        if (g->t[B].kind != TK_CONST || g->t[B].dtype != DT_F16 || g->t[op->in[0]].dtype != DT_F16 || g->t[op->out[0]].dtype != DT_F16) continue;
        const int M = (int)op->ip[0], K = (int)op->ip[1], N = (int)op->ip[2];
        if (K > 16384 || M < 64) continue;
        const size_t gb = htp_kern_glue_bytes(G, i);
        if (!gb) continue;
        const int kt = (K + 63) / 64 * 2, nt = (N + 63) / 64 * 2;
        const uint32_t woff = t->cs + (uint32_t)gb;
        pack_lin16t((const uint8_t *)g->t[B].data, NULL, N, K, G->arena + woff, kt, nt, 1);
        const uint32_t in0 = htp_off(G, op->in[0]), out0 = t->out0;
        memset(t, 0, sizeof *t);
        t->kind = MBH_LIN16;
        t->M = M; t->K = K; t->N = N; t->kt = kt; t->nt = nt; t->nout = 1; t->n0 = N;
        t->flags = MBH_F_OUT16 | MBH_F_IN16;
        t->in0 = in0; t->out0 = out0;
        t->w = woff; t->bank = woff + (uint32_t)nt * kt * 2048;
        G->oi[i].impl = "hmx16_lin(mm)";
        G->oi[i].macs = (double)M * K * N;
        n++;
    }
    return n;
}

/* ---- linp: every fp16 HMX linear runs the row-chunk pipelined kernel when its weights fit VTCM (byte-identical) */
static int pass_linp(htp_graph *G)
{
    int n = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_LIN16) continue;
        if ((size_t)t->nt * t->kt * 2048 > (4u << 20)) continue;
        if (t->M <= 64) continue;                     /* one row chunk: nothing to pipeline; keeps the htp-student path (prefetch, LN) */
        t->ip[22] |= 1;
        n++;
    }
    return n;
}

/* ---- lnf: layer_norm whose input is the output of a pipelined lsadd linear with N = all its columns => computed in that
 * linear's epilogue from the binary16 output rows, norm_task's arithmetic (byte-identical) */
static int pass_lnf(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || t->ip[16] != EPI_LSADD || !(t->ip[22] & 1) || t->N != t->nt * 32 ||
            (t->ip[22] & 0x100))
            continue;
        for (int j = i + 1; j < g->n_ops; j++) {
            k3_op *L = &g->ops[j];
            mbh_op *u = &G->tab[j];
            if (L->kind != K_LAYER_NORM || G->oi[j].npu != 1 || u->kind != MBH_LNORM || u->ip[9] || htp_off(G, L->in[0]) != t->out0) continue;
            if (u->ip[1] != t->M || u->ip[2] != t->N || !(u->flags & MBH_F_OUT16) || !(u->flags & MBH_F_IN16) || !(u->flags & MBH_F_BIAS)) continue;
            t->ip[22] |= 0x100 | ((u->ip[8] & 3) << 9);
            t->out2 = u->out0;
            t->in1 = u->cs;
            t->fp[5] = u->fp[1];
            fuse_away(G, j);
            n++;
            break;
        }
    }
    return n;
}

/* ---- convres: around a kh-offset conv, a relu feeding its input (applied in the X^T pack) and an add of its output
 * with an earlier tensor (residual, applied in the unpack): the same binary16 roundings as the unfused ops */
static int pass_convres(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int c = 0; c < g->n_ops; c++) {
        mbh_op *t = &G->tab[c];
        k3_op *C = &g->ops[c];
        if (G->oi[c].npu != 1 || t->kind != MBH_CONV16 || !t->ip[20]) continue;
        const int r = producer(g, C->in[0]);
        if (r >= 0 && g->ops[r].kind == K_RELU && G->oi[r].npu == 1 && G->tab[r].kind == MBH_EW && G->tab[r].ip[0] == 6 &&
            (G->tab[r].flags & (MBH_F_IN16 | MBH_F_OUT16)) == (MBH_F_IN16 | MBH_F_OUT16) && sole_reader(G, g->ops[r].out[0]) == c &&
            htp_off(G, C->in[0]) == G->tab[r].out0 && g->t[g->ops[r].in[0]].dtype == DT_F16) {
            t->in0 = htp_off(G, g->ops[r].in[0]);
            t->ip[23] |= 1;
            fuse_away(G, r);
            n++;
        }
        if (t->ip[16] || (t->flags & MBH_F_ADD)) continue;
        const int a = sole_reader(G, C->out[0]);
        if (a < 0 || g->ops[a].kind != K_ADD || G->tab[a].kind != MBH_EW) continue;
        k3_op *Ad = &g->ops[a];
        if (Ad->ip[0] != (int64_t)C->ip[4] * C->ip[5] * C->ip[6] || g->t[Ad->out[0]].dtype != DT_F16) continue;
        const int X = in_is(g, Ad->in[0], C->out[0]) ? Ad->in[1] : in_is(g, Ad->in[1], C->out[0]) ? Ad->in[0] : -1;
        if (X < 0 || g->t[X].dtype != DT_F16 || producer(g, X) >= c) continue;
        t->flags |= MBH_F_ADD | MBH_F_ADD16;
        t->in2 = htp_off(G, X);
        t->out0 = G->tab[a].out0;
        fuse_away(G, a);
        G->oi[c].impl = "hmx16_convk+add";
        n++;
    }
    return n;
}

int htp_fuse16(htp_graph *G)
{
    if (!getenv("HTP_F16HMX") || !atoi(getenv("HTP_F16HMX")) || getenv("HTP_NOFUSE")) return 0;
    int nr = 0, ns = 0, nl = 0, np = 0;
    if (!noenv("HTP_NORSZH")) nr = pass_rszh(G);
    if (!noenv("HTP_NOSDPAIO")) ns = pass_sdpaio(G);
    if (!noenv("HTP_NOLSADD")) nl = pass_lsadd(G);
    if (!noenv("HTP_NOPWC")) np = pass_pwc(G);
    int npt = 0, nct = 0;
    if (!getenv("HTP_NOPATCH")) npt = pass_patch(G);
    if (!getenv("HTP_NOCONVT16")) nct = pass_convt16(G);
    int nck = 0, nmm = 0;
    if (!getenv("HTP_NOCONVK")) nck = pass_convk(G);
    if (!getenv("HTP_NOMMW")) nmm = pass_mmw(G);
    int nlp = 0;
    if (!getenv("HTP_NOLINP")) nlp = pass_linp(G);
    if (!getenv("HTP_NOCONVRES")) printf("HTP_FUSE16 %s convres=%d\n", G->tag, pass_convres(G));
    if (!getenv("HTP_NOLNF")) printf("HTP_FUSE16 %s lnf=%d\n", G->tag, pass_lnf(G));
    printf("HTP_FUSE16 %s linp=%d\n", G->tag, nlp);
    nlp += htp_fuse_tf(G);                                   /* src/htp_tf.c (transformers agent) */
    nlp += htp_fuse_dav4(G);                                 /* src/htp_dav4.c (round-4 DA-V2 agent) */
    printf("HTP_FUSE16 %s rszh=%d sdpaio=%d lsadd=%d pwc=%d patch=%d convt16=%d convk=%d mmw=%d\n", G->tag, nr, ns, nl, np, npt, nct, nck, nmm);
    return nr + ns + nl + np + npt + nct + nck + nmm;
}
