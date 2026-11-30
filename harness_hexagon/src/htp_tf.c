/* htp: transformer passes of the htp-qnn252 transformers agent (CLIPSeg / DA-V2 / student) for the opt-in fp16 HMX plan
 * variant (HTP_F16HMX=1); run at the end of htp_fuse16. Each pass is off with its own HTP_TF_NO<PASS>=1.
 *
 *   attf   fused bmm -> softmax -> bmm attention (htp_rt.c) gets the htp-dav2 attention options of pass_sdpaio: pass-1
 *          maxima on the hi key limb (bounded class, REPORT 16d.2 step 6) and direct 32 x 32 word transposes for the
 *          Q^T / V^T tiles and output rows (data movement only)
 *   lnfa   layer_norm whose input is the output of a row-pipelined fp16 linear with a fused residual add (act 0) over all
 *          its columns => computed in that linear's epilogue (ep16_units' ln_row: the hvx_norm arithmetic) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"

static int tf_noenv(const char *k) { return getenv(k) && atoi(getenv(k)); }

static int pass_attf(htp_graph *G)
{
    int n = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_SDPA || t->ip[12] != 1 || t->ip[16]) continue;
        if (!tf_noenv("HTP_TF_NOPIPE")) t->ip[17] |= 4;            /* cross-group pipelined mbh_attn16c (byte-identical) */
        if (G->g.ops[i].kind == K_BMM_STRIDED) {                   /* the htp_rt.c fused chain (sdpa ops: pass_sdpaio) */
            if (!tf_noenv("HTP_TF_NOP1HI")) t->ip[17] |= 1;
            if (!tf_noenv("HTP_TF_NOWT32")) t->ip[17] |= 2;
            if (!tf_noenv("HTP_TF_NOATTD")) t->ip[17] |= 16;       /* r3: one continuous pipeline per op (mbh_attn16d, byte-identical) */
            if (tf_noenv("HTP_TF_NOR4")) t->ip[17] |= 32;          /* r4-clip: old softmax exp / sums and transposes (opt-out) */
            if (tf_noenv("HTP_TF_R4Z0")) t->ip[17] |= 64;          /* r4-clip: old staging zeroing / DMA order */
            if (tf_noenv("HTP_TF_R4K0")) t->ip[17] |= 128;         /* r4-clip: old key mean / centring */
            if (tf_noenv("HTP_TF_R4T0")) t->ip[17] |= 256;         /* r4-clip: old output DMA order (all in the tail) */
        }
        if (tf_noenv("HTP_TF_NOKC")) t->ip[22] = 1;          /* experiment: no key centring (one key limb; numerics change) */
        if (tf_noenv("HTP_TF_ATT1P")) t->ip[17] |= 8;         /* opt-in single-pass scores (numerics change) */
        n++;
    }
    return n;
}

static int pass_lnfa(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || t->ip[16] != 0 || !(t->flags & MBH_F_ADD) || !(t->ip[22] & 1) ||
            t->N != t->nt * 32 || (t->N & 63) || (t->ip[22] & 0x100) || (t->flags & MBH_F_LN))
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
            u->kind = MBH_NONE;
            G->oi[j].npu = 2;
            G->oi[j].impl = "fused";
            n++;
            break;
        }
    }
    return n;
}

/* wes: row-pipelined fp16 linears load their resident weights in pieces of column tiles and start HMX on chunk 0 as the
 * pieces land (ip[22] bit 12; scheduling only, byte-identical) */
static int pass_wes(htp_graph *G)
{
    int n = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || !(t->ip[22] & 1)) continue;
        t->ip[22] |= 0x1000;
        n++;
    }
    return n;
}

/* linx: row-pipelined fp16 linear (htp_fuse16 linp) also for linears above linp's 4 MB weight cap when the whole layout
 * (RC = 64, with the fused layer norm buffers if lnfa may add them) fits VTCM; a lnfa layer norm needs this kernel */
static uint32_t tf_al(uint32_t x) { return (x + 2047) & ~2047u; }
static int lin16p_fits(const mbh_op *t, int lnf)
{
    const uint32_t RC = 64, Kp = (uint32_t)t->kt * 32, pcb = (uint32_t)t->nt * 64, sstr = Kp * 2;
    uint32_t off = tf_al((uint32_t)t->nt * 256);
    if (t->ip[16] == 30) off = tf_al(off + pcb);
    off = tf_al(off + (uint32_t)t->nt * t->kt * 2048);
    off = tf_al(off + RC * sstr) ; off = tf_al(off + RC * sstr);
    off = tf_al(off + RC * sstr) ; off = tf_al(off + RC * sstr);
    for (int b = 0; b < 4 + ((t->flags & MBH_F_ADD) ? 2 : 0) + (lnf ? 2 : 0); b++) off = tf_al(off + RC * pcb);
    if (lnf) { off = tf_al(off + (uint32_t)t->nt * 128); off = tf_al(off + (uint32_t)t->nt * 128); }
    return off + 8192 + 65536 <= (8u << 20);
}
static int pass_linx(htp_graph *G)
{
    int n = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || (t->ip[22] & 1) || t->M <= 64 || (t->flags & (MBH_F_LN | MBH_F_PRE | MBH_F_WPF))) continue;
        if (!lin16p_fits(t, 1)) continue;
        t->ip[22] |= 1;
        n++;
    }
    return n;
}

/* band: constant-B matmuls on the fp16 linear (htp_fuse16 mmw: the W-direction resize, a 2-tap matrix) skip the
 * all-zero weight tiles: per column tile the k-tile range [k0, k1) holding every nonzero tile goes in ip[ct] (k0 | k1 << 16,
 * nt <= 16), ip[22] bit 13. Adding a zero tile product leaves the HMX accumulator unchanged: byte-identical. */
static int pass_band(htp_graph *G)
{
    int n = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || !G->oi[i].impl || strcmp(G->oi[i].impl, "hmx16_lin(mm)") || t->nt > 16 || !(t->ip[22] & 1)) continue;
        int tot = 0;
        for (int ct = 0; ct < t->nt; ct++) {
            int k0 = -1, k1 = 0;
            for (int k = 0; k < t->kt; k++) {
                const uint16_t *w = (const uint16_t *)(G->arena + t->w + ((size_t)ct * t->kt + k) * 2048);
                int nz = 0;
                for (int e = 0; e < 1024 && !nz; e++) nz = (w[e] & 0x7fff) != 0;
                if (nz) { if (k0 < 0) k0 = k; k1 = k + 1; }
            }
            if (k0 < 0) { k0 = 0; k1 = 1; }
            t->ip[ct] = k0 | (k1 << 16);
            tot += k1 - k0;
        }
        t->ip[22] |= 0x2000;
        if (getenv("HTP_TF_VERBOSE")) printf("HTP_TF band op %d M %d K %d N %d kt %d nt %d tiles %d of %d\n", i, t->M, t->K, t->N, t->kt, t->nt, tot, t->kt * t->nt);
        n++;
    }
    return n;
}

/* convnb: kh-offset fp16 convs (htp_fuse16 convk) use at least HTP_TF_CONVNB (default 4) row blocks, so the serial
 * first-block slab + pack and last-block epilogue are a small share (ip[23] bits 8-15; scheduling only, byte-identical) */
static int pass_convnb(htp_graph *G)
{
    const int nb = getenv("HTP_TF_CONVNB") ? atoi(getenv("HTP_TF_CONVNB")) : 4;
    int n = 0;
    if (nb < 2) return 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_CONV16) continue;
        const int nbg = t->ip[20] ? nb : (getenv("HTP_TF_CONVNBG") ? atoi(getenv("HTP_TF_CONVNBG")) : 0);   /* generic conv16 */
        if (nbg < 2) continue;
        t->ip[23] = (t->ip[23] & ~0xff00) | ((nbg > 255 ? 255 : nbg) << 8);
        n++;
    }
    return n;
}

/* convtv: the conv_transpose GEMM output stays in VTCM (MBH_CONVT on HMX, ip[23] = 0x7f03; byte-identical) */
static int pass_convtv(htp_graph *G)
{
    int n = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_CONVT || !t->ip[20] || t->ip[23]) continue;
        t->ip[23] = 0x7f03;
        n++;
    }
    return n;
}
/* rcswap: resize (rszh H taps -> constant-B W matmul) followed by a 1x1 conv with IC = OC, no activation: the conv runs
 * before the resize, at the low resolution (both linear, bilinear weights sum to 1: the same function, 4x fewer conv pixels
 * and no 4x-larger tensor round trip; the rounding points move, a numerics change inside the variant's class). The three
 * table entries are rewritten in place: conv (x -> scratch), rszh (scratch -> its old output), matmul (-> the conv's old
 * output). Opt-in HTP_TF_RCSWAP=1 (tradeoff: DA-V2 abs-rel 0.0017926 -> 0.0017954, 20.29 -> 19.96 ms). */
static int tf_reads(htp_graph *G, uint32_t off, int skip)
{
    int n = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        const mbh_op *t = &G->tab[i];
        if (i == skip || G->oi[i].npu != 1 || t->kind == MBH_NONE) continue;
        if (t->in0 == off || t->in1 == off || t->in2 == off) n++;
    }
    return n;
}
static int pass_rcswap(htp_graph *G, uint32_t *used)
{
    int n = 0;
    for (int r = 0; r < G->g.n_ops; r++) {
        mbh_op *R = &G->tab[r];
        if (G->oi[r].npu != 1 || R->kind != MBH_RSZH) continue;
        int m = -1, c = -1;
        for (int j = r + 1; j < G->g.n_ops && m < 0; j++) if (G->oi[j].npu == 1 && G->tab[j].kind != MBH_NONE) m = j;
        if (m < 0) continue;
        mbh_op *Mm = &G->tab[m];
        if (Mm->kind != MBH_LIN16 || Mm->in0 != R->out0 || Mm->ip[16] || (Mm->flags & MBH_F_ADD) || tf_reads(G, R->out0, m)) continue;
        for (int j = m + 1; j < G->g.n_ops && c < 0; j++) if (G->oi[j].npu == 1 && G->tab[j].kind != MBH_NONE) c = j;
        if (c < 0) continue;
        mbh_op *Cv = &G->tab[c];
        const int C = R->ip[0], H = R->ip[1], W = R->ip[2], OH = R->ip[3], W2 = Mm->N;
        if (Cv->kind != MBH_CONV16 || Cv->ip[20] || Cv->in0 != Mm->out0 || tf_reads(G, Mm->out0, c)) continue;
        const int32_t *q = Cv->ip;
        if (q[1] != C || q[4] != C || q[7] != 1 || q[8] != 1 || q[9] != 1 || q[10] != 1 || q[11] || q[12] || q[2] != OH || q[3] != W2 ||
            Cv->ip[16] || (Cv->flags & MBH_F_ADD) || Mm->M != C * OH || Mm->K != W) continue;
        const uint32_t sz = ((uint32_t)C * H * W * 2 + 4095) & ~4095u;
        if (*used + sz > G->tf_size) break;
        const uint32_t tmp = G->tf_off + *used;
        *used += sz;
        mbh_op cv = *Cv, rz = *R, mm = *Mm;
        const htp_opinfo oc = G->oi[c], orr = G->oi[r], om = G->oi[m];
        cv.in0 = R->in0; cv.out0 = tmp; cv.ip[2] = H; cv.ip[3] = W; cv.ip[5] = H; cv.ip[6] = W;
        rz.in0 = tmp;
        mm.out0 = Cv->out0;
        G->tab[r] = cv; G->tab[m] = rz; G->tab[c] = mm;
        G->oi[r] = oc; G->oi[m] = orr; G->oi[c] = om;
        G->oi[r].macs = oc.macs * (double)H * W / ((double)OH * W2);
        G->oi[r].impl = "hmx16_conv(rcswap)";
        n++;
    }
    return n;
}
/* rzmm: rszh (H taps) whose only reader is the row-pipelined W matmul: the matmul computes its A rows from the rszh input
 * in VTCM with rszh's arithmetic (lin16 ip[22] bit 11, ip[17] = tap table, ip[20] = H, ip[21] = OH); the H-resized tensor
 * no longer goes through DDR. Byte-identical. HTP_TF_NORZMM=1: off. */
static int pass_rzmm(htp_graph *G)
{
    int n = 0;
    for (int r = 0; r < G->g.n_ops; r++) {
        mbh_op *R = &G->tab[r];
        if (G->oi[r].npu != 1 || R->kind != MBH_RSZH) continue;
        int m = -1;
        for (int j = r + 1; j < G->g.n_ops && m < 0; j++) if (G->oi[j].npu == 1 && G->tab[j].kind != MBH_NONE) m = j;
        if (m < 0) continue;
        mbh_op *Mm = &G->tab[m];
        const int C = R->ip[0], H = R->ip[1], W = R->ip[2], OH = R->ip[3];
        if (Mm->kind != MBH_LIN16 || Mm->in0 != R->out0 || Mm->ip[16] || (Mm->flags & MBH_F_ADD) || !(Mm->ip[22] & 1) ||
            (Mm->ip[22] & 0x4900) || Mm->M != C * OH || Mm->K != W || tf_reads(G, R->out0, m)) continue;
        mbh_op t = *Mm;
        t.in0 = R->in0; t.ip[17] = (int32_t)R->cs; t.ip[20] = H; t.ip[21] = OH; t.ip[22] |= 0x800;
        /* VTCM: the lin16p layout + C H rows of Kp halves */
        if (!lin16p_fits(&t, 0)) continue;
        {
            const uint32_t extra = (uint32_t)C * H * t.kt * 64 + 2048;
            mbh_op u = t; (void)u;
            uint32_t RC = 64, Kp = (uint32_t)t.kt * 32, pcb = (uint32_t)t.nt * 64, sstr = Kp * 2;
            uint32_t off = tf_al((uint32_t)t.nt * 256);
            off = tf_al(off + (uint32_t)t.nt * t.kt * 2048);
            for (int b = 0; b < 4; b++) off = tf_al(off + RC * sstr);
            for (int b = 0; b < 4; b++) off = tf_al(off + RC * pcb);
            if (off + extra + 8192 + 65536 > (8u << 20)) continue;
        }
        *Mm = t;
        R->kind = MBH_NONE; G->oi[r].npu = 2; G->oi[r].impl = "fused";
        G->oi[m].impl = "hmx16_lin(rz+mm)";
        n++;
    }
    return n;
}
static int pass_merge(htp_graph *G);
static uint32_t g_tf_used;
int htp_fuse_tf(htp_graph *G)
{
    int na = 0, nl = 0, nw = 0, nx = 0;
    const int nm = pass_merge(G);
    const int nr = (G->tf_off && tf_noenv("HTP_TF_RCSWAP")) ? pass_rcswap(G, &g_tf_used) : 0;
    const int nv = tf_noenv("HTP_TF_NOCONVTV") ? 0 : pass_convtv(G);
    if (!tf_noenv("HTP_TF_NOLINX")) nx = pass_linx(G);
    if (!tf_noenv("HTP_TF_NOATTF")) na = pass_attf(G);
    if (!tf_noenv("HTP_TF_NOLNFA")) nl = pass_lnfa(G);
    if (!tf_noenv("HTP_TF_NOWES")) nw = pass_wes(G);
    const int nb = tf_noenv("HTP_TF_NOBAND") ? 0 : pass_band(G);
    const int nz = tf_noenv("HTP_TF_RZMM") ? pass_rzmm(G) : 0;   /* opt-in: byte-identical, measured break-even (1.19 vs 1.22 ms) */
    const int nc = pass_convnb(G);
    if (tf_noenv("HTP_TF_LN2P"))                                 /* opt-in two-pass fused layer norm (numerics change) */
        for (int i = 0; i < G->g.n_ops; i++) if (G->tab[i].kind == MBH_LIN16 && (G->tab[i].ip[22] & 0x100)) G->tab[i].ip[22] |= 2;
    if (tf_noenv("HTP_TF_NOLN4"))                                /* fused layer norms one row at a time (ln_rows4 off) */
        for (int i = 0; i < G->g.n_ops; i++) if (G->tab[i].kind == MBH_LIN16) G->tab[i].ip[22] |= 0x8000;
    printf("HTP_FUSE_TF %s attf=%d linx=%d lnfa=%d wes=%d band=%d convnb=%d merge=%d convtv=%d rcswap=%d rzmm=%d\n", G->tag, na, nx, nl, nw, nb, nc, nm, nv, nr, nz);
    return na + nl;
}

/* pfskip: the cross-op weight prefetch of a range starts after the range-start input copies (the student's window / cond
 * packing: tiny UDMA copies otherwise queue behind the first 1 MB weight burst, 5-10 us each). Default: the op after the
 * last MBH_COPY2D before the second MBH_F_WPF linear (student: op 6; 0.569 -> 0.541 ms per step); HTP_TF_PFSKIP = n sets
 * the offset, 0 = off. ring_kb bits 16-23 of the range message. */
uint32_t htp_tf_wpf_bits(htp_graph *G)
{
    int n = 0;
    if (getenv("HTP_TF_PFSKIP")) n = atoi(getenv("HTP_TF_PFSKIP"));
    else {
        int nl = 0, last = -1;
        for (int i = 0; i < G->g.n_ops && nl < 2; i++) {
            const mbh_op *t = &G->tab[i];
            if (G->oi[i].npu != 1) continue;
            if (t->kind == MBH_LIN16 && (t->flags & MBH_F_WPF)) nl++;
            else if (t->kind == MBH_COPY2D) last = i;
        }
        n = last + 1;
    }
    return (uint32_t)(n < 0 ? 0 : n > 255 ? 255 : n) << 16;
}

/* merge (decode-like graphs: every fp16 linear has M <= 64 rows, the cross-op weight prefetch regime): 2-4 consecutive
 * plain fp16 linears (no epilogue, same input rows, K, M, N = 256 = 8 column tiles each, e.g. q / k / v) become one linear
 * whose weights / bias banks are the concatenation (copied into a reserved arena region) and whose panel j (one per
 * sub-linear) is written to sub-linear j's own output tensor (lin16 ip[22] bit 14, ip[0..3] outputs, ip[4] count, ip[5]
 * tiles each). Every output column is the same HMX sum as before: byte-identical. One staging + pack and one op instead of
 * 2-4. HTP_TF_NOMERGE=1: off. */
static int tf_f16(void) { return getenv("HTP_F16HMX") && atoi(getenv("HTP_F16HMX")); }
size_t htp_tf_reserve(htp_graph *G, size_t off)
{
    k3_graph *g = &G->g;
    G->tf_off = G->tf_size = 0;
    if (!tf_f16() || tf_noenv("HTP_TF_NOMERGE") || getenv("HTP_NOFUSE")) return off;
    size_t need = 0;
    for (int i = 0; i < g->n_ops; i++) {                      /* fp16 linears whose input feeds another fp16 linear of the same K */
        const k3_op *op = &g->ops[i];
        if (op->kind != K_LINEAR || g->t[op->in[0]].dtype != DT_F16) continue;
        int share = 0;
        for (int j = 0; j < g->n_ops && !share; j++)
            if (j != i && g->ops[j].kind == K_LINEAR && g->ops[j].in[0] == op->in[0] && g->ops[j].ip[1] == op->ip[1]) share = 1;
        if (!share) continue;
        const size_t K = (size_t)op->ip[1], N = (size_t)op->ip[2], kt = (K + 63) / 64 * 2, nt = (N + 63) / 64 * 2;
        need += nt * kt * 2048 + nt * 256 + 4096;
    }
    int c11 = 0;
    for (int i = 0; i < g->n_ops; i++) if (g->ops[i].kind == K_CONV2D && g->ops[i].ip[7] == 1 && g->ops[i].ip[8] == 1) c11 = 1;
    if (c11) need += 4u << 20;                                 /* rcswap scratch (low-resolution conv outputs) */
    if (!need || need > (128u << 20)) return off;
    off = (off + 4095) & ~(size_t)4095;
    G->tf_off = (uint32_t)off;
    G->tf_size = (uint32_t)need + 65536;
    return off + need + 65536;
}
static int pass_merge(htp_graph *G)
{
    k3_graph *g = &G->g;
    if (!G->tf_off) return 0;
    uint32_t used = 0;
    int n = 0;
    g_tf_used = 0;
    for (int i = 0; i < g->n_ops; i++) {
        mbh_op *t = &G->tab[i];
        /* plain kernel (M <= 64: one panel of 8 tiles per sub-linear) or row-pipelined kernel (ip[22] == 1: whole rows) */
        #define PLAIN(u) ((u)->kind == MBH_LIN16 && (u)->flags == (MBH_F_IN16 | MBH_F_OUT16) && !(u)->ip[16] && !(u)->ip[18] && \
                          !(u)->ip[19] && (u)->N == (u)->nt * 32 && \
                          ((!(u)->ip[22] && (u)->nt == 8 && (u)->M <= 64) || ((u)->ip[22] == 1 && (u)->M > 64)))
        if (G->oi[i].npu != 1 || !PLAIN(t)) continue;
        int grp[4] = {i}, ng = 1;
        for (int j = i + 1; j < g->n_ops && ng < 4; j++) {
            if (G->oi[j].npu == 2 && G->tab[j].kind == MBH_NONE) continue;      /* fused op */
            mbh_op *u = &G->tab[j];
            if (G->oi[j].npu != 1 || !PLAIN(u) || u->in0 != t->in0 || u->M != t->M || u->K != t->K || u->kt != t->kt || u->nt != t->nt ||
                u->ip[22] != t->ip[22]) break;
            int clash = 0;                                        /* no sub-linear reads another's output */
            for (int x = 0; x < ng; x++) if (G->tab[grp[x]].out0 == u->in0) clash = 1;
            if (clash) break;
            grp[ng++] = j;
        }
        #undef PLAIN
        if (ng < 2) continue;
        const uint32_t wsz = (uint32_t)t->nt * t->kt * 2048, bsz = (uint32_t)t->nt * 256;
        const uint32_t tot = (uint32_t)ng * (wsz + bsz) + 4096;
        if (used + tot > G->tf_size) break;
        mbh_op m = *t;
        m.N = t->N * ng; m.n0 = m.N; m.nt = t->nt * ng;
        for (int x = 0; x < ng; x++) m.ip[x] = (int32_t)G->tab[grp[x]].out0;
        m.ip[4] = ng; m.ip[5] = t->nt;
        m.ip[22] |= 0x4000;
        if ((m.ip[22] & 1) && !lin16p_fits(&m, 0)) continue;
        const uint32_t woff = G->tf_off + used, boff = woff + (uint32_t)ng * wsz;
        for (int x = 0; x < ng; x++) {
            const mbh_op *u = &G->tab[grp[x]];
            memcpy(G->arena + woff + (size_t)x * wsz, G->arena + u->w, wsz);
            memcpy(G->arena + boff + (size_t)x * bsz, G->arena + u->bank, bsz);
        }
        used = (used + tot + 4095) & ~4095u;
        m.w = woff; m.bank = boff;
        double macs = 0;
        for (int x = 0; x < ng; x++) macs += G->oi[grp[x]].macs;
        for (int x = 1; x < ng; x++) { G->tab[grp[x]].kind = MBH_NONE; G->oi[grp[x]].npu = 2; G->oi[grp[x]].impl = "fused"; }
        *t = m;
        G->oi[i].impl = ng == 3 ? "hmx16_lin+merge3" : ng == 2 ? "hmx16_lin+merge2" : "hmx16_lin+merge4";
        G->oi[i].macs = macs;
        n++;
        i = grp[ng - 1];
    }
    g_tf_used = (used + 4095) & ~4095u;
    return n;
}
