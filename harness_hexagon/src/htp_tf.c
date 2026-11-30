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
        }
        if (tf_noenv("HTP_TF_NOKC")) t->ip[22] = 1;          /* experiment: no key centring (one key limb; numerics change) */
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

int htp_fuse_tf(htp_graph *G)
{
    int na = 0, nl = 0, nw = 0, nx = 0;
    if (!tf_noenv("HTP_TF_NOLINX")) nx = pass_linx(G);
    if (!tf_noenv("HTP_TF_NOATTF")) na = pass_attf(G);
    if (!tf_noenv("HTP_TF_NOLNFA")) nl = pass_lnfa(G);
    if (!tf_noenv("HTP_TF_NOWES")) nw = pass_wes(G);
    printf("HTP_FUSE_TF %s attf=%d linx=%d lnfa=%d wes=%d\n", G->tag, na, nx, nl, nw);
    return na + nl;
}
