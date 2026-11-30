/* htp: DA-V2 head passes of the htp-qnn252 round-4 DA-V2 agent (dav4) for the opt-in fp16 HMX plan variant
 * (HTP_F16HMX=1); run at the end of htp_fuse16, after htp_fuse_tf. Each pass is off with its own HTP_DAV4_NO<PASS>=1.
 *
 *   s2d    generic MBH_CONV16 with SH = SW = 2 (the DPT reassemble stride-2 3x3 conv): the input is dealt once into four
 *          space-to-depth planes per channel laid out with the slab row stride and zero margins, the X^T pack reads them
 *          in place (no per-(ic, kh, phase) slab UDMA); conv16 ip[19] bit 0. Same X^T values for every kept pixel:
 *          byte-identical.
 *   add2   a kh-offset conv with a fused residual add (htp_fuse16 convres) whose sum is read only by a second same-shape
 *          add with an earlier tensor (the DPT fusion block's add of the previous stage): the second add in the same
 *          unpack, RN16(RN16(RN16(conv) + x) + x2) as the two unfused ops round; conv16 ip[19] bit 4, in1 = x2. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"

static int d4_noenv(const char *k) { return getenv(k) && atoi(getenv(k)); }

static int pass_s2d(htp_graph *G)
{
    int n = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_CONV16 || t->ip[20] || t->ip[9] != 2 || t->ip[10] != 2 || t->ip[13] != 1) continue;
        t->ip[19] |= 1 | (getenv("HTP_DAV4_DBG") ? atoi(getenv("HTP_DAV4_DBG")) << 1 : 0);   /* debug bits 1.. */
        n++;
    }
    return n;
}

static int d4_base(k3_graph *g, int t) { return g->t[t].kind == TK_ALIAS ? (int)g->t[t].a : t; }
static int d4_producer(k3_graph *g, int t)
{
    t = d4_base(g, t);
    for (int q = 0; q < g->n_ops; q++)
        for (int y = 0; y < g->ops[q].nout; y++)
            if (g->ops[q].out[y] == t) return q;
    return -1;
}
/* the only op reading T (or a full view of it), -1 if none / several / a partial view / a graph output */
static int d4_sole(htp_graph *G, int T)
{
    k3_graph *g = &G->g;
    int n = 0, rd = -1;
    for (int o = 0; o < g->n_out; o++) if (g->outputs[o] == T) return -1;
    for (int q = 0; q < g->n_ops; q++)
        for (int x = 0; x < g->ops[q].nin; x++) {
            const int t = g->ops[q].in[x];
            if (t == T || (g->t[t].kind == TK_ALIAS && g->t[t].a == T)) {
                if (t != T && (g->t[t].b != 0 || g->t[t].nelem != g->t[T].nelem)) return -1;
                n++; rd = q;
            }
        }
    return n == 1 ? rd : -1;
}
static int d4_is(k3_graph *g, int t, int T) { return t == T || (g->t[t].kind == TK_ALIAS && g->t[t].a == T && g->t[t].b == 0); }

static int pass_add2(htp_graph *G)
{
    k3_graph *g = &G->g;
    int n = 0;
    for (int c = 0; c < g->n_ops; c++) {
        mbh_op *t = &G->tab[c];
        if (G->oi[c].npu != 1 || t->kind != MBH_CONV16 || !t->ip[20] || !(t->flags & MBH_F_ADD) || t->ip[16] || (t->ip[19] & 16)) continue;
        const int a = d4_sole(G, g->ops[c].out[0]);                   /* the first add, fused into the conv */
        if (a < 0 || g->ops[a].kind != K_ADD || G->tab[a].kind != MBH_NONE || G->oi[a].npu != 2) continue;
        const int S = g->ops[a].out[0], a2 = d4_sole(G, S);
        if (a2 < 0 || g->ops[a2].kind != K_ADD || G->tab[a2].kind != MBH_EW || G->oi[a2].npu != 1) continue;
        mbh_op *e = &G->tab[a2];
        if ((e->flags & (MBH_F_IN16 | MBH_F_OUT16)) != (MBH_F_IN16 | MBH_F_OUT16) || e->ip[0] != 0 || e->ip[7] != 2 || !(e->flags & (1u << 11))) continue;
        if ((int64_t)e->ip[1] * e->ip[2] != (int64_t)g->ops[c].ip[4] * g->ops[c].ip[5] * g->ops[c].ip[6] || e->ip[3] != e->ip[2] || e->ip[4] != e->ip[2]) continue;
        const int X = d4_is(g, g->ops[a2].in[0], S) ? g->ops[a2].in[1] : d4_is(g, g->ops[a2].in[1], S) ? g->ops[a2].in[0] : -1;
        if (X < 0 || d4_is(g, X, S) || g->t[X].dtype != DT_F16 || g->t[g->ops[a2].out[0]].dtype != DT_F16 || d4_producer(g, X) >= c) continue;
        if (g->ops[a2].ip[0] != (int64_t)g->ops[c].ip[4] * g->ops[c].ip[5] * g->ops[c].ip[6]) continue;
        t->in1 = htp_off(G, X);
        t->out0 = e->out0;
        t->ip[19] |= 16;
        e->kind = MBH_NONE; G->oi[a2].npu = 2; G->oi[a2].impl = "fused";
        G->oi[c].impl = "hmx16_convk+add2";
        n++;
    }
    return n;
}

int htp_fuse_dav4(htp_graph *G)
{
    const int na = d4_noenv("HTP_DAV4_NOADD2") ? 0 : pass_add2(G);
    const int ns = d4_noenv("HTP_DAV4_NOS2D") ? 0 : pass_s2d(G);
    printf("HTP_FUSE_DAV4 %s s2d=%d add2=%d\n", G->tag, ns, na);
    return ns + na;
}
