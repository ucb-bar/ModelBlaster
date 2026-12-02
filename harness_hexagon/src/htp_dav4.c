/* htp: DA-V2 head passes of the htp-qnn252 round-4 DA-V2 agent (dav4) for the opt-in fp16 HMX plan variant
 * (HTP_F16HMX=1); run at the end of htp_fuse16, after htp_fuse_tf. Each pass is off with its own HTP_DAV4_NO<PASS>=1.
 *
 *   s2d    generic MBH_CONV16 with SH = SW = 2 (the DPT reassemble stride-2 3x3 conv): the input is dealt once into four
 *          space-to-depth planes per channel laid out with the slab row stride and zero margins, the X^T pack reads them
 *          in place (no per-(ic, kh, phase) slab UDMA); conv16 ip[19] bit 0. Same X^T values for every kept pixel:
 *          byte-identical.
 *   add2   a kh-offset conv with a fused residual add (htp_fuse16 convres) whose sum is read only by a second same-shape
 *          add with an earlier tensor (the DPT fusion block's add of the previous stage): the second add in the same
 *          unpack, RN16(RN16(RN16(conv) + x) + x2) as the two unfused ops round; conv16 ip[19] bit 4, in1 = x2.
 *   arena  cross-kernel VTCM arena for the DPT head: a tensor written by a kh-offset 3x3 conv (pad 1, same size) and read
 *          only by later such convs, as their input or residual addend, with nothing but such convs running in between,
 *          lives in a host-planned region at the top of VTCM as a padded [C][H + 2][OWq] tensor (the consumers' slab
 *          layout, zero margins): the producer's unpack writes it (no output UDMA), consumers pack from it in place (no
 *          slab UDMA) and read the addend in place. Live intervals placed first-fit; every conv inside an interval gets
 *          ip[19] bit 5 and nout = the region size (its own scratch stays below it); n0 / n1 / n2 = offset + 1 of the
 *          input / output / addend. Same values everywhere: byte-identical. HTP_DAV4_ARENA_KB caps the region (3072). */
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
        if (t->ip[22]) continue;                         /* vq-ports HTP_C16DDR: DDR column-phase planes, not the VTCM s2d planes */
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

static int ar_conv(htp_graph *G, int i)
{
    const mbh_op *t = &G->tab[i];
    return G->oi[i].npu == 1 && t->kind == MBH_CONV16 && t->ip[20] && t->ip[7] == 3 && t->ip[8] == 3 && t->ip[11] == 1 && t->ip[12] == 1 &&
           t->ip[5] == t->ip[2] && t->ip[6] == t->ip[3] && t->ip[9] == 1 && t->ip[10] == 1 &&
           (t->ip[1] & 31) == 0 && (t->ip[4] & 31) == 0;   /* vq-ports C684: arena chains with 48 channels gave wrong outputs */
}
static int ovl(uint32_t a, uint32_t na, uint32_t b, uint32_t nb) { return a < b + nb && b < a + na; }
static int pass_arena(htp_graph *G)
{
    k3_graph *g = &G->g;
    const uint32_t cap = (getenv("HTP_DAV4_ARENA_KB") ? (uint32_t)atoi(getenv("HTP_DAV4_ARENA_KB")) : 3072u) << 10;
    enum { MAXT = 64 };
    int tp[MAXT], tq[MAXT], nt = 0;
    uint32_t tsz[MAXT], toff[MAXT];
    int trd[MAXT][4], trk[MAXT][4], tnr[MAXT];
    for (int P = 0; P < g->n_ops && nt < MAXT; P++) {
        if (!ar_conv(G, P)) continue;
        const mbh_op *t = &G->tab[P];
        const uint32_t o = t->out0, B = (uint32_t)t->ip[4] * t->ip[5] * t->ip[6] * 2;
        int bad = 0, nr = 0, Q = -1;
        for (int x = 0; x < g->n_out; x++) if (ovl(htp_off(G, g->outputs[x]), (uint32_t)htp_tbytes(G, g->outputs[x]), o, B)) bad = 1;
        for (int i = P + 1; i < g->n_ops && !bad; i++) {
            const mbh_op *u = &G->tab[i];
            if (G->oi[i].npu == 2 || u->kind == MBH_NONE) continue;
            if (G->oi[i].npu != 1) { bad = 1; break; }
            const uint32_t ins[3] = {u->in0, u->in1, u->in2};
            int rk = -1;
            for (int k = 0; k < 3; k++) {
                if (!ovl(ins[k], 1, o, B)) continue;
                if (!ar_conv(G, i) || ins[k] != o || k == 1 || (k == 2 && !(u->flags & MBH_F_ADD)) || rk >= 0 || u->ip[4] != t->ip[4] ||
                    u->ip[5] != t->ip[5] || u->ip[6] != t->ip[6] || (k == 0 && u->ip[1] != t->ip[4])) { bad = 1; break; }
                rk = k;
            }
            if (bad) break;
            if (rk >= 0) { if (nr == 4) { bad = 1; break; } trd[nt][nr] = i; trk[nt][nr] = rk; nr++; Q = i; }
            if (ovl(u->out0, 1, o, B) || ovl(u->out1, 1, o, B) || ovl(u->out2, 1, o, B)) break;   /* rewritten: later reads are another tensor */
            if (nr == 0 && !ar_conv(G, i)) break;
        }
        if (bad || nr == 0) continue;
        for (int i = P + 1; i < Q && !bad; i++)                 /* only arena-aware convs may run inside the interval */
            if (G->oi[i].npu == 1 && G->tab[i].kind != MBH_NONE && !ar_conv(G, i)) bad = 1;
        if (bad) continue;
        const int OWq = (t->ip[6] + 2 + 31) & ~31;
        tp[nt] = P; tq[nt] = Q; tnr[nt] = nr;
        tsz[nt] = ((uint32_t)t->ip[4] * (t->ip[5] + 2) * OWq * 2 + 2047) & ~2047u;
        nt++;
    }
    /* first-fit placement in op order */
    uint32_t A = 0;
    int ok[MAXT];
    for (int a = 0; a < nt; a++) {
        ok[a] = 0;
        uint32_t off = 0;
        for (int again = 1; again;) {
            again = 0;
            for (int b = 0; b < a; b++)
                if (ok[b] && tp[b] <= tq[a] && tp[a] <= tq[b] && ovl(off, tsz[a], toff[b], tsz[b])) { off = toff[b] + tsz[b]; again = 1; }
        }
        if (off + tsz[a] + 4096 > cap) continue;
        toff[a] = off; ok[a] = 1;
        if (off + tsz[a] + 4096 > A) A = off + tsz[a] + 4096;
    }
    int n = 0;
    for (int a = 0; a < nt; a++) {
        if (!ok[a]) continue;
        G->tab[tp[a]].n1 = (int32_t)toff[a] + 1;
        for (int r = 0; r < tnr[a]; r++) {
            mbh_op *u = &G->tab[trd[a][r]];
            if (trk[a][r] == 0) u->n0 = (int32_t)toff[a] + 1; else u->n2 = (int32_t)toff[a] + 1;
        }
        for (int i = tp[a]; i <= tq[a]; i++)
            if (G->oi[i].npu == 1 && G->tab[i].kind == MBH_CONV16) { G->tab[i].ip[19] |= 32; G->tab[i].nout = (int32_t)A; }
        if (getenv("HTP_DAV4_DUMP")) printf("DAV4_ARENA t %d op %d -> %d (%d readers) off %u size %u\n", a, tp[a], tq[a], tnr[a], toff[a], tsz[a]);
        n++;
    }
    if (n) printf("HTP_DAV4_ARENA %s tensors=%d kb=%u\n", G->tag, n, A >> 10);
    return n;
}

int htp_fuse_dav4(htp_graph *G)
{
    const int na = d4_noenv("HTP_DAV4_NOADD2") ? 0 : pass_add2(G);
    const int ns = d4_noenv("HTP_DAV4_NOS2D") ? 0 : pass_s2d(G);
    const int nr = d4_noenv("HTP_DAV4_NOARENA") ? 0 : pass_arena(G);
    printf("HTP_FUSE_DAV4 %s s2d=%d add2=%d arena=%d\n", G->tag, ns, na, nr);
    return ns + na + nr;
}
