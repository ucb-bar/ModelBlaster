/* htp arena liveness reuse (vq-fd-kernels, opt-in HTP_REUSE=K): activation tensors share arena space when their live
 * intervals do not overlap. Today every TK_BUF tensor has its own slot (CLIPSeg 5-prompt 429 MB of activations, live
 * peak 17 MB), so a few graphs exhaust what one process can map on the DSP (A22 / Q360: the first DSP range fails).
 *
 * Intervals come from a dry prepare with the distinct layout (all fusion passes run, nothing is mapped): per tensor the
 * IR ops reading / writing it (aliases resolved to their base) plus every NPU op whose op-table entry touches it
 * (in0..in2 / out0..out2 offsets mapped back to tensors: fused leaders that write a later op's output, merged q / k / v,
 * fused norms), widened by K ops on both sides for kernel-private offsets this scan does not see. Graph inputs and
 * outputs are live for the whole graph. Placement: first-fit in order of interval start, sizes as htp_prepare rounds them.
 * htp_prepare then prepares again on the shared layout and compares the decisions of both passes (per op: npu, impl,
 * table kind, flags; ip[] carries arena offsets that move with the layout); any difference falls back to the distinct layout (HTP_REUSE fallback line).
 * Every tensor still has one producer writing its base address, so the DSP's VTCM forwarding (keyed by DDR address, killed
 * when an op writes that address) stays exact. --check / feed modes write tensors out of op order: run them without it. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"

typedef struct { int t; int a, b; size_t off, sz; } rv_t;

static size_t rv_size(k3_graph *g, int t) { return ((size_t)g->t[t].nelem * k3_esz(g->t[t].dtype) + 255) & ~(size_t)127; }
static int rv_base(k3_graph *g, int t) { return g->t[t].kind == TK_ALIAS ? (int)g->t[t].a : t; }
static int rv_cmp(const void *x, const void *y)
{
    const rv_t *a = x, *b = y;
    return a->a != b->a ? (a->a > b->a) - (a->a < b->a) : (a->t > b->t) - (a->t < b->t);
}

/* after a dry (distinct-layout) prepare: per TK_BUF tensor its offset relative to the first tensor; returns the bytes */
size_t htp_reuse_plan(htp_graph *G, int margin, size_t *place)
{
    k3_graph *g = &G->g;
    const int nt = g->n_tensors, no = g->n_ops;
    int *a = malloc(sizeof(int) * nt), *b = malloc(sizeof(int) * nt);
    for (int t = 0; t < nt; t++) { a[t] = 1 << 30; b[t] = -1; }
#define TOUCH(t_, i_) do { const int u_ = rv_base(g, t_); if (u_ >= 0 && g->t[u_].kind == TK_BUF) { if ((i_) < a[u_]) a[u_] = (i_); if ((i_) > b[u_]) b[u_] = (i_); } } while (0)
    for (int i = 0; i < no; i++) {
        const k3_op *op = &g->ops[i];
        for (int j = 0; j < op->nin; j++) if (op->in[j] >= 0) TOUCH(op->in[j], i);
        for (int j = 0; j < op->nout; j++) if (op->out[j] >= 0) TOUCH(op->out[j], i);
    }
    /* op-table offsets -> tensors (distinct layout: [off, off + size) are disjoint) */
    int *byoff = malloc(sizeof(int) * nt), nb = 0;
    for (int t = 0; t < nt; t++) if (g->t[t].kind == TK_BUF) byoff[nb++] = t;
    for (int x = 1; x < nb; x++)                         /* insertion sort by offset (tensor order is nearly sorted) */
        for (int y = x; y > 0 && htp_off(G, byoff[y]) < htp_off(G, byoff[y - 1]); y--) { const int s = byoff[y]; byoff[y] = byoff[y - 1]; byoff[y - 1] = s; }
    for (int i = 0; i < no; i++) {
        if (G->oi[i].npu != 1) continue;
        const mbh_op *e = &G->tab[i];
        const uint32_t offs[6] = {e->in0, e->in1, e->in2, e->out0, e->out1, e->out2};
        for (int k = 0; k < 6; k++) {
            const uint32_t o = offs[k];
            if (!o) continue;
            int lo = 0, hi = nb - 1, f = -1;
            while (lo <= hi) {
                const int m = (lo + hi) / 2;
                if (htp_off(G, byoff[m]) <= o) { f = m; lo = m + 1; } else hi = m - 1;
            }
            if (f >= 0 && o < htp_off(G, byoff[f]) + rv_size(g, byoff[f])) TOUCH(byoff[f], i);
        }
    }
#undef TOUCH
    for (int k = 0; k < g->n_in; k++) { const int t = rv_base(g, g->inputs[k]); a[t] = -1; b[t] = no; }
    for (int k = 0; k < g->n_out; k++) { const int t = rv_base(g, g->outputs[k]); a[t] = -1; b[t] = no; }
    rv_t *v = malloc(sizeof(rv_t) * (nb + 1));
    int n = 0;
    for (int x = 0; x < nb; x++) {
        const int t = byoff[x];
        if (b[t] < 0) { a[t] = -1; b[t] = no; }          /* never touched: keep it alive throughout (own slot) */
        v[n].t = t; v[n].a = a[t] - margin; v[n].b = b[t] + margin; v[n].sz = rv_size(g, t); v[n].off = 0; n++;
    }
    qsort(v, (size_t)n, sizeof(rv_t), rv_cmp);
    size_t top = 0;
    for (int x = 0; x < n; x++) {                        /* first fit against the placed intervals that overlap in time */
        size_t off = 0;
        for (int moved = 1; moved;) {
            moved = 0;
            for (int y = 0; y < x; y++)
                if (v[y].a <= v[x].b && v[x].a <= v[y].b && off < v[y].off + v[y].sz && v[y].off < off + v[x].sz) { off = v[y].off + v[y].sz; moved = 1; }
        }
        v[x].off = off;
        if (off + v[x].sz > top) top = off + v[x].sz;
        place[v[x].t] = off;
    }
    size_t all = 0;
    for (int x = 0; x < n; x++) all += v[x].sz;
    printf("HTP_REUSE %s plan margin=%d tensors=%d distinct_MB=%.1f shared_MB=%.1f\n", G->tag, margin, n, all / 1048576.0, top / 1048576.0);
    free(a); free(b); free(byoff); free(v);
    return (top + 4095) & ~(size_t)4095;
}

/* decisions of a prepare, for the dry / real comparison */
typedef struct { int npu; const char *impl; uint32_t kind, flags; int32_t ip[8]; } rv_dec;
void *htp_reuse_snap(htp_graph *G)
{
    rv_dec *d = calloc((size_t)G->g.n_ops, sizeof(rv_dec));
    for (int i = 0; i < G->g.n_ops; i++) {
        d[i].npu = G->oi[i].npu; d[i].impl = G->oi[i].impl;
        if (G->oi[i].npu) { d[i].kind = G->tab[i].kind; d[i].flags = G->tab[i].flags; memcpy(d[i].ip, &G->tab[i].ip[16], sizeof d[i].ip); }
    }
    return d;
}
int htp_reuse_same(htp_graph *G, const void *snap)
{
    const rv_dec *d = snap;
    for (int i = 0; i < G->g.n_ops; i++) {
        const int npu = G->oi[i].npu;
        const char *im = G->oi[i].impl;
        if (d[i].npu != npu || (d[i].impl != im && (!d[i].impl || !im || strcmp(d[i].impl, im)))) { printf("HTP_REUSE %s op %d decision differs\n", G->tag, i); return 0; }
        if (npu && (d[i].kind != G->tab[i].kind || d[i].flags != G->tab[i].flags)) {   /* ip[] holds arena offsets: not compared */
            printf("HTP_REUSE %s op %d table entry differs\n", G->tag, i);
            return 0;
        }
    }
    return 1;
}
