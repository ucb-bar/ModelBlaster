/* vq-dlm-resident: DDPM loop hoisting for the htp kind (opt-in HTP_HOIST=1 at prepare; byte-identical outputs).
 *
 * A DDPM action runs the denoiser graph `steps` times. The graph inputs are x (input 0, changes every step), the
 * timestep embedding row (input 1: one row of the temb table, the same row at step s of every action) and the cond
 * window (input 2: fixed within an action). Per tensor the planner tracks which inputs its elements depend on:
 *   CONST (weights only), C (cond only), T (temb only), SPLIT (elements [e0, e1) on temb only, the rest on cond only)
 *   or X (x, or a mix of temb and cond in one element: must be recomputed every step).
 * Row-wise kinds keep the split (linear: rows; cast / add / mul / softplus / tanh / gelu / silu / sigmoid / relu /
 * mul_scalar: elements; catn with outer = 1: parts), every other kind gives X unless all its inputs share one class.
 * For the student: the obs embedding is C, the timestep token's path (temb cast, cond-encoder MLP on the token row)
 * is T, the memory tensor and the 12 cross-attention K / V projections are SPLIT (row 0 = timestep token).
 *
 * Steps after the first of an action run a second op table (tab2, in the arena after the packed op data) in which
 * every NPU op whose outputs are not X is MBH_NONE. Its outputs keep valid values: C parts from the action's first
 * step (full table; every tensor owns its arena buffer, no reuse), T parts from a host cache keyed by the temb row:
 * after a full-table step with key k the T elements of the frontier tensors (outputs of skipped ops read by ops that
 * still run) are copied into cache[k]; before a tab2 step they are written back. A step runs tab2 only when cache[k]
 * holds its key (the first action of a run fills it with full-table steps). The full table marks the skipped linears
 * MBH_F_HOIST so the DSP's cross-step weight residency (mbhtp_pf.c) keeps the weights tab2 still streams.
 * Refused (full table every step) with HTP_REUSE (shared activation layout), CPU-fallback ops or other input layouts. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"

enum { HZ_CONST = 0, HZ_C = 1, HZ_T = 2, HZ_SPLIT = 3, HZ_X = 4 };
typedef struct { uint32_t off, bytes; } hz_patch;
typedef struct htp_hoist {
    uint32_t tab2_off;
    int nskip, npatch;
    hz_patch *p;
    uint32_t pbytes;                    /* bytes per cache entry */
    int nkey, *keys;
    uint8_t *cache;                     /* nkey x pbytes */
    int cur_full;                       /* the step being run uses the full table */
    long n_full, n_tab2;
} htp_hoist;

static int hz_on(void) { return getenv("HTP_HOIST") && atoi(getenv("HTP_HOIST")); }

size_t htp_hoist_reserve(htp_graph *G, size_t off)
{
    if (!hz_on()) return off;
    G->tab2_off = (uint32_t)off;
    return (off + sizeof(mbh_op) * (size_t)G->g.n_ops + 4095) & ~(size_t)4095;
}

static int ew_kind(int k)
{
    return k == K_CAST || k == K_ADD || k == K_MUL || k == K_SOFTPLUS || k == K_TANH || k == K_GELU || k == K_GELU_EXACT ||
           k == K_SILU || k == K_SIGMOID || k == K_RELU || k == K_MUL_SCALAR;
}

typedef struct { int cls; int64_t e0, e1; } hz_t;

/* class of an elementwise combination of a and b over the same elements */
static hz_t hz_comb(hz_t a, hz_t b, int64_t n)
{
    if (a.cls == HZ_CONST) return b;
    if (b.cls == HZ_CONST) return a;
    if (a.cls == HZ_X || b.cls == HZ_X) return (hz_t){HZ_X, 0, 0};
    if (a.cls == b.cls && (a.cls != HZ_SPLIT || (a.e0 == b.e0 && a.e1 == b.e1))) return a;
    (void)n;
    return (hz_t){HZ_X, 0, 0};          /* temb and cond meet in one element */
}
static hz_t hz_norm(hz_t a, int64_t n)
{
    if (a.cls != HZ_SPLIT) return a;
    if (a.e0 >= a.e1) return (hz_t){HZ_C, 0, 0};
    if (a.e0 == 0 && a.e1 >= n) return (hz_t){HZ_T, 0, n};
    return a;
}

void htp_hoist_plan(htp_graph *G)
{
    if (!hz_on() || !G->tab2_off) return;
    k3_graph *g = &G->g;
    if (g->n_in != 3) { printf("HTP_HOIST %s refused: %d inputs (x, temb, cond expected)\n", G->tag, g->n_in); return; }
    if (getenv("HTP_REUSE") && atoi(getenv("HTP_REUSE"))) { printf("HTP_HOIST %s refused: HTP_REUSE\n", G->tag); return; }
    hz_t *c = calloc((size_t)g->n_tensors, sizeof *c);
    for (int i = 0; i < g->n_tensors; i++) c[i].cls = g->t[i].kind == TK_BUF ? HZ_C : HZ_CONST;   /* unwritten buffers: none */
    c[g->inputs[0]] = (hz_t){HZ_X, 0, 0};
    c[g->inputs[1]] = (hz_t){HZ_T, 0, g->t[g->inputs[1]].nelem};
    c[g->inputs[2]] = (hz_t){HZ_C, 0, 0};
    for (int i = 0; i < g->n_tensors; i++)
        if (g->t[i].kind == TK_ALIAS) c[i] = (hz_t){HZ_X, 0, 0};          /* views: resolved per use below */
    char *skip = calloc((size_t)g->n_ops, 1);
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        hz_t in[K3_NIN];
        for (int j = 0; j < op->nin; j++) {
            const k3_tensor *t = &g->t[op->in[j]];
            in[j] = t->kind == TK_ALIAS ? c[t->a] : c[op->in[j]];
            if (t->kind == TK_ALIAS && in[j].cls == HZ_SPLIT) in[j] = (hz_t){HZ_X, 0, 0};   /* a view of a split buffer */
        }
        hz_t o = {HZ_CONST, 0, 0};
        const int64_t no = op->nout ? g->t[op->out[0]].nelem : 0;
        if (op->kind == K_VIEW) o = (hz_t){HZ_X, 0, 0};
        else if (ew_kind(op->kind)) {
            for (int j = 0; j < op->nin; j++) {
                hz_t a = in[j];
                if (a.cls != HZ_CONST && g->t[op->in[j]].nelem != no) a = (hz_t){HZ_X, 0, 0};   /* broadcast */
                o = hz_comb(o, a, no);
            }
        } else if (op->kind == K_LINEAR && op->nin >= 1) {
            const int64_t M = op->ip[0], K = op->ip[1], N = op->ip[2];
            hz_t a = in[0];
            for (int j = 1; j < op->nin; j++) if (in[j].cls != HZ_CONST) a = (hz_t){HZ_X, 0, 0};   /* bias / addend */
            if (a.cls == HZ_SPLIT) {
                if (K <= 0 || a.e0 % K || a.e1 % K || g->t[op->in[0]].nelem != M * K) a = (hz_t){HZ_X, 0, 0};
                else a = (hz_t){HZ_SPLIT, a.e0 / K * N, a.e1 / K * N};
            } else if (a.cls == HZ_T) a = (hz_t){HZ_T, 0, no};
            o = a;
        } else if (op->kind == K_CATN && op->ip[1] == 1 && op->nin == op->ip[0]) {
            const int64_t inner = op->ip[2];
            int64_t pos = 0, t0 = -1, t1 = -1;
            int bad = 0, anyc = 0;
            for (int j = 0; j < op->nin; j++) {
                const int64_t len = op->ip[3 + j] * inner;
                hz_t a = in[j];
                if (g->t[op->in[j]].nelem != len) bad = 1;
                int64_t r0 = 0, r1 = 0;
                if (a.cls == HZ_X) bad = 1;
                else if (a.cls == HZ_T) { r0 = pos; r1 = pos + len; }
                else if (a.cls == HZ_SPLIT) { r0 = pos + a.e0; r1 = pos + a.e1; anyc = 1; }
                else if (a.cls == HZ_C) anyc = 1;
                if (r1 > r0) {
                    if (t0 < 0) { t0 = r0; t1 = r1; }
                    else if (r0 == t1) t1 = r1;
                    else bad = 1;               /* two separate temb regions */
                }
                pos += len;
            }
            if (bad) o = (hz_t){HZ_X, 0, 0};
            else if (t0 < 0) o = (hz_t){anyc ? HZ_C : HZ_CONST, 0, 0};
            else o = (hz_t){HZ_SPLIT, t0, t1};
        } else {
            int x = 0, cc = 0, tt = 0;
            for (int j = 0; j < op->nin; j++) {
                x |= in[j].cls == HZ_X || in[j].cls == HZ_SPLIT;
                cc |= in[j].cls == HZ_C;
                tt |= in[j].cls == HZ_T;
            }
            o = (hz_t){x || (cc && tt) ? HZ_X : tt ? HZ_T : cc ? HZ_C : HZ_CONST, 0, 0};
            if (o.cls == HZ_T) o.e1 = no;
        }
        int allok = op->nout > 0;
        for (int j = 0; j < op->nout; j++) {
            const int64_t n = g->t[op->out[j]].nelem;
            hz_t oj = hz_norm(o, n);
            if (j > 0 && oj.cls == HZ_SPLIT) oj = (hz_t){HZ_X, 0, 0};       /* split rows known for out[0] only */
            if (g->t[op->out[j]].kind != TK_BUF) { oj = (hz_t){HZ_X, 0, 0}; allok = 0; }
            c[op->out[j]] = oj;
            if (oj.cls == HZ_X) allok = 0;
        }
        skip[i] = allok && G->oi[i].npu != 0;
    }
    /* graph outputs and CPU-fallback ops never skipped; a skipped NPU head must write only skipped ops' tensors */
    for (int o = 0; o < g->n_out; o++)
        for (int i = 0; i < g->n_ops; i++)
            for (int j = 0; j < g->ops[i].nout; j++) if (g->ops[i].out[j] == g->outputs[o]) skip[i] = 0;
    int *prod = malloc(sizeof(int) * (size_t)g->n_tensors);
    for (int i = 0; i < g->n_tensors; i++) prod[i] = -1;
    for (int i = 0; i < g->n_ops; i++) for (int j = 0; j < g->ops[i].nout; j++) prod[g->ops[i].out[j]] = i;
    for (int i = 0; i < g->n_ops; i++) {
        if (!skip[i] || G->oi[i].npu != 1) continue;
        const mbh_op *t = &G->tab[i];
        const uint32_t outs[3] = {t->out0, t->out1, t->out2};
        for (int k = 0; k < 3 && skip[i]; k++) {
            if (!outs[k]) continue;
            int found = -1;
            for (int q = 0; q < g->n_tensors && found < 0; q++)
                if (g->t[q].kind == TK_BUF && htp_off(G, q) == outs[k]) found = q;
            if (found < 0 || prod[found] < 0 || !skip[prod[found]]) skip[i] = 0;
        }
    }
    /* frontier: tensors written by skipped ops and read by ops that still run */
    hz_patch *p = calloc((size_t)g->n_tensors, sizeof *p);
    int np = 0, ns = 0, bad = 0;
    uint32_t pb = 0;
    char *seen = calloc((size_t)g->n_tensors, 1);
    for (int i = 0; i < g->n_ops; i++) {
        if (skip[i]) continue;
        k3_op *op = &g->ops[i];
        for (int j = 0; j < op->nin; j++) {
            int tid = op->in[j];
            if (g->t[tid].kind == TK_ALIAS) tid = (int)g->t[tid].a;
            if (prod[tid] < 0 || !skip[prod[tid]] || seen[tid]) continue;
            seen[tid] = 1;
            const size_t es = k3_esz(g->t[tid].dtype);
            if (c[tid].cls == HZ_T || c[tid].cls == HZ_SPLIT) {
                p[np++] = (hz_patch){htp_off(G, tid) + (uint32_t)(c[tid].e0 * (int64_t)es), (uint32_t)((c[tid].e1 - c[tid].e0) * (int64_t)es)};
                pb += p[np - 1].bytes;
                if (getenv("HTP_VERBOSE")) printf("HTP_HOIST_PATCH tensor %d producer %d elems [%lld, %lld) of %lld\n", tid, prod[tid],
                                                  (long long)c[tid].e0, (long long)c[tid].e1, (long long)g->t[tid].nelem);
            } else if (c[tid].cls != HZ_C && c[tid].cls != HZ_CONST) bad = 1;
        }
    }
    free(seen);
    /* tab2 = tab with the skipped NPU heads off; the full table marks them for the residency planner */
    mbh_op *t2 = (mbh_op *)(G->arena + G->tab2_off);
    memcpy(t2, G->tab, sizeof(mbh_op) * (size_t)g->n_ops);
    for (int i = 0; i < g->n_ops; i++) {
        if (!skip[i] || G->oi[i].npu != 1 || bad) continue;
        t2[i].kind = MBH_NONE;
        G->tab[i].flags |= MBH_F_HOIST;
        ns++;
    }
    free(c); free(prod);
    if (bad || !ns || !np) {
        printf("HTP_HOIST %s refused: %s\n", G->tag, bad ? "a frontier tensor mixes temb and cond" : "nothing to skip");
        for (int i = 0; i < g->n_ops; i++) G->tab[i].flags &= ~MBH_F_HOIST;
        free(skip); free(p);
        return;
    }
    htp_hoist *h = calloc(1, sizeof *h);
    h->tab2_off = G->tab2_off;
    h->nskip = ns;
    h->npatch = np;
    h->p = realloc(p, sizeof *p * (size_t)np);
    h->pbytes = pb;
    G->hz = h;
    if (getenv("HTP_VERBOSE")) {
        printf("HTP_HOIST_SKIP");
        for (int i = 0; i < g->n_ops; i++) if (skip[i] && G->oi[i].npu == 1) printf(" %d", i);
        printf("\n");
    }
    printf("HTP_HOIST %s skipped_npu_ops=%d frontier_patches=%d patch_bytes=%u\n", G->tag, ns, np, pb);
    free(skip);
}

static int hz_find(htp_hoist *h, int key)
{
    for (int i = 0; i < h->nkey; i++) if (h->keys[i] == key) return i;
    return -1;
}
/* before step s of an action (inputs written): choose the table; tab2 steps get the cached temb parts */
void htp_hoist_pre(htp_graph *G, int s, int key)
{
    htp_hoist *h = G->hz;
    G->tab_run = G->tab_off;
    if (!h) return;
    const int k = s > 0 ? hz_find(h, key) : -1;
    h->cur_full = k < 0;
    if (k < 0) { h->n_full++; return; }
    const uint8_t *src = h->cache + (size_t)k * h->pbytes;
    for (int i = 0; i < h->npatch; i++) { memcpy(G->arena + h->p[i].off, src, h->p[i].bytes); src += h->p[i].bytes; }
    G->tab_run = h->tab2_off;
    h->n_tab2++;
}
/* after step s ran (htp_finish): a full-table step fills cache[key] once */
void htp_hoist_post(htp_graph *G, int s, int key)
{
    htp_hoist *h = G->hz;
    (void)s;
    G->tab_run = G->tab_off;
    if (!h || !h->cur_full || hz_find(h, key) >= 0) return;
    h->keys = realloc(h->keys, sizeof(int) * (size_t)(h->nkey + 1));
    h->cache = realloc(h->cache, (size_t)h->pbytes * (size_t)(h->nkey + 1));
    uint8_t *dst = h->cache + (size_t)h->nkey * h->pbytes;
    for (int i = 0; i < h->npatch; i++) { memcpy(dst, G->arena + h->p[i].off, h->p[i].bytes); dst += h->p[i].bytes; }
    h->keys[h->nkey++] = key;
}
void htp_hoist_stats(htp_graph *G)
{
    if (G->hz) printf("HTP_HOIST_STATS %s full_steps=%ld tab2_steps=%ld keys=%d\n", G->tag, G->hz->n_full, G->hz->n_tab2, G->hz->nkey);
}
