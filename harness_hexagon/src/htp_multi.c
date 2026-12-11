/* htp multi: several graphs in one process (the walker's layout: every hrun model is htp_load + htp_prepare in the one
 * process, each with its own arena, all on the one NPU lane).
 *
 *   htp multi --g TAG PREFIX INPUT.bin [OUT.bin] [--cuts SPEC] [--g ...] [--rounds R] [--seq 0|1]
 *
 * PREFIX = plan prefix (PREFIX.plan / .wblob / .cblob). All graphs are loaded and prepared first (HTP_MULTI_LOAD lines:
 * arena MB per graph and in total), then R rounds run every graph once on the first record of its input, round-robin
 * (graph a, b, c, ... a, b, c: each run follows a run of another graph, so VTCM and the DSP caches are always cold for it,
 * as in an interleaved schedule). --seq 1 instead runs each graph R times back to back. Per graph: median / p99 host
 * wall of its runs (RESULT_MULTI); OUT.bin = outputs of every input record after the timed rounds (one more pass,
 * still interleaved: record r of graph a, record r of graph b, ...), to compare byte for byte with single-graph runs.
 * Env flags are process-wide (HTP_F16HMX etc.): set the union of the graphs' flags.
 * --cuts SPEC (vq-fd-clip; applies to the --g before it) splits that graph into op ranges, one htp_enqueue_ops +
 * htp_finish per range: SPEC = a file of op indices where a range starts (whitespace separated, 0 implied), `all` (a
 * range per op) or `safe` (a range at every boundary between two unfused NPU ops: oi[i - 1].npu == 1 and oi[i].npu == 1,
 * i.e. htp_cut bits 1 | 2 clear; graphs without dav4 / q8 arena ops have no other unsafe bit). Timed rounds then run the
 * graph range by range; the OUT pass interleaves at range granularity: range s of graph a, range s of graph b, ...
 * and an uncut graph runs whole at every step (filler: every range of a cut graph then follows a whole run of it), the
 * walker's interleave gate.
 * vq-yolo-htp: --ranget 1 = timed rounds interleaved at range granularity with per-range medians (RESULT_RANGE; a cut
 * range after another graph pays its VTCM restore); --seq 2 = per-range medians with each graph's ranges back to back
 * (then the usual --seq 1 whole-graph rounds). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"

typedef struct { const char *tag, *pre, *in, *out; htp_graph *G; uint8_t *x; size_t nx, ib, ob; int nrec; double *wall; const char *cuts; int *rb, nr; } mg_t;

static void *mg_read(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "htp multi: cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long s = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = aligned_alloc(64, ((size_t)s + 63) & ~(size_t)63);
    if (s && fread(p, 1, (size_t)s, f) != (size_t)s) { fprintf(stderr, "htp multi: short read %s\n", path); exit(2); }
    fclose(f);
    *n = (size_t)s;
    return p;
}
static int mg_cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double mg_q(const double *v, int n, double q)
{
    double *c = malloc(sizeof(double) * (size_t)n);
    memcpy(c, v, sizeof(double) * (size_t)n);
    qsort(c, (size_t)n, sizeof(double), mg_cmp);
    int k = (int)(q * (n - 1) + 0.5);
    const double r = c[k < 0 ? 0 : k >= n ? n - 1 : k];
    free(c);
    return r;
}
static void mg_set(mg_t *m, int r)
{
    const uint8_t *s = m->x + (size_t)r * m->ib;
    for (int i = 0; i < m->G->g.n_in; i++) { htp_set_input(m->G, i, s); s += htp_tbytes(m->G, m->G->g.inputs[i]); }
}
static void mg_get(mg_t *m, uint8_t *d)
{
    for (int i = 0; i < m->G->g.n_out; i++) { htp_get_output(m->G, i, d); d += htp_tbytes(m->G, m->G->g.outputs[i]); }
}
static void mg_range(mg_t *m, int s)
{
    if (s >= m->nr) return;
    htp_enqueue_ops(m->G, m->rb[s], m->rb[s + 1]);
    htp_finish();
}
static void mg_run(mg_t *m)
{
    for (int s = 0; s < m->nr; s++) mg_range(m, s);
}
/* range starts of graph m from its --cuts spec (none: one range) */
static void mg_cuts(mg_t *m)
{
    const int n = m->G->g.n_ops;
    m->rb = malloc(sizeof(int) * ((size_t)n + 2));
    int k = 0;
    m->rb[k++] = 0;
    if (m->cuts && !strcmp(m->cuts, "all"))
        for (int i = 1; i < n; i++) m->rb[k++] = i;
    else if (m->cuts && !strcmp(m->cuts, "safe"))
        for (int i = 1; i < n; i++) { if (m->G->oi[i - 1].npu == 1 && m->G->oi[i].npu == 1) m->rb[k++] = i; }
    else if (m->cuts) {
        size_t nb;
        char *t = mg_read(m->cuts, &nb), *e;
        char *b = malloc(nb + 1);
        memcpy(b, t, nb);
        b[nb] = 0;
        for (char *q = b;; q = e) {
            const long v = strtol(q, &e, 10);
            if (e == q) break;
            if (v <= m->rb[k - 1] || v >= n) { fprintf(stderr, "htp multi: %s: cut %ld out of order / range\n", m->cuts, v); exit(2); }
            m->rb[k++] = (int)v;
        }
        free(b);
    }
    m->rb[k] = n;
    m->nr = k;
    if (m->cuts) {
        printf("HTP_MULTI_CUTS %s spec=%s ranges=%d starts", m->tag, m->cuts, m->nr);
        for (int s = 0; s < m->nr; s++) printf(" %d", m->rb[s]);
        printf("\n");
    }
}

int htp_cmd_multi(int argc, char **argv)
{
    mg_t M[16];
    int n = 0, rounds = 20, seq = 0, ranget = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--g") && i + 3 < argc && n < 16) {
            mg_t *m = &M[n++];
            memset(m, 0, sizeof *m);
            m->tag = argv[i + 1]; m->pre = argv[i + 2]; m->in = argv[i + 3];
            i += 3;
            if (i + 1 < argc && strncmp(argv[i + 1], "--", 2)) m->out = argv[++i];
        } else if (!strcmp(argv[i], "--cuts") && i + 1 < argc && n) M[n - 1].cuts = argv[++i];
        else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seq") && i + 1 < argc) seq = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ranget") && i + 1 < argc) ranget = atoi(argv[++i]);
    }
    if (!n) { fprintf(stderr, "htp multi --g TAG PREFIX INPUT.bin [OUT.bin] ... [--rounds R] [--seq 0|1]\n"); return 2; }
    double tot = 0;
    for (int k = 0; k < n; k++) {
        mg_t *m = &M[k];
        char p[3][512];
        snprintf(p[0], sizeof p[0], "%s.plan", m->pre);
        snprintf(p[1], sizeof p[1], "%s.wblob", m->pre);
        snprintf(p[2], sizeof p[2], "%s.cblob", m->pre);
        m->G = htp_load(p[0], p[1], p[2], m->tag);
        htp_prepare(m->G);
        tot += m->G->asize / 1048576.0;
        printf("HTP_MULTI_LOAD %d %s arena_MB=%.1f total_MB=%.1f ops=%d cpu_ops=%d\n", k, m->tag, m->G->asize / 1048576.0, tot,
               m->G->g.n_ops, m->G->nfallback);
        fflush(stdout);
        m->ib = m->ob = 0;
        for (int i = 0; i < m->G->g.n_in; i++) m->ib += htp_tbytes(m->G, m->G->g.inputs[i]);
        for (int i = 0; i < m->G->g.n_out; i++) m->ob += htp_tbytes(m->G, m->G->g.outputs[i]);
        m->x = mg_read(m->in, &m->nx);
        if (!m->ib || m->nx % m->ib) { fprintf(stderr, "htp multi: %s input %zu bytes, graph wants a multiple of %zu\n", m->tag, m->nx, m->ib); return 2; }
        m->nrec = (int)(m->nx / m->ib);
        m->wall = calloc((size_t)rounds + 1, sizeof(double));
        mg_cuts(m);
    }
    for (int k = 0; k < n; k++) { mg_set(&M[k], 0); mg_run(&M[k]); }        /* first run of each: lazy setup */
    printf("HTP_MULTI_FIRST_RUNS ok graphs=%d\n", n);
    fflush(stdout);
    if (ranget) {                                      /* vq-yolo-htp: timed rounds interleaved at range granularity, */
        int maxr0 = 0;                                 /* per-range wall per graph (an uncut graph runs whole at every step) */
        for (int k = 0; k < n; k++) if (M[k].nr > maxr0) maxr0 = M[k].nr;
        double *rw = calloc((size_t)n * maxr0 * rounds, sizeof(double));
        for (int r = 0; r < rounds; r++)
            for (int s = 0; s < maxr0; s++)
                for (int k = 0; k < n; k++) {
                    if (M[k].nr > 1 && s >= M[k].nr) continue;
                    if (s == 0 || M[k].nr > 1) mg_set(&M[k], 0);
                    const double t0 = htp_now_ms();
                    mg_range(&M[k], M[k].nr == 1 ? 0 : s);
                    rw[((size_t)k * maxr0 + s) * rounds + r] = htp_now_ms() - t0;
                }
        for (int k = 0; k < n; k++)
            for (int s = 0; s < (M[k].nr > 1 ? M[k].nr : maxr0); s++)
                printf("RESULT_RANGE %s step %d ops %d-%d median_ms=%.4f p99=%.4f rounds=%d\n", M[k].tag, s,
                       M[k].nr > 1 ? M[k].rb[s] : 0, M[k].nr > 1 ? M[k].rb[s + 1] : M[k].G->g.n_ops,
                       mg_q(rw + ((size_t)k * maxr0 + s) * rounds, rounds, 0.5), mg_q(rw + ((size_t)k * maxr0 + s) * rounds, rounds, 0.99), rounds);
        free(rw);
    } else if (seq == 2) {                             /* vq-yolo-htp: each graph back to back, per-range wall */
        for (int k = 0; k < n; k++) {
            double *rw = calloc((size_t)M[k].nr * rounds, sizeof(double));
            for (int r = 0; r < rounds; r++) {
                mg_set(&M[k], 0);
                for (int s = 0; s < M[k].nr; s++) { const double t0 = htp_now_ms(); mg_range(&M[k], s); rw[(size_t)s * rounds + r] = htp_now_ms() - t0; }
            }
            for (int s = 0; s < M[k].nr; s++)
                printf("RESULT_RANGE %s seq step %d ops %d-%d median_ms=%.4f p99=%.4f rounds=%d\n", M[k].tag, s, M[k].rb[s], M[k].rb[s + 1],
                       mg_q(rw + (size_t)s * rounds, rounds, 0.5), mg_q(rw + (size_t)s * rounds, rounds, 0.99), rounds);
            free(rw);
        }
    }
    if (seq)
        for (int k = 0; k < n; k++)
            for (int r = 0; r < rounds; r++) { mg_set(&M[k], 0); const double t0 = htp_now_ms(); mg_run(&M[k]); M[k].wall[r] = htp_now_ms() - t0; }
    else
        for (int r = 0; r < rounds; r++)
            for (int k = 0; k < n; k++) { mg_set(&M[k], 0); const double t0 = htp_now_ms(); mg_run(&M[k]); M[k].wall[r] = htp_now_ms() - t0; }
    for (int k = 0; k < n; k++)
        printf("RESULT_MULTI %s %s median_ms=%.3f p99=%.3f max=%.3f rounds=%d\n", M[k].tag, seq ? "seq" : "interleaved",
               mg_q(M[k].wall, rounds, 0.5), mg_q(M[k].wall, rounds, 0.99), mg_q(M[k].wall, rounds, 1.0), rounds);
    int maxrec = 0;
    for (int k = 0; k < n; k++) if (M[k].out && M[k].nrec > maxrec) maxrec = M[k].nrec;
    uint8_t *o[16] = {0};
    for (int k = 0; k < n; k++) if (M[k].out) o[k] = malloc(M[k].ob * (size_t)M[k].nrec);
    int maxr = 0;
    for (int k = 0; k < n; k++) if (M[k].nr > maxr) maxr = M[k].nr;
    for (int r = 0; r < maxrec; r++) {                 /* graphs without OUT (or past their records) rerun record 0 */
        for (int k = 0; k < n; k++) mg_set(&M[k], M[k].out && r < M[k].nrec ? r : 0);
        for (int s = 0; s < maxr; s++)
            for (int k = 0; k < n; k++) mg_range(&M[k], M[k].nr == 1 ? 0 : s);   /* an uncut graph runs whole at every step */
        for (int k = 0; k < n; k++)
            if (M[k].out && r < M[k].nrec) mg_get(&M[k], o[k] + (size_t)r * M[k].ob);
    }
    for (int k = 0; k < n; k++)
        if (M[k].out) {
            FILE *f = fopen(M[k].out, "wb");
            if (!f || fwrite(o[k], 1, M[k].ob * (size_t)M[k].nrec, f) != M[k].ob * (size_t)M[k].nrec) { fprintf(stderr, "htp multi: write %s\n", M[k].out); return 2; }
            fclose(f);
            printf("RESULT_MULTI_OUT %s records=%d -> %s\n", M[k].tag, M[k].nrec, M[k].out);
        }
    return 0;
}
