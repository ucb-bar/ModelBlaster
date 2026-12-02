/* htp multi: several graphs in one process (the walker's layout: every hrun model is htp_load + htp_prepare in the one
 * process, each with its own arena, all on the one NPU lane).
 *
 *   htp multi --g TAG PREFIX INPUT.bin [OUT.bin] [--g ...] [--rounds R] [--seq 0|1]
 *
 * PREFIX = plan prefix (PREFIX.plan / .wblob / .cblob). All graphs are loaded and prepared first (HTP_MULTI_LOAD lines:
 * arena MB per graph and in total), then R rounds run every graph once on the first record of its input, round-robin
 * (graph a, b, c, ... a, b, c: each run follows a run of another graph, so VTCM and the DSP caches are always cold for it,
 * as in an interleaved schedule). --seq 1 instead runs each graph R times back to back. Per graph: median / p99 host
 * wall of its runs (RESULT_MULTI); OUT.bin = outputs of every input record after the timed rounds (one more pass,
 * still interleaved: record r of graph a, record r of graph b, ...), to compare byte for byte with single-graph runs.
 * Env flags are process-wide (HTP_F16HMX etc.): set the union of the graphs' flags. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"

typedef struct { const char *tag, *pre, *in, *out; htp_graph *G; uint8_t *x; size_t nx, ib, ob; int nrec; double *wall; } mg_t;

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
static void mg_run(mg_t *m)
{
    htp_enqueue_ops(m->G, 0, m->G->g.n_ops);
    htp_finish();
}

int htp_cmd_multi(int argc, char **argv)
{
    mg_t M[16];
    int n = 0, rounds = 20, seq = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--g") && i + 3 < argc && n < 16) {
            mg_t *m = &M[n++];
            memset(m, 0, sizeof *m);
            m->tag = argv[i + 1]; m->pre = argv[i + 2]; m->in = argv[i + 3];
            i += 3;
            if (i + 1 < argc && strncmp(argv[i + 1], "--", 2)) m->out = argv[++i];
        } else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seq") && i + 1 < argc) seq = atoi(argv[++i]);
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
    }
    for (int k = 0; k < n; k++) { mg_set(&M[k], 0); mg_run(&M[k]); }        /* first run of each: lazy setup */
    printf("HTP_MULTI_FIRST_RUNS ok graphs=%d\n", n);
    fflush(stdout);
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
    for (int r = 0; r < maxrec; r++)
        for (int k = 0; k < n; k++)
            if (M[k].out && r < M[k].nrec) { mg_set(&M[k], r); mg_run(&M[k]); mg_get(&M[k], o[k] + (size_t)r * M[k].ob); }
    for (int k = 0; k < n; k++)
        if (M[k].out) {
            FILE *f = fopen(M[k].out, "wb");
            if (!f || fwrite(o[k], 1, M[k].ob * (size_t)M[k].nrec, f) != M[k].ob * (size_t)M[k].nrec) { fprintf(stderr, "htp multi: write %s\n", M[k].out); return 2; }
            fclose(f);
            printf("RESULT_MULTI_OUT %s records=%d -> %s\n", M[k].tag, M[k].nrec, M[k].out);
        }
    return 0;
}
