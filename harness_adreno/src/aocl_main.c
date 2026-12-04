/* aocl command line (same commands, inputs and RESULT lines as harness_k3ir's k3ir):
 *   aocl run   G.plan G.wblob G.cblob --in in.bin [--iters N --warm W --out out.bin --prof]
 *   aocl feed  G.plan G.wblob G.cblob --feed feed.bin --dump dump.bin        (isolation gate; ref_walk.py compare)
 *   aocl ddpm  G.plan G.wblob G.cblob --win WIN.bin --sched SCHED.bin --temb TEMB.bin [--iters N --out out.bin]
 *   aocl chunk V.plan V.wblob V.cblob P.plan P.wblob P.cblob S.plan S.wblob S.cblob --obs obs.bin --temb temb.bin
 *              [--steps 5 --nobs N --iters N --warm W --out acts.bin]
 * Environment: AOCL_PROF=1 (per-op events), AOCL_CPU_KINDS=hex (force kinds onto the CPU reference),
 * AOCL_VERBOSE=1, AOCL_CACHE=dir (program binaries), AOCL_CL_OPTS (extra build options). */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aocl.h"

static const char *argval(int argc, char **argv, const char *k, const char *def)
{
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], k)) return argv[i + 1];
    return def;
}
static int argflag(int argc, char **argv, const char *k)
{
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], k)) return 1;
    return 0;
}
static void *read_file(const char *path, int64_t *size)
{
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) { fprintf(stderr, "aocl: cannot open %s: %s\n", path ? path : "(null)", strerror(errno)); exit(2); }
    fseek(f, 0, SEEK_END);
    int64_t n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = aligned_alloc(64, (size_t)((n + 63) & ~63ll) + 64);
    if (n && fread(p, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "aocl: short read %s\n", path); exit(2); }
    fclose(f);
    if (size) *size = n;
    return p;
}
static void write_file(const char *path, const void *p, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n) { fprintf(stderr, "aocl: cannot write %s\n", path); exit(2); }
    fclose(f);
}
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double median(double *v, int n)
{
    double *c = malloc(sizeof(double) * n);
    memcpy(c, v, sizeof(double) * n);
    qsort(c, n, sizeof(double), cmp_d);
    double m = n % 2 ? c[n / 2] : 0.5 * (c[n / 2 - 1] + c[n / 2]);
    free(c);
    return m;
}
static double pct(double *v, int n, double q)
{
    double *c = malloc(sizeof(double) * n);
    memcpy(c, v, sizeof(double) * n);
    qsort(c, n, sizeof(double), cmp_d);
    int i = (int)(q * (n - 1) + 0.5);
    double m = c[i];
    free(c);
    return m;
}
static size_t in_bytes(aocl_graph *G)
{
    size_t s = 0;
    for (int i = 0; i < G->g.n_in; i++) s += aocl_tbytes(G, G->g.inputs[i]);
    return s;
}
static size_t out_bytes(aocl_graph *G)
{
    size_t s = 0;
    for (int i = 0; i < G->g.n_out; i++) s += aocl_tbytes(G, G->g.outputs[i]);
    return s;
}
static void set_inputs(aocl_graph *G, const uint8_t *src)
{
    for (int i = 0; i < G->g.n_in; i++) {
        aocl_set_input(G, i, src);
        src += aocl_tbytes(G, G->g.inputs[i]);
    }
}
static void get_outputs(aocl_graph *G, uint8_t *dst)
{
    for (int i = 0; i < G->g.n_out; i++) {
        aocl_get_output(G, i, dst);
        dst += aocl_tbytes(G, G->g.outputs[i]);
    }
}
static void run_graph(aocl_graph *G)
{
    aocl_enqueue_ops(G, 0, G->g.n_ops);
    aocl_finish_graph();
}

/* released-run emulation (idle-opt pass A): AOCL_PERIOD_MS = release period (0: back to back); AOCL_KEEPWARM_MS = a
 * thread runs the warm kernel (AOCL_WARM_US, default 200 us) every K ms; AOCL_PREWARM_MS = the warm kernel is flushed
 * W ms before each release (not waited for) */
#include <pthread.h>
static volatile int g_kw_stop;
static double g_kw_ms, g_warm_us;
static void sleep_until(double t)
{
    for (;;) {
        double d = t - aocl_now_ms();
        if (d <= 0) return;
        struct timespec ts = {(time_t)(d / 1e3), (long)(fmod(d, 1e3) * 1e6)};
        nanosleep(&ts, NULL);
    }
}
static void *keepwarm(void *a)
{
    (void)a;
    double t = aocl_now_ms();
    while (!g_kw_stop) { aocl_warm(g_warm_us, 1); t += g_kw_ms; sleep_until(t); }
    return NULL;
}

/* per-op profile: op, kind, impl, GPU ms per run, GFLOP/s, GB/s (from the op's roofline numbers) */
static void print_prof(aocl_graph *G, int iters)
{
    double tot = 0;
    for (int i = 0; i < G->g.n_ops; i++) tot += G->prof_ns[i];
    printf("PROF %s total_ms=%.3f (sum of per-kernel event times, per run)\n", G->tag, tot / iters / 1e6);
    for (int i = 0; i < G->g.n_ops; i++) {
        aocl_op *o = &G->ao[i];
        double ms = G->prof_ns[i] / iters / 1e6;
        printf("PROFOP %s %d %s %s %.4f %.1f %.2f %.0f %.0f\n", G->tag, i, k3_kind_names[G->g.ops[i].kind],
               o->gpu == 1 ? (o->impl ? o->impl : "?") : o->gpu == 2 ? "fused" : "CPU", ms,
               ms > 0 ? o->flops / ms / 1e6 : 0, ms > 0 ? o->bytes / ms / 1e6 : 0, o->flops, o->bytes);
        if (getenv("AOCL_SHAPES") && o->gpu == 1) {     /* op parameters + launch geometry of every kernel */
            const k3_op *op = &G->g.ops[i];
            printf("PROFSHAPE %s %d p=%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld", G->tag, i, (long long)op->ip[0],
                   (long long)op->ip[1], (long long)op->ip[2], (long long)op->ip[3], (long long)op->ip[4], (long long)op->ip[5],
                   (long long)op->ip[6], (long long)op->ip[7], (long long)op->ip[8], (long long)op->ip[9], (long long)op->ip[10]);
            for (int k = 0; k < o->nk; k++)
                printf(" k%d=%zux%zu/%zux%zu", k, o->gws[k][0], o->gws[k][1], o->lws[k][0], o->lws[k][1]);
            printf("\n");
        }
        if (o->gpu == 1 && o->nk > 1) {
            char nm[64];
            for (int k = 0; k < o->nk; k++) {
                size_t sz = 0;
                clGetKernelInfo(o->k[k], CL_KERNEL_FUNCTION_NAME, sizeof nm, nm, &sz);
                printf("PROFK %s %d %d %s %.4f\n", G->tag, i, k, nm, o->kns[k] / iters / 1e6);
            }
        }
        for (int k = 0; k < AOCL_MAXK; k++) o->kns[k] = 0;
        G->prof_ns[i] = 0;
    }
}

static int cmd_run(int argc, char **argv)
{
    aocl_graph *G = aocl_load(argv[2], argv[3], argv[4], "graph");
    aocl_prepare(G);
    const int iters = atoi(argval(argc, argv, "--iters", "20")), warm = atoi(argval(argc, argv, "--warm", "3"));
    int64_t n;
    uint8_t *in = read_file(argval(argc, argv, "--in", NULL), &n);
    if (!n || (size_t)n % in_bytes(G)) {
        fprintf(stderr, "aocl: input is %lld bytes, graph wants (a multiple of) %zu\n", (long long)n, in_bytes(G));
        return 2;
    }
    const int nrec = (int)((size_t)n / in_bytes(G));
    const int pon = aocl_prof;
    aocl_prof = 0;
    for (int i = 0; i < warm; i++) { set_inputs(G, in); run_graph(G); }
    double *wall = calloc(iters, sizeof(double)), *rel = calloc(iters, sizeof(double));
    const double period = atof(argval(argc, argv, "--period-ms", "0"));   /* vq-ports: > 0: one run per period (idle gaps) */
    const char *pe = getenv("AOCL_PERIOD_MS"), *ke = getenv("AOCL_KEEPWARM_MS"), *we = getenv("AOCL_PREWARM_MS");
    const double per = pe ? atof(pe) : 0, pw = we ? atof(we) : 0;
    g_warm_us = getenv("AOCL_WARM_US") ? atof(getenv("AOCL_WARM_US")) : 200;
    pthread_t kwt;
    g_kw_ms = ke ? atof(ke) : 0;
    if (pw > 0 || g_kw_ms > 0) aocl_warm(1, 1);     /* calibrate before the timed runs */
    if (g_kw_ms > 0) pthread_create(&kwt, NULL, keepwarm, NULL);
    double tr = aocl_now_ms() + per;
    for (int i = 0; i < iters; i++) {
        if (per > 0) {
            if (pw > 0) { sleep_until(tr - pw); aocl_warm(g_warm_us, 0); }
            sleep_until(tr);
        }
        double r0 = aocl_now_ms();
        set_inputs(G, in);
        double t0 = aocl_now_ms();
        run_graph(G);
        wall[i] = aocl_now_ms() - t0;
        rel[i] = aocl_now_ms() - r0;
        if (period > 0) {                                 /* sleep to the next release (no early wakeup) */
            const double r = t0 + period - aocl_now_ms();
            if (r > 0) { struct timespec ts = {(time_t)(r / 1e3), (long)(fmod(r, 1e3) * 1e6)}; nanosleep(&ts, NULL); }
        }
        tr += per;
        if (per > 0) while (tr < aocl_now_ms()) tr += per;
    }
    if (g_kw_ms > 0) { g_kw_stop = 1; pthread_join(kwt, NULL); }
    if (per > 0 || g_kw_ms > 0 || getenv("AOCL_WAIT"))
        printf("RESULT_REL period_ms=%.1f keepwarm_ms=%.1f prewarm_ms=%.1f warm_us=%.0f wait=%d rel_ms_median=%.3f rel_p99=%.3f "
               "wall_ms_median=%.3f flag_fallbacks=%ld\n", per, g_kw_ms, pw, g_warm_us, aocl_wait_mode(), median(rel, iters),
               pct(rel, iters, 0.99), median(wall, iters), aocl_flag_fallbacks);
    if (pon) {
        aocl_prof = 1;
        int pi = iters < 5 ? iters : 5;
        for (int i = 0; i < pi; i++) { set_inputs(G, in); run_graph(G); }
        print_prof(G, pi);
        aocl_prof = 0;
    }
    double mn = wall[0], mx = wall[0];
    for (int i = 0; i < iters; i++) { mn = wall[i] < mn ? wall[i] : mn; mx = wall[i] > mx ? wall[i] : mx; }
    printf("RESULT wall_ms_median=%.3f p99=%.3f min=%.3f max=%.3f iters=%d cpu_ops=%d\n", median(wall, iters),
           pct(wall, iters, 0.99), mn, mx, iters, G->nfallback);
    const char *outp = argval(argc, argv, "--out", NULL);
    if (outp) {
        uint8_t *o = malloc(out_bytes(G) * (size_t)nrec);
        for (int r = 0; r < nrec; r++) {
            set_inputs(G, in + (size_t)r * in_bytes(G));
            run_graph(G);
            get_outputs(G, o + (size_t)r * out_bytes(G));
        }
        write_file(outp, o, out_bytes(G) * (size_t)nrec);
        if (nrec > 1) printf("RESULT_RECORDS %d\n", nrec);
    }
    return 0;
}

/* feed: every op runs on the reference walk's values of its inputs; every op's outputs are dumped (k3ir formats) */
static int cmd_feed(int argc, char **argv)
{
    aocl_graph *G = aocl_load(argv[2], argv[3], argv[4], "graph");
    k3_graph *g = &G->g;
    int64_t n;
    uint8_t *f = read_file(argval(argc, argv, "--feed", NULL), &n);
    aocl_prepare(G);
    void **ref = calloc(g->n_tensors, sizeof(void *));
    int64_t cnt = *(int64_t *)f;
    uint8_t *p = f + 64;
    for (int64_t i = 0; i < cnt; i++) {
        int64_t id, nb;
        memcpy(&id, p, 8);
        memcpy(&nb, p + 8, 8);
        p += 64;
        if (nb != (int64_t)aocl_tbytes(G, (int)id)) {
            fprintf(stderr, "aocl feed: tensor %lld has %lld bytes, wants %zu\n", (long long)id, (long long)nb, aocl_tbytes(G, (int)id));
            return 2;
        }
        ref[id] = p;
        p += (nb + 63) & ~63ll;
    }
    FILE *d = fopen(argval(argc, argv, "--dump", "dump.bin"), "wb");
    int64_t nout = 0;
    for (int i = 0; i < g->n_ops; i++) nout += g->ops[i].nout;
    fwrite(&nout, 8, 1, d);
    uint8_t *buf = malloc(1 << 20);
    size_t bcap = 1 << 20;
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        for (int j = 0; j < op->nin; j++) {
            int id = op->in[j];
            if (g->t[id].kind == TK_CONST) continue;
            if (!ref[id]) { fprintf(stderr, "aocl feed: no reference value for input %d of op %d\n", id, i); return 2; }
            aocl_svm_write(g->t[id].data, ref[id], aocl_tbytes(G, id));
        }
        aocl_enqueue_ops(G, i, i + 1);
        aocl_finish();
        for (int j = 0; j < op->nout; j++) {
            int64_t id = op->out[j], nb = (int64_t)aocl_tbytes(G, op->out[j]);
            if ((size_t)nb > bcap) { bcap = (size_t)nb; buf = realloc(buf, bcap); }
            aocl_svm_read(buf, g->t[id].data, (size_t)nb);
            fwrite(&id, 8, 1, d);
            fwrite(&nb, 8, 1, d);
            fwrite(buf, 1, (size_t)nb, d);
        }
    }
    fclose(d);
    printf("RESULT feed_ops=%d cpu_ops=%d\n", g->n_ops, G->nfallback);
    return 0;
}

static int cmd_ddpm(int argc, char **argv)
{
    aocl_graph *G = aocl_load(argv[2], argv[3], argv[4], "step");
    k3_graph *g = &G->g;
    int64_t nb, sb, tb;
    uint8_t *win = read_file(argval(argc, argv, "--win", NULL), &nb);
    double *sch = read_file(argval(argc, argv, "--sched", NULL), &sb);
    float *temb = read_file(argval(argc, argv, "--temb", NULL), &tb);
    aocl_prepare(G);
    const int steps = (int)(sb / (6 * 8)), iters = atoi(argval(argc, argv, "--iters", "1"));
    const int nwmax = atoi(argval(argc, argv, "--nwin", "1000000"));
    const int ix = g->inputs[0], it_ = g->inputs[1], ic = g->inputs[2];
    if (g->t[ix].dtype != DT_F32 || g->t[it_].dtype != DT_F32 || g->t[ic].dtype != DT_F32) {
        fprintf(stderr, "aocl ddpm: graph inputs must be f32\n");
        return 2;
    }
    const size_t n = (size_t)g->t[ix].nelem, nc = (size_t)g->t[ic].nelem, ne = (size_t)g->t[it_].nelem;
    const size_t rec = (nc + n + (size_t)steps * n) * 4;
    int nw = (int)(nb / rec);
    if (nw > nwmax) nw = nwmax;
    float *x = malloc(n * 4), *out = malloc(n * 4 * (size_t)nw), *eps = malloc(n * 4);
    double *ts = calloc((size_t)nw * iters * steps + 1, sizeof(double)), *ta = calloc((size_t)nw * iters + 1, sizeof(double));
    int nts = 0, nta = 0;
    const int pon = aocl_prof;
    aocl_prof = 0;
    for (int w = -1; w < nw; w++) {                    /* w = -1: warm-up on window 0 */
        const float *r = (const float *)(win + (size_t)(w < 0 ? 0 : w) * rec);
        for (int it = 0; it < (w < 0 ? 3 : iters); it++) {
            aocl_prof = pon && w == 0 && it == 0;
            double a0 = aocl_now_ms();
            aocl_svm_write(g->t[ic].data, r, nc * 4);
            memcpy(x, r + nc, n * 4);
            for (int s = 0; s < steps; s++) {
                const double *c = sch + s * 6;
                double s0 = aocl_now_ms();
                aocl_svm_write(g->t[ix].data, x, n * 4);
                aocl_svm_write(g->t[it_].data, temb + (size_t)c[0] * ne, ne * 4);
                run_graph(G);
                aocl_get_output(G, 0, eps);
                if (w >= 0) ts[nts++] = aocl_now_ms() - s0;
                const float *nz = r + nc + n + (size_t)s * n;
                for (size_t i = 0; i < n; i++) {
                    float x0 = (x[i] - (float)c[1] * eps[i]) / (float)c[2];
                    x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
                    float m = (float)c[3] * x0 + (float)c[4] * x[i];
                    if (c[5] > 0) m = m + (float)c[5] * nz[i];
                    x[i] = m;
                }
            }
            if (w >= 0) ta[nta++] = aocl_now_ms() - a0;
        }
        if (w >= 0) memcpy(out + (size_t)w * n, x, n * 4);
    }
    if (pon) print_prof(G, steps);
    aocl_prof = 0;
    printf("RESULT ddpm windows=%d steps=%d iters=%d step_ms=%.3f step_p99=%.3f action_ms=%.3f action_p99=%.3f cpu_ops=%d\n", nw,
           steps, iters, median(ts, nts), pct(ts, nts, 0.99), median(ta, nta), pct(ta, nta, 0.99), G->nfallback);
    const char *outp = argval(argc, argv, "--out", NULL);
    if (outp) write_file(outp, out, n * 4 * (size_t)nw);
    return 0;
}

static int cmd_chunk(int argc, char **argv)
{
    aocl_graph *V = aocl_load(argv[2], argv[3], argv[4], "vision");
    aocl_graph *Pg = aocl_load(argv[5], argv[6], argv[7], "prefix");
    aocl_graph *S = aocl_load(argv[8], argv[9], argv[10], "step");
    aocl_prepare(V);
    aocl_prepare(Pg);
    aocl_prepare(S);
    const int steps = atoi(argval(argc, argv, "--steps", "5"));
    const int iters = atoi(argval(argc, argv, "--iters", "1")), warm = atoi(argval(argc, argv, "--warm", "1"));
    const int nobs_max = atoi(argval(argc, argv, "--nobs", "1000000"));
    int64_t nb, tb;
    uint8_t *obs = read_file(argval(argc, argv, "--obs", NULL), &nb);
    float *temb = read_file(argval(argc, argv, "--temb", NULL), &tb);
    const size_t pix = aocl_tbytes(V, V->g.inputs[0]), lang = aocl_tbytes(Pg, Pg->g.inputs[1]),
                 state = aocl_tbytes(Pg, Pg->g.inputs[2]), noise = aocl_tbytes(S, S->g.inputs[1]);
    const size_t rec = pix + lang + state + noise, tsz = aocl_tbytes(S, S->g.inputs[2]);
    if (nb % rec || tb != (int64_t)(steps * tsz)) { fprintf(stderr, "aocl chunk: obs / temb sizes\n"); return 2; }
    if (aocl_tbytes(V, V->g.outputs[0]) != aocl_tbytes(Pg, Pg->g.inputs[0]) ||
        aocl_tbytes(Pg, Pg->g.outputs[0]) != aocl_tbytes(S, S->g.inputs[0])) {
        fprintf(stderr, "aocl chunk: graph interfaces do not match\n");
        return 2;
    }
    int nobs = (int)(nb / rec);
    if (nobs > nobs_max) nobs = nobs_max;
    const int nx = (int)(noise / 4);
    float *x = malloc(noise), *acts = malloc(noise * (size_t)nobs), *v = malloc(noise);
    double *tv = calloc((size_t)iters * nobs + 1, 8), *tp = calloc((size_t)iters * nobs + 1, 8),
           *ts = calloc((size_t)iters * nobs * steps + 1, 8), *tc = calloc((size_t)iters * nobs + 1, 8);
    int nt = 0, nts = 0;
    const int pon = aocl_prof;
    const float dt = -1.0f / steps;
    for (int o = 0; o < nobs; o++) {
        const uint8_t *r = obs + (size_t)o * rec;
        for (int it = -warm; it < iters; it++) {
            aocl_prof = pon && it == 0 && o == 0;
            double c0 = aocl_now_ms();
            aocl_svm_write(V->g.t[V->g.inputs[0]].data, r, pix);
            run_graph(V);
            double c1 = aocl_now_ms();
            /* graph to graph on the device: SVM copy, no host round trip */
            clEnqueueSVMMemcpy(aocl_q, CL_FALSE, Pg->g.t[Pg->g.inputs[0]].data, V->g.t[V->g.outputs[0]].data,
                               aocl_tbytes(V, V->g.outputs[0]), 0, NULL, NULL);
            aocl_svm_write(Pg->g.t[Pg->g.inputs[1]].data, r + pix, lang);
            aocl_svm_write(Pg->g.t[Pg->g.inputs[2]].data, r + pix + lang, state);
            run_graph(Pg);
            double c2 = aocl_now_ms();
            clEnqueueSVMMemcpy(aocl_q, CL_FALSE, S->g.t[S->g.inputs[0]].data, Pg->g.t[Pg->g.outputs[0]].data,
                               aocl_tbytes(Pg, Pg->g.outputs[0]), 0, NULL, NULL);
            memcpy(x, r + pix + lang + state, noise);
            for (int s = 0; s < steps; s++) {
                double s0 = aocl_now_ms();
                aocl_svm_write(S->g.t[S->g.inputs[1]].data, x, noise);
                aocl_svm_write(S->g.t[S->g.inputs[2]].data, temb + (size_t)s * (tsz / 4), tsz);
                run_graph(S);
                aocl_get_output(S, 0, v);
                for (int i = 0; i < nx; i++) x[i] = x[i] + dt * v[i];
                if (it >= 0) ts[nts++] = aocl_now_ms() - s0;
            }
            double c3 = aocl_now_ms();
            if (it >= 0) { tv[nt] = c1 - c0; tp[nt] = c2 - c1; tc[nt] = c3 - c0; nt++; }
            if (aocl_prof) { print_prof(V, 1); print_prof(Pg, 1); print_prof(S, steps); }
            aocl_prof = 0;
        }
        memcpy(acts + (size_t)o * nx, x, noise);
    }
    printf("RESULT chunk nobs=%d iters=%d vision_ms=%.3f prefix_ms=%.3f step_ms=%.3f chunk_ms=%.3f chunk_p99=%.3f cpu_ops=%d\n",
           nobs, iters, median(tv, nt), median(tp, nt), median(ts, nts), median(tc, nt), pct(tc, nt, 0.99),
           V->nfallback + Pg->nfallback + S->nfallback);
    const char *outp = argval(argc, argv, "--out", NULL);
    if (outp) write_file(outp, acts, noise * (size_t)nobs);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: aocl run|feed|ddpm|chunk PLAN WBLOB CBLOB ... (see aocl_main.c)\n");
        return 2;
    }
    aocl_prof = argflag(argc, argv, "--prof") || (getenv("AOCL_PROF") && atoi(getenv("AOCL_PROF")));
    aocl_verbose = getenv("AOCL_VERBOSE") && atoi(getenv("AOCL_VERBOSE"));
    aocl_init();
    if (!strcmp(argv[1], "run")) return cmd_run(argc, argv);
    if (!strcmp(argv[1], "feed")) return cmd_feed(argc, argv);
    if (!strcmp(argv[1], "ddpm")) return cmd_ddpm(argc, argv);
    if (!strcmp(argv[1], "chunk")) return cmd_chunk(argc, argv);
    fprintf(stderr, "aocl: unknown command %s\n", argv[1]);
    return 2;
}
