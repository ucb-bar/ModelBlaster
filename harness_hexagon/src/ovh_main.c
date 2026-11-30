/* ovh_main.c -- NPU dispatch-overhead probe for the VENTUNO Q (QCS8275, HTP v75): our htp kind vs QNN contexts.
 * Study: riskybot_dissertation docs/rewrite/ventuno_overhead/PREDECLARE.md. One binary, two flows (never both
 * initialised in one process unless a command says so).
 *
 *   ovh htp-empty PLAN WB CB [--n N] [--gap-ms G]          empty dspqueue range (one message, no op)
 *   ovh htp PLAN WB CB [--in F] [--n N] [--warm W] [--gap-ms G] [--cuts K | --opgran] [--queued] [--dump OUT]
 *       per call: wall, DSP span (sum of range spans), wall - span, thread CPU, messages
 *   ovh qnn SPEC [--n N] [--warm W] [--gap-ms G] [--poll US] [--dump OUT]
 *       SPEC = items separated by ';': a context binary path, or cpu:add|mul:A,B>C (fp32 elementwise on the
 *       named host buffers). Contexts hand over by IO tensor name (sanitised), like the walker's qrun.
 *   ovh corun --long L --short S [--period-ms 20] [--dur-s 20] [--reps 5]
 *       one lane thread: long job back to back in slices, short job (reps calls) released every period, run first at
 *       every slice boundary. L / S = htp:PLAN,WB,CB[:K|:op] or qnn:SPEC (each ctx of SPEC is one slice).
 *   ovh qpair --long CTX --short CTX [--prioL 100] [--prioS 200] [--period-ms 20] [--dur-s 20] [--reps 5] [--cpuS 2]
 *       two threads / two QNN contexts, the HTP arbitrates (priority preemption or not)
 * Common: --cpu C (default 3), --fifo P (0 = SCHED_OTHER), --power 1, --poll 9999. HTP_SPIN / HTP_F16HMX as htp.
 * Power: --pwr 1 samples the INA232 every 20 ms (2 s idle first). */
#define _GNU_SOURCE
#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "htp.h"
#include "xk_qnn.h"

/* as htp_main.c htp_f16_opt: NAME=0/1 if set, else on with HTP_F16HMX=1 */
static int f16opt(const char *name)
{
    if (getenv(name)) return atoi(getenv(name)) != 0;
    return getenv("HTP_F16HMX") && atoi(getenv("HTP_F16HMX"));
}
static const char *argval(int argc, char **argv, const char *k, const char *d)
{
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], k)) return argv[i + 1];
    return d;
}
static int argflag(int argc, char **argv, const char *k)
{
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], k)) return 1;
    return 0;
}
static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static double cpu_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static void sleep_until(double t)
{
    struct timespec ts;
    long long ns = (long long)(t * 1e6);
    ts.tv_sec = ns / 1000000000LL;
    ts.tv_nsec = ns % 1000000000LL;
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL)) {
    }
}
static void pin_self(int cpu, int fifo)
{
    if (cpu >= 0) {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(cpu, &s);
        pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    }
    if (fifo > 0) {
        struct sched_param sp = {.sched_priority = fifo};
        if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp)) printf("WARN SCHED_FIFO %d refused\n", fifo);
    }
}
static int cmpd(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static void stats(const char *tag, const char *key, const double *v, int n)
{
    if (n <= 0) { printf("RESULT %s %s n=0\n", tag, key); return; }
    double *s = malloc(sizeof(double) * (size_t)n), sum = 0;
    memcpy(s, v, sizeof(double) * (size_t)n);
    qsort(s, (size_t)n, sizeof(double), cmpd);
    for (int i = 0; i < n; i++) sum += s[i];
    int i99 = (int)ceil(0.99 * n) - 1;
    printf("RESULT %s %s n=%d median=%.4f p99=%.4f mean=%.4f min=%.4f max=%.4f\n", tag, key, n, s[n / 2], s[i99 < 0 ? 0 : i99],
           sum / n, s[0], s[n - 1]);
    free(s);
}
static void *read_file(const char *p, long *n)
{
    *n = 0;
    if (!p) return NULL;
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "ovh: cannot read %s\n", p); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *d = malloc((size_t)sz + 64);
    if (fread(d, 1, (size_t)sz, f) != (size_t)sz) exit(2);
    fclose(f);
    *n = sz;
    return d;
}

/* ---- power sampler (INA232 power1_input, uW) ------------------------------------------------------------------- */
static char g_pp[256];
static volatile int g_pon;
static double g_psum;
static long g_pn;
static void *pwr_thr(void *a)
{
    (void)a;
    pin_self(7, 0);
    while (g_pon) {
        FILE *f = fopen(g_pp, "r");
        long v = 0;
        if (f) { if (fscanf(f, "%ld", &v) != 1) v = 0; fclose(f); }
        g_psum += v / 1e6;
        g_pn++;
        usleep(20000);
    }
    return NULL;
}
static pthread_t g_ptid;
static int pwr_find(void)
{
    for (int i = 0; i < 32 && !g_pp[0]; i++) {
        char nm[128], buf[64] = "";
        snprintf(nm, sizeof nm, "/sys/class/hwmon/hwmon%d/name", i);
        FILE *f = fopen(nm, "r");
        if (!f) continue;
        if (fgets(buf, sizeof buf, f) && !strncmp(buf, "ina232", 6)) snprintf(g_pp, sizeof g_pp, "/sys/class/hwmon/hwmon%d/power1_input", i);
        fclose(f);
    }
    return g_pp[0] != 0;
}
static void pwr_start(void) { g_psum = 0; g_pn = 0; g_pon = 1; pthread_create(&g_ptid, NULL, pwr_thr, NULL); }
static double pwr_stop(void) { g_pon = 0; pthread_join(g_ptid, NULL); return g_pn ? g_psum / g_pn : 0; }
static double g_idle_w = -1;
static void pwr_idle(void) { if (!pwr_find()) return; pwr_start(); usleep(2000000); g_idle_w = pwr_stop(); }

/* ---- htp side --------------------------------------------------------------------------------------------------- */
static size_t in_bytes(htp_graph *G)
{
    size_t s = 0;
    for (int i = 0; i < G->g.n_in; i++) s += htp_tbytes(G, G->g.inputs[i]);
    return s;
}
static size_t out_bytes(htp_graph *G)
{
    size_t s = 0;
    for (int i = 0; i < G->g.n_out; i++) s += htp_tbytes(G, G->g.outputs[i]);
    return s;
}
static void set_inputs(htp_graph *G, const uint8_t *src)
{
    for (int i = 0; i < G->g.n_in; i++) { htp_set_input(G, i, src); src += htp_tbytes(G, G->g.inputs[i]); }
}
static void get_outputs(htp_graph *G, uint8_t *dst)
{
    for (int i = 0; i < G->g.n_out; i++) { htp_get_output(G, i, dst); dst += htp_tbytes(G, G->g.outputs[i]); }
}
/* no input file: f32 inputs uniform in [-1, 1) from a fixed LCG (zeros would give zero quantization scales) */
static uint8_t *rand_inputs(htp_graph *G)
{
    uint8_t *in = calloc(1, in_bytes(G) + 64), *p = in;
    uint32_t x = 12345;
    for (int i = 0; i < G->g.n_in; i++) {
        const int id = G->g.inputs[i];
        const size_t nbt = htp_tbytes(G, id);
        if (G->g.t[id].dtype == DT_F32)
            for (size_t k = 0; k < nbt / 4; k++) { x = x * 1664525u + 1013904223u; ((float *)p)[k] = (float)((x >> 8) * (1.0 / 8388608.0) - 1.0); }
        p += nbt;
    }
    return in;
}
typedef struct {
    htp_graph *G;
    uint8_t *in;
    int nsl, *b;       /* slice boundaries b[0..nsl] */
} hjob;
/* slices: K balanced by measured per-op time (cuts only where an op is not a fused no-op), or one per real op */
static void htp_slices(hjob *J, int K, int opgran)
{
    htp_graph *G = J->G;
    const int n = G->g.n_ops;
    J->b = malloc(sizeof(int) * (size_t)(n + 2));
    if (K <= 1 && !opgran) { J->nsl = 1; J->b[0] = 0; J->b[1] = n; return; }
    if (opgran) {
        int m = 0;
        J->b[m++] = 0;
        for (int i = 1; i < n; i++)
            if (G->oi[i].npu != 2) J->b[m++] = i;
        J->b[m] = n;
        J->nsl = m;
        return;
    }
    for (int i = 0; i < n; i++) G->prof_ms[i] = 0;
    htp_prof = 1;
    for (int r = 0; r < 3; r++) { set_inputs(G, J->in); htp_enqueue_ops(G, 0, n); htp_finish(); }
    htp_prof = 0;
    double tot = 0;
    for (int i = 0; i < n; i++) tot += G->prof_ms[i];
    int m = 0;
    J->b[m++] = 0;
    double cum = 0;
    for (int i = 0; i < n && m < K; i++) {
        if (i > 0 && G->oi[i].npu != 2 && cum >= tot * m / K && i > J->b[m - 1]) J->b[m++] = i;
        cum += G->prof_ms[i];
    }
    J->b[m] = n;
    J->nsl = m;
    printf("SLICES K=%d got=%d bounds", K, m);
    for (int i = 0; i <= m; i++) printf(" %d", J->b[i]);
    printf(" | ms");
    for (int s = 0; s < m; s++) {
        double t = 0;
        for (int i = J->b[s]; i < J->b[s + 1]; i++) t += G->prof_ms[i] / 3;
        printf(" %.3f", t);
    }
    printf("\n");
}
static void hjob_load(hjob *J, const char *spec, int *K, int *opgran)
{
    /* PLAN,WB,CB[,IN][:K|:op] */
    char *s = strdup(spec), *c = strrchr(s, ':');
    *K = 1;
    *opgran = 0;
    if (c && !strchr(c, ',') && !strchr(c, '/')) { *c = 0; if (!strcmp(c + 1, "op")) *opgran = 1; else *K = atoi(c + 1); }
    char *p[4] = {0};
    int np = 0;
    for (char *t = strtok(s, ","); t && np < 4; t = strtok(NULL, ",")) p[np++] = t;
    J->G = htp_load(p[0], p[1], p[2], "g");
    htp_prepare(J->G);
    long nb = 0;
    J->in = np > 3 ? read_file(p[3], &nb) : NULL;
    if (!J->in || (size_t)nb < in_bytes(J->G)) { free(J->in); J->in = rand_inputs(J->G); }
}
static void hjob_slice(hjob *J, int k) { htp_enqueue_ops(J->G, J->b[k], J->b[k + 1]); htp_finish(); }

/* idle gap of the htp flows; OVH_EWAKE_US=X sends an early-wakeup packet X us before the next release */
static void gap_wait(double rel)
{
    static int ew = -2;
    if (ew == -2) ew = getenv("OVH_EWAKE_US") ? atoi(getenv("OVH_EWAKE_US")) : -1;
    if (ew >= 0) { sleep_until(rel - ew / 1000.0); htp_early_wakeup((uint32_t)ew); }
    sleep_until(rel);
}
static int cmd_htp_empty(int argc, char **argv)
{
    htp_graph *G = htp_load(argv[2], argv[3], argv[4], "g");
    htp_prepare(G);
    const int n = atoi(argval(argc, argv, "--n", "1000")), warm = atoi(argval(argc, argv, "--warm", "50"));
    const double gap = atof(argval(argc, argv, "--gap-ms", "0"));
    double *w = malloc(8 * (size_t)n), *c = malloc(8 * (size_t)n), *d = malloc(8 * (size_t)n);
    for (int i = 0; i < warm; i++) { htp_enqueue_empty(G); htp_finish(); }
    for (int i = 0; i < n; i++) {
        uint64_t t0d = htp_dsp_ticks;
        double c0 = cpu_ms(), t0 = now_ms();
        htp_enqueue_empty(G);
        htp_finish();
        w[i] = now_ms() - t0;
        c[i] = cpu_ms() - c0;
        d[i] = (htp_dsp_ticks - t0d) / 19200.0;
        if (gap > 0) gap_wait(t0 + gap);
    }
    stats("htp_empty", "wall_ms", w, n);
    stats("htp_empty", "dsp_ms", d, n);
    stats("htp_empty", "cpu_ms", c, n);
    return 0;
}

static int cmd_htp(int argc, char **argv)
{
    hjob J = {0};
    J.G = htp_load(argv[2], argv[3], argv[4], "g");
    htp_prepare(J.G);
    long nb = 0;
    J.in = read_file(argval(argc, argv, "--in", NULL), &nb);
    if (!J.in || (size_t)nb < in_bytes(J.G)) { free(J.in); J.in = rand_inputs(J.G); }
    const int n = atoi(argval(argc, argv, "--n", "200")), warm = atoi(argval(argc, argv, "--warm", "20"));
    const double gap = atof(argval(argc, argv, "--gap-ms", "0"));
    const int queued = argflag(argc, argv, "--queued");
    htp_slices(&J, atoi(argval(argc, argv, "--cuts", "1")), argflag(argc, argv, "--opgran"));
    if (argflag(argc, argv, "--list-ops"))
        for (int i = 0; i < J.G->g.n_ops; i++)
            printf("OP %d %s npu=%d impl=%s\n", i, k3_kind_names[J.G->g.ops[i].kind], J.G->oi[i].npu, J.G->oi[i].impl ? J.G->oi[i].impl : "-");
    if (argval(argc, argv, "--range", NULL)) {    /* one range [a, b) only (e.g. a one-op call) */
        if (!strcmp(argval(argc, argv, "--range", NULL), "first")) {     /* the first real NPU op */
            int i = 0;
            while (i < J.G->g.n_ops && J.G->oi[i].npu != 1) i++;
            J.b[0] = i; J.b[1] = i + 1;
        } else if (sscanf(argval(argc, argv, "--range", NULL), "%d,%d", &J.b[0], &J.b[1]) != 2) return 2;
        J.nsl = 1;
        for (int i = J.b[0]; i < J.b[1]; i++) printf("RANGE_OP %d %s npu=%d impl=%s\n", i, k3_kind_names[J.G->g.ops[i].kind], J.G->oi[i].npu, J.G->oi[i].impl ? J.G->oi[i].impl : "-");
    }
    double *w = malloc(8 * (size_t)n), *c = malloc(8 * (size_t)n), *d = malloc(8 * (size_t)n), *o = malloc(8 * (size_t)n);
    long msgs = 0;
    for (int i = 0; i < warm; i++) { set_inputs(J.G, J.in); for (int k = 0; k < J.nsl; k++) hjob_slice(&J, k); }
    const int pw = argflag(argc, argv, "--pwr");
    if (pw) { pwr_idle(); pwr_start(); }
    for (int i = 0; i < n; i++) {
        set_inputs(J.G, J.in);
        uint64_t t0d = htp_dsp_ticks;
        long m0 = htp_nmsg;
        double c0 = cpu_ms(), t0 = now_ms();
        for (int k = 0; k < J.nsl; k++) {
            htp_enqueue_ops(J.G, J.b[k], J.b[k + 1]);
            if (!queued) htp_finish();
        }
        htp_finish();
        w[i] = now_ms() - t0;
        c[i] = cpu_ms() - c0;
        d[i] = (htp_dsp_ticks - t0d) / 19200.0;
        o[i] = w[i] - d[i];
        msgs += htp_nmsg - m0;
        if (gap > 0) gap_wait(t0 + gap);
    }
    if (pw) { double p = pwr_stop(); printf("RESULT_POWER idle_W=%.2f run_W=%.2f above_W=%.2f\n", g_idle_w, p, p - g_idle_w); }
    char tag[64];
    snprintf(tag, sizeof tag, "htp_k%d%s", J.nsl, queued ? "q" : "");
    printf("RESULT %s cpu_fallback_ops=%d msgs_per_call=%.2f slices=%d gap_ms=%.1f\n", tag, J.G->nfallback, (double)msgs / n, J.nsl, gap);
    stats(tag, "wall_ms", w, n);
    stats(tag, "dsp_ms", d, n);
    stats(tag, "ovh_ms", o, n);
    stats(tag, "cpu_ms", c, n);
    const char *dump = argval(argc, argv, "--dump", NULL);
    if (dump) {
        uint8_t *ob = malloc(out_bytes(J.G));
        get_outputs(J.G, ob);
        FILE *f = fopen(dump, "wb");
        fwrite(ob, 1, out_bytes(J.G), f);
        fclose(f);
    }
    /* CPU op time alone (forced ops): the host part of each switch */
    if (J.G->nfallback) {
        double t = 0;
        int nr = 20;
        for (int r = 0; r < nr; r++)
            for (int i = 0; i < J.G->g.n_ops; i++)
                if (!J.G->oi[i].npu) {
                    double a = now_ms();
                    htp_enqueue_ops(J.G, i, i + 1);
                    t += now_ms() - a;
                }
        printf("RESULT %s cpu_ops_alone_ms_per_call=%.4f\n", tag, t / nr);
    }
    return 0;
}

/* ---- qnn side --------------------------------------------------------------------------------------------------- */
typedef struct { char name[256]; float *buf; size_t bytes; } nbuf;
static nbuf g_nb[512];
static int g_nnb;
static void sanit(const char *a, char *o)
{
    int j = 0;
    for (int i = 0; a[i] && j < 250; i++) o[j++] = isalnum((unsigned char)a[i]) || a[i] == '_' ? a[i] : '_';
    o[j] = 0;
}
static nbuf *nb_find(const char *name)
{
    char s[256], t[256];
    sanit(name, s);
    for (int i = g_nnb - 1; i >= 0; i--) {
        sanit(g_nb[i].name, t);
        if (!strcmp(s, t) || (s[0] == '_' && !strcmp(s + 1, t)) || (t[0] == '_' && !strcmp(t + 1, s))) return &g_nb[i];
    }
    return NULL;
}
static nbuf *nb_add(const char *name, size_t bytes)
{
    nbuf *b = &g_nb[g_nnb++];
    snprintf(b->name, sizeof b->name, "%s", name);
    b->bytes = bytes;
    b->buf = calloc(1, bytes + 64);
    return b;
}
typedef struct {
    int is_cpu;
    xk_qnn_graph *g;
    int op;            /* 0 add, 1 mul */
    nbuf *a, *b, *c;
} qitem;
typedef struct { qitem it[64]; int n; } qjob;
static xk_qnn_be *g_be;
static void qjob_load(qjob *J, const char *spec, int prio)
{
    char *s = strdup(spec), *sv;
    J->n = 0;
    for (char *t = strtok_r(s, ";", &sv); t; t = strtok_r(NULL, ";", &sv)) {
        qitem *q = &J->it[J->n++];
        memset(q, 0, sizeof *q);
        if (!strncmp(t, "cpu:", 4)) {
            q->is_cpu = 1;
            q->op = !strncmp(t + 4, "mul", 3);
            char a[256], b[256], c[256];
            if (sscanf(t + 8, "%255[^,],%255[^>]>%255s", a, b, c) != 3) { fprintf(stderr, "ovh: bad cpu item %s\n", t); exit(2); }
            q->a = nb_find(a);
            q->b = nb_find(b);
            if (!q->a || !q->b) { fprintf(stderr, "ovh: cpu item %s: unknown input\n", t); exit(2); }
            q->c = nb_add(c, q->a->bytes);
            continue;
        }
        q->g = xk_qnn_load(g_be, t, prio);
        if (!q->g) exit(3);
        for (int i = 0; i < xk_qnn_nio(q->g, 0); i++) {
            const char *nm = xk_qnn_io_name(q->g, 0, i);
            nbuf *b = nb_find(nm);
            if (b && b->bytes != xk_qnn_io_bytes(q->g, 0, i)) {
                fprintf(stderr, "ovh: %s input %s is %zu bytes, producer has %zu\n", t, nm, xk_qnn_io_bytes(q->g, 0, i), b->bytes);
                exit(2);
            }
            if (!xk_qnn_io_is_f32(q->g, 0, i)) printf("WARN %s input %s is not fp32\n", t, nm);
            if (!b) b = nb_add(nm, xk_qnn_io_bytes(q->g, 0, i));
            xk_qnn_bind(q->g, 0, i, b->buf);
            if (getenv("OVH_IO")) printf("IO in %s %zu %s\n", nm, xk_qnn_io_bytes(q->g, 0, i), xk_qnn_io_is_f32(q->g, 0, i) ? "f32" : "other");
        }
        for (int i = 0; i < xk_qnn_nio(q->g, 1); i++) {
            nbuf *b = nb_add(xk_qnn_io_name(q->g, 1, i), xk_qnn_io_bytes(q->g, 1, i));
            xk_qnn_bind(q->g, 1, i, b->buf);
        }
    }
    free(s);
}
static void qitem_run(qitem *q)
{
    if (!q->is_cpu) { if (xk_qnn_exec(q->g)) exit(4); return; }
    const size_t n = q->c->bytes / 4, nb = q->b->bytes / 4;
    float *a = q->a->buf, *b = q->b->buf, *c = q->c->buf;
    if (nb == n) {
        if (q->op) for (size_t i = 0; i < n; i++) c[i] = a[i] * b[i];
        else for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
    } else {
        if (q->op) for (size_t i = 0; i < n; i++) c[i] = a[i] * b[i % nb];
        else for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i % nb];
    }
}
static void qjob_run(qjob *J) { for (int i = 0; i < J->n; i++) qitem_run(&J->it[i]); }

static int cmd_qnn(int argc, char **argv)
{
    qjob J;
    qjob_load(&J, argv[2], -1);
    const int n = atoi(argval(argc, argv, "--n", "200")), warm = atoi(argval(argc, argv, "--warm", "20"));
    const double gap = atof(argval(argc, argv, "--gap-ms", "0"));
    double *w = malloc(8 * (size_t)n), *c = malloc(8 * (size_t)n);
    for (int i = 0; i < warm; i++) qjob_run(&J);
    const int pw = argflag(argc, argv, "--pwr");
    if (pw) { pwr_idle(); pwr_start(); }
    for (int i = 0; i < n; i++) {
        double c0 = cpu_ms(), t0 = now_ms();
        qjob_run(&J);
        w[i] = now_ms() - t0;
        c[i] = cpu_ms() - c0;
        if (gap > 0) sleep_until(t0 + gap);
    }
    if (pw) { double p = pwr_stop(); printf("RESULT_POWER idle_W=%.2f run_W=%.2f above_W=%.2f\n", g_idle_w, p, p - g_idle_w); }
    int nctx = 0, ncpu = 0;
    for (int i = 0; i < J.n; i++) J.it[i].is_cpu ? ncpu++ : nctx++;
    char tag[64];
    snprintf(tag, sizeof tag, "qnn_c%d_s%d", nctx, ncpu);
    printf("RESULT %s contexts=%d cpu_items=%d gap_ms=%.1f\n", tag, nctx, ncpu, gap);
    stats(tag, "wall_ms", w, n);
    stats(tag, "cpu_ms", c, n);
    if (ncpu) {
        double t = 0;
        for (int r = 0; r < 50; r++)
            for (int i = 0; i < J.n; i++)
                if (J.it[i].is_cpu) { double a = now_ms(); qitem_run(&J.it[i]); t += now_ms() - a; }
        printf("RESULT %s cpu_ops_alone_ms_per_call=%.4f\n", tag, t / 50);
    }
    const char *dump = argval(argc, argv, "--dump", NULL);
    if (dump) {   /* the last item's outputs */
        FILE *f = fopen(dump, "wb");
        qitem *q = &J.it[J.n - 1];
        if (q->is_cpu) fwrite(q->c->buf, 1, q->c->bytes, f);
        else for (int i = 0; i < xk_qnn_nio(q->g, 1); i++) fwrite(xk_qnn_buf(q->g, 1, i), 1, xk_qnn_io_bytes(q->g, 1, i), f);
        fclose(f);
    }
    return 0;
}

/* ---- co-run: one lane (slices) or two threads (QNN priority) ---------------------------------------------------- */
typedef struct { int kind; hjob h; qjob q; int nsl; } job;     /* kind 0 htp, 1 qnn */
static void job_load(job *J, const char *spec, int prio)
{
    if (!strncmp(spec, "htp:", 4)) {
        int K, og;
        J->kind = 0;
        hjob_load(&J->h, spec + 4, &K, &og);
        set_inputs(J->h.G, J->h.in);
        htp_slices(&J->h, K, og);
        J->nsl = J->h.nsl;
    } else {
        J->kind = 1;
        qjob_load(&J->q, spec + 4, prio);
        J->nsl = J->q.n;
    }
}
static void job_slice(job *J, int k) { if (J->kind == 0) hjob_slice(&J->h, k); else qitem_run(&J->q.it[k]); }
static void job_whole(job *J) { for (int k = 0; k < J->nsl; k++) job_slice(J, k); }

static void report_corun(const char *tag, double *resp, int ns, double dl, double *lresp, int nl, double dur, double lane_cpu)
{
    int miss = 0;
    for (int i = 0; i < ns; i++) miss += resp[i] > dl;
    printf("RESULT %s short_jobs=%d missed=%d miss_pct=%.2f long_jobs=%d long_per_s=%.3f lane_cpu_pct=%.1f\n", tag, ns, miss,
           ns ? 100.0 * miss / ns : 0, nl, nl / dur, 100.0 * lane_cpu / (dur * 1000));
    stats(tag, "short_resp_ms", resp, ns);
    stats(tag, "long_resp_ms", lresp, nl);
}

static int cmd_corun(int argc, char **argv)
{
    job L, S;
    const int reps = atoi(argval(argc, argv, "--reps", "5"));
    const double per = atof(argval(argc, argv, "--period-ms", "20")), dur = atof(argval(argc, argv, "--dur-s", "20"));
    job_load(&L, argval(argc, argv, "--long", ""), -1);
    job_load(&S, argval(argc, argv, "--short", ""), -1);
    pin_self(atoi(argval(argc, argv, "--cpu", "3")), atoi(argval(argc, argv, "--fifo", "10")));
    for (int i = 0; i < 3; i++) { job_whole(&L); for (int r = 0; r < reps; r++) job_whole(&S); }
    /* alone */
    double *la = malloc(8 * 64), *sa = malloc(8 * 256);
    for (int i = 0; i < 10; i++) { double t = now_ms(); job_whole(&L); la[i] = now_ms() - t; }
    for (int i = 0; i < 50; i++) { double t = now_ms(); for (int r = 0; r < reps; r++) job_whole(&S); sa[i] = now_ms() - t; }
    stats("alone", "long_ms", la, 10);
    stats("alone", "short_ms", sa, 50);
    const int maxs = (int)(dur * 1000 / per) + 8;
    double *resp = malloc(8 * (size_t)maxs), *lresp = malloc(8 * 100000);
    int ns = 0, nl = 0, k = 0;
    const int pw = argflag(argc, argv, "--pwr");
    if (pw) { pwr_idle(); pwr_start(); }
    const double t0 = now_ms() + 5, tend = t0 + dur * 1000, c0 = cpu_ms();
    double next = t0, lstart = t0;
    sleep_until(t0);
    while (now_ms() < tend) {
        while (now_ms() >= next && next < tend) {     /* every released short job first */
            for (int r = 0; r < reps; r++) job_whole(&S);
            resp[ns++] = now_ms() - next;
            next += per;
        }
        if (k == 0) lstart = now_ms();
        job_slice(&L, k);
        if (++k == L.nsl) { k = 0; lresp[nl++] = now_ms() - lstart; }
    }
    const double lane_cpu = cpu_ms() - c0;
    double pwv = pw ? pwr_stop() : 0;
    char tag[96];
    snprintf(tag, sizeof tag, "corun_%s%d", L.kind ? "qnn" : "htp", L.nsl);
    if (pw) printf("RESULT_POWER idle_W=%.2f run_W=%.2f above_W=%.2f\n", g_idle_w, pwv, pwv - g_idle_w);
    report_corun(tag, resp, ns, per, lresp, nl, dur, lane_cpu);
    return 0;
}

typedef struct { job *J; int cpu, fifo, reps; double per, t0, tend; double *resp; int n; double cpu_used; } pth;
static void *thrL(void *a_)
{
    pth *a = a_;
    pin_self(a->cpu, a->fifo);
    double c0 = cpu_ms();
    sleep_until(a->t0);
    while (now_ms() < a->tend) { double t = now_ms(); job_whole(a->J); a->resp[a->n++] = now_ms() - t; }
    a->cpu_used = cpu_ms() - c0;
    return NULL;
}
static void *thrS(void *a_)
{
    pth *a = a_;
    pin_self(a->cpu, a->fifo);
    double c0 = cpu_ms();
    for (double rel = a->t0; rel < a->tend; rel += a->per) {
        sleep_until(rel);
        for (int r = 0; r < a->reps; r++) job_whole(a->J);
        a->resp[a->n++] = now_ms() - rel;
    }
    a->cpu_used = cpu_ms() - c0;
    return NULL;
}
static int cmd_qpair(int argc, char **argv)
{
    job L, S;
    const int reps = atoi(argval(argc, argv, "--reps", "5")), fifo = atoi(argval(argc, argv, "--fifo", "10"));
    const double per = atof(argval(argc, argv, "--period-ms", "20")), dur = atof(argval(argc, argv, "--dur-s", "20"));
    job_load(&L, argval(argc, argv, "--long", ""), atoi(argval(argc, argv, "--prioL", "100")));
    job_load(&S, argval(argc, argv, "--short", ""), atoi(argval(argc, argv, "--prioS", "200")));
    for (int i = 0; i < 3; i++) { job_whole(&L); for (int r = 0; r < reps; r++) job_whole(&S); }
    double *la = malloc(8 * 64), *sa = malloc(8 * 256);
    for (int i = 0; i < 10; i++) { double t = now_ms(); job_whole(&L); la[i] = now_ms() - t; }
    for (int i = 0; i < 50; i++) { double t = now_ms(); for (int r = 0; r < reps; r++) job_whole(&S); sa[i] = now_ms() - t; }
    stats("alone", "long_ms", la, 10);
    stats("alone", "short_ms", sa, 50);
    const int pw = argflag(argc, argv, "--pwr");
    if (pw) { pwr_idle(); pwr_start(); }
    const double t0 = now_ms() + 20;
    pth pl = {&L, atoi(argval(argc, argv, "--cpu", "3")), fifo, 1, 0, t0, t0 + dur * 1000, malloc(8 * 100000), 0, 0};
    pth ps = {&S, atoi(argval(argc, argv, "--cpuS", "2")), fifo, reps, per, t0, t0 + dur * 1000, malloc(8 * 100000), 0, 0};
    pthread_t a, b;
    pthread_create(&a, NULL, thrL, &pl);
    pthread_create(&b, NULL, thrS, &ps);
    pthread_join(b, NULL);
    pthread_join(a, NULL);
    double pwv = pw ? pwr_stop() : 0;
    char tag[96];
    snprintf(tag, sizeof tag, "qpair_pL%s_pS%s", argval(argc, argv, "--prioL", "100"), argval(argc, argv, "--prioS", "200"));
    if (pw) printf("RESULT_POWER idle_W=%.2f run_W=%.2f above_W=%.2f\n", g_idle_w, pwv, pwv - g_idle_w);
    report_corun(tag, ps.resp, ps.n, per, pl.resp, pl.n, dur, pl.cpu_used + ps.cpu_used);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: see ovh_main.c\n"); return 2; }
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *cmd = argv[1];
    const char *ls = argval(argc, argv, "--long", ""), *ss = argval(argc, argv, "--short", "");
    int need_htp = !strncmp(cmd, "htp", 3) || !strncmp(ls, "htp:", 4) || !strncmp(ss, "htp:", 4);
    int need_qnn = !strcmp(cmd, "qnn") || !strcmp(cmd, "qpair") || !strncmp(ls, "qnn:", 4) || !strncmp(ss, "qnn:", 4);
    if (strcmp(cmd, "corun") && strcmp(cmd, "qpair")) pin_self(atoi(argval(argc, argv, "--cpu", "3")), atoi(argval(argc, argv, "--fifo", "0")));
    if (need_htp) {
        int spin = getenv("HTP_SPIN") ? atoi(getenv("HTP_SPIN")) : (getenv("HTP_F16HMX") && atoi(getenv("HTP_F16HMX")));
        htp_init(atoi(argval(argc, argv, "--power", "1")) | (argflag(argc, argv, "--share") ? 0x100 : 0) | (spin ? 0x200 : 0) |
                 (getenv("OVH_XSPIN") && atoi(getenv("OVH_XSPIN")) ? 0x4000 : 0) |
                 (f16opt("HTP_FASTTS") ? 0x400 : 0) | (f16opt("HTP_WPF") ? 0x800 : 0) | (f16opt("HTP_EXECSPIN") ? 0x1000 : 0) |
                 (f16opt("HTP_MBOX") ? 0x2000 : 0));     /* htp-qnn252: the htp binary's opt-in init bits, same defaults */
    }
    if (need_qnn) {
        g_be = xk_qnn_open(argval(argc, argv, "--backend", "libQnnHtp.so"), argval(argc, argv, "--perf", "burst"),
                           atoi(argval(argc, argv, "--poll", "9999")));
        if (!g_be) { fprintf(stderr, "ovh: QNN backend open failed\n"); return 3; }
    }
    if (!strcmp(cmd, "htp-empty")) return cmd_htp_empty(argc, argv);
    if (!strcmp(cmd, "htp")) return cmd_htp(argc, argv);
    if (!strcmp(cmd, "qnn")) return cmd_qnn(argc, argv);
    if (!strcmp(cmd, "corun")) return cmd_corun(argc, argv);
    if (!strcmp(cmd, "qpair")) return cmd_qpair(argc, argv);
    fprintf(stderr, "ovh: unknown command %s\n", cmd);
    return 2;
}
