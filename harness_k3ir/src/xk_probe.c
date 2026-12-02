/* xk_probe.c -- characterisation of the QNN kernel kind for the XPU-RT walker (VENTUNO Q, HTP v75).
 *
 *   xk_probe lat  CTX [--n N] [--prio P] [--poll US] [--perf burst] [--cpu C]
 *       back-to-back graphExecute: wall median / p99 and the calling thread's CPU time per call
 *   xk_probe pair CTXA CTXB [--period-ms T] [--n N] [--prioA P] [--prioB P] [--poll US] [--cpuA C] [--cpuB C]
 *       thread A loops graph A back to back; thread B runs graph B every T ms (absolute release); per-call B
 *       response (release -> done) and wait-free latency (call -> done); A's per-call latency. Shows whether
 *       the HTP serialises two contexts, interleaves them, or lets a higher priority preempt (graph yield).
 *   xk_probe aggr CTX --cpus LIST [--n N] [--mb 64]
 *       graph CTX back to back on its own thread while STREAM-triad threads run on LIST (one per CPU); reports
 *       the graph's latency and the triad bandwidth, and both alone (memory contention HTP <-> CPU).
 */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "xk_qnn.h"

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static double thr_cpu_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static const char *arg(int argc, char **argv, const char *k, const char *d)
{
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], k)) return argv[i + 1];
    return d;
}
static void pin(int cpu)
{
    if (cpu < 0) return;
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}
static int cmpd(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static void stats(const char *tag, double *v, int n)
{
    if (n <= 0) { printf("RESULT %s n=0\n", tag); return; }
    double *s = malloc(sizeof(double) * (size_t)n);
    memcpy(s, v, sizeof(double) * (size_t)n);
    qsort(s, (size_t)n, sizeof(double), cmpd);
    double m = 0;
    for (int i = 0; i < n; i++) m += s[i];
    m /= n;
    int k99 = (int)ceil(0.99 * n) - 1;
    printf("RESULT %s n=%d median_ms=%.4f p99_ms=%.4f mean_ms=%.4f min_ms=%.4f max_ms=%.4f\n", tag, n, s[n / 2],
           s[k99 < 0 ? 0 : k99], m, s[0], s[n - 1]);
    free(s);
}

static xk_qnn_be *g_be;

static int cmd_lat(int argc, char **argv)
{
    const int n = atoi(arg(argc, argv, "--n", "200")), prio = atoi(arg(argc, argv, "--prio", "-1"));
    pin(atoi(arg(argc, argv, "--cpu", "-1")));
    xk_qnn_graph *g = xk_qnn_load(g_be, argv[2], prio);
    if (!g) return 2;
    xk_qnn_bind_rest(g);
    printf("INFO graph %s load_ms %.1f in %d out %d\n", xk_qnn_graph_name(g), xk_qnn_load_ms(g), xk_qnn_nio(g, 0),
           xk_qnn_nio(g, 1));
    for (int i = 0; i < 10; i++) xk_qnn_exec(g);
    double *w = malloc(sizeof(double) * (size_t)n), *c = malloc(sizeof(double) * (size_t)n);
    const int gap_us = atoi(arg(argc, argv, "--gap-us", "0"));
    for (int i = 0; i < n; i++) {
        if (gap_us) usleep((useconds_t)gap_us);
        double c0 = thr_cpu_ms(), t0 = now_ms();
        xk_qnn_exec(g);
        w[i] = now_ms() - t0;
        c[i] = thr_cpu_ms() - c0;
    }
    stats("lat_wall", w, n);
    stats("lat_cpu", c, n);
    return 0;
}

/* ---- pair --------------------------------------------------------------------------------------------- */
typedef struct {
    xk_qnn_graph *g;
    int cpu, n;
    double period;
    double t0;
    double *resp, *lat;
    int nrec;
} pth;
static _Atomic int g_stop;
static void *loopA(void *a_)
{
    pth *a = a_;
    pin(a->cpu);
    while (!atomic_load(&g_stop) && a->nrec < a->n) {
        double t = now_ms();
        xk_qnn_exec(a->g);
        a->lat[a->nrec++] = now_ms() - t;
    }
    return NULL;
}
static void sleep_until_ms(double t)
{
    struct timespec ts;
    long long ns = (long long)(t * 1e6);
    ts.tv_sec = ns / 1000000000LL;
    ts.tv_nsec = ns % 1000000000LL;
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL)) {
    }
}
static void *loopB(void *a_)
{
    pth *a = a_;
    pin(a->cpu);
    for (int k = 0; k < a->n; k++) {
        double rel = a->t0 + k * a->period;
        sleep_until_ms(rel);
        double t = now_ms();
        xk_qnn_exec(a->g);
        double e = now_ms();
        a->resp[k] = e - rel;
        a->lat[k] = e - t;
        a->nrec++;
    }
    atomic_store(&g_stop, 1);
    return NULL;
}

static int cmd_pair(int argc, char **argv)
{
    const int n = atoi(arg(argc, argv, "--n", "300"));
    xk_qnn_graph *A = xk_qnn_load(g_be, argv[2], atoi(arg(argc, argv, "--prioA", "-1")));
    xk_qnn_graph *B = xk_qnn_load(g_be, argv[3], atoi(arg(argc, argv, "--prioB", "-1")));
    if (!A || !B) return 2;
    xk_qnn_bind_rest(A);
    xk_qnn_bind_rest(B);
    for (int i = 0; i < 5; i++) { xk_qnn_exec(A); xk_qnn_exec(B); }
    /* alone */
    double *la = malloc(8 * 4096), *lb = malloc(8 * 4096), *rb = malloc(8 * 4096);
    for (int i = 0; i < 50; i++) { double t = now_ms(); xk_qnn_exec(A); la[i] = now_ms() - t; }
    stats("A_alone", la, 50);
    for (int i = 0; i < 200; i++) { double t = now_ms(); xk_qnn_exec(B); lb[i] = now_ms() - t; }
    stats("B_alone", lb, 200);
    pth pa = {A, atoi(arg(argc, argv, "--cpuA", "-1")), 4096, 0, 0, NULL, la, 0};
    pth pb = {B, atoi(arg(argc, argv, "--cpuB", "-1")), n, atof(arg(argc, argv, "--period-ms", "20")), now_ms() + 20,
              rb, lb, 0};
    pthread_t ta, tb;
    pthread_create(&ta, NULL, loopA, &pa);
    pthread_create(&tb, NULL, loopB, &pb);
    pthread_join(tb, NULL);
    pthread_join(ta, NULL);
    stats("A_corun", la, pa.nrec);
    stats("B_corun_lat", lb, pb.nrec);
    stats("B_corun_resp", rb, pb.nrec);
    return 0;
}

/* ---- aggressor: STREAM triad ------------------------------------------------------------------------- */
typedef struct { int cpu; size_t n; double bytes, secs; } tri;
static void *triad(void *a_)
{
    tri *a = a_;
    pin(a->cpu);
    double *x = aligned_alloc(64, a->n * 8), *y = aligned_alloc(64, a->n * 8), *z = aligned_alloc(64, a->n * 8);
    for (size_t i = 0; i < a->n; i++) { x[i] = 1; y[i] = 2; z[i] = 0; }
    double t0 = now_ms();
    while (!atomic_load(&g_stop)) {
        for (size_t i = 0; i < a->n; i++) z[i] = x[i] + 3.0 * y[i];
        a->bytes += 3.0 * 8 * (double)a->n;
        __asm__ volatile("" ::: "memory");
    }
    a->secs = (now_ms() - t0) / 1e3;
    free(x); free(y); free(z);
    return NULL;
}
static int cmd_aggr(int argc, char **argv)
{
    const int n = atoi(arg(argc, argv, "--n", "100"));
    const size_t mb = (size_t)atoi(arg(argc, argv, "--mb", "32"));
    const char *cl = arg(argc, argv, "--cpus", "0-3");
    int cpus[16], nc = 0;
    { int a, b; if (sscanf(cl, "%d-%d", &a, &b) == 2) for (int c = a; c <= b; c++) cpus[nc++] = c;
      else { char t[128]; snprintf(t, sizeof t, "%s", cl); for (char *s = strtok(t, ","); s; s = strtok(NULL, ",")) cpus[nc++] = atoi(s); } }
    pin(atoi(arg(argc, argv, "--cpu", "7")));
    xk_qnn_graph *g = argv[2][0] != '-' ? xk_qnn_load(g_be, argv[2], -1) : NULL;
    double *w = malloc(8 * (size_t)n);
    if (g) {
        xk_qnn_bind_rest(g);
        for (int i = 0; i < 10; i++) xk_qnn_exec(g);
        for (int i = 0; i < n; i++) { double t = now_ms(); xk_qnn_exec(g); w[i] = now_ms() - t; }
        stats("htp_alone", w, n);
    }
    tri T[16];
    pthread_t th[16];
    /* triad alone (2 s) */
    for (int pass = 0; pass < (g ? 2 : 1); pass++) {
        atomic_store(&g_stop, 0);
        for (int i = 0; i < nc; i++) { T[i] = (tri){cpus[i], mb * 1024 * 1024 / 8, 0, 0}; pthread_create(&th[i], NULL, triad, &T[i]); }
        usleep(300000);
        if (pass == 0) usleep(2000000);
        else {
            for (int i = 0; i < n; i++) { double t = now_ms(); xk_qnn_exec(g); w[i] = now_ms() - t; }
        }
        atomic_store(&g_stop, 1);
        double gb = 0;
        for (int i = 0; i < nc; i++) { pthread_join(th[i], NULL); gb += T[i].bytes / T[i].secs / 1e9; }
        printf("RESULT triad_%s cpus=%s GBps=%.2f\n", pass ? "corun" : "alone", cl, gb);
        if (pass) stats("htp_corun", w, n);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: xk_probe lat|pair|aggr ...\n"); return 1; }
    g_be = xk_qnn_open(arg(argc, argv, "--backend", "libQnnHtp.so"), arg(argc, argv, "--perf", "burst"),
                       atoi(arg(argc, argv, "--poll", "9999")));
    if (!g_be) return 2;
    if (!strcmp(argv[1], "lat")) return cmd_lat(argc, argv);
    if (!strcmp(argv[1], "pair")) return cmd_pair(argc, argv);
    if (!strcmp(argv[1], "aggr")) return cmd_aggr(argc, argv);
    return 1;
}
