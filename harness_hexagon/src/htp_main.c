/* htp command line (same commands, inputs and RESULT lines as harness_k3ir's k3ir and harness_adreno's aocl):
 *   htp run   G.plan G.wblob G.cblob --in in.bin [--iters N --warm W --out out.bin --prof --check]
 *   htp feed  G.plan G.wblob G.cblob --feed feed.bin --dump dump.bin        (isolation gate; ref_walk.py compare)
 *   htp ddpm  G.plan G.wblob G.cblob --win WIN.bin --sched SCHED.bin --temb TEMB.bin [--iters N --out out.bin]
 *             [--period-ms P: one action per P ms, early wakeup before each release (vq-dlm-resident)]
 *   htp chunk V.plan V.wblob V.cblob P.plan P.wblob P.cblob S.plan S.wblob S.cblob --obs obs.bin --temb temb.bin
 *              [--steps 5 --nobs N --iters N --warm W --out acts.bin]
 * --check (run): every NPU op is recomputed with the reference C on its own inputs and compared byte for byte
 *   (CHECK lines; the reference outputs are kept, so each op is checked in isolation on the reference walk).
 * --power 0|1: HAP vote (0 DCVS default, 1 burst; default 1). Environment: HTP_PROF=1 (per-op DSP timestamps),
 * HTP_CPU_KINDS=hex (kinds forced onto the CPU reference), HTP_WORKERS (HVX threads, default 4), HTP_OPS=N (NPU only
 * for ops < N, bisection). */
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "htp.h"
#include "htp_fd.h"
#include "htp_q8.h"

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
    if (!f) { fprintf(stderr, "htp: cannot open %s: %s\n", path ? path : "(null)", strerror(errno)); exit(2); }
    fseek(f, 0, SEEK_END);
    int64_t n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = aligned_alloc(64, (size_t)((n + 63) & ~63ll) + 64);
    if (n && fread(p, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "htp: short read %s\n", path); exit(2); }
    fclose(f);
    if (size) *size = n;
    return p;
}
static void write_file(const char *path, const void *p, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n) { fprintf(stderr, "htp: cannot write %s\n", path); exit(2); }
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
    for (int i = 0; i < G->g.n_in; i++) {
        htp_set_input(G, i, src);
        src += htp_tbytes(G, G->g.inputs[i]);
    }
    htp_attn_masks_refresh(G);                          /* vq-lang: runtime attention masks (no-op without them) */
}
static void get_outputs(htp_graph *G, uint8_t *dst)
{
    for (int i = 0; i < G->g.n_out; i++) {
        htp_get_output(G, i, dst);
        dst += htp_tbytes(G, G->g.outputs[i]);
    }
}
static void run_graph(htp_graph *G)
{
    htp_enqueue_ops(G, 0, G->g.n_ops);
    htp_finish();
}
/* HTP_LSTAT=1 in ddpm / chunk: kernel counters of one more run of G (inputs as left by the timed loop) */
static void lstat_one(htp_graph *G)
{
    if (!getenv("HTP_LSTAT")) return;
    uint64_t ls[24], fs[8];
    int64_t st1[1];
    htp_probe(9, ls, 0, ls, 192, st1, 1);
    htp_probe(17, fs, 0, fs, 64, st1, 1);
    { uint64_t pf[8]; htp_probe(20, pf, 0, pf, 64, st1, 1); }
    run_graph(G);
    htp_probe(9, ls, 0, ls, 192, st1, 1);
    htp_probe(17, fs, 0, fs, 64, st1, 1);
    printf("LSTAT5 %s f16 us: stage+pack %.1f hmx %.1f epi_join %.1f wwait %.1f calls %llu phase %.1f x5 %.1f x6 %.1f\n", G->tag,
           fs[0] / 19.2, fs[1] / 19.2, fs[2] / 19.2, fs[3] / 19.2, (unsigned long long)fs[4], fs[5] / 19.2, fs[6] / 19.2, fs[7] / 19.2);
    {
        uint64_t pf[8];
        htp_probe(20, pf, 0, pf, 64, st1, 1);
        printf("LSTAT6 %s wpf us: wait %.1f prefetched_ops %llu MB %.2f not_prefetched %llu\n", G->tag, pf[0] / 19.2,
               (unsigned long long)pf[1], pf[2] / 1048576.0, (unsigned long long)pf[3]);
    }
    printf("LSTAT4 %s sdpa stage+pack %.1f hmx12+max %.1f softmax %.1f pass3+out %.1f\n", G->tag, ls[16] / 19.2, ls[17] / 19.2,
           ls[18] / 19.2, ls[19] / 19.2);
}

/* per-op profile: op, kind, impl, GPU ms per run, GFLOP/s, GB/s (from the op's roofline numbers) */
static void print_prof(htp_graph *G, int iters)
{
    double tot = 0;
    for (int i = 0; i < G->g.n_ops; i++) tot += G->prof_ms[i];
    printf("PROF %s total_ms=%.3f (sum of per-op DSP qtimer / host CPU-fallback times, per run)\n", G->tag, tot / iters);
    for (int i = 0; i < G->g.n_ops; i++) {
        htp_opinfo *o = &G->oi[i];
        double ms = G->prof_ms[i] / iters;
        printf("PROFOP %s %d %s %s %.4f %.1f %.2f %.0f %.0f\n", G->tag, i, htp_kind_name(G->g.ops[i].kind),
               o->npu ? (o->impl ? o->impl : "?") : "CPU", ms,
               ms > 0 ? 2 * o->macs / ms / 1e6 : 0, ms > 0 ? o->bytes / ms / 1e6 : 0, 2 * o->macs, o->bytes);
        if (getenv("HTP_SHAPES")) {         /* shape line for per-shape attribution */
            const mbh_op *t = &G->tab[i];
            printf("PROFSHAPE %s %d k%u f%x M%d K%d N%d ip", G->tag, i, t->kind, t->flags, t->M, t->K, t->N);
            for (int j = 0; j < 14; j++) printf(" %d", t->ip[j]);
            printf("\n");
        }
        G->prof_ms[i] = 0;
    }
}

/* --check: each NPU op on the reference values of its inputs, then the reference C on the same inputs; outputs compared
 * byte for byte (the reference outputs are kept) */
static void run_check(htp_graph *G)
{
    k3_graph *g = &G->g;
    long tot_bad = 0, tot_n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        k3_op *op = &g->ops[i];
        if (!G->oi[i].npu) { htp_enqueue_ops(G, i, i + 1); htp_finish(); continue; }
        if (G->oi[i].npu == 2) { htp_ref_run(G, i); continue; }     /* fused quantize: reference values for the walk */
        if (getenv("HTP_CHECK_KINDS")) {     /* vq-lang-gd: check only these kinds (comma separated names); others run on the NPU */
            char kn[64];
            snprintf(kn, sizeof kn, ",%s,", htp_kind_name(op->kind));
            char lst[512];
            snprintf(lst, sizeof lst, ",%s,", getenv("HTP_CHECK_KINDS"));
            if (!strstr(lst, kn)) { htp_enqueue_ops(G, i, i + 1); htp_finish(); continue; }
        }
        /* an op whose output was redirected to a later fused op's output (epilogue / model-level fusion): the group
         * i .. jl is compared on that tensor, with the reference run over the whole group */
        int jl = i, tgt = op->out[0];
        if (G->tab[i].out0 && G->tab[i].out0 != htp_off(G, op->out[0]))
            for (int j = i + 1; j < g->n_ops && jl == i; j++)
                if (G->oi[j].npu == 2 && G->tab[i].out0 == htp_off(G, g->ops[j].out[0])) { jl = j; tgt = g->ops[j].out[0]; }
        void *snap[4 * (K3_NIN + K3_NOUT)], *dsp[K3_NOUT];
        int ids[4 * (K3_NIN + K3_NOUT)], n = 0;
        for (int q = i; q <= jl; q++) {
            if (q != i && G->oi[q].npu != 2) continue;
            for (int j = 0; j < g->ops[q].nin + g->ops[q].nout && n < 4 * (K3_NIN + K3_NOUT); j++) {
                ids[n] = j < g->ops[q].nin ? g->ops[q].in[j] : g->ops[q].out[j - g->ops[q].nin];
                snap[n] = malloc(htp_tbytes(G, ids[n]) + 1);
                memcpy(snap[n], g->t[ids[n]].data, htp_tbytes(G, ids[n]));
                n++;
            }
        }
        const int nout = jl == i ? op->nout : 1;
        int oid[K3_NOUT];
        for (int j = 0; j < nout; j++) oid[j] = jl == i ? op->out[j] : tgt;
        G->hard = 0;
        htp_enqueue_ops(G, i, i + 1);
        htp_finish();
        for (int j = 0; j < nout; j++) {
            dsp[j] = malloc(htp_tbytes(G, oid[j]) + 1);
            memcpy(dsp[j], g->t[oid[j]].data, htp_tbytes(G, oid[j]));
        }
        for (int j = 0; j < n; j++) memcpy(g->t[ids[j]].data, snap[j], htp_tbytes(G, ids[j]));
        for (int q = i; q <= jl; q++)
            if (q == i || G->oi[q].npu == 2) htp_ref_run(G, q);
        long bad = 0, nb = 0, ndiff = 0;
        int first = -1;
        double maxd = 0, maxr = 0;
        for (int j = 0; j < nout; j++) {
            const uint8_t *a = dsp[j], *b = g->t[oid[j]].data;
            size_t sz = htp_tbytes(G, oid[j]);
            for (size_t q = 0; q < sz; q++)
                if (a[q] != b[q]) { if (first < 0) first = (int)q; bad++; }
            const int dtp = g->t[oid[j]].dtype;
            if (dtp == DT_F16 || dtp == DT_F32) {
                const size_t ne = (size_t)g->t[oid[j]].nelem;
                for (size_t q = 0; q < ne; q++) {
                    double x = dtp == DT_F16 ? (double)((const _Float16 *)a)[q] : (double)((const float *)a)[q];
                    double y = dtp == DT_F16 ? (double)((const _Float16 *)b)[q] : (double)((const float *)b)[q];
                    if (x != y && !(x != x && y != y)) { ndiff++; if (fabs(x - y) > maxd || x != x) maxd = x != x ? 1e30 : fabs(x - y); }
                    if (fabs(y) > maxr) maxr = fabs(y);
                }
            }
            nb += (long)sz;
            free(dsp[j]);
        }
        for (int j = 0; j < n; j++) free(snap[j]);
        const int s8 = op->kind == K_QUANTIZE_ROWS_S8 || op->kind == K_LINEAR_DQ_S8 || op->kind == K_LINEAR3_DQ_S8 ||
                       op->kind == K_LINEAR_DQ_ADD_S8 || op->kind == K_Q8;      /* q8: byte-exact vs htp_q8.c */
        printf("CHECK op %d %s %s M=%lld K=%lld N=%lld bytes=%ld mismatches=%ld elem_diff=%ld max_abs=%.3g max_rel=%.3g hard_lanes=%llu%s", i,
               htp_kind_name(op->kind), G->oi[i].impl ? G->oi[i].impl : "?", (long long)op->ip[0], (long long)op->ip[1],
               (long long)op->ip[2], nb, bad, ndiff, maxd, maxr > 0 ? maxd / maxr : 0, (unsigned long long)G->hard,
               bad && s8 ? " FAIL" : "");
        if (jl != i) printf(" group_to=%d", jl);
        printf("\n");
        if (bad && first >= 0 && s8) printf("CHECK_FIRST op %d byte %d\n", i, first);
        if (s8) tot_bad += bad;
        tot_n += nb;
    }
    printf("RESULT check_mismatches=%ld checked_bytes=%ld (int8 kinds byte-exact; other kinds reported per op)\n", tot_bad, tot_n);
}

/* board power (INA232 on the 12 V input, hwmon "ina232" power1_input in uW, ~35 ms update): HTP_PWR=1 samples it every
 * 20 ms on a thread, 2 s idle before the timed loop, then during it */
#include <pthread.h>
#include <dirent.h>
#include <unistd.h>
static char g_pwr_path[256];
static volatile int g_pwr_on;
static double g_pwr_sum;
static long g_pwr_n;
static void *pwr_thread(void *arg)
{
    (void)arg;
    while (g_pwr_on) {
        FILE *f = fopen(g_pwr_path, "r");
        long v = 0;
        if (f) { if (fscanf(f, "%ld", &v) != 1) v = 0; fclose(f); }
        g_pwr_sum += v / 1e6;
        g_pwr_n++;
        usleep(20000);
    }
    return NULL;
}
static pthread_t g_pwr_tid;
static int pwr_enabled(void)
{
    if (!getenv("HTP_PWR") || !atoi(getenv("HTP_PWR"))) return 0;
    if (g_pwr_path[0]) return 1;
    for (int i = 0; i < 32; i++) {
        char nm[128], buf[64] = "";
        snprintf(nm, sizeof nm, "/sys/class/hwmon/hwmon%d/name", i);
        FILE *f = fopen(nm, "r");
        if (!f) continue;
        if (fgets(buf, sizeof buf, f) && !strncmp(buf, "ina232", 6))
            snprintf(g_pwr_path, sizeof g_pwr_path, "/sys/class/hwmon/hwmon%d/power1_input", i);
        fclose(f);
    }
    return g_pwr_path[0] != 0;
}
static void pwr_start(void)
{
    g_pwr_sum = 0;
    g_pwr_n = 0;
    g_pwr_on = 1;
    pthread_create(&g_pwr_tid, NULL, pwr_thread, NULL);
}
static double pwr_stop(void)
{
    g_pwr_on = 0;
    pthread_join(g_pwr_tid, NULL);
    return g_pwr_n ? g_pwr_sum / g_pwr_n : 0;
}
static double g_idle_w;
static void pwr_idle(void)
{
    pwr_start();
    sleep(2);
    g_idle_w = pwr_stop();
}

static int cmd_run(int argc, char **argv)
{
    if (getenv("HTP_LDBG")) { int v = atoi(getenv("HTP_LDBG")); int64_t s1[1]; htp_probe(11, &v, 4, &v, 4, s1, 1); }
    htp_graph *G = htp_load(argv[2], argv[3], argv[4], "graph");
    htp_prepare(G);
    const int iters = atoi(argval(argc, argv, "--iters", "20")), warm = atoi(argval(argc, argv, "--warm", "3"));
    int64_t n;
    uint8_t *in = read_file(argval(argc, argv, "--in", NULL), &n);
    if (!n || (size_t)n % in_bytes(G)) {
        fprintf(stderr, "htp: input is %lld bytes, graph wants (a multiple of) %zu\n", (long long)n, in_bytes(G));
        return 2;
    }
    const int nrec = (int)((size_t)n / in_bytes(G));
    if (argflag(argc, argv, "--check")) {
        set_inputs(G, in);
        run_check(G);
        return 0;
    }
    const int pon = htp_prof;
    htp_prof = 0;
    for (int i = 0; i < warm; i++) { set_inputs(G, in); run_graph(G); }
    double *wall = calloc(iters, sizeof(double));
    const int pw = pwr_enabled();
    if (pw) { pwr_idle(); pwr_start(); }
    const double period = atof(argval(argc, argv, "--period-ms", "0"));   /* > 0: one job per period (idle gaps) */
    for (int i = 0; i < iters; i++) {
        set_inputs(G, in);
        double t0 = htp_now_ms();
        run_graph(G);
        wall[i] = htp_now_ms() - t0;
        if (period > 0) htp_wait_release(t0 + period);    /* early wakeup before the next release (Q351 default) */
    }
    if (pw) {
        const double w = pwr_stop(), med = median(wall, iters);
        printf("RESULT_POWER idle_W=%.2f run_W=%.2f above_idle_W=%.2f energy_mJ_above_idle=%.2f energy_mJ_total=%.2f samples=%ld\n",
               g_idle_w, w, w - g_idle_w, (w - g_idle_w) * med, w * med, g_pwr_n);
    }
    if (pon) {
        htp_prof = 1;
        int pi = iters < 5 ? iters : 5;
        if (getenv("HTP_Q8STAT")) { htp_q8_stat_print(1); htp_q8_opstat_print(G, 0); }       /* reset the q8 counters (timed loop) */
        for (int i = 0; i < pi; i++) { set_inputs(G, in); run_graph(G); }
        print_prof(G, pi);
        if (getenv("HTP_Q8STAT")) { htp_q8_stat_print(pi); htp_q8_opstat_print(G, pi); }
        htp_prof = 0;
    }
    double mn = wall[0], mx = wall[0];
    for (int i = 0; i < iters; i++) { mn = wall[i] < mn ? wall[i] : mn; mx = wall[i] > mx ? wall[i] : mx; }
    if (atof(argval(argc, argv, "--period-ms", "0")) > 0) printf("RESULT_PERIODIC period_ms=%s\n", argval(argc, argv, "--period-ms", "0"));
    if (getenv("HTP_LSTAT")) {
        uint64_t ls[24];
        int64_t st1[1];
        set_inputs(G, in);
        run_graph(G);
        htp_probe(9, ls, 0, ls, 192, st1, 1);
        uint64_t fs[8];
        htp_probe(17, fs, 0, fs, 64, st1, 1);
        htp_fd_lstat(0);
        if (getenv("HTP_LSTAT_OP")) {          /* one op alone (its inputs from the run above) */
            const int o = atoi(getenv("HTP_LSTAT_OP"));
            htp_enqueue_ops(G, o, o + 1);
            htp_finish();
        } else run_graph(G);
        htp_probe(9, ls, 0, ls, 192, st1, 1);
        htp_probe(17, fs, 0, fs, 64, st1, 1);
        printf("LSTAT5 f16 us: stage+pack %.1f hmx %.1f epi_join %.1f wwait %.1f calls %llu phase %.1f x5 %.1f x6 %.1f\n", fs[0] / 19.2,
               fs[1] / 19.2, fs[2] / 19.2, fs[3] / 19.2, (unsigned long long)fs[4], fs[5] / 19.2, fs[6] / 19.2, fs[7] / 19.2);
        htp_fd_lstat(1);
        printf("LSTAT4 quant_div_us(thread sum) %.1f | sdpa stage+pack %.1f hmx12+max %.1f softmax %.1f pass3+out %.1f\n", ls[13] / 19.2,
               ls[16] / 19.2, ls[17] / 19.2, ls[18] / 19.2, ls[19] / 19.2);
        if (getenv("HTP_TF_ADSTAT"))           /* r3 mbh_attn16d counters (they reuse the linear slots) */
            printf("LSTAT7 attn16d us: worker busy max %.1f softmax %.1f prepk %.1f prepqv %.1f unpack %.1f | exec P1 %.1f P2 %.1f P3 %.1f "
                   "op %.1f tail %.1f | waits prep %.1f max+up %.1f sm %.1f\n", ls[0] / 19.2, ls[1] / 19.2, ls[2] / 19.2, ls[3] / 19.2,
                   ls[4] / 19.2, ls[5] / 19.2, ls[6] / 19.2, ls[7] / 19.2, ls[8] / 19.2, ls[19] / 19.2, ls[16] / 19.2, ls[17] / 19.2, ls[18] / 19.2);
        printf("LSTAT6 attn prep (worker sums) transposes %.1f kmean+kc %.1f kmean+kc+packs %.1f | qkv dma %.1f\n", ls[20] / 19.2, ls[21] / 19.2,
               ls[22] / 19.2, ls[23] / 19.2);
        if (ls[15]) printf("LSTAT3 rows %llu again_1thr_us %.1f again_all_us %.1f\n", (unsigned long long)ls[15], ls[13] / 19.2, ls[14] / 19.2);
        printf("LSTAT2 us: i2c_stage %.1f i2c_rows %.1f quant %.1f ablock(incl i2c) %.1f out_drain %.1f\n", ls[8] / 19.2, ls[9] / 19.2,
               ls[10] / 19.2, ls[11] / 19.2, ls[12] / 19.2);
        printf("LSTAT us (one run, all linears): hmx %.1f join_wait+fusedq %.1f pack %.1f | flagged_rows %llu scalar_rows %llu epi_us(sum) %.1f calls %llu\n",
               ls[0] / 19.2, ls[1] / 19.2, ls[2] / 19.2, (unsigned long long)ls[4], (unsigned long long)ls[3], ls[6] / 19.2,
               (unsigned long long)ls[7]);
    }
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
    htp_graph *G = htp_load(argv[2], argv[3], argv[4], "graph");
    k3_graph *g = &G->g;
    int64_t n;
    uint8_t *f = read_file(argval(argc, argv, "--feed", NULL), &n);
    htp_prepare(G);
    void **ref = calloc(g->n_tensors, sizeof(void *));
    int64_t cnt = *(int64_t *)f;
    uint8_t *p = f + 64;
    for (int64_t i = 0; i < cnt; i++) {
        int64_t id, nb;
        memcpy(&id, p, 8);
        memcpy(&nb, p + 8, 8);
        p += 64;
        if (nb != (int64_t)htp_tbytes(G, (int)id)) {
            fprintf(stderr, "htp feed: tensor %lld has %lld bytes, wants %zu\n", (long long)id, (long long)nb, htp_tbytes(G, (int)id));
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
            if (!ref[id]) { fprintf(stderr, "htp feed: no reference value for input %d of op %d\n", id, i); return 2; }
            memcpy(g->t[id].data, ref[id], htp_tbytes(G, id));
        }
        htp_enqueue_ops(G, i, i + 1);
        htp_finish();
        for (int j = 0; j < op->nout; j++) {
            int64_t id = op->out[j], nb = (int64_t)htp_tbytes(G, op->out[j]);
            if ((size_t)nb > bcap) { bcap = (size_t)nb; buf = realloc(buf, bcap); }
            memcpy(buf, g->t[id].data, (size_t)nb);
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
    htp_graph *G = htp_load(argv[2], argv[3], argv[4], "step");
    k3_graph *g = &G->g;
    int64_t nb, sb, tb;
    uint8_t *win = read_file(argval(argc, argv, "--win", NULL), &nb);
    double *sch = read_file(argval(argc, argv, "--sched", NULL), &sb);
    float *temb = read_file(argval(argc, argv, "--temb", NULL), &tb);
    htp_prepare(G);
    const int steps = (int)(sb / (6 * 8)), iters = atoi(argval(argc, argv, "--iters", "1"));
    const int nwmax = atoi(argval(argc, argv, "--nwin", "1000000"));
    const int ix = g->inputs[0], it_ = g->inputs[1], ic = g->inputs[2];
    if (g->t[ix].dtype != DT_F32 || g->t[it_].dtype != DT_F32 || g->t[ic].dtype != DT_F32) {
        fprintf(stderr, "htp ddpm: graph inputs must be f32\n");
        return 2;
    }
    const size_t n = (size_t)g->t[ix].nelem, nc = (size_t)g->t[ic].nelem, ne = (size_t)g->t[it_].nelem;
    const size_t rec = (nc + n + (size_t)steps * n) * 4;
    int nw = (int)(nb / rec);
    if (nw > nwmax) nw = nwmax;
    float *x = malloc(n * 4), *out = malloc(n * 4 * (size_t)nw), *eps = malloc(n * 4);
    if (argflag(argc, argv, "--check")) {              /* per-op check on the first step of window 0 */
        const float *r = (const float *)win;
        memcpy(g->t[ic].data, r, nc * 4);
        memcpy(g->t[ix].data, r + nc, n * 4);
        memcpy(g->t[it_].data, temb + (size_t)sch[0] * ne, ne * 4);
        run_check(G);
        return 0;
    }
    double *ts = calloc((size_t)nw * iters * steps + 1, sizeof(double)), *ta = calloc((size_t)nw * iters + 1, sizeof(double));
    int nts = 0, nta = 0;
    double *rs_dsp = NULL, *rs_a = NULL, *rs_b = NULL, *rs_w = NULL;            /* HTP_RSTAT: per step DSP range, send -> start, end -> receive */
    if (getenv("HTP_RSTAT")) { const size_t k = (size_t)nw * iters * steps + 1; rs_dsp = calloc(k, 8); rs_a = calloc(k, 8); rs_b = calloc(k, 8); rs_w = calloc(k, 8); }
    const int pon = htp_prof;
    htp_prof = 0;
    /* HTP_TRACE_LOOP=s: per-op DSP stamps of timed steps s..s+4 inside the loop (one trace per step; the probe calls
     * sit between the steps) */
    const int tl_step = getenv("HTP_TRACE_LOOP") ? atoi(getenv("HTP_TRACE_LOOP")) : -1;
    const size_t tl_cap = 4 + 512 * 68;
    uint8_t *tl_buf[5];
    double tl_us[5];
    int tl_n = 0;
    uint8_t *tl_pre[5];
    for (int k = 0; k < 5; k++) { tl_buf[k] = tl_step >= 0 ? calloc(1, tl_cap) : NULL; tl_pre[k] = tl_step >= 0 ? calloc(1, 4 + 512 * 16) : NULL; }
    const int pw = pwr_enabled();
    const double period = atof(argval(argc, argv, "--period-ms", "0"));   /* vq-dlm-resident: > 0: released actions */
    if (pw) { pwr_idle(); pwr_start(); }
    for (int w = -1; w < nw; w++) {                    /* w = -1: warm-up on window 0 */
        const float *r = (const float *)(win + (size_t)(w < 0 ? 0 : w) * rec);
        for (int it = 0; it < (w < 0 ? 3 : iters); it++) {
            htp_prof = pon && w == 0 && it == 0;
            double a0 = htp_now_ms();
            memcpy(g->t[ic].data, r, nc * 4);
            memcpy(x, r + nc, n * 4);
            for (int s = 0; s < steps; s++) {
                const double *c = sch + s * 6;
                double s0 = htp_now_ms();
                memcpy(g->t[ix].data, x, n * 4);
                memcpy(g->t[it_].data, temb + (size_t)c[0] * ne, ne * 4);
                const int trl = w >= 0 && tl_step >= 0 && nts >= tl_step && nts < tl_step + 5 && tl_n < 5;   /* htp-qnn252-r4-stu: in-loop trace */
                if (trl) { int en = 1; int64_t s1[1]; htp_probe(23, &en, 4, tl_buf[tl_n], (int)tl_cap, s1, 1); }
                htp_hoist_pre(G, s, (int)c[0]);                    /* vq-dlm-resident: tab2 + cached temb parts (HTP_HOIST=1) */
                run_graph(G);
                htp_hoist_post(G, s, (int)c[0]);
                if (trl) { int en = 0; int64_t s1[1]; htp_probe(43, &en, 0, tl_pre[tl_n], 4 + 512 * 16, s1, 1); htp_probe(23, &en, 4, tl_buf[tl_n], (int)tl_cap, s1, 1); tl_us[tl_n++] = htp_last_range_us; }
                htp_get_output(G, 0, eps);
                if (w >= 0) {
                    ts[nts] = htp_now_ms() - s0;
                    if (rs_dsp) { const uint64_t *S = htp_last_stamps; rs_dsp[nts] = htp_last_range_us; rs_a[nts] = (int64_t)(S[2] - S[0]) / 19.2; rs_b[nts] = (int64_t)(S[4] - S[3]) / 19.2; rs_w[nts] = (int64_t)(S[1] - S[0]) / 19.2; }
                    nts++;
                }
                const float *nz = r + nc + n + (size_t)s * n;
                for (size_t i = 0; i < n; i++) {
                    float x0 = (x[i] - (float)c[1] * eps[i]) / (float)c[2];
                    x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
                    float m = (float)c[3] * x0 + (float)c[4] * x[i];
                    if (c[5] > 0) m = m + (float)c[5] * nz[i];
                    x[i] = m;
                }
            }
            if (w >= 0) ta[nta++] = htp_now_ms() - a0;
            if (period > 0 && w >= 0) htp_wait_release(a0 + period);   /* vq-dlm-resident: one action per period (idle gaps) */
        }
        if (w >= 0) memcpy(out + (size_t)w * n, x, n * 4);
    }
    if (pon) print_prof(G, steps);
    htp_prof = 0;
    for (int r = 0; r < tl_n; r++) {
        uint32_t k;
        memcpy(&k, tl_buf[r], 4);
        const uint32_t *ops = (const uint32_t *)(tl_buf[r] + 4);
        const uint64_t *t = (const uint64_t *)(tl_buf[r] + 4 + k * 4);
        printf("TRACEL_RANGE %d dsp_range_us %.1f ops %u\n", r, tl_us[r], k);
        for (uint32_t i = 0; i < k; i++) {
            const uint64_t *q = t + 8 * i;
            uint64_t pre, pmp;
            memcpy(&pre, tl_pre[r] + 4 + 8 * i, 8);
            memcpy(&pmp, tl_pre[r] + 4 + 8 * k + 8 * i, 8);
            printf("TRACEL %d %u kind %u start %.2f pre %.2f pump %.2f", r, ops[i] & 0xffff, ops[i] >> 16, i ? (q[0] - t[0]) / 19.2 : 0.0,
                   ((int64_t)(pre - q[0])) / 19.2, pmp ? ((int64_t)(pmp - q[0])) / 19.2 : 0.0);
            for (int j = 1; j < 8; j++) if (q[j]) printf(" t%d %.2f", j, (q[j] - q[0]) / 19.2);
            printf("\n");
        }
    }
    if (pw) { double wv = pwr_stop(); printf("RESULT_POWER idle_W=%.2f run_W=%.2f above_idle_W=%.2f energy_mJ_above_idle_per_action=%.2f\n", g_idle_w, wv, wv - g_idle_w, (wv - g_idle_w) * median(ta, nta)); }
    if (rs_dsp && steps > 0 && steps <= 16) {                /* r4-stu: range median per step index of the action */
        double *b = calloc((size_t)nts + 1, sizeof(double));
        printf("RSTAT_STEP");
        for (int s0 = 0; s0 < steps; s0++) {
            int nb2 = 0;
            for (int k = s0; k < nts; k += steps) b[nb2++] = rs_dsp[k];
            printf(" s%d %.1f", s0, median(b, nb2));
        }
        printf("\n");
        free(b);
    }
    if (rs_dsp && getenv("HTP_RSTAT_SEQ")) {                  /* r4-stu: the per-step range series */
        printf("RSTAT_SEQ");
        for (int k = 0; k < nts; k++) printf(" %.0f", rs_dsp[k]);
        printf("\n");
    }
    if (rs_dsp) printf("RSTAT dsp_range_us %.1f send_to_start_us %.1f end_to_recv_us %.1f host_write_us %.1f (medians over steps) range_p10 %.1f p90 %.1f\n",
                       median(rs_dsp, nts), median(rs_a, nts), median(rs_b, nts), median(rs_w, nts), pct(rs_dsp, nts, 0.1), pct(rs_dsp, nts, 0.9));
    lstat_one(G);
    if (getenv("HTP_TRACE")) {             /* one more step with per-op DSP stamps (probe 23) */
        int en = 1;
        const size_t cap = 4 + 512 * 68;
        uint8_t *tb = malloc(cap);
        int64_t s1[1];
        htp_probe(23, &en, 4, tb, (int)cap, s1, 1);
        const double tgap = getenv("HTP_TRACE_GAP_US") ? atof(getenv("HTP_TRACE_GAP_US")) / 1000.0 : 0;   /* host gap before each run */
        const int trn = getenv("HTP_TRACE_N") ? atoi(getenv("HTP_TRACE_N")) : 5;
        double *trr = calloc((size_t)trn + 1, sizeof(double));
        for (int r = 0; r < trn; r++) {
            if (tgap > 0) { const double g0 = htp_now_ms(); while (htp_now_ms() - g0 < tgap) { } }
            if (getenv("HTP_TRACE_IO")) { htp_get_output(G, 0, eps); memcpy(g->t[ix].data, x, n * 4); memcpy(g->t[it_].data, temb + (size_t)sch[6 * (r % steps)] * ne, ne * 4); }
            const double h0 = htp_now_ms();
            run_graph(G);
            const uint64_t *S = htp_last_stamps;
            trr[r] = htp_last_range_us;
            if (r < 5) printf("TRACE_RANGE host_us %.1f dsp_range_us %.1f send_to_start_us %.1f end_to_recv_us %.1f\n", (htp_now_ms() - h0) * 1000,
                   htp_last_range_us, ((int64_t)(S[2] - S[0])) / 19.2, ((int64_t)(S[4] - S[3])) / 19.2);
        }
        printf("TRACE_RANGES n %d median_dsp_range_us %.1f p10 %.1f p90 %.1f\n", trn, median(trr, trn), pct(trr, trn, 0.1), pct(trr, trn, 0.9));
        free(trr);
        en = 0;
        htp_probe(23, &en, 4, tb, (int)cap, s1, 1);
        uint32_t k;
        memcpy(&k, tb, 4);
        const uint32_t *ops = (const uint32_t *)(tb + 4);
        const uint64_t *t = (const uint64_t *)(tb + 4 + k * 4);
        for (uint32_t i = 0; i < k; i++) {
            const uint64_t *r = t + 8 * i;
            printf("TRACE %u kind %u start %.2f", ops[i] & 0xffff, ops[i] >> 16, i ? (r[0] - t[0]) / 19.2 : 0.0);
            for (int j = 1; j < 8; j++) if (r[j]) printf(" t%d %.2f", j, (r[j] - r[0]) / 19.2);
            printf("\n");
        }
        free(tb);
    }
    htp_hoist_stats(G);
    if (period > 0) printf("RESULT_PERIODIC period_ms=%.3f action_p50=%.3f action_p90=%.3f action_p99=%.3f action_max=%.3f\n", period,
                           median(ta, nta), pct(ta, nta, 0.9), pct(ta, nta, 0.99), pct(ta, nta, 1.0));
    printf("RESULT ddpm windows=%d steps=%d iters=%d step_ms=%.3f step_p99=%.3f action_ms=%.3f action_p99=%.3f cpu_ops=%d\n", nw,
           steps, iters, median(ts, nts), pct(ts, nts, 0.99), median(ta, nta), pct(ta, nta, 0.99), G->nfallback);
    const char *outp = argval(argc, argv, "--out", NULL);
    if (outp) write_file(outp, out, n * 4 * (size_t)nw);
    return 0;
}

static int cmd_chunk(int argc, char **argv)
{
    htp_graph *V = htp_load(argv[2], argv[3], argv[4], "vision");
    htp_graph *Pg = htp_load(argv[5], argv[6], argv[7], "prefix");
    htp_graph *S = htp_load(argv[8], argv[9], argv[10], "step");
    htp_prepare(V);
    htp_prepare(Pg);
    htp_prepare(S);
    const int steps = atoi(argval(argc, argv, "--steps", "5"));
    const int iters = atoi(argval(argc, argv, "--iters", "1")), warm = atoi(argval(argc, argv, "--warm", "1"));
    const int nobs_max = atoi(argval(argc, argv, "--nobs", "1000000"));
    int64_t nb, tb;
    uint8_t *obs = read_file(argval(argc, argv, "--obs", NULL), &nb);
    float *temb = read_file(argval(argc, argv, "--temb", NULL), &tb);
    const size_t pix = htp_tbytes(V, V->g.inputs[0]), lang = htp_tbytes(Pg, Pg->g.inputs[1]),
                 state = htp_tbytes(Pg, Pg->g.inputs[2]), noise = htp_tbytes(S, S->g.inputs[1]);
    const size_t rec = pix + lang + state + noise, tsz = htp_tbytes(S, S->g.inputs[2]);
    if (nb % rec || tb != (int64_t)(steps * tsz)) { fprintf(stderr, "htp chunk: obs / temb sizes\n"); return 2; }
    if (htp_tbytes(V, V->g.outputs[0]) != htp_tbytes(Pg, Pg->g.inputs[0]) ||
        htp_tbytes(Pg, Pg->g.outputs[0]) != htp_tbytes(S, S->g.inputs[0])) {
        fprintf(stderr, "htp chunk: graph interfaces do not match\n");
        return 2;
    }
    int nobs = (int)(nb / rec);
    if (nobs > nobs_max) nobs = nobs_max;
    const int nx = (int)(noise / 4);
    float *x = malloc(noise), *acts = malloc(noise * (size_t)nobs), *v = malloc(noise);
    double *tv = calloc((size_t)iters * nobs + 1, 8), *tp = calloc((size_t)iters * nobs + 1, 8),
           *ts = calloc((size_t)iters * nobs * steps + 1, 8), *tc = calloc((size_t)iters * nobs + 1, 8);
    int nt = 0, nts = 0;
    const int pon = htp_prof;
    const float dt = -1.0f / steps;
    const int pw = pwr_enabled();
    if (pw) { pwr_idle(); pwr_start(); }
    for (int o = 0; o < nobs; o++) {
        const uint8_t *r = obs + (size_t)o * rec;
        for (int it = -warm; it < iters; it++) {
            htp_prof = pon && it == 0 && o == 0;
            double c0 = htp_now_ms();
            memcpy(V->g.t[V->g.inputs[0]].data, r, pix);
            run_graph(V);
            double c1 = htp_now_ms();
            /* graph to graph: host copy between arenas (both IO-coherent) */
            memcpy(Pg->g.t[Pg->g.inputs[0]].data, V->g.t[V->g.outputs[0]].data, htp_tbytes(V, V->g.outputs[0]));
            memcpy(Pg->g.t[Pg->g.inputs[1]].data, r + pix, lang);
            memcpy(Pg->g.t[Pg->g.inputs[2]].data, r + pix + lang, state);
            run_graph(Pg);
            double c2 = htp_now_ms();
            memcpy(S->g.t[S->g.inputs[0]].data, Pg->g.t[Pg->g.outputs[0]].data, htp_tbytes(Pg, Pg->g.outputs[0]));
            memcpy(x, r + pix + lang + state, noise);
            for (int s = 0; s < steps; s++) {
                double s0 = htp_now_ms();
                memcpy(S->g.t[S->g.inputs[1]].data, x, noise);
                memcpy(S->g.t[S->g.inputs[2]].data, temb + (size_t)s * (tsz / 4), tsz);
                run_graph(S);
                htp_get_output(S, 0, v);
                for (int i = 0; i < nx; i++) x[i] = x[i] + dt * v[i];
                if (it >= 0) ts[nts++] = htp_now_ms() - s0;
            }
            double c3 = htp_now_ms();
            if (it >= 0) { tv[nt] = c1 - c0; tp[nt] = c2 - c1; tc[nt] = c3 - c0; nt++; }
            if (htp_prof) { print_prof(V, 1); print_prof(Pg, 1); print_prof(S, steps); }
            htp_prof = 0;
        }
        memcpy(acts + (size_t)o * nx, x, noise);
    }
    if (pw) { double wv = pwr_stop(); printf("RESULT_POWER idle_W=%.2f run_W=%.2f above_idle_W=%.2f energy_mJ_above_idle_per_chunk=%.2f\n", g_idle_w, wv, wv - g_idle_w, (wv - g_idle_w) * median(tc, nt)); }
    lstat_one(V); lstat_one(Pg); lstat_one(S);
    printf("RESULT chunk nobs=%d iters=%d vision_ms=%.3f prefix_ms=%.3f step_ms=%.3f chunk_ms=%.3f chunk_p99=%.3f cpu_ops=%d\n",
           nobs, iters, median(tv, nt), median(tp, nt), median(ts, nts), median(tc, nt), pct(tc, nt, 0.99),
           V->nfallback + Pg->nfallback + S->nfallback);
    const char *outp = argval(argc, argv, "--out", NULL);
    if (outp) write_file(outp, acts, noise * (size_t)nobs);
    return 0;
}

/* probes of the DSP arithmetic the exact kernels rely on (see dsp/mbhtp_test.c) */
static uint32_t rng = 12345;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static float rf(void)                   /* random float with random exponent in [2^-30, 2^30], random sign */
{
    uint32_t u = (rnd() & 0x807fffffu) | ((uint32_t)(97 + rnd() % 60) << 23);
    float f; memcpy(&f, &u, 4); return f;
}
static uint32_t fb(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint16_t hb(_Float16 h) { uint16_t u; memcpy(&u, &h, 2); return u; }

/* synthetic quantize + int8 linear graph: htp lintest M K N [add 0|1] [iters] [nout 1|3] -- exactness vs the reference
 * C (--check path) and NPU timing of both ops */
static int cmd_lintest(int argc, char **argv)
{
    const int M = atoi(argv[2]), K = atoi(argv[3]), N = atoi(argv[4]);
    const int add = argc > 5 ? atoi(argv[5]) : 0, iters = argc > 6 ? atoi(argv[6]) : 10, n3 = argc > 7 && atoi(argv[7]) == 3;
    htp_graph *G = calloc(1, sizeof *G);
    k3_graph *g = &G->g;
    snprintf(G->tag, sizeof G->tag, "lintest");
    g->n_tensors = 9;
    g->n_ops = 2;
    g->t = calloc(g->n_tensors, sizeof(k3_tensor));
    const int Nq = n3 ? N / 3 : N;
    int dts[9] = {DT_F16, DT_F32, DT_I8, DT_F32, DT_F16, DT_F16, DT_F16, DT_F16, 0};
    int64_t ne[9] = {(int64_t)M * K, K, (int64_t)M * K, M, (int64_t)M * Nq, (int64_t)M * N, (int64_t)M * Nq, (int64_t)M * Nq, 1};
    for (int i = 0; i < 9; i++) { g->t[i].dtype = dts[i]; g->t[i].kind = TK_BUF; g->t[i].nelem = ne[i]; }
    g->n_in = 2; g->n_out = 1;
    g->inputs = malloc(8); g->outputs = malloc(4);
    g->inputs[0] = 0; g->inputs[1] = 1; g->outputs[0] = 4;
    g->ops = calloc(2, sizeof(k3_op));
    k3_op *q = &g->ops[0], *l = &g->ops[1];
    q->kind = K_QUANTIZE_ROWS_S8; q->nin = 2; q->nout = 2; q->in[0] = 0; q->in[1] = 1; q->out[0] = 2; q->out[1] = 3;
    q->ip[0] = M; q->ip[1] = K;
    l->kind = n3 ? K_LINEAR3_DQ_S8 : add ? K_LINEAR_DQ_ADD_S8 : K_LINEAR_DQ_S8;
    l->nin = add && !n3 ? 3 : 2; l->in[0] = 2; l->in[1] = 3; l->in[2] = 5;
    l->nout = n3 ? 3 : 1; l->out[0] = 4; l->out[1] = 6; l->out[2] = 7;
    l->ip[0] = M; l->ip[1] = K; l->ip[2] = Nq;
    if (n3) { l->ip[3] = Nq; l->ip[4] = Nq; }
    for (int i = 0; i < 2; i++) { g->ops[i].w[0] = g->ops[i].w[1] = g->ops[i].w[2] = -1; g->ops[i].f16 = k3_op_is_f16(g, &g->ops[i]); }
    int8_t *w = malloc((size_t)N * K);
    float *ws = malloc(4 * N), *b = malloc(4 * N);
    for (size_t i = 0; i < (size_t)N * K; i++) w[i] = (int8_t)((int)(rnd() % 255) - 127);
    for (int n = 0; n < N; n++) { ws[n] = (0.5f + (rnd() % 1000) / 1000.0f) / 127.0f * 0.02f; b[n] = ((int)(rnd() % 2001) - 1000) / 500.0f; }
    l->wp[0] = w; l->wp[1] = b; l->wp[2] = ws;
    g->cblob = malloc(64); g->cbytes = 0;
    G->wh = NULL;
    G->oi = calloc(2, sizeof(htp_opinfo));
    G->prof_ms = calloc(2, sizeof(double));
    htp_prepare(G);
    if (getenv("HTP_LDBG")) { int v = atoi(getenv("HTP_LDBG")); int64_t s1[1]; htp_probe(11, &v, 4, &v, 4, s1, 1); }
    _Float16 *x = g->t[0].data;
    float *ci = g->t[1].data;
    for (size_t i = 0; i < (size_t)M * K; i++) x[i] = (_Float16)(((int)(rnd() % 20001) - 10000) / 3000.0f);
    for (int k = 0; k < K; k++) ci[k] = 0.5f + (rnd() % 1000) / 1000.0f;
    _Float16 *ad = g->t[5].data;
    for (size_t i = 0; i < (size_t)M * N; i++) ad[i] = (_Float16)(((int)(rnd() % 20001) - 10000) / 1000.0f);
    run_check(G);
    /* timing: each op alone, from DSP timestamps */
    double tq = 1e30, tl = 1e30, tw = 1e30;
    for (int it = 0; it < iters; it++) {
        double t0 = htp_now_ms();
        htp_enqueue_ops(G, 0, 2);
        htp_finish();
        double t1 = htp_now_ms();
        double a = (G->ts[1] - G->ts[0]) / 19200.0, c = (G->ts[3] - G->ts[2]) / 19200.0;
        if (a < tq) tq = a;
        if (c < tl) tl = c;
        if (t1 - t0 < tw) tw = t1 - t0;
    }
    uint64_t ls[8];
    int64_t st1[1];
    htp_probe(9, ls, 0, ls, 64, st1, 1);
    htp_probe(9, ls, 0, ls, 64, st1, 1);  /* reset, then one timed run */
    htp_enqueue_ops(G, 1, 2);
    htp_finish();
    htp_probe(9, ls, 0, ls, 64, st1, 1);
    printf("LSTAT us: hmx %.1f join_wait %.1f pack %.1f | flagged_rows %llu scalar_rows %llu fix_us(sum) %.1f epi_us(sum) %.1f\n", ls[0] / 19.2,
           ls[1] / 19.2, ls[2] / 19.2, (unsigned long long)ls[4], (unsigned long long)ls[3], ls[5] / 19.2, ls[6] / 19.2);
    printf("RESULT lintest M=%d K=%d N=%d add=%d nout=%d quant_ms=%.3f linear_ms=%.3f (%.2f TOPS) wall_ms=%.3f hard=%llu\n", M, K, N,
           add, n3 ? 3 : 1, tq, tl, 2.0 * M * N * K / tl / 1e9, tw, (unsigned long long)G->hard);
    return 0;
}

static int cmd_vprobe(void)
{
    uint8_t d[256];
    int64_t st[8] = {0};
    int e = htp_probe(14, d, 0, d, 256, st, 8);
    printf("VPROBE rc=%d copy1MB_1thr_ticks aligned %lld uvec %lld unaligned %lld | all-threads(4MB) %lld %lld %lld | vmpy_sf_chain4096 %lld ticks\n", e,
           (long long)st[1], (long long)st[2], (long long)st[3], (long long)st[4], (long long)st[5], (long long)st[6], (long long)st[7]);
    return 0;
}
/* HMX fp16 semantics (probe 15): layouts of REPORT 12.3 (element (r, c) at half (r/2)*64 + c*2 + r%2 for activations,
 * weights with k as the row, outputs). Tests: (1) scale 1 bias 0: output vs RN16(exact); (2) A = one nonzero row, per
 * column bias = -RN16(exact dot): output = HMX's own residual (internal precision, bias before the final rounding?);
 * (3) bias = -exact max-ish offset: |out - (dot - b)| relative to |dot - b|; (4) column scale 0.125. */
static inline int tix(int r, int c) { return (r / 2) * 64 + c * 2 + (r & 1); }
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
/* workers spin on the task generation while a range runs: opt-in (power tradeoff, question for Dima), on with
 * HTP_SPIN=1 or with the fp16 HMX variant (HTP_F16HMX=1); HTP_NOSPIN=1 forces it off */
static int htp_spin_wanted(void)
{
    if (getenv("HTP_NOSPIN") && atoi(getenv("HTP_NOSPIN"))) return 0;
    if (getenv("HTP_SPIN")) return atoi(getenv("HTP_SPIN")) != 0;
    return getenv("HTP_F16HMX") && atoi(getenv("HTP_F16HMX"));
}
static int cmd_dmaprobe(void)          /* UDMA 2D throughput vs row size (probe 19, htp-dav2) */
{
    uint8_t d[8];
    int64_t st[30] = {0};
    const int rows[10] = {64, 128, 216, 256, 512, 756, 1024, 2048, 4096, 16384};
    int e = htp_probe(19, d, 0, d, 8, st, 30);
    for (int i = 0; i < 10; i++)
        printf("DMAPROBE rc=%d row_bytes %d in_GBps %.2f out_GBps %.2f (bytes %lld)\n", e, rows[i], st[3 * i + 2] / (st[3 * i] / 19.2e6) / 1e9,
               st[3 * i + 2] / (st[3 * i + 1] / 19.2e6) / 1e9, (long long)st[3 * i + 2]);
    return 0;
}
/* opt-in features of the fp16 HMX variant, on with HTP_F16HMX=1 unless NAME=0: HTP_FASTTS (no per-op cache clean of
 * the hang-diagnosis stamps), HTP_WPF (cross-op weight prefetch thread, dsp/mbhtp_pf.c), HTP_EXECSPIN (DSP threads poll
 * for the next range for 5 ms instead of sleeping), HTP_MBOX (shared-memory mailbox dispatch, polled by the spinning executor;
 * the dspqueue message stays as the wake-up) */
static int htp_f16_opt(const char *name)
{
    if (getenv(name)) return atoi(getenv(name)) != 0;
    return getenv("HTP_F16HMX") && atoi(getenv("HTP_F16HMX"));
}
/* the wake scheme's companions (mailbox dispatch, no per-op stamp clean): on by default with the wake default
 * (Dima 2026-11-30), off with HTP_WAKE=0 unless the fp16 variant turns them on; NAME=0/1 overrides */
static int htp_wake_opt(const char *name)
{
    if (getenv(name)) return atoi(getenv(name)) != 0;
    if (!(getenv("HTP_WAKE") && !atoi(getenv("HTP_WAKE")))) return 1;
    return htp_f16_opt(name);
}
static int cmd_lprobe(void)            /* fixed costs (probe 22), microseconds per call */
{
    uint8_t *a = calloc(1, 65536), *o = calloc(1, 65536);
    int64_t st[9] = {0};
    int e = htp_probe(22, a, 65536, o, 65536, st, 9);
    const char *nm[9] = {"", "parallel_spin", "dma128_ddr_vtcm", "dma8k_ddr_vtcm", "dma8k_vtcm_vtcm", "dma8k_vtcm_ddr", "clean16", "launch_join_spin", "parallel_sleep"};
    printf("LPROBE rc=%d", e);
    for (int i = 1; i < 9; i++) printf(" %s=%.2f", nm[i], st[i] / 19.2 / 100);
    printf(" (us per call)\n");
    return 0;
}
static int cmd_fprobe(void)            /* HVX fp op throughput (probe 18) */
{
    uint8_t d[256];
    int64_t st[11];
    htp_probe(18, d, 0, d, 256, st, 11);
    const double ops = 8.0 * 4096, f = 1497.6 / 19.2;          /* core cycles per qtimer tick at the burst clock */
    const char *nm[6] = {"vmpy_sf", "vmpy_qf32", "vadd_qf32", "vmpy_hf", "vmpy_qf16", "vadd_hf"};
    for (int i = 0; i < 6; i++) printf("FPROBE %s cycles_per_op %.2f\n", nm[i], st[1 + i] * f / ops);
    const char *nm2[4] = {"hexp_neg(64 lanes)", "hsigmoid(64)", "vexp_fast(32, sf)", "hgelu(64)"};
    for (int i = 0; i < 4; i++) printf("FPROBE %s cycles_per_vector %.1f\n", nm2[i], st[7 + i] * f / (8.0 * 512));
    return 0;
}
static int cmd_hprobe(void)
{
    srand(7);
    uint8_t src[4356], dst[2048];
    uint16_t *A = (uint16_t *)src, *W = (uint16_t *)(src + 2048), *S = (uint16_t *)(src + 4096);
    float a[32][32], w[32][32];
    int64_t st[1];
    for (int test = 0; test < 6; test++) {
        const float amp = test >= 3 ? 3.0f : 1.0f;
        int rep = test == 5 ? 2 : 1;
        for (int r = 0; r < 32; r++)
            for (int k = 0; k < 32; k++) {
                a[r][k] = h2f(f2h(amp * ((rand() / (float)RAND_MAX) * 2 - 1)));
                w[k][r] = h2f(f2h(amp * ((rand() / (float)RAND_MAX) * 2 - 1)));
                if ((test == 1 || test == 4) && r > 0) a[r][k] = 0.0f;
            }
        double ex[32][32];
        for (int r = 0; r < 32; r++)
            for (int c = 0; c < 32; c++) {
                double d = 0;
                for (int k = 0; k < 32; k++) d += (double)a[r][k] * w[k][c];
                ex[r][c] = d * rep;
            }
        float scale = test == 2 ? 0.125f : 1.0f;
        float bias[32];
        for (int c = 0; c < 32; c++) {
            bias[c] = 0;
            if (test == 1 || test == 4) bias[c] = -h2f(f2h((float)(ex[0][c] * scale)));
            if (test == 3) bias[c] = -h2f(f2h((float)(ex[0][c] * scale))) - 0.3f;
            bias[c] = h2f(f2h(bias[c]));
        }
        for (int r = 0; r < 32; r++)
            for (int k = 0; k < 32; k++) { A[tix(r, k)] = f2h(a[r][k]); W[tix(k, r)] = f2h(w[k][r]); }
        memset(S, 0, 256);
        for (int c = 0; c < 32; c++) { S[2 * c] = f2h(scale); S[2 * c + 1] = f2h(bias[c]); }
        memcpy(src + 4352, &rep, 4);
        int e = htp_probe(15, src, 4356, dst, 2048, st, 1);
        const uint16_t *O = (const uint16_t *)dst;
        int nexact = 0, n = 0;
        double maxe = 0, maxrel = 0;
        for (int r = 0; r < (test == 1 || test == 4 ? 1 : 32); r++)
            for (int c = 0; c < 32; c++) {
                const double ref = ex[r][c] * scale + bias[c];
                const double got = h2f(O[tix(r, c)]);
                nexact += O[tix(r, c)] == f2h((float)ref);
                const double er = fabs(got - ref);
                if (er > maxe) maxe = er;
                const double rel = er / (fabs(ref) > 1e-30 ? fabs(ref) : 1e-30);
                if (rel > maxrel) maxrel = rel;
                n++;
                if (test == 1 && c < 6) printf("HPROBE1 c=%d dot=%.9g bias=%.9g ref_resid=%.6g got=%.6g\n", c, ex[0][c], bias[c], ref, got);
            }
        printf("HPROBE test=%d rc=%d amp=%.1f scale=%.3f rep=%d n=%d equal_RN16(ref)=%d max_abs_err=%.3g max_rel_err=%.3g\n", test, e, amp,
               scale, rep, n, nexact, maxe, maxrel);
    }
    return 0;
}
/* exact vector divisions of the quantize (probe 16): random amax over many binades + edge mantissas */
static int cmd_dprobe(void)
{
    const int N = 1 << 16;
    float *a = malloc(sizeof(float) * N);
    long tot[4] = {0, 0, 0, 0};
    srand(11);
    for (int rep = 0; rep < 64; rep++) {
        for (int i = 0; i < N; i++) {
            uint32_t u;
            const int mode = i % 4;
            const uint32_t e = 127 - 40 + (uint32_t)(rand() % 80);
            uint32_t m = ((uint32_t)rand() << 8 ^ (uint32_t)rand()) & 0x7fffff;
            if (mode == 1) m = 0;                                   /* powers of two */
            if (mode == 2) m = 0x7fffff - (uint32_t)(rand() & 15);   /* top of binade */
            if (mode == 3) m = (uint32_t)(rand() & 15);              /* bottom of binade */
            u = e << 23 | m;
            memcpy(&a[i], &u, 4);
        }
        int64_t st[5] = {0};
        uint8_t d[4];
        int e = htp_probe(16, a, 4 * N, d, 4, st, 5);
        if (e) { printf("DPROBE rc=%d\n", e); return 1; }
        for (int j = 0; j < 3; j++) tot[j] += st[j + 1];
        if (st[4] >= 0 && !tot[3]) { tot[3] = 1; printf("DPROBE first mismatch amax=%.9g bits=%08x\n", a[st[4]], *(uint32_t *)&a[st[4]]); }
    }
    printf("DPROBE values=%d s_mismatch=%ld inv_mismatch=%ld scalar_lanes=%ld\n", 64 * N, tot[0], tot[1], tot[2]);
    free(a);
    return 0;
}
/* HMX fp16 accumulator format (probe 15, row 0 only, one test per column): {a0, a1, w0, w1, bias}; out = a0 w0 + a1 w1 + bias */
static int cmd_hprobe2(void)
{
    uint8_t src[4356], dst[2048];
    uint16_t *A = (uint16_t *)src, *W = (uint16_t *)(src + 2048), *S = (uint16_t *)(src + 4096);
    double t[32][5];
    int n = 0;
    for (int e = 8; e <= 24 && n < 32; e += 2) { t[n][0] = 1; t[n][1] = ldexp(1, -e); t[n][2] = 1; t[n][3] = 1; t[n][4] = -1; n++; }   /* add */
    for (int e = 8; e <= 24 && n < 32; e += 2) { t[n][0] = 1; t[n][1] = -ldexp(1, -e); t[n][2] = 1; t[n][3] = 1; t[n][4] = -1; n++; }
    { t[n][0] = 1 + ldexp(1, -10); t[n][1] = 0; t[n][2] = 1 + ldexp(1, -10); t[n][3] = 0; t[n][4] = -(1 + ldexp(1, -9)); n++; }       /* product low bits */
    { t[n][0] = 1 + ldexp(1, -10); t[n][1] = 0; t[n][2] = 1 + 3 * ldexp(1, -10); t[n][3] = 0; t[n][4] = -(1 + 4 * ldexp(1, -10)); n++; }
    { t[n][0] = 1 + 1023 * ldexp(1, -10); t[n][1] = 0; t[n][2] = 1 + 1023 * ldexp(1, -10); t[n][3] = 0; t[n][4] = -4; n++; }
    { t[n][0] = 1024; t[n][1] = 1; t[n][2] = 1; t[n][3] = ldexp(1, -6); t[n][4] = -1024; n++; }                               /* big + small */
    { t[n][0] = 1024; t[n][1] = 1; t[n][2] = 1; t[n][3] = ldexp(1, -12); t[n][4] = -1024; n++; }
    { t[n][0] = 64; t[n][1] = 1; t[n][2] = 1; t[n][3] = ldexp(1, -12); t[n][4] = -64; n++; }
    { t[n][0] = 1; t[n][1] = 1; t[n][2] = ldexp(1, -14); t[n][3] = ldexp(1, -14); t[n][4] = 0; n++; }                          /* tiny */
    while (n < 32) { t[n][0] = t[n][1] = t[n][2] = t[n][3] = t[n][4] = 0; n++; }
    memset(src, 0, sizeof src);
    for (int c = 0; c < 32; c++) {
        A[tix(0, 2 * (c % 16))] = 0;
    }
    /* each column c uses k rows 2c', 2c'+1 of W only; A row 0 has a0 at k = 0 and a1 at k = 1 -> one shared A row: use
       per-column k pairs instead: A[0][2j] = a0_j, A[0][2j+1] = a1_j for j = c (16 columns) -> 16 tests per call */
    int tot = 0;
    for (int base = 0; base < 32; base += 16) {
        memset(src, 0, sizeof src);
        for (int j = 0; j < 16; j++) {
            const double *x = t[base + j];
            A[tix(0, 2 * j)] = f2h((float)x[0]);
            A[tix(0, 2 * j + 1)] = f2h((float)x[1]);
            W[tix(2 * j, j)] = f2h((float)x[2]);
            W[tix(2 * j + 1, j)] = f2h((float)x[3]);
            S[2 * j] = 0x3c00;
            S[2 * j + 1] = f2h((float)x[4]);
        }
        int rep = 1;
        memcpy(src + 4352, &rep, 4);
        int64_t st[1];
        htp_probe(15, src, 4356, dst, 2048, st, 1);
        const uint16_t *O = (const uint16_t *)dst;
        for (int j = 0; j < 16; j++) {
            const double *x = t[base + j];
            const double ex = x[0] * x[2] + x[1] * x[3] + x[4];
            printf("HPROBE2 a0=%.10g a1=%.10g w0=%.10g w1=%.10g bias=%.10g exact=%.6g got=%.6g\n", x[0], x[1], x[2], x[3], x[4], ex,
                   h2f(O[tix(0, j)]));
            tot++;
        }
    }
    return 0;
}
static int cmd_probe(int argc, char **argv)
{
    (void)argc; (void)argv;
    const int N = 1 << 16;
    float *a = malloc(8 * N), *o = malloc(16 * N);
    int64_t st[4];
    /* 1: sf mul / add / sub */
    for (int i = 0; i < N; i++) { a[i] = rf(); a[N + i] = (i & 3) == 0 ? -a[i] * (1 + (rnd() % 4) / 1e7f) : rf(); }
    a[0] = 0.0f; a[N] = -0.0f; a[1] = -0.0f; a[N + 1] = 0.0f;
    int e = htp_probe(1, a, 8 * N, o, 12 * N, st, 1);
    long bm = 0, ba = 0, bs = 0;
    for (int i = 0; i < N; i++) {
        bm += fb(o[i]) != fb(a[i] * a[N + i]);
        ba += fb(o[N + i]) != fb(a[i] + a[N + i]);
        bs += fb(o[2 * N + i]) != fb(a[i] - a[N + i]);
    }
    printf("PROBE 1 sf mul/add/sub rc=%d mismatches mul %ld add %ld sub %ld of %d (0+-0: add %08x sub %08x)\n", e, bm, ba,
           bs, N, fb(o[N]), fb(o[2 * N + 1]));
    /* 2: vcvt hf <- (u, v): order and rounding */
    for (int i = 0; i < N; i++) {
        uint32_t u = (rnd() & 0x807fffffu) | ((uint32_t)(100 + rnd() % 45) << 23);   /* f16 subnormal .. overflow */
        memcpy(&a[i], &u, 4);
    }
    for (int i = 0; i < 64; i++) a[i] = (float)(i + 1);
    e = htp_probe(2, a, 4 * N, o, 2 * N, st, 1);
    const uint16_t *h = (const uint16_t *)o;
    printf("PROBE 2 vcvt(u=a[0:32], v=a[32:64]) halves 0..7 as values:");
    for (int i = 0; i < 8; i++) { _Float16 x; memcpy(&x, &h[i], 2); printf(" %g", (float)x); }
    printf("\n");
    long bad_il = 0, bad_dl = 0;            /* candidate orders: interleave v,u ; deal u then v */
    for (int b = 64; b < N; b += 64)
        for (int j = 0; j < 32; j++) {
            bad_il += h[b + 2 * j] != hb((_Float16)a[b + j]) || h[b + 2 * j + 1] != hb((_Float16)a[b + 32 + j]);
            bad_dl += h[b + j] != hb((_Float16)a[b + j]) || h[b + 32 + j] != hb((_Float16)a[b + 32 + j]);
        }
    printf("PROBE 2 rc=%d rounding mismatches: if out[2j]=u[j],out[2j+1]=v[j]: %ld ; if out[j]=u[j],out[32+j]=v[j]: %ld\n", e,
           bad_il, bad_dl);
    /* 3: widen hf -> W.sf */
    uint16_t *hs = (uint16_t *)a;
    for (int i = 0; i < N; i++) hs[i] = (uint16_t)rnd();
    for (int i = 0; i < 64; i++) { _Float16 x = (_Float16)(i + 1); memcpy(&hs[i], &x, 2); }
    e = htp_probe(3, a, 2 * N, o, 4 * N, st, 1);
    printf("PROBE 3 widen first 6 floats (lo):");
    for (int i = 0; i < 6; i++) printf(" %g", o[i]);
    printf(" (hi):");
    for (int i = 0; i < 6; i++) printf(" %g", o[32 + i]);
    long bw = 0;
    for (int b = 64; b < N; b += 64)
        for (int j = 0; j < 32; j++) {
            _Float16 x0, x1; memcpy(&x0, &hs[b + 2 * j], 2); memcpy(&x1, &hs[b + 2 * j + 1], 2);
            float f0 = (float)x0, f1 = (float)x1;
            bw += (fb(o[b + j]) != fb(f0) && !(f0 != f0 && o[b + j] != o[b + j])) ||
                  (fb(o[b + 32 + j]) != fb(f1) && !(f1 != f1 && o[b + 32 + j] != o[b + 32 + j]));
        }
    printf("\nPROBE 3 rc=%d mismatches assuming lo=even, hi=odd: %ld\n", e, bw);
    /* 4: conv sf <- w, w <- sf */
    int32_t *ai = (int32_t *)a;
    for (int i = 0; i < N; i++) ai[i] = (int32_t)rnd() >> (rnd() % 8);
    for (int i = 0; i < N; i++) a[N + i] = (float)((int32_t)rnd() >> (8 + rnd() % 16)) + (rnd() % 1000) / 1000.0f * ((rnd() & 1) ? 1 : -1);
    a[N] = 2.5f; a[N + 1] = -2.5f; a[N + 2] = 3.5f; a[N + 3] = 0.7f; a[N + 4] = -0.7f;
    e = htp_probe(4, a, 8 * N, o, 8 * N, st, 1);
    long bcf = 0, btr = 0, brn = 0;
    const int32_t *oi = (const int32_t *)o;
    for (int i = 0; i < N; i++) {
        bcf += fb(o[i]) != fb((float)ai[i]);
        btr += oi[N + i] != (int32_t)a[N + i];
        brn += oi[N + i] != (int32_t)__builtin_rintf(a[N + i]);
    }
    printf("PROBE 4 rc=%d sf<-w mismatches vs RNE %ld; w<-sf: vs trunc %ld vs rint %ld (2.5->%d -2.5->%d 3.5->%d 0.7->%d -0.7->%d)\n",
           e, bcf, btr, brn, oi[N], oi[N + 1], oi[N + 2], oi[N + 3], oi[N + 4]);
    /* 5: vshuff */
    uint8_t *s8 = (uint8_t *)a;
    for (int i = 0; i < 256; i++) s8[i] = (uint8_t)i;
    e = htp_probe(5, a, 256, o, 512, st, 1);
    const uint8_t *ob = (const uint8_t *)o;
    printf("PROBE 5 rc=%d shuff(v1,v0,-1) lo[0..7]:", e);
    for (int i = 0; i < 8; i++) printf(" %d", ob[i]);
    printf(" hi[0..3]:");
    for (int i = 0; i < 4; i++) printf(" %d", ob[128 + i]);
    printf(" | shuff(v1,v0,-2) lo[0..7]:");
    for (int i = 0; i < 8; i++) printf(" %d", ob[256 + i]);
    printf(" hi[0..3]:");
    for (int i = 0; i < 4; i++) printf(" %d", ob[384 + i]);
    printf("\n");
    /* 6: scalar double / division / f16 */
    const int R = N / 4;
    for (int i = 0; i < R; i++) {
        int32_t acc = (int32_t)rnd() >> (rnd() % 24);
        float rs = rf(), ws = rf(), b = rf();
        memcpy((uint8_t *)a + 16 * i, &acc, 4); memcpy((uint8_t *)a + 16 * i + 4, &rs, 4);
        memcpy((uint8_t *)a + 16 * i + 8, &ws, 4); memcpy((uint8_t *)a + 16 * i + 12, &b, 4);
    }
    e = htp_probe(6, a, 16 * R, o, 16 * R, st, 1);
    long by = 0, bz = 0, bq = 0, bh = 0;
    for (int i = 0; i < R; i++) {
        int32_t acc; float rs, ws, b, gy, gz, gq; uint16_t gh;
        memcpy(&acc, (uint8_t *)a + 16 * i, 4); memcpy(&rs, (uint8_t *)a + 16 * i + 4, 4);
        memcpy(&ws, (uint8_t *)a + 16 * i + 8, 4); memcpy(&b, (uint8_t *)a + 16 * i + 12, 4);
        memcpy(&gy, (uint8_t *)o + 16 * i, 4); memcpy(&gz, (uint8_t *)o + 16 * i + 4, 4);
        memcpy(&gq, (uint8_t *)o + 16 * i + 8, 4); memcpy(&gh, (uint8_t *)o + 16 * i + 12, 2);
        const double s = (double)rs * (double)ws;
        float y = (float)((double)acc * s), z = y + b, q = rs / ws;
        by += fb(gy) != fb(y); bz += fb(gz) != fb(z); bq += fb(gq) != fb(q); bh += gh != hb((_Float16)z);
    }
    printf("PROBE 6 rc=%d scalar mismatches: dequant %ld, +bias %ld, div %ld, f16 %ld of %d\n", e, by, bz, bq, bh, R);
    /* 10: integer-emulated exact dequant and f16 conversions vs double / _Float16 on the DSP; include near-tie cases */
    {
        int64_t s10[6] = {0};
        for (int i = 0; i < R; i++) {
            int32_t acc = (int32_t)rnd() >> (rnd() % 30);
            float rs = rf(), ws = (i % 5 == 0) ? 1.0f / (float)(1 + rnd() % 255) : rf();
            if (i % 7 == 0) { uint32_t u = 0x3f800000u | (rnd() & 0x7fffff); memcpy(&rs, &u, 4); acc = 1 << (rnd() % 31); }
            if (i % 11 == 0) acc = -acc;
            if (i % 13 == 0) acc = 0;
            uint32_t hh = rnd() & 0xffff;
            memcpy((uint8_t *)a + 16 * i, &acc, 4); memcpy((uint8_t *)a + 16 * i + 4, &rs, 4);
            memcpy((uint8_t *)a + 16 * i + 8, &ws, 4); memcpy((uint8_t *)a + 16 * i + 12, &hh, 4);
        }
        e = htp_probe(10, a, 16 * R, o, 16, s10, 6);
        printf("PROBE 10 rc=%d mismatches: dq_exact %lld f2h %lld h2f %lld of %d; cycles-ish (qtimer ticks) exact %lld double %lld\n",
               e, (long long)s10[1], (long long)s10[2], (long long)s10[3], R, (long long)s10[4], (long long)s10[5]);
    }
    {
        int64_t s12[6];
        e = htp_probe(12, a, 4, o, 4, s12, 6);
        printf("PROBE 12 rc=%d cycles each (1.4976 GHz): VTCM byte load %.1f, HVX store->scalar load %.1f, heap load %.1f, double dq %.1f, VTCM byte store %.1f\n",
               e, s12[1] * 78.0 / 1024, s12[2] * 78.0 / 256, s12[3] * 78.0 / 1024, s12[4] * 78.0 / 256, s12[5] * 78.0 / 1024);
    }
    {
        int64_t s13[6];
        uint8_t junk[128];
        e = htp_probe(13, a, 4, junk, 128, s13, 6);
        printf("PROBE 13 rc=%d cycles per instruction (1 thread, 8 chains, 1.4976 GHz): vmpyacc sf_hf %.2f, vmpy sf %.2f, vadd sf %.2f, vadd w %.2f, vrmpy %.2f\n",
               e, s13[1] * 78.0 / 32768, s13[2] * 78.0 / 32768, s13[3] * 78.0 / 32768, s13[4] * 78.0 / 32768, s13[5] * 78.0 / 32768);
    }
    /* 7: DMA round trip */
    for (int i = 0; i < N; i++) ai[i] = (int32_t)rnd();
    memset(o, 0, 4 * N);
    e = htp_probe(7, a, 4 * N, o, 4 * N, st, 1);
    printf("PROBE 7 rc=%d DMA round trip %s (%.1f us)\n", e, memcmp(a, o, 4 * N) ? "MISMATCH" : "ok", st[0] / 19.2);
    /* 8: vpack */
    for (int i = 0; i < 128; i++) ai[i] = i - 64 + (i % 7 == 0 ? 1000 : 0);
    e = htp_probe(8, a, 512, o, 640, st, 1);
    const int16_t *o16 = (const int16_t *)o;
    const int8_t *o8 = (const int8_t *)o + 256;
    printf("PROBE 8 rc=%d vpack_h(v1,v0)[0..5]:", e);
    for (int i = 0; i < 6; i++) printf(" %d", o16[i]);
    printf(" [32..35]:");
    for (int i = 32; i < 36; i++) printf(" %d", o16[i]);
    printf(" | vpack_b[0..7]:");
    for (int i = 0; i < 8; i++) printf(" %d", o8[i]);
    printf(" [32..35]:");
    for (int i = 32; i < 36; i++) printf(" %d", o8[i]);
    printf(" [64..67]:");
    for (int i = 64; i < 68; i++) printf(" %d", o8[i]);
    printf("\n");
    free(a);
    free(o);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "eprobe")) { extern int htp_hexp_probe(int, char **); htp_init(1); return htp_hexp_probe(argc, argv); }   /* r4-clip */
    if (argc < 5 && !(argc >= 2 && (!strcmp(argv[1], "probe") || !strcmp(argv[1], "vprobe") || !strcmp(argv[1], "hprobe") || !strcmp(argv[1], "dprobe") || !strcmp(argv[1], "hprobe2") || !strcmp(argv[1], "fprobe") || !strcmp(argv[1], "dmaprobe") || !strcmp(argv[1], "q8probe") || !strcmp(argv[1], "q8bw") || !strcmp(argv[1], "lprobe")))) {
        fprintf(stderr, "usage: htp run|feed|ddpm|chunk PLAN WBLOB CBLOB ... | htp probe (see htp_main.c)\n");
        return 2;
    }
    htp_prof = argflag(argc, argv, "--prof") || (getenv("HTP_PROF") && atoi(getenv("HTP_PROF")));
    htp_verbose = getenv("HTP_VERBOSE") && atoi(getenv("HTP_VERBOSE"));
    htp_init(atoi(argval(argc, argv, "--power", "1")) | (argflag(argc, argv, "--share") ? 0x100 : 0) |
             (htp_spin_wanted() ? 0x200 : 0) | (htp_wake_opt("HTP_FASTTS") ? 0x400 : 0) | (htp_f16_opt("HTP_WPF") ? 0x800 : 0) |
             (htp_f16_opt("HTP_EXECSPIN") ? 0x1000 : 0) | (htp_wake_opt("HTP_MBOX") ? 0x2000 : 0) |
             0);   /* executor polling (bit 14): default in htp_init (Q351), HTP_XSPIN=0 opts out */
    if (!strcmp(argv[1], "probe")) return cmd_probe(argc, argv);
    if (!strcmp(argv[1], "vprobe")) return cmd_vprobe();
    if (!strcmp(argv[1], "hprobe")) return cmd_hprobe();
    if (!strcmp(argv[1], "fprobe")) return cmd_fprobe();
    if (!strcmp(argv[1], "dmaprobe")) return cmd_dmaprobe();
    if (!strcmp(argv[1], "lprobe")) return cmd_lprobe();
    if (!strcmp(argv[1], "q8probe")) return htp_q8_probe(argc, argv);
    if (!strcmp(argv[1], "q8bw")) return htp_q8_bw(argc, argv);
    if (!strcmp(argv[1], "dprobe")) return cmd_dprobe();
    if (!strcmp(argv[1], "hprobe2")) return cmd_hprobe2();
    if (!strcmp(argv[1], "lintest")) return cmd_lintest(argc, argv);
    if (!strcmp(argv[1], "cutmap")) { extern int htp_cmd_cutmap(int, char **); return htp_cmd_cutmap(argc, argv); }   /* src/htp_cut.c */
    if (!strcmp(argv[1], "multi")) { extern int htp_cmd_multi(int, char **); return htp_cmd_multi(argc, argv); }   /* vq-fd-kernels: src/htp_multi.c */
    if (!strcmp(argv[1], "run")) return cmd_run(argc, argv);
    if (!strcmp(argv[1], "feed")) return cmd_feed(argc, argv);
    if (!strcmp(argv[1], "ddpm")) return cmd_ddpm(argc, argv);
    if (!strcmp(argv[1], "chunk")) return cmd_chunk(argc, argv);
    if (!strcmp(argv[1], "llm")) { extern int htp_cmd_llm(int, char **); return htp_cmd_llm(argc, argv); }   /* vq-lang: src/htp_llm.c */
    fprintf(stderr, "htp: unknown command %s\n", argv[1]);
    return 2;
}
