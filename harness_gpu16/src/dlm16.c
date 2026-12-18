/* dlm16: the DiffuseLoco student on the Adreno 623 as one persistent fp16 OpenCL launch per eps step / per action.
 *   dlm16 W.w eval RECS.bin OUT.bin            per-step eps for records x [192] | temb [256] | cond [360] (fp32)
 *   dlm16 W.w ddpm WIN.bin SCHED.bin TEMB.bin OUT.bin [--nwin N] [--iters I] [--per-step 1]
 *                                              5-step actions (glue in the kernel, one launch per action)
 *   dlm16 W.w lat RECS.bin [--iters I]         step latency: wall (write in, launch, read eps) and kernel event time
 *   dlm16 W.w prof RECS.bin                    per-phase kernel time (dlm_step returns after phase k)
 * Env: G16_OPTS (extra build options, e.g. -DHM=8), G16_PERF (cl_qcom_perf_hint: high / normal / low; unset = driver default).
 * Output lines: DLM16 ... (key=value). Library interface for the XPU-RT walker: dlm16.h. */
#include "dlm16.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *rd(const char *fn, long *n)
{
    FILE *f = fopen(fn, "rb");
    if (!f) { perror(fn); exit(2); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    void *p = malloc(*n + 16);
    if (fread(p, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", fn); exit(2); }
    fclose(f);
    return p;
}
static const char *argv_get(int argc, char **argv, const char *k, const char *d)
{
    for (int i = 0; i < argc - 1; i++) if (!strcmp(argv[i], k)) return argv[i + 1];
    return d;
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static void stats(const char *tag, double *v, int n)
{
    if (n <= 0) return;
    qsort(v, n, sizeof(double), cmpd);
    double s = 0; for (int i = 0; i < n; i++) s += v[i];
    printf("DLM16 %s n=%d med=%.3f p10=%.3f p90=%.3f p99=%.3f mean=%.3f min=%.3f (ms)\n", tag, n, v[n / 2], v[n / 10],
           v[n * 9 / 10], v[(int)(n * 0.99)], s / n, v[0]);
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: dlm16 W.w eval|ddpm|lat ...\n"); return 2; }
    dlm16_ctx *C = dlm16_open(argv[1], getenv("G16_OPTS"));
    if (!C) return 1;
    const char *mode = argv[2];
    const int iters = atoi(argv_get(argc, argv, "--iters", "1"));
    if (!strcmp(mode, "prof")) {          /* per-phase kernel time: return after phase k, k = 1 .. 71 */
        long nb; float *rec = rd(argv[3], &nb);
        float eps[192]; double t[16], prev = 0;
        for (int k = 1; k <= 72; k++) {
            dlm16_set_stop(C, k == 72 ? 0 : k);
            for (int i = 0; i < 13; i++) { dlm16_step(C, rec, rec + 192, rec + 448, eps); if (i >= 3) t[i - 3] = dlm16_last_kernel_ms(C); }
            qsort(t, 10, sizeof(double), cmpd);
            printf("DLM16PROF phase=%d cum_ms=%.4f delta_ms=%.4f\n", k, t[5], t[5] - prev);
            prev = t[5];
        }
        int to, ms; dlm16_spin_stats(C, &to, &ms);
        printf("DLM16 fallbacks=%d persistent_ok=%d\n", to, ms);
        dlm16_close(C);
        return 0;
    }
    if (!strcmp(mode, "eval") || !strcmp(mode, "lat")) {
        long nb; float *rec = rd(argv[3], &nb);
        int nr = (int)(nb / (808 * 4));
        float eps[192];
        if (!strcmp(mode, "eval")) {
            { int to, ms; dlm16_spin_stats(C, &to, &ms); printf("DLM16 after_open fallbacks=%d persistent_ok=%d\n", to, ms); fflush(stdout); }
            float *out = malloc((size_t)nr * 192 * 4);
            for (int r = 0; r < nr; r++) { dlm16_step(C, rec + r * 808, rec + r * 808 + 192, rec + r * 808 + 448, out + r * 192); }
            /* determinism: record 0 again, byte compare */
            dlm16_step(C, rec, rec + 192, rec + 448, eps);
            int to, ms; dlm16_spin_stats(C, &to, &ms);
            printf("DLM16 eval records=%d repeat_identical=%d gen=%d fallbacks=%d persistent_ok=%d\n", nr, !memcmp(eps, out, 768), dlm16_gen(C), to, ms);
            FILE *f = fopen(argv[4], "wb"); fwrite(out, 4, (size_t)nr * 192, f); fclose(f);
        } else {
            double *t = malloc(sizeof(double) * (iters + 1)), *k = malloc(sizeof(double) * (iters + 1));
            for (int i = 0; i < 5; i++) dlm16_step(C, rec, rec + 192, rec + 448, eps);
            for (int i = 0; i < iters; i++) {
                double a = dlm16_now_ms();
                dlm16_step(C, rec + (i % nr) * 808, rec + (i % nr) * 808 + 192, rec + (i % nr) * 808 + 448, eps);
                t[i] = dlm16_now_ms() - a; k[i] = dlm16_last_kernel_ms(C);
            }
            stats("step_wall", t, iters); stats("step_kernel", k, iters);
            { double *q = malloc(sizeof(double) * iters), *s = malloc(sizeof(double) * iters), *r = malloc(sizeof(double) * iters);
              for (int i = 0; i < iters; i++) { dlm16_step(C, rec, rec + 192, rec + 448, eps); dlm16_last_event_ms(C, &q[i], &s[i], &r[i]); }
              stats("ev_queued_to_submit", q, iters); stats("ev_submit_to_start", s, iters); stats("ev_run", r, iters);
              for (int v = 0; v < 3; v++) { for (int i = 0; i < iters; i++) t[i] = dlm16_step_variant(C, v);
                  char nm[64]; sprintf(nm, "variant%d_wall_noinput", v); stats(nm, t, iters); } }
            /* back-to-back launches, no host sync in between (launch-rate bound) */
            double a = dlm16_now_ms();
            for (int i = 0; i < iters; i++) dlm16_step_enqueue(C, rec, rec + 192, rec + 448);
            dlm16_finish(C);
            printf("DLM16 step_backtoback n=%d per_step=%.3f ms\n", iters, (dlm16_now_ms() - a) / iters);
            int to, ms; dlm16_spin_stats(C, &to, &ms);
            printf("DLM16 fallbacks=%d persistent_ok=%d\n", to, ms);
        }
    } else if (!strcmp(mode, "ddpm")) {
        long nw_b, sb, tb;
        float *win = rd(argv[3], &nw_b);
        double *sch = rd(argv[4], &sb);
        float *temb = rd(argv[5], &tb);
        int steps = (int)(sb / 48), nt = (int)(tb / 1024);
        size_t rec = (size_t)(360 + 192 + steps * 192);
        int nw = (int)(nw_b / (rec * 4)), nwmax = atoi(argv_get(argc, argv, "--nwin", "1000000"));
        if (nw > nwmax) nw = nwmax;
        dlm16_set_sched(C, sch, steps, temb, nt);
        float *out = malloc((size_t)nw * 192 * 4);
        double *t = malloc(sizeof(double) * ((size_t)nw * iters + 1)), *k = malloc(sizeof(double) * ((size_t)nw * iters + 1));
        int nt_ = 0;
        for (int i = 0; i < 3; i++) dlm16_action(C, win, out);
        const int per_step = atoi(argv_get(argc, argv, "--per-step", "0"));   /* 1: one launch per step (range gate) */
        for (int w = 0; w < nw; w++)
            for (int i = 0; i < iters; i++) {
                double a = dlm16_now_ms();
                if (per_step) {
                    dlm16_action_begin(C, win + w * rec);
                    for (int s = 0; s < steps; s++) dlm16_action_run(C, s, s + 1, out + (size_t)w * 192);
                } else dlm16_action(C, win + w * rec, out + (size_t)w * 192);
                t[nt_] = dlm16_now_ms() - a; k[nt_++] = dlm16_last_kernel_ms(C);
            }
        { int to, ms; dlm16_spin_stats(C, &to, &ms);
          printf("DLM16 ddpm windows=%d steps=%d per_step=%d fallbacks=%d persistent_ok=%d max_spins=%d\n", nw, steps, per_step, to, ms, dlm16_max_spins(C)); }
        stats("action_wall", t, nt_); stats("action_kernel", k, nt_);
        if (argc > 6 && argv[6][0] != '-') { FILE *f = fopen(argv[6], "wb"); fwrite(out, 4, (size_t)nw * 192, f); fclose(f); }
    } else { fprintf(stderr, "dlm16: unknown mode %s\n", mode); return 2; }
    dlm16_close(C);
    return 0;
}
