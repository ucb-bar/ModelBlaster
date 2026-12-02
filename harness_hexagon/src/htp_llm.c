/* vq-lang: decoder-only LLM driver for the htp kind (models/qwen_parser.py: G group plans of N layers with an external
 * KV cache + a head plan), the host side of the language-event intent parser:
 *   htp llm DIR --groups G --prompts PROMPTS.bin --emb EMB16.bin --stop STOP.bin [--maxnew 20 --iters 1 --warm 0
 *               --out GEN.bin --nutt K]
 * DIR/g<i>.{plan,wblob,cblob} (block graphs: x [1,T,d], kv [2N,S,kvd], cos, sin [T,1,D/2], bias [T,S+T] ->
 * x' [1,T,d], kv_new [2N,T,kvd]) and DIR/head.{plan,wblob,cblob} (x [1,1,d] -> logits [1,V]).
 * PROMPTS.bin int32: P, P prefix ids, then per utterance n, n ids. EMB16.bin: binary16 [V, d]. STOP.bin: uint8 [V]
 * (1 = stop after this token: EOS or a token whose text holds a newline).
 * The prefix is prefilled once (T-row chunks); its cache rows stay in the group arenas' kv inputs and every utterance
 * starts again at position P (rows >= P are masked by the bias until rewritten). Greedy decode, one T-row call per
 * token (1 real row). GEN.bin int32 per utterance: count, then maxnew ids (padded with -1).
 * RESULT llm: prefix_ms, per utterance prefill / decode step / parse (tokens in -> stop token) medians. */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"

static const char *av(int argc, char **argv, const char *k, const char *def)
{
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], k)) return argv[i + 1];
    return def;
}
static void *slurp(const char *path, long *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "htp llm: cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)n + 64);
    if (n && fread(p, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "htp llm: short read %s\n", path); exit(2); }
    fclose(f);
    *size = n;
    return p;
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double qd(double *v, int n, double q)
{
    if (n <= 0) return 0;
    double *c = malloc(sizeof(double) * n);
    memcpy(c, v, sizeof(double) * n);
    qsort(c, n, sizeof(double), cmpd);
    double m = c[(int)(q * (n - 1) + 0.5)];
    free(c);
    return m;
}

typedef struct {
    htp_graph *G[16], *H;
    int ng, T, S, N, d, kvd, half, V;
    float *x, *cos, *sin, *bias;    /* host staging [T,d], [T,half] x2, [T,S+T] */
    float *logits;                  /* [V] when the head has several outputs */
    const uint16_t *emb;
    double t_grp[16], t_head;
    int ncalls;
} llm_t;

static float h2f(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float)v; }
static float *tin(htp_graph *G, int i) { return (float *)G->g.t[G->g.inputs[i]].data; }
static float *tout(htp_graph *G, int i) { return (float *)G->g.t[G->g.outputs[i]].data; }

static void run_all(htp_graph *G)
{
    static int dbg = -1;
    if (dbg < 0) dbg = getenv("HTP_LLM_DBG") ? atoi(getenv("HTP_LLM_DBG")) : 0;
    if (dbg > 0) { fprintf(stderr, "LLM_RUN %s\n", G->tag); dbg--; }
    htp_enqueue_ops(G, 0, G->g.n_ops);
    htp_finish();
}

/* one call: n (1..T) tokens at position pos -> logits of the last one (in the head's output) */
static const float *llm_step(llm_t *L, const int *ids, int n, int pos)
{
    const int T = L->T, S = L->S, d = L->d, half = L->half;
    /* inputs shared by every group: x (embedding rows; pad rows repeat the last token), tables, bias */
    float *x = tin(L->G[0], 0);
    for (int r = 0; r < T; r++) {
        const uint16_t *e = L->emb + (size_t)ids[r < n ? r : n - 1] * d;
        for (int c = 0; c < d; c++) x[(size_t)r * d + c] = h2f(e[c]);
    }
    for (int r = 0; r < T; r++)
        for (int i = 0; i < half; i++) {
            float inv = 1.0f / powf(1.0e6f, (float)(2 * i) / (float)(2 * half));
            float a = (float)(pos + r) * inv;
            L->cos[r * half + i] = cosf(a);
            L->sin[r * half + i] = sinf(a);
        }
    for (int r = 0; r < T; r++) {
        float *b = L->bias + (size_t)r * (S + T);
        for (int j = 0; j < S; j++) b[j] = j < pos ? 0.0f : -INFINITY;
        for (int j = 0; j < T; j++) b[S + j] = j <= r ? 0.0f : -INFINITY;
    }
    for (int g = 0; g < L->ng; g++) {
        htp_graph *G = L->G[g];
        double t0 = htp_now_ms();
        if (g) memcpy(tin(G, 0), tout(L->G[g - 1], 0), (size_t)T * d * 4);
        memcpy(tin(G, 2), L->cos, (size_t)T * half * 4);
        memcpy(tin(G, 3), L->sin, (size_t)T * half * 4);
        memcpy(tin(G, 4), L->bias, (size_t)T * (S + T) * 4);
        htp_attn_masks_refresh(G);                     /* the fused attentions' mask tiles from the new bias */
        run_all(G);
        /* the n real rows' K / V into the cache input at pos */
        float *kv = tin(G, 1);
        const float *kn = tout(G, 1);
        for (int l = 0; l < 2 * L->N; l++)
            memcpy(kv + ((size_t)l * S + pos) * L->kvd, kn + (size_t)l * T * L->kvd, (size_t)n * L->kvd * 4);
        L->t_grp[g] += htp_now_ms() - t0;
    }
    double t0 = htp_now_ms();
    memcpy(tin(L->H, 0), tout(L->G[L->ng - 1], 0) + (size_t)(n - 1) * d, (size_t)d * 4);
    run_all(L->H);
    {   /* HTP_LLM_DUMP=FILE: the first call's g0 input x, every group's x' and the logits (fp32), for host comparison */
        static int dumped = 0;
        const char *dp = getenv("HTP_LLM_DUMP");
        if (dp && !dumped) {
            dumped = 1;
            FILE *f = fopen(dp, "wb");
            fwrite(tin(L->G[0], 0), 4, (size_t)T * d, f);
            for (int g = 0; g < L->ng; g++) fwrite(tout(L->G[g], 0), 4, (size_t)T * d, f);
            for (int i = 0; i < L->H->g.n_out; i++) fwrite(tout(L->H, i), 1, htp_tbytes(L->H, L->H->g.outputs[i]), f);
            fclose(f);
        }
    }
    L->t_head += htp_now_ms() - t0;
    L->ncalls++;
    if (L->H->g.n_out == 1) return tout(L->H, 0);
    size_t o = 0;                                       /* head as column blocks: logits = the outputs in order */
    for (int i = 0; i < L->H->g.n_out; i++) {
        const size_t nb = htp_tbytes(L->H, L->H->g.outputs[i]);
        memcpy((uint8_t *)L->logits + o, tout(L->H, i), nb);
        o += nb;
    }
    return L->logits;
}

static int argmax(const float *v, int n)
{
    int b = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[b]) b = i;
    return b;
}

int htp_cmd_llm(int argc, char **argv)
{
    const char *dir = argv[2];
    llm_t L;
    memset(&L, 0, sizeof(L));
    L.ng = atoi(av(argc, argv, "--groups", "4"));
    char a[512], b[512], c[512], t[32];
    double tl0 = htp_now_ms();
    const int headfirst = getenv("HTP_LLM_HEADFIRST") && atoi(getenv("HTP_LLM_HEADFIRST"));
    if (headfirst) {
        snprintf(a, sizeof a, "%s/head.plan", dir); snprintf(b, sizeof b, "%s/head.wblob", dir); snprintf(c, sizeof c, "%s/head.cblob", dir);
        L.H = htp_load(a, b, c, "head");
        htp_prepare(L.H);
    }
    for (int g = 0; g < L.ng; g++) {
        snprintf(a, sizeof a, "%s/g%d.plan", dir, g); snprintf(b, sizeof b, "%s/g%d.wblob", dir, g);
        snprintf(c, sizeof c, "%s/g%d.cblob", dir, g); snprintf(t, sizeof t, "g%d", g);
        L.G[g] = htp_load(a, b, c, t);
        htp_prepare(L.G[g]);
    }
    if (!headfirst) {
        snprintf(a, sizeof a, "%s/head.plan", dir); snprintf(b, sizeof b, "%s/head.wblob", dir); snprintf(c, sizeof c, "%s/head.cblob", dir);
        L.H = htp_load(a, b, c, "head");
        htp_prepare(L.H);
    }
    printf("LLM_LOAD ms=%.0f\n", htp_now_ms() - tl0);
    htp_graph *G0 = L.G[0];
    L.d = (int)(htp_tbytes(G0, G0->g.inputs[0]) / 4);
    L.half = (int)(htp_tbytes(G0, G0->g.inputs[2]) / 4);
    L.V = 0;
    for (int i = 0; i < L.H->g.n_out; i++) L.V += (int)(htp_tbytes(L.H, L.H->g.outputs[i]) / 4);
    L.logits = malloc((size_t)L.V * 4);
    L.kvd = (int)(htp_tbytes(G0, G0->g.outputs[1]) / 4);         /* 2N * T * kvd */
    {   /* T from x' = T*d and cos = T*half: T = |cos| / half, half = D/2 with D = 128 for Qwen */
        int D = atoi(av(argc, argv, "--head-dim", "128"));
        L.T = L.half / (D / 2); L.half = D / 2;
        L.d /= L.T;
        int kvh = atoi(av(argc, argv, "--kv-heads", "2"));
        L.kvd = kvh * D;
        L.N = (int)(htp_tbytes(G0, G0->g.outputs[1]) / 4 / ((size_t)L.T * L.kvd) / 2);
        L.S = (int)(htp_tbytes(G0, G0->g.inputs[4]) / 4 / L.T) - L.T;
        size_t kvb = htp_tbytes(G0, G0->g.inputs[1]);
        if (kvb != (size_t)2 * L.N * L.S * L.kvd * 4) { fprintf(stderr, "htp llm: kv input %zu bytes != 2N*S*kvd*4\n", kvb); return 2; }
    }
    printf("LLM_SHAPE groups=%d T=%d S=%d N=%d d=%d kvd=%d V=%d\n", L.ng, L.T, L.S, L.N, L.d, L.kvd, L.V);
    long nb;
    int *pr = slurp(av(argc, argv, "--prompts", NULL), &nb);
    long ne;
    L.emb = slurp(av(argc, argv, "--emb", NULL), &ne);
    if (ne != (long)L.V * L.d * 2) { fprintf(stderr, "htp llm: emb %ld bytes, want %ld\n", ne, (long)L.V * L.d * 2); return 2; }
    long ns;
    uint8_t *stop = slurp(av(argc, argv, "--stop", NULL), &ns);
    if (ns != L.V) { fprintf(stderr, "htp llm: stop table %ld != V\n", ns); return 2; }
    const int maxnew = atoi(av(argc, argv, "--maxnew", "20")), iters = atoi(av(argc, argv, "--iters", "1")),
              warm = atoi(av(argc, argv, "--warm", "0")), nutt_max = atoi(av(argc, argv, "--nutt", "1000000"));
    L.x = malloc((size_t)L.T * L.d * 4); L.cos = malloc((size_t)L.T * L.half * 4); L.sin = malloc((size_t)L.T * L.half * 4);
    L.bias = malloc((size_t)L.T * (L.S + L.T) * 4);
    const int P = pr[0];
    const int *pids = pr + 1;
    int nutt = 0;
    const int *u = pids + P;
    const int *uend = (const int *)((const char *)pr + nb);
    const int *ustart[4096];
    while (u < uend && nutt < 4096 && nutt < nutt_max) { ustart[nutt++] = u; u += 1 + u[0]; }
    for (int g = 0; g < L.ng; g++) memset(tin(L.G[g], 1), 0, htp_tbytes(L.G[g], L.G[g]->g.inputs[1]));
    /* prefix prefill (timed once, then repeated for the warm-cache number) */
    double tp[4];
    for (int rep = 0; rep < 2; rep++) {
        double t0 = htp_now_ms();
        for (int i = 0; i < P; i += L.T) llm_step(&L, pids + i, P - i < L.T ? P - i : L.T, i);
        tp[rep] = htp_now_ms() - t0;
    }
    printf("LLM_PREFIX P=%d calls=%d cold_ms=%.1f warm_ms=%.1f\n", P, (P + L.T - 1) / L.T, tp[0], tp[1]);
    int *gen = malloc(sizeof(int) * (size_t)nutt * (maxnew + 1));
    const int nrec = nutt * (iters + warm);
    double *tpre = calloc(nrec + 1, 8), *tdec = calloc((size_t)nrec * maxnew + 1, 8), *tparse = calloc(nrec + 1, 8);
    int npre = 0, ndec = 0, ntok_sum = 0;
    for (int g = 0; g < 16; g++) L.t_grp[g] = 0;
    L.t_head = 0; L.ncalls = 0;
    for (int it = -warm; it < iters; it++) {
        for (int k = 0; k < nutt; k++) {
            const int n = ustart[k][0];
            const int *ids = ustart[k] + 1;
            int *o = gen + (size_t)k * (maxnew + 1);
            for (int j = 0; j <= maxnew; j++) o[j] = -1;
            double t0 = htp_now_ms();
            int pos = P;
            const float *lg = NULL;
            for (int i = 0; i < n; i += L.T) { int m = n - i < L.T ? n - i : L.T; lg = llm_step(&L, ids + i, m, pos); pos += m; }
            double t1 = htp_now_ms();
            if (it >= 0) tpre[npre++] = t1 - t0;
            int cnt = 0;
            for (;;) {
                int tok = argmax(lg, L.V);
                o[1 + cnt++] = tok;
                if (stop[tok] || cnt == maxnew) break;
                double s0 = htp_now_ms();
                lg = llm_step(&L, &tok, 1, pos++);
                if (it >= 0) tdec[ndec++] = htp_now_ms() - s0;
            }
            o[0] = cnt;
            if (it >= 0) { tparse[k + (size_t)it * nutt] = htp_now_ms() - t0; ntok_sum += cnt; }
        }
    }
    printf("LLM_CALLS calls=%d", L.ncalls);
    for (int g = 0; g < L.ng; g++) printf(" g%d_ms=%.3f", g, L.t_grp[g] / L.ncalls);
    printf(" head_ms=%.3f\n", L.t_head / L.ncalls);
    const int np = nutt * iters;
    printf("RESULT llm utts=%d iters=%d prefill_ms=%.2f prefill_p90=%.2f decode_step_ms=%.2f decode_p90=%.2f parse_ms=%.1f parse_p90=%.1f parse_max=%.1f mean_out_tokens=%.2f cpu_ops=%d\n",
           nutt, iters, qd(tpre, npre, 0.5), qd(tpre, npre, 0.9), qd(tdec, ndec, 0.5), qd(tdec, ndec, 0.9), qd(tparse, np, 0.5),
           qd(tparse, np, 0.9), qd(tparse, np, 1.0), (double)ntok_sum / (np ? np : 1), L.H->nfallback + L.G[0]->nfallback);
    const char *op = av(argc, argv, "--out", NULL);
    if (op) {
        FILE *f = fopen(op, "wb");
        fwrite(gen, sizeof(int), (size_t)nutt * (maxnew + 1), f);
        fclose(f);
        /* per-utterance parse times of the last iteration, for the record */
        char tp2[600]; snprintf(tp2, sizeof tp2, "%s.ms", op);
        f = fopen(tp2, "w");
        for (int k = 0; k < nutt; k++) fprintf(f, "%d %.3f\n", k, tparse[k + (size_t)(iters - 1) * nutt]);
        fclose(f);
    }
    return 0;
}
