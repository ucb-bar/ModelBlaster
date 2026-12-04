/* htp runtime: FastRPC session, rpcmem arenas, plan loader, dspqueue dispatch, CPU fallback. See htp.h. */
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>

#include "htp.h"
#include "htp_q8.h"
#include "htp_fd.h"
#include "remote.h"
#include "rpcmem.h"
#include "dspqueue.h"
#include "mbhtp.h"

int htp_prof, htp_verbose, htp_power_mode;
double htp_last_range_us;              /* DSP time of the last completed range (qtimer) */
uint64_t htp_last_stamps[5];           /* last range: host send, -, DSP start, DSP end, host receive (19.2 MHz counter) */
static remote_handle64 H;
static dspqueue_t Q;
static int g_nslot;
static int g_inflight;                  /* messages without a response */
static uint32_t g_seq;
static htp_graph *g_last;               /* graph of the in-flight messages */
static volatile uint8_t *g_mbx;         /* opt-in shared-memory mailbox (HTP_MBOX, fp16 HMX variant), NULL: dspqueue only */

const char *k3_kind_names[K_NKINDS] = {
    "view", "strided_copy", "catn", "ewise1", "ewise2", "mul_scalar", "add", "softmax", "layer_norm",
    "rms_norm", "rope_half", "silu_mul", "gelu_exact", "linear", "bmm_strided", "conv2d", "index_select",
    "quantize_rows_s8", "linear_dq_s8", "linear3_dq_s8", "linear_dq_add_s8", "gelu", "ewise_scalar",
    "silu", "relu", "matmul", "layer_norm_noaffine", "attention", "softmax_dim", "mean_dim", "sum_dim",
    "softplus", "tanh", "mul", "sdpa", "conv_transpose2d", "sigmoid", "im2col",
    "cast", "maxpool2d", "upsample_nearest", "gather", "conv2d_grouped", "cumsum", "strided_scatter", "reduce",
    "topk", "row_gather", "msda", "wattn"};

/* kind names including the opt-in kinds outside the K3 enum (htp_q8.h) */
const char *htp_kind_name(int kind)
{
    if (kind >= 0 && kind < K_NKINDS) return k3_kind_names[kind];
    return kind == K_Q8 ? "q8" : kind == K_FD ? "fd_dw" : "?";
}
/* CPU reference of one op (the q8 kinds have their own reference in htp_q8.c) */
void htp_ref_run(htp_graph *G, int i)
{
    if (G->g.ops[i].kind == K_Q8) htp_q8_ref(G, i);
    else if (G->g.ops[i].kind == K_FD) htp_fd_ref(G, i);              /* FastDepth NHWC variant (htp_fd.c) */
    else k3_ref_run(&G->g, &G->g.ops[i]);
}

double htp_now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

#define DIE(...) do { fprintf(stderr, "htp: " __VA_ARGS__); fprintf(stderr, "\n"); exit(4); } while (0)

/* vq-unittrace: opt-in HMX / HVX unit trace (dsp/mbhtp_ut.h). HTP_UNITTRACE=1 and a skel built with
 * MBHTP_DSP_CFLAGS=-DMBH_UNITTRACE: HTP_UNITTRACE_MB (256) MB of rpcmem mapped in DSP slot 14 receive per-thread events
 * (pcycle stamps) and range records; at exit (atexit, or htp_shutdown) the DSP flushes and the buffer is written to
 * HTP_UNITTRACE_OUT.bin (default "unittrace": 4096-byte header | ranges | executor events | worker 1..3 events) with a
 * JSON sidecar (.json: host clock pair, core clock, graphs with their slot and per-op kinds). Without HTP_UNITTRACE
 * nothing here runs. tools/unittrace.py turns the dump into QNN-optrace-style traces (Kris's hmx_hvx.py format). */
#define UT_SLOT 14
typedef struct {
    uint32_t magic, version, nthr, ev_size, rng_size, cap_rng, n_rng, drop_rng;
    uint32_t cap_ev[4], n_ev[4], drop_ev[4];
    uint64_t ev_off[4], rng_off;
    uint64_t qt_on, pc_on, qt_off, pc_off;
} ut_hdr;
static uint8_t *g_ut_buf;
static size_t g_ut_size;
static int g_ut_done;
static htp_graph *g_ut_g[64];
static int g_ut_ng;
static long long g_ut_clk;
static void htp_ut_dump(void)
{
    if (!g_ut_buf || g_ut_done || !H) return;
    g_ut_done = 1;
    htp_finish();
    int64 st[6] = {0};
    int z = 0;
    const int r = mbhtp_test(H, 51, (const unsigned char *)&z, 4, (unsigned char *)&z, 4, st, 6);
    uint64_t c0, c1;
    struct timespec ts;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(c0));
    clock_gettime(CLOCK_MONOTONIC, &ts);
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(c1));
    const char *o = getenv("HTP_UNITTRACE_OUT") ? getenv("HTP_UNITTRACE_OUT") : "unittrace";
    char path[512];
    const ut_hdr *h = (const ut_hdr *)g_ut_buf;
    snprintf(path, sizeof path, "%s.bin", o);
    FILE *f = fopen(path, "wb");
    if (!f || r || h->magic != 0x54554248u) { fprintf(stderr, "htp: HTP_UNITTRACE: flush / write failed (%d)\n", r); if (f) fclose(f); return; }
    fwrite(g_ut_buf, 1, 4096, f);
    fwrite(g_ut_buf + h->rng_off, h->rng_size, h->n_rng, f);
    for (int w = 0; w < 4; w++) fwrite(g_ut_buf + h->ev_off[w], h->ev_size, h->n_ev[w], f);
    fclose(f);
    snprintf(path, sizeof path, "%s.json", o);
    f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "{\"version\": 1, \"host_cntvct\": %llu, \"host_mono_ns\": %lld, \"core_clk_hz\": %lld, \"power_mode\": %d,\n",
            (unsigned long long)((c0 + c1) / 2), (long long)ts.tv_sec * 1000000000ll + ts.tv_nsec, g_ut_clk, htp_power_mode);
    fprintf(f, " \"n_ev\": [%u, %u, %u, %u], \"drop_ev\": [%u, %u, %u, %u], \"n_rng\": %u, \"drop_rng\": %u,\n \"graphs\": [",
            h->n_ev[0], h->n_ev[1], h->n_ev[2], h->n_ev[3], h->drop_ev[0], h->drop_ev[1], h->drop_ev[2], h->drop_ev[3], h->n_rng, h->drop_rng);
    for (int k = 0; k < g_ut_ng; k++) {
        const htp_graph *G = g_ut_g[k];
        fprintf(f, "%s\n  {\"tag\": \"%s\", \"slot\": %d, \"n_ops\": %d, \"ops\": [", k ? "," : "", G->tag, G->slot, G->g.n_ops);
        for (int i = 0; i < G->g.n_ops; i++)
            fprintf(f, "%s[\"%s\", \"%s\", %d, %u]", i ? ", " : "", htp_kind_name(G->g.ops[i].kind), G->oi[i].impl ? G->oi[i].impl : "",
                    G->oi[i].npu, G->tab ? G->tab[i].kind : 0u);
        fprintf(f, "]}");
    }
    fprintf(f, "\n]}\n");
    fclose(f);
    printf("HTP_UNITTRACE dumped %s.bin: events %lld %lld %lld %lld ranges %lld drops %lld\n", o, (long long)st[0], (long long)st[1],
           (long long)st[2], (long long)st[3], (long long)st[4], (long long)st[5]);
    fflush(stdout);
}
static void htp_ut_init(long long clk)
{
    const char *e = getenv("HTP_UNITTRACE");
    if (!e || !atoi(e)) return;
    const size_t mb = getenv("HTP_UNITTRACE_MB") ? (size_t)atoi(getenv("HTP_UNITTRACE_MB")) : 256;
    g_ut_size = mb << 20;
    g_ut_buf = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)g_ut_size);
    if (!g_ut_buf) { fprintf(stderr, "htp: HTP_UNITTRACE: rpcmem_alloc(%zu MB) failed\n", mb); return; }
    memset(g_ut_buf, 0, 4096);
    const int fd = rpcmem_to_fd(g_ut_buf);
    int64 va = 0;
    if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, g_ut_buf, 0, g_ut_size, FASTRPC_MAP_FD) || mbhtp_map(H, UT_SLOT, fd, (unsigned)g_ut_size, &va, 1)) {
        fprintf(stderr, "htp: HTP_UNITTRACE: mapping failed\n");
        g_ut_buf = NULL;
        return;
    }
    int pct = getenv("HTP_UNITTRACE_EXEC") ? atoi(getenv("HTP_UNITTRACE_EXEC")) : 40;
    int64_t s1[1];
    const int r = mbhtp_test(H, 50, (const unsigned char *)&pct, 4, (unsigned char *)&pct, 4, (int64 *)s1, 1);
    if (r) {
        fprintf(stderr, "htp: HTP_UNITTRACE: this DSP skel has no unit trace (MBHTP_DSP_CFLAGS=-DMBH_UNITTRACE), 0x%x\n", r);
        g_ut_buf = NULL;
        return;
    }
    g_ut_clk = clk;
    atexit(htp_ut_dump);
    printf("HTP_UNITTRACE on: %zu MB in DSP slot %d\n", mb, UT_SLOT);
}

/* r5-stu: mailbox-only dispatch (r4-stu HTP_MBONLY) is the default; HTP_MBONLY=0 = doorbell with every message */
static int htp_mbonly(void)
{
    static int v = -1;
    if (v < 0) v = getenv("HTP_MBONLY") ? atoi(getenv("HTP_MBONLY")) != 0 : 1;
    return v;
}
int htp_init(int power_mode)
{
    /* Q351 (Dima 2026-11-29, adopted): DSP executor polling of the dspqueue (init bit 14) is the default of the htp flow;
     * HTP_XSPIN=0 opts out. The matching host side is htp_wait_release (early-wakeup packet before each release). */
    if (!(getenv("HTP_XSPIN") && !atoi(getenv("HTP_XSPIN")))) power_mode |= 0x4000;
    else power_mode &= ~0x4000;
    /* wake scheme (opt-in, htp-qnn252-r3-wake): HTP_WAKE=1 sets init bit 15 (workers spin only within HTP_WAKE_US,
     * default 100, after their last task and after each range start; mode bits 16-27 carry HTP_WAKE_US) and turns the
     * early wakeup of htp_wait_release into a pre-wake packet that also wakes the workers HTP_WAKE_LEAD_US (50) before
     * the release */
    /* Dima 2026-11-30 (Q273 / Q377 decided): the wake scheme is the default of our VENTUNO runtime; HTP_WAKE=0 opts out */
    if (!(getenv("HTP_WAKE") && !atoi(getenv("HTP_WAKE")))) {
        const int us = getenv("HTP_WAKE_US") ? atoi(getenv("HTP_WAKE_US")) : 0;
        power_mode |= 0x8000 | (us > 0 && us < 4096 ? us << 16 : 0);
    }
    /* vq-rt (2026-12-01): VTCM owner tracking across graphs is on (dsp/mbhtp_vown.c); HTP_VOWN=0 sets init bit 28 (off) */
    if (getenv("HTP_VOWN") && !atoi(getenv("HTP_VOWN"))) power_mode |= 0x10000000;
    htp_power_mode = power_mode;
    struct remote_rpc_control_unsigned_module um = {CDSP_DOMAIN_ID, 1};
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um);
    rpcmem_init();
    char uri[256];
    snprintf(uri, sizeof uri, "%s&_dom=cdsp", mbhtp_URI);
    double t0 = htp_now_ms();
    int e = mbhtp_open(uri, &H);
    if (e) DIE("mbhtp_open failed 0x%x", e);
    int64 info[5] = {0};
    const int nw = getenv("HTP_WORKERS") ? atoi(getenv("HTP_WORKERS")) : 4;
    e = mbhtp_init(H, power_mode, nw, info, 5);
    if (e) DIE("mbhtp_init failed 0x%x", e);
    e = dspqueue_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &Q);
    uint64_t qid = 0;
    if (!e) e = dspqueue_export(Q, &qid);
    if (!e) e = mbhtp_dq_start(H, qid);
    if (e) DIE("dspqueue setup failed 0x%x", e);
    /* r4-stu: student fast-path flags (probe 42, hex). r5-stu: the fast paths (HTP_STU=7c) and mailbox-only dispatch
     * (HTP_MBONLY=1) are the defaults (byte-identical; checked on every network, A5); HTP_STU=0 / HTP_MBONLY=0 opt out.
     * Bit 7 (r5-stu, C586) = the executor publishes its mailbox poll deadline: set only when the host reads it
     * (mailbox-only on) or HTP_MBDL=1 forces it */
    {
        uint32_t f = getenv("HTP_STU") ? (uint32_t)strtoul(getenv("HTP_STU"), NULL, 16) : 0x7cu;
        if (htp_mbonly() || (getenv("HTP_MBDL") && atoi(getenv("HTP_MBDL")))) f |= 0x80;
        if (getenv("HTP_MBDIAG") && atoi(getenv("HTP_MBDIAG"))) f |= 0x2000;     /* r6-hang: executor state block (C595) */
        if (getenv("HTP_DQOLD") && atoi(getenv("HTP_DQOLD"))) f |= 0x4000;       /* r6-hang: pre-fix dq_take (C595 A/B only) */
        int64_t s1[1];
        if (f) mbhtp_test(H, 42, (const unsigned char *)&f, 4, (unsigned char *)&f, 4, (int64 *)s1, 1);
    }
    if (getenv("HTP_WPF_CHUNK") || getenv("HTP_WPF_CAP")) {      /* prefetch descriptor chunk / bytes in flight */
        uint32_t c[2] = {getenv("HTP_WPF_CHUNK") ? (uint32_t)atoi(getenv("HTP_WPF_CHUNK")) : 0,
                         getenv("HTP_WPF_CAP") ? (uint32_t)atoi(getenv("HTP_WPF_CAP")) : 0};
        int64_t s1[1];
        mbhtp_test(H, 21, (const unsigned char *)c, 8, (unsigned char *)c, 8, (int64 *)s1, 1);
    }
    if (power_mode & 0x2000) {           /* mailbox: one rpcmem page in slot MBH_MB_SLOT (opt-in) */
        void *mb = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, 65536);
        int64 va = 0;
        if (mb) {
            memset(mb, 0, 65536);
            const int fd = rpcmem_to_fd(mb);
            if (!fastrpc_mmap(CDSP_DOMAIN_ID, fd, mb, 0, 65536, FASTRPC_MAP_FD) && !mbhtp_map(H, MBH_MB_SLOT, fd, 65536, &va, 1)) {
                int on = 1;
                int64_t s1[1];
                if (!mbhtp_test(H, 24, (const unsigned char *)&on, 4, (unsigned char *)&on, 4, (int64 *)s1, 1)) g_mbx = mb;
            }
        }
        if (!g_mbx) fprintf(stderr, "htp: mailbox setup failed, dspqueue only\n");
    }
    htp_ut_init((long long)info[0]);                    /* vq-unittrace (opt-in) */
    printf("HTP_DEVICE v75 power_mode=%d core_clk_MHz=%.1f dcvs=%lld vote_fail=0x%llx vtcm=%lld hvx_threads=%lld open_ms=%.1f\n",
           power_mode, info[0] / 1e6, (long long)info[1], (long long)info[2], (long long)info[3], (long long)info[4],
           htp_now_ms() - t0);
    return 0;
}

void htp_shutdown(void)
{
    htp_ut_dump();                                      /* vq-unittrace (opt-in; nothing without HTP_UNITTRACE) */
    htp_finish();
    if (Q) { mbhtp_dq_stop(H); dspqueue_close(Q); Q = NULL; }
    if (H) { mbhtp_close(H); H = 0; }
}

int htp_probe(int which, const void *src, int n, void *dst, int m, int64_t *st, int ns)
{
    return mbhtp_test(H, which, src, n, dst, m, (int64 *)st, ns);
}

size_t htp_tbytes(htp_graph *G, int id) { return (size_t)G->g.t[id].nelem * k3_esz(G->g.t[id].dtype); }
/* vq-lang: a fused attention's additive mask that is not a constant but the binary16 cast of an fp32 graph input
 * (per-call cache / causal masks): -> that input's tensor id, else -1. Its P tiles are rebuilt by the host before
 * each run (htp_attn_masks_refresh). */
static int rt_mask_src(const k3_graph *g, int m)
{
    for (int q = 0; q < g->n_ops; q++)
        if (g->ops[q].kind == K_CAST && g->ops[q].out[0] == m) {
            const int src = g->ops[q].in[0];
            for (int i = 0; i < g->n_in; i++)
                if (g->inputs[i] == src && g->t[src].dtype == DT_F32) return src;
            return -1;
        }
    return -1;
}
void htp_attn_masks_refresh(htp_graph *G)
{
    for (int r = 0; r < G->nrm; r++) {
        const int Sq = G->rm[r].Sq, Sk = G->rm[r].Sk, mrows = G->rm[r].mrows;
        const int Sqp = (Sq + 63) & ~63, Skp = (Sk + 63) & ~63, nkt = Skp / 32;
        uint16_t *Mt = (uint16_t *)(G->arena + G->rm[r].moff);
        const float *Ms = (const float *)G->g.t[G->rm[r].src].data;
        if (r == 0 || G->rm[r].src != G->rm[r - 1].src || Sq != G->rm[r - 1].Sq || Sk != G->rm[r - 1].Sk) {
            memset(Mt, 0, (size_t)Sqp * Skp * 2);
            for (int qq = 0; qq < Sq; qq++)
                for (int kk = 0; kk < Sk; kk++) {
                    const int cq = qq / 32, ql = qq % 32, pp = kk / 2;
                    _Float16 h = (_Float16)Ms[(qq % mrows) * Sk + kk];
                    memcpy(&Mt[((size_t)cq * nkt * 16 + pp) * 64 + ql * 2 + (kk & 1)], &h, 2);
                }
        } else                                         /* same mask as the previous fused attention: copy its tiles */
            memcpy(Mt, G->arena + G->rm[r - 1].moff, (size_t)Sqp * Skp * 2);
    }
}

uint32_t htp_off(htp_graph *G, int tid) { return (uint32_t)((uint8_t *)G->g.t[tid].data - G->arena); }

/* per-graph override of an HTP_* variable (idle-opt, 2026-12-02): NAME_<tag> (tag with non-alphanumerics as '_'), then
 * NAME_<last '.'-component of the tag> (the walker tags hchunk graphs "svla.prefix", the htp chunk driver "prefix"), then
 * NAME. Lets one graph keep a setting another graph cannot use (SmolVLA: the 4 MB prefetch ring fails the prefix graph). */
static const char *htp_genv(const htp_graph *G, const char *name)
{
    char k[96];
    const char *v;
    int n = snprintf(k, sizeof k, "%s_", name);
    for (const char *c = G->tag; *c && n < (int)sizeof k - 1; c++)
        k[n++] = ((*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || (*c >= '0' && *c <= '9')) ? *c : '_';
    k[n] = 0;
    if ((v = getenv(k))) return v;
    const char *d = strrchr(G->tag, '.');
    if (d && d[1]) {
        snprintf(k, sizeof k, "%s_%s", name, d + 1);
        if ((v = getenv(k))) return v;
    }
    return getenv(name);
}

static void *read_file(const char *path, int64_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) DIE("cannot open %s: %s", path, strerror(errno));
    fseek(f, 0, SEEK_END);
    int64_t n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = aligned_alloc(64, (size_t)((n + 63) & ~63ll) + 64);
    if (n && fread(p, 1, (size_t)n, f) != (size_t)n) DIE("short read %s", path);
    fclose(f);
    if (size) *size = n;
    return p;
}

htp_graph *htp_load(const char *plan, const char *wb, const char *cb, const char *tag)
{
    htp_graph *G = calloc(1, sizeof *G);
    k3_graph *g = &G->g;
    snprintf(G->tag, sizeof G->tag, "%s", tag);
    int64_t nbytes;
    int64_t *w = read_file(plan, &nbytes);
    if (w[0] != 0x4D424B3349520001ll) DIE("%s is not a plan", plan);
    g->n_tensors = (int)w[1];
    g->n_ops = (int)w[2];
    g->n_in = (int)w[3];
    g->n_out = (int)w[4];
    int64_t wbytes = w[5], cbytes = w[6];
    int64_t *p = w + 7;
    G->wh = read_file(wb, &g->wbytes);
    g->cblob = read_file(cb, &g->cbytes);
    if (g->wbytes != wbytes || g->cbytes != cbytes) DIE("blob sizes do not match the plan");
    g->wblob = G->wh;
    g->t = calloc(g->n_tensors, sizeof(k3_tensor));
    for (int i = 0; i < g->n_tensors; i++, p += 5) {
        k3_tensor *t = &g->t[i];
        t->dtype = (int)p[0];
        t->kind = (int)p[1];
        t->nelem = p[2];
        t->a = p[3];
        t->b = p[4];
    }
    g->inputs = malloc(sizeof(int) * g->n_in);
    g->outputs = malloc(sizeof(int) * g->n_out);
    for (int i = 0; i < g->n_in; i++) g->inputs[i] = (int)*p++;
    for (int i = 0; i < g->n_out; i++) g->outputs[i] = (int)*p++;
    g->ops = calloc(g->n_ops, sizeof(k3_op));
    for (int i = 0; i < g->n_ops; i++, p += K3_OPW) {
        k3_op *op = &g->ops[i];
        const int64_t *q = p;
        op->kind = (int)q[0];
        op->nin = (int)q[1];
        op->nout = (int)q[2];
        q += 3;
        for (int j = 0; j < K3_NIN; j++) op->in[j] = (int)q[j];
        q += K3_NIN;
        for (int j = 0; j < K3_NOUT; j++) op->out[j] = (int)q[j];
        q += K3_NOUT;
        for (int j = 0; j < K3_NW; j++) {
            op->w[j] = q[j];
            op->wp[j] = q[j] >= 0 ? g->wblob + q[j] : NULL;
        }
        q += K3_NW;
        memcpy(op->ip, q, sizeof(op->ip));
        q += K3_NIP;
        memcpy(op->fp, q, sizeof(op->fp));
        op->f16 = k3_op_is_f16(g, op);
    }
    free(w);
    G->oi = calloc(g->n_ops, sizeof(htp_opinfo));
    G->prof_ms = calloc(g->n_ops, sizeof(double));
    return G;
}

static uint64_t g_cpu_kinds;            /* HTP_CPU_KINDS=hex: kinds forced onto the CPU reference */

/* vq-fd-kernels opt-in arena liveness reuse (src/htp_reuse.c): HTP_REUSE=K prepares twice, the second time with the
 * activation tensors placed by live interval (margin K ops); the first (dry) pass maps nothing */
size_t htp_reuse_plan(htp_graph *G, int margin, size_t *place);
void *htp_reuse_snap(htp_graph *G);
int htp_reuse_same(htp_graph *G, const void *snap);
static const size_t *g_place;           /* per tensor offset in the shared activation region (NULL: one slot each) */
static size_t g_place_bytes;
static int g_dry, g_mismatch;
static const void *g_snap;
static void prepare_impl(htp_graph *G);
void htp_prepare(htp_graph *G)
{
    const int K = getenv("HTP_REUSE") ? atoi(getenv("HTP_REUSE")) : 0;
    if (K <= 0) { prepare_impl(G); return; }
    k3_graph *g = &G->g;
    void *cb = malloc((size_t)g->cbytes + 64);
    memcpy(cb, g->cblob, (size_t)g->cbytes);             /* prepare_impl frees cblob and points it into the arena */
    g_dry = 1;
    prepare_impl(G);
    g_dry = 0;
    size_t *place = calloc((size_t)g->n_tensors, sizeof(size_t));
    const size_t pb = htp_reuse_plan(G, K, place);
    void *snap = htp_reuse_snap(G);
    const size_t dist = G->asize;
    munmap(G->arena, G->asize);                           /* vq-lang-gd: the dry arena is an anonymous mapping */
    g->cblob = malloc((size_t)g->cbytes + 64);
    memcpy(g->cblob, cb, (size_t)g->cbytes);
    memset(G->oi, 0, sizeof(htp_opinfo) * (size_t)g->n_ops);
    g_place = place; g_place_bytes = pb; g_snap = snap; g_mismatch = 0;
    prepare_impl(G);
    g_place = NULL; g_snap = NULL;
    if (g_mismatch) {
        printf("HTP_REUSE %s fallback: decisions differ on the shared layout, distinct tensors\n", G->tag);
        rpcmem_free(G->arena);
        g->cblob = cb; cb = NULL;
        memset(G->oi, 0, sizeof(htp_opinfo) * (size_t)g->n_ops);
        prepare_impl(G);
    } else printf("HTP_REUSE %s arena_MB %.1f -> %.1f\n", G->tag, dist / 1048576.0, G->asize / 1048576.0);
    free(cb); free(place); free(snap);
}

static void prepare_impl(htp_graph *G)
{
    k3_graph *g = &G->g;
    if (getenv("HTP_CPU_KINDS")) g_cpu_kinds = strtoull(getenv("HTP_CPU_KINDS"), NULL, 16);
    const int oplimit = getenv("HTP_OPS") ? atoi(getenv("HTP_OPS")) : 1 << 30;    /* debug: NPU only for ops < N */
    double t0 = htp_now_ms();
    /* layout: op table | timestamps | tensors | consts | packed op data */
    size_t off = 0;
    G->tab_off = 0;
    off = (sizeof(mbh_op) * (size_t)g->n_ops + 4095) & ~(size_t)4095;
    G->ts_off = (uint32_t)off;
    off += ((size_t)16 * g->n_ops + 4095) & ~(size_t)4095;
    size_t *toff = calloc(g->n_tensors, sizeof(size_t));
    if (g_place) {                                       /* HTP_REUSE: the planned shared layout */
        for (int i = 0; i < g->n_tensors; i++) if (g->t[i].kind == TK_BUF) toff[i] = off + g_place[i];
        off += g_place_bytes;
    } else
    for (int i = 0; i < g->n_tensors; i++) {
        k3_tensor *t = &g->t[i];
        if (t->kind != TK_BUF) continue;
        toff[i] = off;
        off = (off + (size_t)t->nelem * k3_esz(t->dtype) + 255) & ~(size_t)127;
    }
    const size_t coff = off;
    off = (off + (size_t)g->cbytes + 4095) & ~(size_t)4095;
    if (getenv("HTP_PAD_MB")) off += (size_t)atoi(getenv("HTP_PAD_MB")) << 20;    /* debug: large-arena effects */
    size_t *poff = calloc(g->n_ops, sizeof(size_t));
    /* ovh probe: HTP_FORCE_CPU=i,j,...: these ops run on the CPU reference (forced NPU -> CPU -> NPU switches) */
    char *force = calloc(g->n_ops, 1);
    if (getenv("HTP_FORCE_CPU")) {
        char *fs = strdup(getenv("HTP_FORCE_CPU")), *tk, *sv;
        for (tk = strtok_r(fs, ",", &sv); tk; tk = strtok_r(NULL, ",", &sv)) { int k = atoi(tk); if (k >= 0 && k < g->n_ops) force[k] = 1; }
        free(fs);
    }
    for (int i = 0; i < g->n_ops; i++) {
        size_t n = (g->ops[i].kind < 64 && ((g_cpu_kinds >> g->ops[i].kind) & 1)) || i >= oplimit || force[i] ? 0 : htp_kern_size(G, i);
        poff[i] = n ? off : 0;
        off = (off + n + 4095) & ~(size_t)4095;
    }
    off = htp_tf_reserve(G, off);                         /* src/htp_tf.c: merged linear weights (fp16 HMX variant) */
    off = htp_hoist_reserve(G, off);                      /* vq-dlm-resident: tab2 (HTP_HOIST=1 only; nothing otherwise) */
    G->asize = (off + 65535) & ~(size_t)65535;
    if (g_dry) {                       /* vq-lang-gd: the dry pass of a large graph (Grounding DINO: 4.9 GB of distinct
                                        * activation slots) only needs host memory for what prepare writes: lazily
                                        * committed zero pages, never mapped to the DSP */
        G->arena = mmap(NULL, G->asize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (G->arena == MAP_FAILED) DIE("dry mmap(%zu) failed", G->asize);
        G->afd = -1;
    } else {
    if (G->asize >= (3u << 30)) DIE("arena %zu MB exceeds what the DSP can map: set HTP_REUSE=K (liveness reuse)", G->asize >> 20);
    G->arena = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)G->asize);
    if (!G->arena) DIE("rpcmem_alloc(%zu) failed", G->asize);
    G->afd = rpcmem_to_fd(G->arena);
    memset(G->arena, 0, G->asize);
    }
    for (int i = 0; i < g->n_tensors; i++) {
        k3_tensor *t = &g->t[i];
        if (t->kind == TK_BUF) t->data = G->arena + toff[i];
        else if (t->kind == TK_CONST) t->data = G->arena + coff + t->a;
    }
    for (int i = 0; i < g->n_tensors; i++) {
        k3_tensor *t = &g->t[i];
        if (t->kind == TK_ALIAS) t->data = (uint8_t *)g->t[t->a].data + t->b * k3_esz(g->t[t->a].dtype);
    }
    memcpy(G->arena + coff, g->cblob, (size_t)g->cbytes);
    free(g->cblob);
    g->cblob = G->arena + coff;
    G->tab = (mbh_op *)(G->arena + G->tab_off);
    G->ts = (uint64_t *)(G->arena + G->ts_off);
    int nnpu = 0, ncpu = 0;
    char miss[2048] = "";
    for (int i = 0; i < g->n_ops; i++) {
        int r = poff[i] ? htp_kern_prepare(G, i, G->arena + poff[i], (uint32_t)poff[i]) : 0;
        if (!r) memset(&G->tab[i], 0, sizeof(mbh_op));
        G->oi[i].npu = r;
        if (r) nnpu++;
        else {
            ncpu++;
            const char *kn = htp_kind_name(g->ops[i].kind);
            if (!strstr(miss, kn) && strlen(miss) < 1900) { strcat(miss, kn); strcat(miss, ","); }
        }
    }
    free(toff);
    free(poff);
    free(force);
    /* quantize -> int8 linear fusion: a quantize whose int8 rows and row scales are read only by NPU linears is
     * skipped (npu = 2); each linear quantizes its own row blocks in VTCM from the quantize's float input */
    int nfused = 0;
    if (!getenv("HTP_NOFUSE"))
        for (int i = 0; i < g->n_ops; i++) {
            if (!G->oi[i].npu || G->tab[i].kind != MBH_QUANT || G->tab[i].K > 4096) continue;
            k3_op *q = &g->ops[i];
            const int A = q->out[0], RS = q->out[1];
            int ok = 1, ncons = 0;
            for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != A && g->outputs[o] != RS;
            for (int j = 0; j < g->n_ops && ok; j++) {
                k3_op *c = &g->ops[j];
                int reads = 0;
                for (int t = 0; t < c->nin; t++) reads |= c->in[t] == A || c->in[t] == RS;
                if (!reads) continue;
                if (!G->oi[j].npu || G->tab[j].kind != MBH_LINEAR || c->in[0] != A || c->in[1] != RS || j < i) ok = 0;
                for (int t = 2; t < c->nin; t++) if (c->in[t] == A || c->in[t] == RS) ok = 0;
                ncons++;
            }
            if (!ok || !ncons) continue;
            for (int j = 0; j < g->n_ops; j++) {
                k3_op *c = &g->ops[j];
                if (c->nin < 2 || c->in[0] != A) continue;
                mbh_op *t = &G->tab[j];
                t->flags |= MBH_F_QFUSE | (G->tab[i].flags & MBH_F_IN16);
                t->in0 = G->tab[i].in0;
                t->in1 = G->tab[i].in1;
                G->oi[j].impl = "hmx_i32+q8";
            }
            G->tab[i].kind = MBH_NONE;
            G->oi[i].npu = 2;
            G->oi[i].impl = "fused";
            nfused++;
        }
    /* im2col -> (fused) quantize -> int8 linear: an fp16 im2col whose output is read only by fused quantizes is skipped
     * (npu = 2); the linears build their rows in VTCM from the im2col's input (MBH_F_I2C, implicit GEMM). NCHW sources
     * get (kh, kw, ic) columns: weights and col_inv are repacked with the permutation (exact, see dsp/mbhtp_i2c.c). */
    int ni2c = 0;
    if (!getenv("HTP_NOFUSE") && !getenv("HTP_NOI2C"))
        for (int i = 0; i < g->n_ops; i++) {
            k3_op *im = &g->ops[i];
            if (im->kind != K_IM2COL || G->oi[i].npu != 1 || g->t[im->out[0]].dtype != DT_F16 || g->t[im->in[0]].dtype != DT_F16) continue;
            const int T = im->out[0];
            int ok = 1, nq = 0;
            for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != T;
            for (int j = 0; j < g->n_ops && ok; j++) {
                k3_op *c = &g->ops[j];
                int reads = 0;
                for (int t = 0; t < c->nin; t++) reads |= c->in[t] == T;
                if (!reads) continue;
                if (c->kind != K_QUANTIZE_ROWS_S8 || G->oi[j].npu != 2 || c->in[0] != T) ok = 0;
                nq++;
            }
            if (!ok || !nq) continue;
            const int64_t *ip = im->ip;
            const int nhwc = ip[13] == 1, IC = (int)ip[0], KH = (int)ip[5], KW = (int)ip[6];
            if (KH * (ip[12] == 1 ? 1 : KW) > 64) continue;          /* row chunk table of the DSP row builder */
            for (int j = 0; j < g->n_ops; j++) {
                mbh_op *t = &G->tab[j];
                if (G->oi[j].npu != 1 || t->kind != MBH_LINEAR || !(t->flags & MBH_F_QFUSE) || t->in0 != htp_off(G, T)) continue;
                t->flags |= MBH_F_I2C;
                for (int q = 0; q < 14; q++) t->ip[q] = (int32_t)ip[q];
                t->ip[13] = nhwc;
                if (!nhwc) {
                    const float *ci = (const float *)(G->arena + t->in1);
                    t->in1 = htp_kern_linear_perm(G, j, ci, IC, KH, KW);
                }
                t->in0 = htp_off(G, im->in[0]);
                G->oi[j].impl = "hmx_i32+q8+i2c";
            }
            G->tab[i].kind = MBH_NONE;
            G->oi[i].npu = 2;
            G->oi[i].impl = "fused";
            ni2c++;
        }
    /* opt-in attention fusion (HTP_F16HMX=1): bmm_strided (q k^T) [-> mul_scalar] [-> ewise2 add of a constant mask
     * broadcast over heads] -> softmax -> bmm_strided (P v), every intermediate private, runs as one pipelined HMX fp16
     * attention (dsp/mbhtp_attn.c mbh_attn16; GQA groups as Sq = group x queries) */
    int natt = 0;
    if (!getenv("HTP_NOFUSE") && getenv("HTP_F16HMX") && atoi(getenv("HTP_F16HMX")) && !getenv("HTP_NOATT"))
        for (int a = 0; a < g->n_ops; a++) {
            k3_op *A = &g->ops[a];
            if (A->kind != K_BMM_STRIDED || G->oi[a].npu != 1) continue;
            const int64_t *pa = A->ip;
            const int64_t H = pa[1], Sq = pa[2], D = pa[3], Sk = pa[4];
            if (pa[0] != 1 || pa[9] != 1 || pa[13] != 1 || pa[15] != 0 || pa[17] != Sq * Sk || pa[18] != Sk || pa[19] != 1) continue;
            if (D > 128 || Sq > 1024 || Sk > 1024) continue;
            int chain[4], nch = 0, ok = 1, T = A->out[0], mask = -1, sop = -1;
            float scale = 1.0f;
            int64_t mrows = 0;
            for (;;) {                                         /* follow the single private reader */
                int rdr = -1, nr = 0;
                for (int o = 0; o < g->n_out; o++) if (g->outputs[o] == T) ok = 0;
                for (int q = 0; q < g->n_ops; q++)
                    for (int x = 0; x < g->ops[q].nin; x++) {
                        const int t = g->ops[q].in[x];
                        if (t == T || (g->t[t].kind == TK_ALIAS && g->t[t].a == T && g->t[t].b == 0)) { nr++; rdr = q; }
                        else if (g->t[t].kind == TK_ALIAS && g->t[t].a == T) ok = 0;
                    }
                if (!ok || nr != 1 || rdr <= a || G->oi[rdr].npu != 1) { ok = 0; break; }
                k3_op *R = &g->ops[rdr];
                if (R->kind == K_MUL_SCALAR && nch == 0 && R->ip[0] == H * Sq * Sk) { scale = (float)R->fp[0]; chain[nch++] = rdr; T = R->out[0]; continue; }
                if (R->kind == K_EWISE2 && mask < 0 && sop < 0) {
                    const int64_t *e2 = R->ip, *d = e2 + 1, *sa = e2 + 7, *sb = e2 + 13;
                    const int m = R->in[1];
                    if (e2[0] != 0 || R->fp[0] != 1.0 || d[0] * d[1] * d[2] * d[3] != 1 || d[4] * d[5] != H * Sq * Sk || d[5] % Sk ||
                        sa[5] != 1 || (d[4] > 1 && sa[4] != d[5]) || sb[5] != 1 || (d[4] > 1 && sb[4] != 0) ||
                        (g->t[m].kind != TK_CONST && rt_mask_src(g, m) < 0) ||
                        g->t[m].dtype != DT_F16 || g->t[m].nelem != d[5] || (Sq * Sk) % d[5]) { ok = 0; break; }
                    mask = m; mrows = d[5] / Sk; chain[nch++] = rdr; T = R->out[0];
                    continue;
                }
                if (R->kind == K_SOFTMAX && R->ip[0] == H * Sq && R->ip[1] == Sk) { sop = rdr; chain[nch++] = rdr; T = R->out[0]; continue; }
                if (R->kind == K_BMM_STRIDED && sop >= 0 && (R->in[0] == T || (g->t[R->in[0]].kind == TK_ALIAS && g->t[R->in[0]].a == T))) {
                    const int64_t *pc = R->ip;
                    if (pc[0] != 1 || pc[1] != H || pc[2] != Sq || pc[3] != Sk || pc[4] != D || pc[5] != 0 || pc[7] != Sq * Sk || pc[8] != Sk ||
                        pc[9] != 1 || pc[14] != 1 || pc[19] != 1) { ok = 0; break; }
                    chain[nch++] = rdr;
                    break;
                }
                ok = 0;
                break;
            }
            if (!ok || sop < 0 || nch < 2 || g->ops[chain[nch - 1]].kind != K_BMM_STRIDED) continue;
            const int c = chain[nch - 1];
            const int64_t *pc = g->ops[c].ip;
            mbh_op *t = &G->tab[c];
            const uint32_t moff = t->cs;                         /* bmm's reserved packed region (mask tiles) */
            if (mask >= 0 && !moff) continue;
            memset(t, 0, sizeof *t);
            t->kind = MBH_SDPA;
            t->ip[0] = (int)H; t->ip[1] = (int)Sq; t->ip[2] = (int)D; t->ip[14] = (int)Sk;
            t->in0 = htp_off(G, A->in[0]) + (uint32_t)pa[5] * 2;
            t->in1 = htp_off(G, A->in[1]) + (uint32_t)pa[10] * 2;
            t->in2 = htp_off(G, g->ops[c].in[1]) + (uint32_t)pc[10] * 2;
            t->out0 = htp_off(G, g->ops[c].out[0]) + (uint32_t)pc[15] * 2;
            t->ip[3] = (int)pa[8]; t->ip[4] = (int)pa[7];        /* q: row a_sm, head a_s1 */
            t->ip[5] = (int)pa[14]; t->ip[6] = (int)pa[12];      /* k: row b_sn, head b_s1 */
            t->ip[7] = (int)pc[13]; t->ip[8] = (int)pc[12];      /* v: row b_sk, head b_s1 */
            t->ip[9] = (int)pc[18]; t->ip[10] = (int)pc[17];     /* y: row c_sm, head c_s1 */
            { _Float16 hs = (_Float16)scale; uint16_t hb; memcpy(&hb, &hs, 2); t->ip[11] = hb; }
            t->ip[12] = 1;                                       /* pipelined general kernel (mbh_attn16) */
            t->ip[13] = getenv("HTP_SDPA_SFEXP") ? 1 : 0;
            t->ip[23] = 0;
            if (mask >= 0 && g->t[mask].kind != TK_CONST) {     /* vq-lang: runtime mask (cast of an fp32 graph input) */
                if (G->nrm >= HTP_MAX_RTMASK) continue;
                G->rm[G->nrm].moff = moff; G->rm[G->nrm].src = rt_mask_src(g, mask);
                G->rm[G->nrm].Sq = (int)Sq; G->rm[G->nrm].Sk = (int)Sk; G->rm[G->nrm].mrows = (int)mrows;
                G->nrm++;
                t->ip[15] = 1;
                t->cs = moff;
            } else if (mask >= 0) {                              /* mask -> P tile layout [nqt][nkt][16][64 halves] */
                const int Sqp = (int)((Sq + 63) & ~63), Skp = (int)((Sk + 63) & ~63), nkt = Skp / 32;
                uint16_t *Mt = (uint16_t *)(G->arena + moff);
                const uint16_t *Ms = (const uint16_t *)g->t[mask].data;
                memset(Mt, 0, (size_t)Sqp * Skp * 2);
                for (int qq = 0; qq < Sq; qq++)
                    for (int kk = 0; kk < Sk; kk++) {
                        const int cq = qq / 32, ql = qq % 32, pp = kk / 2;
                        Mt[((size_t)cq * nkt * 16 + pp) * 64 + ql * 2 + (kk & 1)] = Ms[(qq % mrows) * Sk + kk];
                    }
                t->ip[15] = 1;
                t->cs = moff;
            }
            t->flags = MBH_F_IN16 | MBH_F_OUT16;
            G->oi[c].impl = mask >= 0 ? "hmx16_attn+mask" : "hmx16_attn";
            /* tiny shapes (D = 32, heads adjacent, Sq, Sk <= 32): HVX fp32 kernel following the reference's rounding
             * points (dsp/mbhtp_attn_tiny.c); HTP_ATT_TINY=0 keeps the HMX kernel */
            if (!(getenv("HTP_ATT_TINY") && !atoi(getenv("HTP_ATT_TINY"))) && D == 32 && !(H & 1) && Sq <= 32 && Sk <= 32 &&
                t->ip[4] == 32 && t->ip[6] == 32 && t->ip[8] == 32 && t->ip[10] == 32 && (mask < 0 || mrows <= 32)) {
                t->ip[12] = 3;
                t->fp[3] = scale;
                if (mask >= 0) { t->ip[19] = 1; t->ip[17] = (int)htp_off(G, mask); t->ip[18] = (int)mrows; }
                G->oi[c].impl = mask >= 0 ? "hvx_attn_tiny+mask" : "hvx_attn_tiny";
            }
            G->oi[c].macs = 2.0 * H * Sq * Sk * D;
            G->tab[a].kind = MBH_NONE; G->oi[a].npu = 2; G->oi[a].impl = "fused";
            for (int x = 0; x < nch - 1; x++) { G->tab[chain[x]].kind = MBH_NONE; G->oi[chain[x]].npu = 2; G->oi[chain[x]].impl = "fused"; }
            natt++;
        }
    if (natt && getenv("HTP_VERBOSE")) printf("HTP_ATTN %s fused=%d\n", G->tag, natt);
    /* fp16 HMX linear epilogue fusion (opt-in kind): the only reader of a linear's output is a dense elementwise op
     * (relu / sigmoid / gelu / gelu_tanh / silu, or an add whose other operand is ready before the linear) */
    int nep = 0;
    if (!getenv("HTP_NOFUSE") && !getenv("HTP_NOEPI"))
        for (int i = 0; i < g->n_ops; i++) {
            mbh_op *t = &G->tab[i];
            if (G->oi[i].npu != 1 || (t->kind != MBH_LIN16 && t->kind != MBH_CONV16) || t->ip[16] || (t->flags & MBH_F_ADD)) continue;
            const int T = g->ops[i].out[0];
            int ok = 1, nr = 0, j = -1;
            for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != T;
            for (int a = 0; a < g->n_tensors && ok; a++)        /* a view of the output would be read without us */
                if (g->t[a].kind == TK_ALIAS && g->t[a].a == T) ok = 0;
            for (int q = 0; q < g->n_ops && ok; q++)
                for (int x = 0; x < g->ops[q].nin; x++)
                    if (g->ops[q].in[x] == T) { nr++; j = q; }
            if (!ok || nr != 1 || j <= i || G->oi[j].npu != 1) continue;
            mbh_op *e = &G->tab[j];
            if (e->kind != MBH_EW || (e->flags & (MBH_F_IN16 | MBH_F_OUT16)) != (MBH_F_IN16 | MBH_F_OUT16)) continue;
            if ((int64_t)e->ip[1] * e->ip[2] != (int64_t)t->M * t->N || e->ip[3] != e->ip[2] || e->ip[4] != e->ip[2]) continue;
            const int opc = e->ip[0], nin = e->ip[7];
            if (nin == 1 && (opc == 6 || opc == 7 || opc == 8 || opc == 9 || opc == 10)) {
                t->ip[16] = opc;
            } else if (nin == 2 && opc == 0 && (e->flags & (1u << 11)) && t->kind == MBH_LIN16) {
                const int X = g->ops[j].in[0] == T ? g->ops[j].in[1] : g->ops[j].in[0];
                if (X == T) continue;
                int prod = -1;
                for (int q = 0; q < g->n_ops; q++)
                    for (int y = 0; y < g->ops[q].nout; y++)
                        if (g->ops[q].out[y] == X) prod = q;
                if (prod >= i) continue;                        /* the addend must exist when the linear runs */
                t->flags |= MBH_F_ADD | MBH_F_ADD16;
                t->in2 = htp_off(G, X);
            } else
                continue;
            t->out0 = e->out0;
            e->kind = MBH_NONE;
            G->oi[j].npu = 2;
            G->oi[j].impl = "fused";
            G->oi[i].impl = t->kind == MBH_CONV16 ? "hmx16_conv+act" : (t->flags & MBH_F_ADD) ? "hmx16_lin+add" : "hmx16_lin+act";
            nep++;
        }
    /* quick-gelu epilogue (opt-in fp16 HMX linear): y = x * sigmoid(c x) as mul_scalar(c) -> sigmoid -> mul(x, .) */
    if (!getenv("HTP_NOFUSE") && !getenv("HTP_NOEPI"))
        for (int i = 0; i < g->n_ops; i++) {
            mbh_op *t = &G->tab[i];
            if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || t->ip[16] || (t->flags & MBH_F_ADD)) continue;
            const int T = g->ops[i].out[0];
            int rd[3], nr = 0, ok = 1;
            for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != T;
            for (int q = 0; q < g->n_ops && ok; q++)
                for (int x = 0; x < g->ops[q].nin; x++)
                    if (g->ops[q].in[x] == T) { if (nr < 3) rd[nr] = q; nr++; }
            if (!ok || nr != 2) continue;
            int j1 = rd[0], j3 = rd[1];
            if (g->ops[j1].kind != K_MUL_SCALAR) { int x = j1; j1 = j3; j3 = x; }
            if (g->ops[j1].kind != K_MUL_SCALAR || g->ops[j3].kind != K_MUL || G->oi[j1].npu != 1 || G->oi[j3].npu != 1) continue;
            const int T1 = g->ops[j1].out[0];
            int j2 = -1, n1 = 0;
            for (int q = 0; q < g->n_ops; q++) for (int x = 0; x < g->ops[q].nin; x++) if (g->ops[q].in[x] == T1) { n1++; j2 = q; }
            if (n1 != 1 || g->ops[j2].kind != K_SIGMOID || G->oi[j2].npu != 1) continue;
            const int T2 = g->ops[j2].out[0];
            int n2 = 0;
            for (int q = 0; q < g->n_ops; q++) for (int x = 0; x < g->ops[q].nin; x++) if (g->ops[q].in[x] == T2) n2++;
            if (n2 != 1 || !((g->ops[j3].in[0] == T && g->ops[j3].in[1] == T2) || (g->ops[j3].in[1] == T && g->ops[j3].in[0] == T2))) continue;
            for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != T1 && g->outputs[o] != T2;
            if (!ok || !(G->tab[j3].flags & MBH_F_OUT16)) continue;
            t->ip[16] = 20;                                   /* EPI_QGELU: x * sigmoid(c x), c in fp[2] */
            t->fp[2] = (float)g->ops[j1].fp[0];
            { _Float16 hc = (_Float16)t->fp[2]; uint16_t hb; memcpy(&hb, &hc, 2); t->ip[17] = hb; }
            t->out0 = G->tab[j3].out0;
            const int js[3] = {j1, j2, j3};
            for (int q = 0; q < 3; q++) { G->tab[js[q]].kind = MBH_NONE; G->oi[js[q]].npu = 2; G->oi[js[q]].impl = "fused"; }
            G->oi[i].impl = "hmx16_lin+qgelu";
            nep++;
        }
    /* mish epilogue (opt-in fp16 HMX linear): y = x * tanh(softplus(x)) as softplus -> tanh -> mul(x, .) */
    if (!getenv("HTP_NOFUSE") && !getenv("HTP_NOEPI"))
        for (int i = 0; i < g->n_ops; i++) {
            mbh_op *t = &G->tab[i];
            if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || t->ip[16] || (t->flags & MBH_F_ADD)) continue;
            const int T = g->ops[i].out[0];
            int rd[3], nr = 0, ok = 1;
            for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != T;
            for (int q = 0; q < g->n_ops && ok; q++)
                for (int x = 0; x < g->ops[q].nin; x++)
                    if (g->ops[q].in[x] == T) { if (nr < 3) rd[nr] = q; nr++; }
            if (!ok || nr != 2) continue;
            int j1 = rd[0], j3 = rd[1];
            if (g->ops[j1].kind != K_SOFTPLUS) { int x = j1; j1 = j3; j3 = x; }
            if (g->ops[j1].kind != K_SOFTPLUS || g->ops[j3].kind != K_MUL || G->oi[j1].npu != 1 || G->oi[j3].npu != 1) continue;
            const int T1 = g->ops[j1].out[0];
            int j2 = -1, n1 = 0;
            for (int q = 0; q < g->n_ops; q++) for (int x = 0; x < g->ops[q].nin; x++) if (g->ops[q].in[x] == T1) { n1++; j2 = q; }
            if (n1 != 1 || g->ops[j2].kind != K_TANH || G->oi[j2].npu != 1) continue;
            const int T2 = g->ops[j2].out[0];
            int n2 = 0;
            for (int q = 0; q < g->n_ops; q++) for (int x = 0; x < g->ops[q].nin; x++) if (g->ops[q].in[x] == T2) n2++;
            if (n2 != 1 || !((g->ops[j3].in[0] == T && g->ops[j3].in[1] == T2) || (g->ops[j3].in[1] == T && g->ops[j3].in[0] == T2))) continue;
            for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != T1 && g->outputs[o] != T2;
            if (!ok || !(G->tab[j3].flags & MBH_F_OUT16)) continue;
            t->ip[16] = 23;                                   /* EPI_MISH */
            t->out0 = G->tab[j3].out0;
            const int js[3] = {j1, j2, j3};
            for (int q = 0; q < 3; q++) { G->tab[js[q]].kind = MBH_NONE; G->oi[js[q]].npu = 2; G->oi[js[q]].impl = "fused"; }
            G->oi[i].impl = "hmx16_lin+mish";
            nep++;
        }
    /* swiglu epilogue (opt-in fp16 HMX linear): silu_mul(gate, up) of two linears is fused into the later one, the
     * earlier one's output read as the addend operand */
    if (!getenv("HTP_NOFUSE") && !getenv("HTP_NOEPI"))
        for (int j = 0; j < g->n_ops; j++) {
            mbh_op *e = &G->tab[j];
            if (G->oi[j].npu != 1 || g->ops[j].kind != K_SILU_MUL || e->kind != MBH_EW || e->ip[0] != 11 || e->ip[7] != 2) continue;
            if (e->ip[3] != e->ip[2] || e->ip[4] != e->ip[2] || (e->flags & (MBH_F_IN16 | MBH_F_OUT16 | (1u << 11))) != (MBH_F_IN16 | MBH_F_OUT16 | (1u << 11))) continue;
            const int T0 = g->ops[j].in[0], T1 = g->ops[j].in[1];
            int p0 = -1, p1 = -1, ok = T0 != T1;
            for (int q = 0; q < g->n_ops; q++)
                for (int y = 0; y < g->ops[q].nout; y++) { if (g->ops[q].out[y] == T0) p0 = q; if (g->ops[q].out[y] == T1) p1 = q; }
            if (!ok || p0 < 0 || p1 < 0) continue;
            for (int c = 0; c < 2 && ok; c++) {
                const int pq = c ? p1 : p0, T = c ? T1 : T0;
                if (G->oi[pq].npu != 1 || G->tab[pq].kind != MBH_LIN16 || G->tab[pq].ip[16] || (G->tab[pq].flags & MBH_F_ADD)) ok = 0;
                for (int o = 0; o < g->n_out; o++) ok &= g->outputs[o] != T;
                for (int a = 0; a < g->n_tensors && ok; a++) if (g->t[a].kind == TK_ALIAS && g->t[a].a == T) ok = 0;
                int nr = 0;
                for (int q = 0; q < g->n_ops; q++) for (int x = 0; x < g->ops[q].nin; x++) nr += g->ops[q].in[x] == T;
                if (nr != 1) ok = 0;
            }
            if (!ok) continue;
            const int f = p0 > p1 ? p0 : p1, other = f == p0 ? T1 : T0;
            mbh_op *t = &G->tab[f];
            if ((int64_t)t->M * t->N != (int64_t)e->ip[1] * e->ip[2]) continue;
            t->ip[16] = f == p0 ? 21 : 22;                      /* EPI_SWA (gate fused) / EPI_SWB (up fused) */
            t->flags |= MBH_F_ADD | MBH_F_ADD16;
            t->in2 = htp_off(G, other);
            t->out0 = e->out0;
            e->kind = MBH_NONE; G->oi[j].npu = 2; G->oi[j].impl = "fused";
            G->oi[f].impl = "hmx16_lin+swiglu";
            nep++;
        }
    nep += htp_fuse16(G);
    { const int f = htp_fd_fuse(G); nep += f; ncpu -= f; }  /* FastDepth NHWC variant: relu6 epilogue (htp_fd.c) */                               /* fp16 HMX variant: model-level passes (src/htp_fuse16.c) */
    /* layer norm into the fp16 HMX linear's epilogue (opt-in kind): a linear with a fused residual add whose output
     * T (M <= 64 rows of N <= 512, N % 64 == 0: one epilogue panel holds whole rows) is the input of a layer_norm
     * over the same rows also writes the norm's output (out1); the norm op is skipped. Same arithmetic as the HVX norm
     * (dsp/mbhtp_f16.c ln_row). HTP_LNFUSE=0 disables. */
    int nln = 0;
    if (!getenv("HTP_NOFUSE") && !(getenv("HTP_LNFUSE") && !atoi(getenv("HTP_LNFUSE"))))
        for (int i = 0; i < g->n_ops; i++) {
            mbh_op *t = &G->tab[i];
            if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || !(t->flags & MBH_F_ADD) || t->ip[16] || (t->flags & MBH_F_LN) ||
                t->M > 64 || t->N > 512 || (t->N & 63))
                continue;
            int T = -1;
            for (int j = i + 1; j < g->n_ops && T < 0; j++)
                if (G->oi[j].npu == 2 && g->ops[j].nout == 1 && htp_off(G, g->ops[j].out[0]) == t->out0) T = g->ops[j].out[0];
            if (T < 0) continue;
            int L = -1;
            for (int j = i + 1; j < g->n_ops; j++) {
                const mbh_op *n = &G->tab[j];
                if (g->ops[j].kind != K_LAYER_NORM || G->oi[j].npu != 1 || n->kind != MBH_LNORM || g->ops[j].in[0] != T) continue;
                if ((n->flags & (MBH_F_IN16 | MBH_F_OUT16)) != (MBH_F_IN16 | MBH_F_OUT16) || n->ip[9] || n->ip[1] != t->M ||
                    n->ip[2] != t->N || n->ip[3] != t->N || n->ip[6] != t->N)
                    continue;
                L = j;
                break;
            }
            if (L < 0) continue;
            const mbh_op *n = &G->tab[L];
            t->flags |= MBH_F_LN;
            t->out1 = n->out0;
            t->ip[20] = (int32_t)n->cs;
            t->ip[21] = (n->flags & MBH_F_BIAS) ? (n->ip[8] & 3) : 3;
            t->fp[4] = n->fp[1];
            G->tab[L].kind = MBH_NONE; G->oi[L].npu = 2; G->oi[L].impl = "fused";
            G->oi[i].impl = "hmx16_lin+add+ln";
            nln++;
        }
    if (nln && getenv("HTP_VERBOSE")) printf("HTP_LNFUSE %s fused=%d\n", G->tag, nln);
    /* fp16 HMX linear outputs read by several NPU ops, the last more than 8 ops later (the student's condition memory
     * read by every cross-attention k / v): MBH_F_PIN keeps the forwarded VTCM copy (dsp/mbhtp_pf.c) */
    int npin = 0;
    /* vq-lang-gd: off under HTP_REUSE (the reader scan matches arena offsets, which tensors share on the reused layout:
     * the two prepare passes would decide differently) */
    for (int i = 0; i < g->n_ops && !(getenv("HTP_REUSE") && atoi(getenv("HTP_REUSE")) > 0); i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_LIN16 || t->M > 64 || (uint32_t)t->N * 2 * ((t->M + 31) & ~31) > (32u << 10)) continue;
        int nr = 0, last = i;
        for (int j = i + 1; j < g->n_ops; j++) {
            const mbh_op *c = &G->tab[j];
            if (G->oi[j].npu != 1) continue;
            if (c->in0 == t->out0 || c->in1 == t->out0 || c->in2 == t->out0) { nr++; last = j; }
        }
        if (nr >= 2 && last - i > 8) { t->flags |= MBH_F_PIN; npin++; }
    }
    if (npin && getenv("HTP_VERBOSE")) printf("HTP_PIN %s linears=%d\n", G->tag, npin);
    /* opt-in cross-op weight prefetch (fp16 HMX variant, dsp/mbhtp_pf.c): decode-like graphs only (every fp16 HMX
     * linear has M <= 64 rows, no fp16 HMX conv), so the kernels fit in VTCM minus the ring; linears whose packed
     * weights fit half the ring are marked MBH_F_WPF. HTP_WPF=0 disables, HTP_WPF_KB sets the ring (default 4 MB); both also per graph
     * (HTP_WPF_<tag>, HTP_WPF_KB_<tag>: htp_genv). */
    int nwpf = 0;
    G->wpf_kb = 0;
    const char *wpf_on = htp_genv(G, "HTP_WPF"), *wpf_kb = htp_genv(G, "HTP_WPF_KB");
    if (getenv("HTP_F16HMX") && atoi(getenv("HTP_F16HMX")) && !(wpf_on && !atoi(wpf_on))) {
        const uint32_t kb = wpf_kb ? (uint32_t)atoi(wpf_kb) & ~3u : 4096;
        int ok = kb >= 512;
        for (int i = 0; i < g->n_ops && ok; i++)
            if (G->oi[i].npu == 1 && ((G->tab[i].kind == MBH_LIN16 && G->tab[i].M > 64) || G->tab[i].kind == MBH_CONV16)) ok = 0;
        for (int i = 0; i < g->n_ops && ok; i++) {
            mbh_op *t = &G->tab[i];
            if (G->oi[i].npu != 1 || t->kind != MBH_LIN16) continue;
            const uint32_t sz = (((uint32_t)t->nt * 256 + 4095) & ~4095u) + (uint32_t)t->nt * t->kt * 2048u;
            if (sz > (kb << 10) / 2) continue;
            t->flags |= MBH_F_WPF;
            nwpf++;
        }
        if (nwpf) G->wpf_kb = kb | (getenv("HTP_HANDOFF") && !atoi(getenv("HTP_HANDOFF")) ? 0x80000000u : 0) |
                              (getenv("HTP_FWD") && !atoi(getenv("HTP_FWD")) ? 0x40000000u : 0);
    }
    /* idle-opt guard (2026-12-02): output handoff + fused HMX attention + a WPF-range fp16 HMX linear on the general
     * kernel (M > 32: mbh_lin16, not the student's mbh_lin16s) gave nondeterministic outputs (SmolVLA step: rel-L2 1-5 %,
     * byte-identical with HTP_HANDOFF=0 or HTP_NOATT=1); such graphs run without handoff. Graphs without that
     * combination (every deployed student: M <= 32) are unchanged. HTP_HANDOFF_FORCE=1 skips the guard (repro only). */
    if (nwpf && !(G->wpf_kb & 0x80000000u) && !(getenv("HTP_HANDOFF_FORCE") && atoi(getenv("HTP_HANDOFF_FORCE")))) {
        int att = 0, big = 0;
        for (int i = 0; i < g->n_ops; i++) {
            if (G->oi[i].npu != 1) continue;
            if (G->oi[i].impl && !strncmp(G->oi[i].impl, "hmx16_attn", 10)) att = 1;
            if (G->tab[i].kind == MBH_LIN16 && G->tab[i].M > 32) big = 1;
        }
        if (att && big) {
            G->wpf_kb |= 0x80000000u;
            if (getenv("HTP_VERBOSE")) printf("HTP_WPF_GUARD %s handoff off (fused HMX attention + M > 32 linears)\n", G->tag);
        }
    }
    /* vq-stairs-port guard (2026-12-02): the opt-in HVX elu / relu6 glue (HTP_ELU=1, ewise1 opcodes 20 / 15) reading a
     * WPF linear's output while output handoff is on gave stale activations (stairs teacher MLP: every 2nd record = the
     * previous record's action, nondeterministic on some graphs; byte-identical to HTP_ELU=0 with HTP_HANDOFF=0 or
     * HTP_WPF=0): such graphs run without handoff. Without HTP_ELU=1 these ops are never on the NPU, so every other
     * graph is unchanged. HTP_HANDOFF_FORCE=1 skips the guard (repro only). */
    if (nwpf && !(G->wpf_kb & 0x80000000u) && !(getenv("HTP_HANDOFF_FORCE") && atoi(getenv("HTP_HANDOFF_FORCE")))) {
        for (int i = 0; i < g->n_ops; i++) {
            const k3_op *op = &g->ops[i];
            if (G->oi[i].npu == 1 && op->kind == K_EWISE1 && (op->ip[0] == 20 || op->ip[0] == 15)) {
                G->wpf_kb |= 0x80000000u;
                if (getenv("HTP_VERBOSE")) printf("HTP_WPF_GUARD %s handoff off (HVX elu / relu6 glue, HTP_ELU)\n", G->tag);
                break;
            }
        }
    }
    if (nwpf) G->wpf_kb |= htp_tf_wpf_bits(G);                  /* src/htp_tf.c: prefetch start offset (bits 16-23) */
    if (nwpf && getenv("HTP_VERBOSE")) printf("HTP_WPF %s linears=%d ring_kb=%u\n", G->tag, nwpf, G->wpf_kb);
    int nci1 = 0, nqf = 0;
    for (int j = 0; j < g->n_ops; j++) {
        mbh_op *t = &G->tab[j];
        if (G->oi[j].npu != 1 || t->kind != MBH_LINEAR || !(t->flags & MBH_F_QFUSE)) continue;
        const float *ci = (const float *)(G->arena + t->in1);
        int one = 1;
        for (int k = 0; k < t->K && one; k++) one = ci[k] == 1.0f;
        nqf++;
        nci1 += one;
    }
    if (getenv("HTP_VERBOSE")) printf("HTP_CI1 %s qfused_linears=%d col_inv_all_one=%d\n", G->tag, nqf, nci1);
    G->nfallback = ncpu;
    if (g_dry) return;                                   /* HTP_REUSE dry pass: decisions and offsets only */
    if (g_snap && !htp_reuse_same(G, g_snap)) { g_mismatch = 1; return; }
    G->slot = g_nslot++;
    if (g_ut_buf) {                                     /* vq-unittrace: graphs named in the dump; slot 14 is the buffer */
        if (G->slot >= UT_SLOT) DIE("HTP_UNITTRACE: graph slot %d collides with the trace buffer slot %d", G->slot, UT_SLOT);
        if (g_ut_ng < 64) g_ut_g[g_ut_ng++] = G;
    }
    int e = fastrpc_mmap(CDSP_DOMAIN_ID, G->afd, G->arena, 0, G->asize, FASTRPC_MAP_FD);
    if (e) DIE("fastrpc_mmap failed 0x%x (size %zu)", e, G->asize);
    int64 va = 0;
    e = mbhtp_map(H, G->slot, G->afd, (unsigned)G->asize, &va, 1);
    if (e) DIE("mbhtp_map failed 0x%x", e);
    G->nfallback = ncpu;
    printf("HTP_PREPARE %s ops=%d npu=%d cpu=%d%s%s fused_quant=%d fused_i2c=%d fused_epi=%d fused_attn=%d arena_MB=%.1f prep_ms=%.0f\n", G->tag, g->n_ops, nnpu, ncpu,
           ncpu ? " cpu_kinds=" : "", miss, nfused, ni2c, nep, natt, G->asize / 1048576.0, htp_now_ms() - t0);
    htp_hoist_plan(G);                                   /* vq-dlm-resident: HTP_HOIST=1 only */
}

void htp_set_input(htp_graph *G, int i, const void *src)
{
    int id = G->g.inputs[i];
    memcpy(G->g.t[id].data, src, htp_tbytes(G, id));
}
void htp_get_output(htp_graph *G, int i, void *dst)
{
    int id = G->g.outputs[i];
    memcpy(dst, G->g.t[id].data, htp_tbytes(G, id));
}

uint64_t htp_dsp_ticks;
long htp_nmsg;
static int g_mb_skipped;                              /* r4-stu: the in-flight message was sent without its doorbell */
static mbh_msg g_mb_pending;
static int g_infl_mb;                                 /* r6-hang: the in-flight messages went through the mailbox */
static mbh_msg g_mb_sent;                             /* r6-hang: the last message sent (timeout diagnosis) */
long htp_mb_recovered;                                /* r6-hang: HTP_MBRECOVER=1 timeouts that the re-rung doorbell answered */
/* r6-hang (C595): HTP_MBPART=0 sends partial ranges (range splits, per-op ranges, CPU-fallback breaks) on the plain
 * dspqueue path (cmd 1, response on the dspqueue), the interim scoping; default 1 = the mailbox as for whole-graph ranges
 * (safe with the DSP-side fix in dq_take; per-op ranges of the student: 0.93 ms per step on the mailbox vs 1.27 queued /
 * 7.5 unqueued on the dspqueue) */
static int htp_mbpart(void)
{
    static int v = -1;
    if (v < 0) v = getenv("HTP_MBPART") ? atoi(getenv("HTP_MBPART")) != 0 : 1;
    return v;
}
static void dsp_state_dump(uint64_t now);
/* r6-hang: what the host sees when a mailbox wait times out (message, response, deadline, executor state block with
 * HTP_MBDIAG=1, the range's op stamps, a stray dspqueue response) */
static void mbx_dump(void)
{
    const volatile mbh_msg *x = (const volatile mbh_msg *)g_mbx;
    const volatile mbh_rsp *r = (const volatile mbh_rsp *)(g_mbx + MBH_MB_RSP);
    uint64_t now;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
    const uint64_t dl = *(volatile uint64_t *)(g_mbx + MBH_MB_DL);
    fprintf(stderr, "htp: MBDUMP sent cmd=%u seq=%u i0=%u i1=%u pad=0x%x skipped=%d | mbx cmd=%u seq=%u i0=%u i1=%u pad=0x%x | rsp seq=%u status=0x%x t0=%+.1fus t1=%+.1fus | dl=%+.1fus\n",
            g_mb_sent.cmd, g_mb_sent.seq, g_mb_sent.i0, g_mb_sent.i1, g_mb_sent.pad, g_mb_skipped, x->cmd, x->seq, x->i0, x->i1, x->pad,
            r->seq, r->status, ((double)(int64_t)(r->t0 - now)) / 19.2, ((double)(int64_t)(r->t1 - now)) / 19.2, ((double)(int64_t)(dl - now)) / 19.2);
    const volatile mbh_mbst *st = (const volatile mbh_mbst *)(g_mbx + MBH_MB_ST);
    fprintf(stderr, "htp: MBST where=%u wseq=%u mb_last=%u jhead=%u jtail=%u mb_seen=%u n_mb=%u n_db=%u n_drop=%u n_cmd1=%u n_sleep=%u n_take=%u t=%+.1fus\n",
            st->where, st->wseq, st->mb_last, st->jhead, st->jtail, st->mb_seen, st->n_mb, st->n_db, st->n_drop, st->n_cmd1, st->n_sleep,
            st->n_take, ((double)(int64_t)(st->t - now)) / 19.2);
    if (g_last && g_last->ts)
        for (uint32_t k = g_mb_sent.i0; k < g_mb_sent.i1 && k < (uint32_t)g_last->g.n_ops; k++)
            fprintf(stderr, "htp: MBOP %u %s ts0=%+.1fus ts1=%+.1fus\n", k, htp_kind_name(g_last->g.ops[k].kind),
                    g_last->ts[2 * k] ? ((double)(int64_t)(g_last->ts[2 * k] - now)) / 19.2 : 0.0,
                    g_last->ts[2 * k + 1] ? ((double)(int64_t)(g_last->ts[2 * k + 1] - now)) / 19.2 : 0.0);
    mbh_rsp q;
    uint32_t flags, len, nb;
    struct dspqueue_buffer b[1];
    if (dspqueue_read_noblock(Q, &flags, 1, &nb, b, sizeof q, &len, (uint8_t *)&q) == 0)
        fprintf(stderr, "htp: MBDQ stray dspqueue response seq=%u status=0x%x\n", q.seq, q.status);
    dsp_state_dump(now);
}
static void dsp_state_dump(uint64_t now)
{
    uint32_t w[32] = {0};
    int64_t s1[1];
    const int e = mbhtp_test(H, 99, (const unsigned char *)w, 4, (unsigned char *)w, 128, (int64 *)s1, 1);
    uint64_t dn;
    memcpy(&dn, &w[22], 8);
    fprintf(stderr, "htp: DSPST e=0x%x where=%u wseq=%u mb_last=%u jhead=%u jtail=%u mb_seen=%u n_mb=%u n_db=%u n_drop=%u n_cmd1=%u n_sleep=%u n_take=%u "
            "dq_stage=%u/%u dq_n=%u/%u jsem=%u jdone=%u tailjob=%u/%u/%u exec_up=%u rr_stage=%u dq_more=%u dq_drop=%u dsp_now-host_now=%+.1fus\n",
            e, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[16], w[17], w[18], w[19], w[20], w[21],
            w[24], w[25], w[26], w[27], w[28], w[29], w[30], ((double)(int64_t)(dn - now)) / 19.2);
}
static void wait_mbx(void)
{
    const volatile mbh_rsp *r = (const volatile mbh_rsp *)(g_mbx + MBH_MB_RSP);
    const double t0 = htp_now_ms(), lim = getenv("HTP_TIMEOUT_MS") ? atof(getenv("HTP_TIMEOUT_MS")) : 20000.0;
    long spins = 0;
    int recov = 0;
    while (r->seq != g_seq) {
        if (g_mb_skipped && (spins & 1023) == 0 && htp_now_ms() - t0 > 5.0) {    /* safety net: ring the doorbell */
            g_mb_skipped = 0;
            dspqueue_write(Q, 0, 0, NULL, sizeof g_mb_pending, (const uint8_t *)&g_mb_pending, 1000000);
        }
        if ((++spins & 1023) == 0 && htp_now_ms() - t0 > lim) {
            mbx_dump();
            /* r6-hang diagnosis: HTP_MBRECOVER=1 rings the doorbell again once (the message is still in the mailbox) and
             * waits another timeout; an answer means the executor was alive and had not seen the message */
            if (!recov && getenv("HTP_MBRECOVER") && atoi(getenv("HTP_MBRECOVER"))) {
                recov = 1;
                dspqueue_write(Q, 0, 0, NULL, sizeof g_mb_sent, (const uint8_t *)&g_mb_sent, 1000000);
                fprintf(stderr, "htp: MBRECOVER doorbell re-rung for seq %u\n", g_seq);
                spins = 0;
                while (r->seq != g_seq && htp_now_ms() - t0 < 2 * lim) { }
                if (r->seq == g_seq) { htp_mb_recovered++; fprintf(stderr, "htp: MBRECOVER answered after %.1f ms\n", htp_now_ms() - t0); break; }
                mbx_dump();
            }
            if (g_last)
                for (int k = 0; k < g_last->g.n_ops; k++)
                    if (g_last->ts[2 * k] && !g_last->ts[2 * k + 1])
                        fprintf(stderr, "htp: op %d (%s) started and did not finish\n", k, k3_kind_names[g_last->g.ops[k].kind]);
            DIE("DSP range timed out after %.0f ms (graph %s, mailbox seq %u)", lim, g_last ? g_last->tag : "?", g_seq);
        }
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (r->status) DIE("DSP range failed status %d (seq %u)", (int)r->status, r->seq);
    if (g_last) g_last->hard += r->hard;
    htp_last_range_us = (double)(r->t1 - r->t0) / 19.2;
    { uint64_t c; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(c)); htp_last_stamps[2] = r->t0; htp_last_stamps[3] = r->t1; htp_last_stamps[4] = c; }
    htp_dsp_ticks += r->t1 - r->t0;
    htp_nmsg++;
    g_inflight--;
}
static void wait_one(void)
{
    if (g_infl_mb) { wait_mbx(); return; }
    mbh_rsp r;
    uint32_t flags, len, nb;
    struct dspqueue_buffer b[1];
    int e;
    const double t0 = htp_now_ms(), lim = getenv("HTP_TIMEOUT_MS") ? atof(getenv("HTP_TIMEOUT_MS")) : 20000.0;
    long spins = 0;
    do {
        e = dspqueue_read_noblock(Q, &flags, 1, &nb, b, sizeof r, &len, (uint8_t *)&r);
        if (e == AEE_EWOULDBLOCK && (++spins & 1023) == 0 && htp_now_ms() - t0 > lim)
        {
            if (g_last)
                for (int k = 0; k < g_last->g.n_ops; k++)
                    if (g_last->ts[2 * k] && !g_last->ts[2 * k + 1])
                        fprintf(stderr, "htp: op %d (%s) started and did not finish\n", k, htp_kind_name(g_last->g.ops[k].kind));
            { uint64_t now; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now)); dsp_state_dump(now); }   /* r6-hang */
            DIE("DSP range timed out after %.0f ms (graph %s, last message seq %u)", lim, g_last ? g_last->tag : "?", g_seq);
        }
    } while (e == AEE_EWOULDBLOCK);
    if (e) DIE("dspqueue_read failed 0x%x", e);
    if (r.status) DIE("DSP range failed status %d (seq %u)", (int)r.status, r.seq);
    if (g_last) g_last->hard += r.hard;
    htp_dsp_ticks += r.t1 - r.t0;           /* ovh probe: DSP-side span of every range (qtimer, 19.2 MHz) */
    htp_nmsg++;
    htp_last_range_us = (double)(r.t1 - r.t0) / 19.2;
    { uint64_t c; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(c)); htp_last_stamps[2] = r.t0; htp_last_stamps[3] = r.t1; htp_last_stamps[4] = c; }
    g_inflight--;
}

void htp_finish(void)
{
    while (g_inflight > 0) wait_one();
}

static void send_range(htp_graph *G, int i0, int i1)
{
    /* r5-stu: the student fast paths and mailbox-only dispatch apply to whole-graph ranges only; a partial range (range
     * splits, per-op ranges, CPU-fallback breaks) carries pad bit 29 (fast paths off on the DSP) and rings the doorbell.
     * r6-hang (C595 interim scoping, now opt-in): with HTP_MBPART=0 a partial range goes through the plain dspqueue path
     * (no mailbox message, response on the dspqueue) */
    const int whole = i0 == 0 && i1 == G->g.n_ops;
    const int mb = g_mbx && (whole || htp_mbpart());
    if (g_last != G || (g_inflight && (mb || g_infl_mb))) htp_finish();      /* the mailbox holds one message */
    mbh_msg m = {mb ? 2u : 1u, (uint32_t)G->slot, G->tab_run, G->ts_off, (uint32_t)i0, (uint32_t)i1, ++g_seq, G->wpf_kb | (whole ? 0u : 0x20000000u)};
    g_last = G;
    g_infl_mb = mb;
    g_mb_sent = m;
    if (mb) {
        volatile mbh_msg *x = (volatile mbh_msg *)g_mbx;
        x->cmd = m.cmd; x->slot = m.slot; x->tab_off = m.tab_off; x->ts_off = m.ts_off; x->i0 = m.i0; x->i1 = m.i1; x->pad = m.pad;
        __atomic_store_n(&((mbh_msg *)g_mbx)->seq, m.seq, __ATOMIC_RELEASE);
        __asm__ volatile("dmb sy" ::: "memory");
    }
    { uint64_t c; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(c)); htp_last_stamps[0] = c; }
    /* r4-stu HTP_MBONLY=1 (opt-in): no dspqueue doorbell while the executor is committed to polling the mailbox (its
     * published deadline MBH_MB_DL is > 200 us ahead; the message store above is ordered before this load). Without
     * the doorbell's DSP-side packet handling the step range is ~50 us shorter on every other step (REPORT r4-stu).
     * Safety net: wait_mbx sends the doorbell after 5 ms without an answer. */
    const int mbonly = htp_mbonly();
    g_mb_skipped = 0;
    if (mbonly && mb && whole) {
        const uint64_t dl = *(volatile uint64_t *)((uint8_t *)g_mbx + MBH_MB_DL), now = htp_last_stamps[0];
        if (now + 3840 < dl) { g_mb_skipped = 1; g_mb_pending = m; htp_last_stamps[1] = now; g_inflight++; return; }
    }
    int e = dspqueue_write(Q, 0, 0, NULL, sizeof m, (const uint8_t *)&m, 1000000);
    if (e) DIE("dspqueue_write failed 0x%x", e);
    { uint64_t c; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(c)); htp_last_stamps[1] = c; }
    g_inflight++;
}

/* ovh probe: early wakeup packet to the DSP (dspqueue_write_early_wakeup_noblock) */
void htp_early_wakeup(uint32_t us) { dspqueue_write_early_wakeup_noblock(Q, us, 0); }
/* wake scheme: pre-wake packet (cmd 3, no response): the DSP executor polls until release, and opens the worker spin
 * window lead us before it (absolute 19.2 MHz counter time, the DSP qtimer runs on the same counter) for lead + window */
static void htp_prewake(uint32_t us, uint32_t lead)
{
    static int win = -1;
    if (win < 0) win = getenv("HTP_WAKE_US") ? atoi(getenv("HTP_WAKE_US")) : 100;
    uint64_t c;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(c));
    const uint64_t at = c + (uint64_t)(us > lead ? us - lead : 0) * 192 / 10;
    mbh_msg m = {3u, 0, (uint32_t)at, (uint32_t)(at >> 32), lead + (uint32_t)win, 0, 0, 0};
    if (dspqueue_write_noblock(Q, 0, 0, NULL, sizeof m, (const uint8_t *)&m)) htp_early_wakeup(us);
}
/* Q351 default: wait for a time-triggered release at t_ms (htp_now_ms clock); HTP_EWAKE_US us before it (default 1000;
 * < 0 = off) the DSP gets an early-wakeup packet so the executor is awake and polling when the job arrives */
void htp_wait_release(double t_ms)
{
    static int ew = -2;
    if (ew == -2) ew = getenv("HTP_EWAKE_US") ? atoi(getenv("HTP_EWAKE_US")) : 1000;
    double now = htp_now_ms();
    if (ew > 0 && t_ms - ew / 1000.0 > now) {
        usleep((useconds_t)((t_ms - ew / 1000.0 - now) * 1000));
        if (htp_power_mode & 0x8000) htp_prewake((uint32_t)ew, getenv("HTP_WAKE_LEAD_US") ? (uint32_t)atoi(getenv("HTP_WAKE_LEAD_US")) : 50);
        else htp_early_wakeup((uint32_t)ew);
        now = htp_now_ms();
    }
    if (t_ms > now) usleep((useconds_t)((t_ms - now) * 1000));
}
/* ovh probe: one dspqueue message for an empty range (the dispatch floor of the htp kind) */
void htp_enqueue_empty(htp_graph *G) { send_range(G, 0, 0); }

void htp_enqueue_ops(htp_graph *G, int i0, int i1)
{
    k3_graph *g = &G->g;
    for (int i = i0; i < i1;) {
        if (G->oi[i].npu) {
            int j = i;
            while (j < i1 && G->oi[j].npu) j++;
            send_range(G, i, j);
            if (htp_prof) {
                htp_finish();
                for (int k = i; k < j; k++) G->prof_ms[k] += (double)(G->ts[2 * k + 1] - G->ts[2 * k]) / 19200.0;
            }
            i = j;
        } else {
            htp_finish();
            double t0 = htp_prof ? htp_now_ms() : 0;
            if (g->ops[i].kind != K_VIEW) htp_ref_run(G, i);
            if (htp_prof) G->prof_ms[i] += htp_now_ms() - t0;
            i++;
        }
    }
}
