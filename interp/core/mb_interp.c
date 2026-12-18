/* plan interpreter: loader, executor, thread pool and the command-line driver.
 *
 *   mb-interp run   G.plan G.wblob G.cblob [opts] --in in.bin [--out out.bin]
 *   mb-interp feed  G.plan G.wblob G.cblob [opts] --feed feed.bin --dump dump.bin   (every op on the reference
 *              walk's inputs: the isolation gate)
 *   mb-interp chunk V.plan V.wblob V.cblob P.plan P.wblob P.cblob S.plan S.wblob S.cblob [opts]
 *              --obs obs.bin --temb temb.bin --steps 5 [--out actions.bin]       (SmolVLA chunk)
 * opts: --cpus LIST (first = the calling thread) --backend ref|a100|x100 --iters N --warm N --prof
 *       --opt-mask HEX (kinds that may use optimised kernels; default all) --check (each optimised
 *       int8 op is re-run with the reference kernel on the same inputs and compared byte for byte)
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "mb_interp.h"
int k3_frm_once = -1, k3_frm_a100 = 0;
#include "mb_placement.h"
#if defined(__linux__)
#include <limits.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

const char *mbpi_kind_names[K_NKINDS] = {
    "view", "strided_copy", "catn", "ewise1", "ewise2", "mul_scalar", "add", "softmax", "layer_norm",
    "rms_norm", "rope_half", "silu_mul", "gelu_exact", "linear", "bmm_strided", "conv2d", "index_select",
    "quantize_rows_s8", "linear_dq_s8", "linear3_dq_s8", "linear_dq_add_s8", "gelu", "ewise_scalar",
    "silu", "relu", "matmul", "layer_norm_noaffine", "attention", "softmax_dim", "mean_dim", "sum_dim",
    "softplus", "tanh", "mul", "sdpa", "conv_transpose2d", "sigmoid", "im2col",
    "cast", "maxpool2d", "upsample_nearest", "gather", "conv2d_grouped", "cumsum", "strided_scatter", "reduce",
    "topk", "row_gather", "msda", "wattn",
    "conv_s8", "map_s8", "cat_s8", "add_s8", "maxpool_s8", "ups_s8", "qin_s8", "dq_s8", "q8"};

int mbpi_backend = BK_REF;
int k3_opt_mask = -1;
static int g_check = 0;
static void hio_report(void)          /* consolidated: idle-opt --hio-check (was --hime-check of the K1 / VENTUNO line) */
{
    extern long k3_hio_bad, k3_hio_nchk;
    printf("HIO_CHECK checked=%ld mismatches=%ld\n", k3_hio_nchk, k3_hio_bad);
}
int k3_check_on;                       /* --check, for kernels that skip writing fused intermediates */

uint64_t mbpi_host_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

/* ---- pools ---------------------------------------------------------------- */
/* One pool per cluster. Pool 0's worker 0 is the main thread; pool 1 (--cpus2) has a leader thread of
 * its own that runs whole ops posted by the main thread (mbpi_remote). Every thread is placed on its CPU
 * before it builds any frame with RVV spill slots and never migrates. mbpi_parallel splits over the pool
 * of the calling thread. Dispatch: --pool 0 dynamic (shared atomic counter), --pool 1 static contiguous
 * split with per-worker done words in their own cache lines. */
#define MAXW 16
int mbpi_pool_mode = 0, mbpi_pool2_mode = 0;   /* --pool (pool 0), --pool2 (pool 1) */
typedef struct mbpi_pool {
    int nw, id, mode;               /* mode: 0 dynamic, 1 static split, 2 (k1-vipl hybrid) static for forks of n == nw
                                       (one unit per worker: BLIS-style barrier kernels) and dynamic otherwise */
    int fst;                        /* the current fork's split (1 static), published with gen */
    /* mode 3 (k1-vipl): contiguous slices with stealing: worker w owns [n w / nw, n (w + 1) / nw) and claims grain units from
     * its front; a worker done with its own slice claims from the other slices' fronts (each unit runs once) */
    struct { _Atomic int64_t next; int64_t end; char pad[48]; } __attribute__((aligned(64))) sl[MAXW];
    int cpus[MAXW];
    pthread_t th[MAXW];
    _Atomic uint64_t gen __attribute__((aligned(64)));
    _Atomic int64_t next __attribute__((aligned(64)));
    _Atomic int done __attribute__((aligned(64)));
    _Atomic int stop;
    int64_t n, grain;
    mbpi_range_fn fn;
    void *ctx;
    struct { _Atomic uint64_t v; char pad[56]; } __attribute__((aligned(64))) wdone[MAXW];
    /* remote ops (pool 1 leader) */
    _Atomic uint64_t rseq __attribute__((aligned(64)));
    _Atomic uint64_t rdone __attribute__((aligned(64)));
    void (*rfn)(void *);
    void *rarg;
    /* --pool-block 1 (vsros_sweep A19): futex words for blocking idle / completion waits */
    _Atomic uint32_t fgen __attribute__((aligned(64)));
    _Atomic int nsleep;
    _Atomic uint32_t fdone __attribute__((aligned(64)));
    _Atomic int msleep;
} mbpi_pool;
static mbpi_pool g_pool[2];
static __thread mbpi_pool *tp = &g_pool[0];
static int g_npools = 1;

static void run_static(mbpi_pool *P, int wid)
{
    const int64_t n = P->n, nw = P->nw;
    const int64_t u0 = n * wid / nw, u1 = n * (wid + 1) / nw;
    if (u1 > u0) P->fn(P->ctx, u0, u1, wid);
}

static void run_steal(mbpi_pool *P, int wid)
{
    for (int k = 0; k < P->nw; k++) {
        const int v = (wid + k) % P->nw;
        for (;;) {
            const int64_t u = atomic_fetch_add_explicit(&P->sl[v].next, P->grain, memory_order_relaxed);
            if (u >= P->sl[v].end) break;
            P->fn(P->ctx, u, u + P->grain < P->sl[v].end ? u + P->grain : P->sl[v].end, wid);
        }
    }
}
static void run_units(mbpi_pool *P, int wid)
{
    if (P->mode == 3) { run_steal(P, wid); return; }
    for (;;) {
        int64_t u = atomic_fetch_add_explicit(&P->next, P->grain, memory_order_relaxed);
        if (u >= P->n) break;
        int64_t e = u + P->grain < P->n ? u + P->grain : P->n;
        P->fn(P->ctx, u, e, wid);
    }
}

static uint64_t g_spin_max = 1ull << 22;   /* --spin-log2 N: spins before an idle worker sleeps */
/* --pool-block 1 (vsros_sweep A19): pool 0's idle workers and the master's completion wait use the legacy interpreter walker's
 * wait policy (mb_interp_mm.c wait_done): spin at most --pool-spin-us (default 20 us), then a futex wait (register, re-check,
 * sleep; 2 ms safety timeout), and the publisher wakes registered sleepers. Default 0: the spinning pool as before. */
int mbpi_pool_block = 0;
static int64_t g_pool_spin_ns = 20000;
static void pfx_wait(_Atomic uint32_t *w, uint32_t v)
{
    struct timespec ts = {0, 2000000};
    syscall(SYS_futex, w, FUTEX_WAIT_PRIVATE, v, &ts, NULL, 0);
}
static void pfx_wake(_Atomic uint32_t *w) { syscall(SYS_futex, w, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0); }
/* blocking wait until *g != seen (or stop); returns the new value in *gnow */
static void block_wait(mbpi_pool *P, uint64_t seen, uint64_t *gnow)
{
    const uint64_t t0 = mbpi_host_ns();
    while (mbpi_host_ns() - t0 < (uint64_t)g_pool_spin_ns)
        if ((*gnow = atomic_load_explicit(&P->gen, memory_order_acquire)) != seen) return;
    atomic_fetch_add_explicit(&P->nsleep, 1, memory_order_seq_cst);
    for (;;) {
        const uint32_t v = atomic_load_explicit(&P->fgen, memory_order_seq_cst);
        if ((*gnow = atomic_load_explicit(&P->gen, memory_order_seq_cst)) != seen) break;
        if (atomic_load_explicit(&P->stop, memory_order_relaxed)) { *gnow = seen; break; }
        pfx_wait(&P->fgen, v);
    }
    atomic_fetch_sub_explicit(&P->nsleep, 1, memory_order_seq_cst);
}
static void block_publish(mbpi_pool *P)
{
    atomic_fetch_add_explicit(&P->fgen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&P->nsleep, memory_order_seq_cst) > 0) pfx_wake(&P->fgen);
}
static void block_done(mbpi_pool *P)
{
    atomic_fetch_add_explicit(&P->fdone, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&P->msleep, memory_order_seq_cst) > 0) pfx_wake(&P->fdone);
}
/* master: wait until cond(P) holds (bounded spin, then futex on fdone) */
static void block_master(mbpi_pool *P, int (*cond)(mbpi_pool *, uint64_t), uint64_t arg)
{
    const uint64_t t0 = mbpi_host_ns();
    while (mbpi_host_ns() - t0 < (uint64_t)g_pool_spin_ns)
        if (cond(P, arg)) return;
    atomic_fetch_add_explicit(&P->msleep, 1, memory_order_seq_cst);
    for (;;) {
        const uint32_t v = atomic_load_explicit(&P->fdone, memory_order_seq_cst);
        if (cond(P, arg)) break;
        pfx_wait(&P->fdone, v);
    }
    atomic_fetch_sub_explicit(&P->msleep, 1, memory_order_seq_cst);
}
static int cond_static(mbpi_pool *P, uint64_t gen)
{
    for (int w = 1; w < P->nw; w++)
        if (atomic_load_explicit(&P->wdone[w].v, memory_order_acquire) != gen) return 0;
    return 1;
}
static int cond_dyn(mbpi_pool *P, uint64_t unused)
{
    (void)unused;
    return atomic_load_explicit(&P->done, memory_order_acquire) >= P->nw - 1;
}
static void spin_wait(_Atomic uint64_t *w, uint64_t seen, _Atomic int *stop, uint64_t *gnow)
{
    uint64_t spins = 0;
    while ((*gnow = atomic_load_explicit(w, memory_order_acquire)) == seen) {
        if (stop && atomic_load_explicit(stop, memory_order_relaxed)) { *gnow = seen; return; }
        if (++spins > g_spin_max) {
            struct timespec ts = {0, 20000};
            nanosleep(&ts, NULL);
        }
    }
}

typedef struct { mbpi_pool *P; int wid; } warg;
static void *worker(void *arg)
{
    warg a = *(warg *)arg;
    free(arg);
    mbpi_pool *P = a.P;
    const int wid = a.wid;
    if (mb_place_current_thread(P->cpus[wid])) {
        fprintf(stderr, "mb-interp: worker %d could not be placed on cpu %d\n", wid, P->cpus[wid]);
        exit(4);
    }
    tp = P;
    uint64_t seen = 0, gnow;
    const int blk = mbpi_pool_block && P == &g_pool[0];
    for (;;) {
        if (blk) block_wait(P, seen, &gnow);
        else spin_wait(&P->gen, seen, &P->stop, &gnow);
        if (gnow == seen) return NULL;              /* stop */
        seen = gnow;
        if (P->fst) {
            run_static(P, wid);
            atomic_store_explicit(&P->wdone[wid].v, gnow, memory_order_release);
        } else {
            run_units(P, wid);
            atomic_fetch_add_explicit(&P->done, 1, memory_order_release);
        }
        if (blk) block_done(P);
    }
}

static void spawn_workers(mbpi_pool *P)
{
    for (int i = 1; i < P->nw; i++) {
        warg *a = malloc(sizeof *a);
        a->P = P;
        a->wid = i;
        pthread_create(&P->th[i], NULL, worker, a);
    }
}

/* (hw-suite H17, opt-in) one pool for several models of one process (the composed tuned ROS 2 node, ros2_chain --compose):
 * with mbpi_pool_keep = 1 the first mbpi_pool_start spawns pool 0 and later calls keep it (same workers, same CPUs), and
 * mbpi_pool_stop leaves it running; mbpi_pool_set_mode switches pool 0's split mode between jobs (each model keeps its own
 * --pool). Default 0: everything exactly as before. */
int mbpi_pool_keep = 0;
static int g_pool_live = 0;
void mbpi_pool_set_mode(int mode) { g_pool[0].mode = mode; }
int mbpi_pool_start(const int *cpus, int n)
{
    if (mbpi_pool_keep && g_pool_live) return 0;
    if (mbpi_pool_keep) g_pool_live = 1;
    mbpi_pool *P = &g_pool[0];
    P->mode = mbpi_pool_mode;
    P->nw = n < 1 ? 1 : (n > MAXW ? MAXW : n);
    for (int i = 0; i < P->nw; i++) P->cpus[i] = cpus ? cpus[i] : -1;
    /* worker 0 (the calling thread) was placed by main before any frame with RVV stack slots was
     * built: see main() */
    spawn_workers(P);
    return 0;
}

/* multi-model walker (mb_interp_mm.c): a thread that runs a dispatch of a team (a gang of walker threads on the
 * dispatch's harts) splits its kernels over that team instead of the classic pools */
__thread void *mbpi_cur_team;
int mbpi_pool_size(void) { return mbpi_cur_team ? mbpi_team_size(mbpi_cur_team) : tp->nw; }
/* every unit of a mbpi_parallel(n == pool size, grain 1) call runs on its own worker, concurrently (static split or a
 * multi-model team): kernels may then synchronise inside the call (the BLIS GEMM's team barriers) */
int mbpi_pool_is_static(void) { extern int mbpi_team_static(void); return mbpi_cur_team ? mbpi_team_static() : tp->mode == 1 || tp->mode == 2 || tp->nw == 1; }
/* (k1-vipl) does a fork hand each worker a contiguous slice of the units (static split, or --pool 3 slices with stealing)?
 * Walker teams: the walker's k3mm_team_contig() when it provides one, else its static flag */
__attribute__((weak)) int k3mm_team_contig(void);
int mbpi_pool_contig(void)
{
    extern int mbpi_team_static(void);
    if (mbpi_cur_team) return k3mm_team_contig ? k3mm_team_contig() : mbpi_team_static();
    return tp->nw > 1 && (tp->mode == 1 || tp->mode == 3);
}

void mbpi_parallel(int64_t n, int64_t grain, mbpi_range_fn fn, void *ctx)
{
    if (mbpi_cur_team) { mbpi_team_parallel(mbpi_cur_team, n, grain, fn, ctx); return; }
    mbpi_pool *P = tp;
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    if (P->nw == 1 || n <= grain) {
        fn(ctx, 0, n, 0);
        return;
    }
    P->n = n;
    P->grain = grain;
    P->fn = fn;
    P->ctx = ctx;
    const int blk = mbpi_pool_block && P == &g_pool[0];
    P->fst = P->mode == 1 || (P->mode == 2 && n == P->nw && grain == 1);
    if (P->fst) {
        const uint64_t gen = atomic_load_explicit(&P->gen, memory_order_relaxed) + 1;
        atomic_store_explicit(&P->gen, gen, memory_order_release);
        if (blk) block_publish(P);
        run_static(P, 0);
        if (blk) { block_master(P, cond_static, gen); return; }
        for (int w = 1; w < P->nw; w++)
            while (atomic_load_explicit(&P->wdone[w].v, memory_order_acquire) != gen) {
            }
        return;
    }
    atomic_store_explicit(&P->next, 0, memory_order_relaxed);
    atomic_store_explicit(&P->done, 0, memory_order_relaxed);
    if (P->mode == 3)
        for (int w = 0; w < P->nw; w++) { atomic_store_explicit(&P->sl[w].next, n * w / P->nw, memory_order_relaxed); P->sl[w].end = n * (w + 1) / P->nw; }
    atomic_fetch_add_explicit(&P->gen, 1, memory_order_release);
    if (blk) block_publish(P);
    run_units(P, 0);
    if (blk) { block_master(P, cond_dyn, 0); return; }
    while (atomic_load_explicit(&P->done, memory_order_acquire) < P->nw - 1) {
    }
}

/* pool 1 leader: runs remote calls (whole ops, prepares) on its cluster */
static void *leader1(void *arg)
{
    (void)arg;
    mbpi_pool *P = &g_pool[1];
    if (mb_place_current_thread(P->cpus[0])) {
        fprintf(stderr, "mb-interp: pool 1 leader could not be placed on cpu %d\n", P->cpus[0]);
        exit(4);
    }
    tp = P;
    spawn_workers(P);
    uint64_t seen = 0, gnow;
    for (;;) {
        spin_wait(&P->rseq, seen, &P->stop, &gnow);
        if (gnow == seen) return NULL;
        seen = gnow;
        P->rfn(P->rarg);
        atomic_store_explicit(&P->rdone, gnow, memory_order_release);
    }
}

int mbpi_pool2_start(const int *cpus, int n)
{
    mbpi_pool *P = &g_pool[1];
    P->id = 1;
    { extern int mbpi_pool2_mode; P->mode = mbpi_pool2_mode; }
    P->nw = n < 1 ? 1 : (n > MAXW ? MAXW : n);
    for (int i = 0; i < P->nw; i++) P->cpus[i] = cpus[i];
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 64u << 20);
    pthread_create(&P->th[0], &at, leader1, NULL);
    g_npools = 2;
    return 0;
}

/* run fn(arg) on pool `pl` (its leader for pool 1) and wait */
void mbpi_remote(int pl, void (*fn)(void *), void *arg)
{
    if (pl == 0 || g_npools < 2 || tp == &g_pool[pl]) { fn(arg); return; }
    mbpi_pool *P = &g_pool[pl];
    P->rfn = fn;
    P->rarg = arg;
    const uint64_t s = atomic_load_explicit(&P->rseq, memory_order_relaxed) + 1;
    atomic_store_explicit(&P->rseq, s, memory_order_release);
    while (atomic_load_explicit(&P->rdone, memory_order_acquire) != s) {
    }
}

void mbpi_pool_stop(void)
{
    if (mbpi_pool_keep) return;   /* (H17) the composed process's shared pool lives until the process exits */
    for (int p = g_npools - 1; p >= 0; p--) {
        mbpi_pool *P = &g_pool[p];
        atomic_store(&P->stop, 1);
        atomic_fetch_add_explicit(&P->fgen, 1, memory_order_seq_cst);
        pfx_wake(&P->fgen);
        for (int i = (p == 0); i < P->nw; i++) pthread_join(P->th[i], NULL);
    }
    g_pool[0].nw = 1;
    g_npools = 1;
}

/* ---- loading -------------------------------------------------------------- */
static void *read_file(const char *path, int64_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "mb-interp: cannot open %s: %s\n", path, strerror(errno));
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    int64_t n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = aligned_alloc(64, (size_t)((n + 63) & ~63ll) + 64);
    if (n && fread(p, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "mb-interp: short read %s\n", path);
        exit(2);
    }
    fclose(f);
    if (size) *size = n;
    return p;
}

/* --wmap 1 (k3-lang; default for llm, off elsewhere): the weight blob is mapped read-only from its file (MAP_PRIVATE)
 * instead of read into an anonymous buffer, so after prepare has built the packed copies the raw pages can be dropped
 * (mbpi_wblob_release: MADV_DONTNEED); any later reader of a raw weight (reference kernels, --check, kernels that use
 * op->wp directly) faults the same bytes back in from the file. Read-only, so an in-place write to a weight traps. */
static int g_wmap;
static void *map_file(const char *path, int64_t *size)
{
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) {
        fprintf(stderr, "mb-interp: cannot open %s: %s\n", path, strerror(errno));
        exit(2);
    }
    *size = st.st_size;
    /* an anonymous read-only reservation one page longer than the file, the file mapped over its start: reads past the
     * end (the read_file buffer has 64 B of padding) see zeros instead of SIGBUS */
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE), len = ((size_t)st.st_size + pg - 1) / pg * pg + pg;
    void *p = mmap(NULL, len, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED && st.st_size) p = mmap(p, (size_t)st.st_size, PROT_READ, MAP_PRIVATE | MAP_FIXED, fd, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "mb-interp: mmap %s: %s\n", path, strerror(errno));
        exit(2);
    }
    close(fd);
    return p;
}
static void wblob_release(mbpi_graph *g)
{
    if (g_wmap && g->wbytes) madvise(g->wblob, (size_t)g->wbytes, MADV_DONTNEED);
}

static void load_graph(mbpi_graph *g, const char *plan, const char *wb, const char *cb)
{
    int64_t nbytes;
    int64_t *w = read_file(plan, &nbytes);
    if (w[0] != 0x4D424B3349520001ll) {
        fprintf(stderr, "mb-interp: %s is not a plan\n", plan);
        exit(2);
    }
    g->n_tensors = (int)w[1];
    g->n_ops = (int)w[2];
    g->n_in = (int)w[3];
    g->n_out = (int)w[4];
    int64_t wbytes = w[5], cbytes = w[6];
    int64_t *p = w + 7;
    g->wblob = g_wmap ? map_file(wb, &g->wbytes) : read_file(wb, &g->wbytes);
    g->cblob = read_file(cb, &g->cbytes);
    if (g->wbytes != wbytes || g->cbytes != cbytes) {
        fprintf(stderr, "mb-interp: blob sizes %lld/%lld do not match the plan %lld/%lld\n", (long long)g->wbytes,
                (long long)g->cbytes, (long long)wbytes, (long long)cbytes);
        exit(2);
    }
    g->t = calloc(g->n_tensors, sizeof(mbpi_tensor));
    for (int i = 0; i < g->n_tensors; i++, p += 5) {
        mbpi_tensor *t = &g->t[i];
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
    for (int i = 0; i < g->n_tensors; i++) {     /* buffers and consts first, aliases after */
        mbpi_tensor *t = &g->t[i];
        if (t->kind == TK_BUF) {
            size_t sz = ((size_t)t->nelem * mbpi_esz(t->dtype) + 127) & ~(size_t)63;
            t->data = aligned_alloc(64, sz);
            memset(t->data, 0, sz);
        } else if (t->kind == TK_CONST) {
            t->data = g->cblob + t->a;
        }
    }
    for (int i = 0; i < g->n_tensors; i++) {
        mbpi_tensor *t = &g->t[i];
        if (t->kind == TK_ALIAS)
            t->data = (uint8_t *)g->t[t->a].data + t->b * mbpi_esz(g->t[t->a].dtype);
    }
    g->ops = calloc(g->n_ops, sizeof(mbpi_op));
    for (int i = 0; i < g->n_ops; i++, p += K3_OPW) {
        mbpi_op *op = &g->ops[i];
        const int64_t *q = p;
        op->kind = (int)q[0];
        if (op->kind == 100) op->kind = K_Q8;         /* (k1-vipl) harness_hexagon/q8 plans: static W8A8 kinds */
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
    }
    free(w);
}

static int g_prof_on;
/* placement over the two pools: --place-graphs vision=1,prefix=0,step=0 (whole graphs; tags vision /
 * prefix / step / graph) or --place-ops gemm (int8 GEMMs, conv, bmm and fused attention on pool 1, every
 * other op on pool 0) */
static const char *g_place_graphs, *g_place_ops;
static int graph_pool(const char *tag)
{
    const char *nm = strstr(tag, "Pg") ? "prefix" : strchr(tag, 'V') ? "vision" : strchr(tag, 'S') ? "step" : "graph";
    if (!g_place_graphs) return 0;
    const char *p = strstr(g_place_graphs, nm);
    return p && p[strlen(nm)] == '=' ? atoi(p + strlen(nm) + 1) : 0;
}
static int is_gemm_kind(int k)
{
    return k == K_LINEAR_DQ_S8 || k == K_LINEAR3_DQ_S8 || k == K_LINEAR_DQ_ADD_S8 || k == K_CONV2D || k == K_BMM_STRIDED ||
           k == K_SDPA || k == K_MATMUL || k == K_LINEAR || k == K_CONV_T2D;
}
typedef struct { mbpi_graph *g; mbpi_op *op; int r; } prep_arg;
static void prep_one(void *a_)
{
    prep_arg *a = a_;
    a->r = a->op->f16 ? (k3_f16_prepare(a->g, a->op) ? 5 : 0) : k3_opt_prepare(a->g, a->op);
}
static void fuse_attn(void *g) { k3_attn_fuse(g); }
static void prepare_tag(mbpi_graph *g, const char *tag)
{
    const int gp = graph_pool(tag);
    for (int i = 0; i < g->n_ops; i++) {
        mbpi_op *op = &g->ops[i];
        op->impl = 0;
        op->cl = g_place_ops ? is_gemm_kind(op->kind) : gp;
        op->f16 = k3_op_is_f16(g, op);
        if (op->kind == K_Q8) {                 /* (k1-vipl) static W8A8 ViPlanner (kern_q8.c) */
            if (mbpi_backend != BK_REF) op->impl = k3_q8_prepare(g, op);
            continue;
        }
        if (op->kind >= K_CONV_S8) {            /* (k3_m5) static int8 path */
            if (mbpi_backend != BK_REF) op->impl = k3_s8_prepare(g, op);
            continue;
        }
        if (mbpi_backend != BK_REF && ((k3_opt_mask >> op->kind) & 1)) {
            prep_arg a = {g, op, 0};
            mbpi_remote(op->cl, prep_one, &a);        /* packed layouts follow the owning cluster's vlenb */
            op->impl = a.r;
        }
    }
    extern int k3_attn9_auto;
    if (mbpi_backend != BK_REF && (k3_attn_mode || (k3_attn9_auto && k3_hime))) {   /* (Q635) auto mode 9 under --hime */
        mbpi_remote(g_place_ops ? 1 : gp, fuse_attn, g);
        if (g_place_ops)
            for (int i = 0; i < g->n_ops; i++) if (g->ops[i].impl == 3) g->ops[i].cl = 1;
        k3_attn_report(g, tag);
    }
    if (mbpi_backend != BK_REF && k3_rowq_mode) printf("ROWQ %s fused=%d\n", tag, k3_rowq_fuse(g));
#if defined(__aarch64__)
    { extern int k3_neon_fuse(mbpi_graph *); if (mbpi_backend == BK_NEON) printf("NEONFUSE %s fused=%d\n", tag, k3_neon_fuse(g)); }
#endif
    if (mbpi_backend != BK_REF && k3_layout_mode) printf("LAYOUT %s packed_tensors=%d\n", tag, k3_layout_plan(g));
    { extern int k3_bil, k3_bil_plan(mbpi_graph *); if (mbpi_backend != BK_REF && k3_bil) { const int nb = k3_bil_plan(g); if (nb) printf("BIL %s chains=%d\n", tag, nb); } }
    { extern int k3_dconv, k3_dconv_plan(mbpi_graph *); if (mbpi_backend != BK_REF && k3_dconv && !g_check) printf("DCONV %s convs=%d\n", tag, k3_dconv_plan(g)); }
    if (mbpi_backend != BK_REF) k3_s8_plan(g);
    { extern int k3_ko_plan(mbpi_graph *); if (mbpi_backend != BK_REF && !g_check) { const int nk = k3_ko_plan(g); if (nk) printf("KO %s chains=%d\n", tag, nk); } }
    { extern int k3_dc, k3_dc_plan(mbpi_graph *); extern void k3_dc_report(mbpi_graph *, const char *);
      if (mbpi_backend != BK_REF && k3_dc && !g_check) { k3_dc_plan(g); k3_dc_report(g, tag); } }
    g->prof = calloc(g->n_ops, sizeof(uint64_t));
}
#define prepare(g) prepare_tag(g, #g)

/* ---- execution ------------------------------------------------------------ */
static long g_check_bad;
int k3_attn_check;                    /* --attn-check: each fused attention re-run unfused and compared */

static int is_s8_kind(int k)
{
    return k == K_QUANTIZE_ROWS_S8 || k == K_LINEAR_DQ_S8 || k == K_LINEAR3_DQ_S8 || k == K_LINEAR_DQ_ADD_S8 || k >= K_CONV_S8;
}

/* packed IME A layout [m-block of 2 tiles][k-slab][2][tm x tk] (kern_opt.c gemm_run), zero padded */
size_t k3_lay_bytes(int64_t M, int64_t K, int tm, int tk)
{
    const int64_t mb = (M + 2 * tm - 1) / (2 * tm), ks = (K + tk - 1) / tk;
    return (size_t)(mb * 2 * tm) * (size_t)(ks * tk);
}
static inline size_t lay_off(int64_t m, int64_t k, int64_t ks, int tm, int tk)
{
    const int64_t mb = m / (2 * tm), i = (m / tm) % 2, r = m % tm, s = k / tk, kk = k % tk;
    return (size_t)(((mb * ks + s) * 2 + i) * tm * tk + r * tk + kk);
}
void k3_lay_unpack(const int8_t *src, int8_t *dst, int64_t M, int64_t K, int tm, int tk)
{
    const int64_t ks = (K + tk - 1) / tk;
    for (int64_t m = 0; m < M; m++)
        for (int64_t k = 0; k < K; k++) dst[m * K + k] = src[lay_off(m, k, ks, tm, tk)];
}
void k3_lay_pack(const int8_t *src, int8_t *dst, int64_t M, int64_t K, int tm, int tk)
{
    const int64_t ks = (K + tk - 1) / tk;
    memset(dst, 0, k3_lay_bytes(M, K, tm, tk));
    for (int64_t m = 0; m < M; m++)
        for (int64_t k = 0; k < K; k++) dst[lay_off(m, k, ks, tm, tk)] = src[m * K + k];
}

static void check_op(mbpi_graph *g, mbpi_op *op, int idx) __attribute__((unused));
static void check_op(mbpi_graph *g, mbpi_op *op, int idx)
{
    /* re-run the reference kernel into scratch outputs and compare byte for byte */
    void *save[K3_NOUT];
    void *tmp[K3_NOUT];
    void *in0 = NULL, *in0_save = NULL;
    /* packed layouts (k3_layout_plan): the reference reads / writes row-major; the packed tensor is unpacked for it
     * and the producer's packed result is compared after unpacking (every row-major byte checked) */
    if (op->lay == 2) {                           /* GEMM: ip[1] = K; the whole tensor (rowinv may shorten ip[0]) */
        mbpi_tensor *t = &g->t[op->in[0]];
        in0_save = t->data;
        in0 = malloc((size_t)t->nelem + 64);
        k3_lay_unpack(t->data, in0, t->nelem / op->ip[1], op->ip[1], op->lay_tm, op->lay_tk);
        t->data = in0;
    }
    void *packed_un = NULL;
    for (int j = 0; j < op->nout; j++) {
        mbpi_tensor *t = &g->t[op->out[j]];
        size_t sz = (size_t)t->nelem * mbpi_esz(t->dtype);
        save[j] = t->data;
        tmp[j] = malloc(sz + 64);
        if (j == 0 && op->lay == 1) {             /* the packed result as row-major, the reference's starting point */
            packed_un = malloc(sz + 64);
            k3_lay_unpack(t->data, packed_un, t->nelem / op->ip[1], op->ip[1], op->lay_tm, op->lay_tk);
            memcpy(tmp[j], packed_un, sz);
        } else
        memcpy(tmp[j], t->data, sz);              /* ops run on a row prefix (rowinv.c) leave the rest as is */
        t->data = tmp[j];
    }
    mbpi_ref_run(g, op);
    if (in0) { g->t[op->in[0]].data = in0_save; free(in0); }
    for (int j = 0; j < op->nout; j++) {
        mbpi_tensor *t = &g->t[op->out[j]];
        size_t sz = (size_t)t->nelem * mbpi_esz(t->dtype);
        t->data = save[j];
        const void *got = j == 0 && packed_un ? packed_un : save[j];
        if (memcmp(got, tmp[j], sz)) {
            long nb = 0;
            for (size_t b = 0; b < sz; b++) nb += ((const uint8_t *)got)[b] != ((uint8_t *)tmp[j])[b];
            if (g_check_bad < 20)
                fprintf(stderr, "CHECK_MISMATCH op %d (%s) out %d: %ld bytes differ\n", idx,
                        mbpi_kind_names[op->kind], j, nb);
            g_check_bad++;
        }
        free(tmp[j]);
    }
    free(packed_un);
}

/* (k3_a100ime) --hime-check: every IME GEMM op (op->hime) recomputed by the reference kernel and compared within
 * bounds (rel-L2, cosine, max abs difference), one HIME_CHECK line per op, a summary at exit */
static int g_hime_check;
static double g_hc_worst = 0.0, g_hc_mincos = 1.0;
static long g_hc_ops, g_hc_nonfinite;
static int g_hc_worst_op = -1;
static double h2d_bits(uint16_t h)
{
    const int e = (h >> 10) & 31, m = h & 1023;
    double v = e == 0 ? m * (1.0 / 16777216.0) : e == 31 ? (m ? NAN : INFINITY) : (1024 + m) * ldexp(1.0, e - 25);
    return (h & 0x8000) ? -v : v;
}
static void hime_check_summary(void)
{
    if (g_hime_check) printf("HIME_CHECK_SUMMARY ops=%ld worst_rel_l2=%.3e worst_op=%d min_cos=%.9f nonfinite=%ld\n", g_hc_ops,
                             g_hc_worst, g_hc_worst_op, g_hc_mincos, g_hc_nonfinite);
}
static void hime_check_op(mbpi_graph *g, mbpi_op *op, int idx)
{
    mbpi_tensor *t = &g->t[op->out[0]];
    const size_t n = (size_t)t->nelem, sz = n * mbpi_esz(t->dtype);
    void *save = t->data, *ref = malloc(sz + 64);
    memcpy(ref, save, sz);
    t->data = ref;
    mbpi_ref_run(g, op);
    t->data = save;
    double sd = 0, sr = 0, sg = 0, sx = 0, mx = 0, mr = 0;
    long nd = 0, nf = 0;
    for (size_t i = 0; i < n; i++) {
        double a, b;
        if (t->dtype == DT_F16) { a = h2d_bits(((const uint16_t *)save)[i]); b = h2d_bits(((const uint16_t *)ref)[i]); }
        else { a = ((const float *)save)[i]; b = ((const float *)ref)[i]; }
        if (!isfinite(a) || !isfinite(b)) { nf += !(isfinite(a) == isfinite(b)); continue; }
        const double d = a - b;
        sd += d * d; sr += b * b; sg += a * a; sx += a * b;
        if (fabs(d) > mx) mx = fabs(d);
        if (fabs(b) > mr) mr = fabs(b);
        nd += d != 0;
    }
    free(ref);
    const double rel = sr > 0 ? sqrt(sd / sr) : sqrt(sd), cs = sr > 0 && sg > 0 ? sx / sqrt(sr * sg) : 1.0;
    g_hc_ops++;
    g_hc_nonfinite += nf;
    if (rel > g_hc_worst) { g_hc_worst = rel; g_hc_worst_op = idx; }
    if (cs < g_hc_mincos) g_hc_mincos = cs;
    if (g_hime_check > 1 || rel > 1e-3)
        printf("HIME_CHECK op %d %s n=%zu rel_l2=%.3e cos=%.9f max_abs=%.3e max_ref=%.3e differ=%ld nonfinite=%ld\n", idx,
               mbpi_kind_names[op->kind], n, rel, cs, mx, mr, nd, nf);
}

static volatile int g_cur_op = -1, g_cur_kind = -1;
#include <ucontext.h>
static void on_fault(int sig, siginfo_t *si, void *uc_)
{
    char b[192];
    unsigned long pc = 0;
#if defined(__riscv)
    pc = ((ucontext_t *)uc_)->uc_mcontext.__gregs[0];
#else
    (void)uc_;
#endif
    int n = snprintf(b, sizeof b, "mb-interp: signal %d code %d addr %p pc %#lx in op %d (%s)\n", sig, si->si_code,
                     si->si_addr, pc, g_cur_op, g_cur_kind >= 0 ? mbpi_kind_names[g_cur_kind] : "-");
    if (write(2, b, n)) {}
    _exit(128 + sig);
}

static void run_op_here(mbpi_graph *g, mbpi_op *op, int idx);
typedef struct { mbpi_graph *g; mbpi_op *op; int idx; } run_arg;
static void run_remote(void *a_) { run_arg *a = a_; run_op_here(a->g, a->op, a->idx); }
static void run_op(mbpi_graph *g, mbpi_op *op, int idx)
{
    if (op->impl == 2) return;
    if (op->cl && g_npools > 1) {
        run_arg a = {g, op, idx};
        uint64_t t0 = g_prof_on ? mbpi_now_ns() : 0;
        const int pon = g_prof_on;
        g_prof_on = 0;
        mbpi_remote(op->cl, run_remote, &a);
        g_prof_on = pon;
        if (pon) g->prof[idx] += mbpi_now_ns() - t0;
        return;
    }
    run_op_here(g, op, idx);
}
static void run_op_here(mbpi_graph *g, mbpi_op *op, int idx)
{
    g_cur_op = idx;
    g_cur_kind = op->kind;
    if (op->impl == 2) return;                    /* fused into a later op */
    uint64_t t0 = g_prof_on ? mbpi_now_ns() : 0;
    if (op->kind == K_Q8) {
        if (op->impl) k3_q8_run(g, op); else k3_q8_ref(g, op);
    } else if (op->impl == 3) {
        k3_attn_run(g, op);
        if (k3_attn_check) { extern void k3_attn_verify(mbpi_graph *, mbpi_op *); k3_attn_verify(g, op); }
    } else if (op->impl == 4) {
        k3_rowq_run(g, op);
    } else if (op->impl == 5) k3_f16_run(g, op);
    else if (op->impl && op->kind >= K_CONV_S8) k3_s8_run(g, op);
    else if (op->impl) k3_opt_run(g, op);
    else mbpi_ref_run(g, op);
    if (g_prof_on) g->prof[idx] += mbpi_now_ns() - t0;
    if (g_check && op->impl == 4 && !op->i2fuse) check_op(g, &g->ops[op->prep.npad], op->prep.npad);
    /* a GEMM that produced its im2col + quantize rows: the quantize is checked once they exist */
    if (g_check && idx >= 2 && g->ops[idx - 2].impl == 4 && g->ops[idx - 2].i2fuse && g->ops[idx - 2].prep.npad == idx - 1)
        check_op(g, &g->ops[idx - 1], idx - 1);
    /* consolidated (MERGE_LOG K3-INTERP): K1 RLUT ops (k1 line) and k3_a100ime IME ops (k3 line, not exact) both honoured */
    if (g_check && ((op->impl == 1 && is_s8_kind(op->kind)) || (op->impl == 5 && ((k3_f16_exact_kind(op->kind) && !op->hime) || op->prep.kpad == K3_RLUT_MARK))))
        check_op(g, op, idx);
    if (g_hime_check && op->hime && op->impl == 5) hime_check_op(g, op, idx);   /* not when an attention chain absorbed the op (impl 3) */
}

static void run_graph(mbpi_graph *g)
{
    for (int i = 0; i < g->n_ops; i++) run_op(g, &g->ops[i], i);
}

static size_t tbytes(mbpi_graph *g, int id) { return (size_t)g->t[id].nelem * mbpi_esz(g->t[id].dtype); }

static void set_inputs(mbpi_graph *g, const uint8_t *src)
{
    for (int i = 0; i < g->n_in; i++) {
        memcpy(g->t[g->inputs[i]].data, src, tbytes(g, g->inputs[i]));
        src += tbytes(g, g->inputs[i]);
    }
}

static size_t in_bytes(mbpi_graph *g)
{
    size_t s = 0;
    for (int i = 0; i < g->n_in; i++) s += tbytes(g, g->inputs[i]);
    return s;
}

static size_t out_bytes(mbpi_graph *g)
{
    size_t s = 0;
    for (int i = 0; i < g->n_out; i++) s += tbytes(g, g->outputs[i]);
    return s;
}

static void get_outputs(mbpi_graph *g, uint8_t *dst)
{
    for (int i = 0; i < g->n_out; i++) {
        memcpy(dst, g->t[g->outputs[i]].data, tbytes(g, g->outputs[i]));
        dst += tbytes(g, g->outputs[i]);
    }
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static uint64_t median(uint64_t *v, int n)
{
    qsort(v, n, sizeof(uint64_t), cmp_u64);
    return n ? v[n / 2] : 0;
}

static void print_prof(mbpi_graph *g, const char *tag, int iters)
{
    double kt[K_NKINDS] = {0};
    int kn[K_NKINDS] = {0};
    double tot = 0;
    for (int i = 0; i < g->n_ops; i++) {
        if (g->ops[i].impl == 2) continue;
        const int kk = g->ops[i].impl == 3 ? K_ATTENTION : g->ops[i].kind;
        kt[kk] += g->prof[i] / (double)iters;
        kn[kk]++;
        tot += g->prof[i] / (double)iters;
    }
    printf("PROF_BEGIN %s total_ms=%.3f\n", tag, tot / 1e6);
    {
        double kf[K_NKINDS] = {0};
        for (int i = 0; i < g->n_ops; i++)
            if (g->ops[i].f16 && g->ops[i].impl != 2) kf[g->ops[i].impl == 3 ? K_ATTENTION : g->ops[i].kind] += g->prof[i] / (double)iters;
        for (int k = 0; k < K_NKINDS; k++)
            if (kf[k] > 0) printf("PROF_KIND_F16 %s %s ms=%.3f\n", tag, mbpi_kind_names[k], kf[k] / 1e6);
    }
    for (int k = 0; k < K_NKINDS; k++)
        if (kn[k]) printf("PROF_KIND %s %s n=%d ms=%.3f pct=%.1f\n", tag, mbpi_kind_names[k], kn[k], kt[k] / 1e6,
                          100 * kt[k] / tot);
    for (int i = 0; i < g->n_ops; i++)
        printf("PROF_OP %s %d %s impl=%d f16=%d us=%.1f\n", tag, i, mbpi_kind_names[g->ops[i].kind], g->ops[i].impl,
               g->ops[i].f16, g->prof[i] / (double)iters / 1e3);
    if (getenv("K3_OPINFO"))                   /* k3_kernopt9: operand shapes for the per-op tables */
        for (int i = 0; i < g->n_ops; i++) {
            const mbpi_op *o = &g->ops[i];
            printf("OPINFO %d %s in", i, mbpi_kind_names[o->kind]);
            for (int j = 0; j < o->nin; j++) printf(" %d:%lld", o->in[j], (long long)g->t[o->in[j]].nelem);
            printf(" out");
            for (int j = 0; j < o->nout; j++) printf(" %d:%lld", o->out[j], (long long)g->t[o->out[j]].nelem);
            printf(" ip");
            for (int j = 0; j < 16; j++) printf(" %lld", (long long)o->ip[j]);
            printf("\n");
        }
    printf("PROF_END %s\n", tag);
}

/* ---- CLI ------------------------------------------------------------------ */
static int parse_cpus(const char *s, int *cpus)
{
    int n = 0;
    while (*s && n < MAXW) {
        char *e;
        long lo = strtol(s, &e, 10), hi = lo;
        if (*e == '-') hi = strtol(e + 1, &e, 10);
        for (long c = lo; c <= hi && n < MAXW; c++) cpus[n++] = (int)c;
        s = *e == ',' ? e + 1 : e;
        if (*e && *e != ',') break;
    }
    return n;
}

static const char *argval(int argc, char **argv, const char *k, const char *def)
{
    for (int i = 0; i < argc - 1; i++)
        if (!strcmp(argv[i], k)) return argv[i + 1];
    return def;
}

static int argflag(int argc, char **argv, const char *k)
{
    for (int i = 0; i < argc; i++)
        if (!strcmp(argv[i], k)) return 1;
    return 0;
}

static void write_file(const char *path, const void *p, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n) {
        fprintf(stderr, "mb-interp: cannot write %s\n", path);
        exit(2);
    }
    fclose(f);
}

static void setup_flags(int argc, char **argv)
{
    { extern int k3_rlut, k3_ew2x, k3_bmmc; k3_rlut = atoi(argval(argc, argv, "--rlut", "1")); k3_ew2x = atoi(argval(argc, argv, "--ew2x", "1"));
      k3_bmmc = atoi(argval(argc, argv, "--bmmc", "1")); }
    { extern int k3_hred; k3_hred = atoi(argval(argc, argv, "--hred", "1")); }
    { extern int k3_sdpa_pv, k3_sdpa_jb; k3_sdpa_pv = atoi(argval(argc, argv, "--sdpa-pv", "0")); k3_sdpa_jb = atoi(argval(argc, argv, "--sdpa-jb", "64")); }
    const char *be = argval(argc, argv, "--backend", "ref");
    mbpi_backend = !strcmp(be, "a100") ? BK_A100 : !strcmp(be, "x100") ? BK_X100 : BK_REF;
#if defined(__aarch64__)
    if (!strcmp(be, "neon") || !strcmp(be, "a78") || !strcmp(be, "a55")) mbpi_backend = BK_NEON;
    { extern int k3_neon_gemm_cfg, k3_neon_f16math, k3_neon_lut, k3_neon_mc, k3_neon_nc;
      k3_neon_gemm_cfg = atoi(argval(argc, argv, "--neon-gemm", "0")); k3_neon_f16math = atoi(argval(argc, argv, "--f16-math", "0"));
      k3_neon_lut = atoi(argval(argc, argv, "--neon-lut", "1")); k3_neon_mc = atoi(argval(argc, argv, "--neon-mc", "0"));
      k3_neon_nc = atoi(argval(argc, argv, "--neon-nc", "0"));
      extern int k3_neon_epi32; k3_neon_epi32 = atoi(argval(argc, argv, "--epi-f32", "0"));
      extern int k3_neon_kc; k3_neon_kc = atoi(argval(argc, argv, "--neon-kc", "2048"));
      extern int k3_neon_kern; k3_neon_kern = atoi(argval(argc, argv, "--neon-kern", "-1"));
      extern int k3_neon_fuse_mode; k3_neon_fuse_mode = atoi(argval(argc, argv, "--neon-fuse", "1"));
      extern int k3_neon_h16, k3_neon_hkb; k3_neon_h16 = atoi(argval(argc, argv, "--neon-h16", "0"));
      k3_neon_hkb = atoi(argval(argc, argv, "--neon-hkb", "0")); }
#endif
    k3_opt_mask = (int)strtol(argval(argc, argv, "--opt-mask", "-1"), NULL, 0);
    g_check = argflag(argc, argv, "--check");
    k3_check_on = g_check;
    { extern int k3_dw_s2, k3_i2c1; k3_dw_s2 = atoi(argval(argc, argv, "--dw-s2", "2"));   /* Q427 (every build) */
      k3_i2c1 = atoi(argval(argc, argv, "--i2c1", "2")); }
    { extern int k3_tseg; k3_tseg = atoi(argval(argc, argv, "--tseg", "-1")); }   /* every build (was IME-only) */
    { extern int k3_hgemm32; k3_hgemm32 = atoi(argval(argc, argv, "--hgemm32", "-1")); }   /* Q428 */
    /* consolidated (MERGE_LOG K3-INTERP): --hime defaults to 1 on the K3 (k3 line) and 0 on the K1 (k3_is_k1, the K1 line's
       default: no IME fp16 GEMM, no attention-fusion pass) and on non-riscv builds (VENTUNO NEON, host) */
#if defined(__riscv)
    { extern int k3_is_k1(void); k3_hime = atoi(argval(argc, argv, "--hime", k3_is_k1() ? "0" : "1")); }
#else
    k3_hime = atoi(argval(argc, argv, "--hime", "0"));
#endif   /* (k3_a100ime) fp16 GEMMs on the A100 IME: default on (Q616, golden checks C-row); --hime 0 = the byte-identical RVV path */
    k3_hime_dbg = argflag(argc, argv, "--hime-dbg");
    k3_hime_tcm = atoi(argval(argc, argv, "--hime-tcm", "1"));
    k3_hime_hg = atoi(argval(argc, argv, "--hime-hg", "0"));
    { extern int k3_hime_mtail, k3_hime_epi, k3_hime_pfw, k3_hime_scale;
      k3_hime_mtail = atoi(argval(argc, argv, "--hime-mtail", "1")); k3_hime_epi = atoi(argval(argc, argv, "--hime-epi", "1"));
      k3_hime_pfw = atoi(argval(argc, argv, "--hime-pfw", "0")); k3_hime_scale = atoi(argval(argc, argv, "--hime-scale", argval(argc, argv, "--hime-sc", NULL) ? (atoi(argval(argc, argv, "--hime-sc", "3")) ? "3" : "0") : "3"));   /* --hime-sc: idle-opt name (0 off, else on) */
      extern int k3_hime_ppf, k3_hime_btcm; k3_hime_ppf = atoi(argval(argc, argv, "--hime-ppf", "0"));
      k3_hime_btcm = atoi(argval(argc, argv, "--hime-btcm", "1"));
      extern int k3_hime_bpf, k3_hime_fuse_epi; k3_hime_bpf = atoi(argval(argc, argv, "--hime-bpf", "0"));
      k3_hime_fuse_epi = atoi(argval(argc, argv, "--hime-fepi", "1"));
      extern int k3_hime_pack2; k3_hime_pack2 = atoi(argval(argc, argv, "--hime-pack2", "1"));
      extern int k3_hime_cz, k3_hime_nost, k3_hime_conv; k3_hime_conv = atoi(argval(argc, argv, "--hime-conv", "1"));
      extern int k3_hime_cz, k3_hime_nost; k3_hime_cz = atoi(argval(argc, argv, "--hime-cz", "0")); k3_hime_nost = argflag(argc, argv, "--hime-nost");
      extern int k3_attn9_rb, k3_attn9_s16; k3_attn9_rb = atoi(argval(argc, argv, "--attn9-rb", "256")); k3_attn9_s16 = atoi(argval(argc, argv, "--attn9-s16", "0"));
      extern int k3_attn9_auto; k3_attn9_auto = atoi(argval(argc, argv, "--attn9-auto", "1")); }
    { extern int k3_hime_prof; extern void k3_hime_prof_print(void); k3_hime_prof = argflag(argc, argv, "--hime-prof"); if (k3_hime_prof) atexit(k3_hime_prof_print); }
    g_hime_check = atoi(argval(argc, argv, "--hime-check", "0"));   /* 1: lines for ops over 1e-3, 2: every op */
    if (g_hime_check) atexit(hime_check_summary);
    { extern int k3_i2cq_enable; k3_i2cq_enable = atoi(argval(argc, argv, "--fuse-i2cq", "1")); }
    k3_frm_once = atoi(argval(argc, argv, "--frm-once", "-1"));
    k3_frm_a100 = atoi(argval(argc, argv, "--frm-a100", "4"));
#if defined(__riscv)
    /* frm is RNE outside the asm RMM windows: the kernels' RNE converts use the dynamic mode (k3_kernopt10: no
     * static-RNE intrinsics, whose GCC mode switching put an frm write, a vector pipeline drain, before every call in
     * the functions containing them) */
    { unsigned long fr; __asm__ volatile("frrm %0" : "=r"(fr)); if (fr != 0) { fprintf(stderr, "mb-interp: frm %lu != RNE at start-up: set to RNE\n", fr); __asm__ volatile("fsrmi 0" ::: "memory"); } }
#endif
    k3_i2gemm = atoi(argval(argc, argv, "--i2gemm", "0"));
    { extern int k3_i2gemm_r; k3_i2gemm_r = atoi(argval(argc, argv, "--i2gemm-row", "0")); }
#ifndef K3_NO_IME
    { extern int k3_vpstore; k3_vpstore = atoi(argval(argc, argv, "--vpstore", "-1")); }
#endif
    { extern int k3_tcm; k3_tcm = atoi(argval(argc, argv, "--tcm", "3")); }
#ifndef K3_NO_IME
#ifndef K3_NO_IME
    { extern int k3_i2cs_zip; k3_i2cs_zip = atoi(argval(argc, argv, "--i2cs-zip", "1")); }
#endif
#ifndef K3_NO_IME
    { extern int k3_smvec2; k3_smvec2 = atoi(argval(argc, argv, "--smvec2", "-1")); }
    { extern int k3_smvec; k3_smvec = atoi(argval(argc, argv, "--smvec", "0")); }
#endif
    { extern int k3_relufuse; k3_relufuse = atoi(argval(argc, argv, "--relufuse", "1")); }
    { extern int k3_silufuse, k3_hew_w; k3_silufuse = atoi(argval(argc, argv, "--silufuse", "1")); k3_hew_w = atoi(argval(argc, argv, "--hew-w", "1")); }
    { extern int k3_silu_blk; k3_silu_blk = atoi(argval(argc, argv, "--silu-blk", "0")); }
    { extern int k3_copyfast; k3_copyfast = atoi(argval(argc, argv, "--copyfast", "1")); }
    { extern int k3_silu_fast; k3_silu_fast = atoi(argval(argc, argv, "--silu-fast", "1")); }
    { extern int k3_dc, k3_dc_check, k3_dc_sl; extern const char *k3_dc_ops; k3_dc = atoi(argval(argc, argv, "--dc", "0"));
      k3_dc_check = atoi(argval(argc, argv, "--dc-check", "0")); k3_dc_sl = atoi(argval(argc, argv, "--dc-sl", "1"));
      { extern int k3_dc_1x1, k3_dc_nchw; k3_dc_1x1 = atoi(argval(argc, argv, "--dc-1x1", "1")); k3_dc_nchw = atoi(argval(argc, argv, "--dc-nchw", "1"));
        { extern int k3_dc_nbmaj, k3_dc_cat; k3_dc_nbmaj = atoi(argval(argc, argv, "--dc-nbmaj", "1")); k3_dc_cat = atoi(argval(argc, argv, "--dc-cat", "1")); }
        { extern int k3_dc_nchwim; k3_dc_nchwim = atoi(argval(argc, argv, "--dc-nchwim", "1")); }
        { extern int k3_dc_pw, k3_dc_vst; k3_dc_pw = atoi(argval(argc, argv, "--dc-pw", "1")); k3_dc_vst = atoi(argval(argc, argv, "--dc-vst", "0")); }
        { extern int k3_s8, k3_s8_pw; k3_s8 = atoi(argval(argc, argv, "--s8", "1")); k3_s8_pw = atoi(argval(argc, argv, "--s8-pw", "1"));
          extern int k3_s8_vst; k3_s8_vst = atoi(argval(argc, argv, "--s8-vst", "1")); } }
      k3_dc_ops = argval(argc, argv, "--dc-ops", NULL); }
    { extern int k3_hio, k3_hio_check; k3_hio = g_check ? 0 : atoi(argval(argc, argv, "--hio", "0"));   /* consolidated: idle-opt A100 IME GEMM, opt-in, off under --check (was --hime on the K1 / VENTUNO line) */
      k3_hio_check = atoi(argval(argc, argv, "--hio-check", "0"));
      { extern int k3_hio_sc, k3_hio_tm; k3_hio_sc = atoi(argval(argc, argv, "--hio-sc", "3")); k3_hio_tm = atoi(argval(argc, argv, "--hio-tm", "0")); { extern int k3_hio_tcm, k3_hio_own; k3_hio_tcm = atoi(argval(argc, argv, "--hio-tcm", "0")); k3_hio_own = atoi(argval(argc, argv, "--hio-own", "1")); { extern int k3_hio_bt, k3_hio_pkv; k3_hio_bt = atoi(argval(argc, argv, "--hio-bt", "0")); k3_hio_pkv = atoi(argval(argc, argv, "--hio-pkv", "0")); } } { extern int k3_hio_dbg; const char *e = getenv("K3_HIO_DBG"); k3_hio_dbg = e ? atoi(e) : 0; } } if (k3_hio_check) atexit(hio_report); }
    { extern int k3_hime, k3_hio; if (k3_hio) k3_hime = 0; }   /* consolidated: --hio N != 0 replaces --hime for the run */
    { extern int k3_i2cs; k3_i2cs = atoi(argval(argc, argv, "--i2cs", "1")); }
    { extern int k3_i2px_tcm; k3_i2px_tcm = atoi(argval(argc, argv, "--i2px-tcm", "1")); }
    { extern int k3_mr3; k3_mr3 = atoi(argval(argc, argv, "--mr3", "0")); }
    { extern int k3_tcm_minmb; k3_tcm_minmb = atoi(argval(argc, argv, "--tcm-minmb", "16")); }
#endif
    { extern int k3_qgelu; k3_qgelu = atoi(argval(argc, argv, "--qgelu", "1")); }
    { extern int k3_hlut, k3_hlut_dbg; k3_hlut = atoi(argval(argc, argv, "--hlut", "-1")); k3_hlut_dbg = argflag(argc, argv, "--hlut-dbg"); }
    { extern int k3_i2cq_px; k3_i2cq_px = atoi(argval(argc, argv, "--i2cq-px", "1")); }
    { extern int k3_i2px_g; k3_i2px_g = atoi(argval(argc, argv, "--i2px-g", "1")); }
    { extern int k3_i2px_nc; k3_i2px_nc = atoi(argval(argc, argv, "--i2px-nc", "1")); }
    { extern int k3_i2px_il; k3_i2px_il = atoi(argval(argc, argv, "--i2px-il", "1")); }
    { extern int k3_i2px_b; k3_i2px_b = atoi(argval(argc, argv, "--i2px-b", "-1")); }
    g_prof_on = argflag(argc, argv, "--prof");
    extern int k3_par_min, k3_prefetch, k3_cbozero, k3_skip_epilogue;
    /* k1-envelope: on the K1's X60 harts (k3_cpu_x60, kern_f16.c) small row ops go parallel from 2048 elements (the
     * DiffuseLoco student's softmax / layer norm / bmm / gelu ran serial at the K3 threshold); byte-identical (only the
     * partition of rows over the team changes). Elsewhere unchanged. --pool 1 (static split) saves another ~7 % on the
     * student at 4 harts but costs ViPlanner W8A8 +8 % (437 -> 467 ms), so it is not a default. */
    extern int k3_cpu_x60(void) __attribute__((weak));
    const int x60 = k3_cpu_x60 && k3_cpu_x60();
    k3_par_min = atoi(argval(argc, argv, "--par-min", x60 ? "2048" : "32768"));
    { extern int k3_gemm_order, k3_mc_kb; k3_gemm_order = atoi(argval(argc, argv, "--gemm-order", "-1"));
      k3_mc_kb = atoi(argval(argc, argv, "--mc-kb", "-1"));
      /* k1-envelope: on the K1 the auto packed-activation chunk is 48 KB (board: ViPlanner 4 harts 437 -> 425 ms, Qwen
       * group 188 -> 187, DA-V2 154 int8 unchanged; byte-identical: the chunking changes no operand or order) */
      { extern int k3_is_k1(void); if (k3_mc_kb < 0 && mbpi_backend == BK_X100 && k3_is_k1()) k3_mc_kb = 48; } }
    { extern int k3_apf; k3_apf = argflag(argc, argv, "--apf"); }
    { extern int k3_kc_kb; k3_kc_kb = atoi(argval(argc, argv, "--kc-kb", "-1")); }
    { extern int k3_ktouch; k3_ktouch = atoi(argval(argc, argv, "--ktouch", "0")); }   /* k1-opt2 */
    { extern int k3_kouter, k3_kouter_kb; k3_kouter = atoi(argval(argc, argv, "--kouter", "0"));    /* k1-opt2 */
      k3_kouter_kb = atoi(argval(argc, argv, "--kouter-kb", "16")); }
    { extern int k3_laymb; k3_laymb = atoi(argval(argc, argv, "--laymb", "-1")); }   /* k1-opt2 */
    { extern int k3_kc_small; k3_kc_small = atoi(argval(argc, argv, "--kc-small", "-1")); }   /* k1-opt2 */
    { extern int k3_x34, k3_x34_g, k3_x34_kc, k3_x34_nmin; k3_x34 = atoi(argval(argc, argv, "--x34", "-1"));
      k3_x34_nmin = atoi(argval(argc, argv, "--x34-nmin", "0"));
      k3_x34_kc = atoi(argval(argc, argv, "--x34-kc", "0"));
      k3_x34_g = atoi(argval(argc, argv, "--x34-g", "0")); }
    { extern int k3_x26, k3_x26_kc, k3_x26_split, k3_x26_ord, k3_x26_l1; k3_x26 = atoi(argval(argc, argv, "--x26", "-1"));
      k3_x26_l1 = atoi(argval(argc, argv, "--x26-l1", "64"));
      k3_x26_kc = atoi(argval(argc, argv, "--x26-kc", "32")); k3_x26_split = atoi(argval(argc, argv, "--x26-split", "40"));
      k3_x26_ord = atoi(argval(argc, argv, "--x26-ord", "1")); }
    { extern int k3_ntl; k3_ntl = atoi(argval(argc, argv, "--ntl", "0")); }
    { extern int k3_xg, k3_xg_kb; k3_xg = atoi(argval(argc, argv, "--xg", "0"));
      k3_xg_kb = atoi(argval(argc, argv, "--xg-kb", "40")); }
    { extern int k3_blis, k3_blis_dbg; extern double k3_blis_f[3];
      k3_blis = atoi(argval(argc, argv, "--blis", "-1")); k3_blis_dbg = argflag(argc, argv, "--blis-dbg");
      const char *bf = argval(argc, argv, "--blis-f", NULL);
      if (bf) sscanf(bf, "%lf,%lf,%lf", &k3_blis_f[0], &k3_blis_f[1], &k3_blis_f[2]);
      extern int k3_blis_grid[1]; k3_blis_grid[0] = atoi(argval(argc, argv, "--blis-pj", "0"));
      extern int k3_blis_pf; k3_blis_pf = atoi(argval(argc, argv, "--blis-pf", "1")); }
    k3_layout_mode = atoi(argval(argc, argv, "--layout", "-1"));  /* -1 auto (k3_kernopt9): 2 on the X100 (im2col-fused quantizes only), off on the A100; 1 every eligible (k3_kernopt3: in-model gain within noise) */
    { extern int k3_vpack, k3_gload; k3_vpack = atoi(argval(argc, argv, "--vpack", "-1"));
      k3_gload = atoi(argval(argc, argv, "--gload", "-1")); }
    { extern int k3_fstore16; k3_fstore16 = atoi(argval(argc, argv, "--fstore16", "-1")); }
    { extern int k3_i2gs; k3_i2gs = atoi(argval(argc, argv, "--i2gs", "0")); }   /* k1-vipl */
    { extern int k3_epiz; k3_epiz = atoi(argval(argc, argv, "--epiz", "0")); }   /* k1-vipl */
    { extern int k3_lay_stem; k3_lay_stem = atoi(argval(argc, argv, "--lay-stem", "1")); }   /* k1-vipl */
    { extern int k3_ko, k3_ko_kb, k3_ko_maxmb; k3_ko = atoi(argval(argc, argv, "--ko", "0")); k3_ko_kb = atoi(argval(argc, argv, "--ko-kb", "160"));
      k3_ko_maxmb = atoi(argval(argc, argv, "--ko-maxmb", "64")); }   /* k1-vipl */
    { extern int k3_ko_minkb; k3_ko_minkb = atoi(argval(argc, argv, "--ko-minkb", "48")); }
    { extern int k3_i2px16; k3_i2px16 = atoi(argval(argc, argv, "--i2px16", "0")); }   /* k1-vipl */
    { extern int k3_q8k, k3_q8_mckb; k3_q8k = atoi(argval(argc, argv, "--q8k", "-1")); k3_q8_mckb = atoi(argval(argc, argv, "--q8-mckb", "48")); }   /* k1-vipl */
    { extern int k3_q8_vepi, k3_q8_dkb; k3_q8_vepi = atoi(argval(argc, argv, "--q8-vepi", "1")); k3_q8_dkb = atoi(argval(argc, argv, "--q8-dkb", "256")); }
    { extern int k3_q8_ko; k3_q8_ko = atoi(argval(argc, argv, "--q8-ko", "-1")); }
    { extern int k3_q8_slide; k3_q8_slide = atoi(argval(argc, argv, "--q8-slide", "0")); }
    { extern int k3_q8_dense; k3_q8_dense = atoi(argval(argc, argv, "--q8-dense", "1")); }
    { extern int k3_q8_mb3; k3_q8_mb3 = atoi(argval(argc, argv, "--q8-mb3", "1")); }   /* board j20: the sliding conv loses (338 vs 281 ms): off */
    /* (k1-vipl, 2026-12-04 [D]) q8 defaults: the byte-identical levers of board j22 / j23b / j24 (64-frame EVAL-X3 md5 = j20, --check 0) */
    { extern int k3_q8_ng, k3_q8_ngmax, k3_q8_epi4, k3_q8_sfast; k3_q8_ng = atoi(argval(argc, argv, "--q8-ng", "256"));   /* k1-vipl-2 */
      k3_q8_ngmax = atoi(argval(argc, argv, "--q8-ngmax", "4")); k3_q8_epi4 = atoi(argval(argc, argv, "--q8-epi4", "1"));
      k3_q8_sfast = atoi(argval(argc, argv, "--q8-sfast", "1")); }
    { extern int k3_q8_dpf, k3_q8_dmb3; k3_q8_dpf = atoi(argval(argc, argv, "--q8-dpf", "0")); k3_q8_dmb3 = atoi(argval(argc, argv, "--q8-dmb3", "1")); }
    { extern int k3_q8_inseg; k3_q8_inseg = atoi(argval(argc, argv, "--q8-inseg", "0")); }
    { extern int k3_q8_apf; k3_q8_apf = atoi(argval(argc, argv, "--q8-apf", "0")); }
    { extern int k3_q8_dgat; k3_q8_dgat = atoi(argval(argc, argv, "--q8-dgat", "0")); }
    { extern int k3_q8_eclip; k3_q8_eclip = atoi(argval(argc, argv, "--q8-eclip", "0")); }
    { extern int k3_q8_depiv; k3_q8_depiv = atoi(argval(argc, argv, "--q8-depiv", "1")); }
    { extern int k3_q8_gout; k3_q8_gout = atoi(argval(argc, argv, "--q8-gout", "1")); }
    { extern int k3_q8_gfork; k3_q8_gfork = atoi(argval(argc, argv, "--q8-gfork", "1")); }
    { extern int k3_q8_rr; k3_q8_rr = atoi(argval(argc, argv, "--q8-rr", "1")); }
    { extern int k3_epik1; extern int k3_is_k1(void); k3_epik1 = atoi(argval(argc, argv, "--epik1", "0"));   /* k1-vipl */
      if (k3_epik1 < 0) k3_epik1 = mbpi_backend == BK_X100 && k3_is_k1() ? 1 : 0; }
    { extern int k3_rowop_w; k3_rowop_w = atoi(argval(argc, argv, "--rowop-w", "8")); }
    k3_skip_epilogue = argflag(argc, argv, "--no-epilogue") ? 1 : atoi(argval(argc, argv, "--epi-mode", "3"));
    k3_prefetch = argflag(argc, argv, "--prefetch");
    k3_cbozero = !argflag(argc, argv, "--no-cbozero");
    extern int k3_vperm, k3_hg_cfg;
    k3_hg_cfg = atoi(argval(argc, argv, "--hg-cfg", "0"));
    { extern int k3_k1opt; k3_k1opt = atoi(argval(argc, argv, "--k1opt", "-1")); }   /* k1-envelope track A */
    { extern int k3_k1sel; const char *v = argval(argc, argv, "--k1sel", NULL); if (v) k3_k1sel = atoi(v); }
    { extern int k3_hkc; k3_hkc = atoi(argval(argc, argv, "--hkc", "128")); }
    { extern int k3_h16kc, k3_h16rows; k3_h16kc = atoi(argval(argc, argv, "--h16kc", "32")); k3_h16rows = atoi(argval(argc, argv, "--h16rows", "6")); }
    { extern int k3_hpk_kmin, k3_hmb; k3_hpk_kmin = atoi(argval(argc, argv, "--hpk-kmin", "768")); k3_hmb = atoi(argval(argc, argv, "--hmb", "70")); }
    k3_vperm = argflag(argc, argv, "--no-vperm") ? 0 : argflag(argc, argv, "--vperm") ? 1 : -1;
    k3_attn_mode = atoi(argval(argc, argv, "--attn", "0"));
    mbpi_pool_mode = atoi(argval(argc, argv, "--pool", "0"));
    mbpi_pool2_mode = atoi(argval(argc, argv, "--pool2", "0"));
    g_spin_max = 1ull << atoi(argval(argc, argv, "--spin-log2", "22"));
    mbpi_pool_block = atoi(argval(argc, argv, "--pool-block", "0"));
    g_pool_spin_ns = (int64_t)(atof(argval(argc, argv, "--pool-spin-us", "20")) * 1e3);
    { extern int k3_attn_i8_min; k3_attn_i8_min = atoi(argval(argc, argv, "--attn-i8-min", "128")); }
    k3_rowq_mode = argflag(argc, argv, "--fuse-rowq");
    g_place_graphs = argval(argc, argv, "--place-graphs", NULL);
    g_place_ops = argval(argc, argv, "--place-ops", NULL);
    { extern int k3_vstore, k3_bpf, k3_mtail; k3_vstore = atoi(argval(argc, argv, "--vstore", "-1"));
      k3_bpf = atoi(argval(argc, argv, "--bpf", "0")); k3_mtail = argflag(argc, argv, "--mtail"); }
    k3_attn_check = argflag(argc, argv, "--attn-check");
    { extern int k3_attn_h16; k3_attn_h16 = atoi(argval(argc, argv, "--attn-h16", "1")); }
    { extern int k3_attn_grp; k3_attn_grp = atoi(argval(argc, argv, "--attn-grp", "-1")); }
    { extern int k3_attn_qkf; k3_attn_qkf = atoi(argval(argc, argv, "--attn-qkf", "-1")); }
    { extern int k3_attn_pvst; k3_attn_pvst = atoi(argval(argc, argv, "--attn-pvst", "-1")); }
    { extern int k3_attn_smf; k3_attn_smf = atoi(argval(argc, argv, "--attn-smf", "-1")); }
    { extern int k3_attn_xpp; k3_attn_xpp = atoi(argval(argc, argv, "--attn-xpp", "-1")); }
    { extern int k3_attn_xpd; k3_attn_xpd = atoi(argval(argc, argv, "--attn-xpd", "-1")); }
    { extern int k3_bil; k3_bil = atoi(argval(argc, argv, "--bil", "-1")); }
    { extern int k3_attn_x26, k3_attn_xq; k3_attn_x26 = atoi(argval(argc, argv, "--attn-x26", "-1")); { extern int k3_attn_np, k3_attn_xpb; k3_attn_np = atoi(argval(argc, argv, "--attn-np", "0")); k3_attn_xpb = atoi(argval(argc, argv, "--attn-xpb", "-1")); { extern int k3_attn_xpa; k3_attn_xpa = atoi(argval(argc, argv, "--attn-xpa", "-1")); } } k3_attn_xq = atoi(argval(argc, argv, "--attn-xq", "-1")); }
    { extern int k3_hsmm; k3_hsmm = atoi(argval(argc, argv, "--hsmm", "-1")); }
    { extern int k3_i2cq_batch; k3_i2cq_batch = atoi(argval(argc, argv, "--i2cq-batch", "-1")); }
    { extern int k3_t2_parts; k3_t2_parts = atoi(argval(argc, argv, "--t2-parts", "0")); }
    { extern int k3_t2_ovl; k3_t2_ovl = atoi(argval(argc, argv, "--t2-ovl", "0")); }
    { extern int k3_dconv, k3_dconv_wkb; k3_dconv = atoi(argval(argc, argv, "--dconv", "0")); k3_dconv_wkb = atoi(argval(argc, argv, "--dconv-wkb", "32")); }
    { extern int k3_t2_dma; k3_t2_dma = atoi(argval(argc, argv, "--t2-dma", "0")); }
    { extern int k3_attn_m1lm, k3_attn_m1rb; k3_attn_m1lm = atoi(argval(argc, argv, "--attn-m1lm", "1")); k3_attn_m1rb = atoi(argval(argc, argv, "--attn-m1rb", "0")); }
    { extern int k3_attn_m1f; k3_attn_m1f = atoi(argval(argc, argv, "--attn-m1f", "-1")); }
    { extern int k3_f16_epi; k3_f16_epi = atoi(argval(argc, argv, "--f16-epi", "1")); }
}

static void setup(int argc, char **argv)
{
    setup_flags(argc, argv);
    const char *be = argval(argc, argv, "--backend", "ref");
    int cpus[MAXW], n = 0;
    const char *cs = argval(argc, argv, "--cpus", NULL);
    if (cs) n = parse_cpus(cs, cpus);
    if (mbpi_pool_start(n ? cpus : NULL, n ? n : 1)) {
        fprintf(stderr, "mb-interp: placement failed\n");
        exit(4);
    }
    const char *c2 = argval(argc, argv, "--cpus2", NULL);
    if (c2) {
        int cp2[MAXW], n2 = parse_cpus(c2, cp2);
        mbpi_pool2_start(cp2, n2);
        printf("K3IR pool1 cpus=%s workers=%d place_graphs=%s place_ops=%s\n", c2, n2, g_place_graphs ? g_place_graphs : "-",
               g_place_ops ? g_place_ops : "-");
    }
    printf("K3IR backend=%s workers=%d cpus=%s check=%d attn=%d\n", be, mbpi_pool_size(), cs ? cs : "-", g_check,
           k3_attn_mode);
}


/* ---- periodic release driver (--period-ms): multi-model smoke runs, one process per node.
 * Releases at epoch + n * hyper + offset_j (CLOCK_REALTIME, so separate processes share one time base);
 * a job starts at its release or, when the previous job overran, right after it (FIFO, nothing skipped).
 * --period-ms P [--hyper-ms H (default P)] [--offsets-ms o1,o2,... (default 0)] [--deadline-ms D (default P)]
 * [--epoch-ns E (default now + 1 s)] [--duration-s T (default 10)] [--warm W (default 2)] [--trace CSV] */
typedef void (*k3_job_fn)(void *);
static int64_t rt_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
static int cmp_i64(const void *a, const void *b)
{
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return x < y ? -1 : x > y;
}
/* External release driver (vsros-synth, the ROS 2 arm): when set, periodic() runs the warm-up jobs and hands the
 * job function to the hook, which owns the releases (an rclcpp wall timer on this thread, the pool's worker 0);
 * the load / pool / prepare path is the driver's own. */
int (*mbpi_periodic_hook)(k3_job_fn fn, void *ctx, const char *name) = 0;
static int periodic(int argc, char **argv, k3_job_fn fn, void *ctx, const char *name)
{
    if (mbpi_periodic_hook) {
        const int w = atoi(argval(argc, argv, "--warm", "2"));
        for (int i = 0; i < w; i++) fn(ctx);
        const int r = mbpi_periodic_hook(fn, ctx, name);
        mbpi_pool_stop();
        return r;
    }
    const double P = atof(argval(argc, argv, "--period-ms", "0"));
    const double H = atof(argval(argc, argv, "--hyper-ms", argval(argc, argv, "--period-ms", "0")));
    const double D = atof(argval(argc, argv, "--deadline-ms", argval(argc, argv, "--period-ms", "0")));
    const double T = atof(argval(argc, argv, "--duration-s", "10"));
    const int warm = atoi(argval(argc, argv, "--warm", "2"));
    double offs[256];
    int no = 0;
    {
        char buf[4096];
        snprintf(buf, sizeof buf, "%s", argval(argc, argv, "--offsets-ms", "0"));
        for (char *t = strtok(buf, ","); t && no < 256; t = strtok(NULL, ",")) offs[no++] = atof(t);
    }
    if (P <= 0 || H <= 0) { fprintf(stderr, "mb-interp: --period-ms/--hyper-ms must be > 0\n"); return 2; }
    for (int i = 0; i < warm; i++) fn(ctx);
    int64_t epoch = atoll(argval(argc, argv, "--epoch-ns", "0"));
    if (!epoch) epoch = rt_now() + 1000000000LL;
    const int64_t end = epoch + (int64_t)(T * 1e9);
    int cap = (int)(T * 1000.0 / H + 2) * no + 4, nj = 0;
    int64_t *rel = malloc(8 * (size_t)cap), *st = malloc(8 * (size_t)cap), *en = malloc(8 * (size_t)cap);
    for (int64_t n = 0;; n++) {
        int any = 0;
        for (int j = 0; j < no && nj < cap; j++) {
            int64_t r = epoch + (int64_t)((n * H + offs[j]) * 1e6);
            if (r >= end) continue;
            rel[nj++] = r;
            any = 1;
        }
        if (!any) break;
    }
    qsort(rel, nj, 8, cmp_i64);
    if (rt_now() > epoch) fprintf(stderr, "mb-interp %s: warm-up ended %.1f ms after the epoch\n", name, (rt_now() - epoch) / 1e6);
    for (int k = 0; k < nj; k++) {
        int64_t now = rt_now();
        if (now < rel[k]) {
            struct timespec ts = {.tv_sec = rel[k] / 1000000000LL, .tv_nsec = rel[k] % 1000000000LL};
            while (clock_nanosleep(CLOCK_REALTIME, TIMER_ABSTIME, &ts, NULL)) {}
        }
        st[k] = rt_now();
        fn(ctx);
        en[k] = rt_now();
    }
    int miss = 0;
    int64_t *resp = malloc(8 * (size_t)(nj + 1)), *lag = malloc(8 * (size_t)(nj + 1)), *ex = malloc(8 * (size_t)(nj + 1));
    for (int k = 0; k < nj; k++) {
        resp[k] = en[k] - rel[k];
        lag[k] = st[k] - rel[k];
        ex[k] = en[k] - st[k];
        if (resp[k] > (int64_t)(D * 1e6)) miss++;
    }
    const char *tr = argval(argc, argv, "--trace", NULL);
    if (tr) {
        FILE *f = fopen(tr, "w");
        if (f) {
            fprintf(f, "job,release_ns,start_ns,end_ns\n");
            for (int k = 0; k < nj; k++) fprintf(f, "%d,%lld,%lld,%lld\n", k, (long long)rel[k], (long long)st[k], (long long)en[k]);
            fclose(f);
        }
    }
    qsort(resp, nj, 8, cmp_i64);
    qsort(lag, nj, 8, cmp_i64);
    qsort(ex, nj, 8, cmp_i64);
    printf("RESULT periodic node=%s jobs=%d misses=%d period_ms=%.3f deadline_ms=%.3f resp_ms_med=%.3f resp_ms_p99=%.3f "
           "resp_ms_max=%.3f exec_ms_med=%.3f exec_ms_max=%.3f start_lag_ms_med=%.3f start_lag_ms_max=%.3f\n",
           name, nj, miss, P, D, nj ? resp[nj / 2] / 1e6 : 0, nj ? resp[(int)(0.99 * (nj - 1))] / 1e6 : 0,
           nj ? resp[nj - 1] / 1e6 : 0, nj ? ex[nj / 2] / 1e6 : 0, nj ? ex[nj - 1] / 1e6 : 0,
           nj ? lag[nj / 2] / 1e6 : 0, nj ? lag[nj - 1] / 1e6 : 0);
    mbpi_pool_stop();
    return 0;
}
typedef struct { mbpi_graph *g; const uint8_t *in; } run_job_ctx;
static void run_job(void *c_)
{
    run_job_ctx *c = c_;
    set_inputs(c->g, c->in);
    run_graph(c->g);
}

static int cmd_run(int argc, char **argv)
{
    mbpi_graph g = {0};
    load_graph(&g, argv[2], argv[3], argv[4]);
    setup(argc, argv);
    prepare(&g);
    const int iters = atoi(argval(argc, argv, "--iters", "5")), warm = atoi(argval(argc, argv, "--warm", "1"));
    int64_t n;
    uint8_t *in = read_file(argval(argc, argv, "--in", NULL), &n);
    if (!n || (size_t)n % in_bytes(&g)) {
        fprintf(stderr, "mb-interp: input is %lld bytes, graph wants (a multiple of) %zu\n", (long long)n, in_bytes(&g));
        return 2;
    }
    const int nrec = (int)((size_t)n / in_bytes(&g));
    if (argval(argc, argv, "--period-ms", NULL)) {
        run_job_ctx c = {&g, in};
        const int r = periodic(argc, argv, run_job, &c, argval(argc, argv, "--name", "run"));
        if (argval(argc, argv, "--out", NULL)) {
            uint8_t *o = malloc(out_bytes(&g));
            get_outputs(&g, o);
            write_file(argval(argc, argv, "--out", NULL), o, out_bytes(&g));
        }
        return r;
    }
        if (nrec > 1 && !argval(argc, argv, "--iters", NULL)) {
        /* several records and no --iters (k3-kernopt): each record runs once, the outputs are concatenated;
         * with --iters (k3-fp16): latency on the first record, then the outputs of all */
        uint8_t *o = malloc(out_bytes(&g) * nrec);
        uint64_t *tr = calloc(nrec, 8);
        /* vq-offload: --inject FILE --from OP [--inject-n T]: per record, T tensors [int64 id, int64 nbytes, bytes] (the
         * walker's XW_XLSAVE records of the live-in tensors at a cross-kind cut) are written into the graph and only ops
         * [OP, n) run: the composition "NPU up to the cut + this backend after it" over many frames */
        const char *injp = argval(argc, argv, "--inject", NULL);
        const int from = atoi(argval(argc, argv, "--from", "0")), injn = atoi(argval(argc, argv, "--inject-n", "1"));
        int64_t injsz = 0;
        uint8_t *inj = injp ? read_file(injp, &injsz) : NULL, *ip = inj;
        for (int r = 0; r < nrec; r++) {
            set_inputs(&g, in + (size_t)r * in_bytes(&g));
            for (int k = 0; inj && k < injn; k++) {
                int64_t id, nb;
                if (ip + 16 > inj + injsz) { fprintf(stderr, "k3ir: --inject has fewer than %d records\n", nrec); return 2; }
                memcpy(&id, ip, 8); memcpy(&nb, ip + 8, 8); ip += 16;
                if (nb != (int64_t)tbytes(&g, (int)id)) { fprintf(stderr, "k3ir: inject tensor %lld: %lld bytes\n", (long long)id, (long long)nb); return 2; }
                memcpy(g.t[id].data, ip, (size_t)nb); ip += nb;
            }
            uint64_t t0 = mbpi_now_ns();
            if (inj) for (int i = from; i < g.n_ops; i++) run_op(&g, &g.ops[i], i);
            else run_graph(&g);
            tr[r] = mbpi_now_ns() - t0;
            get_outputs(&g, o + (size_t)r * out_bytes(&g));
        }
        printf("RESULT records=%d wall_ms_median=%.3f check_mismatches=%ld\n", nrec, median(tr, nrec) / 1e6, g_check_bad);
        const char *outp = argval(argc, argv, "--out", NULL);
        if (outp) write_file(outp, o, out_bytes(&g) * nrec);
        mbpi_pool_stop();
        return g_check_bad ? 1 : 0;
    }
    int pon = g_prof_on;
    g_prof_on = 0;
    for (int i = 0; i < warm; i++) { set_inputs(&g, in); run_graph(&g); }
    uint64_t *wall = calloc(iters, sizeof(uint64_t));
    g_prof_on = pon;
    for (int i = 0; i < iters; i++) {
        set_inputs(&g, in);
        uint64_t t0 = mbpi_now_ns();
        run_graph(&g);
        wall[i] = mbpi_now_ns() - t0;
    }
    if (g_prof_on) print_prof(&g, "graph", iters);
    { extern void k3_attn_summary(void), k3_t2_dma_summary(void); k3_attn_summary(); k3_t2_dma_summary(); }
    uint64_t mn = wall[0], mx = wall[0];
    for (int i = 0; i < iters; i++) { mn = wall[i] < mn ? wall[i] : mn; mx = wall[i] > mx ? wall[i] : mx; }
    printf("RESULT wall_ms_median=%.3f min=%.3f max=%.3f iters=%d check_mismatches=%ld\n",
           median(wall, iters) / 1e6, mn / 1e6, mx / 1e6, iters, g_check_bad);
    { extern int k3_dc_check; extern long k3_dc_bad; if (k3_dc_check) printf("DC_CHECK mismatches=%ld\n", k3_dc_bad); }
    { extern long k3_epik1_n; if (getenv("K3_EPIK1_DBG")) printf("EPIK1 blocks=%ld\n", k3_epik1_n); }
    { extern void k3_dc_prof_dump(mbpi_graph *); k3_dc_prof_dump(&g); }
    { extern void k3_q8_prof_dump(void); k3_q8_prof_dump(); }
    { extern void k3_s8_prof_dump(mbpi_graph *); k3_s8_prof_dump(&g); }
    { extern int g_silu_fast_cache[2]; if (g_silu_fast_cache[0] >= 0 || g_silu_fast_cache[1] >= 0)
        printf("SILU_FAST x100=%d a100=%d (1: fast form identical on all 65536 inputs, 0: vfdiv form, -1: not run)\n", g_silu_fast_cache[0], g_silu_fast_cache[1]); }
    const char *outp = argval(argc, argv, "--out", NULL);
    if (outp) {
        uint8_t *o = malloc(out_bytes(&g) * (size_t)nrec);
        get_outputs(&g, o);
        for (int r = 1; r < nrec; r++) {
            set_inputs(&g, in + (size_t)r * in_bytes(&g));
            run_graph(&g);
            get_outputs(&g, o + (size_t)r * out_bytes(&g));
        }
        write_file(outp, o, out_bytes(&g) * (size_t)nrec);
    }
    if (nrec > 1) printf("RESULT_RECORDS %d\n", nrec);
    mbpi_pool_stop();
    return g_check_bad ? 1 : 0;
}

/* feed: every op runs on the reference walk's values of its inputs; every op's outputs are dumped.
 * feed format: int64 count padded to 64 B, then count x [int64 tensor id, int64 nbytes, pad to 64 B, bytes
 * padded to 64 B]; dump format: int64 count, then count x [int64 id, int64 nbytes, bytes] (unpadded). */
static int cmd_feed(int argc, char **argv)
{
    mbpi_graph g = {0};
    load_graph(&g, argv[2], argv[3], argv[4]);
    int64_t n;
    uint8_t *f = read_file(argval(argc, argv, "--feed", NULL), &n);   /* before placement: see read_file */
    setup(argc, argv);
    k3_layout_mode = 0;                    /* the dump compares row-major tensors */
    prepare(&g);
    void **ref = calloc(g.n_tensors, sizeof(void *));
    int64_t cnt = *(int64_t *)f;
    uint8_t *p = f + 64;
    for (int64_t i = 0; i < cnt; i++) {
        int64_t id, nb;                    /* entries are not 8-byte aligned: no int64 derefs */
        memcpy(&id, p, 8);
        memcpy(&nb, p + 8, 8);
        p += 64;
        if (nb != (int64_t)tbytes(&g, (int)id)) {
            fprintf(stderr, "mb-interp feed: tensor %lld has %lld bytes, wants %zu\n", (long long)id, (long long)nb,
                    tbytes(&g, (int)id));
            return 2;
        }
        ref[id] = p;
        p += (nb + 63) & ~63ll;            /* entries padded to 64 bytes (A100 faults on misaligned memcpy) */
    }
    FILE *d = fopen(argval(argc, argv, "--dump", "dump.bin"), "wb");
    int64_t nout = 0;
    for (int i = 0; i < g.n_ops; i++) nout += g.ops[i].nout;
    fwrite(&nout, 8, 1, d);
    for (int i = 0; i < g.n_ops; i++) {
        mbpi_op *op = &g.ops[i];
        for (int j = 0; j < op->nin; j++) {
            int id = op->in[j];
            if (g.t[id].kind == TK_CONST) continue;
            if (!ref[id]) {
                fprintf(stderr, "mb-interp feed: no reference value for input %d of op %d\n", id, i);
                return 2;
            }
            memcpy(g.t[id].data, ref[id], tbytes(&g, id));
        }
        run_op(&g, op, i);
        for (int j = 0; j < op->nout; j++) {
            int64_t id = op->out[j], nb = (int64_t)tbytes(&g, op->out[j]);
            fwrite(&id, 8, 1, d);
            fwrite(&nb, 8, 1, d);
            fwrite(g.t[id].data, 1, (size_t)nb, d);
        }
    }
    fclose(d);
    { extern void k3_attn_summary(void), k3_t2_dma_summary(void); k3_attn_summary(); k3_t2_dma_summary(); }
    printf("RESULT feed_ops=%d check_mismatches=%ld\n", g.n_ops, g_check_bad);
    mbpi_pool_stop();
    return g_check_bad ? 1 : 0;
}

/* SmolVLA chunk: vision -> prefix -> steps x flow step, Euler x += dt v (dt = -1/steps), as
 * scripts/smolvla_int8/validate.py e2e. obs.bin: count x [pixels, lang, state, noise] (f32);
 * temb.bin: steps x 720 f32 (the sinusoidal time embedding at t = 1 + s dt). */
/* one SmolVLA chunk on the first observation (the --period-ms job of chunk) */
typedef struct { mbpi_graph *V, *Pg, *S; const uint8_t *r; const float *temb; float *x; int steps;
                 size_t pix, lang, state, noise; } chunk_job_ctx;
static void chunk_job(void *c_)
{
    chunk_job_ctx *c = c_;
    mbpi_graph *V = c->V, *Pg = c->Pg, *S = c->S;
    memcpy(V->t[V->inputs[0]].data, c->r, c->pix);
    run_graph(V);
    memcpy(Pg->t[Pg->inputs[0]].data, V->t[V->outputs[0]].data, tbytes(V, V->outputs[0]));
    memcpy(Pg->t[Pg->inputs[1]].data, c->r + c->pix, c->lang);
    memcpy(Pg->t[Pg->inputs[2]].data, c->r + c->pix + c->lang, c->state);
    run_graph(Pg);
    memcpy(S->t[S->inputs[0]].data, Pg->t[Pg->outputs[0]].data, tbytes(Pg, Pg->outputs[0]));
    memcpy(c->x, c->r + c->pix + c->lang + c->state, c->noise);
    const int nx = (int)(c->noise / 4);
    const float dt = -1.0f / c->steps;
    for (int s = 0; s < c->steps; s++) {
        memcpy(S->t[S->inputs[1]].data, c->x, c->noise);
        memcpy(S->t[S->inputs[2]].data, c->temb + (size_t)s * (tbytes(S, S->inputs[2]) / 4), tbytes(S, S->inputs[2]));
        run_graph(S);
        const float *v = S->t[S->outputs[0]].data;
        for (int i = 0; i < nx; i++) c->x[i] = c->x[i] + dt * v[i];
    }
}

static int cmd_chunk(int argc, char **argv)
{
    mbpi_graph V = {0}, Pg = {0}, S = {0};
    load_graph(&V, argv[2], argv[3], argv[4]);
    load_graph(&Pg, argv[5], argv[6], argv[7]);
    load_graph(&S, argv[8], argv[9], argv[10]);
    setup(argc, argv);
    prepare(&V);
    prepare(&Pg);
    prepare(&S);
    const int steps = atoi(argval(argc, argv, "--steps", "5"));
    const int iters = atoi(argval(argc, argv, "--iters", "1")), warm = atoi(argval(argc, argv, "--warm", "0"));
    const int nobs_max = atoi(argval(argc, argv, "--nobs", "1000000"));
    int64_t nb, tb;
    uint8_t *obs = read_file(argval(argc, argv, "--obs", NULL), &nb);
    float *temb = read_file(argval(argc, argv, "--temb", NULL), &tb);
    const size_t pix = tbytes(&V, V.inputs[0]), lang = tbytes(&Pg, Pg.inputs[1]),
                 state = tbytes(&Pg, Pg.inputs[2]), noise = tbytes(&S, S.inputs[1]);
    const size_t rec = pix + lang + state + noise;
    if (nb % rec || tb != (int64_t)(steps * tbytes(&S, S.inputs[2]))) {
        fprintf(stderr, "mb-interp chunk: obs %lld bytes not a multiple of %zu, or temb %lld bytes\n", (long long)nb,
                rec, (long long)tb);
        return 2;
    }
    if (tbytes(&V, V.outputs[0]) != tbytes(&Pg, Pg.inputs[0]) || tbytes(&Pg, Pg.outputs[0]) != tbytes(&S, S.inputs[0])) {
        fprintf(stderr, "mb-interp chunk: graph interfaces do not match\n");
        return 2;
    }
    int nobs = (int)(nb / rec);
    if (nobs > nobs_max) nobs = nobs_max;
    const int nx = (int)(noise / 4);
    float *x = malloc(noise), *acts = malloc(noise * (size_t)nobs);
    const float dt = -1.0f / steps;
    if (argval(argc, argv, "--period-ms", NULL)) {
        chunk_job_ctx c = {&V, &Pg, &S, obs, temb, x, steps, pix, lang, state, noise};
        const int r = periodic(argc, argv, chunk_job, &c, argval(argc, argv, "--name", "chunk"));
        if (argval(argc, argv, "--out", NULL)) write_file(argval(argc, argv, "--out", NULL), x, noise);
        return r;
    }
    uint64_t *tv = calloc((size_t)iters * nobs, 8), *tp = calloc((size_t)iters * nobs, 8),
             *ts = calloc((size_t)iters * nobs * steps, 8), *tc = calloc((size_t)iters * nobs, 8);
    int nt = 0, nts = 0;
    const int pon = g_prof_on;
    for (int o = 0; o < nobs; o++) {
        const uint8_t *r = obs + (size_t)o * rec;
        for (int it = -warm; it < iters; it++) {
            g_prof_on = pon && it >= 0 && o == 0;
            uint64_t c0 = mbpi_now_ns();
            memcpy(V.t[V.inputs[0]].data, r, pix);
            run_graph(&V);
            uint64_t c1 = mbpi_now_ns();
            memcpy(Pg.t[Pg.inputs[0]].data, V.t[V.outputs[0]].data, tbytes(&V, V.outputs[0]));
            memcpy(Pg.t[Pg.inputs[1]].data, r + pix, lang);
            memcpy(Pg.t[Pg.inputs[2]].data, r + pix + lang, state);
            run_graph(&Pg);
            uint64_t c2 = mbpi_now_ns();
            memcpy(S.t[S.inputs[0]].data, Pg.t[Pg.outputs[0]].data, tbytes(&Pg, Pg.outputs[0]));
            memcpy(x, r + pix + lang + state, noise);
            for (int s = 0; s < steps; s++) {
                uint64_t s0 = mbpi_now_ns();
                memcpy(S.t[S.inputs[1]].data, x, noise);
                memcpy(S.t[S.inputs[2]].data, temb + (size_t)s * (tbytes(&S, S.inputs[2]) / 4), tbytes(&S, S.inputs[2]));
                run_graph(&S);
                const float *v = S.t[S.outputs[0]].data;
                for (int i = 0; i < nx; i++) x[i] = x[i] + dt * v[i];
                if (it >= 0) ts[nts++] = mbpi_now_ns() - s0;
            }
            uint64_t c3 = mbpi_now_ns();
            if (it >= 0) {
                tv[nt] = c1 - c0;
                tp[nt] = c2 - c1;
                tc[nt] = c3 - c0;
                nt++;
            }
        }
        memcpy(acts + (size_t)o * nx, x, noise);
    }
    if (pon) {
        print_prof(&V, "vision", iters);
        print_prof(&Pg, "prefix", iters);
        print_prof(&S, "step", iters * steps);
    }
    { extern void k3_attn_summary(void), k3_t2_dma_summary(void); k3_attn_summary(); k3_t2_dma_summary(); }
    const double mv = median(tv, nt) / 1e6, mp = median(tp, nt) / 1e6, ms = median(ts, nts) / 1e6,
                 mc = median(tc, nt) / 1e6, mcmin = tc[0] / 1e6, mcmax = tc[nt - 1] / 1e6;
    printf("RESULT chunk nobs=%d iters=%d vision_ms=%.3f prefix_ms=%.3f step_ms=%.3f chunk_ms=%.3f "
           "chunk_min_ms=%.3f chunk_max_ms=%.3f check_mismatches=%ld\n",
           nobs, iters, mv, mp, ms, mc, mcmin, mcmax, g_check_bad);
    const char *outp = argval(argc, argv, "--out", NULL);
    if (outp) write_file(outp, acts, noise * (size_t)nobs);
    mbpi_pool_stop();
    return g_check_bad ? 1 : 0;
}

/* A thread must never change cluster (X100 vlenb 32 <-> A100 vlenb 128) while a frame that GCC sized
 * with `csrr vlenb` (scalable RVV spill slots) is live: the frame's offsets are recomputed with the new
 * vlenb and the function then reads and writes the wrong stack slots (seen as corrupted locals and a
 * return to pc 0). So main places a fresh thread first and runs everything in frames built after. */
/* bench M K N: one synthetic op of the given kind (default linear_dq_s8) on random data */
static void null_fn(void *ctx, int64_t u0, int64_t u1, int wid) { (void)ctx; (void)u0; (void)u1; (void)wid; }
static int cmd_bench(int argc, char **argv)
{
    if (!strcmp(argval(argc, argv, "--kind", ""), "null")) {     /* dispatch + barrier cost of mbpi_parallel */
        const int units = atoi(argv[2]), iters = atoi(argval(argc, argv, "--iters", "2000"));
        setup(argc, argv);
        uint64_t *t = calloc(iters, 8);
        for (int i = -100; i < iters; i++) {
            uint64_t t0 = mbpi_now_ns();
            mbpi_parallel(units, 1, null_fn, NULL);
            if (i >= 0) t[i] = mbpi_now_ns() - t0;
        }
        printf("RESULT bench null units=%d pool=%d workers=%d us_median=%.3f\n", units, mbpi_pool_mode, mbpi_pool_size(),
               median(t, iters) / 1e3);
        mbpi_pool_stop();
        return 0;
    }
    const int M = atoi(argv[2]), K = atoi(argv[3]), N = atoi(argv[4]);
    const int iters = atoi(argval(argc, argv, "--iters", "20"));
    const char *kind = argval(argc, argv, "--kind", "linear_dq_s8");
    if (!strcmp(kind, "bil")) {          /* k3_kernopt9 --bil check (pure vector): DA-V2's two upsampling geometries + odd sizes */
        extern long k3_bil_test(int H, int W, int C, int H2, int W2, unsigned seed);
        long bad = k3_bil_test(160, 216, 32, 280, 378, 11) + k3_bil_test(80, 108, 64, 160, 216, 12) + k3_bil_test(7, 9, 24, 13, 17, 13) +
                   k3_bil_test(5, 6, 72, 9, 11, 14);
        printf("RESULT bench bil cases=4 check_mismatches=%ld\n", bad);
        return 0;
    }
    if (!strcmp(kind, "xpb")) {          /* k3_kernopt9 --attn-xpb check (pure vector): nk 1..16, 3 seeds */
        extern long k3_attn_xpb_test(int nk, unsigned seed);
        long bad = 0;
        for (int n = 1; n <= 16; n++)
            for (unsigned sd = 1; sd <= 3; sd++) bad += k3_attn_xpb_test(n, sd * 104729u);
        printf("RESULT bench xpb cases=48 check_mismatches=%ld\n", bad);
        return 0;
    }
    if (!strcmp(kind, "xq")) {           /* k3_kernopt9 --attn-xq check (pure vector): every nrow 1..8, 4 seeds */
        extern long k3_attn_xq_test(int nrow, unsigned seed);
        long bad = 0;
        for (int n = 1; n <= 8; n++)
            for (unsigned sd = 1; sd <= 4; sd++) bad += k3_attn_xq_test(n, sd * 7919u);
#ifdef __riscv
        printf("RESULT bench xq vlenb=%d cases=32 check_mismatches=%ld\n", (int)__riscv_vlenb(), bad);
#else
        printf("RESULT bench xq cases=32 check_mismatches=%ld\n", bad);
#endif
        return 0;
    }
    if (!strcmp(kind, "i2cq")) {         /* fp16 NHWC im2col (KxK = argv[4], IC = argv[3], IH = IW = argv[2]) + quantize_rows_s8,
                                            fused path vs the reference ops: q8 and row scales compared byte for byte (k3_kernopt8) */
        const int IH = M, IC = K, KS = N, OH = IH, rows = OH * OH, KK = IC * KS * KS;
        mbpi_graph g = {0};
        g.n_tensors = 7; g.t = calloc(7, sizeof(mbpi_tensor));
        const int64_t ne[7] = {(int64_t)IH * IH * IC, (int64_t)rows * KK, KK, (int64_t)rows * KK, rows, (int64_t)rows * KK, rows};
        const int dts[7] = {DT_F16, DT_F16, DT_F32, DT_I8, DT_F32, DT_I8, DT_F32};
        for (int i = 0; i < 7; i++) {
            g.t[i].dtype = dts[i]; g.t[i].nelem = ne[i]; g.t[i].kind = i == 2 ? TK_CONST : TK_BUF;
            g.t[i].data = aligned_alloc(64, ((size_t)ne[i] * 4 + 127) & ~63ull); memset(g.t[i].data, 0, (size_t)ne[i] * 4);
        }
        srand(3);
        _Float16 *x = g.t[0].data; float *ci = g.t[2].data;
        for (int64_t i = 0; i < ne[0]; i++) x[i] = (_Float16)((rand() % 4001 - 2000) / (1.0f + rand() % 300));
        for (int i = 0; i < 64 && i < ne[0]; i++) x[i * 7 % ne[0]] = (_Float16)0.0f;     /* some zero rows' worth */
        for (int k = 0; k < KK; k++) ci[k] = 0.25f + (rand() % 1000) / 500.0f;
        if (atoi(argval(argc, argv, "--per", "0")))       /* k3_kernopt10: factors with period IC (the per-pixel i2px path) */
            for (int k = IC; k < KK; k++) ci[k] = ci[k % IC];
        { const char *e = argval(argc, argv, "--env", "");    /* k3_kernopt10: NAME=VAL for pk runs (pk passes no environment) */
          if (*e) { char nm[64]; const char *eq = strchr(e, '='); if (eq && eq - e < 63) { memcpy(nm, e, (size_t)(eq - e)); nm[eq - e] = 0; setenv(nm, eq + 1, 1); } } }
        g.n_ops = 2; g.ops = calloc(2, sizeof(mbpi_op));
        mbpi_op *im = &g.ops[0], *qo = &g.ops[1];
        im->kind = K_IM2COL; im->nin = 1; im->nout = 1; im->in[0] = 0; im->out[0] = 1; im->f16 = 1;
        const int64_t ip[14] = {IC, IH, IH, OH, OH, KS, KS, 1, 1, KS / 2, KS / 2, 1, 1, 1};
        memcpy(im->ip, ip, sizeof ip);
        qo->kind = K_QUANTIZE_ROWS_S8; qo->nin = 2; qo->nout = 2; qo->in[0] = 1; qo->in[1] = 2; qo->out[0] = 3; qo->out[1] = 4; qo->f16 = 1;
        qo->ip[0] = rows; qo->ip[1] = KK;
        setup(argc, argv);
        im->impl = k3_f16_prepare(&g, im) ? 5 : 0;
        qo->impl = k3_f16_prepare(&g, qo) ? 5 : 0;
        uint64_t *t = calloc(iters, 8);
        for (int i = -1; i < iters; i++) {
            uint64_t t0 = mbpi_now_ns();
            if (im->impl == 4) k3_rowq_run(&g, im); else { mbpi_ref_run(&g, im); mbpi_ref_run(&g, qo); }
            if (i >= 0) t[i] = mbpi_now_ns() - t0;
        }
        /* reference into tensors 5, 6 */
        mbpi_op r1 = *im, r2 = *qo; r2.out[0] = 5; r2.out[1] = 6;
        mbpi_ref_run(&g, &r1); mbpi_ref_run(&g, &r2);
        long bad = (long)(memcmp(g.t[3].data, g.t[5].data, (size_t)rows * KK) != 0) + (long)(memcmp(g.t[4].data, g.t[6].data, (size_t)rows * 4) != 0);
        printf("RESULT bench i2cq IH=%d IC=%d K=%d rows=%d impl=%d ms=%.4f check_mismatches=%ld\n", IH, IC, KS, rows, im->impl,
               median(t, iters) / 1e6, bad);
        mbpi_pool_stop();
        return 0;
    }
    if (!strcmp(kind, "matmul_bil")) {   /* fp16 A [M, K] x constant bilinear (align corners) B [K, N] (k3_kernopt8 --hsmm check) */
        mbpi_graph g = {0};
        g.n_tensors = 3;
        g.t = calloc(3, sizeof(mbpi_tensor));
        const int64_t ne[3] = {(int64_t)M * K, (int64_t)K * N, (int64_t)M * N};
        for (int i = 0; i < 3; i++) {
            g.t[i].dtype = DT_F16; g.t[i].nelem = ne[i]; g.t[i].kind = i == 1 ? TK_CONST : TK_BUF;
            g.t[i].data = aligned_alloc(64, ((size_t)ne[i] * 2 + 127) & ~63ull);
            memset(g.t[i].data, 0, (size_t)ne[i] * 2);
        }
        srand(1);
        _Float16 *a = g.t[0].data, *b = g.t[1].data;
        for (int64_t i = 0; i < ne[0]; i++) a[i] = (_Float16)((rand() % 2001 - 1000) / 37.0f);
        a[0] = (_Float16)-0.0f; a[1] = (_Float16)65504.0f; a[2] = (_Float16)-65504.0f; a[3] = (_Float16)6e-8f; a[4] = (_Float16)0.0f;
        for (int n = 0; n < N; n++) {           /* src = n (K - 1) / (N - 1): taps floor, floor + 1 */
            const double x = N > 1 ? (double)n * (K - 1) / (N - 1) : 0.0;
            const int k0 = (int)x; const double f = x - k0;
            b[(size_t)k0 * N + n] = (_Float16)(1.0 - f);
            if (k0 + 1 < K && f > 0) b[(size_t)(k0 + 1) * N + n] = (_Float16)f;
        }
        mbpi_op op = {0};
        op.kind = K_MATMUL; op.nin = 2; op.nout = 1; op.in[0] = 0; op.in[1] = 1; op.out[0] = 2;
        op.ip[0] = M; op.ip[1] = K; op.ip[2] = N; op.f16 = 1;
        setup(argc, argv);
        op.impl = mbpi_backend == BK_REF ? 0 : (k3_f16_prepare(&g, &op) ? 5 : 0);
        uint64_t *t = calloc(iters, 8);
        for (int i = -1; i < iters; i++) {
            uint64_t t0 = mbpi_now_ns();
            if (op.impl == 5) k3_f16_run(&g, &op); else mbpi_ref_run(&g, &op);
            if (i >= 0) t[i] = mbpi_now_ns() - t0;
        }
        if (g_check) check_op(&g, &op, 0);
        printf("RESULT bench matmul_bil M=%d K=%d N=%d impl=%d sparse=%d ms=%.4f check_mismatches=%ld\n", M, K, N, op.impl,
               op.prep.wpack != NULL, median(t, iters) / 1e6, g_check_bad);
        mbpi_pool_stop();
        return 0;
    }
    if (!strcmp(kind, "conv_f16")) {     /* (k3_a100ime) fp16 conv2d N = 1: bench IC H W --oc OC --k K --pad P --stride S */
        const int IC = M, IH = K, IW = N, OC = atoi(argval(argc, argv, "--oc", "64")), KS = atoi(argval(argc, argv, "--k", "3"));
        const int PD = atoi(argval(argc, argv, "--pad", "1")), SD = atoi(argval(argc, argv, "--stride", "1"));
        const int OH = (IH + 2 * PD - KS) / SD + 1, OW = (IW + 2 * PD - KS) / SD + 1;
        mbpi_graph g = {0};
        g.n_tensors = 2;
        g.t = calloc(2, sizeof(mbpi_tensor));
        const int64_t ne[2] = {(int64_t)IC * IH * IW, (int64_t)OC * OH * OW};
        for (int i = 0; i < 2; i++) {
            g.t[i].dtype = DT_F16; g.t[i].nelem = ne[i]; g.t[i].kind = TK_BUF;
            g.t[i].data = aligned_alloc(64, ((size_t)ne[i] * 2 + 127) & ~63ull);
        }
        srand(3);
        _Float16 *x = g.t[0].data, *wt = malloc(sizeof(_Float16) * (size_t)OC * IC * KS * KS + 64), *bi = malloc(sizeof(_Float16) * (size_t)OC + 64);
        for (int64_t j = 0; j < ne[0]; j++) x[j] = (_Float16)((rand() % 2001 - 1000) / 500.0f);
        if (atoi(argval(argc, argv, "--sub", "0"))) for (int64_t j = 0; j < ne[0]; j += 7) x[j] = (_Float16)((rand() % 1000 + 1) * 5.9604645e-08f);
        for (int64_t j = 0; j < (int64_t)OC * IC * KS * KS; j++) wt[j] = (_Float16)((rand() % 2001 - 1000) / (500.0f * KS * 8));
        for (int j = 0; j < OC; j++) bi[j] = (_Float16)((rand() % 201 - 100) / 100.0f);
        mbpi_op op = {0};
        op.kind = K_CONV2D; op.nin = 1; op.nout = 1; op.in[0] = 0; op.out[0] = 1; op.f16 = 1;
        const int64_t ip[16] = {1, IC, IH, IW, OC, OH, OW, KS, KS, SD, SD, PD, PD, 1, 1, 1};
        memcpy(op.ip, ip, sizeof ip);
        op.ip[K3_IP_WF16] = 3; op.ip[K3_IP_WN] = (int64_t)OC * IC * KS * KS; op.ip[K3_IP_WN + 1] = OC;
        op.wp[0] = wt; op.wp[1] = bi;
        setup(argc, argv);
        op.impl = mbpi_backend == BK_REF ? 0 : (k3_f16_prepare(&g, &op) ? 5 : 0);
        uint64_t *t = calloc(iters, 8);
        for (int i = -1; i < iters; i++) {
            uint64_t t0 = mbpi_now_ns();
            if (op.impl == 5) k3_f16_run(&g, &op); else mbpi_ref_run(&g, &op);
            if (i >= 0) t[i] = mbpi_now_ns() - t0;
        }
        if (g_check) check_op(&g, &op, 0);
        if (g_hime_check && op.hime) hime_check_op(&g, &op, 0);
        const double ms = median(t, iters) / 1e6;
        printf("RESULT bench conv_f16 IC=%d H=%d W=%d OC=%d K=%d pad=%d stride=%d hime=%d ms=%.4f mac_per_ns=%.1f check_mismatches=%ld\n", IC, IH, IW,
               OC, KS, PD, SD, op.hime, ms, (double)OC * OH * OW * IC * KS * KS / (ms * 1e6), g_check_bad);
        mbpi_pool_stop();
        return 0;
    }
    if (!strcmp(kind, "bmm_f16")) {      /* (k3_a100ime) fp16 bmm_strided: --heads H, --bn 1 = B with unit n-stride */
        const int H = atoi(argval(argc, argv, "--heads", "1")), bn = atoi(argval(argc, argv, "--bn", "0"));
        mbpi_graph g = {0};
        g.n_tensors = 3;
        g.t = calloc(3, sizeof(mbpi_tensor));
        const int64_t ne[3] = {(int64_t)H * M * K, (int64_t)H * K * N, (int64_t)H * M * N};
        for (int i = 0; i < 3; i++) {
            g.t[i].dtype = DT_F16; g.t[i].nelem = ne[i]; g.t[i].kind = TK_BUF;
            g.t[i].data = aligned_alloc(64, ((size_t)ne[i] * 2 + 127) & ~63ull);
        }
        srand(2);
        for (int i = 0; i < 2; i++)
            for (int64_t j = 0; j < ne[i]; j++) ((_Float16 *)g.t[i].data)[j] = (_Float16)((rand() % 2001 - 1000) / 500.0f);
        mbpi_op op = {0};
        op.kind = K_BMM_STRIDED; op.nin = 2; op.nout = 1; op.in[0] = 0; op.in[1] = 1; op.out[0] = 2; op.f16 = 1;
        const int64_t ip[21] = {1, H, M, K, N, 0, 0, (int64_t)M * K, K, 1, 0, 0, (int64_t)K * N, bn ? N : 1, bn ? 1 : K,
                                0, 0, (int64_t)M * N, N, 1, (int64_t)H * M * N};
        memcpy(op.ip, ip, sizeof ip);
        setup(argc, argv);
        op.impl = mbpi_backend == BK_REF ? 0 : (k3_f16_prepare(&g, &op) ? 5 : 0);
        uint64_t *t = calloc(iters, 8);
        for (int i = -2; i < iters; i++) {
            uint64_t t0 = mbpi_now_ns();
            if (op.impl == 5) k3_f16_run(&g, &op); else mbpi_ref_run(&g, &op);
            if (i >= 0) t[i] = mbpi_now_ns() - t0;
        }
        if (g_check) check_op(&g, &op, 0);
        if (g_hime_check && op.hime) hime_check_op(&g, &op, 0);
        const double ms = median(t, iters) / 1e6;
        printf("RESULT bench bmm_f16 H=%d M=%d K=%d N=%d bn=%d hime=%d ms=%.4f mac_per_ns=%.1f check_mismatches=%ld\n", H, M, K, N, bn,
               op.hime, ms, (double)H * M * K * N / (ms * 1e6), g_check_bad);
        mbpi_pool_stop();
        return 0;
    }
    mbpi_graph g = {0};
    g.n_tensors = 4;
    g.t = calloc(4, sizeof(mbpi_tensor));
    int f16 = !strcmp(kind, "linear_f16");
    int f32 = !strcmp(kind, "linear") || f16;
    int64_t ne[4] = {(int64_t)M * K, M, (int64_t)M * N, 0};
    int dt[4] = {f16 ? DT_F16 : f32 ? DT_F32 : DT_I8, DT_F32, f16 ? DT_F16 : DT_F32, DT_F32};
    for (int i = 0; i < 3; i++) {
        g.t[i].dtype = dt[i];
        g.t[i].nelem = ne[i];
        g.t[i].data = aligned_alloc(64, ((size_t)ne[i] * 4 + 127) & ~63ull);
    }
    srand(1);
    int8_t *x = g.t[0].data;
    float *xf = g.t[0].data;
    for (int64_t i = 0; i < ne[0]; i++) {
        if (f16) ((_Float16 *)xf)[i] = (_Float16)((rand() % 255 - 127) / 64.0f);
        else if (f32) xf[i] = (rand() % 255 - 127) / 64.0f;
        else x[i] = (int8_t)(rand() % 255 - 127);
    }
    if (f16 && atoi(argval(argc, argv, "--sub", "0")))   /* (k3_a100ime) every 5th activation a binary16 subnormal */
        for (int64_t i = 0; i < ne[0]; i += 5) ((_Float16 *)xf)[i] = (_Float16)((rand() % 1000 + 1) * 5.9604645e-08f);
    for (int i = 0; i < M; i++) ((float *)g.t[1].data)[i] = 1e-3f * (1 + rand() % 100);
    mbpi_op op = {0};
    op.kind = f32 ? K_LINEAR : K_LINEAR_DQ_S8;
    op.nin = f32 ? 1 : 2;
    op.nout = 1;
    op.in[0] = 0; op.in[1] = 1; op.out[0] = 2;
    op.ip[0] = M; op.ip[1] = K; op.ip[2] = N;
    void *w = aligned_alloc(64, (size_t)N * K * 4 + 64);
    float *ws = malloc(4 * (size_t)N), *b = malloc(4 * (size_t)N);
    for (int64_t i = 0; i < (int64_t)N * K; i++) {
        if (f16) ((_Float16 *)w)[i] = (_Float16)((rand() % 255 - 127) / 64.0f);
        else if (f32) ((float *)w)[i] = (rand() % 255 - 127) / 64.0f;
        else ((int8_t *)w)[i] = (int8_t)(rand() % 255 - 127);
    }
    for (int i = 0; i < N; i++) {
        ws[i] = 1e-3f * (1 + rand() % 100);
        b[i] = 0.01f * (rand() % 100);
        if (f16) ((_Float16 *)b)[i] = (_Float16)b[i];
    }
    op.wp[0] = w; op.wp[1] = b; op.wp[2] = ws;
    if (f16) {
        op.ip[K3_IP_WN] = (int64_t)N * K;
        op.ip[K3_IP_WN + 1] = N;
        op.ip[K3_IP_WF16] = 3;
        op.f16 = 1;
    }
    setup(argc, argv);
    op.impl = mbpi_backend == BK_REF ? 0 : f16 ? (k3_f16_prepare(&g, &op) ? 5 : 0) : k3_opt_prepare(&g, &op);
    /* --wcopies C: C copies of the op with their own weights, run in turn (weights streamed from DRAM when C x the
     * weight bytes exceeds the caches) */
    const int nc = atoi(argval(argc, argv, "--wcopies", "1"));
    mbpi_op *ops = calloc(nc > 1 ? nc : 1, sizeof(mbpi_op));
    ops[0] = op;
    for (int c = 1; c < nc; c++) {
        ops[c] = op;
        memset(&ops[c].prep, 0, sizeof ops[c].prep);
        memset(ops[c].wf32, 0, sizeof ops[c].wf32);
        void *wc = aligned_alloc(64, (size_t)N * K * 4 + 64);
        memcpy(wc, w, (size_t)N * K * (f16 ? 2 : f32 ? 4 : 1));
        ops[c].wp[0] = wc;
        ops[c].impl = mbpi_backend == BK_REF ? 0 : f16 ? (k3_f16_prepare(&g, &ops[c]) ? 5 : 0) : k3_opt_prepare(&g, &ops[c]);
    }
    uint64_t *t = calloc(iters, 8);
    for (int i = -2; i < iters; i++) {
        mbpi_op *o = &ops[(i + 2) % (nc > 1 ? nc : 1)];
        uint64_t t0 = mbpi_now_ns();
        if (o->impl == 5) k3_f16_run(&g, o); else if (o->impl) k3_opt_run(&g, o); else mbpi_ref_run(&g, o);
        if (i >= 0) t[i] = mbpi_now_ns() - t0;
    }
    if (g_check) check_op(&g, &op, 0);
    if (g_hime_check && op.hime) hime_check_op(&g, &op, 0);
    const double ms = median(t, iters) / 1e6;
    printf("RESULT bench %s M=%d K=%d N=%d hime=%d ms=%.4f mac_per_ns=%.1f check_mismatches=%ld\n", kind, M, K, N, op.hime, ms,
           (double)M * K * N / (ms * 1e6), g_check_bad);
    mbpi_pool_stop();
    return 0;
}

/* DDPM loop for the diffusion student: x <- step(eps(x, temb[t], cond), t, x) for the host-given
 * schedule. ddpm.bin per window: cond [Tc*Dc], x_init [n], noise [steps][n]; sched.bin: steps x
 * [temb row index, sqrt(1-a_t), sqrt(a_t), c_x0, c_x, sigma] (float64, the python floats of policies.DDPM),
 * temb.bin: rows of the timestep sinusoid. Same fp32 arithmetic order as policies.DDPM.step. */
/* one denoised action of the diffusion student on the first window (the --period-ms job of ddpm) */
typedef struct { mbpi_graph *G; const float *r; const double *sch; const float *temb; float *x; int steps;
                 size_t n, nc, ne; mbpi_rowinv *ri; } ddpm_job_ctx;
static void ddpm_job(void *c_)
{
    ddpm_job_ctx *c = c_;
    mbpi_graph *G = c->G;
    const int ix = G->inputs[0], it_ = G->inputs[1], ic = G->inputs[2];
    memcpy(G->t[ic].data, c->r, c->nc * 4);
    memcpy(c->x, c->r + c->nc, c->n * 4);
    for (int s = 0; s < c->steps; s++) {
        const double *cc = c->sch + s * 6;
        memcpy(G->t[ix].data, c->x, c->n * 4);
        memcpy(G->t[it_].data, c->temb + (size_t)cc[0] * c->ne, c->ne * 4);
        if (c->ri) mbpi_rowinv_apply(G, c->ri, s > 0);
        run_graph(G);
        const float *eps = G->t[G->outputs[0]].data, *nz = c->r + c->nc + c->n + (size_t)s * c->n;
        for (size_t i = 0; i < c->n; i++) {
            float x0 = (c->x[i] - (float)cc[1] * eps[i]) / (float)cc[2];
            x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
            float m = (float)cc[3] * x0 + (float)cc[4] * c->x[i];
            if (cc[5] > 0) m = m + (float)cc[5] * nz[i];
            c->x[i] = m;
        }
    }
    if (c->ri) mbpi_rowinv_apply(G, c->ri, 0);
}

static int cmd_ddpm(int argc, char **argv)
{
    mbpi_graph G = {0};
    load_graph(&G, argv[2], argv[3], argv[4]);
    int64_t nb, sb, tb;
    uint8_t *win = read_file(argval(argc, argv, "--win", NULL), &nb);
    double *sch = read_file(argval(argc, argv, "--sched", NULL), &sb);
    float *temb = read_file(argval(argc, argv, "--temb", NULL), &tb);
    setup(argc, argv);
    prepare(&G);
    const int steps = (int)(sb / (6 * 8)), iters = atoi(argval(argc, argv, "--iters", "1"));
    const int ix = G.inputs[0], it_ = G.inputs[1], ic = G.inputs[2];
    const size_t n = (size_t)G.t[ix].nelem, nc = (size_t)G.t[ic].nelem, ne = (size_t)G.t[it_].nelem;
    const size_t rec = (nc + n + (size_t)steps * n) * 4;
    const int nw = (int)(nb / rec);
    float *x = malloc(n * 4), *out = malloc(n * 4 * (size_t)nw);
    /* --ddpm-hoist 1 (default): steps after the first of an action skip the cond-only ops and recompute only
     * the variant rows of row-wise ops (rowinv.c; byte-identical) */
    mbpi_rowinv *ri = NULL;
    if (atoi(argval(argc, argv, "--ddpm-hoist", "1")) && steps > 1) {
        const int var[2] = {ix, it_};
        ri = mbpi_rowinv_plan(&G, var, 2);
        int ns, nsh;
        mbpi_rowinv_counts(ri, &ns, &nsh);
        printf("ROWINV ddpm skipped_ops=%d shortened_ops=%d\n", ns, nsh);
    }
    if (argval(argc, argv, "--period-ms", NULL)) {
        ddpm_job_ctx c = {&G, (const float *)win, sch, temb, x, steps, n, nc, ne, ri};
        const int r = periodic(argc, argv, ddpm_job, &c, argval(argc, argv, "--name", "ddpm"));
        if (argval(argc, argv, "--out", NULL)) write_file(argval(argc, argv, "--out", NULL), x, n * 4);
        return r;
    }
    uint64_t *ts = calloc((size_t)nw * iters * steps + 1, 8), *ta = calloc((size_t)nw * iters + 1, 8);
    int nts = 0, nta = 0;
    const int pon = g_prof_on;
    g_prof_on = 0;
    for (int w = 0; w < nw; w++) {
        const float *r = (const float *)(win + (size_t)w * rec);
        for (int it = 0; it < iters; it++) {
            g_prof_on = pon && w == 0;
            uint64_t a0 = mbpi_now_ns();
            memcpy(G.t[ic].data, r, nc * 4);
            memcpy(x, r + nc, n * 4);
            for (int s = 0; s < steps; s++) {
                const double *c = sch + s * 6;
                uint64_t s0 = mbpi_now_ns();
                memcpy(G.t[ix].data, x, n * 4);
                memcpy(G.t[it_].data, temb + (size_t)c[0] * ne, ne * 4);
                if (ri) mbpi_rowinv_apply(&G, ri, s > 0);
                run_graph(&G);
                ts[nts++] = mbpi_now_ns() - s0;
                const float *eps = G.t[G.outputs[0]].data, *nz = r + nc + n + (size_t)s * n;
                for (size_t i = 0; i < n; i++) {
                    float x0 = (x[i] - (float)c[1] * eps[i]) / (float)c[2];
                    x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
                    float m = (float)c[3] * x0 + (float)c[4] * x[i];
                    if (c[5] > 0) m = m + (float)c[5] * nz[i];
                    x[i] = m;
                }
            }
            ta[nta++] = mbpi_now_ns() - a0;
            if (ri) mbpi_rowinv_apply(&G, ri, 0);
        }
        memcpy(out + (size_t)w * n, x, n * 4);
    }
    if (pon) print_prof(&G, "step", iters * steps);
    { extern void k3_attn_summary(void), k3_t2_dma_summary(void); k3_attn_summary(); k3_t2_dma_summary(); }
    const double mstep = median(ts, nts) / 1e6, mact = median(ta, nta) / 1e6;
    printf("RESULT ddpm windows=%d steps=%d iters=%d step_ms=%.3f action_ms=%.3f check_mismatches=%ld\n", nw, steps, iters, mstep, mact, g_check_bad);
    const char *outp = argval(argc, argv, "--out", NULL);
    if (outp) write_file(outp, out, n * 4 * (size_t)nw);
    mbpi_pool_stop();
    return 0;
}

/* peak resident set (VmHWM) and the loaded blobs, for the memory footprint */
static void print_mem(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long hwm = -1, rss = -1;
    if (f) {
        while (fgets(line, sizeof line, f)) {
            if (!strncmp(line, "VmHWM:", 6)) hwm = strtol(line + 6, NULL, 10);
            if (!strncmp(line, "VmRSS:", 6)) rss = strtol(line + 6, NULL, 10);
        }
        fclose(f);
    }
    printf("MEM vmhwm_kb=%ld vmrss_kb=%ld\n", hwm, rss);
}

/* ---- llm: decoder-only LLM driver (k3-lang; host side of the language-event intent parser, models/qwen_parser.py:
 * G group plans of N layers with an external KV cache + a head plan; the plan-interpreter form of the VENTUNO
 * harness_hexagon/src/htp_llm.c, same files and the same host loop):
 *   mb-interp llm DIR --groups G --prompts PROMPTS.bin --emb EMB16.bin --stop STOP.bin [--maxnew 20 --iters 1 --warm 0
 *                 --nutt K --out GEN.bin --head-dim 128 --kv-heads 2 --kv-out PREFIX] [--cpus ... --backend ... --check --prof]
 * --kv-out (suite-ports): each group's KV cache input after the prefix -> PREFIX.g<i>.bin (the walker's llm model loads it).
 * DIR/g<i>.{plan,wblob,cblob}: x [1,T,d], kv [2N,S,kvd], cos, sin [T,1,D/2], bias [T,S+T] -> x' [1,T,d],
 * kv_new [2N,T,kvd]; DIR/head.{plan,wblob,cblob}: x [1,1,d] -> logits [1,V] (or column blocks, concatenated in order).
 * PROMPTS.bin int32: P, P prefix ids, then per utterance n, n ids. EMB16.bin binary16 [V,d]. STOP.bin uint8 [V].
 * The prefix is prefilled once; its cache rows stay in the groups' kv inputs and every utterance restarts at P (rows
 * >= P are masked by the bias until rewritten). Greedy decode (first maximum), one T-row call per token (1 real row).
 * GEN.bin int32 per utterance: count, then maxnew ids (padded with -1). RESULT llm: medians of prefill / decode step /
 * parse (utterance tokens in -> stop token). */
typedef struct {
    mbpi_graph G[16], H;
    int ng, T, S, N, d, kvd, half, V;
    float *cos, *sin, *bias, *logits;
    const uint16_t *emb;
    uint64_t t_grp[16], t_head, t_host;
    int ncalls;
} llm_t;
static float llm_h2f(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float)v; }
static float *llm_in(mbpi_graph *g, int i) { return (float *)g->t[g->inputs[i]].data; }
static float *llm_out(mbpi_graph *g, int i) { return (float *)g->t[g->outputs[i]].data; }
static const float *llm_step(llm_t *L, const int *ids, int n, int pos)
{
    const int T = L->T, S = L->S, d = L->d, half = L->half;
    uint64_t h0 = mbpi_now_ns();
    float *x = llm_in(&L->G[0], 0);
    for (int r = 0; r < T; r++) {
        const uint16_t *e = L->emb + (size_t)ids[r < n ? r : n - 1] * d;
        for (int c = 0; c < d; c++) x[(size_t)r * d + c] = llm_h2f(e[c]);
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
    L->t_host += mbpi_now_ns() - h0;
    for (int g = 0; g < L->ng; g++) {
        mbpi_graph *G = &L->G[g];
        uint64_t t0 = mbpi_now_ns();
        if (g) memcpy(llm_in(G, 0), llm_out(&L->G[g - 1], 0), (size_t)T * d * 4);
        memcpy(llm_in(G, 2), L->cos, (size_t)T * half * 4);
        memcpy(llm_in(G, 3), L->sin, (size_t)T * half * 4);
        memcpy(llm_in(G, 4), L->bias, (size_t)T * (S + T) * 4);
        run_graph(G);
        float *kv = llm_in(G, 1);                      /* the n real rows' K / V into the cache input at pos */
        const float *kn = llm_out(G, 1);
        for (int l = 0; l < 2 * L->N; l++)
            memcpy(kv + ((size_t)l * S + pos) * L->kvd, kn + (size_t)l * T * L->kvd, (size_t)n * L->kvd * 4);
        L->t_grp[g] += mbpi_now_ns() - t0;
    }
    uint64_t t0 = mbpi_now_ns();
    memcpy(llm_in(&L->H, 0), llm_out(&L->G[L->ng - 1], 0) + (size_t)(n - 1) * d, (size_t)d * 4);
    run_graph(&L->H);
    L->t_head += mbpi_now_ns() - t0;
    L->ncalls++;
    if (L->H.n_out == 1) return llm_out(&L->H, 0);
    size_t o = 0;
    for (int i = 0; i < L->H.n_out; i++) {
        const size_t nb = tbytes(&L->H, L->H.outputs[i]);
        memcpy((uint8_t *)L->logits + o, llm_out(&L->H, i), nb);
        o += nb;
    }
    return L->logits;
}
static int llm_argmax(const float *v, int n)
{
    int b = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[b]) b = i;
    return b;
}
static double llm_q(uint64_t *v, int n, double q)
{
    if (n <= 0) return 0;
    qsort(v, n, sizeof(uint64_t), cmp_u64);
    return v[(int)(q * (n - 1) + 0.5)] / 1e6;
}
/* (suite-ports) one command of the walker's llm model: the next utterance (cycling), NCALLS calls = its prefill + greedy
 * decode steps without the stop check (fixed-length command, the VENTUNO form); tokens of the last job in gen */
typedef struct { llm_t *L; const int **ustart; int nutt, P, ncalls; uint64_t jobs; int gen[64]; } llm_job_ctx;
static void llm_job(void *c_)
{
    llm_job_ctx *c = c_;
    const int k = (int)(c->jobs % (uint64_t)c->nutt), n = c->ustart[k][0];
    int pos = c->P;
    const float *lg = llm_step(c->L, c->ustart[k] + 1, n, pos);
    pos += n;
    for (int i = 0; i < c->ncalls && i < 64; i++) {
        const int tok = llm_argmax(lg, c->L->V);
        c->gen[i] = tok;
        if (i + 1 < c->ncalls) lg = llm_step(c->L, &tok, 1, pos++);
    }
    c->jobs++;
}
static int cmd_llm(int argc, char **argv)
{
    static llm_t L;
    const char *dir = argv[2];
    L.ng = atoi(argval(argc, argv, "--groups", "4"));
    g_wmap = atoi(argval(argc, argv, "--wmap", "1"));
    if (L.ng < 1 || L.ng > 16) { fprintf(stderr, "mb-interp llm: --groups 1..16\n"); return 2; }
    char a[1024], b[1024], c[1024];
    for (int g = 0; g < L.ng; g++) {
        snprintf(a, sizeof a, "%s/g%d.plan", dir, g); snprintf(b, sizeof b, "%s/g%d.wblob", dir, g);
        snprintf(c, sizeof c, "%s/g%d.cblob", dir, g);
        load_graph(&L.G[g], a, b, c);
    }
    snprintf(a, sizeof a, "%s/head.plan", dir); snprintf(b, sizeof b, "%s/head.wblob", dir); snprintf(c, sizeof c, "%s/head.cblob", dir);
    load_graph(&L.H, a, b, c);
    setup(argc, argv);
    uint64_t tl0 = mbpi_now_ns();
    for (int g = 0; g < L.ng; g++) { char t[16]; snprintf(t, sizeof t, "g%d", g); prepare_tag(&L.G[g], t); wblob_release(&L.G[g]); }
    prepare_tag(&L.H, "head");
    wblob_release(&L.H);
    printf("LLM_PREPARE ms=%.0f wmap=%d\n", (mbpi_now_ns() - tl0) / 1e6, g_wmap);
    mbpi_graph *G0 = &L.G[0];
    const int D = atoi(argval(argc, argv, "--head-dim", "128")), kvh = atoi(argval(argc, argv, "--kv-heads", "2"));
    L.half = D / 2;
    L.T = (int)(tbytes(G0, G0->inputs[2]) / 4 / L.half);
    L.d = (int)(tbytes(G0, G0->inputs[0]) / 4 / L.T);
    L.kvd = kvh * D;
    L.N = (int)(tbytes(G0, G0->outputs[1]) / 4 / ((size_t)L.T * L.kvd) / 2);
    L.S = (int)(tbytes(G0, G0->inputs[4]) / 4 / L.T) - L.T;
    for (int g = 0; g < L.ng; g++) {
        mbpi_graph *G = &L.G[g];
        if (G->n_in != 5 || G->n_out != 2 || tbytes(G, G->inputs[1]) != (size_t)2 * L.N * L.S * L.kvd * 4 ||
            G->t[G->inputs[0]].dtype != DT_F32 || G->t[G->inputs[1]].dtype != DT_F32 || G->t[G->outputs[0]].dtype != DT_F32) {
            fprintf(stderr, "mb-interp llm: group %d interface does not match (fp32 x, kv, cos, sin, bias -> x', kv_new)\n", g);
            return 2;
        }
    }
    L.V = 0;
    for (int i = 0; i < L.H.n_out; i++) L.V += (int)(tbytes(&L.H, L.H.outputs[i]) / 4);
    printf("LLM_SHAPE groups=%d T=%d S=%d N=%d d=%d kvd=%d V=%d head_outputs=%d\n", L.ng, L.T, L.S, L.N, L.d, L.kvd, L.V, L.H.n_out);
    int64_t nb, ne, ns;
    int *pr = read_file(argval(argc, argv, "--prompts", NULL), &nb);
    L.emb = g_wmap ? map_file(argval(argc, argv, "--emb", NULL), &ne) : read_file(argval(argc, argv, "--emb", NULL), &ne);
    uint8_t *stop = read_file(argval(argc, argv, "--stop", NULL), &ns);
    if (ne != (int64_t)L.V * L.d * 2 || ns != L.V) { fprintf(stderr, "mb-interp llm: emb %lld / stop %lld bytes do not match V=%d d=%d\n", (long long)ne, (long long)ns, L.V, L.d); return 2; }
    const int maxnew = atoi(argval(argc, argv, "--maxnew", "20")), iters = atoi(argval(argc, argv, "--iters", "1")),
              warm = atoi(argval(argc, argv, "--warm", "0")), nutt_max = atoi(argval(argc, argv, "--nutt", "1000000"));
    L.logits = malloc((size_t)L.V * 4);
    L.cos = malloc((size_t)L.T * L.half * 4); L.sin = malloc((size_t)L.T * L.half * 4);
    L.bias = malloc((size_t)L.T * (L.S + L.T) * 4);
    const int P = pr[0];
    const int *pids = pr + 1, *u = pids + P, *uend = (const int *)((const char *)pr + nb);
    static const int *ustart[8192];
    int nutt = 0;
    while (u < uend && nutt < 8192 && nutt < nutt_max) { ustart[nutt++] = u; u += 1 + u[0]; }
    for (int g = 0; g < L.ng; g++) memset(llm_in(&L.G[g], 1), 0, tbytes(&L.G[g], L.G[g].inputs[1]));
    double tp[2];
    const int pon = g_prof_on;
    g_prof_on = 0;
    const int preps = atoi(argval(argc, argv, "--prefix-reps", "2"));   /* 2: cold + warm timing; 1 on slow hosts */
    tp[1] = 0;
    for (int rep = 0; rep < preps && rep < 2; rep++) {
        uint64_t t0 = mbpi_now_ns();
        for (int i = 0; i < P; i += L.T) llm_step(&L, pids + i, P - i < L.T ? P - i : L.T, i);
        tp[rep] = (mbpi_now_ns() - t0) / 1e6;
    }
    printf("LLM_PREFIX P=%d calls=%d cold_ms=%.1f warm_ms=%.1f\n", P, (P + L.T - 1) / L.T, tp[0], tp[1]);
    if (argval(argc, argv, "--kv-out", NULL)) {   /* (suite-ports) each group's kv input after the prefix: PREFIX.g<i>.bin */
        for (int g = 0; g < L.ng; g++) {
            char kp[1100];
            snprintf(kp, sizeof kp, "%s.g%d.bin", argval(argc, argv, "--kv-out", NULL), g);
            write_file(kp, llm_in(&L.G[g], 1), tbytes(&L.G[g], L.G[g].inputs[1]));
        }
        printf("LLM_KVOUT %s groups=%d\n", argval(argc, argv, "--kv-out", NULL), L.ng);
    }
    if (argval(argc, argv, "--period-ms", NULL)) {   /* (suite-ports) the ROS 2 / periodic form of the walker's llm model */
        llm_job_ctx jc = {&L, ustart, nutt, P, atoi(argval(argc, argv, "--ncalls", "6")), 0, {0}};
        const int r = periodic(argc, argv, llm_job, &jc, argval(argc, argv, "--name", "llm"));
        if (argval(argc, argv, "--out", NULL)) write_file(argval(argc, argv, "--out", NULL), jc.gen, sizeof(int) * (size_t)jc.ncalls);
        return r;
    }
    int *gen = malloc(sizeof(int) * (size_t)nutt * (maxnew + 1));
    const int nrec = nutt * (iters + warm) + 1;
    uint64_t *tpre = calloc(nrec, 8), *tdec = calloc((size_t)nrec * maxnew, 8), *tparse = calloc(nrec, 8);
    int npre = 0, ndec = 0, np = 0;
    long ntok = 0;
    memset(L.t_grp, 0, sizeof L.t_grp);
    L.t_head = L.t_host = 0;
    L.ncalls = 0;
    for (int it = -warm; it < iters; it++) {
        g_prof_on = pon && it >= 0;
        for (int k = 0; k < nutt; k++) {
            const int n = ustart[k][0];
            const int *ids = ustart[k] + 1;
            int *o = gen + (size_t)k * (maxnew + 1);
            for (int j = 0; j <= maxnew; j++) o[j] = -1;
            uint64_t t0 = mbpi_now_ns();
            int pos = P;
            const float *lg = NULL;
            for (int i = 0; i < n; i += L.T) { int m = n - i < L.T ? n - i : L.T; lg = llm_step(&L, ids + i, m, pos); pos += m; }
            uint64_t t1 = mbpi_now_ns();
            if (it >= 0) tpre[npre++] = t1 - t0;
            int cnt = 0;
            for (;;) {
                int tok = llm_argmax(lg, L.V);
                o[1 + cnt++] = tok;
                if (stop[tok] || cnt == maxnew) break;
                uint64_t s0 = mbpi_now_ns();
                lg = llm_step(&L, &tok, 1, pos++);
                if (it >= 0) tdec[ndec++] = mbpi_now_ns() - s0;
            }
            o[0] = cnt;
            if (it >= 0) { tparse[np++] = mbpi_now_ns() - t0; ntok += cnt; }
        }
    }
    g_prof_on = pon;
    printf("LLM_CALLS calls=%d", L.ncalls);
    for (int g = 0; g < L.ng; g++) printf(" g%d_ms=%.3f", g, L.t_grp[g] / 1e6 / (L.ncalls ? L.ncalls : 1));
    printf(" head_ms=%.3f host_ms=%.3f\n", L.t_head / 1e6 / (L.ncalls ? L.ncalls : 1), L.t_host / 1e6 / (L.ncalls ? L.ncalls : 1));
    if (pon) {
        const int nc = L.ncalls ? L.ncalls : 1;
        for (int g = 0; g < L.ng; g++) { char t[16]; snprintf(t, sizeof t, "g%d", g); print_prof(&L.G[g], t, nc); }
        print_prof(&L.H, "head", nc);
    }
    const double pmax = llm_q(tparse, np, 1.0);
    printf("RESULT llm utts=%d iters=%d prefill_ms=%.2f prefill_p90=%.2f decode_step_ms=%.2f decode_p90=%.2f parse_ms=%.1f "
           "parse_p90=%.1f parse_max=%.1f mean_out_tokens=%.2f check_mismatches=%ld\n",
           nutt, iters, llm_q(tpre, npre, 0.5), llm_q(tpre, npre, 0.9), llm_q(tdec, ndec, 0.5), llm_q(tdec, ndec, 0.9),
           llm_q(tparse, np, 0.5), llm_q(tparse, np, 0.9), pmax, (double)ntok / (np ? np : 1), g_check_bad);
    const char *op = argval(argc, argv, "--out", NULL);
    if (op) write_file(op, gen, sizeof(int) * (size_t)nutt * (maxnew + 1));
    mbpi_pool_stop();
    return g_check_bad ? 1 : 0;
}

/* ---- exports for the multi-model walker (mb_interp_mm.c) ------------------------------------------------- */
void mbpi_load_graph(mbpi_graph *g, const char *plan, const char *wb, const char *cb) { load_graph(g, plan, wb, cb); }
void mbpi_prepare(mbpi_graph *g, const char *tag) { prepare_tag(g, tag); }
void mbpi_run_ops(mbpi_graph *g, int i0, int i1)
{
    for (int i = i0; i < i1; i++) run_op(g, &g->ops[i], i);
}
uint64_t mbpi_run_op_timed(mbpi_graph *g, int i)
{
    const uint64_t t0 = mbpi_now_ns();
    run_op(g, &g->ops[i], i);
    return mbpi_now_ns() - t0;
}
void mbpi_setup_flags(int argc, char **argv) { setup_flags(argc, argv); }
/* (suite-ports) the walker's llm model: weight blobs mapped from their files and released after each prepare (--wmap) */
void mbpi_set_wmap(int on) { g_wmap = on; }
void mbpi_wblob_release(mbpi_graph *g) { wblob_release(g); }
void *mbpi_map_file(const char *path, int64_t *size) { return map_file(path, size); }
void *mbpi_read_file(const char *path, int64_t *size) { return read_file(path, size); }
const char *mbpi_argval(int argc, char **argv, const char *k, const char *def) { return argval(argc, argv, k, def); }
int mbpi_parse_cpus(const char *s, int *cpus) { return parse_cpus(s, cpus); }

#ifdef MM_SU
/* (suite-ports) mb-interp su --spec "KIND ARGS" [--cpus C --backend B] --period-ms P ... [--out DUMP] [--jobs N]: one suite
 * unit (libsuite_units) per process, its parallel regions on this process's pool (--cpus); the ROS 2 arm's form of the
 * walker's su model. A block's CPU list is also exported to the OpenMP units (EMAP_CPUS, SU_ASR_CPUS) so their threads
 * stay on the block. Without --period-ms: --jobs N back to back, then RESULT su lines. */
#include "su.h"
typedef struct { void (*body)(void *, int, int); void *arg; } su_pjob;
static void su_prange(void *ctx, int64_t i0, int64_t i1, int wid) { (void)wid; su_pjob *j = ctx; j->body(j->arg, (int)i0, (int)i1); }
static void su_ppar(void *pctx, int n, void (*body)(void *, int, int), void *arg)
{
    (void)pctx;
    su_pjob j = {body, arg};
    mbpi_parallel(n, 1, su_prange, &j);
}
static void su_job(void *m_)
{
    su_model *m = m_;
    for (int u = 0; u < su_nunits(m); u++)
        if (su_run(m, u)) { fprintf(stderr, "mb-interp su: unit %d failed\n", u); exit(5); }
}
static int cmd_su(int argc, char **argv)
{
    const char *cl = argval(argc, argv, "--cpus", NULL);
    if (cl) { setenv("EMAP_CPUS", cl, 0); setenv("SU_ASR_CPUS", cl, 0); }
    setup(argc, argv);
    su_set_par(su_ppar, NULL, mbpi_pool_size());
    char spec[2048] = "";                      /* --spec "KIND ARGS", or the words after "su" up to the first --flag */
    if (argval(argc, argv, "--spec", NULL)) snprintf(spec, sizeof spec, "%s", argval(argc, argv, "--spec", ""));
    else for (int i = 2; i < argc && strncmp(argv[i], "--", 2); i++) { strncat(spec, argv[i], sizeof spec - strlen(spec) - 2); strcat(spec, " "); }
    su_model *m = su_open(spec);
    if (!m) return 2;
    int r = 0;
    if (argval(argc, argv, "--period-ms", NULL)) r = periodic(argc, argv, su_job, m, argval(argc, argv, "--name", su_kind(m)));
    else {
        const int n = atoi(argval(argc, argv, "--jobs", "10"));
        uint64_t t0 = mbpi_now_ns();
        for (int i = 0; i < n; i++) su_job(m);
        printf("RESULT su kind=%s jobs=%d ms_per_job=%.4f hash=%08x\n", su_kind(m), n, (mbpi_now_ns() - t0) / 1e6 / (n ? n : 1), su_hash(m));
        mbpi_pool_stop();
    }
    if (argval(argc, argv, "--out", NULL)) { FILE *f = fopen(argval(argc, argv, "--out", NULL), "wb"); if (f) { su_dump(m, f); fclose(f); } }
    printf("SUHASH %s %08x\n", su_kind(m), su_hash(m));
    return r;
}
#endif
static int dispatch(int argc, char **argv) __attribute__((noinline));
static int dispatch(int argc, char **argv)
{
    if (!strcmp(argv[1], "run")) return cmd_run(argc, argv);
    if (!strcmp(argv[1], "feed")) return cmd_feed(argc, argv);
    if (!strcmp(argv[1], "chunk")) return cmd_chunk(argc, argv);
    if (!strcmp(argv[1], "bench")) return cmd_bench(argc, argv);
    if (!strcmp(argv[1], "ddpm")) return cmd_ddpm(argc, argv);
    if (!strcmp(argv[1], "llm")) return cmd_llm(argc, argv);
#ifdef MM_SU
    if (!strcmp(argv[1], "su")) return cmd_su(argc, argv);
#endif
    if (!strcmp(argv[1], "mm")) return mbpi_mm_main(argc, argv);
    fprintf(stderr, "mb-interp: unknown command %s\n", argv[1]);
    return 2;
}

static int g_argc, g_rc;
static char **g_argv;
static void *main_thread(void *arg)
{
    (void)arg;
    const char *cs = strcmp(g_argv[1], "mm") ? argval(g_argc, g_argv, "--cpus", NULL) : NULL;
    int cpus[MAXW];
    if (cs && parse_cpus(cs, cpus) && mb_place_current_thread(cpus[0])) {
        fprintf(stderr, "mb-interp: placement on cpu %d failed\n", cpus[0]);
        g_rc = 4;
        return NULL;
    }
    g_rc = dispatch(g_argc, g_argv);
    print_mem();
    return NULL;
}

int main(int argc, char **argv)
{
    if (argc < 3 || (argc < 5 && strcmp(argv[1], "mm") && strcmp(argv[1], "llm"))) {
        fprintf(stderr, "usage: mb-interp run|feed|chunk|ddpm|llm|bench|mm ...\n");
        return 2;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    g_argc = argc;
    g_argv = argv;
#if defined(K3_NO_IME) || defined(K3_SPIKE)
    /* Spike + pk builds (with or without the IME kernels): no clone() under pk, and no cluster migration to guard
     * against */
    return dispatch(argc, argv);
#endif
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 64u << 20);
    pthread_t t;
    pthread_create(&t, &at, main_thread, NULL);
    pthread_join(t, NULL);
    return g_rc;
}
