/* mbhtp skel: control plane (qaic IDL), executor thread, HVX worker pool, UDMA ring, range execution.
 *
 * Threads: one executor thread owns the HMX lock, the VTCM and the UDMA ring and runs op ranges (from the dspqueue
 * or from a synchronous FastRPC run()); up to 3 HVX worker threads join parallel sections (mbh_parallel). Every
 * thread that runs HVX code holds an HVX context (qurt_hvx_lock) for its lifetime. */
#include <stdlib.h>
#include <stdatomic.h>
#include "mbhtp.h"
#include "AEEStdErr.h"
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include "HAP_mem.h"
#include "qurt_memory.h"
#include "dspqueue.h"
#include "mbhtp_dsp.h"
#include "mbhtp_q8.h"

uint8_t *g_vtcm;
uint32_t g_vtcm_size;
unsigned int g_rctx;
uint8_t *g_slot_va[MBH_NSLOT];
uint32_t g_slot_size[MBH_NSLOT];

struct mbh_ctx {
    int powered, burst, nworkers;
    dspqueue_t q;
};
mbh_ctx *g_mbh;
static mbh_ctx g_ctx_storage;

/* ---------------- power ---------------- */
static int power_set(mbh_ctx *c, int mode)
{
    int bad = 0;
    HAP_power_request_t r;
    if (!c->powered) {
        memset(&r, 0, sizeof r);
        r.type = HAP_power_set_apptype;
        r.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
        if (HAP_power_set(c, &r)) bad |= 1;
        memset(&r, 0, sizeof r);
        r.type = HAP_power_set_HVX;
        r.hvx.power_up = TRUE;
        if (HAP_power_set(c, &r)) bad |= 2;
        memset(&r, 0, sizeof r);
        r.type = HAP_power_set_HMX_v2;
        r.hmx_v2.set_power = TRUE;
        r.hmx_v2.power_up = TRUE;
        if (HAP_power_set(c, &r)) bad |= 4;
        c->powered = 1;
    }
    if (mode == 1) {
        memset(&r, 0, sizeof r);
        r.type = HAP_power_set_DCVS_v3;
        r.dcvs_v3.set_dcvs_enable = TRUE;
        r.dcvs_v3.dcvs_enable = FALSE;
        r.dcvs_v3.set_bus_params = TRUE;
        r.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.set_core_params = TRUE;
        r.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.set_sleep_disable = TRUE;
        r.dcvs_v3.sleep_disable = TRUE;
        if (HAP_power_set(c, &r)) bad |= 8;
        memset(&r, 0, sizeof r);
        r.type = HAP_power_set_HMX_v2;
        r.hmx_v2.set_power = TRUE;
        r.hmx_v2.power_up = TRUE;
        r.hmx_v2.set_clock = TRUE;
        r.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
        r.hmx_v2.min_corner = HAP_DCVS_EXP_VCORNER_MAX;
        r.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_MAX;
        r.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
        if (HAP_power_set(c, &r)) bad |= 16;
        c->burst = 1;
    }
    UT_POWER_FIXED(c, mode, bad); return bad;
}

static int vtcm_acquire(void)
{
    if (g_rctx) return 0;
    unsigned int sz = 8u << 20, avail = 0;
    compute_res_vtcm_page_t tl, al;
    HAP_compute_res_query_VTCM(0, &sz, &tl, &avail, &al);
    compute_res_attr_t at;
    HAP_compute_res_attr_init(&at);
    HAP_compute_res_attr_set_serialize(&at, 0);
    HAP_compute_res_attr_set_vtcm_param_v2(&at, sz, sz, sz);
    HAP_compute_res_attr_set_hmx_param(&at, 1);
    unsigned int r = HAP_compute_res_acquire(&at, 1000000);
    if (!r) return AEE_ERESOURCENOTFOUND;
    void *p = NULL;
    unsigned int got = 0;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&at, &p, &got) || !p) {
        HAP_compute_res_release(r);
        return AEE_EFAILED;
    }
    g_rctx = r;
    g_vtcm = p;
    g_vtcm_size = got;
    return 0;
}

/* ---------------- cache maintenance ---------------- */
void mbh_clean(const void *p, uint32_t n)
{
    if (n) qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)p, n, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
}
void mbh_inval(const void *p, uint32_t n)
{
    if (n) qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)p, n, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

/* ---------------- UDMA ring ---------------- */
#define NDMA 256
static mbh_dma2d g_ring[NDMA] __attribute__((aligned(64)));
static mbh_dma2d g_dummy __attribute__((aligned(64)));
static void *g_tail;
static unsigned g_push, g_waited;          /* descriptors pushed / known complete (monotonic) */

static inline void dma_poll_slot(unsigned i)
{
    volatile mbh_dma2d *x = &g_ring[i % NDMA];
    UT_DMA_POLL(x); while (!x->done) {
        unsigned r;
        __asm__ volatile(" %0 = dmpoll" : "=r"(r) : : "memory");
    }
}
int mbh_dma_2d(void *dst, const void *src, uint32_t row, uint32_t nrows, uint32_t dst_stride, uint32_t src_stride)
{
    if (!row || !nrows) return -1;
    if (nrows == 1) dst_stride = src_stride = row;   /* strides below the row size hang the UDMA (board, 2026-11-29) */
    else if (src_stride < row || dst_stride < row) {   /* broadcast / overlapping rows: one descriptor per row */
        int l = -1;
        for (uint32_t r = 0; r < nrows; r++)
            l = mbh_dma_2d((uint8_t *)dst + (size_t)r * dst_stride, (const uint8_t *)src + (size_t)r * src_stride, row, 1, row, row);
        return l;
    }
    if (!g_tail) {
        memset(&g_dummy, 0, sizeof g_dummy);
        g_dummy.done = 1;
        g_tail = &g_dummy;
    }
    if (g_push - g_waited >= NDMA) {          /* never reuse an in-flight descriptor (12.5: ring overrun crashes the PD) */
        dma_poll_slot(g_waited);
        g_waited++;
    }
    unsigned i = g_push++;
    mbh_dma2d *x = &g_ring[i % NDMA];
    memset(x, 0, sizeof *x);
    x->desc_size = 1;
    x->desc_type = 9;
    x->src_bypass = 1;
    x->dst_bypass = 1;
    x->src = (uint32_t)(uintptr_t)src;
    x->dst = (uint32_t)(uintptr_t)dst;
    x->row_size = row;
    x->nrows_lo = nrows & 0xff;
    x->nrows_hi = nrows >> 8;
    x->src_stride = src_stride;
    x->dst_stride = dst_stride;
    __asm__ volatile(" release(%0):at" ::"r"(x));
    __asm__ volatile(" dmlink(%0, %1)" ::"r"(g_tail), "r"(x));
    g_tail = x;
    return (int)i;
}
void mbh_dma_wait(int slot)
{
    if (slot < 0) return;
    unsigned s = (unsigned)slot;
    if ((int)(s - g_waited) < 0) return;
    /* descriptors complete in order on the chain */
    dma_poll_slot(s);
    g_waited = s + 1;
}
void mbh_dma_drain(void)
{
    if (g_push) mbh_dma_wait((int)(g_push - 1));
}

/* ---------------- worker pool ---------------- */
typedef struct {
    qurt_thread_t tid;
    qurt_sem_t go;
    void *stack;
    int idx;
} worker_t;
static worker_t g_wk[MBH_MAXW];
static int g_nw = 1;                         /* incl. the executor */
static volatile mbh_task_fn g_fn;
static void *volatile g_fnctx;
static volatile int g_fnnw;
static atomic_int g_done;
static volatile int g_quit;

/* wake-up: a task generation counter; workers spin (pause) on it while a range runs (g_spin, set by run_range) and
 * sleep on their semaphore otherwise. A launch bumps the generation, then posts the semaphores of sleeping workers
 * (a worker re-checks the generation after flagging itself sleeping, so no wake-up is lost; a surplus post only
 * causes one extra re-check). Every worker counts into g_done once per generation; the caller waits for all. */
static atomic_uint g_gen;
static atomic_int g_spin;
static atomic_int g_sleeping[MBH_MAXW];
/* wake scheme (opt-in, init mode bit 15, htp-qnn252-r3-wake): no spinning between inferences, no semaphore wake-up
 * inside one. A worker spins (pause) on the generation until a qtimer deadline and sleeps after it: its own deadline
 * is g_wake_ticks after its last task (consecutive launches of one range find it spinning; a long executor-only
 * phase, or the gap after the range, puts it back to sleep), the shared one (g_wdl) is set by mbh_wake_window: at
 * each range start (sleepers posted, so they are spinning by the first launch) and at the time named by the host's
 * pre-wake packet (cmd 3, sent with the early wakeup before a time-triggered release). */
static int g_wake;
static uint64_t g_wake_ticks = 1920;             /* window after a task: mode bits 16-27 (us), default 100 us */
static atomic_ullong g_wdl;
static void mbh_wake_window(uint64_t until)
{
    if (until > atomic_load(&g_wdl)) atomic_store(&g_wdl, until);
    for (int i = 1; i < g_nw; i++)
        if (atomic_load(&g_sleeping[i])) qurt_sem_up(&g_wk[i].go);
}
static inline int wake_spinning(uint64_t mydl)
{
    if (!g_wake) return 0;
    const uint64_t t = mbh_qt();
    return t < mydl || t < atomic_load(&g_wdl);
}
static void worker_main(void *arg)
{
    worker_t *w = arg;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    unsigned seen = 0;
    uint64_t mydl = 0;
    for (;;) {
        for (;;) {
            const unsigned gnow = atomic_load(&g_gen);
            if (gnow != seen) { seen = gnow; break; }
            if (atomic_load(&g_spin) || wake_spinning(mydl)) { __asm__ volatile("pause(#16)"); continue; }
            atomic_store(&g_sleeping[w->idx], 1);
            if (atomic_load(&g_gen) == seen && !atomic_load(&g_spin) && !wake_spinning(0)) qurt_sem_down(&w->go);
            atomic_store(&g_sleeping[w->idx], 0);
        }
        if (g_quit) break;
        if (w->idx < g_fnnw) { UT_T(ut0); g_fn(g_fnctx, w->idx, g_fnnw); UT_REC(w->idx, MBH_UT_TASK, ut0); }
        atomic_fetch_add(&g_done, 1);
        if (g_wake) mydl = mbh_qt() + g_wake_ticks;
    }
    qurt_hvx_unlock();
    atomic_fetch_add(&g_done, 1);
}
static void wake_all(void)
{
    atomic_fetch_add(&g_gen, 1);
    for (int i = 1; i < g_nw; i++)
        if (atomic_load(&g_sleeping[i])) qurt_sem_up(&g_wk[i].go);
}
void mbh_spin(int on) { atomic_store(&g_spin, on); }
int mbh_nworkers(void) { return g_nw; }
void mbh_parallel(mbh_task_fn fn, void *ctx, int nw)
{
    if (nw > g_nw) nw = g_nw;
    if (nw <= 1) { UT_T(ut0); fn(ctx, 0, 1); UT_REC(0, MBH_UT_TASK, ut0); return; }
    g_fn = fn;
    g_fnctx = ctx;
    g_fnnw = nw;
    atomic_store(&g_done, 0);
    wake_all();
    { UT_T(ut0); fn(ctx, 0, nw); UT_REC(0, MBH_UT_TASK, ut0); }
    while (atomic_load(&g_done) < g_nw - 1) { MBH_SPIN(); }
}
/* asynchronous variant: workers 1..nw-1 start fn now; mbh_join runs fn on the executor too (fn must split its work
 * through a shared atomic counter) and waits for the workers */
static int g_lnw;
void mbh_launch(mbh_task_fn fn, void *ctx, int nw)
{
    if (nw > g_nw) nw = g_nw;
    g_lnw = nw;
    if (nw <= 1) return;
    g_fn = fn;
    g_fnctx = ctx;
    g_fnnw = nw;
    atomic_store(&g_done, 0);
    wake_all();
}
void mbh_join(mbh_task_fn fn, void *ctx)
{
    const int nw = g_lnw > 1 ? g_lnw : 1;
    { UT_T(ut0); fn(ctx, 0, nw); UT_REC(0, MBH_UT_TASK, ut0); }
    if (nw > 1) while (atomic_load(&g_done) < g_nw - 1) { MBH_SPIN(); }
    g_lnw = 0;
}
static void pool_start(int n)
{
    if (n > MBH_MAXW) n = MBH_MAXW;
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    for (int i = 1; i < n; i++) {
        worker_t *w = &g_wk[i];
        w->idx = i;
        qurt_sem_init_val(&w->go, 0);
        qurt_thread_attr_t a;
        qurt_thread_attr_init(&a);
        w->stack = memalign(128, 262144);
        qurt_thread_attr_set_stack_addr(&a, w->stack);
        qurt_thread_attr_set_stack_size(&a, 262144);
        qurt_thread_attr_set_priority(&a, prio > 2 ? prio - 1 : 1);
        char nm[16] = "mbhw0";
        nm[4] = '0' + i;
        qurt_thread_attr_set_name(&a, nm);
        UT_REG(i, w->stack, 262144); if (qurt_thread_create(&w->tid, &a, worker_main, w)) break;
        g_nw = i + 1;
    }
}
static void pool_stop(void)
{
    g_quit = 1;
    atomic_store(&g_spin, 0);
    atomic_store(&g_done, 0);
    atomic_fetch_add(&g_gen, 1);
    for (int i = 1; i < g_nw; i++) qurt_sem_up(&g_wk[i].go);
    for (int i = 1; i < g_nw; i++) {
        int st;
        qurt_thread_join(g_wk[i].tid, &st);
        free(g_wk[i].stack);
    }
    g_nw = 1;
    g_quit = 0;
}

/* ---------------- executor ---------------- */
typedef struct {
    int kind;                                /* 1 = range, 2 = test, 3 = quit */
    mbh_msg m;
    int from_dq;
    /* results */
    int status;
    uint32_t hard;
    uint64_t t0, t1;
    /* test */
    int which, n, mlen, ns;
    const uint8_t *src;
    uint8_t *dst;
    int64_t *st;
} job_t;

#define NJOB 16
static job_t g_jobs[NJOB];
static volatile unsigned g_jhead, g_jtail;
static qurt_sem_t g_jsem, g_jdone;
static qurt_mutex_t g_jmx;
static qurt_thread_t g_exec_tid;
static void *g_exec_stack;
static int g_exec_up;
uint64_t g_acq_ticks;

int g_nospin = 1;                            /* workers sleep between tasks unless init mode bit 9 (spin) is set */
int g_tron;
uint32_t g_tr_n, g_tr_op[MBH_TRN];
uint64_t g_tr[MBH_TRN][8];
static int g_tsclean = 1;
/* opt-in (init mode bit 12): after a range the executor and the workers keep polling for the next job for up to
 * g_execspin_ticks (5 ms) before sleeping, so a step loop's next range starts without a DSP wake-up (measured ~110 us
 * from the host's dspqueue_write to the range start when every DSP thread sleeps between ranges) */
static int g_execspin;
static const uint64_t g_execspin_ticks = 96000;                    /* per-op hang stamps cleaned to DDR; init mode bit 10 (opt-in) turns it off */
static volatile uint32_t g_rr_stage;          /* r6-hang (C595): 1 entry, 2 after pf_begin, 3 ops, 4 after pf_end, 0 out */
static int run_range(const mbh_msg *m, uint32_t *hard, uint64_t *t0, uint64_t *t1)
{
    g_rr_stage = 1;
    if (m->slot >= MBH_NSLOT || !g_slot_va[m->slot]) return AEE_EBADPARM;
    uint8_t *base = g_slot_va[m->slot];
    { extern void mbh_vtcm_owner(int); mbh_vtcm_owner((int)m->slot); }    /* vq-rt: another graph's range ran before (mbhtp_vown.c) */
    const mbh_op *tab = (const mbh_op *)(base + m->tab_off);
    uint64_t *ts = m->ts_off ? (uint64_t *)(base + m->ts_off) : NULL;
    int rc = 0;
    *hard = 0;
    *t0 = mbh_qt(); UT_T(ut_pc0);
    if (!g_nospin) mbh_spin(1);
    if (g_wake) mbh_wake_window(*t0 + g_wake_ticks);
    /* r5-stu: pad bit 29 = a partial range of its graph (range splits, per-op ranges): the student fast paths (HTP_STU
     * bits 0-6: own-mode pump, residency, tiny attention, one-row-block linear) are off for it; the residency is keyed
     * per range and its VTCM region assumes the whole-graph range (tracker C576 class; per-op ranges failed with 0x48) */
    extern int g_stu_flags;
    const uint32_t pad = m->pad & ~0x20000000u;
    const int stu_saved = g_stu_flags;
    if (m->pad & 0x20000000u) g_stu_flags &= ~0x7f;
    const int pf = pad ? mbh_pf_begin(tab, m->i0, m->i1, base, pad) : 0;
    if (!pf) { extern void mbh_pf_res_drop(void); mbh_pf_res_drop(); }   /* r4-stu: VTCM not reserved: resident weights die */
    g_rr_stage = 2;
    const int kill3 = g_stu_flags & 8, tron = g_tron;    /* r5-stu (C586): read once per range */
    for (uint32_t i = m->i0; i < m->i1 && !rc; i++) {
        const mbh_op *op = &tab[i];
        if (op->kind == MBH_NONE) { if (ts) ts[2 * i] = ts[2 * i + 1] = 0; continue; }   /* fused / CPU op */
        if (tron && g_tr_n < MBH_TRN) { extern uint64_t g_trpre[]; g_trpre[g_tr_n] = mbh_qt(); }   /* r4-stu trace: before bookkeeping */
        if (pf) {
            mbh_pf_pump(i);
            if (tron && g_tr_n < MBH_TRN) { extern uint64_t g_trpre[]; g_trpre[MBH_TRN + g_tr_n] = mbh_qt(); }   /* r4-stu trace */
            { extern void mbh_fwd_kill3(const void *, const void *, const void *);
              if (kill3) mbh_fwd_kill3(base + op->out0, base + op->out1, base + op->out2);   /* r4-stu */
              else { mbh_fwd_kill(base + op->out0); mbh_fwd_kill(base + op->out1); mbh_fwd_kill(base + op->out2); } }   /* forwarded copies of what this op overwrites */
        }
        if (g_tron && g_tr_n < MBH_TRN) { memset(g_tr[g_tr_n], 0, 64); g_tr_op[g_tr_n] = i | op->kind << 16; }
        mbh_tr(0); UT_OPSET(m->slot, i);
        UT_T(ut_op0); uint64_t a = mbh_qt();
        uint32_t h = 0;
        if (ts) { ts[2 * i] = a; ts[2 * i + 1] = 0; if (g_tsclean) mbh_clean(&ts[2 * i], 16); }     /* hang diagnosis on the host */
        switch (op->kind) {
        case MBH_NONE: break;
        case MBH_LINEAR: rc = mbh_linear(op, base, &h); break;
        case MBH_QUANT: rc = mbh_quant(op, base); break;
        case MBH_LIN16: rc = mbh_lin16(op, base); break;
        case MBH_CONV16: rc = mbh_conv16(op, base); break;
        case MBH_Q8: rc = mbh_q8(op, base); break;                    /* opt-in static W8A8 kinds */
        default: rc = mbh_glue(op, base); break;
        }
        UT_REC(0, MBH_UT_OP, ut_op0); *hard += h;
        if (pf) mbh_pf_end_op(i);
        mbh_tr(7);
        if (g_tron && g_tr_n < MBH_TRN) g_tr_n++;
        if (ts) { ts[2 * i] = a; ts[2 * i + 1] = mbh_qt(); }
        if (rc) FARF(ERROR, "mbhtp: op %u kind %u failed %d", i, op->kind, rc);
    }
    g_rr_stage = 3;
    if (pf) mbh_pf_end();
    g_rr_stage = 4;
    g_stu_flags = stu_saved;
    if (!g_execspin) mbh_spin(0);              /* exec spin: the executor stops the workers when its window ends */
    if (ts) mbh_clean(ts + 2 * m->i0, 16 * (m->i1 - m->i0));
    *t1 = mbh_qt(); UT_RANGE(m, *t0, ut_pc0, *t1);
    g_rr_stage = 0;
    return rc;
}

/* share mode (init mode bit 8): VTCM + HMX are acquired per range and released after it, so QNN contexts on the same
 * HTP lane can run between ranges (both need the HMX lock and VTCM) */
static int g_share;
int mbh_share_mode(void) { return g_share; }                      /* r4-stu */
static void vtcm_release(void)
{
    if (g_rctx) { HAP_compute_res_release(g_rctx); g_rctx = 0; g_vtcm = NULL; }
}
/* ovh probe: init mode bit 14 = the executor thread polls for the next job for up to ~1 ms (qtimer 19.2 MHz) before
 * it sleeps on the semaphore (dispatch-floor experiment; default off = unchanged behaviour) */
static int g_xspin;
static int dq_take(int who);
/* r6-hang (C595): dq_take stage per caller (0 executor, 1 packet callback): 1 = waiting for g_jmx, 2 = reading,
 * 0 = outside (3 = spinning on a full job ring: before the r6 fix only); read by the inline probe 99 */
static volatile uint32_t g_dq_stage[2], g_dq_n[2];
static volatile uint32_t g_dq_more, g_dq_drop;   /* r6-hang: packets left in the dspqueue (ring full); doorbells dropped in dq_take */
/* mailbox (init: probe 24 sets g_mb to slot MBH_MB_SLOT) */
static volatile uint8_t *g_mb;
static uint32_t g_mb_last;                     /* last seq run */
static int mb_poll(mbh_msg *out);
static void mb_deadline(uint64_t d);
static void mb_answer(const mbh_msg *m, int status, uint32_t hard, uint64_t t0, uint64_t t1);
static int run_range(const mbh_msg *m, uint32_t *hard, uint64_t *t0, uint64_t *t1);
/* wake scheme: pending pre-wake (qtimer time to open the worker window at, its length); set by a cmd 3 packet */
static uint64_t g_pw_at, g_pw_len;
static void mb_retract(void);
/* r6-hang (C595 diagnosis): executor state block in the mailbox page (MBH_MB_ST), written and cleaned at each executor
 * state change only with g_stu_flags bit 13 (HTP_MBDIAG=1); the counters are kept always */
static mbh_mbst g_st;
static void mb_st(uint32_t where, uint32_t seq)
{
    extern int g_stu_flags;
    g_st.where = where;
    if (seq) g_st.wseq = seq;
    if (!g_mb || !(g_stu_flags & 0x2000)) return;
    g_st.mb_last = g_mb_last; g_st.jhead = g_jhead; g_st.jtail = g_jtail; g_st.t = mbh_qt();
    memcpy((void *)(uintptr_t)(g_mb + MBH_MB_ST), &g_st, sizeof g_st);
    mbh_clean((const void *)(g_mb + MBH_MB_ST), sizeof g_st);
}
static void exec_wait(void)
{
    for (;;) {
    if (g_xspin || g_pw_at) {        /* poll the packet queue itself for up to 2 ms, then sleep on the semaphore */
        uint64_t t0 = mbh_qt();
        uint64_t end = t0 + 38400;
        if (!g_xspin) end = t0;
        if (g_pw_at && g_pw_at + 38400 > end) end = g_pw_at + 38400;      /* keep polling through the release */
        if (g_wake) mb_deadline(end);
        mb_st(2, 0);
        for (;;) {
            const uint64_t t = mbh_qt();
            if (g_pw_at && t >= g_pw_at) { mbh_wake_window(t + g_pw_len); g_pw_at = 0; }
            if (t >= end) break;
            if (qurt_sem_try_down(&g_jsem) == 0) { mb_retract(); return; }
            if (dq_take(0) && qurt_sem_try_down(&g_jsem) == 0) { mb_retract(); return; }
            mbh_msg mm;
            if (g_wake && g_mb && !g_share && mb_poll(&mm)) {           /* wake scheme + mailbox: run it here */
                uint32_t hard;
                uint64_t a, b;
                g_st.n_mb++; mb_st(7, mm.seq);
                const int st = run_range(&mm, &hard, &a, &b);
                mb_answer(&mm, st, hard, a, b);
                mb_st(11, mm.seq);
                end = mbh_qt() + 38400;
                mb_deadline(end);
                mb_st(2, 0);
            }
        }
    }
    /* r5-stu: before sleeping, withdraw the published deadline, then look at the mailbox once more: a host that read
     * the old deadline (and skipped the doorbell) stored its message before that read, so it is seen here; one that
     * reads the withdrawn deadline rings the doorbell (only with the publish on, g_stu_flags bit 7) */
    {
        extern int g_stu_flags;
        mbh_msg mm;
        if ((g_stu_flags & 0x80) && g_wake && g_mb && !g_share) {
            mb_retract();
            mb_st(3, 0);
            if (mb_poll(&mm)) {
                uint32_t hard;
                uint64_t a, b;
                g_st.n_mb++; mb_st(8, mm.seq);
                const int st = run_range(&mm, &hard, &a, &b);
                mb_answer(&mm, st, hard, a, b);
                mb_st(11, mm.seq);
                continue;
            }
        }
    }
    /* r6-hang (C595): a dq_take that stopped at a full job ring left packets in the dspqueue; take them before sleeping
     * (a pushed job leaves the semaphore up, so the down below returns at once) */
    dq_take(0);
    g_st.n_sleep++; mb_st(4, 0);
    qurt_sem_down(&g_jsem);
    mb_st(5, 0);
    return;
    }
}
void mbh_mb_set(int on) { g_mb = on && g_slot_va[MBH_MB_SLOT] ? g_slot_va[MBH_MB_SLOT] : NULL; g_mb_last = 0; }
static void mb_answer(const mbh_msg *m, int status, uint32_t hard, uint64_t t0, uint64_t t1)
{
    volatile mbh_rsp *r = (volatile mbh_rsp *)(g_mb + MBH_MB_RSP);
    r->status = (uint32_t)status;
    r->hard = hard;
    r->t0 = t0;
    r->t1 = t1;
    r->seq = m->seq;
    mbh_clean((const void *)r, sizeof *r);
    g_mb_last = m->seq;
}
/* r4-stu: publish the end of the executor's mailbox poll window (MBH_MB_DL); it only ever grows */
static void mb_deadline(uint64_t d)
{
    extern int g_stu_flags;                    /* r5-stu (C586): only when the host reads it (g_stu_flags bit 7) */
    if (!g_mb || g_share || !(g_stu_flags & 0x80)) return;
    *(volatile uint64_t *)(g_mb + MBH_MB_DL) = d;
    mbh_clean((const void *)(g_mb + MBH_MB_DL), 8);
}
/* r5-stu: the executor stops polling the mailbox: publish "now" (the host then rings the doorbell) */
static void mb_retract(void) { mb_deadline(mbh_qt()); }
/* a mailbox message not yet run: copy it out (NULL otherwise) */
static int mb_poll(mbh_msg *out)
{
    mbh_inval((const void *)g_mb, 64);
    const volatile mbh_msg *m = (const volatile mbh_msg *)g_mb;
    const uint32_t seq = m->seq;
    g_st.mb_seen = seq;
    if (m->cmd != 2 || (int32_t)(seq - g_mb_last) <= 0) return 0;
    out->cmd = 2; out->slot = m->slot; out->tab_off = m->tab_off; out->ts_off = m->ts_off; out->i0 = m->i0; out->i1 = m->i1;
    out->seq = seq; out->pad = m->pad;
    return 1;
}
/* cmd 3 (wake scheme pre-wake): tab_off | ts_off << 32 = qtimer time to wake the workers at (the host's cntvct,
 * same 19.2 MHz counter), i0 = window length (us); a time in the past wakes now, one > 50 ms ahead is ignored */
static void exec_prewake(const mbh_msg *m)
{
    if (!g_wake) return;
    const uint64_t at = (uint64_t)m->tab_off | (uint64_t)m->ts_off << 32, now = mbh_qt();
    const uint64_t len = (uint64_t)m->i0 * 192 / 10;
    if (at <= now) mbh_wake_window(now + len);
    else if (at - now < 960000) { g_pw_at = at; g_pw_len = len; }
}
static void exec_main(void *arg)
{
    (void)arg;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    int hl = (g_rctx && !g_share) ? HAP_compute_res_hmx_lock(g_rctx) : -1;
    for (;;) {
        if (g_execspin) {
            uint64_t ts0 = mbh_qt();
            mb_deadline(ts0 + g_execspin_ticks);
            mb_st(1, 0);
            while (g_jhead == g_jtail && mbh_qt() - ts0 < g_execspin_ticks) {
                mbh_msg mm;
                if (g_mb && !g_share && mb_poll(&mm)) {          /* mailbox: run it here, answer in the mailbox */
                    uint32_t hard;
                    uint64_t t0, t1;
                    g_st.n_mb++; mb_st(6, mm.seq);
                    const int st = run_range(&mm, &hard, &t0, &t1);
                    mb_answer(&mm, st, hard, t0, t1);
                    mb_st(11, mm.seq);
                    ts0 = mbh_qt();
                    mb_deadline(ts0 + g_execspin_ticks);
                    continue;
                }
                __asm__ volatile("pause(#8)");
            }
            if (g_jhead != g_jtail) mb_retract();               /* r5-stu: a job ends the poll window early */
            if (g_jhead == g_jtail) mbh_spin(0);
        }
        if (g_dq_more) dq_take(0);                       /* r6-hang: refill the job ring from the dspqueue */
        exec_wait();
        job_t *j = &g_jobs[g_jtail % NJOB];
        if (j->kind == 3) { g_jtail++; break; }
        if (j->kind == 1 && j->m.cmd == 3) { exec_prewake(&j->m); g_jtail++; continue; }   /* wake scheme: no response */
        if (j->kind == 1 && j->m.cmd == 2) {            /* mailbox message by its dspqueue doorbell */
            if (g_mb && (int32_t)(j->m.seq - g_mb_last) > 0) {
                g_st.n_db++; mb_st(9, j->m.seq);
                if (g_share) {
                    int e = vtcm_acquire();
                    int l = e ? -1 : HAP_compute_res_hmx_lock(g_rctx);
                    j->status = e ? e : run_range(&j->m, &j->hard, &j->t0, &j->t1);
                    if (l == 0) HAP_compute_res_hmx_unlock(g_rctx);
                    vtcm_release();
                } else j->status = run_range(&j->m, &j->hard, &j->t0, &j->t1);
                mb_answer(&j->m, j->status, j->hard, j->t0, j->t1);
                mb_st(11, j->m.seq);
            } else { g_st.n_drop++; mb_st(10, j->m.seq); }
            g_jtail++;                                  /* already run from the mailbox: dropped */
            continue;
        }
        if (j->kind == 1 && g_share) {
            uint64_t a0 = mbh_qt();
            int e = vtcm_acquire();
            int l = e ? -1 : HAP_compute_res_hmx_lock(g_rctx);
            g_acq_ticks += mbh_qt() - a0;
            j->status = e ? e : run_range(&j->m, &j->hard, &j->t0, &j->t1);
            if (l == 0) HAP_compute_res_hmx_unlock(g_rctx);
            vtcm_release();
        } else if (j->kind == 1) { g_st.n_cmd1++; mb_st(12, j->m.seq); j->status = run_range(&j->m, &j->hard, &j->t0, &j->t1); }
        else if (j->kind == 2) j->status = mbh_test(j->which, j->src, j->n, j->dst, j->mlen, j->st, j->ns);
        if (j->from_dq && g_mbh->q) {
            mbh_rsp r;
            memset(&r, 0, sizeof r);
            r.seq = j->m.seq;
            r.status = (uint32_t)j->status;
            r.hard = j->hard;
            r.t0 = j->t0;
            r.t1 = j->t1;
            g_jtail++;
            dspqueue_write(g_mbh->q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 1000000);
            mb_st(13, r.seq);
        } else {
            g_jtail++;
            qurt_sem_up(&g_jdone);
        }
    }
    if (hl == 0) HAP_compute_res_hmx_unlock(g_rctx);
    qurt_hvx_unlock();
}

static job_t *job_push(void)
{
    while (g_jhead - g_jtail >= NJOB) { }
    return &g_jobs[g_jhead % NJOB];
}
static void job_commit(void)
{
    g_jhead++;
    qurt_sem_up(&g_jsem);
}

static void exec_start(void)
{
    if (g_exec_up) return;
    qurt_sem_init_val(&g_jsem, 0);
    qurt_sem_init_val(&g_jdone, 0);
    qurt_mutex_init(&g_jmx);
    qurt_thread_attr_t a;
    qurt_thread_attr_init(&a);
    g_exec_stack = memalign(128, 262144); UT_REG(0, g_exec_stack, 262144);
    qurt_thread_attr_set_stack_addr(&a, g_exec_stack);
    qurt_thread_attr_set_stack_size(&a, 262144);
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    qurt_thread_attr_set_priority(&a, prio > 2 ? prio - 1 : 1);
    qurt_thread_attr_set_name(&a, "mbhexec");
    if (qurt_thread_create(&g_exec_tid, &a, exec_main, NULL) == 0) g_exec_up = 1;
}
static void exec_stop(void)
{
    if (!g_exec_up) return;
    job_t *j = job_push();
    j->kind = 3;
    job_commit();
    int st;
    qurt_thread_join(g_exec_tid, &st);
    free(g_exec_stack);
    g_exec_up = 0;
}

/* synchronous job from a FastRPC thread. r6-hang (C595): waits for a free ring slot with g_jmx released (the executor
 * takes g_jmx in dq_take) */
static int job_sync(job_t *tmpl)
{
    for (;;) {
        qurt_mutex_lock(&g_jmx);
        if (g_jhead - g_jtail < NJOB) break;
        qurt_mutex_unlock(&g_jmx);
        qurt_sleep(10);
    }
    job_t *j = &g_jobs[g_jhead % NJOB];
    *j = *tmpl;
    j->from_dq = 0;
    job_commit();
    qurt_mutex_unlock(&g_jmx);
    qurt_sem_down(&g_jdone);
    *tmpl = *j;
    return tmpl->status;
}

/* ---------------- IDL ---------------- */
int mbhtp_open(const char *uri, remote_handle64 *h)
{
    (void)uri;
    if (g_mbh) return AEE_EITEMBUSY;
    g_mbh = &g_ctx_storage;
    memset(g_mbh, 0, sizeof *g_mbh);
    *h = (remote_handle64)(uintptr_t)g_mbh;
    return 0;
}

int mbhtp_close(remote_handle64 h)
{
    (void)h;
    if (!g_mbh) return AEE_EBADPARM;
    if (g_mbh->q) { dspqueue_close(g_mbh->q); g_mbh->q = NULL; }
    exec_stop();
    pool_stop();
    mbh_pf_stop();
    for (int i = 0; i < MBH_NSLOT; i++)
        if (g_slot_va[i]) { HAP_munmap2(g_slot_va[i], g_slot_size[i]); g_slot_va[i] = NULL; }
    if (g_rctx) { HAP_compute_res_release(g_rctx); g_rctx = 0; g_vtcm = NULL; }
    g_mbh = NULL;
    return 0;
}

int mbhtp_init(remote_handle64 h, int mode, int nworkers, int64 *info, int infoLen)
{
    (void)h;
    mbh_ctx *c = g_mbh;
    g_share = (mode >> 8) & 1;
    g_nospin = !((mode >> 9) & 1);
    g_xspin = (mode >> 14) & 1;
    g_tsclean = !((mode >> 10) & 1);
    g_execspin = (mode >> 12) & 1;
    g_wake = (mode >> 15) & 1;
    { extern int g_vown_on; g_vown_on = !((mode >> 28) & 1); }   /* vq-rt: bit 28 = no VTCM owner tracking (mbhtp_vown.c) */
    if (((mode >> 16) & 0xfff) != 0) g_wake_ticks = (uint64_t)((mode >> 16) & 0xfff) * 192 / 10;
    if ((mode >> 11) & 1) mbh_pf_start();       /* opt-in: cross-op weight prefetch thread */
    int bad = power_set(c, mode & 0xff);
    int e = vtcm_acquire();
    if (e) return e;
    if (g_nw == 1 && nworkers > 1) pool_start(nworkers);
    exec_start();
    HAP_power_response_t q;
    memset(&q, 0, sizeof q);
    q.type = HAP_power_get_clk_Freq;
    if (infoLen > 0) info[0] = HAP_power_get(c, &q) ? -1 : (int64)q.clkFreqHz;
    memset(&q, 0, sizeof q);
    q.type = HAP_power_get_dcvsEnabled;
    if (infoLen > 1) info[1] = HAP_power_get(c, &q) ? -1 : (int64)q.dcvsEnabled;
    if (infoLen > 2) info[2] = bad;
    if (infoLen > 3) info[3] = g_vtcm_size;
    if (infoLen > 4) info[4] = g_nw;
    if (g_share) vtcm_release();      /* the executor took the HMX lock at start; share mode re-acquires per range */
    return 0;
}

int mbhtp_map(remote_handle64 h, int slot, int fd, unsigned int size, int64 *info, int infoLen)
{
    (void)h;
    if (slot < 0 || slot >= MBH_NSLOT) return AEE_EBADPARM;
    if (g_slot_va[slot]) { HAP_munmap2(g_slot_va[slot], g_slot_size[slot]); g_slot_va[slot] = NULL; }
    void *va = HAP_mmap2(NULL, size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
    if (!va || va == (void *)-1) return AEE_EMMAP;
    g_slot_va[slot] = va;
    g_slot_size[slot] = size;
    { extern unsigned g_res_gen; g_res_gen++; }      /* r4-stu: resident weights are keyed by the map generation */
    if (infoLen > 0) info[0] = (int64)(uintptr_t)va;
    return 0;
}

int mbhtp_unmap(remote_handle64 h, int slot)
{
    (void)h;
    if (slot < 0 || slot >= MBH_NSLOT || !g_slot_va[slot]) return AEE_EBADPARM;
    HAP_munmap2(g_slot_va[slot], g_slot_size[slot]);
    g_slot_va[slot] = NULL;
    return 0;
}

/* read pending packets into the job ring (packet callback thread, or the executor itself when it polls).
 * r6-hang (C595): never waits for ring space while holding g_jmx: it stops at a full ring and leaves the rest in the
 * dspqueue (g_dq_more; the executor takes them after its next job and before it sleeps). Before r6 it spun in job_push
 * with g_jmx held: with the executor (the only consumer) itself in dq_take, or waiting for g_jmx in it, that never ended
 * (C595: per-op ranges with the mailbox left one redundant doorbell per range in the dspqueue; > 16 of them in one
 * take = deadlock). A mailbox doorbell whose seq already ran from the mailbox is dropped here (the executor drops it
 * the same way; g_mb_last only grows), so it takes no ring slot. */
static int dq_take(int who)
{
    mbh_msg m;
    uint32_t flags, len, nb;
    struct dspqueue_buffer bufs[1];
    int got = 0;
    if (!g_mbh->q) return 0;
    g_dq_stage[who] = 1;
    qurt_mutex_lock(&g_jmx);
    g_dq_stage[who] = 2;
    g_dq_n[who]++;
    g_dq_more = 0;
    extern int g_stu_flags;
    const int old = g_stu_flags & 0x4000;          /* HTP_DQOLD=1 (g_stu_flags bit 14): the pre-r6 take, for the C595 A/B only */
    for (;;) {
        if (!old && g_jhead - g_jtail >= NJOB) { g_dq_more = 1; break; }
        if (dspqueue_read_noblock(g_mbh->q, &flags, 1, &nb, bufs, sizeof m, &len, (uint8_t *)&m) != 0) break;
        if (!old && m.cmd == 2 && g_mb && (int32_t)(m.seq - *(volatile uint32_t *)&g_mb_last) <= 0) { g_dq_drop++; continue; }
        if (old) { g_dq_stage[who] = 3; job_push(); g_dq_stage[who] = 2; }
        job_t *j = &g_jobs[g_jhead % NJOB];
        memset(j, 0, sizeof *j);
        j->kind = 1;
        j->m = m;
        j->from_dq = 1;
        job_commit();
        got++;
    }
    g_st.n_take += got;
    qurt_mutex_unlock(&g_jmx);
    g_dq_stage[who] = 0;
    return got;
}
static void dq_packet(dspqueue_t q, int err, void *ctx)
{
    (void)err; (void)ctx; (void)q;
    dq_take(1);
}
static void dq_error(dspqueue_t q, int err, void *ctx) { (void)q; (void)err; (void)ctx; }

int mbhtp_dq_start(remote_handle64 h, uint64 qid)
{
    (void)h;
    if (g_mbh->q) return AEE_EITEMBUSY;
    return dspqueue_import(qid, dq_packet, dq_error, g_mbh, &g_mbh->q);
}
int mbhtp_dq_stop(remote_handle64 h)
{
    (void)h;
    int e = 0;
    if (g_mbh->q) { e = dspqueue_close(g_mbh->q); g_mbh->q = NULL; }
    return e;
}

int mbhtp_run(remote_handle64 h, int slot, unsigned int tab_off, int i0, int i1, int64 *stats, int statsLen)
{
    (void)h;
    job_t j;
    memset(&j, 0, sizeof j);
    j.kind = 1;
    j.m.slot = slot;
    j.m.tab_off = tab_off;
    j.m.i0 = i0;
    j.m.i1 = i1;
    j.m.ts_off = statsLen > 3 ? (uint32_t)stats[3] : 0;
    int rc = job_sync(&j);
    if (statsLen > 0) stats[0] = (int64)(j.t1 - j.t0);
    if (statsLen > 1) stats[1] = j.hard;
    if (statsLen > 2) stats[2] = rc;
    return 0;
}

int mbhtp_test(remote_handle64 h, int which, const unsigned char *src, int srcLen, unsigned char *dst, int dstLen,
               int64 *stats, int statsLen)
{
    (void)h;
    if (which == 99 && dstLen >= 128) {     /* r6-hang (C595): executor / queue state, read inline (not through the executor) */
        uint32_t w[32];
        memset(w, 0, sizeof w);
        memcpy(w, &g_st, sizeof g_st);                       /* words 0-13 */
        w[2] = g_mb_last; w[3] = g_jhead; w[4] = g_jtail;
        w[16] = g_dq_stage[0]; w[17] = g_dq_stage[1]; w[18] = g_dq_n[0]; w[19] = g_dq_n[1];
        w[20] = qurt_sem_get_val(&g_jsem); w[21] = qurt_sem_get_val(&g_jdone);
        const uint64_t now = mbh_qt();
        memcpy(&w[22], &now, 8);
        w[24] = g_jobs[g_jtail % NJOB].kind; w[25] = g_jobs[g_jtail % NJOB].m.cmd; w[26] = g_jobs[g_jtail % NJOB].m.seq;
        w[27] = g_exec_up; w[28] = g_rr_stage; w[29] = g_dq_more; w[30] = g_dq_drop;
        memcpy(dst, w, 128);
        return 0;
    }
    if (!g_exec_up) return AEE_ENOTINITIALIZED;
    job_t j;
    memset(&j, 0, sizeof j);
    j.kind = 2;
    j.which = which;
    j.src = src;
    j.n = srcLen;
    j.dst = dst;
    j.mlen = dstLen;
    j.st = stats;
    j.ns = statsLen;
    return job_sync(&j);
}
