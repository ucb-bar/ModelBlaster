/* Cross-op weight prefetch for the opt-in fp16 HMX variant (MBH_F_WPF linears; REPORT 16e).
 *
 * Decode-like graphs (the student: M = 16 rows, 15 MB of fp16 weights per step) are bound by the weight traffic, and
 * an op that streams its own weights cannot overlap them with the ops before it. Here the weights (bias banks + packed
 * tiles) of the coming MBH_F_WPF linears stream into a FIFO ring at the top of VTCM while the current ops run, on a
 * second UDMA chain owned by a dedicated scalar thread ("mbhpf"; UDMA chains are per hardware thread and complete in
 * order, so the weight stream on the executor's own chain would delay its small activation transfers and every
 * mbh_dma_drain()).
 *
 * The executor (run_range) calls mbh_pf_begin (ring of m->pad KB at the top of VTCM; g_vtcm_size is lowered by the
 * ring for the range so no kernel touches it), mbh_pf_pump(i) before op i (issues the weights of the next WPF ops in
 * op order while they fit), mbh_pf_end_op(i) after it (frees its ring space) and mbh_pf_end (waits for the chain and
 * restores g_vtcm_size). A WPF linear asks mbh_pf_cur for its ring copy (NULL: not prefetched, streams as before) and
 * waits with mbh_pf_wait_cur before its first HMX tile; staging and packing of its rows overlap the tail of the copy.
 * Weights are read-only constants, so the copies have no hazards. Requests are split into descriptors of g_pf_chunk
 * bytes so the engine can interleave the executor's small transfers between them. */
#include <stdlib.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"

#define PF_NDESC 512                       /* descriptors of the prefetch chain (power of two) */
#define PF_NREQ 256                        /* requests in flight (power of two) */
#define PF_NENT 128                        /* ring entries (ops) in flight */

static mbh_dma2d pf_desc[PF_NDESC] __attribute__((aligned(64)));
static mbh_dma2d pf_dummy __attribute__((aligned(64)));
static void *pf_tail;

typedef struct { uint32_t dst, src, n; } pf_req;
static pf_req pf_q[PF_NREQ];
static atomic_uint pf_qhead;               /* requests pushed (executor) */
static atomic_uint pf_done;                /* requests complete (prefetch thread) */
static unsigned pf_issued;                 /* requests issued (prefetch thread) */
static unsigned pf_dpush;                  /* descriptors pushed (prefetch thread) */
static unsigned pf_rlast[PF_NREQ], pf_rfirst[PF_NREQ];   /* first / last descriptor of each issued request */

static atomic_int pf_active, pf_quit;
static qurt_sem_t pf_sem;
static qurt_thread_t pf_tid;
static void *pf_stack;
static int pf_up;
uint32_t g_pf_chunk = 64u << 10;
uint64_t g_pfstat[8];                      /* 0 executor wait ticks, 1 prefetched ops, 2 bytes, 3 not prefetched WPF ops */

static int pf_dma(uint32_t dst, uint32_t src, uint32_t n)
{
    if (!pf_tail) {
        memset(&pf_dummy, 0, sizeof pf_dummy);
        pf_dummy.done = 1;
        pf_tail = &pf_dummy;
    }
    unsigned i = pf_dpush++;
    mbh_dma2d *x = &pf_desc[i % PF_NDESC];
    memset(x, 0, sizeof *x);
    x->desc_size = 1;
    x->desc_type = 9;
    x->src_bypass = 1;
    x->dst_bypass = 1;
    x->src = src;
    x->dst = dst;
    x->row_size = n;
    x->nrows_lo = 1;
    x->src_stride = n;
    x->dst_stride = n;
    __asm__ volatile(" release(%0):at" ::"r"(x));
    __asm__ volatile(" dmlink(%0, %1)" ::"r"(pf_tail), "r"(x));
    pf_tail = x;
    return (int)i;
}
static inline int pf_desc_done(unsigned i)
{
    volatile mbh_dma2d *x = &pf_desc[i % PF_NDESC];
    unsigned r;
    __asm__ volatile(" %0 = dmpoll" : "=r"(r) : : "memory");
    return x->done;
}
static int pf_own_step(void);               /* r4-stu own mode (below): one iteration of the thread-side pump */
static atomic_int pf_own;                  /* r4-stu: the range runs in own mode */
static void pf_main(void *arg)
{
    (void)arg;
    unsigned done = 0;
    for (;;) {
        if (atomic_load(&pf_quit)) break;
        const unsigned h = atomic_load_explicit(&pf_qhead, memory_order_acquire);
        int work = 0;
        /* issue: keep fewer than PF_NDESC descriptors outstanding */
        while (pf_issued != h) {
            const pf_req *r = &pf_q[pf_issued % PF_NREQ];
            const unsigned nd = (r->n + g_pf_chunk - 1) / g_pf_chunk;
            if (done != pf_issued && pf_dpush + nd - pf_rfirst[done % PF_NREQ] >= PF_NDESC) break;
            pf_rfirst[pf_issued % PF_NREQ] = pf_dpush;
            unsigned last = 0;
            for (uint32_t o = 0; o < r->n; o += g_pf_chunk)
                last = (unsigned)pf_dma(r->dst + o, r->src + o, r->n - o < g_pf_chunk ? r->n - o : g_pf_chunk);
            pf_rlast[pf_issued % PF_NREQ] = last;
            pf_issued++;
            work = 1;
        }
        /* completion, in order */
        while (done != pf_issued && pf_desc_done(pf_rlast[done % PF_NREQ])) {
            done++;
            atomic_store_explicit(&pf_done, done, memory_order_release);
            work = 1;
        }
        if (work) continue;
        /* r5-stu (C586): own mode is looked at only on the idle path (an own-mode range queues no requests), so the
         * default thread loop is the round-3 one */
        if (atomic_load_explicit(&pf_own, memory_order_acquire)) { if (!pf_own_step()) qurt_sem_down(&pf_sem); continue; }
        if (done != pf_issued || atomic_load(&pf_active)) { __asm__ volatile("pause(#8)"); continue; }
        qurt_sem_down(&pf_sem);
    }
}

void mbh_pf_start(void)
{
    if (pf_up) return;
    qurt_sem_init_val(&pf_sem, 0);
    qurt_thread_attr_t a;
    qurt_thread_attr_init(&a);
    pf_stack = memalign(128, 16384);
    qurt_thread_attr_set_stack_addr(&a, pf_stack);
    qurt_thread_attr_set_stack_size(&a, 16384);
    const int prio = qurt_thread_get_priority(qurt_thread_get_id());
    qurt_thread_attr_set_priority(&a, prio > 2 ? prio - 1 : 1);
    qurt_thread_attr_set_name(&a, "mbhpf");
    atomic_store(&pf_quit, 0);
    if (qurt_thread_create(&pf_tid, &a, pf_main, NULL) == 0) pf_up = 1;
}
void mbh_pf_stop(void)
{
    if (!pf_up) return;
    atomic_store(&pf_quit, 1);
    qurt_sem_up(&pf_sem);
    int st;
    qurt_thread_join(pf_tid, &st);
    free(pf_stack);
    pf_up = 0;
}

/* ---- executor side ---- */
typedef struct { uint32_t op, off, end, req, start; } pf_ent;   /* ring copy of op: [off, off + size) of the ring, allocated
                                                                  * from ring byte start (monotonic) to end; req = id */
static pf_ent pf_e[PF_NENT];
static unsigned pf_eh, pf_et, pf_ec;       /* entries pushed / freed / first not known complete */
uint32_t g_pf_cap = 1u << 20;              /* bytes issued and not complete (bounds the burst at a range start;
                                            * one larger request may go when nothing is in flight) */
static uint32_t pf_wr, pf_rd;              /* ring bytes allocated / freed (monotonic) */
static uint32_t pf_rs, pf_cursor, pf_i1;   /* ring size (0: inactive), next op to look at, range end */
static uint8_t *pf_ring, *pf_base;
static const mbh_op *pf_tab;
static uint32_t pf_vtcm_saved;
static int pf_cur = -1;                    /* entry of the running op (-1: none) */
static uint32_t pf_skip;                   /* htp-qnn252-tf: no pumping before this op */
/* output handoff + forwarding (prefetch ranges only): a ring of PF_NHO slots of PF_HOS bytes below the weight ring.
 * A kernel stages its output rows in a slot and returns without waiting for the output UDMA; before a slot is handed
 * out again its last reader UDMA (mbh_handoff_done) is waited for. A slot that holds whole output rows is registered
 * (mbh_fwd_put: DDR address, rows, row bytes -> VTCM rows), and a later kernel whose input is exactly that tensor reads
 * the VTCM rows instead of staging them by UDMA (mbh_fwd_get). Entries die with their slot, when run_range sees an op
 * write the same address (mbh_fwd_kill), and at the range end. The DDR tensor is always written too. */
#define PF_NHO 8
#define PF_HOS (64u << 10)
#define PF_HO (PF_NHO * PF_HOS)
static uint8_t *pf_ho;
static unsigned pf_hon;                    /* slots handed out (monotonic) */
static int pf_hodma[PF_NHO];               /* last UDMA reading each slot */
typedef struct { const uint8_t *ddr; const uint8_t *v; uint32_t rowb, rows, vstr; int slot; unsigned seq; } pf_fwd;   /* r6-stu: seq */
static unsigned pf_fseq;                   /* r6-stu: forwarding entries made (pack fusion validity) */
#define PF_NFWD 16
static pf_fwd pf_f[PF_NFWD];
static int pf_fn;
int g_fwd_on = 1;
uint64_t g_fwdstat[4];                     /* 0 puts, 1 hits, 2 misses */
uint8_t *mbh_handoff(uint32_t bytes)
{
    if (!pf_rs || !pf_ho || bytes > PF_HOS) return NULL;
    const int k = (int)(pf_hon++ % PF_NHO);
    mbh_dma_wait(pf_hodma[k]);
    pf_hodma[k] = -1;
    for (int i = 0; i < pf_fn; i++)
        if (pf_f[i].slot == k) { pf_f[i] = pf_f[--pf_fn]; i--; }
    return pf_ho + (size_t)k * PF_HOS;
}
void mbh_handoff_done(const uint8_t *slot, int dma)
{
    if (!slot || !pf_ho) return;
    pf_hodma[(slot - pf_ho) / PF_HOS] = dma;
}
void mbh_fwd_kill(const void *ddr)
{
    for (int i = 0; i < pf_fn; i++)
        if (pf_f[i].ddr == ddr) { pf_f[i] = pf_f[--pf_fn]; i--; }
}
/* r4-stu: the three kills of run_range in one pass (same entries removed, same order of the survivors as three passes:
 * the swap-with-last removal order differs, which only permutes the table; lookups match by address) */
void mbh_fwd_kill3(const void *a, const void *b, const void *c)
{
    for (int i = 0; i < pf_fn; i++)
        if (pf_f[i].ddr == a || pf_f[i].ddr == b || pf_f[i].ddr == c) { pf_f[i] = pf_f[--pf_fn]; i--; }
}
void mbh_fwd_put(const void *ddr, uint32_t rowb, uint32_t rows, const uint8_t *v, uint32_t vstr)
{
    if (!pf_ho || !g_fwd_on || v < pf_ho || v >= pf_ho + PF_HO) return;
    mbh_fwd_kill(ddr);                                     /* (also drops a tile entry of ddr: register tiles after the rows) */
    if (pf_fn == PF_NFWD) pf_f[0] = pf_f[--pf_fn];
    pf_f[pf_fn++] = (pf_fwd){(const uint8_t *)ddr, v, rowb, rows, vstr, (int)((v - pf_ho) / PF_HOS), ++pf_fseq};
    g_fwdstat[0]++;
}
/* pinned forwarded copies (MBH_F_PIN outputs: read again many ops later), two buffers of PF_PIN bytes after the slots */
#define PF_PIN (32u << 10)
static unsigned pf_pinn;
void mbh_fwd_pin(const void *ddr, uint32_t rowb, uint32_t rows, const uint8_t *v, uint32_t vstr)
{
    const uint32_t n = rows * vstr;
    if (!pf_ho || !g_fwd_on || n > PF_PIN || (vstr & 127) || ((uintptr_t)v & 127)) return;
    const int k = (int)(pf_pinn++ & 1);
    uint8_t *d = pf_ho + PF_HO + (size_t)k * PF_PIN;
    for (int i = 0; i < pf_fn; i++)
        if (pf_f[i].slot == -2 - k || pf_f[i].ddr == ddr) { pf_f[i] = pf_f[--pf_fn]; i--; }
    for (uint32_t o = 0; o < n; o += 128) *(HVX_Vector *)(d + o) = *(const HVX_Vector *)(v + o);
    if (pf_fn == PF_NFWD) pf_f[0] = pf_f[--pf_fn];
    pf_f[pf_fn++] = (pf_fwd){(const uint8_t *)ddr, d, rowb, rows, vstr, -2 - k, ++pf_fseq};
    g_fwdstat[0]++;
}
const uint8_t *mbh_fwd_get(const void *ddr, uint32_t rowb, uint32_t rows, uint32_t *vstr)
{
    if (pf_ho && g_fwd_on)
        for (int i = 0; i < pf_fn; i++)
            if (pf_f[i].ddr == ddr && pf_f[i].rowb == rowb && pf_f[i].rows >= rows) { *vstr = pf_f[i].vstr; g_fwdstat[1]++; return pf_f[i].v; }
    g_fwdstat[2]++;
    return NULL;
}

/* ---- r6-stu pack fusion (own-mode ranges; g_stu_flags bit 13 = off) ----
 * A linear's activation pack (rows -> HMX tile layout: row pairs interleaved per binary16 column, 16 pairs x 32 columns
 * per 2 KB tile) moves into the producer: a kernel whose output rows a later linear reads as its A (mbh_pk_want: the
 * next consumer in op order, K = the row width, before anything overwrites the tensor) also stores the tile layout of
 * the rows as it produces them, in a tile slot below the handoff slots, and registers it (mbh_pk_put); the consumer
 * takes the tiles (mbh_pk_get) and skips its pack. The tiles hold the same bits as the rows (the same stores, shuffled),
 * so the HMX input and the outputs are unchanged. An entry is used only while the forwarding entry of the same rows
 * (put just before it) lives, so every kill of the rows ends it; it also dies with its tile slot (round robin; a slot
 * that holds the running op's input tiles is skipped) and at the range end. No per-op kill work. */
#define PF_NPK 3
#define PF_PKS (64u << 10)
#define PF_PKP (32u << 10)                 /* two slots for MBH_F_PIN outputs (read again many ops later) */
#define PF_PKV (PF_NPK * PF_PKS + 2 * PF_PKP)
static uint8_t *pf_pk;                     /* NULL: off for this range */
static unsigned pf_pkn, pf_pkpn;
static const uint8_t *pf_pkin;             /* input tiles of the running op (never handed out as an output slot) */
typedef struct { const uint8_t *ddr, *t; uint32_t rowb, rows; int slot; unsigned seq; } pf_pke;   /* seq: its rows' fwd entry */
#define PF_NPKE 8
static pf_pke pf_pe[PF_NPKE];
static int pf_pen;
uint64_t g_pkstat[4];                      /* 0 puts, 1 hits, 2 misses (eligible consumer lookups), 3 slots allocated */
static inline uint8_t *pk_slot_ptr(int k) { return k < PF_NPK ? pf_pk + (size_t)k * PF_PKS : pf_pk + PF_NPK * PF_PKS + (size_t)(k - PF_NPK) * PF_PKP; }
static void pk_kill_ddr(const void *ddr)
{
    for (int i = 0; i < pf_pen; i++)
        if (pf_pe[i].ddr == ddr) { pf_pe[i] = pf_pe[--pf_pen]; i--; }
}
int mbh_pk_on(void) { return pf_pk != NULL; }
/* a tile slot of >= bytes (pin: one of the two pinned slots); its old entries die */
uint8_t *mbh_pk_slot(uint32_t bytes, int pin, int *slot)
{
    if (!pf_pk || bytes > (pin ? PF_PKP : PF_PKS)) return NULL;
    int k = -1;
    for (int t = 0; t < 2 && k < 0; t++) {
        const int c = pin ? PF_NPK + (int)(pf_pkpn++ & 1) : (int)(pf_pkn++ % PF_NPK);
        if (pf_pkin && pf_pkin >= pk_slot_ptr(c) && pf_pkin < pk_slot_ptr(c) + (pin ? PF_PKP : PF_PKS)) continue;
        k = c;
    }
    if (k < 0) return NULL;
    for (int i = 0; i < pf_pen; i++)
        if (pf_pe[i].slot == k) { pf_pe[i] = pf_pe[--pf_pen]; i--; }
    g_pkstat[3]++;
    *slot = k;
    return pk_slot_ptr(k);
}
void mbh_pk_put(const void *ddr, uint32_t rowb, uint32_t rows, const uint8_t *t, int slot)
{
    if (!pf_pk) return;
    unsigned seq = 0;                                      /* the forwarding entry of the same rows (put just before) */
    for (int f = 0; f < pf_fn; f++)
        if (pf_f[f].ddr == ddr && pf_f[f].rowb == rowb && pf_f[f].rows >= rows) { seq = pf_f[f].seq; break; }
    if (!seq) return;
    pk_kill_ddr(ddr);
    if (pf_pen == PF_NPKE) pf_pe[0] = pf_pe[--pf_pen];
    pf_pe[pf_pen++] = (pf_pke){(const uint8_t *)ddr, t, rowb, rows, slot, seq};
    g_pkstat[0]++;
}
const uint8_t *mbh_pk_get(const void *ddr, uint32_t rowb, uint32_t rows)
{
    pf_pkin = NULL;
    if (!pf_pk) return NULL;
    for (int i = 0; i < pf_pen; i++)
        if (pf_pe[i].ddr == ddr && pf_pe[i].rowb == rowb && pf_pe[i].rows >= rows) {
            /* valid only while the forwarding entry it was made with lives (same seq): every kill of the rows (an op
             * writing the tensor, a new put of it, its slot handed out again, the range end) ends the tiles too */
            for (int f = 0; f < pf_fn; f++)
                if (pf_f[f].seq == pf_pe[i].seq && pf_f[f].ddr == ddr) { g_pkstat[1]++; return pf_pkin = pf_pe[i].t; }
            break;
        }
    g_pkstat[2]++;
    return NULL;
}
/* does a later op of the range read rows [rows][rowb] at ddr as a linear's A (fast-linear shape) before an op
 * overwrites them? Scans up to 16 ops that run (the pinned case: to the range end) */
/* The answer is only a hint (a wrong one costs time, never bits: consumers match entries by address / shape and the
 * kills drop overwritten tensors), so it is memoised per op index for the range key (op table, range, arena, map
 * generation): the op table is cold in the caches (~0.07 us per op looked at; a 16-op scan cost 1.1 us per linear) */
#define PK_MEMO 1024
static uint8_t pk_memo[PK_MEMO];           /* 0 unknown, 1 no, 2 yes */
static const void *pk_mkey[4];
static void pk_memo_key(const mbh_op *tab, uint32_t i0, uint32_t i1, const uint8_t *base)
{
    extern unsigned g_res_gen;
    const void *key[4] = {tab, (const void *)(uintptr_t)(i0 | i1 << 16), base, (const void *)(uintptr_t)g_res_gen};
    if (memcmp(key, pk_mkey, sizeof key)) { memcpy(pk_mkey, key, sizeof key); memset(pk_memo, 0, sizeof pk_memo); }
}
int mbh_pk_want(const mbh_op *op, const void *ddr, uint32_t rowb, uint32_t rows, int pin)
{
    if (!pf_pk || !pf_tab || op < pf_tab || op >= pf_tab + pf_i1) return 0;
    if ((rowb & 127) || rowb > (pin ? PF_PKP : PF_PKS) / 32 || rows > 32) return 0;
    const uint32_t i = (uint32_t)(op - pf_tab);
    if (i < PK_MEMO && pk_memo[i]) return pk_memo[i] - 1;
    int n = 0, r = 0;
    for (const mbh_op *o = op + 1; o < pf_tab + pf_i1; o++) {
        if (o->kind == MBH_NONE) continue;
        if (o->kind == MBH_LIN16 && pf_base + o->in0 == (const uint8_t *)ddr && (uint32_t)o->K * 2 == rowb &&
            o->kt * 32 == o->K && (uint32_t)o->M <= rows && (o->flags & MBH_F_WPF) && !(o->flags & MBH_F_PRE) && !(o->ip[22] & 1)) {
            r = 1;
            break;
        }
        if (pf_base + o->out0 == (const uint8_t *)ddr || pf_base + o->out1 == (const uint8_t *)ddr || pf_base + o->out2 == (const uint8_t *)ddr) break;
        if (!pin && ++n >= 16) break;
    }
    if (i < PK_MEMO) pk_memo[i] = (uint8_t)(r + 1);
    return r;
}

static inline uint32_t pf_al(uint32_t x, uint32_t a) { return (x + a - 1) & ~(a - 1); }
static inline uint32_t pf_bank_bytes(const mbh_op *op) { return pf_al((uint32_t)op->nt * 256, 4096); }
static inline uint32_t pf_size(const mbh_op *op) { return pf_bank_bytes(op) + (uint32_t)op->nt * op->kt * 2048u; }

/* ---- r4-stu own mode (g_stu_flags bit 3, HTP_STU=8): the prefetch thread runs the pump ----
 * The executor-side pump (scan of the coming ops, ring allocation, request queue: 0.1-1.4 us per op, ~24 us per student
 * step on the executor's critical path) moves to the prefetch thread, which issues the descriptors itself. The
 * executor publishes the op it is at (o_xop) and the ring bytes / entries it has freed (o_rd, o_et); the thread
 * publishes entries pushed (o_eh), entries complete (o_ed) and the next op it has not decided yet (o_scan). Entries
 * are pushed in op order; at a WPF linear the executor waits until the thread has decided that op (o_scan > i), so an
 * entry is never pushed for an op the executor has passed. Same ring, cap, chunking and skip rule as the executor
 * pump, so the same ops are prefetched (weights are copies: outputs are unchanged). */
static int pf_om;                          /* executor: own mode on for this range */
static atomic_uint o_xop, o_rd, o_et, o_eh, o_ed, o_scan, o_gen, o_ack;
static unsigned o_tgen;                    /* thread: generation it has initialised */
static uint32_t o_cur, o_wr;               /* thread: cursor, ring bytes allocated */
static unsigned o_teh, o_ted;              /* thread: entries pushed / complete */
static unsigned o_first[PF_NENT];          /* thread: first descriptor of each entry */
static int o_started;
static unsigned o_xet;                     /* executor: entries freed */
static inline int g_stu_own(void) { extern int g_stu_flags; return (g_stu_flags >> 3) & 1; }
/* ---- r4-stu cross-step weight residency (own mode + g_stu_flags bit 6, HTP_STU=0x40) ----
 * A decode loop runs the same graph range again and again (the student: 5 steps per action, the same 13.3 MB of
 * weights each step). The weights of the first WPF linears of the range (in op order, up to PF_RES bytes) are kept in a
 * VTCM region below the ring across ranges: the first range of a key (op table, range, slot base, map generation)
 * copies them there through the prefetch thread like any prefetch (cold), later ranges read them in place (warm) and
 * the stream carries only the rest. Any range or VTCM probe that is not this key's own-mode range drops it. */
#define PF_RES0 (2560u << 10)
static uint32_t PF_RES = PF_RES0;          /* g_stu_flags bits 24-31: size in 256 KB units (0: 2.5 MB) */
#define PF_RESN 128
static uint32_t res_op[PF_RESN], res_off[PF_RESN], res_n, res_bytes;
static const void *res_key[4];
static int res_valid, res_warm, res_on;    /* valid copy in VTCM / this range reads it / this range uses residency */
static uint32_t res_xcur, res_tcur;        /* executor / thread cursor into res_op */
static uint8_t *res_base;
static const uint8_t *res_ptr;             /* executor: the running op's resident copy (pf_cur == -2) */
unsigned g_res_gen;                        /* bumped when a slot is mapped (mbhtp_map hook) */
void mbh_pf_res_drop(void) { res_valid = 0; }
static void pf_res_plan(const mbh_op *tab, uint32_t i0, uint32_t i1, uint8_t *base)
{
    const void *key[4] = {tab, (const void *)(uintptr_t)(i0 | i1 << 16), base, (const void *)(uintptr_t)g_res_gen};
    res_warm = res_valid && !memcmp(key, res_key, sizeof key);
    if (res_warm) return;
    res_valid = 0;
    memcpy(res_key, key, sizeof key);
    res_n = 0; res_bytes = 0;
    for (uint32_t i = i0 > pf_skip ? i0 : pf_skip; i < i1 && res_n < PF_RESN; i++) {
        const mbh_op *op = &tab[i];
        if (op->kind != MBH_LIN16 || !(op->flags & MBH_F_WPF)) continue;
        const uint32_t sz = pf_size(op);
        if (sz > pf_rs / 2) continue;
        if (res_bytes + sz > PF_RES) break;                 /* a prefix of the stream: the earliest weights */
        res_op[res_n] = i; res_off[res_n] = res_bytes; res_n++;
        res_bytes += sz;
    }
}
static void pf_own_begin(void)
{
    pf_om = 1;
    res_xcur = 0;
    atomic_store(&pf_active, 1);
    o_xet = 0;
    atomic_store_explicit(&o_xop, pf_cursor, memory_order_relaxed);
    atomic_store_explicit(&o_rd, 0, memory_order_relaxed);
    atomic_store_explicit(&o_et, 0, memory_order_relaxed);
    atomic_store_explicit(&o_eh, 0, memory_order_relaxed);
    atomic_store_explicit(&o_ed, 0, memory_order_relaxed);
    atomic_store_explicit(&o_scan, pf_cursor, memory_order_relaxed);
    atomic_fetch_add_explicit(&o_gen, 1, memory_order_release);
    atomic_store_explicit(&pf_own, 1, memory_order_release);
    qurt_sem_up(&pf_sem);
}
/* one thread iteration; returns 0 when the thread may sleep (own mode ended and acknowledged) */
static int pf_own_step(void)
{
    const unsigned gen = atomic_load_explicit(&o_gen, memory_order_acquire);
    if (gen != o_tgen) {                                   /* new range */
        o_tgen = gen;

        o_cur = pf_skip > pf_cursor ? pf_skip : pf_cursor;
        o_wr = 0; o_teh = o_ted = 0; o_started = 0; res_tcur = 0;
    }
    if (!atomic_load_explicit(&pf_active, memory_order_acquire) && atomic_load_explicit(&o_ack, memory_order_relaxed) != gen) {
        /* the executor ended the range: every entry is complete (it waited); acknowledge and stop */
        atomic_store_explicit(&o_ack, gen, memory_order_release);
        atomic_store_explicit(&pf_own, 0, memory_order_release);
        return 0;
    }
    int work = 0;
    while (o_ted != o_teh && pf_desc_done(pf_e[o_ted % PF_NENT].req)) {
        o_ted++;
        atomic_store_explicit(&o_ed, o_ted, memory_order_release);
        work = 1;
    }
    if (!o_started) {
        if (atomic_load_explicit(&o_xop, memory_order_relaxed) < pf_skip) { __asm__ volatile("pause(#8)"); return 1; }
        o_started = 1;
    }
    const uint32_t scan0 = o_cur;
    while (o_cur < pf_i1) {
        const mbh_op *op = &pf_tab[o_cur];
        if (op->kind != MBH_LIN16 || !(op->flags & MBH_F_WPF)) { o_cur++; continue; }
        const int isres = res_on && res_tcur < res_n && res_op[res_tcur] == o_cur;
        if (isres && res_warm) { res_tcur++; o_cur++; continue; }       /* resident: nothing to stream */
        if (o_teh - atomic_load_explicit(&o_et, memory_order_acquire) >= PF_NENT) break;
        const uint32_t sz = pf_size(op);
        if (!isres && o_ted != o_teh && o_wr - pf_e[o_ted % PF_NENT].start + sz > g_pf_cap) break;   /* enough in flight */
        if (sz > pf_rs / 2) { o_cur++; continue; }
        uint32_t w = o_wr;
        if (!isres) {
            const uint32_t pos = w % pf_rs;
            if (pos + sz > pf_rs) w += pf_rs - pos;
            if (w + sz - atomic_load_explicit(&o_rd, memory_order_acquire) > pf_rs) break;      /* ring full: later */
        }
        const uint32_t bb = pf_bank_bytes(op), wb = (uint32_t)op->nt * op->kt * 2048u, nb = (uint32_t)op->nt * 256;
        const unsigned nd = 1 + (wb + g_pf_chunk - 1) / g_pf_chunk + (nb > g_pf_chunk);
        if (o_ted != o_teh && pf_dpush + nd - o_first[o_ted % PF_NENT] >= PF_NDESC) break;
        /* cold resident op: copied into the resident region (entry offset relative to the ring, mod 2^32); it takes
         * no ring space (end = start = the ring bytes so far, so freeing it moves nothing) */
        const uint32_t off = isres ? (uint32_t)((res_base + res_off[res_tcur]) - pf_ring) : w % pf_rs;
        if (isres) { res_tcur++; w = o_wr; }
        const unsigned first = pf_dpush;
        unsigned last = 0;
        for (uint32_t o = 0; o < nb; o += g_pf_chunk)
            last = (unsigned)pf_dma((uint32_t)(uintptr_t)(pf_ring + off + o), (uint32_t)(uintptr_t)(pf_base + op->bank + o), nb - o < g_pf_chunk ? nb - o : g_pf_chunk);
        for (uint32_t o = 0; o < wb; o += g_pf_chunk)
            last = (unsigned)pf_dma((uint32_t)(uintptr_t)(pf_ring + off + bb + o), (uint32_t)(uintptr_t)(pf_base + op->w + o), wb - o < g_pf_chunk ? wb - o : g_pf_chunk);
        o_first[o_teh % PF_NENT] = first;
        const uint32_t wend = isres ? o_wr : w + sz;
        pf_e[o_teh % PF_NENT] = (pf_ent){o_cur, off, wend, last, o_wr};
        o_teh++;
        o_wr = wend;
        g_pfstat[2] += sz;
        o_cur++;
        atomic_store_explicit(&o_eh, o_teh, memory_order_release);
        work = 1;
    }
    if (o_cur != scan0) { atomic_store_explicit(&o_scan, o_cur, memory_order_release); work = 1; }
    if (!work) { extern int g_stu_flags; if (g_stu_flags & 4) __asm__ volatile("pause(#255)"); else __asm__ volatile("pause(#8)"); }   /* bit 2: long pause */
    return 1;
}
static void pf_own_pump(uint32_t i)
{
    atomic_store_explicit(&o_xop, i, memory_order_relaxed);
    pf_cur = -1;
    if (i < pf_skip) return;
    const mbh_op *op = &pf_tab[i];
    if (op->kind != MBH_LIN16 || !(op->flags & MBH_F_WPF)) return;
    if (res_on && res_warm && res_xcur < res_n && res_op[res_xcur] == i) {   /* resident copy, nothing to wait for */
        res_ptr = res_base + res_off[res_xcur++];
        pf_cur = -2;
        g_pfstat[1]++;
        return;
    }
    while (atomic_load_explicit(&o_scan, memory_order_acquire) <= i) __asm__ volatile("pause(#4)");
    const unsigned eh = atomic_load_explicit(&o_eh, memory_order_acquire);
    if (eh != o_xet && pf_e[o_xet % PF_NENT].op == i) pf_cur = (int)(o_xet % PF_NENT);
}
static void pf_own_wait(void)
{
    uint64_t t0 = mbh_qt();
    while ((int)(atomic_load_explicit(&o_ed, memory_order_acquire) - o_xet) <= 0) __asm__ volatile("pause(#4)");
    g_pfstat[0] += mbh_qt() - t0;
}
static void pf_own_end_op(void)
{
    if (pf_cur == -2) { pf_cur = -1; return; }
    if (pf_cur >= 0) {
        atomic_store_explicit(&o_rd, pf_e[pf_cur].end, memory_order_release);
        o_xet++;
        atomic_store_explicit(&o_et, o_xet, memory_order_release);
    }
    pf_cur = -1;
}
static void pf_own_end(void)
{
    /* every pushed entry was used by its linear (which waited for it); wait for the thread to see the end */
    while ((int)(atomic_load_explicit(&o_ed, memory_order_acquire) - atomic_load_explicit(&o_eh, memory_order_acquire)) < 0) __asm__ volatile("pause(#4)");
    const unsigned gen = atomic_load_explicit(&o_gen, memory_order_relaxed);
    atomic_store_explicit(&pf_active, 0, memory_order_release);
    while (atomic_load_explicit(&o_ack, memory_order_acquire) != gen) __asm__ volatile("pause(#4)");
    pf_om = 0;
    if (res_on) res_valid = 1;                             /* the resident region holds this key's weights now */
}

int mbh_pf_begin(const mbh_op *tab, uint32_t i0, uint32_t i1, uint8_t *base, uint32_t ring_kb)
{
    pf_rs = 0;
    pf_pk = NULL; pf_pen = 0; pf_pkin = NULL;           /* r6-stu pack fusion: off unless carved below */
    const int noho = (ring_kb >> 31) & 1;                  /* bit 31: no output handoff */
    g_fwd_on = !((ring_kb >> 30) & 1);                     /* bit 30: no forwarding */
    pf_skip = i0 + ((ring_kb >> 16) & 0xff);               /* bits 16-23 (htp-qnn252-tf): first op that pumps */
    ring_kb &= 0xffff;
    if (!pf_up || !ring_kb) return 0;
    const uint32_t rs = ring_kb << 10;
    if (rs + PF_HO + 2 * PF_PIN + (1u << 20) > g_vtcm_size) return 0;
    pf_vtcm_saved = g_vtcm_size;
    g_vtcm_size -= rs;
    pf_ring = g_vtcm + g_vtcm_size;
    g_vtcm_size -= PF_HO + 2 * PF_PIN;
    pf_ho = noho ? NULL : g_vtcm + g_vtcm_size;
    pf_hon = 0;
    pf_fn = 0;
    for (int k = 0; k < PF_NHO; k++) pf_hodma[k] = -1;
    pf_rs = rs;
    pf_tab = tab;
    pf_base = base;
    pf_cursor = i0;
    pf_i1 = i1;
    pf_wr = pf_rd = 0;
    pf_eh = pf_et = pf_ec = 0;
    pf_cur = -1;
    if (g_stu_own()) {                                     /* r4-stu: the prefetch thread runs the pump */
        extern int g_stu_flags; extern int mbh_share_mode(void);
        PF_RES = ((uint32_t)g_stu_flags >> 24) ? ((uint32_t)g_stu_flags >> 24) << 18 : PF_RES0;
        res_on = (g_stu_flags & 0x40) && !mbh_share_mode() && g_vtcm_size > PF_RES + (512u << 10);
        if (res_on) {
            g_vtcm_size -= PF_RES;                         /* region just below the handoff slots, same place every range */
            res_base = g_vtcm + g_vtcm_size;
            pf_res_plan(tab, i0, i1, base);
        } else res_valid = 0;
        /* r6-stu pack fusion: tile slots below the resident region (which stays where it was); bit 13 = off */
        if (!(g_stu_flags & 0x2000) && pf_ho && g_vtcm_size > PF_PKV + (512u << 10)) {
            g_vtcm_size -= PF_PKV;
            pf_pk = g_vtcm + g_vtcm_size;
            pf_pkn = pf_pkpn = 0;
            pk_memo_key(tab, i0, i1, base);
        }
        pf_own_begin();
        return 1;
    }
    res_valid = 0;
    atomic_store(&pf_active, 1);
    qurt_sem_up(&pf_sem);
    return 1;
}
void mbh_pf_pump(uint32_t i)
{
    if (!pf_rs) return;
    if (pf_om) { pf_own_pump(i); return; }
    if (i < pf_skip) { pf_cur = -1; return; }
    if (pf_cursor < i) pf_cursor = i;
    const unsigned dn = atomic_load_explicit(&pf_done, memory_order_acquire);
    if ((int)(pf_ec - pf_et) < 0) pf_ec = pf_et;
    while (pf_ec != pf_eh && (int)(dn - pf_e[pf_ec % PF_NENT].req) >= 0) pf_ec++;
    while (pf_cursor < pf_i1 && pf_eh - pf_et < PF_NENT) {
        const mbh_op *op = &pf_tab[pf_cursor];
        if (op->kind != MBH_LIN16 || !(op->flags & MBH_F_WPF)) { pf_cursor++; continue; }
        const uint32_t sz = pf_size(op);
        if (pf_ec != pf_eh && pf_wr - pf_e[pf_ec % PF_NENT].start + sz > g_pf_cap) break;   /* enough in flight */
        if (sz > pf_rs / 2) { pf_cursor++; continue; }
        uint32_t w = pf_wr;
        const uint32_t pos = w % pf_rs;
        if (pos + sz > pf_rs) w += pf_rs - pos;                 /* no room before the end: wrap */
        if (w + sz - pf_rd > pf_rs) break;                      /* ring full: later */
        const uint32_t off = w % pf_rs;
        const unsigned q = atomic_load_explicit(&pf_qhead, memory_order_relaxed);
        if (q - atomic_load_explicit(&pf_done, memory_order_acquire) + 2 > PF_NREQ) break;
        const uint32_t bb = pf_bank_bytes(op);
        pf_q[q % PF_NREQ] = (pf_req){(uint32_t)(uintptr_t)(pf_ring + off), (uint32_t)(uintptr_t)(pf_base + op->bank),
                                     (uint32_t)op->nt * 256};
        pf_q[(q + 1) % PF_NREQ] = (pf_req){(uint32_t)(uintptr_t)(pf_ring + off + bb), (uint32_t)(uintptr_t)(pf_base + op->w),
                                           (uint32_t)op->nt * op->kt * 2048u};
        atomic_store_explicit(&pf_qhead, q + 2, memory_order_release);
        pf_e[pf_eh % PF_NENT] = (pf_ent){pf_cursor, off, w + sz, q + 2, pf_wr};
        pf_eh++;
        pf_wr = w + sz;
        g_pfstat[2] += sz;
        pf_cursor++;
    }
    pf_cur = (pf_eh != pf_et && pf_e[pf_et % PF_NENT].op == i) ? (int)(pf_et % PF_NENT) : -1;
}
/* ring copy of the running op's weights (packed tiles) and bias banks, or NULL */
const uint8_t *mbh_pf_cur(const uint8_t **banks)
{
    if (pf_cur == -2) { *banks = res_ptr; return res_ptr + pf_bank_bytes(&pf_tab[res_op[res_xcur - 1]]); }   /* r4-stu resident */
    if (pf_cur < 0) { g_pfstat[3]++; return NULL; }
    const pf_ent *e = &pf_e[pf_cur];
    *banks = pf_ring + e->off;
    g_pfstat[1]++;
    return pf_ring + e->off + pf_bank_bytes(&pf_tab[e->op]);
}
void mbh_pf_wait_cur(void)
{
    if (pf_cur < 0) return;
    if (pf_om) { pf_own_wait(); return; }
    const unsigned req = pf_e[pf_cur].req;
    uint64_t t0 = mbh_qt();
    while ((int)(atomic_load_explicit(&pf_done, memory_order_acquire) - req) < 0) __asm__ volatile("pause(#4)");
    g_pfstat[0] += mbh_qt() - t0;
}
void mbh_pf_end_op(uint32_t i)
{
    pf_pkin = NULL;                                        /* r6-stu */
    if (!pf_rs) return;
    if (pf_om) { pf_own_end_op(); return; }
    if (pf_eh != pf_et && pf_e[pf_et % PF_NENT].op == i) {
        pf_rd = pf_e[pf_et % PF_NENT].end;
        pf_et++;
    }
    pf_cur = -1;
}
void mbh_pf_end(void)
{
    if (!pf_rs) return;
    if (pf_om) { pf_own_end(); mbh_dma_drain(); }          /* r4-stu own mode */
    else {
    const unsigned q = atomic_load(&pf_qhead);
    while ((int)(atomic_load_explicit(&pf_done, memory_order_acquire) - q) < 0) __asm__ volatile("pause(#4)");
    mbh_dma_drain();                                       /* outputs left in flight by handoff kernels */
    atomic_store(&pf_active, 0);
    }
    g_vtcm_size = pf_vtcm_saved;
    pf_ho = NULL;
    pf_fn = 0;
    pf_pk = NULL; pf_pen = 0; pf_pkin = NULL;           /* r6-stu */
    pf_rs = 0;
    pf_cur = -1;
}
