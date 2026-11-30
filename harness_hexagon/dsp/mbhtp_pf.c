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
typedef struct { const uint8_t *ddr; const uint8_t *v; uint32_t rowb, rows, vstr; int slot; } pf_fwd;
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
void mbh_fwd_put(const void *ddr, uint32_t rowb, uint32_t rows, const uint8_t *v, uint32_t vstr)
{
    if (!pf_ho || !g_fwd_on || v < pf_ho || v >= pf_ho + PF_HO) return;
    mbh_fwd_kill(ddr);
    if (pf_fn == PF_NFWD) pf_f[0] = pf_f[--pf_fn];
    pf_f[pf_fn++] = (pf_fwd){(const uint8_t *)ddr, v, rowb, rows, vstr, (int)((v - pf_ho) / PF_HOS)};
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
    pf_f[pf_fn++] = (pf_fwd){(const uint8_t *)ddr, d, rowb, rows, vstr, -2 - k};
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

static inline uint32_t pf_al(uint32_t x, uint32_t a) { return (x + a - 1) & ~(a - 1); }
static inline uint32_t pf_bank_bytes(const mbh_op *op) { return pf_al((uint32_t)op->nt * 256, 4096); }
static inline uint32_t pf_size(const mbh_op *op) { return pf_bank_bytes(op) + (uint32_t)op->nt * op->kt * 2048u; }

int mbh_pf_begin(const mbh_op *tab, uint32_t i0, uint32_t i1, uint8_t *base, uint32_t ring_kb)
{
    pf_rs = 0;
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
    atomic_store(&pf_active, 1);
    qurt_sem_up(&pf_sem);
    return 1;
}
void mbh_pf_pump(uint32_t i)
{
    if (!pf_rs) return;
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
    if (pf_cur < 0) { g_pfstat[3]++; return NULL; }
    const pf_ent *e = &pf_e[pf_cur];
    *banks = pf_ring + e->off;
    g_pfstat[1]++;
    return pf_ring + e->off + pf_bank_bytes(&pf_tab[e->op]);
}
void mbh_pf_wait_cur(void)
{
    if (pf_cur < 0) return;
    const unsigned req = pf_e[pf_cur].req;
    uint64_t t0 = mbh_qt();
    while ((int)(atomic_load_explicit(&pf_done, memory_order_acquire) - req) < 0) __asm__ volatile("pause(#4)");
    g_pfstat[0] += mbh_qt() - t0;
}
void mbh_pf_end_op(uint32_t i)
{
    if (!pf_rs) return;
    if (pf_eh != pf_et && pf_e[pf_et % PF_NENT].op == i) {
        pf_rd = pf_e[pf_et % PF_NENT].end;
        pf_et++;
    }
    pf_cur = -1;
}
void mbh_pf_end(void)
{
    if (!pf_rs) return;
    const unsigned q = atomic_load(&pf_qhead);
    while ((int)(atomic_load_explicit(&pf_done, memory_order_acquire) - q) < 0) __asm__ volatile("pause(#4)");
    mbh_dma_drain();                                       /* outputs left in flight by handoff kernels */
    atomic_store(&pf_active, 0);
    g_vtcm_size = pf_vtcm_saved;
    pf_ho = NULL;
    pf_fn = 0;
    pf_rs = 0;
    pf_cur = -1;
}
