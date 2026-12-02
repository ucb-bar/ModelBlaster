/* Opt-in HMX / HVX unit trace recorder (vq-unittrace; see mbhtp_ut.h). The whole file is empty without -DMBH_UNITTRACE.
 *
 * Buffer (host rpcmem in slot MBH_UT_SLOT, written with cached stores, cleaned to DDR by the flush probe):
 *   [0, 4096)            ut_hdr
 *   [rng_off, ...)       ut_rng x cap_rng (range records, executor)
 *   [ev_off[w], ...)     ut_ev x cap_ev[w] per thread w (0 = executor, 1..3 = HVX workers)
 * Each thread appends to its own array (no atomics). A thread's event that continues its previous event (same type,
 * op and slot, gap <= 16 cycles; HMX <= 256) extends it. Full arrays count drops (never wrap).
 * Probe 50: enable (src: u32 executor share in percent, default 40); 51: flush = off, open waits closed, header written,
 * buffer cleaned; stt[0..3] = events per thread, stt[4] = ranges, stt[5] = drops. */
#ifdef MBH_UNITTRACE
#include <string.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"

typedef struct { uint64_t t0; uint32_t dur; uint16_t op; uint8_t type; uint8_t slot; } ut_ev;        /* 16 B */
typedef struct { uint64_t qt0, pc0, qt1, pc1; uint32_t slot, i0, i1, seq; } ut_rng;                   /* 48 B */
typedef struct {
    uint32_t magic, version, nthr, ev_size, rng_size, cap_rng, n_rng, drop_rng;
    uint32_t cap_ev[MBH_UT_NT], n_ev[MBH_UT_NT], drop_ev[MBH_UT_NT];
    uint64_t ev_off[MBH_UT_NT], rng_off;
    uint64_t qt_on, pc_on, qt_off, pc_off;
} ut_hdr;
#define UT_MAGIC 0x54554248u

volatile int g_ut_on;
uint32_t g_ut_op, g_ut_slot;
int g_ut_hopen;
uint64_t g_ut_hs;
typedef struct {
    ut_ev *ev;
    uint32_t n, cap, drop, wopen, wtype;
    uint32_t ltype, lop, lslot;          /* the last event (merge test without reading the buffer back) */
    uint64_t ws, wl, lt0, lend;
} __attribute__((aligned(64))) ut_thr;
static ut_thr g_t[MBH_UT_NT];
static ut_rng *g_rg;
static uint32_t g_nrg, g_caprg, g_droprg;
static ut_hdr *g_h;
static uintptr_t g_sb[MBH_UT_NT], g_se[MBH_UT_NT];

void mbh_ut_reg(int w, const void *stack, uint32_t size)
{
    if (w < 0 || w >= MBH_UT_NT) return;
    g_sb[w] = (uintptr_t)stack;
    g_se[w] = g_sb[w] + size;
}
static inline int ut_self(void)
{
    uintptr_t sp;
    __asm__ volatile("%0 = r29" : "=r"(sp));
    for (int i = 0; i < MBH_UT_NT; i++)
        if (sp >= g_sb[i] && sp < g_se[i]) return i;
    return -1;
}
static inline void put(ut_thr *T, int type, uint64_t t0, uint64_t t1)
{
    const uint32_t op = g_ut_op, slot = g_ut_slot;
    if (t1 < t0) t1 = t0;
    if (T->n && T->ltype == (uint32_t)type && T->lop == op && T->lslot == slot && t0 >= T->lend &&
        t0 - T->lend <= (type == MBH_UT_HMX ? 256u : 16u)) {
        if (t1 > T->lend) { T->lend = t1; T->ev[T->n - 1].dur = (uint32_t)(t1 - T->lt0); }
        return;
    }
    if (T->n >= T->cap) { T->drop++; return; }
    ut_ev *e = &T->ev[T->n++];
    e->t0 = t0;
    e->dur = (uint32_t)(t1 - t0);
    e->op = (uint16_t)op;
    e->type = (uint8_t)type;
    e->slot = (uint8_t)slot;
    T->ltype = (uint32_t)type; T->lop = op; T->lslot = slot; T->lt0 = t0; T->lend = t1;
}
static inline void wclose(ut_thr *T)
{
    if (!T->wopen) return;
    T->wopen = 0;
    put(T, (int)T->wtype, T->ws, T->wl + 8);
}
void mbh_ut_rec(int w, int type, uint64_t t0, uint64_t t1)
{
    if (w < 0) w = ut_self();
    if (w < 0 || !g_ut_on) return;
    ut_thr *T = &g_t[w];
    wclose(T);
    put(T, type, t0, t1);
}
void mbh_ut_spin(int type)
{
    const int w = ut_self();
    if (w < 0) return;
    ut_thr *T = &g_t[w];
    const uint64_t t = mbh_ut_pc();
    if (T->wopen && T->wtype == (uint32_t)type && t - T->wl < 1024) { T->wl = t; return; }
    wclose(T);
    T->wopen = 1;
    T->wtype = (uint32_t)type;
    T->ws = T->wl = t;
}
void mbh_ut_hmx_open(void)
{
    g_ut_hs = mbh_ut_pc();
    g_ut_hopen = 1;
}
void mbh_ut_hmx_close(void)                 /* executor only (HMX lock holder) */
{
    g_ut_hopen = 0;
    if (g_ut_on) mbh_ut_rec(0, MBH_UT_HMX, g_ut_hs, mbh_ut_pc());
}
void mbh_ut_range(uint32_t slot, uint32_t i0, uint32_t i1, uint32_t seq, uint64_t qt0, uint64_t pc0, uint64_t qt1, uint64_t pc1)
{
    if (g_nrg >= g_caprg) { g_droprg++; return; }
    ut_rng *r = &g_rg[g_nrg++];
    r->qt0 = qt0; r->pc0 = pc0; r->qt1 = qt1; r->pc1 = pc1;
    r->slot = slot; r->i0 = i0; r->i1 = i1; r->seq = seq;
}

static int ut_enable(int exec_pct)
{
    uint8_t *b = g_slot_va[MBH_UT_SLOT];
    const uint32_t sz = g_slot_size[MBH_UT_SLOT];
    if (!b || sz < (8u << 20)) return AEE_EBADPARM;
    if (exec_pct <= 0 || exec_pct >= 100) exec_pct = 40;
    g_ut_on = 0;
    g_ut_hopen = 0;
    g_h = (ut_hdr *)b;
    memset(g_h, 0, sizeof *g_h);
    g_h->magic = UT_MAGIC;
    g_h->version = 1;
    g_h->nthr = MBH_UT_NT;
    g_h->ev_size = sizeof(ut_ev);
    g_h->rng_size = sizeof(ut_rng);
    g_caprg = (sz / 16) / sizeof(ut_rng);
    g_h->rng_off = 4096;
    g_rg = (ut_rng *)(b + g_h->rng_off);
    g_nrg = g_droprg = 0;
    uint64_t off = (g_h->rng_off + (uint64_t)g_caprg * sizeof(ut_rng) + 4095) & ~4095ull;
    const uint64_t rest = sz - off;
    for (int w = 0; w < MBH_UT_NT; w++) {
        const uint64_t share = w == 0 ? rest * (uint64_t)exec_pct / 100 : rest * (uint64_t)(100 - exec_pct) / 100 / (MBH_UT_NT - 1);
        ut_thr *T = &g_t[w];
        memset(T, 0, sizeof *T);
        T->ev = (ut_ev *)(b + off);
        T->cap = (uint32_t)(share / sizeof(ut_ev));
        g_h->ev_off[w] = off;
        g_h->cap_ev[w] = T->cap;
        off += ((uint64_t)T->cap * sizeof(ut_ev) + 4095) & ~4095ull;
    }
    g_h->cap_rng = g_caprg;
    g_h->qt_on = mbh_qt();
    g_h->pc_on = mbh_ut_pc();
    g_ut_on = 1;
    return 0;
}
static void ut_flush(int64_t *st, int ns)
{
    g_ut_on = 0;
    g_ut_hopen = 0;
    if (!g_h) return;
    uint32_t drops = g_droprg;
    for (int w = 0; w < MBH_UT_NT; w++) {
        ut_thr *T = &g_t[w];
        if (T->wopen) { T->wopen = 0; put(T, (int)T->wtype, T->ws, T->wl + 8); }
        g_h->n_ev[w] = T->n;
        g_h->drop_ev[w] = T->drop;
        drops += T->drop;
        if (ns > w) st[w] = T->n;
        mbh_clean(T->ev, T->n * (uint32_t)sizeof(ut_ev));
    }
    g_h->n_rng = g_nrg;
    g_h->drop_rng = g_droprg;
    g_h->qt_off = mbh_qt();
    g_h->pc_off = mbh_ut_pc();
    if (ns > 4) st[4] = g_nrg;
    if (ns > 5) st[5] = drops;
    mbh_clean(g_rg, g_nrg * (uint32_t)sizeof(ut_rng));
    mbh_clean(g_h, sizeof *g_h);
}
#include "HAP_power.h"
int mbh_ut_power(void *ctx, int mode)
{
    const int core = mode == 2 ? HAP_DCVS_VCORNER_SVS : mode == 3 ? HAP_DCVS_VCORNER_SVS2 : HAP_DCVS_VCORNER_NOM;
    const int hmx = mode == 2 ? HAP_DCVS_EXP_VCORNER_SVS : mode == 3 ? HAP_DCVS_EXP_VCORNER_LOW_SVS : HAP_DCVS_EXP_VCORNER_NOM;
    int bad = 0;
    HAP_power_request_t r;
    memset(&r, 0, sizeof r);
    r.type = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = TRUE;
    r.dcvs_v3.dcvs_enable = FALSE;
    r.dcvs_v3.set_bus_params = TRUE;
    r.dcvs_v3.bus_params.min_corner = core;
    r.dcvs_v3.bus_params.max_corner = core;
    r.dcvs_v3.bus_params.target_corner = core;
    r.dcvs_v3.set_core_params = TRUE;
    r.dcvs_v3.core_params.min_corner = core;
    r.dcvs_v3.core_params.max_corner = core;
    r.dcvs_v3.core_params.target_corner = core;
    r.dcvs_v3.set_sleep_disable = TRUE;
    r.dcvs_v3.sleep_disable = TRUE;
    if (HAP_power_set(ctx, &r)) bad |= 32;
    memset(&r, 0, sizeof r);
    r.type = HAP_power_set_HMX_v2;
    r.hmx_v2.set_power = TRUE;
    r.hmx_v2.power_up = TRUE;
    r.hmx_v2.set_clock = TRUE;
    r.hmx_v2.target_corner = hmx;
    r.hmx_v2.min_corner = hmx;
    r.hmx_v2.max_corner = hmx;
    r.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
    if (HAP_power_set(ctx, &r)) bad |= 64;
    return bad;
}
int mbh_ut_probe(int which, const uint8_t *src, int n, uint8_t *dst, int m, int64_t *st, int ns)
{
    (void)dst; (void)m;
    if (which == 50) {
        int pct = 0;
        if (n >= 4) memcpy(&pct, src, 4);
        return ut_enable(pct);
    }
    if (which == 51) { ut_flush(st, ns); return 0; }
    return AEE_EBADPARM;
}
#endif
