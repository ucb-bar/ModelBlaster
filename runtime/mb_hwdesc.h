/* mb_hwdesc.h: per-target hardware description and BLIS-style GEMM block sizes.
 *
 * One small table row per target (core kind): cache sizes, how many cores share the L2, the micro-kernel register
 * tile (MR x NR x KR) and element sizes. The block sizes of the BLIS loop nest
 *
 *   for jc in N step NC            (B~ panel KC x NC: L3 if any, else streamed)
 *     for pc in K step KC          (B micro-panel KC x NR: L1)
 *       for ic in M step MC        (A~ block MC x KC, packed: the team's share of L2)
 *         for jr in NC step NR     (parallel over the team)
 *           for ir in MC step MR   (parallel over the team when NC / NR is short)
 *             micro-kernel MR x NR x KC
 *
 * are derived from the row at run time (mb_blis_derive), not hard-coded: KC fills a fraction of L1 with one B
 * micro-panel, MC fills a fraction of the L2 share of the cores that run the GEMM with A~, NC is N without an L3
 * (or the L3 share), capped so the int32 partial sums of a split K stay in L2. On Linux the cache sizes of the row are
 * replaced by sysfs (mb_hwdesc_probe), so the same row serves a part with a different cache configuration.
 *
 * Header-only C99; no OS dependency unless MB_HWDESC_SYSFS is defined (Linux user space). */
#ifndef MB_HWDESC_H
#define MB_HWDESC_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct mb_hwdesc {
    const char *name;
    int vlen_bits;      /* vector length (0: none) */
    int l1d;            /* bytes per core */
    int l2;             /* bytes per L2 instance */
    int l2_share;       /* cores on one L2 instance */
    int l3;             /* bytes (0: none) */
    int tcm;            /* bytes of core-addressable TCM (0: none or not used) */
    int spad, acc;      /* accelerator-private scratchpad / accumulator bytes (Gemmini; 0: none) */
    int mr, nr, kr;     /* micro-kernel register tile: rows of A, columns of B, k step */
    int a_elem, b_elem, c_elem;  /* bytes per packed-A, packed-B and partial-sum element */
    const char *src;    /* where the cache numbers come from */
    /* selection (per target, measured: k3_hwchar PLAN.md "Selection rule"): split_k 0 = never split K (KC = K: the
     * full-K B micro-panel streams from L2 instead); fsel: a GEMM takes the blocked path only when its full-K B
     * micro-panel (K x NR x b_elem) exceeds fsel x L1 (0: always) */
    int split_k;
    double fsel;
} mb_hwdesc;

/* Fractions of the BLIS heuristic (Low et al., "Analytical modeling is enough for high-performance BLIS", TOMS 2016,
 * simplified): one B micro-panel takes half of L1 (the other half: A micro-panel stream, C tile, epilogue buffers);
 * A~ takes half of the L2 share. FC > 0 caps NC so a split K's int32 partial sums fit FC of the L2 share (off: a
 * measured loss on the K1 and the A100, from the A~ re-pack per extra jc chunk). */
#ifndef MB_BLIS_F1
#define MB_BLIS_F1 0.5
#endif
#ifndef MB_BLIS_F2
#define MB_BLIS_F2 0.5
#endif
#ifndef MB_BLIS_FC
#define MB_BLIS_FC 0.0
#endif

/* Rows. Cache numbers: K3 and K1 from sysfs on the boards (k3_hwchar, k1_overheads); Chipyard from the configs the
 * FireSim images were built with (see the backport notes); Gemmini: DIM 16, 256 KiB scratchpad, 64 KiB accumulator. */
enum { MB_HW_K3_X100, MB_HW_K3_A100, MB_HW_K1_X60, MB_HW_SATURN, MB_HW_GEMMINI, MB_HW_N };
static const mb_hwdesc mb_hw_table[MB_HW_N] = {
    /* name        vlen  l1d       l2              share l3 tcm spad acc mr  nr  kr  a b c */
    {"k3_x100",    256,  64 << 10, 4 << 20,        4,    0, 0,  0,   0,  8,  16, 8,  1, 1, 4, "table (k3 sysfs 2026-11-27)", 1, 0.25},
    {"k3_a100",    1024, 64 << 10, 1 << 20,        4,    0, 0,  0,   0,  16, 32, 16, 1, 1, 4, "table (k3 sysfs 2026-11-27)", 1, 0.25},
    {"k1_x60",     256,  32 << 10, 512 << 10,      4,    0, 0,  0,   0,  8,  16, 8,  1, 1, 4, "table (k1 sysfs, spacemit_k1.json)", 0, 0.0},
    /* Saturn: chipyard REFV256D128DualRocketGemmini*Config (deployed FireSim image): WithRocketVectorUnit(256, 128)
     * = VLEN 256 / DLEN 128; WithNHugeCores L1D 64 sets x 8 ways x 64 B = 32 KiB; WithInclusiveCache default 512 KiB,
     * 8 ways, 1 bank, shared by the 2 harts (4 on the Quad configs: MB_SATURN_L2_SHARE). The Shuttle + OPU tile
     * (GemminiAndOPUShuttleConfig, VLEN 128) has a 16 KiB L1D (ShuttleDCacheParams 64 x 4 x 64 B). Tile of
     * rvv_linear_s8_rvv_blis: 2 x 2, k step VLEN / 8 (set at run time). */
    {"saturn_rvv", 256,  32 << 10, 512 << 10,      2,    0, 0,  0,   0,  2,  2,  32, 1, 1, 4, "chipyard REFV256D128DualRocket config", 1, 0.0},
    /* Gemmini Q31GemminiConfig (q31Config): DIM 16 x 16, sp 256 KiB, acc 64 KiB, on the same Rocket tile (32 KiB L1D,
     * 512 KiB shared L2); Q31Ws32x32Acc: DIM 32, sp 256 KiB, acc 128 KiB */
    {"gemmini",    0,    32 << 10, 512 << 10,      2,    0, 0,  256 << 10, 64 << 10, 16, 16, 16, 1, 1, 4, "gemmini Q31GemminiConfig", 1, 0.0},
};

static inline const mb_hwdesc *mb_hw_row(const char *name)
{
    for (int i = 0; i < MB_HW_N; i++)
        if (!strcmp(mb_hw_table[i].name, name)) return &mb_hw_table[i];
    return NULL;
}

#ifdef MB_HWDESC_SYSFS
/* cache sizes of `cpu` from /sys/devices/system/cpu/cpuN/cache/indexI; returns the number of fields replaced.
 * *dom: the first CPU of the L2's shared_cpu_list (the L2 domain id), -1 if unknown. */
static inline int mb_sysfs_read(const char *path, char *buf, int n)
{
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int r = fgets(buf, n, f) != NULL;
    fclose(f);
    if (r) buf[strcspn(buf, "\n")] = 0;
    return r;
}
static inline long mb_sysfs_size(const char *s)
{
    char *e;
    long v = strtol(s, &e, 10);
    if (*e == 'K' || *e == 'k') v <<= 10;
    else if (*e == 'M' || *e == 'm') v <<= 20;
    return v;
}
static inline int mb_list_count(const char *s, int *first)
{
    int n = 0, f = -1;
    while (*s) {
        char *e;
        long a = strtol(s, &e, 10), b = a;
        if (e == s) break;
        if (*e == '-') { s = e + 1; b = strtol(s, &e, 10); }
        if (f < 0) f = (int)a;
        n += (int)(b - a + 1);
        s = *e == ',' ? e + 1 : e;
    }
    if (first) *first = f;
    return n;
}
static inline int mb_hwdesc_probe(int cpu, mb_hwdesc *h, int *dom)
{
    int got = 0;
    if (dom) *dom = -1;
    for (int i = 0; i < 6; i++) {
        char p[128], lvl[16], typ[32], sz[32], sh[256];
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cache/index%d/level", cpu, i);
        if (!mb_sysfs_read(p, lvl, sizeof lvl)) break;
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cache/index%d/type", cpu, i);
        if (!mb_sysfs_read(p, typ, sizeof typ)) continue;
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cache/index%d/size", cpu, i);
        if (!mb_sysfs_read(p, sz, sizeof sz)) continue;
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cache/index%d/shared_cpu_list", cpu, i);
        if (!mb_sysfs_read(p, sh, sizeof sh)) sh[0] = 0;
        const long b = mb_sysfs_size(sz);
        const int L = atoi(lvl);
        if (L == 1 && !strcmp(typ, "Data")) { h->l1d = (int)b; got++; }
        else if (L == 2 && strcmp(typ, "Instruction")) {
            int f;
            const int n = mb_list_count(sh, &f);
            h->l2 = (int)b;
            if (n > 0) h->l2_share = n;
            if (dom) *dom = f;
            got++;
        } else if (L == 3 && strcmp(typ, "Instruction")) { h->l3 = (int)b; got++; }
    }
    if (got) h->src = "sysfs";
    return got;
}
#endif

/* Block sizes of one GEMM run by `team` cores that share one L2 instance (of l2_share cores), the team's part of the
 * problem being Mt x Nt x K. All results in elements, multiples of the micro-tile (mr / nr / kr). */
typedef struct { int kc, mc, nc; int npc, nic, njc; } mb_blis_blocks;

static inline int mb_round_up(int x, int m) { return (x + m - 1) / m * m; }
static inline int mb_imax(int a, int b) { return a > b ? a : b; }
/* split n into the fewest chunks of at most cap (multiple of q) of equal size: the chunk size */
static inline int mb_balance(int n, int cap, int q)
{
    if (cap < q) cap = q;
    cap = cap / q * q;
    const int k = (n + cap - 1) / cap;
    return mb_round_up((n + k - 1) / k, q);
}

/* f1 / f2 / fc: the fractions (MB_BLIS_F1 / F2 / FC by default; a run-time override for sweeps) */
static inline mb_blis_blocks mb_blis_derive_f(const mb_hwdesc *h, int Mt, int Nt, int K, int team, double f1, double f2,
                                              double fc)
{
    mb_blis_blocks b;
    /* KC: one B micro-panel (KC x NR) in F1 of L1 */
    const int kc_cap = (int)(f1 * h->l1d / ((double)h->nr * h->b_elem));
    b.kc = mb_balance(mb_imax(K, 1), kc_cap, h->kr);
    if (!h->split_k) b.kc = mb_round_up(mb_imax(K, 1), h->kr);   /* row says: never split K */
    b.npc = (K + b.kc - 1) / b.kc;
    /* MC: A~ (MC x KC) in F2 of the team's share of the L2 (the other cores on the L2 may run other work) */
    const int share = h->l2_share > 0 ? h->l2_share : 1;
    const double l2t = (double)h->l2 * (team < share ? team : share) / share;
    const int mc_cap = (int)(f2 * l2t / ((double)b.kc * h->a_elem));
    b.mc = mb_balance(mb_imax(Mt, 1), mc_cap, h->mr);
    b.nic = (Mt + b.mc - 1) / b.mc;
    /* NC: N without an L3 (B~ streams; each B micro-panel is reused MC / MR times from L1), else the L3's B~ panel;
     * with a split K the int32 partial sums (Mt x NC) are capped at FC of the L2 share */
    int nc_cap = h->l3 ? (int)(0.5 * h->l3 / ((double)b.kc * h->b_elem)) : Nt;
    if (b.npc > 1 && fc > 0) {   /* off by default: as BLIS, C (here the int32 partial sums) lives in memory; its
                                    traffic per KC chunk, 2 x 4 B per KC MACs, is small next to A~ re-packs per jc */
        const int c2 = (int)(fc * l2t / ((double)mb_round_up(Mt, h->mr) * h->c_elem));
        if (c2 < nc_cap) nc_cap = c2;
    }
    b.nc = mb_balance(mb_imax(Nt, 1), nc_cap, h->nr);
    b.njc = (Nt + b.nc - 1) / b.nc;
    return b;
}
/* the selection rule of the row: take the blocked path for this K? */
static inline int mb_blis_select(const mb_hwdesc *h, int K)
{
    return (double)K * h->nr * h->b_elem > h->fsel * h->l1d;
}
static inline mb_blis_blocks mb_blis_derive(const mb_hwdesc *h, int Mt, int Nt, int K, int team)
{
    return mb_blis_derive_f(h, Mt, Nt, K, team, MB_BLIS_F1, MB_BLIS_F2, MB_BLIS_FC);
}
#endif
