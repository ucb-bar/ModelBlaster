/* mb_blis.h: the target-independent parts of the BLIS-style GEMM driver: team barrier, work splits, and the
 * partition of a GEMM over teams of cores that share an L2 (the loop BLIS parallelises across L2 domains) and over
 * the cores of one team (jr, then ir). Header-only C11. */
#ifndef MB_BLIS_H
#define MB_BLIS_H
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>

/* sense-reversing spin barrier of n threads; `sense` is the caller's own flag (start 0) */
typedef struct {
    _Alignas(64) _Atomic int count;
    _Alignas(64) _Atomic int sense;
} mb_bar;

static inline void mb_bar_init(mb_bar *b) { atomic_store(&b->count, 0); atomic_store(&b->sense, 0); }
static inline void mb_bar_wait(mb_bar *b, int n, int *sense)
{
    if (n <= 1) return;
    const int s = !*sense;
    *sense = s;
    if (atomic_fetch_add_explicit(&b->count, 1, memory_order_acq_rel) == n - 1) {
        atomic_store_explicit(&b->count, 0, memory_order_relaxed);
        atomic_store_explicit(&b->sense, s, memory_order_release);
        return;
    }
    unsigned spins = 0;
    while (atomic_load_explicit(&b->sense, memory_order_acquire) != s)
        if (++spins > (1u << 20)) { sched_yield(); spins = 0; }
}

/* part i of n split into p near-equal contiguous parts */
static inline void mb_split(int n, int p, int i, int *lo, int *hi)
{
    *lo = (int)((int64_t)n * i / p);
    *hi = (int)((int64_t)n * (i + 1) / p);
}
/* part i of n split in proportion to weights w[0..p) */
static inline void mb_split_w(int n, const int *w, int p, int i, int *lo, int *hi)
{
    int64_t tot = 0, pre = 0;
    for (int j = 0; j < p; j++) { tot += w[j]; if (j < i) pre += w[j]; }
    *lo = (int)(n * pre / tot);
    *hi = (int)(n * (pre + w[i]) / tot);
}

/* split the P cores of a team over the jr and ir loops: pj cores along jr (the B micro-panels, private L1 reuse),
 * pi = P / pj along ir; pj = the largest divisor of P that is <= njr (BLIS: jr first, ir when jr is short) */
static inline void mb_team_grid(int P, int njr, int *pj, int *pi)
{
    int best = 1;
    for (int d = 1; d <= P; d++)
        if (P % d == 0 && d <= njr) best = d;
    *pj = best;
    *pi = P / best;
}

/* teams split the loop whose other operand is smaller (that operand is the one read by every team):
 * returns 1 to split jc (N) across teams, 0 to split ic (M) */
static inline int mb_team_split_n(int64_t M, int64_t N, int64_t K, int a_elem, int b_elem)
{
    return M * K * a_elem <= N * K * b_elem;
}
#endif
