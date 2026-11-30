/*
 * Copyright (c) 2026 Dima Nikiforov <vnikiforov@berkeley.edu>
 * SPDX-License-Identifier: Apache-2.0
 *
 * modelblaster_pool — minimal raw-pthread parallel-for pool for the modelblaster
 * runtime. Drop-in replacement for the subset of pthreadpool that the
 * generated `parallel_<op>` wrappers actually use:
 *
 *     pthreadpool_create(N)             -> modelblaster_pool_create(N)
 *     pthreadpool_destroy(p)            -> modelblaster_pool_destroy(p)
 *     pthreadpool_get_threads_count(p)  -> modelblaster_pool_get_threads_count(p)
 *     pthreadpool_parallelize_1d(p, fn, ctx, range, flags)
 *                                       -> modelblaster_pool_parallelize_1d(...)
 *
 * The microbench in modelblaster/microbench/threadpool/ established that
 * pthreadpool's wrapper costs ~13 M target cycles per dispatch on the
 * FireSim quad-rocket-saturn build, while a raw pthreads + k_sem
 * rendezvous (the pattern this lib promotes from
 * bench_pthreads_raw.c) costs ~20k. That's a ~650x reduction in
 * dispatch overhead and is the entire motivation for this lib.
 *
 * Implementation notes:
 *
 *  - Workers are POSIX pthreads spawned at create time. On Zephyr they are
 *    pinned via pthread_attr_setaffinity_np (vendored Phase A patch — see
 *    modelblaster/harness_multi/zephyr_patches/posix-affinity.patch). On
 *    Linux each helper places ITSELF with mb_place_current_thread() (which
 *    also registers it for the K3 A100 cluster) and reports success to the
 *    creator before create returns. We use
 *    pthreads, not k_thread, so the API stays portable to non-Zephyr
 *    builds; the bench measured the POSIX layer cost as essentially
 *    zero on top of k_thread.
 *
 *  - We use Zephyr `k_sem` (not POSIX sem_t) for the rendezvous because
 *    the bench harness measured it as the cheapest cross-hart wakeup
 *    primitive available on the platform. The pool object is therefore
 *    Zephyr-only at runtime; any non-Zephyr port would swap k_sem for
 *    a POSIX equivalent and rely on the bench's "POSIX layer is free"
 *    finding. That port is runtime/mb_posix.h: build with
 *    -DMB_PLATFORM_POSIX -D_GNU_SOURCE and k_sem becomes sem_t.
 *    On hosted Linux each helper places itself (runtime/mb_placement.h) so
 *    it can register as a K3 A100 thread before pinning.
 *
 *  - Master participates in its own slice (slice index 0). The master
 *    posts start sems for workers 1..N-1, runs slice 0, then takes done
 *    sems from workers 1..N-1. This matches pthreadpool's behavior
 *    where the calling thread is counted as one of the N workers.
 *
 *  - n_workers == 0 returns NULL. Callers (the codegen-emitted
 *    `parallel_<op>` wrappers) already check for NULL pool and run
 *    sequentially in that case — preserving the existing behavior with
 *    pthreadpool_create(0).
 *
 *  - n_workers == 1 returns a non-NULL pool whose
 *    modelblaster_pool_get_threads_count() reports 1; in that case
 *    parallelize_1d runs the function on the master with no fanout.
 */

#ifndef MODELBLASTER_RUNTIME_MODELBLASTER_POOL_H
#define MODELBLASTER_RUNTIME_MODELBLASTER_POOL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Most threads one pool can hold, the master included. Public so callers can
 * size the hart list they pass to modelblaster_pool_create_on_harts. */
#define MODELBLASTER_POOL_MAX_WORKERS 16

struct modelblaster_pool_state;
typedef struct modelblaster_pool_state *modelblaster_pool_t;

/* Create a pool with `n_workers` total threads (caller participates as
 * worker 0; n_workers-1 helper threads are spawned and pinned to harts
 * 1..n_workers-1).
 *
 * Returns NULL on n_workers==0 (callers treat NULL as "run sequentially")
 * or on hard failure (out of memory, pthread_create failed). On any
 * partial failure during create we tear down anything we already
 * allocated and return NULL — never leak workers. */
modelblaster_pool_t modelblaster_pool_create(int n_workers);

/* Create the same pool on an explicit ordered hart set. ``harts[0]`` is the
 * calling/master thread (the caller is responsible for already being pinned
 * there); helper w is pinned to ``harts[w]``. On a K3 this is how a pool on the
 * A100 cluster gets harts 8..15. On hosted Linux it returns NULL if any helper
 * fails to place itself. modelblaster_pool_create(n) is this with 0..n-1. */
modelblaster_pool_t modelblaster_pool_create_on_harts(
    int n_workers, const int *harts);

/* Tear down: post a "die" signal to every worker, join them, free the
 * state. Safe on a NULL pointer (no-op). */
void modelblaster_pool_destroy(modelblaster_pool_t pool);

/* Total thread count (caller + helpers). pthreadpool_get_threads_count
 * returns the same convention. */
unsigned modelblaster_pool_get_threads_count(modelblaster_pool_t pool);

/* Parallel-for across [0, range): invoke fn(ctx, i) for every i. The
 * range is partitioned across `min(range, T)` slices where T is the
 * pool's thread count; helpers run their slices on their pinned harts,
 * the master runs slice 0 itself, then all done sems are gathered.
 *
 * `flags` is reserved for future use (e.g. matching pthreadpool's
 * NO_YIELD bit) — currently ignored.
 *
 * If pool == NULL, runs the loop sequentially on the calling thread. */
void modelblaster_pool_parallelize_1d(modelblaster_pool_t pool,
                                void (*fn)(void *ctx, size_t i),
                                void *ctx,
                                size_t range,
                                unsigned flags);

/* ---- static gangs (Linux and Zephyr, via xs_os.h) --------------------------
 * A gang is a pool WITHOUT threads of its own. The schedule runtime's worker
 * for harts[0] is the master; the workers of the other harts each have a
 * "slice" entry in their own static list at the same schedule position and
 * call modelblaster_pool_gang_serve() there. parallelize_1d() on a gang pool
 * publishes the job to those callers instead of waking pool threads, so a
 * split operator needs no helper threads, no start/done semaphores and no
 * per-hart locks: exclusivity comes from the workers' static order.
 *
 *   master:  gang_open(g, token); <kernel, calls parallelize_1d(g, ...)>;
 *            gang_close(g, token);
 *   helper:  gang_serve(g, wid, token, spin_first);   returns after close
 *
 * `token` identifies one execution of one gang entry and must increase from
 * one use of the gang to the next (the runtime uses epoch * N + entry + 1). */
modelblaster_pool_t modelblaster_pool_create_gang(int n_workers);
void modelblaster_pool_gang_open(modelblaster_pool_t gang, unsigned long long token);
void modelblaster_pool_gang_close(modelblaster_pool_t gang, unsigned long long token);
void modelblaster_pool_gang_serve(modelblaster_pool_t gang, int wid,
                                  unsigned long long token, int spin_first);

/* ---- Zephyr-only controls (A28: composite dispatches on FireSim) ---------
 * All three are no-ops on hosted Linux / the K1 Linux harness.
 *
 * modelblaster_pool_set_helper_prio(prio): Zephyr thread priority every helper
 *   created after this call runs at. Default: the creating thread's priority
 *   (pthread INHERIT_SCHED). The XPU-RT walker sets it to its workers'
 *   priority so a worker spinning in a k_yield release gate on a helper's hart
 *   cannot starve the helper (k_yield only yields to equal or higher
 *   priority). Each helper sets its priority itself and reports back before
 *   create returns, so a pool that exists has every helper running and at
 *   that priority.
 *
 * modelblaster_pool_set_irq_guard(pool, on): each slice runs with interrupts
 *   locked on the hart that runs it (arch_irq_lock), helpers included, and the
 *   master WAITS for its helpers by polling (k_sem_take K_NO_WAIT) instead of
 *   blocking, so it never blocks in the scheduler while its caller holds the
 *   per-dispatch IRQ guard (XPURT_IRQ_GUARD). Off by default.
 *
 * modelblaster_pool_helper_prio(pool): the priority the helpers were set to
 *   (INT32_MIN if unknown / not Zephyr). */
void modelblaster_pool_set_helper_prio(int prio);
void modelblaster_pool_set_irq_guard(modelblaster_pool_t pool, int on);
int modelblaster_pool_helper_prio(modelblaster_pool_t pool);

/* Slices the helpers (not the master) have run since create: nonzero is the
 * evidence that a pool of width > 1 really spread work. */
unsigned modelblaster_pool_helper_slices(modelblaster_pool_t pool);

/* Last pthread_create / pthread_attr error seen by a pool create on this
 * build (0 if none). Lets a caller print the rc in its FATAL line. */
int modelblaster_pool_last_error(void);

/* Count of weight repacks done INSIDE a run (a pool path that found no
 * pre-packed copy and built one on first use). Generated models bump it;
 * the walker prints it after the run, and a timed run needs it at 0 (the
 * repack belongs before t=0: model_<m>_pool_prepare). */
void modelblaster_pool_note_late_pack(void);
unsigned modelblaster_pool_late_packs(void);
/* Set while the walker's timed window is open; late packs are only counted
 * then. */
void modelblaster_pool_set_run_window(int open);

#ifdef __cplusplus
}
#endif

#endif /* MODELBLASTER_RUNTIME_MODELBLASTER_POOL_H */
