/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * micro-ROS baseline runtime: fixed-HW per-network ROS nodes.
 *
 *   net_a (hart NET_A_HART): rclc executor + rmw session 0
 *                            runs MODEL_<NET_A_NAME>_DISPATCH_FNS_<NET_A_BACKEND>
 *                            sequentially through the full graph.
 *                            timer @ NET_A_PERIOD_MS (0 = one-shot).
 *
 *   net_b (hart NET_B_HART): rclc executor + rmw session 1
 *                            runs MODEL_<NET_B_NAME>_DISPATCH_FNS_<NET_B_BACKEND>.
 *                            timer @ NET_B_PERIOD_MS.
 *
 *   net_c (hart NET_C_HART): [optional, MICROROS_3NET] rclc executor +
 *                            rmw session 2. Periodic like net_a. Shares
 *                            a hart with net_a or net_b. timer @
 *                            NET_C_PERIOD_MS.
 *
 *   broker (hart MICROROS_BROKER_HART): in-target XRCE-DDS broker —
 *                            single thread serving all sessions.
 *
 * Run window: net_a (periodic) keeps firing on its timer until net_b
 * (one-shot, the "long-running" network) completes its first iteration.
 * On net_b done both threads exit, main prints a CSV trace block + the
 * MODELBLASTER_WALL_CYCLES markers, then reboots. Mirrors the periodic-dronet-
 * during-yolov8-window pattern that the xpurt schedule expresses, so the
 * two harnesses' traces are directly comparable.
 *
 * Each dispatch within a network call is wrapped with k_cycle_get_64()
 * reads; tuples are appended to ros_trace[] and emitted as a single CSV
 * block once net_b completes — same trace-CSV shape as harness_xpurt's
 * MODELBLASTER_XPURT_TRACE block (entry_id, network, instance, dispatch_id,
 * op, name, kind, hart, start_cycles, end_cycles), with op+name left
 * blank (the host plotter resolves them by dispatch_id from the model's
 * graph.json). Cycle values are wall-relative to a single global t0
 * captured immediately before broker_start_pinned().
 */

#include <zephyr/kernel.h>
#include <string.h>
#include <zephyr/sys/printk.h>
#include <zephyr/sys/reboot.h>
#include <zephyr/sys/atomic.h>
#include <zephyr/fatal.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

#include <rcl/rcl.h>
#include <rcl/init_options.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <rmw_microros/rmw_microros.h>
#include <rmw_microros/custom_transport.h>
#include <std_msgs/msg/int32.h>

#include <microros_local/transport_loopback.h>
#include <microros_local/broker.h>

#include "net_a_includes.h"
#include "net_b_includes.h"
#ifdef MICROROS_3NET
#include "net_c_includes.h"
#endif

/* Per-model test-input binder macros, generated from the STAGED model.h of
 * this build (see harness_microros/CMakeLists.txt). Supplies
 * MB_BIND_TEST_INPUTS(<NAME_UP>, state) for models of ANY input arity --
 * fused_full declares input0/input1/input2 at int8 and a single input at
 * fp16, so `.input` alone does not compile. */
#include "net_input_binders.h"

/* ---- N-network (>3) support -----------------------------------------
 *
 * NET_A/NET_B/NET_C are compile-time identities: every per-network symbol in
 * this file (state struct, output buffer, dispatch table, reset-profile hook,
 * run_graph, timer callback) is a DISTINCT C type and symbol per model, so
 * there is nothing to loop over in C. That -- not the trace buffer, not the
 * hart count -- is what made 3 networks the ceiling
 * (CMakeLists.txt "supports 2 or 3 networks", run.sh likewise).
 *
 * MICROROS_NET_TABLE lifts it by having CMake GENERATE the per-network glue
 * (net_table_decls.h / net_table_bodies.h) from the same MODEL_NAMES list it
 * already uses to write net_a_includes.h, and adding a per-HART executor:
 * one Zephyr thread + one rclc_executor + one rmw session + one rcl node per
 * hart, carrying one rcl_timer per network pinned to that hart.
 *
 * Grouping by hart rather than by network is deliberate, for two reasons:
 *
 *   1. It is the idiomatic ROS 2 structure. A single-threaded executor with
 *      several timer callbacks is the commonest ROS deployment there is, and
 *      it keeps the baseline's semantics: each network is STATICALLY assigned
 *      to a hart at build time, callbacks run in registration (= spec) order,
 *      and nothing reorders or migrates work. It is fixed pinning with more
 *      than one model per core -- not a scheduler.
 *   2. It keeps the session count equal to the number of HARTS USED (<= 4),
 *      so it fits inside LOOPBACK_MAX_SESSIONS = 4
 *      (lib/microros_local/include/microros_local/transport_loopback.h:32)
 *      and CONFIG_MICROROS_NODES = 4 (prj.conf). One node+session PER NETWORK
 *      would need both raised, and CONFIG_MICROROS_NODES is propagated into
 *      libmicroros's STATIC rmw pools by configure_colcon_meta, i.e. a full
 *      libmicroros rebuild. Exceeding either cap is exactly the failure
 *      prj.conf:16-22 documents: the Nth rclc_node_init_default fails on a
 *      full pool and that network silently never runs.
 *
 * The legacy <=3-network path below is untouched and still the one every
 * existing cell builds, so published numbers cannot move. */
#ifdef MICROROS_NET_TABLE
#include "net_table_decls.h"
#endif

#define _STR_(x) #x
#define STR(x) _STR_(x)

/* Default cap on periodic-net iterations before we force-exit. With a
 * 50 ms dronet timer and a typical yolov8 cost of ~120 ms, the periodic
 * net normally fires 3-5 times during the run window. Cap at 30 iters
 * (~1.5 s simulated) to bound wall-clock time on placements where
 * yolov8 hangs/faults — keeps the trace block reachable before OOM. */
#ifndef NET_A_MAX_ITERS
#define NET_A_MAX_ITERS 30
#endif

/* Bigger trace ring so 30-iter dronet (30 ops * 30 iters = 900 entries) +
 * yolov8 (~150 entries) fit without dropping records. */
#ifndef ROS_TRACE_MAX
#define ROS_TRACE_MAX 4096
#endif

/* ---- per-network instance targets ----------------------------------
 *
 * NET_A_MAX_ITERS above is a single global cap that every periodic network
 * shares. The wl_sweep specs do not work that way: each network declares its
 * own `num_instances` (fastdepth 2, dronet_sf 2, mlp_control_sd 16,
 * yolov8_nano_sc 1). NET_{A,B,C}_INSTANCES carries those per network; the
 * build system leaves them undefined unless MODEL_INSTANCES was passed, in
 * which case they fall back to NET_A_MAX_ITERS and behaviour is unchanged. */
#ifndef NET_A_INSTANCES
#define NET_A_INSTANCES NET_A_MAX_ITERS
#endif
#ifndef NET_B_INSTANCES
#define NET_B_INSTANCES NET_A_MAX_ITERS
#endif
#ifndef NET_C_INSTANCES
#define NET_C_INSTANCES NET_A_MAX_ITERS
#endif

/* ---- cross-network precedence edge ----------------------------------
 *
 * The three depth families (depth_chain / depth_nav / depth_contended) each
 * declare `edges: [{from: fastdepth, to: dronet_sf}]`. On the XPU-RT side
 * that edge is a pure ORDERING constraint: workload_factory.py makes the
 * consumer instance's first ops depend on the producer instance's last ops,
 * generate_xpurt_main.py realises it as `.time_dep_entry_id` ("cross-job
 * ordering edges") waited on with a k_sem, and every network -- chained ones
 * included -- still binds its OWN baked test input(s). There is no
 * tensor handoff on that side and there must not be one here either: the two
 * ends are not even shape-compatible (MODEL_FASTDEPTH_OUTPUT_SIZE = 16384 vs
 * MODEL_DRONET_SF_INPUT_SIZE = 49152), so `s_b.input = out_a` would be a
 * 32 KB out-of-bounds read per dispatch that still produced plausible
 * numbers. What is missing is the per-instance happens-before edge.
 *
 *   MICROROS_EDGE_FROM / _TO  network indices (0=A, 1=B, 2=C), -1 = no edge
 *   MICROROS_EDGE_MODE   0 = off (default, harness behaves exactly as before)
 *                        1 = in-process counting semaphore (control arm)
 *                        2 = real micro-ROS pub/sub on the producer's
 *                            existing "/<net>/done" topic (idiomatic arm)
 *
 * In both arms the producer signals exactly once per COMPLETED instance and
 * the consumer runs exactly once per signal, so tick i pairs with tick i by
 * construction -- which is what workload_factory's equal-num_instances
 * zip(from_instances, to_instances) means. The producer's instance index
 * travels with the signal and is stamped into the trace's `instance` column
 * (net_ctx.inst) so the pairing is checkable from the trace, not asserted. */
#ifndef MICROROS_EDGE_FROM
#define MICROROS_EDGE_FROM (-1)
#endif
#ifndef MICROROS_EDGE_TO
#define MICROROS_EDGE_TO (-1)
#endif
#ifndef MICROROS_EDGE_MODE
#define MICROROS_EDGE_MODE 0
#endif
#define MICROROS_HAS_EDGE (MICROROS_EDGE_MODE != 0)

#if MICROROS_HAS_EDGE && (MICROROS_EDGE_FROM < 0 || MICROROS_EDGE_TO < 0)
#error "MICROROS_EDGE_MODE set without MICROROS_EDGE_FROM / MICROROS_EDGE_TO"
#endif
#if MICROROS_EDGE_MODE == 2 && (defined(MICROROS_NO_BROKER) || defined(MICROROS_NO_MICROROS))
#error "MICROROS_EDGE_MODE=2 (pub/sub edge) requires the in-target broker"
#endif

/* ---- run window -----------------------------------------------------
 *
 * Legacy rule (MICROROS_INSTANCE_WINDOW=0, the default): the FIRST network to
 * finish closes the window for everyone -- the one-shot net after one
 * iteration, or any periodic net that hits NET_A_MAX_ITERS. Combined with
 * rclc's timers firing first at t_init+period (not at t_init), that makes a
 * periodic network whose period exceeds the window fire ZERO times. That is
 * why depth_chain measured `dronet_sf iters=0` against a 359.972 ms period
 * and a 79.5 ms window, and why depth_contended degenerated to
 * yolov8_nano_sc alone.
 *
 * MICROROS_INSTANCE_WINDOW=1 closes the window only when EVERY network has
 * reached its own instance target, with MICROROS_WINDOW_DEADLINE_MS as a
 * backstop so a lost edge signal cannot burn the whole FPGA job timeout. */
#ifndef MICROROS_INSTANCE_WINDOW
#define MICROROS_INSTANCE_WINDOW 0
#endif
#ifndef MICROROS_WINDOW_DEADLINE_MS
#define MICROROS_WINDOW_DEADLINE_MS 120000
#endif
/* Consumer gives up if no producer signal arrives within this long. */
#ifndef MICROROS_EDGE_WAIT_MS
#define MICROROS_EDGE_WAIT_MS 30000
#endif
/* Executor spin budget for the pub/sub consumer. Kept short: with a real
 * subscription rmw_wait takes its available_contexts != 0 branch and blocks
 * inside uxr_run_session_until_data for this long, and session_memory is
 * process-global. */
#ifndef MICROROS_EDGE_SPIN_MS
#define MICROROS_EDGE_SPIN_MS 2
#endif

/* An edge under the legacy window rule would let the CONSUMER's completion
 * close the window and kill its own producer. Make the coupling a build
 * error rather than a silent mis-measurement. */
#if MICROROS_HAS_EDGE && !MICROROS_INSTANCE_WINDOW
#error "MICROROS_EDGE_MODE requires MICROROS_INSTANCE_WINDOW=1"
#endif

#if defined(MICROROS_NET_TABLE)
#define MICROROS_NET_COUNT MB_NET_COUNT
#elif defined(MICROROS_3NET)
#define MICROROS_NET_COUNT 3
#else
#define MICROROS_NET_COUNT 2
#endif

#define _DISPATCH_FNS(name_up, bs_up) MODEL_##name_up##_DISPATCH_FNS_##bs_up
#define DISPATCH_FNS(name_up, bs_up) _DISPATCH_FNS(name_up, bs_up)

/* Each generated model.c has a `static int n_` profile counter that
 * `dispatch_<model>_<idx>` increments AND uses to index into a static
 * `records_[OP_COUNT]` array.  `run_model_<name>()` resets `n_` to 0 at
 * each iteration, but our harness calls DISPATCH_FNS[i] directly so n_
 * just keeps growing across iterations — writing far past the end of
 * records_ into adjacent BSS.  Manually invoke the model's reset hook
 * (backend-suffixed by backend_rename.py at compile time of model.c)
 * at the top of each run_graph_X so writes stay bounded. */
#define _RESET_PROFILE(name_c, bs) model_##name_c##_reset_profile_##bs
#define RESET_PROFILE(name_c, bs) _RESET_PROFILE(name_c, bs)
void RESET_PROFILE(NET_A_NAME_C, NET_A_BACKEND)(void);
void RESET_PROFILE(NET_B_NAME_C, NET_B_BACKEND)(void);
#ifdef MICROROS_3NET
void RESET_PROFILE(NET_C_NAME_C, NET_C_BACKEND)(void);
#endif

#define _OP_COUNT(name_up) MODEL_##name_up##_OP_COUNT
#define OP_COUNT(name_up) _OP_COUNT(name_up)

#define _OUTPUT_SIZE(name_up) MODEL_##name_up##_OUTPUT_SIZE
#define OUTPUT_SIZE(name_up) _OUTPUT_SIZE(name_up)

#define _STATE_TYPE(name) model_##name##_state_t
#define STATE_TYPE(name) _STATE_TYPE(name)

#define _OUTPUT_ELEM_TYPE(name) model_##name##_output_t
#define OUTPUT_ELEM_TYPE(name) _OUTPUT_ELEM_TYPE(name)

#define _DISPATCH_FN_TYPE(name) model_##name##_dispatch_fn
#define DISPATCH_FN_TYPE(name) _DISPATCH_FN_TYPE(name)

/* No TEST_INPUT(name) macro here on purpose. It expanded to
 * model_<name>_test_input, which compiles for every single-input model and
 * fails only on a multi-input one -- precisely the trap that cost us the
 * FusedSensorNet micro-ROS arm. Bind through MB_BIND_TEST_INPUTS instead
 * (net_input_binders.h), which is generated from the staged model.h. */

extern const DISPATCH_FN_TYPE(NET_A_NAME_C)
    DISPATCH_FNS(NET_A_NAME_UP, NET_A_BACKEND_UP)[OP_COUNT(NET_A_NAME_UP)];
extern const DISPATCH_FN_TYPE(NET_B_NAME_C)
    DISPATCH_FNS(NET_B_NAME_UP, NET_B_BACKEND_UP)[OP_COUNT(NET_B_NAME_UP)];
#ifdef MICROROS_3NET
extern const DISPATCH_FN_TYPE(NET_C_NAME_C)
    DISPATCH_FNS(NET_C_NAME_UP, NET_C_BACKEND_UP)[OP_COUNT(NET_C_NAME_UP)];
#endif

static OUTPUT_ELEM_TYPE(NET_A_NAME_C) out_a[OUTPUT_SIZE(NET_A_NAME_UP)];
static OUTPUT_ELEM_TYPE(NET_B_NAME_C) out_b[OUTPUT_SIZE(NET_B_NAME_UP)];
#ifdef MICROROS_3NET
static OUTPUT_ELEM_TYPE(NET_C_NAME_C) out_c[OUTPUT_SIZE(NET_C_NAME_UP)];
#endif

static STATE_TYPE(NET_A_NAME_C) s_a;
static STATE_TYPE(NET_B_NAME_C) s_b;
#ifdef MICROROS_3NET
static STATE_TYPE(NET_C_NAME_C) s_c;
#endif

#define RCCHECK(rc) do { \
    rcl_ret_t _rc = (rc); \
    if (_rc != RCL_RET_OK) { \
        printk("rcl error %d at %s:%d\n", (int)_rc, __FILE__, __LINE__); \
        return; \
    } \
} while (0)

/* ----- per-node thread context ------------------------------------- */

struct net_ctx {
    int                    session_idx;
    int                    cpu;
    const char            *node_name;
    const char            *done_topic;
    const char            *kind_str;
    rcl_publisher_t        pub_done;
    std_msgs__msg__Int32   done_msg;
    void                 (*run_graph)(void);
    uint64_t               period_ms;   /* kept for logging */
    uint64_t               period_us;   /* authoritative; 0 = one-shot */
    uint64_t               wall_cycles;
    uint64_t               iter;
    /* Instance index stamped into the trace's `instance` column. For an
     * ordinary network this is just `iter`. For the CONSUMER end of a
     * cross-network edge it is the PRODUCER's instance index, carried across
     * the edge -- so the emitted trace itself proves tick-i-to-tick-i
     * pairing instead of the harness merely claiming it. */
    uint64_t               inst;
    uint64_t               target_iters;  /* this network's num_instances */
    int                    idx;           /* 0 = A, 1 = B, 2 = C */
    bool                   pub_live;      /* pub_done was actually created */
    /* OP_COUNT of this network's graph. Used ONLY by the end-of-run
     * integrity audit to turn `iter` into an expected row count, so a
     * trace that is short for ANY reason (ROS_TRACE_MAX overflow, BSS
     * clobber, a network whose rcl init failed and silently never ran)
     * is arithmetic rather than something a reader has to notice. */
    int                    op_count;
};

static struct net_ctx ctx_a, ctx_b;
#ifdef MICROROS_3NET
static struct net_ctx ctx_c;
#endif
#ifdef MICROROS_NET_TABLE
/* The table path drives THESE, not ctx_a/b/c. mb_ctx[0..2] shadow
 * ctx_a/ctx_b/ctx_c by index; the legacy contexts are left compiled (CMake
 * still emits NET_A/NET_B/NET_C for the first three networks) but unused, so
 * the <=3-network code below stays byte-for-byte what it was. */
static struct net_ctx mb_ctx[MB_NET_COUNT];
#endif

/* 1 MB per executor — micro-ROS init goes deep + dronet's im2col_buf is
 * ~295 KB and yolov8's conv scratch needs similar headroom. */
#define EXECUTOR_STACK_SIZE 1048576
#ifndef MICROROS_NET_TABLE
K_THREAD_STACK_DEFINE(stack_a, EXECUTOR_STACK_SIZE);
K_THREAD_STACK_DEFINE(stack_b, EXECUTOR_STACK_SIZE);
#ifdef MICROROS_3NET
K_THREAD_STACK_DEFINE(stack_c, EXECUTOR_STACK_SIZE);
#endif
static struct k_thread thread_a, thread_b;
#ifdef MICROROS_3NET
static struct k_thread thread_c;
#endif
#else
/* One executor thread per HART, not per network: at most as many as the
 * machine has harts. 1 MB each, same as the legacy per-network stacks. */
#define MB_MAX_HART_GROUPS CONFIG_MP_MAX_NUM_CPUS
K_THREAD_STACK_ARRAY_DEFINE(mb_stacks, MB_MAX_HART_GROUPS, EXECUTOR_STACK_SIZE);
static struct k_thread mb_threads[MB_MAX_HART_GROUPS];
#endif

#if defined(MICROROS_NET_TABLE) && (defined(MICROROS_SPIN_STATS) || defined(MICROROS_SPIN_TUNED))
/* uros_overhead (2026-12-04): executor-iteration breakdown. Core-cycle counter (rdcycle, 1 GHz core) around every
 * part of the hart-group spin loop; accumulated in memory, printed by main() after every group has joined, so
 * nothing is printed inside any timed window. Cost: a few rdcycle reads per iteration (ns). */
#define MB_SPIN_STATS 1
static inline uint64_t mb_rdcycle(void)
{
	uint64_t c;
	__asm__ volatile("rdcycle %0" : "=r"(c));
	return c;
}
struct mb_spin_stats {
	uint64_t iters, cyc_loop, cyc_spin, cyc_sleep, cyc_other, spin_max, sleep_max;
	uint64_t mtime_loop_us;        /* same loop in k_cycle (mtime, 1 MHz) for the core-clock cross-check */
	uint64_t cb_fired;             /* callbacks that ran a graph, inside spin_some */
	/* post-run micro-benchmarks (after EVERY group finished; untimed for the workload) */
	uint64_t bench_n, bench_spin_cyc, bench_spin_min, bench_clk_cyc, bench_clk_n;
};
static struct mb_spin_stats mb_sstats[MB_MAX_HART_GROUPS];
static uint64_t mb_cb_cyc[MB_NET_COUNT];      /* cycles in the graph+publish part of timer callbacks */
static uint64_t mb_cb_n[MB_NET_COUNT];
static atomic_t mb_groups_finished = ATOMIC_INIT(0);
#endif

/* ----- trace storage ------------------------------------------------- */

#ifndef ROS_TRACE_MAX
#define ROS_TRACE_MAX 1024
#endif

#define ROS_TRACE_MAGIC 0xDEADBEEFCAFEBABEULL
struct ros_trace_slot {
    uint64_t    magic;          /* set to ROS_TRACE_MAGIC by trace_record */
    const char *net;
    int         instance;
    int         dispatch_id;
    int         hart;
    const char *kind;
    uint64_t    start_cycles;
    uint64_t    end_cycles;
};

/* In the 3-network build, ~13 KB at the start of ros_trace[] gets
 * clobbered by writes that pattern-match mlp_control's `records_[]`
 * profile table (dispatch_id + name + op + shape + cycles per entry).
 * Source confirmed via ROS_TRACE_MAGIC sentinel — 231/1524 slots lose
 * their magic.  nm shows mlp's records_ at a different BSS address
 * (0x80950ea0) than ros_trace (0x80951db8) so it's not a direct
 * overlap; the mechanism is some indirection we haven't pinned down.
 * Adding BSS guards/absorbers didn't help (linker placed them
 * elsewhere); heap allocation just exposed the same overflow hitting
 * other critical data instead.  For now: rely on the magic + pointer
 * sanity checks in emit_trace_block() to skip corrupted slots, and
 * use the 2-net configuration where the issue does not manifest
 * (mlp_control absent) as the canonical concurrent-execution proof. */
static struct ros_trace_slot ros_trace[ROS_TRACE_MAX];
static atomic_t              ros_trace_count = ATOMIC_INIT(0);
static uint64_t              global_t0       = 0;
#if defined(MICROROS_COMPACT_TRACE)
#define CMPG_STR_(x) #x
#define CMPG_STR(x) CMPG_STR_(x)
#ifdef MICROROS_COMPACT_APER
static const char cmp_aper_g[] = ":" CMPG_STR(MICROROS_COMPACT_APER) ":";
#else
static const char cmp_aper_g[] = "::";
#endif
#endif

static atomic_t net_b_done = ATOMIC_INIT(0);
static atomic_t net_b_ready = ATOMIC_INIT(0);
#ifdef MICROROS_3NET
static atomic_t net_a_ready = ATOMIC_INIT(0);
#endif

/* One bit per network, set when that network reaches its instance target.
 * Under MICROROS_INSTANCE_WINDOW the run window is the UNION of all of them.
 * With the flag off, net_mark_finished() below degenerates to the historical
 * atomic_set(&net_b_done, 1) and nothing observable changes. */
static atomic_t nets_done_mask = ATOMIC_INIT(0);
#define MICROROS_ALL_NETS_MASK ((1 << MICROROS_NET_COUNT) - 1)

/* Edge instrumentation. Emitted as MODELBLASTER_EDGE_AUDIT at the end of the
 * run so a dropped signal is visible in the uartlog rather than showing up as
 * a quietly short trace. */
static atomic_t edge_signals = ATOMIC_INIT(0);  /* producer completions signalled */
static atomic_t edge_runs    = ATOMIC_INIT(0);  /* consumer dispatches driven     */
static atomic_t edge_lost    = ATOMIC_INIT(0);  /* waits that timed out           */

/* ---- run-integrity counters ----------------------------------------
 *
 * Every way this harness can lose dispatch records used to be silent:
 *
 *   1. ROS_TRACE_MAX overflow. trace_record() atomic_inc's the counter
 *      unconditionally and only then checks `idx < ROS_TRACE_MAX`, so the
 *      write is dropped with nothing recorded; emit_trace_block() then
 *      CLAMPED the count (`if (n > ROS_TRACE_MAX) n = ROS_TRACE_MAX`) before
 *      printing the TRACE_MAGIC_AUDIT line. An overflowing run therefore
 *      printed "0/4096 slots missing ROS_TRACE_MAGIC" -- indistinguishable
 *      from a perfect run that happened to produce exactly 4096 rows.
 *   2. An rcl/rclc init failure. node_thread_fn() printk'd one line and
 *      `return`ed; main() joined the thread, emitted the trace, and the run
 *      still reached "*** PASSED ***" with that whole network missing.
 *   3. The BSS clobber (see ros_trace[] below) -- already audited by
 *      ROS_TRACE_MAGIC, which is the model the other two now follow.
 *
 * net_init_failures counts (2); the capacity arithmetic in
 * emit_integrity_audit() covers (1) and cross-checks (3) against each
 * network's own iter x op_count. No counter is touched on the dispatch
 * path, so a non-overflowing run measures exactly as it did before. */
static atomic_t net_init_failures = ATOMIC_INIT(0);

#define NET_INIT_FAIL(ctx, stage) do {                                        \
	printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s stage=%s -- this "    \
	       "network contributes ZERO dispatches; run is INVALID !!!\n",    \
	       (ctx)->node_name, (stage));                                     \
	atomic_inc(&net_init_failures);                                        \
} while (0)

static const char *s_edge_topic;                /* producer's /<net>/done   */
#if MICROROS_EDGE_MODE == 1
/* Counting semaphore rendezvous: one give per completed producer instance,
 * one take per consumer dispatch. The producer index rides in the ring so
 * the consumer can stamp it into the trace. */
#define EDGE_RING_LEN 64
static struct k_sem edge_sem;
static uint32_t     edge_inst_ring[EDGE_RING_LEN];
static atomic_t     edge_give_idx = ATOMIC_INIT(0);
static atomic_t     edge_take_idx = ATOMIC_INIT(0);

static void edge_signal(uint64_t producer_inst)
{
    int g = atomic_inc(&edge_give_idx);
    edge_inst_ring[g % EDGE_RING_LEN] = (uint32_t)producer_inst;
    atomic_inc(&edge_signals);
    k_sem_give(&edge_sem);
}

static bool edge_wait(uint64_t *producer_inst, k_timeout_t to)
{
    if (k_sem_take(&edge_sem, to) != 0) {
        return false;
    }
    int t = atomic_inc(&edge_take_idx);
    *producer_inst = (uint64_t)edge_inst_ring[t % EDGE_RING_LEN];
    return true;
}
#endif /* MICROROS_EDGE_MODE == 1 */

static inline bool window_closed(void)
{
    return atomic_get(&net_b_done) != 0;
}

/* Mark this network finished. Under MICROROS_INSTANCE_WINDOW the global
 * window closes only once EVERY network has reached its own target, so a
 * 359.972 ms period is no longer force-exited by a 2.384 ms peer or by a
 * 59.8 ms one-shot. */
static void net_mark_finished(struct net_ctx *ctx)
{
#if MICROROS_INSTANCE_WINDOW
    atomic_or(&nets_done_mask, (atomic_val_t)(1 << ctx->idx));
    if ((atomic_get(&nets_done_mask) & MICROROS_ALL_NETS_MASK)
        == MICROROS_ALL_NETS_MASK) {
        atomic_set(&net_b_done, 1);
    }
#else
    ARG_UNUSED(ctx);
    atomic_set(&net_b_done, 1);
#endif
}

/* Per-dispatch progress marker for post-mortem inspection in the fatal
 * handler. Updated AT THE TOP of each model dispatch (before the call
 * into the dispatch table) and AGAIN AFTER the dispatch returns. The
 * handler dumps this so we can identify the faulting dispatch by id
 * without printk on the hot path (which contends with the broker). */
static volatile int   last_dispatch_id_a = -1;
static volatile int   last_dispatch_id_a_post = -1;
static volatile int   last_dispatch_id_b = -1;
static volatile int   last_dispatch_id_b_post = -1;
static volatile void *last_dispatch_input_b  = NULL;
static volatile void *last_dispatch_output_b = NULL;
static volatile void *last_dispatch_pool_b   = NULL;

/* MICROROS_DISPATCH_GUARD — do not let a THREAD SWITCH happen inside a
 * vector kernel.
 *
 * On the Saturn RVV configs in this tree a trap taken while a vector kernel
 * is executing can return with EXACTLY ONE scalar register corrupted --
 * deterministic, bit-reproducible, and invisible on spike. The trigger is
 * vector instructions being issued into Saturn's decoupled vector unit from
 * the trap/context-switch path (z_riscv_vstate_save_thread /
 * z_riscv_vstate_restore_thread in arch/riscv/core/v.c) while the
 * interrupted thread's own vector memop is still in flight. Root-caused and
 * hardware-proven in experiments/kernel_opt_log.jsonl, entries
 * convfix-002-deterministic .. convfix-008-harness-irq-guard: stubbing
 * z_riscv_vstate_save alone makes the fault vanish (fq job 287), and the
 * same ELF that faults deterministically runs clean with MIE masked
 * (fq jobs 283/285).
 *
 * Every other harness in the tree already carries this guard --
 * modelblaster/harness/src/main.c via MODELBLASTER_MASK_IRQ_DURING_RUN, and
 * the generated scheduled harness via XPURT_DISPATCH_IRQ_GUARD in
 * modelblaster/pipeline/generate_xpurt_main.py. harness_microros is the one
 * that never got it, because until CONFIG_TIMESLICING was turned on
 * (2026-09-04, see experiments/microros/SERIALIZATION_ROOT_CAUSE.md) the
 * dronet executor monopolised hart 2 and was never once preempted, so the
 * hazard could not fire here. The starvation fix exposed it: dronet faulted
 * on `vsse8.v v2,(a7),a0` (eager V, mcause=7) and on `vle8.v v1,(t3)`
 * (decoupled-lazy V, mcause=5) with a base register the kernel's own
 * arithmetic provably cannot compute.
 *
 * k_sched_lock(), NOT irq_lock(). Under CONFIG_SMP -- which every build here
 * sets -- irq_lock() is redefined to z_smp_global_lock(), Zephyr's
 * system-wide big kernel lock, so holding it across a kernel call makes the
 * harts mutually exclusive. That is what produced the ~400 ms hart-1 stall
 * during yolov8 that the raw `csrrc mie` MSIE masks below were bolted on to
 * work around, and (measured on FPGA job 375) it serialises two harts that
 * should run concurrently. k_sched_lock() suppresses exactly the thread
 * switch and nothing else: ISRs still run, the system tick keeps advancing,
 * and kernel/sched.c holds _sched_spinlock only long enough to bump a
 * per-thread counter, so the other harts stay independent.
 *
 * Held across ONE dispatch call only. Every k_sem wait, scheduler decision,
 * trace_record and rclc callback happens outside it, so this cannot starve
 * the co-resident executor: with CONFIG_TIMESLICING on, mlp_control still
 * preempts dronet between dispatches.
 *
 * MICROROS_DISPATCH_GUARD=0 disables it (reproduces the fault). */
/* MICROROS_DISPATCH_GUARD_IRQ escalates the guard from "no thread switch"
 * to "no trap at all on this hart", using arch_irq_lock() -- NOT irq_lock(),
 * which include/zephyr/irq.h:259 redefines to z_smp_global_lock() under
 * CONFIG_SMP. arch_irq_lock() is a plain per-hart mstatus.MIE clear
 * (include/zephyr/arch/riscv/arch.h:257), so it costs the other harts
 * nothing.
 *
 * Needed because convfix-007 in experiments/kernel_opt_log.jsonl showed the
 * hazard is not only the context-switch path: with the ISR-entry V save
 * removed and NO thread switches at all (single-threaded, cpu-pinned
 * harness), a bare timer tick mid-kernel still returned with one scalar
 * register wrong (shape 198, `vsse16.v v4,(a3),a6` with stride a6=0x5401
 * where the correct value is 40). Masking MIE is the only measure that
 * removed the crash class outright (convfix-008, fq jobs 283/285/297).
 *
 * Cost vs the sched-lock-only guard is one delayed tick per dispatch, not
 * extra starvation: both guards already keep the co-resident executor out
 * for exactly one dispatch call. */
#if !defined(MICROROS_DISPATCH_GUARD)
#define MICROROS_DISPATCH_GUARD 1
#endif
#if !defined(MICROROS_DISPATCH_GUARD_IRQ)
#define MICROROS_DISPATCH_GUARD_IRQ 1
#endif
#if MICROROS_DISPATCH_GUARD && MICROROS_DISPATCH_GUARD_IRQ
#define MB_DISPATCH_GUARD_ENTER() \
	unsigned int mb_guard_key_ = arch_irq_lock(); k_sched_lock()
#define MB_DISPATCH_GUARD_EXIT()  \
	k_sched_unlock(); arch_irq_unlock(mb_guard_key_)
#elif MICROROS_DISPATCH_GUARD
#define MB_DISPATCH_GUARD_ENTER() k_sched_lock()
#define MB_DISPATCH_GUARD_EXIT()  k_sched_unlock()
#else
#define MB_DISPATCH_GUARD_ENTER() do { } while (0)
#define MB_DISPATCH_GUARD_EXIT()  do { } while (0)
#endif

#ifdef MICROROS_WARM
/* Q608 warm pre-pass (MICROROS_WARM=1): set while the hart threads run their untimed frame; nothing is traced then. */
static volatile int mb_warm_phase = 1;
#endif
static inline void trace_record(const char *net, int inst, int did, int hart,
                                const char *kind, uint64_t s, uint64_t e) {
#ifdef MICROROS_WARM
    if (mb_warm_phase) return;
#endif
    int idx = atomic_inc(&ros_trace_count);
    if (idx < ROS_TRACE_MAX) {
        ros_trace[idx].magic         = ROS_TRACE_MAGIC;
        ros_trace[idx].net           = net;
        ros_trace[idx].instance      = inst;
        ros_trace[idx].dispatch_id   = did;
        ros_trace[idx].hart          = hart;
        ros_trace[idx].kind          = kind;
        ros_trace[idx].start_cycles  = s;
        ros_trace[idx].end_cycles    = e;
    }
}

static void run_graph_a(void) {
    int iter = (int)ctx_a.inst;
    RESET_PROFILE(NET_A_NAME_C, NET_A_BACKEND)();
    uint64_t t_run = (uint64_t)k_cycle_get_64();
    /* irq_lock is only needed when another thread (e.g. mlp_control)
     * shares this hart and can preempt mid-dispatch — the V/FPU context
     * save/restore is broken on Saturn and corrupts state. When yolov8
     * is alone on hart 0 (Config B: mlp on hart 1), the lock is
     * unnecessary AND it appears to block the other hart's executor
     * (see plots/microros_3net_configB_*.png — hart 1 idle while
     * yolov8 runs). MICROROS_NO_LOCK_A=1 disables it for cross-config
     * comparison. */
    /* net A is LEFT EXACTLY AS IT WAS. yolov8_nano is alone on hart 0 --
     * nothing else is pinned there -- so it is never preempted and the
     * mid-vector-kernel hazard the MB_DISPATCH_GUARD exists for cannot
     * fire on this net. Swapping this whole-loop irq_lock() for the
     * per-dispatch guard was tried (cfg3xJ, fq job 831) and the run
     * stopped completing session bring-up: only 2 of 3 broker sessions
     * came up. The fault itself was gone -- 600 s with no mcause at all,
     * against a fault within ~16 s for the identical binary without the
     * guard (cfg3xH, fq job 828) -- so the guard works; it is this net-A
     * change that is not free. Do not "clean this up" without a run. */
#ifndef MICROROS_NO_LOCK_A
    unsigned int irq_key = irq_lock();
#endif
    for (size_t i = 0; i < OP_COUNT(NET_A_NAME_UP); i++) {
        last_dispatch_id_a = (int)i;
        uint64_t s = (uint64_t)k_cycle_get_64() - global_t0;
        DISPATCH_FNS(NET_A_NAME_UP, NET_A_BACKEND_UP)[i](&s_a);
        uint64_t e = (uint64_t)k_cycle_get_64() - global_t0;
        last_dispatch_id_a_post = (int)i;
        trace_record(NET_A_NAME, iter, (int)i, NET_A_HART, ctx_a.kind_str, s, e);
    }
#ifndef MICROROS_NO_LOCK_A
    irq_unlock(irq_key);
#endif
    ctx_a.wall_cycles = (uint64_t)k_cycle_get_64() - t_run;
}

#ifdef MICROROS_3NET
static void run_graph_c(void) {
    int iter = (int)ctx_c.inst;
    RESET_PROFILE(NET_C_NAME_C, NET_C_BACKEND)();
    uint64_t t_run = (uint64_t)k_cycle_get_64();
    /* Match run_graph_b: mask only MSIE (M-mode IPI). Leaving MTIE
     * (system tick) enabled keeps Zephyr's SMP timer subsystem alive on
     * hart 1 while the dispatch loop runs — the full irq_lock() this
     * function used to call shut off the tick for ~200 µs per fire and
     * collided with hart 0's own irq_lock during yolov8, producing the
     * ~400 ms hart-1 stall seen in FUSE_BC 3-net traces. */
    unsigned long mask_bits = (1UL << 3); /* MSIE */
    unsigned long saved_mie;
    __asm__ volatile("csrrc %0, mie, %1"
                     : "=r"(saved_mie)
                     : "r"(mask_bits)
                     : "memory");
    for (size_t i = 0; i < OP_COUNT(NET_C_NAME_UP); i++) {
        uint64_t s = (uint64_t)k_cycle_get_64() - global_t0;
        MB_DISPATCH_GUARD_ENTER();
        DISPATCH_FNS(NET_C_NAME_UP, NET_C_BACKEND_UP)[i](&s_c);
        MB_DISPATCH_GUARD_EXIT();
        uint64_t e = (uint64_t)k_cycle_get_64() - global_t0;
        trace_record(NET_C_NAME, iter, (int)i, NET_C_HART, ctx_c.kind_str, s, e);
    }
    if (saved_mie & mask_bits) {
        __asm__ volatile("csrs mie, %0" :: "r"(saved_mie & mask_bits)
                         : "memory");
    }
    ctx_c.wall_cycles = (uint64_t)k_cycle_get_64() - t_run;
}
#endif

static void run_graph_b(void) {
    int iter = (int)ctx_b.inst;
    RESET_PROFILE(NET_B_NAME_C, NET_B_BACKEND)();
    uint64_t t_run = (uint64_t)k_cycle_get_64();
    /* Debug: bisect which interrupt source on hart 1 is corrupting
     * V/scalar state mid-V-kernel. We already proved it's
     * interrupt-driven, not scheduler-driven (k_sched_lock didn't
     * suppress it; irq_lock did). Now mask only specific mie bits to
     * find the offending source.
     *
     *   MIE_MSIE = 1<<3  (M-mode software interrupt = IPI)
     *   MIE_MTIE = 1<<7  (M-mode timer interrupt = system tick)
     *   MIE_MEIE = 1<<11 (M-mode external interrupt)
     *
     * Pick exactly one MICROROS_MASK_* knob at build time:
     *   MASK_ALL    — same as old irq_lock (sanity baseline)
     *   MASK_TIMER  — mask only MTIE; if fault suppressed, system tick
     *                 ISR is the culprit
     *   MASK_IPI    — mask only MSIE; if fault suppressed, IPI handler
     *                 is the culprit
     *   MASK_EXT    — mask only MEIE
     * Default (no define): MASK_TIMER. Try IPI next if timer doesn't
     * suppress. */
#if defined(MICROROS_MASK_ALL)
    unsigned int irq_key = irq_lock();
#else
    /* Build the bitmask additively so multiple knobs can be combined,
     * e.g. -DMICROROS_MASK_TIMER=1 -DMICROROS_MASK_IPI=1 to mask both
     * timer (MTIE) and software/IPI (MSIE). MASK_TIMER is the default
     * if no knob is set so we never accidentally degrade to "no
     * masking at all" silently. */
    unsigned long mask_bits = 0;
#  if defined(MICROROS_MASK_TIMER)
    mask_bits |= (1UL << 7);   /* MTIE */
#  endif
#  if defined(MICROROS_MASK_IPI)
    mask_bits |= (1UL << 3);   /* MSIE */
#  endif
#  if defined(MICROROS_MASK_EXT)
    mask_bits |= (1UL << 11);  /* MEIE */
#  endif
#  if !defined(MICROROS_MASK_TIMER) && !defined(MICROROS_MASK_IPI) && !defined(MICROROS_MASK_EXT)
    /* Default: MSIE (M-mode software interrupt = IPI) — bisected as
     * the minimum sufficient mask to suppress the yolov8 vtype-desync
     * fault on hart 1.  See modelblaster/notes/zephyr_rvv_fix_summary.md
     * "ISR bisection (2026-05-08, fifth pass)".  MASK_TIMER alone and
     * MASK_EXT alone both fail to suppress; only MSIE-or-broader masks
     * produce a clean PASSED run with the irq_lock baseline's
     * wall_cycles. */
    mask_bits |= (1UL << 3);   /* default: MSIE */
#  endif
    unsigned long saved_mie;
    __asm__ volatile("csrrc %0, mie, %1"
                     : "=r"(saved_mie)
                     : "r"(mask_bits)
                     : "memory");
#endif
    for (size_t i = 0; i < OP_COUNT(NET_B_NAME_UP); i++) {
        /* Snapshot the state struct fields right before invoking the
         * dispatch. The fatal handler dumps these so we can spot
         * input/output/pool corruption between dispatches. */
        last_dispatch_id_b      = (int)i;
        last_dispatch_input_b   = (void *)MB_STATE_INPUT0(NET_B_NAME_UP, s_b);
        last_dispatch_output_b  = (void *)s_b.output;
        last_dispatch_pool_b    = (void *)s_b.pool;
        uint64_t s = (uint64_t)k_cycle_get_64() - global_t0;
        MB_DISPATCH_GUARD_ENTER();
        DISPATCH_FNS(NET_B_NAME_UP, NET_B_BACKEND_UP)[i](&s_b);
        MB_DISPATCH_GUARD_EXIT();
        uint64_t e = (uint64_t)k_cycle_get_64() - global_t0;
        last_dispatch_id_b_post = (int)i;
        trace_record(NET_B_NAME, iter, (int)i, NET_B_HART, ctx_b.kind_str, s, e);
    }
#if defined(MICROROS_MASK_ALL)
    irq_unlock(irq_key);
#else
    /* Restore only bits we cleared (handles case where mie already had
     * them clear before we entered). */
    if (saved_mie & mask_bits) {
        __asm__ volatile("csrs mie, %0" :: "r"(saved_mie & mask_bits)
                         : "memory");
    }
#endif
    ctx_b.wall_cycles = (uint64_t)k_cycle_get_64() - t_run;
}

/* Skip the rcl_publish() call when either NO_BROKER (no broker → publish
 * has no peer) or NO_PUBLISH (broker still up, but we want to test the
 * pure executor-spin / kernel-dispatch path with zero RMW write
 * activity) is set. */
#if defined(MICROROS_NO_BROKER) || defined(MICROROS_NO_PUBLISH)
#  define MICROROS_SKIP_PUBLISH 1
#endif

/* Publish on "/<net>/done" if this context actually has a publisher.
 *
 * The gate used to be the file-scope MICROROS_SKIP_PUBLISH #ifdef, which is
 * set by MICROROS_NO_PUBLISH=1 -- the default of every campaign build in
 * experiments/microros/build_microros.sh. That compiled the publisher out of
 * every measured ELF, so the "/<net>/done" scaffolding this file already had
 * was dead code. It is a per-CONTEXT runtime flag now, so the PRODUCER end of
 * a pub/sub edge keeps its publisher under NO_PUBLISH while every other
 * network stays exactly as silent as before (see node_thread_fn). */
static void net_publish_done(struct net_ctx *ctx)
{
    if (!ctx->pub_live) {
        return;
    }
#if MICROROS_EDGE_MODE == 2
    if (ctx->idx == MICROROS_EDGE_FROM) {
        /* The edge payload is the producer's INSTANCE INDEX. That is what
         * lets the consumer stamp the paired index into its own trace rows,
         * making tick-i-to-tick-i checkable from the CSV. wall_cycles is
         * still reported by the MODELBLASTER_WALL_CYCLES markers and by the
         * trace's own start/end columns, so nothing is lost. */
        ctx->done_msg.data = (int32_t)ctx->inst;
    }
#endif
    (void)rcl_publish(&ctx->pub_done, &ctx->done_msg, NULL);
}

/* Producer side of the cross-network edge: called after the graph has
 * COMPLETED instance ctx->inst. */
static void net_edge_produced(struct net_ctx *ctx)
{
#if MICROROS_HAS_EDGE
    if (ctx->idx != MICROROS_EDGE_FROM) {
        return;
    }
#if MICROROS_EDGE_MODE == 1
    edge_signal(ctx->inst);
#else
    atomic_inc(&edge_signals);   /* the publish itself carried the signal */
#endif
#else
    ARG_UNUSED(ctx);
#endif
}

static void timer_cb_a(rcl_timer_t *t, int64_t last_call_time) {
    ARG_UNUSED(t); ARG_UNUSED(last_call_time);
    ctx_a.inst = ctx_a.iter;
    if (ctx_a.run_graph) ctx_a.run_graph();
    ctx_a.done_msg.data = (int32_t)(ctx_a.wall_cycles / 1000);
    net_publish_done(&ctx_a);
    ctx_a.iter++;
    net_edge_produced(&ctx_a);
}
static void timer_cb_b(rcl_timer_t *t, int64_t last_call_time) {
    ARG_UNUSED(t); ARG_UNUSED(last_call_time);
    ctx_b.inst = ctx_b.iter;
    if (ctx_b.run_graph) ctx_b.run_graph();
    ctx_b.done_msg.data = (int32_t)(ctx_b.wall_cycles / 1000);
    net_publish_done(&ctx_b);
    ctx_b.iter++;
    net_edge_produced(&ctx_b);
}
#ifdef MICROROS_3NET
static void timer_cb_c(rcl_timer_t *t, int64_t last_call_time) {
    ARG_UNUSED(t); ARG_UNUSED(last_call_time);
    ctx_c.inst = ctx_c.iter;
    if (ctx_c.run_graph) ctx_c.run_graph();
    ctx_c.done_msg.data = (int32_t)(ctx_c.wall_cycles / 1000);
    net_publish_done(&ctx_c);
    ctx_c.iter++;
    net_edge_produced(&ctx_c);
}

#ifdef MICROROS_2EXEC_FUSE_BC
/* Fused callback: one rcl_timer fires, then we run dronet + 2× mlp
 * (1:2 ratio approximating the natural period ratio). Tests whether
 * the multi-timer setup itself is what triggers the hart-1 stall. */
static void timer_cb_bc_fused(rcl_timer_t *t, int64_t last_call_time) {
    ARG_UNUSED(t); ARG_UNUSED(last_call_time);
    ctx_b.inst = ctx_b.iter;
    if (ctx_b.run_graph) ctx_b.run_graph();
    ctx_b.iter++;
#ifndef MICROROS_FUSE_BC_NO_C
    ctx_c.inst = ctx_c.iter;
    if (ctx_c.run_graph) ctx_c.run_graph();
    ctx_c.iter++;
    ctx_c.inst = ctx_c.iter;
    if (ctx_c.run_graph) ctx_c.run_graph();
    ctx_c.iter++;
#endif
}
#endif
#endif

#ifdef MICROROS_NET_TABLE
/* ---- generic per-network dispatch body -------------------------------
 *
 * One discipline for every network in the table: mask only mie.MSIE (M-mode
 * IPI) around the graph, and take the per-dispatch MB_DISPATCH_GUARD around
 * each kernel call. That is EXACTLY what run_graph_c does -- the variant
 * validated for a network that shares a hart with another executor (fq job
 * 847) -- and it is the right default here because under the table path any
 * network may be co-resident.
 *
 * It is deliberately NOT run_graph_a's whole-loop irq_lock(): that variant
 * exists only because net A is alone on its hart and is documented not to be
 * free to change ("Do not 'clean this up' without a run", run_graph_a). A
 * network that is alone on its hart under the table path therefore runs with
 * a slightly weaker interrupt mask than legacy net A would. Stated here
 * because it is a real, if small, semantic difference between the two paths,
 * and it is why the <=3 path was left in place rather than retired. */
#define MB_NET_RUN_GRAPH(i, name_str, NAME_UP, BS_UP, name_c, bs)              \
	static void mb_run_graph_##i(void)                                     \
	{                                                                      \
		int iter = (int)mb_ctx[i].inst;                                \
		model_##name_c##_reset_profile_##bs();                         \
		uint64_t t_run = (uint64_t)k_cycle_get_64();                   \
		unsigned long mask_bits = (1UL << 3); /* MSIE */               \
		unsigned long saved_mie;                                       \
		__asm__ volatile("csrrc %0, mie, %1"                           \
				 : "=r"(saved_mie) : "r"(mask_bits) : "memory"); \
		for (size_t _k = 0; _k < MODEL_##NAME_UP##_OP_COUNT; _k++) {   \
			uint64_t _s = (uint64_t)k_cycle_get_64() - global_t0;   \
			MB_DISPATCH_GUARD_ENTER();                             \
			MODEL_##NAME_UP##_DISPATCH_FNS_##BS_UP[_k](&mb_s_##i);  \
			MB_DISPATCH_GUARD_EXIT();                              \
			uint64_t _e = (uint64_t)k_cycle_get_64() - global_t0;   \
			trace_record(name_str, iter, (int)_k, mb_ctx[i].cpu,    \
				     mb_ctx[i].kind_str, _s, _e);              \
		}                                                              \
		if (saved_mie & mask_bits) {                                   \
			__asm__ volatile("csrs mie, %0"                        \
					 :: "r"(saved_mie & mask_bits) : "memory"); \
		}                                                              \
		mb_ctx[i].wall_cycles = (uint64_t)k_cycle_get_64() - t_run;     \
	}

/* uros_overhead (2026-12-04) MICROROS_NET_EDGE (opt-in): the NET_TABLE path never implemented the pub/sub edge (only the
 * legacy node_thread_fn path did): every presented NET_TABLE build with an edge ran the consumer on its own timer at the
 * common start (EDGE_AUDIT signals=0 runs=0). With MICROROS_NET_EDGE the producer group creates the "/<from>/done"
 * publisher and publishes its instance index after every completed instance, and the consumer group subscribes to it
 * instead of arming a timer: the consumer runs once per producer instance, from the executor's subscription callback. */
#if defined(MICROROS_NET_EDGE)
#if !defined(MICROROS_NET_TABLE) || MICROROS_EDGE_MODE != 2
#error "MICROROS_NET_EDGE needs the NET_TABLE path and MICROROS_EDGE_MODE=2"
#endif
#if defined(MICROROS_NET_EDGES)
/* hw-suite FireSim P3 (2026-12-04, opt-in MICROROS_NET_EDGES = number of edges, with MICROROS_NET_EDGE_FROM_LIST /
 * _TO_LIST brace lists of network indices; CMake MODEL_EDGES): several pub/sub precedence edges on the NET_TABLE path,
 * each exactly as the single MICROROS_NET_EDGE edge (one "/<from>/done" publisher per producer, one subscription per
 * consumer, the consumer runs once per received producer instance). Unset = the single-edge code below, unchanged. */
static const int mb_edges_from[MICROROS_NET_EDGES] = { MICROROS_NET_EDGE_FROM_LIST };
static const int mb_edges_to[MICROROS_NET_EDGES]   = { MICROROS_NET_EDGE_TO_LIST };
static inline bool mb_is_edge_producer(int idx)
{
	for (int k = 0; k < MICROROS_NET_EDGES; k++) { if (mb_edges_from[k] == idx) { return true; } }
	return false;
}
static inline int mb_edge_of_consumer(int idx)
{
	for (int k = 0; k < MICROROS_NET_EDGES; k++) { if (mb_edges_to[k] == idx) { return k; } }
	return -1;
}
#define MB_EDGE_PRODUCED(c) do { if (mb_is_edge_producer((c)->idx)) { atomic_inc(&edge_signals); } } while (0)
#define MB_EDGE_IS_CONSUMER(idx) (mb_edge_of_consumer(idx) >= 0)
#else
#define MB_EDGE_IS_CONSUMER(idx) ((idx) == MICROROS_EDGE_TO)
#define MB_EDGE_PRODUCED(c) do { if ((c)->idx == MICROROS_EDGE_FROM) { atomic_inc(&edge_signals); } } while (0)
#endif
#ifndef MB_EDGE_POLL_NS
#define MB_EDGE_POLL_NS 100000   /* tuned loop: subscription poll period while the consumer waits (100 us) */
#endif
#else
#define MB_EDGE_PRODUCED(c) do { } while (0)
#endif

#ifdef MB_SPIN_STATS
#define MB_CB_T0() uint64_t _cb0 = mb_rdcycle()
#define MB_CB_T1(i) do { mb_cb_cyc[i] += mb_rdcycle() - _cb0; mb_cb_n[i]++; } while (0)
#else
#define MB_CB_T0() do { } while (0)
#define MB_CB_T1(i) do { } while (0)
#endif

/* The target_iters guard is what makes a ONE-SHOT network safe to drive from
 * a shared executor. A one-shot timer is armed with a 1 ns period (same as the
 * legacy path) so it fires as soon as the executor spins; without this guard
 * it would keep re-firing and a one-shot net would run many times. */
#define MB_NET_TIMER_CB(i)                                                     \
	static void mb_timer_cb_##i(rcl_timer_t *t, int64_t last_call_time)    \
	{                                                                      \
		ARG_UNUSED(t); ARG_UNUSED(last_call_time);                     \
		struct net_ctx *c = &mb_ctx[i];                                \
		if (c->iter >= c->target_iters) {                              \
			return;                                                \
		}                                                              \
		MB_CB_T0();                                                    \
		c->inst = c->iter;                                             \
		mb_run_graph_##i();                                            \
		c->done_msg.data = (int32_t)(c->wall_cycles / 1000);           \
		net_publish_done(c);                                           \
		MB_EDGE_PRODUCED(c);                                           \
		c->iter++;                                                     \
		MB_CB_T1(i);                                                   \
	}

#define MB_NET_INIT(i, name_str, name_c, NAME_UP, bs, hart, per_us, insts)     \
	do {                                                                   \
		MB_BIND_TEST_INPUTS(NAME_UP, mb_s_##i);                        \
		mb_s_##i.output = mb_out_##i;                                  \
		mb_s_##i.pool   = NULL;                                        \
		mb_ctx[i].idx          = (i);                                  \
		mb_ctx[i].session_idx  = -1; /* assigned per hart group */      \
		mb_ctx[i].node_name    = name_str;                             \
		mb_ctx[i].done_topic   = "/" name_str "/done";                 \
		mb_ctx[i].kind_str     = #bs;                                  \
		mb_ctx[i].cpu          = (hart);                               \
		mb_ctx[i].period_us    = (uint64_t)(per_us);                   \
		mb_ctx[i].period_ms    = (uint64_t)(per_us) / 1000ULL;         \
		mb_ctx[i].op_count     = (int)MODEL_##NAME_UP##_OP_COUNT;      \
		/* vsros_sweep: every declared instance runs, aperiodic (one-  \
		 * shot) networks included: num_instances back to back. */    \
		mb_ctx[i].target_iters = ((insts) > 0) ? (uint64_t)(insts)     \
						       : 1ULL;                 \
		mb_ctx[i].run_graph    = mb_run_graph_##i;                     \
	} while (0)

#include "net_table_bodies.h"

/* ---- how many rcl timers a build may create --------------------------
 *
 * MEASURED ROOT CAUSE (spike, tag s6diag): with one rcl_timer per network, a
 * 6-network build brings up all three sessions and all three nodes, arms four
 * timers, and then the FIFTH and SIXTH rclc_timer_init_default2() calls fail.
 * The harness ignored that return value, so the hart-3 executor spun on two
 * zero-initialised timers for the whole run:
 *
 *   [mb_hart3] spin_some rc=800            <- RCL_RET_TIMER_INVALID
 *   [mb_hart3]   timer dronet_sd ready=0 until_next_ns=0
 *   [dronet_sd] done -- total iters=0
 *
 * against the working groups' rc=0 / until_next_ns=1.
 *
 * Why 4: rcl_timer_init2() creates one rcl GUARD CONDITION per timer
 * (micro_ros_src/src/rcl/rcl/src/rcl/timer.c:174-176), and rmw-microxrcedds
 * serves guard conditions from a STATIC pool
 * (rmw_guard_condition.c:27 -> get_memory(&guard_condition_memory), which
 * returns NULL when full) sized by
 *   RMW_UXRCE_MAX_GUARD_CONDITION = 4
 * in the generated
 *   third-party/micro_ros_zephyr_module/modules/libmicroros/include/
 *     rmw_microxrcedds_c/config.h:62
 * whose default comes from rmw_microxrcedds_c/CMakeLists.txt:57. There is NO
 * Kconfig or colcon.meta plumbing for it (libmicroros.mk:35-41 propagates
 * NODES/PUBLISHERS/SUBSCRIBERS/CLIENTS/SERVERS/HISTORY and nothing else), so
 * raising it means editing colcon.meta and rebuilding libmicroros -- shared
 * state that every other harness in this tree links against.
 *
 * RMW_UXRCE_MAX_WAIT_SETS is also 4 (config.h:61), one per rclc_executor, and
 * RMW_UXRCE_MAX_NODES / RMW_UXRCE_MAX_SESSIONS are 4 as well. Grouping by hart
 * keeps nodes, sessions and wait sets at the number of HARTS used (<= 4); this
 * cap is the only one that counts NETWORKS. */
#ifndef MB_MAX_RCL_TIMERS
#define MB_MAX_RCL_TIMERS 4
#endif

/* One timer per network is the more ROS-idiomatic shape and is kept as the
 * default whenever it fits the pool. Past that the group gets ONE rcl_timer at
 * the shortest period on its hart and releases each co-resident network on its
 * own period from inside that callback.
 *
 * That is a declared deviation, so state exactly what it does and does not
 * change. Same: every network is statically pinned, released at its own
 * declared period, run to completion, in fixed registration order, with no
 * migration and no global schedule -- which is what makes this a ROS-style
 * fixed-deployment baseline. Different: the due-time arithmetic lives in the
 * callback instead of in rcl_timer, and a release can be late by up to one
 * tick of the group's shortest period. It is the same thing rclc's executor
 * does internally (poll each timer's readiness, call the ready ones); it is
 * also the shape harness_microros already ships as MICROROS_2EXEC_FUSE_BC,
 * which the canonical 3-network campaign build uses. */
#if defined(MICROROS_NET_TIMER_PER_NET)
#define MB_TIMER_PER_NET 1
#elif MB_NET_COUNT <= MB_MAX_RCL_TIMERS
#define MB_TIMER_PER_NET 1
#else
#define MB_TIMER_PER_NET 0
#endif

/* ---- per-hart executor group ----------------------------------------- */
struct mb_hart_group {
	int hart;
	int session_idx;
	int n_nets;
	int net[MB_NET_COUNT];
	char node_name[20];
};
static struct mb_hart_group mb_groups[MB_MAX_HART_GROUPS];
static int                  mb_n_groups;

#if !MB_TIMER_PER_NET
/* Next release time per network, in k_uptime_get() milliseconds-as-ticks. The
 * group's single rcl_timer callback releases the networks that are due. */
static int64_t mb_next_due_us[MB_NET_COUNT];
static struct mb_hart_group *mb_cb_group[MB_MAX_HART_GROUPS];

static void mb_group_release(struct mb_hart_group *g)
{
	int64_t now_us = (int64_t)k_uptime_ticks() * (1000000 /
			  CONFIG_SYS_CLOCK_TICKS_PER_SEC);
	for (int i = 0; i < g->n_nets; i++) {
		int n = g->net[i];
		struct net_ctx *c = &mb_ctx[n];
		if (c->iter >= c->target_iters) {
			continue;
		}
		if (c->period_us != 0 && now_us < mb_next_due_us[n]) {
			continue;
		}
		MB_CB_T0();
		c->inst = c->iter;
		c->run_graph();
		c->done_msg.data = (int32_t)(c->wall_cycles / 1000);
		net_publish_done(c);
		c->iter++;
		MB_CB_T1(n);
		if (c->period_us) {
			/* Advance from the DUE time, not from now, so a late
			 * release does not permanently slip the cadence -- same
			 * rule rcl_timer uses. Catch up at most one period. */
			mb_next_due_us[n] += (int64_t)c->period_us;
			if (mb_next_due_us[n] < now_us) {
				mb_next_due_us[n] = now_us + (int64_t)c->period_us;
			}
		}
	}
}

#define MB_GROUP_TIMER_CB(gi)                                                  \
	static void mb_group_timer_cb_##gi(rcl_timer_t *t, int64_t lct)        \
	{                                                                      \
		ARG_UNUSED(t); ARG_UNUSED(lct);                                \
		if (mb_cb_group[gi]) {                                         \
			mb_group_release(mb_cb_group[gi]);                     \
		}                                                              \
	}
MB_GROUP_TIMER_CB(0)
MB_GROUP_TIMER_CB(1)
MB_GROUP_TIMER_CB(2)
MB_GROUP_TIMER_CB(3)
static const rcl_timer_callback_t mb_group_timer_cbs[4] = {
	mb_group_timer_cb_0, mb_group_timer_cb_1,
	mb_group_timer_cb_2, mb_group_timer_cb_3,
};
BUILD_ASSERT(MB_MAX_HART_GROUPS <= 4,
	     "add more MB_GROUP_TIMER_CB instantiations");
#endif /* !MB_TIMER_PER_NET */
/* Session bring-up is strictly serialised, group by group: the legacy path
 * does the same thing with net_b_ready/net_a_ready and documents why
 * ("Simultaneous CREATE handshakes saturate the broker queue and the later
 * one faults on a corrupted response"). A counter generalises the chain. */
static atomic_t mb_groups_ready = ATOMIC_INIT(0);
#if defined(MICROROS_T0_AT_READY)
static atomic_t mb_t0_set = ATOMIC_INIT(0);
#endif

static bool mb_group_done(const struct mb_hart_group *g)
{
	for (int i = 0; i < g->n_nets; i++) {
		if (mb_ctx[g->net[i]].iter < mb_ctx[g->net[i]].target_iters) {
			return false;
		}
	}
	return true;
}

#if defined(MICROROS_NET_EDGE) && !MB_TIMER_PER_NET
#error "MICROROS_NET_EDGE needs one rcl timer per network (MB_TIMER_PER_NET)"
#endif
#if defined(MICROROS_NET_EDGE)
/* Consumer end of the NET_TABLE pub/sub edge: one dispatch per received producer instance (payload = its index). */
#if defined(MICROROS_NET_EDGES)
static rcl_subscription_t   mb_edges_sub[MICROROS_NET_EDGES];
static std_msgs__msg__Int32 mb_edges_msg[MICROROS_NET_EDGES];
/* Fan-in (several edges into one consumer, e.g. depth, seg -> planner): instance i of the consumer runs once every one of
 * its incoming edges has delivered at least i + 1 producer instances (an AND-join over the "/<from>/done" topics, as a
 * message_filters-style exact-sequence synchroniser). Single-input consumers behave exactly as before (one run per message). */
static uint32_t mb_edges_recv[MICROROS_NET_EDGES];
static void mb_edges_sub_run(int k, const void *msgin)
{
	const std_msgs__msg__Int32 *m = (const std_msgs__msg__Int32 *)msgin;
	int to = mb_edges_to[k];
	struct net_ctx *c = &mb_ctx[to];
	if (m == NULL) {
		return;
	}
	mb_edges_recv[k]++;
	for (;;) {
		if (c->iter >= c->target_iters) {
			return;
		}
		for (int e = 0; e < MICROROS_NET_EDGES; e++) {
			if (mb_edges_to[e] == to && mb_edges_recv[e] <= (uint32_t)c->iter) {
				return;   /* another input of this consumer has not delivered instance c->iter yet */
			}
		}
		MB_CB_T0();
		c->inst = c->iter;
		c->run_graph();
#if defined(MICROROS_EDGE_CHAIN_PUBLISH)
		/* hw-suite P4-fs (opt-in): a consumer that is itself an edge producer (multi-hop chain asr -> dec -> parser ->
		 * ground) publishes its own "/<net>/done" after each run, as a timer-driven producer does; without this the
		 * chain stops after the first hop (zero_iter_nets). No-op for consumers without a publisher (pub_live false). */
		net_publish_done(c);
#endif
		c->iter++;
		atomic_inc(&edge_runs);
		MB_CB_T1(to);
	}
}
#define MB_EDGES_CB(k) static void mb_edges_sub_cb_##k(const void *msgin) { mb_edges_sub_run(k, msgin); }
MB_EDGES_CB(0) MB_EDGES_CB(1) MB_EDGES_CB(2) MB_EDGES_CB(3) MB_EDGES_CB(4) MB_EDGES_CB(5) MB_EDGES_CB(6) MB_EDGES_CB(7)
static const rclc_subscription_callback_t mb_edges_cbs[8] = {
	mb_edges_sub_cb_0, mb_edges_sub_cb_1, mb_edges_sub_cb_2, mb_edges_sub_cb_3,
	mb_edges_sub_cb_4, mb_edges_sub_cb_5, mb_edges_sub_cb_6, mb_edges_sub_cb_7};
#if MICROROS_NET_EDGES > 8
#error "MICROROS_NET_EDGES supports at most 8 edges"
#endif
#else
static rcl_subscription_t   mb_edge_sub;
static std_msgs__msg__Int32 mb_edge_msg;
static void mb_edge_sub_cb(const void *msgin)
{
	const std_msgs__msg__Int32 *m = (const std_msgs__msg__Int32 *)msgin;
	struct net_ctx *c = &mb_ctx[MICROROS_EDGE_TO];
	if (m == NULL || c->iter >= c->target_iters) {
		return;
	}
	MB_CB_T0();
	c->inst = (uint64_t)m->data;
	c->run_graph();
	c->iter++;
	atomic_inc(&edge_runs);
	MB_CB_T1(MICROROS_EDGE_TO);
}
#endif
#endif

static void mb_hart_thread_fn(void *arg1, void *arg2, void *arg3)
{
	ARG_UNUSED(arg2); ARG_UNUSED(arg3);
	struct mb_hart_group *g = (struct mb_hart_group *)arg1;

	printk("[%s] starting on hart %d, session_idx=%d, %d network(s)\n",
	       g->node_name, arch_proc_id(), g->session_idx, g->n_nets);

	/* vsros_sweep fig510 (lazy-V gap): the Saturn-fork CONFIG_RISCV_V_DECOUPLED_LAZY trap handler enables VS only on an
	 * illegal OP-V (0x57) instruction, so a thread whose first vector-unit access is a vector CSR read (csrr vlenb/vl/vtype,
	 * SYSTEM opcode) takes a fatal illegal-instruction trap (mlp_control_sd's fp32 rvv kernels begin with csrr vlenb).
	 * Execute one OP-V instruction here, before the start barrier and outside every measured window, so the lazy trap
	 * enables VS for this thread. Timing-neutral for the run window. */
#if defined(CONFIG_RISCV_ISA_EXT_V) || defined(CONFIG_RISCV_V_DECOUPLED_LAZY)
	{	/* only on harts with the V extension (misa bit 21): the Gemmini tiles (harts 0-1) have no vector unit */
		unsigned long misa_;
		__asm__ volatile("csrr %0, misa" : "=r"(misa_));
		if (misa_ & (1UL << ('V' - 'A'))) {
			__asm__ volatile(".option push\n.option arch, +v\nvsetivli zero, 0, e8, m1, ta, ma\n.option pop" ::: "memory");
		}
	}
#endif

#ifdef MICROROS_WARM
	/* Q608 (Dima 2026-12-03): an untimed warm pre-pass of every network before t = 0 in both arms. Each hart thread
	 * runs one frame (instance 0, the same run_graph body and interrupt discipline as the timed runs) of every
	 * network of its group, untraced, then waits until every group has finished, before the session bring-up chain
	 * and before any timed dispatch. Nothing is printed between the end of the warm pass and the timed window (C821:
	 * the generated walker's warm path printed over HTIF after setting t0 and shifted every dispatch by 22-25 ms). */
	{
		static atomic_t mb_warm_groups_done = ATOMIC_INIT(0);
		for (int i = 0; i < g->n_nets; i++) {
			struct net_ctx *c = &mb_ctx[g->net[i]];
			c->inst = 0;
			c->run_graph();
		}
		if (atomic_inc(&mb_warm_groups_done) + 1 == mb_n_groups) {
			mb_warm_phase = 0;
		}
		while (mb_warm_phase) {
			k_yield();
		}
	}
#endif

	/* Wait our turn in the bring-up chain. */
	while (atomic_get(&mb_groups_ready) < g->session_idx) {
		k_msleep(1);
	}

	rcl_allocator_t allocator = rcl_get_default_allocator();
	rcl_init_options_t init_options = rcl_get_zero_initialized_init_options();
	if (rcl_init_options_init(&init_options, allocator) != RCL_RET_OK) {
		printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s stage=init_options_init "
		       "-- run is INVALID !!!\n", g->node_name);
		atomic_inc(&net_init_failures);
		return;
	}
	rmw_init_options_t *rmw_options =
		rcl_init_options_get_rmw_init_options(&init_options);
	if (!rmw_options ||
	    rmw_uros_options_set_custom_transport(false,
				(void *)(intptr_t)g->session_idx,
				loopback_open, loopback_close,
				loopback_write, loopback_read,
				rmw_options) != RMW_RET_OK) {
		printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s stage=custom_transport "
		       "-- run is INVALID !!!\n", g->node_name);
		atomic_inc(&net_init_failures);
		return;
	}

	rclc_support_t support;
	if (rclc_support_init_with_options(&support, 0, NULL, &init_options,
					   &allocator) != RCL_RET_OK) {
		printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s stage=support_init "
		       "-- run is INVALID !!!\n", g->node_name);
		atomic_inc(&net_init_failures);
		return;
	}

	rcl_node_t node;
	if (rclc_node_init_default(&node, g->node_name, "", &support)
	    != RCL_RET_OK) {
		/* Exactly the prj.conf:16-22 failure: a full static rmw node
		 * pool. Loud, and counted, instead of a bare printk. */
		printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s stage=node_init "
		       "-- CONFIG_MICROROS_NODES too small? run is INVALID !!!\n",
		       g->node_name);
		atomic_inc(&net_init_failures);
		return;
	}

	/* One timer per network on this hart, added to ONE executor in spec
	 * order. No publishers: every campaign build passes
	 * MICROROS_NO_PUBLISH=1 and none of the >3-network families carries an
	 * edge, so creating them would only consume the 4-deep static
	 * CONFIG_MICROROS_PUBLISHERS pool. ctx->pub_live stays false and
	 * net_publish_done() is a no-op. */
	/* Indexed by NET in per-net mode and by hart GROUP otherwise, so size it
	 * for whichever is larger. Function-scope static: one instance shared by
	 * the group threads, which only ever touch disjoint slots. */
	static rcl_timer_t mb_timers[(MB_NET_COUNT > MB_MAX_HART_GROUPS)
					 ? MB_NET_COUNT : MB_MAX_HART_GROUPS];
	rclc_executor_t executor;
	(void)mb_timer_cbs;   /* unused in group-timer mode */
	for (int i = 0; i < g->n_nets; i++) {
		mb_ctx[g->net[i]].session_idx = g->session_idx;
	}
#if MB_TIMER_PER_NET
#if defined(MICROROS_NET_EDGES)
	rclc_executor_init(&executor, &support.context, g->n_nets + MICROROS_NET_EDGES, &allocator);   /* fan-in: one handle per edge */
#else
	rclc_executor_init(&executor, &support.context, g->n_nets, &allocator);
#endif
	for (int i = 0; i < g->n_nets; i++) {
		struct net_ctx *c = &mb_ctx[g->net[i]];
#if defined(MICROROS_NET_EDGES)
		if (mb_is_edge_producer(g->net[i])) {
			if (rclc_publisher_init_default(&c->pub_done, &node,
					ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32),
					c->done_topic) != RCL_RET_OK) {
				printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s stage=edge_publisher_init -- run is INVALID !!!\n",
				       c->node_name);
				atomic_inc(&net_init_failures);
				return;
			}
			std_msgs__msg__Int32__init(&c->done_msg);
			c->pub_live = true;
		}
		if (mb_edge_of_consumer(g->net[i]) >= 0) {
			for (int k = 0; k < MICROROS_NET_EDGES; k++) {
				if (mb_edges_to[k] != g->net[i]) {
					continue;
				}
				if (rclc_subscription_init_default(&mb_edges_sub[k], &node,
						ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32),
						mb_ctx[mb_edges_from[k]].done_topic) != RCL_RET_OK ||
				    (std_msgs__msg__Int32__init(&mb_edges_msg[k]), false) ||
				    rclc_executor_add_subscription(&executor, &mb_edges_sub[k], &mb_edges_msg[k],
						mb_edges_cbs[k], ON_NEW_DATA) != RCL_RET_OK) {
					printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s stage=edge_subscription -- run is INVALID !!!\n",
					       c->node_name);
					atomic_inc(&net_init_failures);
					return;
				}
				printk("[%s] edge consumer %s subscribed to %s (no timer)\n", g->node_name, c->node_name,
				       mb_ctx[mb_edges_from[k]].done_topic);
			}
			continue;
		}
#else
#if defined(MICROROS_NET_EDGE)
		if (g->net[i] == MICROROS_EDGE_FROM) {
			if (rclc_publisher_init_default(&c->pub_done, &node,
					ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32),
					c->done_topic) != RCL_RET_OK) {
				printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s stage=edge_publisher_init -- run is INVALID !!!\n",
				       c->node_name);
				atomic_inc(&net_init_failures);
				return;
			}
			std_msgs__msg__Int32__init(&c->done_msg);
			c->pub_live = true;
		}
		if (g->net[i] == MICROROS_EDGE_TO) {
			if (rclc_subscription_init_default(&mb_edge_sub, &node,
					ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32),
					mb_ctx[MICROROS_EDGE_FROM].done_topic) != RCL_RET_OK ||
			    (std_msgs__msg__Int32__init(&mb_edge_msg), false) ||
			    rclc_executor_add_subscription(&executor, &mb_edge_sub, &mb_edge_msg,
					&mb_edge_sub_cb, ON_NEW_DATA) != RCL_RET_OK) {
				printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s stage=edge_subscription -- run is INVALID !!!\n",
				       c->node_name);
				atomic_inc(&net_init_failures);
				return;
			}
			printk("[%s] edge consumer %s subscribed to %s (no timer)\n", g->node_name, c->node_name,
			       mb_ctx[MICROROS_EDGE_FROM].done_topic);
			continue;
		}
#endif
#endif
		uint64_t period_ns = (c->period_us == 0)
					 ? 1ULL : (c->period_us * 1000ULL);
		/* The return value this harness used to DROP. Dropping it is
		 * what turned a full static guard-condition pool into two
		 * networks that silently never ran. */
		if (rclc_timer_init_default2(&mb_timers[g->net[i]], &support,
					     period_ns, mb_timer_cbs[g->net[i]],
					     true) != RCL_RET_OK) {
			printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s "
			       "stage=timer_init -- RMW_UXRCE_MAX_GUARD_CONDITION "
			       "(%d) exhausted? run is INVALID !!!\n",
			       c->node_name, (int)MB_MAX_RCL_TIMERS);
			atomic_inc(&net_init_failures);
			return;
		}
		if (rclc_executor_add_timer(&executor,
					    &mb_timers[g->net[i]]) != RCL_RET_OK) {
			printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s "
			       "stage=add_timer -- run is INVALID !!!\n",
			       c->node_name);
			atomic_inc(&net_init_failures);
			return;
		}
		printk("[%s] timer %s period_us=%llu target_iters=%llu\n",
		       g->node_name, c->node_name,
		       (unsigned long long)c->period_us,
		       (unsigned long long)c->target_iters);
	}
#else
	/* ONE rcl_timer for the whole group, at the shortest period on this
	 * hart; mb_group_release() then releases each co-resident network on
	 * its own period. Keeps guard-condition use at one per HART. */
	{
		uint64_t tick_us = 0;
		int64_t now_us = (int64_t)k_uptime_ticks() *
				 (1000000 / CONFIG_SYS_CLOCK_TICKS_PER_SEC);
		for (int i = 0; i < g->n_nets; i++) {
			struct net_ctx *c = &mb_ctx[g->net[i]];
			mb_next_due_us[g->net[i]] = now_us;
			if (c->period_us &&
			    (tick_us == 0 || c->period_us < tick_us)) {
				tick_us = c->period_us;
			}
			printk("[%s] net %s period_us=%llu target_iters=%llu\n",
			       g->node_name, c->node_name,
			       (unsigned long long)c->period_us,
			       (unsigned long long)c->target_iters);
		}
		mb_cb_group[g->session_idx] = g;
		rclc_executor_init(&executor, &support.context, 1, &allocator);
		uint64_t period_ns = (tick_us == 0) ? 1ULL : (tick_us * 1000ULL);
		if (rclc_timer_init_default2(&mb_timers[g->session_idx],
					     &support, period_ns,
					     mb_group_timer_cbs[g->session_idx],
					     true) != RCL_RET_OK ||
		    rclc_executor_add_timer(&executor,
					    &mb_timers[g->session_idx])
			!= RCL_RET_OK) {
			printk("!!! MODELBLASTER_NET_INIT_FAILED: net=%s "
			       "stage=group_timer_init -- run is INVALID !!!\n",
			       g->node_name);
			atomic_inc(&net_init_failures);
			return;
		}
		printk("[%s] group timer period_us=%llu (%d net(s))\n",
		       g->node_name, (unsigned long long)tick_us, g->n_nets);
	}
#endif

#if defined(MICROROS_T0_AT_READY)
	/* hw-suite FireSim P3 (opt-in; PREDECLARE H20 timer phase alignment): the trace origin global_t0 is set by the
	 * last group to finish its bring-up, at the common start barrier, so the rcl timers (reset right after it) tick on
	 * the T0 + k P grid. Default: global_t0 is set in main before the broker and the groups start, so the timers'
	 * phase includes the session / entity bring-up (~5.7 ms on the 8-network FireSim P3 cell). */
	if (atomic_inc(&mb_groups_ready) + 1 == mb_n_groups) {
		global_t0 = (uint64_t)k_cycle_get_64();
		atomic_set(&mb_t0_set, 1);
	}
	while (!atomic_get(&mb_t0_set)) {
		k_usleep(100);
	}
#else
	atomic_inc(&mb_groups_ready);
#endif

	/* vsros_sweep start barrier (PREDECLARE F1, the K1 v2 ROS 2 semantics):
	 * every hart group finishes its session/node/timer bring-up first, then
	 * all groups start together. At the barrier each group resets its rcl
	 * timer(s), so instance 1 of a periodic network is due one period after
	 * the common start, and releases instance 0 of every network on this
	 * hart INLINE, in spec order. Without it the groups started up to
	 * ~290 ms apart (serialised session bring-up) and that skew landed in
	 * metric A. */
	while (atomic_get(&mb_groups_ready) < mb_n_groups) {
		k_usleep(100);   /* yield: the broker may share this hart */
	}
#if MB_TIMER_PER_NET
	for (int i = 0; i < g->n_nets; i++) {
#if defined(MICROROS_NET_EDGE)
		if (MB_EDGE_IS_CONSUMER(g->net[i])) {
			continue;
		}
#endif
		(void)rcl_timer_reset(&mb_timers[g->net[i]]);
	}
	for (int i = 0; i < g->n_nets; i++) {
		struct net_ctx *c = &mb_ctx[g->net[i]];
#if defined(MICROROS_NET_EDGE)
		if (MB_EDGE_IS_CONSUMER(g->net[i])) {
			continue;   /* driven by the producer's message only */
		}
#endif
		if (c->iter < c->target_iters) {
			c->inst = c->iter;
			c->run_graph();
			c->done_msg.data = (int32_t)(c->wall_cycles / 1000);
			net_publish_done(c);
			MB_EDGE_PRODUCED(c);
			c->iter++;
		}
	}
#else
	(void)rcl_timer_reset(&mb_timers[g->session_idx]);
	{
		int64_t t_start_us = (int64_t)k_uptime_ticks() *
				     (1000000 / CONFIG_SYS_CLOCK_TICKS_PER_SEC);
		for (int i = 0; i < g->n_nets; i++) {
			mb_next_due_us[g->net[i]] = t_start_us;
		}
	}
	mb_group_release(g);
#endif

	/* Spin until every network on this hart has met its own instance
	 * target, or the shared deadline fires. The yield is the smallest
	 * period on this hart / 4, floored at one 100 us tick -- the same rule
	 * the legacy periodic path uses, and for the same reason (rclc never
	 * sleeps on this path, so the cadence is set here and nowhere else). */
	uint64_t min_period_us = 0;
	for (int i = 0; i < g->n_nets; i++) {
		uint64_t p = mb_ctx[g->net[i]].period_us;
		if (p && (min_period_us == 0 || p < min_period_us)) {
			min_period_us = p;
		}
	}
	const int64_t deadline = k_uptime_get() + MICROROS_WINDOW_DEADLINE_MS;
	int _diag = 0;
#ifdef MB_SPIN_STATS
	struct mb_spin_stats *st = &mb_sstats[g->session_idx];
	const uint64_t _loop0 = mb_rdcycle(), _loop0_us = (uint64_t)k_cycle_get_64();
#endif
	while (!mb_group_done(g)) {
#ifdef MB_SPIN_STATS
		const uint64_t _i0 = mb_rdcycle();
#endif
		rcl_ret_t _rc = rclc_executor_spin_some(&executor, RCL_MS_TO_NS(10));
#ifdef MB_SPIN_STATS
		const uint64_t _i1 = mb_rdcycle();
		st->iters++;
		st->cyc_spin += _i1 - _i0;
		if (_i1 - _i0 > st->spin_max) {
			st->spin_max = _i1 - _i0;
		}
#endif
		if (_diag < 3 && _rc != RCL_RET_OK) {
			/* Only on error: a spinning executor whose timers are
			 * invalid is the failure that used to be silent. */
			printk("!!! [%s] spin_some rc=%d uptime=%lld !!!\n",
			       g->node_name, (int)_rc, (long long)k_uptime_get());
			_diag++;
		}
		/* vsros_sweep: a one-shot network with instances left is ready
		 * again at once (its instances run back to back), so do not
		 * sleep between them -- the 1 ms nap put a 1 ms gap between
		 * consecutive aperiodic instances. */
		bool oneshot_pending = false;
		for (int i = 0; i < g->n_nets; i++) {
			const struct net_ctx *c = &mb_ctx[g->net[i]];
			if (c->period_us == 0 && c->iter < c->target_iters) {
				oneshot_pending = true;
			}
		}
#ifdef MB_SPIN_STATS
		const uint64_t _i2 = mb_rdcycle();
		st->cyc_other += _i2 - _i1;
#endif
#ifdef MICROROS_SPIN_TUNED
		/* uros_overhead TUNED loop (opt-in, labelled): block until the earliest timer of this executor is due, as
		 * rcl_wait would if rmw_wait blocked on timers (it does not: with timers only, rmw-microxrcedds takes its
		 * non-blocking branch). Sleep to the ABSOLUTE tick at which the rcl steady clock (clock_gettime =
		 * k_uptime_ticks) reaches the due time; no fixed floor, no relative-timeout +1 tick. Due now -> spin again
		 * at once (k_yield). The hart idles while waiting, so a co-located broker still runs. */
		if (oneshot_pending) {
			k_yield();
		} else {
			int64_t wait_ns = INT64_MAX;
#if MB_TIMER_PER_NET
			for (int i = 0; i < g->n_nets; i++) {
				const struct net_ctx *c = &mb_ctx[g->net[i]];
				if (c->iter >= c->target_iters) {
					continue;
				}
#if defined(MICROROS_NET_EDGE)
				if (MB_EDGE_IS_CONSUMER(g->net[i])) {
					/* A pending subscription: poll it every MB_EDGE_POLL_NS (rmw-microxrcedds has no blocking
					 * wait here). Sleeping, not k_yield: the broker may share this hart at a lower priority
					 * (rvvpair: broker hart 3 = consumer hart), and a k_yield poll starved it (no delivery). */
					if (wait_ns > (int64_t)MB_EDGE_POLL_NS) {
						wait_ns = (int64_t)MB_EDGE_POLL_NS;
					}
					continue;
				}
#endif
				int64_t w;
				if (rcl_timer_get_time_until_next_call(&mb_timers[g->net[i]], &w) == RCL_RET_OK &&
				    w < wait_ns) {
					wait_ns = w;
				}
			}
#else
			{
				int64_t w;
				if (rcl_timer_get_time_until_next_call(&mb_timers[g->session_idx], &w) == RCL_RET_OK) {
					wait_ns = w;
				}
			}
#endif
			if (wait_ns <= 0 || wait_ns == INT64_MAX) {
				k_yield();
			} else {
				const int64_t tick_ns = 1000000000LL / CONFIG_SYS_CLOCK_TICKS_PER_SEC;
				int64_t wt = (wait_ns + tick_ns - 1) / tick_ns;
#ifdef MICROROS_SPIN_TUNED_DEBUG
				static int _dbg_n[MB_MAX_HART_GROUPS];
				if (_dbg_n[g->session_idx] < 40 || (_dbg_n[g->session_idx] % 64) == 0) {
					printk("[dbg %s] it=%d wait_ns=%lld wt=%lld now=%lld\n", g->node_name, _dbg_n[g->session_idx],
					       (long long)wait_ns, (long long)wt, (long long)k_uptime_ticks());
				}
				_dbg_n[g->session_idx]++;
#endif
				k_sleep(K_TIMEOUT_ABS_TICKS(k_uptime_ticks() + wt));
#ifdef MICROROS_SPIN_TUNED_DEBUG
				if (_dbg_n[g->session_idx] < 40) {
					printk("[dbg %s] woke now=%lld\n", g->node_name, (long long)k_uptime_ticks());
				}
#endif
			}
		}
#else
		if (oneshot_pending) {
			k_yield();
		} else if (min_period_us && min_period_us < 4000ULL) {
			uint64_t y = min_period_us / 4;
			k_usleep(y < 100ULL ? 100ULL : (int32_t)y);
		} else {
			k_msleep(1);
		}
#endif
#ifdef MB_SPIN_STATS
		{
			const uint64_t _i3 = mb_rdcycle();
			st->cyc_sleep += _i3 - _i2;
			if (_i3 - _i2 > st->sleep_max) {
				st->sleep_max = _i3 - _i2;
			}
		}
#endif
		if (k_uptime_get() > deadline) {
			printk("[%s] window deadline %d ms hit -- force-closing\n",
			       g->node_name, (int)MICROROS_WINDOW_DEADLINE_MS);
			break;
		}
	}

#ifdef MB_SPIN_STATS
	st->cyc_loop = mb_rdcycle() - _loop0;
	st->mtime_loop_us = (uint64_t)k_cycle_get_64() - _loop0_us;
#endif
	for (int i = 0; i < g->n_nets; i++) {
		const struct net_ctx *c = &mb_ctx[g->net[i]];
		printk("[%s] done -- total iters=%llu, last wall_cycles=%llu\n",
		       c->node_name, (unsigned long long)c->iter,
		       (unsigned long long)c->wall_cycles);
	}
#ifdef MB_SPIN_STATS
	/* Post-run micro-benchmarks, only after EVERY group has left its timed loop (no overlap with any timed
	 * dispatch): (1) back-to-back rclc_executor_spin_some on this executor (its timers keep firing, the callbacks
	 * return at once on the target_iters guard), (2) clock_gettime(CLOCK_MONOTONIC) = the rcl steady clock. */
	atomic_inc(&mb_groups_finished);
	while (atomic_get(&mb_groups_finished) < mb_n_groups) {
		k_msleep(1);
	}
	k_msleep(2 * (g->session_idx + 1));   /* stagger the groups: one bench at a time on the shared rmw lock */
	st->bench_spin_min = UINT64_MAX;
	for (int r = 0; r < 256; r++) {
		uint64_t a = mb_rdcycle();
		(void)rclc_executor_spin_some(&executor, RCL_MS_TO_NS(10));
		uint64_t d = mb_rdcycle() - a;
		st->bench_n++;
		st->bench_spin_cyc += d;
		if (d < st->bench_spin_min) {
			st->bench_spin_min = d;
		}
	}
	for (int r = 0; r < 256; r++) {
		struct timespec ts;
		uint64_t a = mb_rdcycle();
		(void)clock_gettime(CLOCK_MONOTONIC, &ts);
		st->bench_clk_cyc += mb_rdcycle() - a;
		st->bench_clk_n++;
	}
#endif
}

/* Build the hart groups from the table's static pinning. Pure bookkeeping:
 * it preserves spec order within a hart and never moves a network. */
static bool mb_build_groups(void)
{
	mb_n_groups = 0;
	for (int i = 0; i < MB_NET_COUNT; i++) {
		int hart = mb_ctx[i].cpu;
		int g = -1;
		for (int k = 0; k < mb_n_groups; k++) {
			if (mb_groups[k].hart == hart) {
				g = k;
				break;
			}
		}
		if (g < 0) {
			if (mb_n_groups >= MB_MAX_HART_GROUPS) {
				printk("!!! MODELBLASTER_CONFIG_INVALID: more pinned "
				       "harts than CONFIG_MP_MAX_NUM_CPUS=%d !!!\n",
				       (int)MB_MAX_HART_GROUPS);
				return false;
			}
			g = mb_n_groups++;
			mb_groups[g].hart = hart;
			mb_groups[g].session_idx = g;
			mb_groups[g].n_nets = 0;
			snprintf(mb_groups[g].node_name,
				 sizeof(mb_groups[g].node_name), "mb_hart%d", hart);
		}
		mb_groups[g].net[mb_groups[g].n_nets++] = i;
	}
	/* The cap that would otherwise fail silently: a 5th rmw session has no
	 * queue pair at all (transport_loopback.c loopback_open rejects it) and
	 * a 5th rcl node exhausts the static pool. Refuse to run instead. */
	if (mb_n_groups > LOOPBACK_MAX_SESSIONS) {
		printk("!!! MODELBLASTER_CONFIG_INVALID: %d distinct harts needs %d "
		       "rmw sessions but LOOPBACK_MAX_SESSIONS=%d (and "
		       "CONFIG_MICROROS_NODES must be >= that) !!!\n",
		       mb_n_groups, mb_n_groups, LOOPBACK_MAX_SESSIONS);
		return false;
	}
	for (int g = 0; g < mb_n_groups; g++) {
		printk("*** hart group %d: hart %d, session %d, %d net(s):",
		       g, mb_groups[g].hart, mb_groups[g].session_idx,
		       mb_groups[g].n_nets);
		for (int i = 0; i < mb_groups[g].n_nets; i++) {
			printk(" %s", mb_ctx[mb_groups[g].net[i]].node_name);
		}
		printk(" ***\n");
	}
	return true;
}
#endif /* MICROROS_NET_TABLE */

#if MICROROS_EDGE_MODE == 2
/* The consumer end of a pub/sub edge. rclc's subscription callback typedef
 * (rclc_subscription_callback_t) carries no user context, and a build has at
 * most one edge, so the consumer ctx is a file static. */
static struct net_ctx *s_edge_consumer;
static void edge_sub_cb(const void *msgin)
{
    const std_msgs__msg__Int32 *m = (const std_msgs__msg__Int32 *)msgin;
    struct net_ctx *ctx = s_edge_consumer;

    if (ctx == NULL || m == NULL) {
        return;
    }
    /* The payload IS the producer's instance index -- so this dispatch is
     * provably paired to that tick, and the trace says which. */
    ctx->inst = (uint64_t)m->data;
    if (ctx->run_graph) {
        ctx->run_graph();
    }
    ctx->iter++;
    atomic_inc(&edge_runs);
}
#endif /* MICROROS_EDGE_MODE == 2 */

static void node_thread_fn(void *arg1, void *arg2, void *arg3) {
    ARG_UNUSED(arg2); ARG_UNUSED(arg3);
    struct net_ctx *ctx = (struct net_ctx *)arg1;

    printk("[%s] starting on hart %d, session_idx=%d\n",
           ctx->node_name, arch_proc_id(), ctx->session_idx);

    /* Serialize session init: net_b goes first, then net_a, then net_c.
     * Simultaneous CREATE handshakes saturate the broker queue and the
     * later one faults on a corrupted response. */
    if (ctx == &ctx_a) {
        while (!atomic_get(&net_b_ready)) {
            k_msleep(1);
        }
    }
#ifdef MICROROS_3NET
    if (ctx == &ctx_c) {
        while (!atomic_get(&net_a_ready)) {
            k_msleep(1);
        }
    }
#endif

    rcl_allocator_t allocator = rcl_get_default_allocator();
    rcl_init_options_t init_options = rcl_get_zero_initialized_init_options();
    if (rcl_init_options_init(&init_options, allocator) != RCL_RET_OK) {
        NET_INIT_FAIL(ctx, "init_options_init");
        return;
    }
    rmw_init_options_t *rmw_options =
        rcl_init_options_get_rmw_init_options(&init_options);
    if (!rmw_options) {
        NET_INIT_FAIL(ctx, "get_rmw_init_options");
        return;
    }
    if (rmw_uros_options_set_custom_transport(false,
                          (void *)(intptr_t)ctx->session_idx,
                          loopback_open, loopback_close,
                          loopback_write, loopback_read,
                          rmw_options) != RMW_RET_OK) {
        NET_INIT_FAIL(ctx, "custom_transport");
        return;
    }

    rclc_support_t support;
    if (rclc_support_init_with_options(&support, 0, NULL, &init_options,
                                       &allocator) != RCL_RET_OK) {
        NET_INIT_FAIL(ctx, "support_init");
        return;
    }

    rcl_node_t node;
    if (rclc_node_init_default(&node, ctx->node_name, "", &support)
        != RCL_RET_OK) {
        NET_INIT_FAIL(ctx, "node_init");
        return;
    }

    /* Mode D (NO_BROKER) and Mode E (NO_PUBLISH) both skip publisher_init:
     * Mode D has no broker to handshake with anyway; Mode E keeps the
     * broker but wants the pure executor-spin/kernel path with zero
     * RMW writes.
     *
     * The one exception is the PRODUCER end of a pub/sub edge. Every
     * campaign build sets MICROROS_NO_PUBLISH=1, so leaving this as a
     * file-scope #ifdef would compile the edge out of exactly the builds
     * that need it. The gate is per-context now; net_publish_done() honours
     * ctx->pub_live at run time. */
    const rosidl_message_type_support_t *int32_ts =
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32);
    (void)int32_ts;
    bool want_pub = true;
#ifdef MICROROS_SKIP_PUBLISH
    want_pub = false;
#endif
#if MICROROS_EDGE_MODE == 2
    if (ctx->idx == MICROROS_EDGE_FROM) {
        want_pub = true;
    }
#endif
    if (want_pub) {
        if (rclc_publisher_init_default(&ctx->pub_done, &node, int32_ts,
                                        ctx->done_topic) != RCL_RET_OK) {
            NET_INIT_FAIL(ctx, "publisher_init");
            return;
        }
        std_msgs__msg__Int32__init(&ctx->done_msg);
        ctx->pub_live = true;
    }

    bool one_shot = (ctx->period_us == 0);
    bool is_edge_consumer = false;
#if MICROROS_HAS_EDGE
    is_edge_consumer = (ctx->idx == MICROROS_EDGE_TO);
#endif

    rcl_timer_t timer;
    rclc_executor_t executor;
#if MICROROS_EDGE_MODE == 2
    static rcl_subscription_t   edge_sub;
    static std_msgs__msg__Int32 edge_sub_msg;
#endif

    if (is_edge_consumer) {
        /* A chained network is driven by its PRODUCER, not by a timer of its
         * own. Its declared period is still carried through the build (and
         * printed above) but deliberately unused: the rate of the consumer
         * end of an equal-num_instances edge IS the producer's rate, which is
         * exactly what workload_factory's zip(from_instances, to_instances)
         * means. Giving it its own timer as well is what would break the
         * pairing. */
#if MICROROS_EDGE_MODE == 2
        if (rclc_subscription_init_default(&edge_sub, &node, int32_ts,
                                           s_edge_topic) != RCL_RET_OK) {
            printk("[%s] edge sub_init failed on %s\n", ctx->node_name,
                   s_edge_topic);
            NET_INIT_FAIL(ctx, "edge_subscription_init");
            return;
        }
        std_msgs__msg__Int32__init(&edge_sub_msg);
        s_edge_consumer = ctx;
        rclc_executor_init(&executor, &support.context, 1, &allocator);
        if (rclc_executor_add_subscription(&executor, &edge_sub, &edge_sub_msg,
                                           &edge_sub_cb, ON_NEW_DATA)
            != RCL_RET_OK) {
            NET_INIT_FAIL(ctx, "edge_add_subscription");
            return;
        }
        printk("[%s] edge consumer: subscribed to %s\n",
               ctx->node_name, s_edge_topic);
#elif MICROROS_EDGE_MODE == 1
        printk("[%s] edge consumer: k_sem rendezvous on %s\n",
               ctx->node_name, s_edge_topic);
#endif
    } else {
        uint64_t period_ns = one_shot ? 1u : (ctx->period_us * 1000ULL);
        rcl_timer_callback_t _tcb = (ctx == &ctx_a) ? timer_cb_a : timer_cb_b;
#ifdef MICROROS_3NET
        if (ctx == &ctx_c) _tcb = timer_cb_c;
#endif
        rclc_timer_init_default2(&timer, &support, period_ns, _tcb, true);
        rclc_executor_init(&executor, &support.context, 1, &allocator);
        rclc_executor_add_timer(&executor, &timer);
    }

    if (ctx == &ctx_b) {
        atomic_set(&net_b_ready, 1);
    }
#ifdef MICROROS_3NET
    if (ctx == &ctx_a) {
        atomic_set(&net_a_ready, 1);
    }
#endif

#if MICROROS_INSTANCE_WINDOW
    const int64_t window_deadline = k_uptime_get() + MICROROS_WINDOW_DEADLINE_MS;
#endif
    const uint64_t periodic_max_iters = ctx->target_iters;

    if (is_edge_consumer) {
#if MICROROS_EDGE_MODE == 2
        /* Driven entirely by edge_sub_cb, which the executor calls when the
         * broker fans a /<producer>/done message into this session. Stall
         * detector so a dropped message ends the run instead of idling to the
         * job timeout. */
        int64_t last_progress = k_uptime_get();
        uint64_t seen = ctx->iter;
        while (!window_closed() && ctx->iter < periodic_max_iters) {
            rclc_executor_spin_some(&executor,
                                    RCL_MS_TO_NS(MICROROS_EDGE_SPIN_MS));
            k_msleep(1);
            if (ctx->iter != seen) {
                seen = ctx->iter;
                last_progress = k_uptime_get();
            } else if (k_uptime_get() - last_progress >
                       (int64_t)MICROROS_EDGE_WAIT_MS) {
                printk("[%s] edge: no message for %d ms at iter=%llu — "
                       "giving up\n", ctx->node_name,
                       (int)MICROROS_EDGE_WAIT_MS,
                       (unsigned long long)ctx->iter);
                atomic_inc(&edge_lost);
                break;
            }
        }
#elif MICROROS_EDGE_MODE == 1
        while (!window_closed() && ctx->iter < periodic_max_iters) {
            uint64_t producer_inst = 0;
            if (!edge_wait(&producer_inst, K_MSEC(MICROROS_EDGE_WAIT_MS))) {
                printk("[%s] edge: no producer signal in %d ms at iter=%llu — "
                       "giving up\n", ctx->node_name,
                       (int)MICROROS_EDGE_WAIT_MS,
                       (unsigned long long)ctx->iter);
                atomic_inc(&edge_lost);
                break;
            }
            ctx->inst = producer_inst;
            if (ctx->run_graph) {
                ctx->run_graph();
            }
            ctx->iter++;
            atomic_inc(&edge_runs);
        }
#endif
        printk("[%s] edge: signals=%d runs=%d lost=%d\n", ctx->node_name,
               (int)atomic_get(&edge_signals), (int)atomic_get(&edge_runs),
               (int)atomic_get(&edge_lost));
        net_mark_finished(ctx);
    } else if (one_shot) {
        while (ctx->iter == 0) {
            rclc_executor_spin_some(&executor, RCL_MS_TO_NS(50));
            k_msleep(1);
        }
        /* Signal the periodic threads (dronet, mlp) to stop — the
         * one-shot network is what defines the "run window".  Under
         * MICROROS_INSTANCE_WINDOW it only marks ITSELF done; the window
         * closes when every network has met its own instance target. */
        net_mark_finished(ctx);
    } else {
        while (!window_closed() && ctx->iter < periodic_max_iters) {
            rclc_executor_spin_some(&executor, RCL_MS_TO_NS(10));
            /* Yield proportional to the period, not a flat 1 ms. The flat
             * sleep was the entire ~1100 us executor floor: rclc never sleeps
             * on this path (spin_some returns immediately, because rmw_wait
             * takes its non-blocking branch with zero subscriptions), so the
             * cadence was set here and nowhere else. CONFIG_SYS_CLOCK_TICKS_PER_SEC
             * is 10000, i.e. 100 us granularity, so a sub-millisecond period is
             * representable -- it just was not being asked for.
             * Floor at one tick: yielding less than that cannot help and turns
             * the loop into the busy-wait that starved a co-located executor
             * before CONFIG_TIMESLICING existed. */
            if (ctx->period_us && ctx->period_us < 4000ULL) {
                uint64_t y = ctx->period_us / 4;
                k_usleep(y < 100ULL ? 100ULL : (int32_t)y);
            } else {
                k_msleep(1);
            }
        }
        if (ctx->iter >= periodic_max_iters) {
            printk("[%s] periodic-iter cap %llu hit before net_b done — "
                   "force-exiting\n", ctx->node_name,
                   (unsigned long long)periodic_max_iters);
        }
        net_mark_finished(ctx);
    }

#if MICROROS_INSTANCE_WINDOW
    /* The window is the UNION of every network's own instance target, so a
     * network that finished early waits here rather than tearing the run
     * down under a peer that is still owed instances. Bounded by
     * MICROROS_WINDOW_DEADLINE_MS. */
    while (!window_closed()) {
        if (k_uptime_get() > window_deadline) {
            printk("[%s] window deadline %d ms hit — force-closing "
                   "(done_mask=0x%x of 0x%x)\n", ctx->node_name,
                   (int)MICROROS_WINDOW_DEADLINE_MS,
                   (unsigned)atomic_get(&nets_done_mask),
                   (unsigned)MICROROS_ALL_NETS_MASK);
            atomic_set(&net_b_done, 1);
            break;
        }
        k_msleep(2);
    }
#endif

    printk("[%s] done — total iters=%llu, last wall_cycles=%llu\n",
           ctx->node_name, (unsigned long long)ctx->iter,
           (unsigned long long)ctx->wall_cycles);

    if (ctx->pub_live) {
        (void)rcl_publisher_fini(&ctx->pub_done, &node);
    }
    /* rcl_node_fini / rclc_support_fini both send DELETE messages to
     * the broker.  In NO_PUBLISH mode the broker is supposed to be idle
     * after init, but these fini messages still flood the loopback
     * queue (we've seen "loopback_write[s0]: queue full, dropped" on
     * yolov8 exit when the broker is starved by a higher-prio executor
     * on the same hart).  We sys_reboot at the end of main anyway, so
     * skip the protocol-level teardown and just exit. */
#ifndef MICROROS_NO_PUBLISH
    (void)rcl_node_fini(&node);
    (void)rclc_support_fini(&support);
#endif
}

#ifndef MICROROS_BROKER_HART
#define MICROROS_BROKER_HART (CONFIG_MP_MAX_NUM_CPUS - 1)
#endif

#ifdef MICROROS_SINGLE_EXECUTOR
/* Diagnostic mode: collapse both networks onto a single thread + single
 * rclc_executor + single rcl_node + two timers, all on one hart. Tests
 * whether the cross-thread/cross-hart RMW transport is the wedge cause.
 * Hart is NET_B_HART (where the rvv-on-h1 wedge has been observed). */
static void single_executor_thread_fn(void *a, void *b, void *c) {
    ARG_UNUSED(a); ARG_UNUSED(b); ARG_UNUSED(c);

    printk("[single_exec] starting on hart %d (broker hart=%d)\n",
           arch_proc_id(), MICROROS_BROKER_HART);

    rcl_allocator_t allocator = rcl_get_default_allocator();
    rcl_init_options_t init_options = rcl_get_zero_initialized_init_options();
    if (rcl_init_options_init(&init_options, allocator) != RCL_RET_OK) {
        printk("[single_exec] init_options_init failed\n"); return;
    }
    rmw_init_options_t *rmw_options =
        rcl_init_options_get_rmw_init_options(&init_options);
    if (!rmw_options) return;
    /* One session id — covers both publishers, since the broker routes
     * topic-by-name within a session. */
    if (rmw_uros_options_set_custom_transport(false, (void *)(intptr_t)0,
            loopback_open, loopback_close,
            loopback_write, loopback_read,
            rmw_options) != RMW_RET_OK) {
        printk("[single_exec] custom_transport set failed\n"); return;
    }
    rclc_support_t support;
    if (rclc_support_init_with_options(&support, 0, NULL, &init_options,
                                       &allocator) != RCL_RET_OK) {
        printk("[single_exec] support_init failed\n"); return;
    }
    rcl_node_t node;
    if (rclc_node_init_default(&node, "microros_single_exec", "", &support)
        != RCL_RET_OK) {
        printk("[single_exec] node_init failed\n"); return;
    }
    const rosidl_message_type_support_t *int32_ts =
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32);
    if (rclc_publisher_init_default(&ctx_a.pub_done, &node, int32_ts,
                                    ctx_a.done_topic) != RCL_RET_OK) {
        printk("[single_exec] pub_a_init failed\n"); return;
    }
    if (rclc_publisher_init_default(&ctx_b.pub_done, &node, int32_ts,
                                    ctx_b.done_topic) != RCL_RET_OK) {
        printk("[single_exec] pub_b_init failed\n"); return;
    }
    std_msgs__msg__Int32__init(&ctx_a.done_msg);
    std_msgs__msg__Int32__init(&ctx_b.done_msg);
    ctx_a.pub_live = true;
    ctx_b.pub_live = true;

    rcl_timer_t timer_a, timer_b;
    bool a_one_shot = (ctx_a.period_us == 0);
    bool b_one_shot = (ctx_b.period_us == 0);
    rclc_timer_init_default2(&timer_a, &support,
        a_one_shot ? 1u : (ctx_a.period_us * 1000ULL),
        timer_cb_a, true);
    rclc_timer_init_default2(&timer_b, &support,
        b_one_shot ? 1u : (ctx_b.period_us * 1000ULL),
        timer_cb_b, true);

    rclc_executor_t executor;
    rclc_executor_init(&executor, &support.context, 2, &allocator);
    rclc_executor_add_timer(&executor, &timer_a);
    rclc_executor_add_timer(&executor, &timer_b);

    /* Run until ctx_b finishes its (one-shot or periodic-cap) duty. */
    const uint64_t b_max = b_one_shot ? 1 : (uint64_t)NET_A_MAX_ITERS;
    while (ctx_b.iter < b_max) {
        rclc_executor_spin_some(&executor, RCL_MS_TO_NS(50));
        k_msleep(1);
    }
    atomic_set(&net_b_done, 1);

    printk("[single_exec] done — a.iter=%llu (wall=%llu), "
           "b.iter=%llu (wall=%llu)\n",
           (unsigned long long)ctx_a.iter,
           (unsigned long long)ctx_a.wall_cycles,
           (unsigned long long)ctx_b.iter,
           (unsigned long long)ctx_b.wall_cycles);
}
#endif /* MICROROS_SINGLE_EXECUTOR */

#if defined(MICROROS_3NET) && defined(MICROROS_2EXEC_BC)
/* "2-executor" mode for the 3-net build: net_a (yolov8) keeps its own
 * thread/executor on hart 0; net_b and net_c collapse onto ONE Zephyr
 * thread + ONE rclc_executor + TWO timers, pinned to hart 1.  This
 * tests whether the hart-1 idle gap in plain Config B comes from
 * having two separate rclc_executors competing on the same hart.
 *
 * Topology:
 *   hart 0: tid_a → executor_a → 1 timer  (yolov8)
 *   hart 1: tid_bc → executor_bc → 2 timers (dronet + mlp)  + broker
 *
 * One rcl_node "combined_bc" carries both timers; one rmw session
 * (idx 1) handles the broker handshake for both. */
static void bc_executor_thread_fn(void *a, void *b, void *c) {
    ARG_UNUSED(a); ARG_UNUSED(b); ARG_UNUSED(c);
    uint64_t t0 = (uint64_t)k_cycle_get_64();
    printk("[bc_exec] starting on hart %d (broker hart=%d) cyc=%llu\n",
           arch_proc_id(), MICROROS_BROKER_HART, (unsigned long long)t0);

    rcl_allocator_t allocator = rcl_get_default_allocator();
    rcl_init_options_t init_options = rcl_get_zero_initialized_init_options();
    if (rcl_init_options_init(&init_options, allocator) != RCL_RET_OK) {
        printk("[bc_exec] init_options_init failed\n"); return;
    }
    printk("[bc_exec] T1 after init_options_init cyc=%llu\n",
           (unsigned long long)k_cycle_get_64());
    rmw_init_options_t *rmw_options =
        rcl_init_options_get_rmw_init_options(&init_options);
    if (!rmw_options) return;
    /* Single rmw session — idx 1 — covers both nets.  net_a uses idx 0. */
    if (rmw_uros_options_set_custom_transport(false, (void *)(intptr_t)1,
            loopback_open, loopback_close,
            loopback_write, loopback_read,
            rmw_options) != RMW_RET_OK) {
        printk("[bc_exec] custom_transport set failed\n"); return;
    }
    printk("[bc_exec] T2 after custom_transport cyc=%llu\n",
           (unsigned long long)k_cycle_get_64());
    rclc_support_t support;
    if (rclc_support_init_with_options(&support, 0, NULL, &init_options,
                                       &allocator) != RCL_RET_OK) {
        printk("[bc_exec] support_init failed\n"); return;
    }
    printk("[bc_exec] T3 after rclc_support_init cyc=%llu\n",
           (unsigned long long)k_cycle_get_64());
    rcl_node_t node;
    if (rclc_node_init_default(&node, "combined_bc", "", &support)
        != RCL_RET_OK) {
        printk("[bc_exec] node_init failed\n"); return;
    }
    printk("[bc_exec] T4 after node_init cyc=%llu\n",
           (unsigned long long)k_cycle_get_64());

    /* Executor declared up-front so both the FUSE_BC and dual-timer
     * paths can fill it in below. */
    rclc_executor_t executor;
#ifdef MICROROS_2EXEC_FUSE_BC
    /* FUSE_BC: only add ONE timer to the executor, and its callback
     * runs run_graph_b once + run_graph_c twice (1:2 ratio). This
     * mimics the 2-net topology (1 executor / 1 timer per hart)
     * while still running 3 networks worth of work — tests whether
     * the hart-1 stall is from "multi-timer-per-executor". */
    rcl_timer_t timer_bc;
    rclc_timer_init_default2(&timer_bc, &support,
        (ctx_b.period_us * 1000ULL), timer_cb_bc_fused, true);
    rclc_executor_init(&executor, &support.context, 1, &allocator);
    rclc_executor_add_timer(&executor, &timer_bc);
    printk("[bc_exec] FUSE_BC: 1 timer, callback runs b+2c\n");
    /* Skip the dual-timer + dual-add path below by short-circuiting. */
    goto bc_ready;
#endif
    rcl_timer_t timer_b, timer_c;
    bool b_one_shot = (ctx_b.period_us == 0);
    bool c_one_shot = (ctx_c.period_us == 0);
    /* MICROROS_2EXEC_FIRE_FAST: collapse both periods to 1ns so the
     * timers fire on every spin_some call. Tests whether the apparent
     * Config-B "gap" was just the bc_executor correctly waiting for
     * its first periodic fire — in the 3-thread case dronet inited
     * late so its 20ms period was already overdue and fired in
     * catch-up. When this flag is set, both timers are always due. */
#ifdef MICROROS_2EXEC_FIRE_FAST
    rclc_timer_init_default2(&timer_b, &support, 1u, timer_cb_b, true);
    rclc_timer_init_default2(&timer_c, &support, 1u, timer_cb_c, true);
    printk("[bc_exec] FIRE_FAST: both timer periods=1ns\n");
#else
    rclc_timer_init_default2(&timer_b, &support,
        b_one_shot ? 1u : (ctx_b.period_us * 1000ULL),
        timer_cb_b, true);
    rclc_timer_init_default2(&timer_c, &support,
        c_one_shot ? 1u : (ctx_c.period_us * 1000ULL),
        timer_cb_c, true);
#endif
    printk("[bc_exec] T5 after timer_init x2 cyc=%llu\n",
           (unsigned long long)k_cycle_get_64());

    rclc_executor_init(&executor, &support.context, 2, &allocator);
    rclc_executor_add_timer(&executor, &timer_b);
    rclc_executor_add_timer(&executor, &timer_c);
    printk("[bc_exec] T6 after executor_init+add_timer x2 cyc=%llu\n",
           (unsigned long long)k_cycle_get_64());

#ifdef MICROROS_2EXEC_FUSE_BC
bc_ready:
#endif
    /* Now that this thread has gone through the broker handshake first,
     * tell net_a it can proceed with its own init.  Keeps the
     * three-way serialization invariant the old code relied on. */
    atomic_set(&net_b_ready, 1);
    printk("[bc_exec] T7 set net_b_ready=1 cyc=%llu\n",
           (unsigned long long)k_cycle_get_64());

    /* Drive until net_b hits its periodic cap (it sets net_b_done on
     * exit). net_c piggy-backs on the same loop. */
    const uint64_t b_max = (uint64_t)NET_A_MAX_ITERS;
    int loop_iter = 0;
    while (ctx_b.iter < b_max) {
        rclc_executor_spin_some(&executor, RCL_MS_TO_NS(10));
        k_msleep(1);
        /* Log every 100 outer-loop iterations to see if/when dispatches
         * actually fire on hart 1 while yolov8 is running on hart 0. */
        if ((loop_iter++ & 0xff) == 0) {
            printk("[bc_exec] loop_iter=%d ctx_b.iter=%llu ctx_c.iter=%llu cyc=%llu\n",
                   loop_iter, (unsigned long long)ctx_b.iter,
                   (unsigned long long)ctx_c.iter,
                   (unsigned long long)k_cycle_get_64());
        }
    }
    atomic_set(&net_b_done, 1);

    printk("[bc_exec] done — b.iter=%llu (wall=%llu) "
           "c.iter=%llu (wall=%llu)\n",
           (unsigned long long)ctx_b.iter,
           (unsigned long long)ctx_b.wall_cycles,
           (unsigned long long)ctx_c.iter,
           (unsigned long long)ctx_c.wall_cycles);

    /* Same rationale as in node_thread_fn: skip protocol-level teardown
     * in NO_PUBLISH mode (broker would be flooded with DELETE traffic
     * while the executor on its hart starves it). */
#ifndef MICROROS_NO_PUBLISH
    (void)rcl_node_fini(&node);
    (void)rclc_support_fini(&support);
#endif
}
#endif /* MICROROS_3NET && MICROROS_2EXEC_BC */

#if defined(MICROROS_3NET) && defined(MICROROS_2EXEC_BC) && defined(MICROROS_2EXEC_NORCLC)
/* Strip rclc / rmw entirely from the hart-1 side: bc_norclc just calls
 * run_graph_b and run_graph_c in a tight while-loop, no timers, no
 * executor, no broker handshake. Ratio 1:2 (dronet:mlp) approximates
 * the 20ms:10ms period ratio from the timer-driven version. If hart 1
 * still stalls during yolov8's run with this thread, the issue is
 * outside rclc — somewhere in the Zephyr SMP scheduler. If hart 1 runs
 * concurrently, the gap is squarely in rclc_executor_spin_some's
 * internal wait. */
static void bc_norclc_thread_fn(void *a, void *b, void *c) {
    ARG_UNUSED(a); ARG_UNUSED(b); ARG_UNUSED(c);
    printk("[bc_norclc] starting on hart %d (no rclc, direct dispatch, 1:2 b:c)\n",
           arch_proc_id());

    /* Let net_a (yolov8) proceed with its broker-handshake init. */
    atomic_set(&net_b_ready, 1);

    /* Wait for yolov8's broker handshake to complete (net_a sets
     * net_a_ready when its rclc init finishes). The broker is on
     * hart 1 with us; if we enter the tight loop now, we'll starve
     * the broker (priority 6 < ours at 1) and yolov8 will hang in
     * rclc_node_init. Yield until handshake is done. */
    while (!atomic_get(&net_a_ready)) {
        k_msleep(1);
    }
    printk("[bc_norclc] net_a_ready seen, entering tight loop hart=%d\n",
           arch_proc_id());

    const uint64_t b_max = (uint64_t)NET_A_MAX_ITERS;
    while (ctx_b.iter < b_max) {
        /* 1 dronet + 2 mlp per outer iteration. ctx_*.run_graph
         * already records each dispatch into ros_trace[]. */
        ctx_b.inst = ctx_b.iter;
        if (ctx_b.run_graph) ctx_b.run_graph();
        ctx_b.iter++;

        ctx_c.inst = ctx_c.iter;
        if (ctx_c.run_graph) ctx_c.run_graph();
        ctx_c.iter++;

        ctx_c.inst = ctx_c.iter;
        if (ctx_c.run_graph) ctx_c.run_graph();
        ctx_c.iter++;
    }
    atomic_set(&net_b_done, 1);

    printk("[bc_norclc] done b.iter=%llu c.iter=%llu\n",
           (unsigned long long)ctx_b.iter,
           (unsigned long long)ctx_c.iter);
}
#endif

#ifdef MICROROS_NO_MICROROS
/* Diagnostic mode: skip micro-ROS entirely. Two threads (one per net,
 * pinned to their respective harts), each driven by Zephyr k_msleep
 * ticks acting as the timer/scheduler. No broker, no transport, no
 * publish, no rclc executor. Tests whether the wedge is anywhere in
 * the micro-ROS stack vs. anything intrinsic to kernel/V-state on
 * hart 1. */
static void no_microros_thread_fn(void *arg1, void *arg2, void *arg3) {
    ARG_UNUSED(arg2); ARG_UNUSED(arg3);
    struct net_ctx *ctx = (struct net_ctx *)arg1;

    printk("[%s] no_microros: starting on hart %d, kind=%s\n",
           ctx->node_name, arch_proc_id(), ctx->kind_str);

    /* Net A waits for net B to finish its first (one-shot) dispatch
     * before exiting; mirrors broker-mode handshake ordering. */
    bool one_shot = (ctx->period_us == 0);
    if (one_shot) {
        ctx->inst = 0;
        if (ctx->run_graph) ctx->run_graph();
        ctx->iter = 1;
        atomic_set(&net_b_done, 1);
    } else {
        const uint64_t periodic_max_iters = ctx->target_iters;
        while (!atomic_get(&net_b_done) && ctx->iter < periodic_max_iters) {
            ctx->inst = ctx->iter;
            if (ctx->run_graph) ctx->run_graph();
            ctx->iter++;
            k_msleep((int)ctx->period_ms);
        }
    }

    printk("[%s] no_microros: done iters=%llu wall=%llu\n",
           ctx->node_name, (unsigned long long)ctx->iter,
           (unsigned long long)ctx->wall_cycles);
}
#endif /* MICROROS_NO_MICROROS */

/* Direct HTIF tohost-CSR writer that bypasses Zephyr's UART driver and
 * its console mutex. The default `printk` path blocks on htif_lock,
 * which the broker thread on the other hart holds for each HDLC
 * topic-emit frame; in a fault on hart 1 that yields a truncated dump.
 * Writing tohost directly is racy with broker output (the host UART
 * sees interleaved bytes) but all our characters reach stdout. */
extern volatile uint64_t tohost __attribute__((section(".htif")));

static inline void direct_htif_putc(char c)
{
	while (tohost != 0) {
		__asm__ volatile ("nop");
	}
	tohost = (((uint64_t)1) << 56) | (((uint64_t)1) << 48) | (uint64_t)(unsigned char)c;
}

static void direct_htif_puts(const char *s)
{
	while (*s) {
		direct_htif_putc(*s++);
	}
}

static void direct_htif_put_hex(unsigned long v)
{
	const char *digits = "0123456789abcdef";
	char buf[18];
	buf[0] = '0'; buf[1] = 'x';
	for (int i = 0; i < 16; i++) {
		buf[17 - i] = digits[v & 0xf];
		v >>= 4;
	}
	for (int i = 0; i < 18; i++) {
		direct_htif_putc(buf[i]);
	}
}

static void direct_htif_put_dec(unsigned long v)
{
	char buf[24];
	int len = 0;
	if (v == 0) {
		direct_htif_putc('0');
		return;
	}
	while (v) {
		buf[len++] = '0' + (v % 10);
		v /= 10;
	}
	while (len--) {
		direct_htif_putc(buf[len]);
	}
}

/* Custom fatal-error handler: dumps the full exception state via direct
 * HTIF writes, bypassing printk's lock so the broker's in-flight HDLC
 * frames don't starve the diagnostic. The default Zephyr dump runs
 * first (and truncates), but this re-emit gives us mepc/ra/regs. */
void k_sys_fatal_error_handler(unsigned int reason, const struct arch_esf *esf)
{
	/* Disable interrupts before anything else — an IPI between fault
	 * entry and our CSR reads will overwrite mcause/mtval/mepc. The
	 * v6 dump showed mcause=0x800...3 (M-mode software interrupt =
	 * IPI) instead of the actual load-fault mcause=5. */
	unsigned long mcause, mtval, mepc, mstatus;
	__asm__ volatile("csrci mstatus, 8" ::: "memory");
	__asm__ volatile("csrr %0, mcause"  : "=r"(mcause));
	__asm__ volatile("csrr %0, mtval"   : "=r"(mtval));
	__asm__ volatile("csrr %0, mepc"    : "=r"(mepc));
	__asm__ volatile("csrr %0, mstatus" : "=r"(mstatus));

	broker_quiesce();

	direct_htif_puts("\n=== HARNESS_FATAL_BEGIN hart=");
	direct_htif_put_dec((unsigned long)arch_proc_id());
	direct_htif_puts(" reason=");
	direct_htif_put_dec(reason);
	direct_htif_puts(" ===\n");
	/* Live CSRs (may have been overwritten by an IPI between Zephyr's
	 * fatal printer and our handler — see comment above). */
	direct_htif_puts("live: mcause="); direct_htif_put_hex(mcause);
	direct_htif_puts(" mtval="); direct_htif_put_hex(mtval);
	direct_htif_puts(" mepc="); direct_htif_put_hex(mepc);
	direct_htif_puts(" mstatus="); direct_htif_put_hex(mstatus);
	direct_htif_putc('\n');
	/* esf->mepc / esf->mstatus are saved by isr.S at trap entry — those
	 * reflect the ORIGINAL fault, not whatever IPI fired afterwards. */
	if (esf != NULL) {
		direct_htif_puts("esf:  mepc=");
		direct_htif_put_hex(esf->mepc);
		direct_htif_puts(" mstatus=");
		direct_htif_put_hex(esf->mstatus);
		direct_htif_putc('\n');
	}

	if (esf != NULL) {
		direct_htif_puts("a0="); direct_htif_put_hex(esf->a0);
		direct_htif_puts(" a1="); direct_htif_put_hex(esf->a1);
		direct_htif_puts(" a2="); direct_htif_put_hex(esf->a2);
		direct_htif_puts(" a3="); direct_htif_put_hex(esf->a3);
		direct_htif_putc('\n');
		direct_htif_puts("a4="); direct_htif_put_hex(esf->a4);
		direct_htif_puts(" a5="); direct_htif_put_hex(esf->a5);
		direct_htif_puts(" a6="); direct_htif_put_hex(esf->a6);
		direct_htif_puts(" a7="); direct_htif_put_hex(esf->a7);
		direct_htif_putc('\n');
		direct_htif_puts("t0="); direct_htif_put_hex(esf->t0);
		direct_htif_puts(" t1="); direct_htif_put_hex(esf->t1);
		direct_htif_puts(" t2="); direct_htif_put_hex(esf->t2);
		direct_htif_puts(" t3="); direct_htif_put_hex(esf->t3);
		direct_htif_putc('\n');
		direct_htif_puts("t4="); direct_htif_put_hex(esf->t4);
		direct_htif_puts(" t5="); direct_htif_put_hex(esf->t5);
		direct_htif_puts(" t6="); direct_htif_put_hex(esf->t6);
		direct_htif_puts(" ra="); direct_htif_put_hex(esf->ra);
		direct_htif_putc('\n');
	}

	/* Per-dispatch progress markers — id_pre is updated before the
	 * dispatch call, id_post after it returns. If pre==post the fault
	 * came from after the dispatch (e.g., trace_record path). If
	 * pre>post the fault is INSIDE that dispatch's kernel. */
	direct_htif_puts("net_a: dispatch_pre=");
	direct_htif_put_dec((unsigned long)(int)last_dispatch_id_a);
	direct_htif_puts(" dispatch_post=");
	direct_htif_put_dec((unsigned long)(int)last_dispatch_id_a_post);
	direct_htif_putc('\n');

	direct_htif_puts("net_b: dispatch_pre=");
	direct_htif_put_dec((unsigned long)(int)last_dispatch_id_b);
	direct_htif_puts(" dispatch_post=");
	direct_htif_put_dec((unsigned long)(int)last_dispatch_id_b_post);
	direct_htif_putc('\n');

	direct_htif_puts("net_b: input=");
	direct_htif_put_hex((unsigned long)last_dispatch_input_b);
	direct_htif_puts(" output=");
	direct_htif_put_hex((unsigned long)last_dispatch_output_b);
	direct_htif_puts(" pool=");
	direct_htif_put_hex((unsigned long)last_dispatch_pool_b);
	direct_htif_putc('\n');

	direct_htif_puts("net_b: s_b.input=");
	direct_htif_put_hex((unsigned long)MB_STATE_INPUT0(NET_B_NAME_UP, s_b));
	direct_htif_puts(" s_b.output=");
	direct_htif_put_hex((unsigned long)s_b.output);
	direct_htif_puts(" s_b.pool=");
	direct_htif_put_hex((unsigned long)s_b.pool);
	direct_htif_putc('\n');

	/* V CSR dump — V state corruption is a known failure mode here. If
	 * vstart != 0 at fault entry, the next vlse/vse will index off-base
	 * (matches the original mtval=0xcc747057 signature).
	 *
	 * In lazy V mode (CONFIG_RISCV_V_DECOUPLED_LAZY=y) MSTATUS.VS gets
	 * cleared on trap entry, so reading any V CSR (incl. vstart) raises
	 * an illegal-instruction fault. Re-enable V access via VS=CLEAN
	 * before the dump — we're past saving the fault context anyway,
	 * so dirtying VS is harmless. Bit 9 = MSTATUS.VS[0]; setting both
	 * VS bits ([10:9]) to 01 = CLEAN. */
	unsigned long vstart, vl, vtype, vcsr, vlenb;
	unsigned long ms_vs_clean = (1UL << 9);
	__asm__ volatile (".option push\n"
	                  ".option arch, +v\n"
	                  "csrs mstatus, %5\n"
	                  "csrr %0, vstart\n"
	                  "csrr %1, vl\n"
	                  "csrr %2, vtype\n"
	                  "csrr %3, vcsr\n"
	                  "csrr %4, vlenb\n"
	                  ".option pop"
	                  : "=r"(vstart), "=r"(vl), "=r"(vtype),
	                    "=r"(vcsr), "=r"(vlenb)
	                  : "r"(ms_vs_clean));
	direct_htif_puts("V: vstart=");
	direct_htif_put_hex(vstart);
	direct_htif_puts(" vl=");
	direct_htif_put_hex(vl);
	direct_htif_puts(" vtype=");
	direct_htif_put_hex(vtype);
	direct_htif_puts(" vcsr=");
	direct_htif_put_hex(vcsr);
	direct_htif_puts(" vlenb=");
	direct_htif_put_hex(vlenb);
	direct_htif_putc('\n');

	/* Stack snapshot — s1 (callee-saved) is reloaded from a stack slot
	 * before the faulting `lb`. Dumping the saved frame may reveal a
	 * stack-spill corruption (somebody else wrote into yolov8's stack). */
	if (esf != NULL) {
		uintptr_t sp = (uintptr_t)esf + sizeof(struct arch_esf);
		direct_htif_puts("sp=");
		direct_htif_put_hex(sp);
		direct_htif_putc('\n');
		const unsigned long *stk = (const unsigned long *)sp;
		for (int row = 0; row < 16; row++) {
			direct_htif_puts("sp+");
			direct_htif_put_hex((unsigned long)(row * 32));
			direct_htif_puts(": ");
			for (int col = 0; col < 4; col++) {
				direct_htif_put_hex(stk[row * 4 + col]);
				direct_htif_putc(' ');
			}
			direct_htif_putc('\n');
		}
	}

	direct_htif_puts("=== HARNESS_FATAL_END ===\n");
	/* vsros_sweep fig510: end the run with a failing HTIF exit (code 3) instead of hanging to the runner timeout (as the
	 * A28 walker FATAL path does); FireSim then reports FAILED. */
	while (tohost != 0) { }
	tohost = ((uint64_t)3 << 1) | 1;
	for (;;) {
		__asm__ volatile ("wfi");
	}
}

/* Reject pointers that aren't in the kernel image's .rodata range. The
 * wild write in the 3-network build leaves slot[1].net at e.g. 0x8b1 —
 * dereferencing that in printk("%s") wedges HTIF and the whole dump
 * stalls. Anything outside [0x80000000, 0x90000000) is by definition not
 * a string literal in our image. */
static inline bool is_rodata_str(const char *p) {
    uintptr_t a = (uintptr_t)p;
    return a >= 0x80000000UL && a < 0x90000000UL;
}

/* Returns the number of CSV rows actually printed, so the integrity audit
 * can compare it against what the networks say they dispatched. */
static int emit_trace_block(void) {
    /* atomic_inc() in trace_record() returns the PRE-increment value and
     * always increments, so ros_trace_count is the number of records the run
     * ATTEMPTED -- including the ones that were dropped for want of a slot.
     * Read it before clamping: the difference is the overflow, and it was
     * being thrown away here. */
    const int attempted = atomic_get(&ros_trace_count);
    int n = attempted;
    if (n > ROS_TRACE_MAX) n = ROS_TRACE_MAX;
    const int dropped = attempted - n;
    /* Count entries that lack the magic — those were never written by
     * trace_record or were clobbered by some other code writing to the
     * same memory.  Reports separately from skipped-due-to-bad-strings. */
    int no_magic = 0;
    for (int i = 0; i < n; i++) {
        if (ros_trace[i].magic != ROS_TRACE_MAGIC) no_magic++;
    }
    printk("=== TRACE_MAGIC_AUDIT: %d/%d slots missing ROS_TRACE_MAGIC ===\n",
           no_magic, n);
    /* Printed BEFORE the CSV block on purpose: if the job times out mid-dump
     * (which is how the cfg3xF/cfg3xG register dumps were lost) the capacity
     * verdict is still in the uartlog. */
    printk("=== MODELBLASTER_TRACE_CAPACITY: attempted=%d capacity=%d "
           "slots_used=%d dropped=%d ===\n",
           attempted, (int)ROS_TRACE_MAX, n, dropped);
    if (dropped > 0) {
        /* Unmissable, and deliberately phrased so no reader can mistake it
         * for a warning. A truncated trace means the makespan read off it is
         * a lower bound on a run that did more work than it recorded. */
        printk("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
        printk("!!! MODELBLASTER_ROS_TRACE_OVERFLOW: %d of %d dispatch "
               "records LOST (ROS_TRACE_MAX=%d). THIS RUN IS INVALID -- "
               "rebuild with a larger -DROS_TRACE_MAX. !!!\n",
               dropped, attempted, (int)ROS_TRACE_MAX);
        printk("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    }
#if defined(MICROROS_COMPACT_TRACE)
    /* vsros fig510 compact trace (coordinator [D]): the per-entry HTIF dump prints at ~1.7 lines/s wall on the FireSim U250,
     * so a trace > ~15k rows outlasts the run timeout. One line per (network, instance) [n rows, first start, last end],
     * then the aperiodic networks' rows in full (MICROROS_COMPACT_APER: colon list). Printed after the run; timing unchanged. */
    {
#define CMP_STR_(x) #x
#define CMP_STR(x) CMP_STR_(x)
#ifdef MICROROS_COMPACT_APER
        static const char cmp_aper[] = ":" CMP_STR(MICROROS_COMPACT_APER) ":";
#else
        static const char cmp_aper[] = "::";
#endif
#define CMP_MAXNET 16
        static const char *cnet[CMP_MAXNET]; static int cmaxi[CMP_MAXNET], cbase[CMP_MAXNET]; int nn_ = 0;
        static uint64_t cfirst[ROS_TRACE_MAX], clast[ROS_TRACE_MAX]; static int ccnt[ROS_TRACE_MAX];
        for (int i = 0; i < n; i++) {
            struct ros_trace_slot *s = &ros_trace[i]; int k_;
            if (s->magic != ROS_TRACE_MAGIC || !is_rodata_str(s->net)) continue;
            for (k_ = 0; k_ < nn_; k_++) if (cnet[k_] == s->net || !strcmp(cnet[k_], s->net)) break;
            if (k_ == nn_ && nn_ < CMP_MAXNET) { cnet[nn_] = s->net; cmaxi[nn_] = -1; nn_++; }
            if (k_ < CMP_MAXNET && s->instance > cmaxi[k_]) cmaxi[k_] = s->instance;
        }
        int tot_ = 0; for (int k_ = 0; k_ < nn_; k_++) { cbase[k_] = tot_; tot_ += cmaxi[k_] + 1; }
        for (int j = 0; j < tot_ && j < ROS_TRACE_MAX; j++) { cfirst[j] = UINT64_MAX; clast[j] = 0; ccnt[j] = 0; }
        for (int i = 0; i < n; i++) {
            struct ros_trace_slot *s = &ros_trace[i]; int k_;
            if (s->magic != ROS_TRACE_MAGIC || !is_rodata_str(s->net)) continue;
            for (k_ = 0; k_ < nn_; k_++) if (cnet[k_] == s->net || !strcmp(cnet[k_], s->net)) break;
            if (k_ >= nn_) continue;
            int j = cbase[k_] + s->instance; if (j >= ROS_TRACE_MAX) continue;
            ccnt[j]++; if (s->start_cycles < cfirst[j]) cfirst[j] = s->start_cycles; if (s->end_cycles > clast[j]) clast[j] = s->end_cycles;
        }
        printk("=== MODELBLASTER_ROS_TRACE_COMPACT_BEGIN ===\n");
        printk("inst,network,instance,n_rows,first_start_cycles,last_end_cycles\n");
        for (int k_ = 0; k_ < nn_; k_++)
            for (int q_ = 0; q_ <= cmaxi[k_]; q_++) {
                int j = cbase[k_] + q_; if (j >= ROS_TRACE_MAX || !ccnt[j]) continue;
                printk("inst,%s,%d,%d,%llu,%llu\n", cnet[k_], q_, ccnt[j], (unsigned long long)cfirst[j], (unsigned long long)clast[j]);
            }
        printk("=== MODELBLASTER_ROS_TRACE_COMPACT_END ===\n");
    }
#endif
    printk("=== MODELBLASTER_ROS_TRACE_BEGIN ===\n");
    printk("entry_id,network,instance,dispatch_id,op,name,kind,hart,start_cycles,end_cycles\n");
    int skipped = 0;
    int emitted = 0;
    for (int i = 0; i < n; i++) {
        struct ros_trace_slot *s = &ros_trace[i];
        if (s->magic != ROS_TRACE_MAGIC ||
            !is_rodata_str(s->net) || !is_rodata_str(s->kind)) {
            skipped++;
            continue;
        }
#if defined(MICROROS_COMPACT_TRACE) && !defined(MICROROS_COMPACT_KEEP_FULL)
        {   /* compact mode: full rows only for the aperiodic networks */
            char key_[72]; snprintk(key_, sizeof(key_), ":%s:", s->net);
            if (!strstr(cmp_aper_g, key_)) { emitted++; continue; }
        }
#endif
        printk("%d,%s,%d,%d,,,%s,%d,%llu,%llu\n",
               i, s->net, s->instance, s->dispatch_id,
               s->kind, s->hart,
               (unsigned long long)s->start_cycles,
               (unsigned long long)s->end_cycles);
        emitted++;
    }
    /* The `skipped=%d corrupted` prefix is what collect.py:74 and
     * gantt_microros.py:142 regex on -- extended, never reshaped. */
    printk("=== MODELBLASTER_ROS_TRACE_END (skipped=%d corrupted, "
           "dropped=%d overflow, emitted=%d) ===\n", skipped, dropped, emitted);
    return emitted;
}

/* ---- end-of-run integrity audit -------------------------------------
 *
 * The one line that makes a short trace impossible to mistake for a good one:
 * each network reports its own completed instance count, which times its
 * OP_COUNT is exactly how many rows it must have contributed. Three failure
 * modes that all used to read as success now each produce a distinct banner
 * plus a single machine-readable verdict a collector can gate on.
 *
 * This runs AFTER the dispatch loops have finished, so it costs the
 * measurement nothing. */
static void emit_integrity_audit(struct net_ctx *const *nets, int n_nets,
                                 int rows_emitted)
{
    const int attempted = atomic_get(&ros_trace_count);
    const int dropped   = attempted > ROS_TRACE_MAX
                              ? attempted - ROS_TRACE_MAX : 0;
    const int initfail  = atomic_get(&net_init_failures);
    uint64_t expected = 0;
    int zero_iters = 0, short_nets = 0;

    printk("=== MODELBLASTER_NET_AUDIT_BEGIN ===\n");
    printk("net_audit,network,hart,iters,target_iters,op_count,expected_rows\n");
    for (int i = 0; i < n_nets; i++) {
        const struct net_ctx *c = nets[i];
        if (c == NULL) {
            continue;
        }
        uint64_t rows = c->iter * (uint64_t)c->op_count;
        expected += rows;
        printk("net_audit,%s,%d,%llu,%llu,%d,%llu\n",
               c->node_name, c->cpu,
               (unsigned long long)c->iter,
               (unsigned long long)c->target_iters,
               c->op_count, (unsigned long long)rows);
        if (c->iter == 0) {
            zero_iters++;
            printk("!!! MODELBLASTER_NET_ZERO_ITERS: %s completed ZERO "
                   "instances -- it is absent from the trace !!!\n",
                   c->node_name);
        } else if (c->iter < c->target_iters) {
            short_nets++;
        }
    }
    printk("=== MODELBLASTER_NET_AUDIT_END ===\n");

    /* expected counts only COMPLETED instances, so rows_emitted should match
     * it exactly in a healthy run; a partially-executed final instance can
     * leave rows_emitted slightly HIGHER, which is benign. Lower is not. */
    const bool rows_lost = (uint64_t)rows_emitted < expected;
    const bool ok = (dropped == 0) && (initfail == 0) && (zero_iters == 0)
                    && !rows_lost;

    printk("=== MODELBLASTER_TRACE_VERDICT: %s expected_rows=%llu "
           "attempted=%d emitted=%d dropped=%d init_failures=%d "
           "zero_iter_nets=%d short_nets=%d ===\n",
           ok ? "OK" : "INVALID",
           (unsigned long long)expected, attempted, rows_emitted,
           dropped, initfail, zero_iters, short_nets);
    if (!ok) {
        printk("!!! MODELBLASTER_RUN_INVALID: do not use this trace as a "
               "baseline (overflow=%d init_failures=%d zero_iter_nets=%d "
               "rows_lost=%d) !!!\n",
               dropped, initfail, zero_iters, rows_lost ? 1 : 0);
    }
}

int main(void) {
    printk("*** microros_demo boot: " NET_A_NAME " on hart %d ("
           STR(NET_A_BACKEND) "), " NET_B_NAME " on hart %d ("
           STR(NET_B_BACKEND) ")"
#ifdef MICROROS_3NET
           ", " NET_C_NAME " on hart %d (" STR(NET_C_BACKEND) ")"
#endif
           " ***\n",
           NET_A_HART, NET_B_HART
#ifdef MICROROS_3NET
           , NET_C_HART
#endif
           );

    MB_BIND_TEST_INPUTS(NET_A_NAME_UP, s_a);
    s_a.output = out_a;
    s_a.pool   = NULL;
    MB_BIND_TEST_INPUTS(NET_B_NAME_UP, s_b);
    s_b.output = out_b;
    s_b.pool   = NULL;
#ifdef MICROROS_3NET
    MB_BIND_TEST_INPUTS(NET_C_NAME_UP, s_c);
    s_c.output = out_c;
    s_c.pool   = NULL;
#endif

    ctx_a.session_idx = 0;
    ctx_a.cpu         = NET_A_HART;
    ctx_a.node_name   = NET_A_NAME;
    ctx_a.done_topic  = "/" NET_A_NAME "/done";
    ctx_a.kind_str    = STR(NET_A_BACKEND);
    ctx_a.run_graph   = run_graph_a;
    ctx_a.period_ms   = NET_A_PERIOD_MS;
    ctx_a.period_us   = NET_A_PERIOD_US;
    ctx_a.idx         = 0;
    ctx_a.target_iters = (NET_A_INSTANCES > 0) ? (uint64_t)NET_A_INSTANCES : 1ULL;
    ctx_a.op_count    = (int)OP_COUNT(NET_A_NAME_UP);

    ctx_b.session_idx = 1;
    ctx_b.cpu         = NET_B_HART;
    ctx_b.node_name   = NET_B_NAME;
    ctx_b.done_topic  = "/" NET_B_NAME "/done";
    ctx_b.kind_str    = STR(NET_B_BACKEND);
    ctx_b.run_graph   = run_graph_b;
    ctx_b.period_ms   = NET_B_PERIOD_MS;
    ctx_b.period_us   = NET_B_PERIOD_US;
    ctx_b.idx         = 1;
    ctx_b.target_iters = (NET_B_INSTANCES > 0) ? (uint64_t)NET_B_INSTANCES : 1ULL;
    ctx_b.op_count    = (int)OP_COUNT(NET_B_NAME_UP);

#ifdef MICROROS_3NET
    ctx_c.session_idx = 2;
    ctx_c.cpu         = NET_C_HART;
    ctx_c.node_name   = NET_C_NAME;
    ctx_c.done_topic  = "/" NET_C_NAME "/done";
    ctx_c.kind_str    = STR(NET_C_BACKEND);
    ctx_c.run_graph   = run_graph_c;
    ctx_c.period_ms   = NET_C_PERIOD_MS;
    ctx_c.period_us   = NET_C_PERIOD_US;
    ctx_c.idx         = 2;
    ctx_c.target_iters = (NET_C_INSTANCES > 0) ? (uint64_t)NET_C_INSTANCES : 1ULL;
    ctx_c.op_count    = (int)OP_COUNT(NET_C_NAME_UP);
#endif

#ifdef MICROROS_NET_TABLE
    MB_NET_TABLE_INIT;
    printk("*** microros_demo: %d networks (NET_TABLE path, "
           "ROS_TRACE_MAX=%d) ***\n", (int)MB_NET_COUNT, (int)ROS_TRACE_MAX);
    if (!mb_build_groups()) {
        printk("*** microros_demo ABORT: inexpressible configuration ***\n");
        sys_reboot(SYS_REBOOT_COLD);
        return 0;
    }
#endif

#if MICROROS_HAS_EDGE
    {
        struct net_ctx *nets[3];
        nets[0] = &ctx_a;
        nets[1] = &ctx_b;
#ifdef MICROROS_3NET
        nets[2] = &ctx_c;
#else
        nets[2] = NULL;
#endif
#if defined(MICROROS_NET_EDGE)
        nets[0] = &mb_ctx[0]; nets[1] = &mb_ctx[1]; nets[2] = (MB_NET_COUNT > 2) ? &mb_ctx[2] : NULL;
#endif
#if defined(MICROROS_NET_EDGES)
        (void)nets;
        s_edge_topic = mb_ctx[mb_edges_from[0]].done_topic;
        for (int k = 0; k < MICROROS_NET_EDGES; k++) {
            mb_ctx[mb_edges_to[k]].target_iters = mb_ctx[mb_edges_from[k]].target_iters;
            printk("*** edge %d: %s -> %s (mode %d, topic %s, %llu instances) ***\n", k, mb_ctx[mb_edges_from[k]].node_name,
                   mb_ctx[mb_edges_to[k]].node_name, (int)MICROROS_EDGE_MODE, mb_ctx[mb_edges_from[k]].done_topic,
                   (unsigned long long)mb_ctx[mb_edges_to[k]].target_iters);
        }
#else
        s_edge_topic = nets[MICROROS_EDGE_FROM]->done_topic;
        /* A chained consumer runs once per producer instance, never more. */
        nets[MICROROS_EDGE_TO]->target_iters =
            nets[MICROROS_EDGE_FROM]->target_iters;
#if MICROROS_EDGE_MODE == 1
        k_sem_init(&edge_sem, 0, EDGE_RING_LEN);
#endif
        printk("*** edge: %s -> %s (mode %d, topic %s, %llu instances) ***\n",
               nets[MICROROS_EDGE_FROM]->node_name,
               nets[MICROROS_EDGE_TO]->node_name,
               (int)MICROROS_EDGE_MODE, s_edge_topic,
               (unsigned long long)nets[MICROROS_EDGE_TO]->target_iters);
#endif
    }
#endif

    global_t0 = (uint64_t)k_cycle_get_64();

#if !defined(MICROROS_NO_BROKER) && !defined(MICROROS_NO_MICROROS)
    broker_start_pinned(MICROROS_BROKER_HART);
#endif

    /* K_FP_REGS opts the thread into FPU/vector register save+restore on
     * context switch. Without it, picolibc's RVV-vectorized memcpy
     * inside the model kernels writes to base + stale-vstart * elem,
     * faulting with mcause=6 misaligned-store as soon as the second
     * thread runs. */
#if defined(MICROROS_NET_TABLE)
    /* One thread per hart group, pinned, started in bring-up order. */
    for (int g = 0; g < mb_n_groups; g++) {
        k_tid_t tid = k_thread_create(
            &mb_threads[g], mb_stacks[g], K_THREAD_STACK_SIZEOF(mb_stacks[g]),
            mb_hart_thread_fn, &mb_groups[g], NULL, NULL,
            K_PRIO_PREEMPT(1), K_FP_REGS, K_FOREVER);
        k_thread_name_set(tid, mb_groups[g].node_name);
        k_thread_cpu_pin(tid, mb_groups[g].hart);
        k_thread_start(tid);
    }
    for (int g = 0; g < mb_n_groups; g++) {
        k_thread_join(&mb_threads[g], K_FOREVER);
    }
#ifdef MB_SPIN_STATS
    printk("=== UROS_SPIN_STATS_BEGIN mode=%s ticks_per_sec=%d ===\n",
#ifdef MICROROS_SPIN_TUNED
           "tuned",
#else
           "as_deployed",
#endif
           (int)CONFIG_SYS_CLOCK_TICKS_PER_SEC);
    printk("spin,group,hart,iters,cyc_loop,mtime_loop_us,cyc_spin,cyc_other,cyc_sleep,spin_max,sleep_max,cb_n,cb_cyc,"
           "bench_n,bench_spin_cyc,bench_spin_min,bench_clk_n,bench_clk_cyc\n");
    for (int g = 0; g < mb_n_groups; g++) {
        const struct mb_hart_group *gr = &mb_groups[g];
        const struct mb_spin_stats *s = &mb_sstats[gr->session_idx];
        uint64_t cbn = 0, cbc = 0;
        for (int i = 0; i < gr->n_nets; i++) {
            cbn += mb_cb_n[gr->net[i]];
            cbc += mb_cb_cyc[gr->net[i]];
        }
        printk("spin,%s,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
               gr->node_name, gr->hart, (unsigned long long)s->iters, (unsigned long long)s->cyc_loop,
               (unsigned long long)s->mtime_loop_us, (unsigned long long)s->cyc_spin,
               (unsigned long long)s->cyc_other, (unsigned long long)s->cyc_sleep,
               (unsigned long long)s->spin_max, (unsigned long long)s->sleep_max,
               (unsigned long long)cbn, (unsigned long long)cbc, (unsigned long long)s->bench_n,
               (unsigned long long)s->bench_spin_cyc, (unsigned long long)s->bench_spin_min,
               (unsigned long long)s->bench_clk_n, (unsigned long long)s->bench_clk_cyc);
    }
    printk("=== UROS_SPIN_STATS_END ===\n");
#endif
#elif defined(MICROROS_SINGLE_EXECUTOR)
    k_tid_t tid_se = k_thread_create(
        &thread_a, stack_a, K_THREAD_STACK_SIZEOF(stack_a),
        single_executor_thread_fn, NULL, NULL, NULL,
        K_PRIO_PREEMPT(1), K_FP_REGS, K_FOREVER);
    k_thread_name_set(tid_se, "single_exec");
    /* Pin to NET_B_HART — that's where the rvv-on-h1 wedge has been
     * observed. If the wedge persists with both nets here under one
     * executor, the cause is independent of cross-thread/cross-hart
     * RMW interaction. */
    k_thread_cpu_pin(tid_se, NET_B_HART);
    k_thread_start(tid_se);
    k_thread_join(tid_se, K_FOREVER);
#elif defined(MICROROS_NO_MICROROS)
    k_tid_t tid_a = k_thread_create(
        &thread_a, stack_a, K_THREAD_STACK_SIZEOF(stack_a),
        no_microros_thread_fn, &ctx_a, NULL, NULL,
        K_PRIO_PREEMPT(1), K_FP_REGS, K_FOREVER);
    k_thread_name_set(tid_a, NET_A_NAME);
    k_thread_cpu_pin(tid_a, ctx_a.cpu);

    k_tid_t tid_b = k_thread_create(
        &thread_b, stack_b, K_THREAD_STACK_SIZEOF(stack_b),
        no_microros_thread_fn, &ctx_b, NULL, NULL,
        K_PRIO_PREEMPT(1), K_FP_REGS, K_FOREVER);
    k_thread_name_set(tid_b, NET_B_NAME);
    k_thread_cpu_pin(tid_b, ctx_b.cpu);

#ifdef MICROROS_3NET
    k_tid_t tid_c = k_thread_create(
        &thread_c, stack_c, K_THREAD_STACK_SIZEOF(stack_c),
        no_microros_thread_fn, &ctx_c, NULL, NULL,
        K_PRIO_PREEMPT(1), K_FP_REGS, K_FOREVER);
    k_thread_name_set(tid_c, NET_C_NAME);
    k_thread_cpu_pin(tid_c, ctx_c.cpu);
#endif

    k_thread_start(tid_a);
    k_thread_start(tid_b);
#ifdef MICROROS_3NET
    k_thread_start(tid_c);
#endif
    k_thread_join(tid_a, K_FOREVER);
    k_thread_join(tid_b, K_FOREVER);
#ifdef MICROROS_3NET
    k_thread_join(tid_c, K_FOREVER);
#endif
#elif defined(MICROROS_3NET) && defined(MICROROS_2EXEC_BC)
    /* 2-executor mode: tid_a runs yolov8 on hart 0 (normal path), and
     * a single tid_bc runs both dronet and mlp on hart 1 via one
     * rclc_executor with two timers.  Compared to plain 3-net Config B,
     * this collapses two same-hart Zephyr threads + two separate
     * executors into one of each. */
    k_tid_t tid_a = k_thread_create(
        &thread_a, stack_a, K_THREAD_STACK_SIZEOF(stack_a),
        node_thread_fn, &ctx_a, NULL, NULL,
        K_PRIO_PREEMPT(1), K_FP_REGS, K_FOREVER);
    k_thread_name_set(tid_a, NET_A_NAME);
    k_thread_cpu_pin(tid_a, ctx_a.cpu);

    /* Reuse stack_b for the combined thread. */
    k_tid_t tid_bc = k_thread_create(
        &thread_b, stack_b, K_THREAD_STACK_SIZEOF(stack_b),
#ifdef MICROROS_2EXEC_NORCLC
        bc_norclc_thread_fn,
#else
        bc_executor_thread_fn,
#endif
        NULL, NULL, NULL,
        K_PRIO_PREEMPT(1), K_FP_REGS, K_FOREVER);
    k_thread_name_set(tid_bc,
#ifdef MICROROS_2EXEC_NORCLC
                      "bc_norclc"
#else
                      "bc_exec"
#endif
                      );
    k_thread_cpu_pin(tid_bc, ctx_b.cpu);

    k_thread_start(tid_a);
    k_thread_start(tid_bc);
    k_thread_join(tid_a, K_FOREVER);
    k_thread_join(tid_bc, K_FOREVER);
#else
    k_tid_t tid_a = k_thread_create(
        &thread_a, stack_a, K_THREAD_STACK_SIZEOF(stack_a),
        node_thread_fn, &ctx_a, NULL, NULL,
        K_PRIO_PREEMPT(1), K_FP_REGS, K_FOREVER);
    k_thread_name_set(tid_a, NET_A_NAME);
    k_thread_cpu_pin(tid_a, ctx_a.cpu);

    k_tid_t tid_b = k_thread_create(
        &thread_b, stack_b, K_THREAD_STACK_SIZEOF(stack_b),
        node_thread_fn, &ctx_b, NULL, NULL,
        K_PRIO_PREEMPT(1), K_FP_REGS, K_FOREVER);
    k_thread_name_set(tid_b, NET_B_NAME);
    k_thread_cpu_pin(tid_b, ctx_b.cpu);

#ifdef MICROROS_3NET
    /* MICROROS_NO_FPREGS_C: drop K_FP_REGS from the mlp_control thread.
     * Test for the Config-B hart-1 idle gap — see if 2 K_FP_REGS threads
     * sharing a hart is what blocks scheduling vs 1. We expect mlp's
     * fp32 ops to V-fault without it, but the gap dynamics on hart 1
     * are visible long before any mlp dispatch fires. */
    k_tid_t tid_c = k_thread_create(
        &thread_c, stack_c, K_THREAD_STACK_SIZEOF(stack_c),
        node_thread_fn, &ctx_c, NULL, NULL,
        K_PRIO_PREEMPT(1),
#ifdef MICROROS_NO_FPREGS_C
        0,
#else
        K_FP_REGS,
#endif
        K_FOREVER);
    k_thread_name_set(tid_c, NET_C_NAME);
    k_thread_cpu_pin(tid_c, ctx_c.cpu);
#endif

    k_thread_start(tid_a);
    k_thread_start(tid_b);
#ifdef MICROROS_3NET
    k_thread_start(tid_c);
#endif

    k_thread_join(tid_a, K_FOREVER);
    k_thread_join(tid_b, K_FOREVER);
#ifdef MICROROS_3NET
    k_thread_join(tid_c, K_FOREVER);
#endif
#endif

    printk("*** microros_demo exit ***\n");
#if !defined(MICROROS_NO_BROKER) && !defined(MICROROS_NO_MICROROS)
    /* Silence the broker before the trace dump — otherwise its printks
     * interleave byte-for-byte with the CSV stream over HTIF and the
     * trace comes out garbled. */
    broker_quiesce();
#endif
#ifndef MICROROS_SKIP_TRACE
    {
        int rows = emit_trace_block();
        struct net_ctx *const audit_nets[] = {
#ifdef MICROROS_NET_TABLE
            MB_NET_AUDIT_LIST
#else
            &ctx_a, &ctx_b,
#ifdef MICROROS_3NET
            &ctx_c,
#endif
#endif
        };
        emit_integrity_audit(audit_nets,
                             (int)(sizeof(audit_nets) / sizeof(audit_nets[0])),
                             rows);
    }
#endif
#if MICROROS_HAS_EDGE
    printk("=== MODELBLASTER_EDGE_AUDIT: mode=%d signals=%d runs=%d lost=%d ===\n",
           (int)MICROROS_EDGE_MODE, (int)atomic_get(&edge_signals),
           (int)atomic_get(&edge_runs), (int)atomic_get(&edge_lost));
#endif
#ifdef MICROROS_NET_TABLE
    for (int i = 0; i < MB_NET_COUNT; i++) {
        printk("=== MODELBLASTER_WALL_CYCLES [%s] === %llu\n",
               mb_ctx[i].node_name,
               (unsigned long long)mb_ctx[i].wall_cycles);
    }
#else
    printk("=== MODELBLASTER_WALL_CYCLES [" NET_A_NAME "] === %llu\n",
           (unsigned long long)ctx_a.wall_cycles);
    printk("=== MODELBLASTER_WALL_CYCLES [" NET_B_NAME "] === %llu\n",
           (unsigned long long)ctx_b.wall_cycles);
#ifdef MICROROS_3NET
    printk("=== MODELBLASTER_WALL_CYCLES [" NET_C_NAME "] === %llu\n",
           (unsigned long long)ctx_c.wall_cycles);
#endif
#endif /* MICROROS_NET_TABLE */
    sys_reboot(SYS_REBOOT_COLD);
    return 0;
}
