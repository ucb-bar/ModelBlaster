/* mb_interp_mm.c -- the legacy interpreter walker: multi-model XPU-RT walker of the plan interpreter (`mb-interp mm`;
 * its successor is the canonical walker, XPU-RT runtime/walker).
 *
 * One process runs several models (nodes) from a static XPU-RT table. Design: /scratch2/dima/k3_mmrt/DESIGN.md.
 *
 *   mb-interp mm --models MODELS.txt --tables T1.txt[,T2.txt...] --out OUTPREFIX [--fifo PRIO] [--shed 0|1]
 *           [--spin-us 20] [--team-spin-us 200] [--grace-s 5] [--optime] [--units]
 *
 * MODELS.txt, one model per line (paths relative to the working directory):
 *   model NAME run   ATTN ROWQ PLAN_PREFIX INPUT.bin
 *   model NAME ddpm  ATTN ROWQ PLAN_PREFIX WIN.bin SCHED.bin TEMB.bin
 *   model NAME chunk ATTN ROWQ VISION_PREFIX PREFIX_PREFIX STEP_PREFIX OBS.bin TEMB.bin STEPS
 *   dc NAME MODE [OPS]   (vsros_sweep A43a) model NAME's A100 copy is prepared with --dc MODE (16: W8A16 direct
 *                        convs, A100 only) and, with OPS ("i,j,..."), only on those linear op indices (--dc-ops);
 *                        the model is pinned to the A100: every entry of it must be an A100 entry with IMPL 1
 *   args NAME COPIES TOK... (A43d) mb-interp flags for one model's preparation only: COPIES is any of X, A, D (the
 *                        --dc-mix dc copy) or '*'; the tokens are put before the command line when that copy is
 *                        prepared (first match wins) and the command-line flags are restored after. Only for flags that
 *                        take effect at preparation (state captured in the prepared ops); a flag the kernels read at
 *                        run time would leak into every model and is not selectable per model this way.
 * (PLAN_PREFIX.plan / .wblob / .cblob). Every model is loaded once; its graphs are prepared once per core kind that
 * a table uses (X100 and/or A100), the two op arrays sharing the graph's tensors.
 *
 * A job of a model is a flat list of units (one IR op, or a host glue step); a dispatch (table entry) runs a unit
 * range [u0, u1) on a CPU set. `--units` prints the unit list with the cut safety of every boundary (UNIT lines);
 * `--optime` accumulates the time of every unit over all runs (OPTIME lines), for the group cuts.
 *
 * TABLE format (text, '#' comments):
 *   MMTABLE 1
 *   hyper_ms H  epochs E  warm W  dur_s D        (H = 0: no gates, epochs run back to back; D > 0: stop at t0 + D)
 *   nodes N, then N x: node NAME MODEL PERIOD_MS DEADLINE_MS
 *   jobs J
 *   entries M, then M x:
 *     e ID NODE INST GROUP JOB U0 U1 START_MS DUR_MS REM_MS REL_MS DL_MS ROOT NCPU CPU... NPRED [PRED EOFF]...
 *   lists L, then L x: l HART N ENTRY_ID ...       (per-hart order; an entry appears in the list of each of its
 *                                                   CPUs: the lowest CPU is the master, the others are helpers)
 * --dc-mix 1 (A43c, default 0, not adopted: needs its own amendment): a dc model gets a third prepared copy, A100
 *   int8 (slot 1) next to A100 dc (slot 2); IMPL 0 A100 entries run slot 1, IMPL 1 entries slot 2, X100 entries slot 0,
 *   so int8 / dc hand-offs inside a job become possible; cut safety then also covers every direct-conv chain of the dc
 *   copy (k3_dc_span: skipped stem transposes, im2col / quantize, the fused activation, catn written in place, C2f
 *   slices and readers of the catn buffer). With 0, everything is exactly as without the flag.
 * MMTABLE 3 (vsros_sweep A43a): as 2, plus one field IMPL after each entry's preds (0 = the default path, 1 = the
 *   model's dc copy); IMPL 1 only on A100 entries of a model with a dc line; a dc model's entries are all IMPL 1
 *   (one implementation per job: no int8 / dc16 hand-offs inside a job). Versions 1 and 2 stay valid (IMPL 0).
 * MMTABLE 2 (vsros_sweep A16a, S8 / S8c priority lanes): node lines carry a fifth field LANE (0 = the hart's shared
 *   walker; > 0 = the node's entries run on CPU hart h's lane walker, one more SCHED_FIFO level than the shared
 *   walker under --fifo, --lane-boost B). A lane list is written `l 32+h` (h = 0-15, CPU harts only; accelerator
 *   proxy harts have no lane walker); the A16a tables as deployed on the K3 wrote `l 16+h`, which is still read as
 *   a lane list when its entries belong to lane nodes. Lane lists hold only width-1 entries of lane nodes (S8c:
 *   single hart, no gang); cross-walker edges use the same done stamps and futex wakes (waiter mask bit = walker
 *   slot). Walker slots: 0-23 the harts (16-23 proxy harts), MM_MAXH + h = CPU hart h's lane walker. A version-1
 *   table runs exactly as before (no lane walkers).
 * Output: OUTPREFIX.<table index>.csv (one row per entry and epoch), OUTPREFIX.<i>.stat0/.stat1 (/proc/stat at the
 * start and end of the measured window), RESULT / MMSTAT lines on stdout.
 *
 * Kernel kinds (2026-11-28, VENTUNO Q port). A hart's kind decides which implementation of a unit it runs:
 *   CPU kinds 0 / 1    k3ir graphs (ModelBlaster IR ops; reference kernels off the K3, RVV/IME kernels on it).
 *                      --platform k3 (default): harts 0-7 X100 (kind 0), 8-15 A100 (kind 1).
 *                      --platform vq (QCS8275): harts 0-3 Cortex-A78C (kind 0), 4-7 Cortex-A55 (kind 1).
 *   accelerator kinds  proxy harts: one walker thread per accelerator lane, placed on a host CPU (--proxy-cpu
 *                      H:C,...; default 16:3,17:2,18:1), that issues the lane's units and blocks until they finish.
 *                      hart 16, 17, 19-23 = HTP lanes (kind H), hart 18 = GPU (kind G); lanes without a
 *                      --proxy-cpu entry float. Units are QNN context graphs
 *                      (xk_qnn.c, built with -DXK_QNN); NEON / OpenCL / HVX ModelBlaster kernels plug in as further
 *                      unit types with the same walker, tables and teams.
 * A table node names a model; an entry resolves it per kind as MODEL@K (K = X/A on the K3, B/L/H/G on the VENTUNO)
 * if such a model is loaded, else MODEL. QNN models (lines after the k3ir forms above):
 *   model NAME qrun  BE PRIO CTX[,CTX...] INPUTS.txt      segments in order; IO bound by tensor name to host
 *                                                         buffers (a segment's output is the next one's input)
 *   model NAME qddpm BE PRIO CTX WIN.bin SCHED.bin TEMB.bin   diffusion student: per step the host DDPM glue of
 *                                                         the k3ir ddpm model around one graph execute (x, temb, cond)
 *   model NAME qseq  BE PRIO CTX[,CTX...] ORDER           latency-only sequence (zero inputs), ORDER = 0,1,2,2,...
 *   model NAME ort   ONNX INPUT.raw                       ONNX Runtime CPU session, one inference per job (-DXK_ORT;
 *                                                         vsros_sweep A10: the A7 runtime of the mlp_control rungs)
 * BE = htp | gpu; PRIO = QNN context priority (0 low, 100 normal, 200 high; -1 backend default). On the HTP a
 * higher-priority graph preempts a running lower-priority one (graph yield).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

#include "mb_interp.h"
#include "mb_placement.h"
#ifdef MM_SU
#include "su.h"                      /* suite-ports: libsuite_units (vio_fe, imu_ekf, gmpc, emap, vad, asr, ...) */
#endif
#ifdef XK_QNN
#include "xk_qnn.h"
#endif
#ifdef XK_HTP
#include "htp.h"                    /* harness_hexagon: ModelBlaster kernels on the v75 NPU (htp kind) */
#endif
#ifdef XK_AOCL
#include "xk_aocl.h"                /* harness_adreno: ModelBlaster kernels on the Adreno 623 (aocl kind) */
#endif
#ifdef XK_ORT_EP   /* consolidated (MERGE_LOG O1): the K3 SpacemiT-EP ORT unit (k3-ort, backends/k3/xk_ort.cpp); `make k3ort` */
#include "xk_ort.h"   /* PREDECLARE A30 (K3): vendor ORT/EP sessions as a unit kind (U_ORT) */
int mbpi_team_size(void *t);
#endif

#define MM_MAXH 24
#define MM_LANE0 MM_MAXH            /* walker slot of CPU hart 0's S8 lane walker (A16a): slot MM_LANE0 + h */
#define MM_MAXW (MM_LANE0 + 16)     /* walker slots: harts 0-23, then the 16 CPU harts' lane walkers */
#define MM_LANE_FILE0 32            /* table list label of hart h's lane list: 32 + h */
#define MM_MAXQ 16
enum { KIND_HTP = 2, KIND_GPU = 3 };
static int g_vq;                    /* --platform vq */
static int g_proxy_cpu[MM_MAXH];    /* host CPU of each accelerator proxy hart (-1 = not pinned) */
static int hart_kind(int h)
{
    if (h >= 16) return h == 18 ? KIND_GPU : KIND_HTP;     /* 16, 17, 19-23: HTP lanes; 18: GPU */
    return g_vq ? (h >= 4) : (h >= 8);
}
static char kind_letter(int k) { return k == KIND_HTP ? 'H' : k == KIND_GPU ? 'G' : g_vq ? (k ? 'L' : 'B') : (k ? 'A' : 'X'); }
/* consolidated (MERGE_LOG K3-MM): HEAD's walker slots (harts 0-23 incl. VENTUNO proxy harts, lanes at MM_LANE0 + h;
 * version-2 tables with lane labels 16 + h, as the k3 line writes them, are read as lanes); MM_MAXG from the k3 line */
#define MM_MAXM 32     /* hw-suite: 8 -> 32 (one prepared model copy per camera node; ModelBlaster hw-suite-k3-maxm 41480bd0) */
#define MM_MAXG 8      /* graphs per model (suite-ports: llm = 4 layer groups + head) */
#define MM_MAXPRED 6

/* ---- time and futex ------------------------------------------------------------------------------- */
static inline int64_t mm_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
static __thread int64_t t_last_block;   /* last time this thread blocked (see rt_breath) */
static inline void cpu_relax(void)
{
#if defined(__riscv)
    __asm__ volatile("nop");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}
/* sleep while *w == v, at most timeout_ns (0 = no timeout); returns -1 on timeout */
static int fx_wait(_Atomic uint32_t *w, uint32_t v, int64_t timeout_ns)
{
    struct timespec ts, *tp = NULL;
    if (timeout_ns > 0) {
        ts.tv_sec = timeout_ns / 1000000000LL;
        ts.tv_nsec = timeout_ns % 1000000000LL;
        tp = &ts;
    }
    long r = syscall(SYS_futex, w, FUTEX_WAIT_PRIVATE, v, tp, NULL, 0);
    if (r == 0 || errno == ETIMEDOUT) t_last_block = mm_now();      /* slept (woken or timed out) */
    return (r != 0 && errno == ETIMEDOUT) ? -1 : 0;
}
static void fx_wake(_Atomic uint32_t *w) { syscall(SYS_futex, w, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0); }
static void sleep_until(int64_t t)
{
    struct timespec ts = {.tv_sec = t / 1000000000LL, .tv_nsec = t % 1000000000LL};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR) {
    }
    t_last_block = mm_now();
}

static int64_t g_spin_ns = 20000, g_team_spin_ns = 200000;
static _Atomic int g_stop;

/* RLIMIT_RTTIME (the K3's guarded RT launcher: SIGXCPU after 200 ms of RT CPU without a blocking call) counts
 * compute too, so under --fifo every walker thread sleeps 1 us at an op or fork boundary once 50 ms have passed
 * since it last slept (--breath-ms; 0 = off). A sleep that actually blocks resets the kernel's counter. */
static int64_t g_breath_ns;
static __thread uint64_t t_breaths;
static inline void rt_breath(void)
{
    if (!g_breath_ns) return;
    const int64_t now = mm_now();
    if (now - t_last_block < g_breath_ns) return;
    struct timespec ts = {0, 1000};
    nanosleep(&ts, NULL);
    t_last_block = mm_now();
    t_breaths++;
}

/* ---- models --------------------------------------------------------------------------------------- */
/* consolidated (MERGE_LOG K3-MM): VENTUNO / K1 model types (QNN, own-kernel accelerators, ORT CPU) and the k3 line's
 * su / llm types; ordinals only compared within this file (build_program: types before MT_SYNTH, and MT_SU) */
enum { MT_RUN, MT_DDPM, MT_CHUNK, MT_SYNTH, MT_QRUN, MT_QDDPM, MT_QSEQ, MT_HRUN, MT_GRUN, MT_ORT, MT_SU, MT_LLM };
enum { U_OP, U_GLUE, U_SYNTH, U_QNN, U_XOP, U_ORT, U_SU, U_LLM };
enum { GL_RUN_IN, GL_DD_INIT, GL_DD_PRE, GL_DD_POST, GL_CH_VIN, GL_CH_PIN, GL_CH_SINIT, GL_CH_SPRE, GL_CH_SPOST, GL_Q_IN,
       GL_X_IN };
/* A9 (vsros sweep, 2026-11-29): own-kernel accelerator kinds. `model NAME hrun PLAN_PREFIX INPUT.bin` = the plan on the
 * htp kind (v75 NPU, harness_hexagon), `model NAME grun PLAN_PREFIX INPUT.bin` = the plan on the aocl kind (Adreno
 * OpenCL, harness_adreno). Units: the input glue, then one U_XOP per IR op; an entry's contiguous op units are issued as
 * one range (htp_enqueue_ops + htp_finish: one dspqueue message per run of NPU ops; xk_aocl_exec_ops), so a table may
 * cut a job at any op boundary of the accelerator plan. The NPU is one device: every htp model goes to one lane. */
typedef struct { uint8_t type, graph; int16_t arg; int32_t op; } mm_unit;
typedef struct {
    char name[32];
    int type, attn, rowq, ng;
    int dc;                         /* A43a: --dc mode of the A100 copy (0 = default path) */
    char xcopies[8];                /* A43d: copies the args line applies to (X, A, D, *) */
    int xargc;                      /* A43d: per-model mb-interp flags (args line) */
    char *xargv[64];
    char dc_ops[512];               /* A43a: --dc-ops list for that copy ("" = every eligible chain) */
    int kinds_used;                 /* (k3_m5) bit k: some table entry runs this model on kind k (0 X100, 1 A100) */
    mbpi_graph g[MM_MAXG][3];         /* [graph][copy]: 0 = X100, 1 = A100, 2 = A100 dc (--dc-mix only); all share [.][0]'s
                                       tensors */
    mbpi_op *ops0[MM_MAXG];           /* the unprepared op arrays (copied for the second kind) */
    int prepared[3];
    mbpi_rowinv *ri[3];               /* ddpm: loop-invariant rows per prepared kind (rowinv.c, --ddpm-hoist 1) */
    mm_unit *u;
    int nu;
    uint8_t *unsafe;                /* unsafe[u]: a cut before unit u splits a fused chain of some prepared copy */
    uint64_t *optime[3];            /* --optime: ns per unit, per copy */
    uint32_t *opcount[3];
    /* inputs and host state */
    uint8_t *in;                    /* run: first input record; chunk: first observation record */
    float *win, *temb, *x;
    double *sch;
    int steps;
    size_t n, nc, ne, pix, lang, state, noise;
    int synth_work;                 /* synth: LCG steps per item; 64 items per unit, split over the team */
    uint64_t *synth_out;
    _Atomic long synth_bad;
    /* QNN models: graphs (segments), host buffers by tensor name, staged inputs, DDPM pointers */
    int qkind, nq, nbuf, nstage;
    void *ort;                 /* MT_ORT: VENTUNO ONNX Runtime CPU session (XK_ORT) or K3 xk_ort_model * (XK_ORT_EP) */
#ifdef XK_QNN
    xk_qnn_graph *qg[MM_MAXQ];
#endif
    char *bname[64];
    void *bptr[64];
    size_t bsz[64];
    void *stage_dst[8], *stage_src[8];
    size_t stage_n[8];
    float *qx, *qt, *qc, *qeps;
    uint64_t nexec;
    void *xg;                       /* hrun: htp_graph *, grun: xk_aocl_graph * */
    int xn_in, xn_out;
    size_t xin_b[8], xout_b[8];
    void *su[3];                    /* (suite-ports) su model per copy (X, A); one handle shared unless the line has 'X | A' specs */
    struct mm_llm *llm;             /* (suite-ports) llm model state */
} mm_model;
static mm_model g_models[MM_MAXM];
static int g_htp_share;             /* A9: an htp model shares the NPU lane with a QNN HTP context of the same process */
static int g_fifo;                  /* --fifo (set in mbpi_mm_main; declared here for the htp fallback thread) */
static int g_dc_mix;                /* --dc-mix 1 (A43c): third copy per dc model, int8 / dc hand-offs allowed */
static int g_cli_argc;              /* the command line, for per-model args (A43d) */
static char **g_cli_argv;
static int g_poison;                /* --poison 1 (test only): every job of a run model starts with its intermediate
                                       buffers filled with 0xff (NaN / -1), so a read of a tensor no entry wrote shows */
static int g_nmodels;

static size_t tb(mbpi_graph *g, int id) { return (size_t)g->t[id].nelem * mbpi_esz(g->t[id].dtype); }

static void load_prefix(mbpi_graph *g, const char *pfx)
{
    char p[3][512];
    snprintf(p[0], 512, "%s.plan", pfx);
    snprintf(p[1], 512, "%s.wblob", pfx);
    snprintf(p[2], 512, "%s.cblob", pfx);
    mbpi_load_graph(g, p[0], p[1], p[2]);
}

static void add_unit(mm_model *m, int type, int graph, int op, int arg)
{
    m->u = realloc(m->u, sizeof(mm_unit) * (size_t)(m->nu + 1));
    m->u[m->nu++] = (mm_unit){(uint8_t)type, (uint8_t)graph, (int16_t)arg, op};
}
static void add_graph_ops(mm_model *m, int gi)
{
    for (int i = 0; i < m->g[gi][0].n_ops; i++) add_unit(m, U_OP, gi, i, 0);
}

static void build_program(mm_model *m)
{
    if (m->type == MT_RUN) {
        add_unit(m, U_GLUE, 0, 0, GL_RUN_IN);
        add_graph_ops(m, 0);
    } else if (m->type == MT_DDPM) {
        add_unit(m, U_GLUE, 0, 0, GL_DD_INIT);
        for (int s = 0; s < m->steps; s++) {
            add_unit(m, U_GLUE, 0, s, GL_DD_PRE);
            add_graph_ops(m, 0);
            add_unit(m, U_GLUE, 0, s, GL_DD_POST);
        }
    } else {
        add_unit(m, U_GLUE, 0, 0, GL_CH_VIN);
        add_graph_ops(m, 0);
        add_unit(m, U_GLUE, 1, 0, GL_CH_PIN);
        add_graph_ops(m, 1);
        add_unit(m, U_GLUE, 2, 0, GL_CH_SINIT);
        for (int s = 0; s < m->steps; s++) {
            add_unit(m, U_GLUE, 2, s, GL_CH_SPRE);
            add_graph_ops(m, 2);
            add_unit(m, U_GLUE, 2, s, GL_CH_SPOST);
        }
    }
}

/* the glue of the mb-interp drivers (cmd_run / ddpm_job / chunk_job), same arithmetic */
static void run_glue(mm_model *m, int id, int s)
{
    mbpi_graph *G = &m->g[0][0];
    switch (id) {
    case GL_RUN_IN: {
        if (g_poison)
            for (int i = 0; i < G->n_tensors; i++)
                if (G->t[i].kind == TK_BUF && G->t[i].data) memset(G->t[i].data, 0xff, tb(G, i));
        const uint8_t *src = m->in;
        for (int i = 0; i < G->n_in; i++) {
            memcpy(G->t[G->inputs[i]].data, src, tb(G, G->inputs[i]));
            src += tb(G, G->inputs[i]);
        }
        break;
    }
    case GL_DD_INIT:
        memcpy(m->type == MT_QDDPM ? (void *)m->qc : G->t[G->inputs[2]].data, m->win, m->nc * 4);
        memcpy(m->x, m->win + m->nc, m->n * 4);
        break;
    case GL_Q_IN:
        for (int i = 0; i < m->nstage; i++) memcpy(m->stage_dst[i], m->stage_src[i], m->stage_n[i]);
        break;
    case GL_X_IN: {
        const uint8_t *src = m->in;
        for (int i = 0; i < m->xn_in; i++) {
#ifdef XK_HTP
            if (m->type == MT_HRUN) htp_set_input((htp_graph *)m->xg, i, src);
#endif
#ifdef XK_AOCL
            if (m->type == MT_GRUN) xk_aocl_set_input((xk_aocl_graph *)m->xg, i, src);
#endif
            src += m->xin_b[i];
        }
        break;
    }
    case GL_DD_PRE: {
        const double *cc = m->sch + s * 6;
        /* steps after the first of a job skip the cond-only ops / shorten row ops (byte-identical, as cmd_ddpm);
         * both kinds' op arrays, so a job on either cluster sees the same state; step 0 restores the full ops */
        if (m->type == MT_QDDPM) {
            memcpy(m->qx, m->x, m->n * 4);
            memcpy(m->qt, m->temb + (size_t)cc[0] * m->ne, m->ne * 4);
            break;
        }
        for (int k = 0; k < 3; k++)
            if (m->ri[k]) mbpi_rowinv_apply(&m->g[0][k], m->ri[k], s > 0);
        memcpy(G->t[G->inputs[0]].data, m->x, m->n * 4);
        memcpy(G->t[G->inputs[1]].data, m->temb + (size_t)cc[0] * m->ne, m->ne * 4);
        break;
    }
    case GL_DD_POST: {
        const double *cc = m->sch + s * 6;
        const float *eps = m->type == MT_QDDPM ? m->qeps : (const float *)G->t[G->outputs[0]].data, *nz = m->win + m->nc + m->n + (size_t)s * m->n;
        for (size_t i = 0; i < m->n; i++) {
            float x0 = (m->x[i] - (float)cc[1] * eps[i]) / (float)cc[2];
            x0 = x0 < -1.0f ? -1.0f : (x0 > 1.0f ? 1.0f : x0);
            float mm = (float)cc[3] * x0 + (float)cc[4] * m->x[i];
            if (cc[5] > 0) mm = mm + (float)cc[5] * nz[i];
            m->x[i] = mm;
        }
        break;
    }
    case GL_CH_VIN:
        memcpy(G->t[G->inputs[0]].data, m->in, m->pix);
        break;
    case GL_CH_PIN: {
        mbpi_graph *V = &m->g[0][0], *P = &m->g[1][0];
        memcpy(P->t[P->inputs[0]].data, V->t[V->outputs[0]].data, tb(V, V->outputs[0]));
        memcpy(P->t[P->inputs[1]].data, m->in + m->pix, m->lang);
        memcpy(P->t[P->inputs[2]].data, m->in + m->pix + m->lang, m->state);
        break;
    }
    case GL_CH_SINIT: {
        mbpi_graph *P = &m->g[1][0], *S = &m->g[2][0];
        memcpy(S->t[S->inputs[0]].data, P->t[P->outputs[0]].data, tb(P, P->outputs[0]));
        memcpy(m->x, m->in + m->pix + m->lang + m->state, m->noise);
        break;
    }
    case GL_CH_SPRE: {
        mbpi_graph *S = &m->g[2][0];
        memcpy(S->t[S->inputs[1]].data, m->x, m->noise);
        memcpy(S->t[S->inputs[2]].data, m->temb + (size_t)s * (tb(S, S->inputs[2]) / 4), tb(S, S->inputs[2]));
        break;
    }
    case GL_CH_SPOST: {
        mbpi_graph *S = &m->g[2][0];
        const float *v = S->t[S->outputs[0]].data;
        const float dt = -1.0f / m->steps;
        for (size_t i = 0; i < m->noise / 4; i++) m->x[i] = m->x[i] + dt * v[i];
        break;
    }
    }
}

/* synthetic unit (host tests of the walker and teams): 64 items, item i = work LCG steps seeded by (unit, i) */
static uint64_t lcg(uint64_t x, int n)
{
    for (int k = 0; k < n; k++) x = x * 6364136223846793005ull + 1442695040888963407ull;
    return x;
}
typedef struct { mm_model *m; int u; } synth_ctx;
static void synth_range(void *c_, int64_t i0, int64_t i1, int wid)
{
    (void)wid;
    synth_ctx *c = c_;
    for (int64_t i = i0; i < i1; i++) c->m->synth_out[i] = lcg((uint64_t)c->u * 1000003u + (uint64_t)i, c->m->synth_work);
}
static void run_synth(mm_model *m, int u)
{
    synth_ctx c = {m, u};
    memset(m->synth_out, 0, 64 * 8);
    mbpi_parallel(64, 1, synth_range, &c);
    long bad = 0;
    for (int i = 0; i < 64; i++) bad += m->synth_out[i] != lcg((uint64_t)u * 1000003u + (uint64_t)i, m->synth_work);
    if (bad) atomic_fetch_add(&m->synth_bad, bad);
}


/* ---- suite-ports (2026-12-04): su units and the llm model ---------------------------------------------------------
 * model NAME su SPEC [| A_SPEC]  a libsuite_units unit (su.h: imu_ekf, vio_fe, gmpc, emap, vad, asr, ...); one job =
 *     its su units 0..n-1 (unit ranges dispatch like IR-op units). With "SPEC | A_SPEC" the X100 copy runs SPEC and the
 *     A100 copy A_SPEC (two handles: only for stateless units, e.g. gmpc k1gen on the X100 / samB on the A100); otherwise
 *     one handle (state shared by both kinds). The unit's parallel regions run on the dispatch's team (mbpi_parallel);
 *     OpenMP kernels through su_gomp.c (no libgomp in this build).
 * model NAME llm ATTN ROWQ DIR PROMPTS.bin EMB16.bin STOP.bin KV_PREFIX NCALLS  the Qwen2.5-1.5B parser of `mb-interp llm`
 *     (DIR/g<i>, DIR/head; same files and host loop) as a walker job: one job = one command of the next utterance
 *     (cycling) = NCALLS calls (call 0 = the utterance prefill, then greedy decode steps; no stop: the fixed-length
 *     command of the VENTUNO form, 6 calls = the parse p50), each call = G group units + 1 head unit (a unit = the whole
 *     graph, its ops run one by one with the RT breath). The prefix KV cache is loaded from KV_PREFIX.g<i>.bin
 *     (`mb-interp llm --kv-out` on the same kernels / kind). Weights are mapped and released after each prepare (wmap).
 *     --dump: int32 utterance index, then the NCALLS greedy tokens of the last job. */
static void mm_breath_hook(void) { rt_breath(); }
#ifdef MM_SU
typedef struct { void (*body)(void *, int, int); void *arg; } su_job;
static void su_range(void *ctx, int64_t i0, int64_t i1, int wid) { (void)wid; su_job *j = ctx; j->body(j->arg, (int)i0, (int)i1); }
static void su_par_mm(void *pctx, int n, void (*body)(void *, int, int), void *arg)
{
    (void)pctx;
    su_job j = {body, arg};
    rt_breath();
    mbpi_parallel(n, 1, su_range, &j);
}
static void run_su(mm_model *m, int kind, int u)
{
    void *h = m->su[kind] ? m->su[kind] : m->su[0];
    su_set_par(su_par_mm, NULL, mbpi_pool_size());
    if (su_run(h, u)) { fprintf(stderr, "mb-interp mm: %s su unit %d failed\n", m->name, u); _exit(5); }
}
#endif

typedef struct mm_llm {
    int ng, T, S, N, d, kvd, half, V, ncalls, P, nutt, utt, pos, tok, n;
    float *cos, *sin, *bias, *logits;
    const uint16_t *emb;
    int *pr;
    const int **ustart;
    int *gen;
    uint64_t jobs;
} mm_llm;
static float llm_h2f_mm(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float)v; }
static float *gin(mbpi_graph *g, int i) { return (float *)g->t[g->inputs[i]].data; }
static float *gout(mbpi_graph *g, int i) { return (float *)g->t[g->outputs[i]].data; }
/* host glue of one call (mb_interp.c llm_step): embeddings of the call's rows, rope cos / sin at pos, causal bias */
static void llm_host(mm_model *m, const int *ids, int n, int pos)
{
    mm_llm *L = m->llm;
    const int T = L->T, S = L->S, d = L->d, half = L->half;
    float *x = gin(&m->g[0][0], 0);
    for (int r = 0; r < T; r++) {
        const uint16_t *e = L->emb + (size_t)ids[r < n ? r : n - 1] * d;
        for (int c = 0; c < d; c++) x[(size_t)r * d + c] = llm_h2f_mm(e[c]);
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
}
static void run_graph_breath(mbpi_graph *G)
{
    for (int i = 0; i < G->n_ops; i++) { mbpi_run_ops(G, i, i + 1); rt_breath(); }
}
/* unit u of a job: call c = u / (ng + 1), graph gi = u % (ng + 1) (gi == ng: the head) */
static void run_llm(mm_model *m, int kind, int u)
{
    mm_llm *L = m->llm;
    const int c = u / (L->ng + 1), gi = u % (L->ng + 1);
    if (u == 0) {                                   /* a new command: the next utterance from position P */
        L->utt = (int)(L->jobs % (uint64_t)L->nutt);
        L->pos = L->P;
    }
    if (gi == 0) {
        if (c == 0) {
            const int n = L->ustart[L->utt][0];
            L->n = n < L->T ? n : L->T;             /* utterances fit one T-row call (checked at load) */
            llm_host(m, L->ustart[L->utt] + 1, L->n, L->pos);
        } else {
            L->n = 1;
            llm_host(m, &L->tok, 1, L->pos);
        }
    }
    const int T = L->T, half = L->half, S = L->S;
    if (gi < L->ng) {
        mbpi_graph *G = &m->g[gi][kind];
        if (gi) memcpy(gin(G, 0), gout(&m->g[gi - 1][kind], 0), (size_t)T * L->d * 4);
        memcpy(gin(G, 2), L->cos, (size_t)T * half * 4);
        memcpy(gin(G, 3), L->sin, (size_t)T * half * 4);
        memcpy(gin(G, 4), L->bias, (size_t)T * (S + T) * 4);
        run_graph_breath(G);
        float *kv = gin(G, 1);
        const float *kn = gout(G, 1);
        for (int l = 0; l < 2 * L->N; l++)
            memcpy(kv + ((size_t)l * S + L->pos) * L->kvd, kn + (size_t)l * T * L->kvd, (size_t)L->n * L->kvd * 4);
        return;
    }
    mbpi_graph *H = &m->g[L->ng][kind];
    memcpy(gin(H, 0), gout(&m->g[L->ng - 1][kind], 0) + (size_t)(L->n - 1) * L->d, (size_t)L->d * 4);
    run_graph_breath(H);
    const float *lg;
    if (H->n_out == 1) lg = gout(H, 0);
    else {
        size_t o = 0;
        for (int i = 0; i < H->n_out; i++) {
            const size_t nb = tb(H, H->outputs[i]);
            memcpy((uint8_t *)L->logits + o, gout(H, i), nb);
            o += nb;
        }
        lg = L->logits;
    }
    int b = 0;                                      /* first maximum, as llm_argmax */
    for (int i = 1; i < L->V; i++) if (lg[i] > lg[b]) b = i;
    L->tok = b;
    L->gen[c] = b;
    L->pos += L->n;
    if (c == L->ncalls - 1) {
        if (getenv("MM_LLM_TRACE")) {               /* gate runs only: the job's tokens on stdout */
            printf("LLMJOB %s job=%llu utt=%d kind=%c tokens", m->name, (unsigned long long)L->jobs, L->utt, kind ? 'A' : 'X');
            for (int i = 0; i < L->ncalls; i++) printf(" %d", L->gen[i]);
            printf("\n");
        }
        L->jobs++;
    }
}
static void load_llm(mm_model *m, const char *line)
{
    char dir[512], prm[512], emb[512], stp[512], kvp[512], ty[16];
    int nc = 6;
    if (sscanf(line, "model %31s %15s %d %d %511s %511s %511s %511s %511s %d", m->name, ty, &m->attn, &m->rowq, dir, prm, emb,
               stp, kvp, &nc) < 9 || nc < 1) { fprintf(stderr, "mb-interp mm: bad llm line: %s\n", line); exit(2); }
    mm_llm *L = m->llm = calloc(1, sizeof *L);
    mbpi_set_wmap(1);
    char a[600], b[600], c[600];
    for (L->ng = 0; L->ng < MM_MAXG - 1; L->ng++) {
        snprintf(a, sizeof a, "%s/g%d.plan", dir, L->ng);
        FILE *f = fopen(a, "rb");
        if (!f) break;
        fclose(f);
        snprintf(b, sizeof b, "%s/g%d.wblob", dir, L->ng); snprintf(c, sizeof c, "%s/g%d.cblob", dir, L->ng);
        mbpi_load_graph(&m->g[L->ng][0], a, b, c);
    }
    if (!L->ng) { fprintf(stderr, "mb-interp mm: llm %s: no %s/g0.plan\n", m->name, dir); exit(2); }
    snprintf(a, sizeof a, "%s/head.plan", dir); snprintf(b, sizeof b, "%s/head.wblob", dir); snprintf(c, sizeof c, "%s/head.cblob", dir);
    mbpi_load_graph(&m->g[L->ng][0], a, b, c);
    mbpi_set_wmap(0);
    m->ng = L->ng + 1;
    mbpi_graph *G0 = &m->g[0][0];
    L->half = 64;                                   /* head dim 128, 2 kv heads (mb-interp llm defaults) */
    L->T = (int)(tb(G0, G0->inputs[2]) / 4 / L->half);
    L->d = (int)(tb(G0, G0->inputs[0]) / 4 / L->T);
    L->kvd = 2 * 128;
    L->N = (int)(tb(G0, G0->outputs[1]) / 4 / ((size_t)L->T * L->kvd) / 2);
    L->S = (int)(tb(G0, G0->inputs[4]) / 4 / L->T) - L->T;
    mbpi_graph *H = &m->g[L->ng][0];
    for (int i = 0; i < H->n_out; i++) L->V += (int)(tb(H, H->outputs[i]) / 4);
    int64_t nb, ne;
    L->pr = mbpi_read_file(prm, &nb);
    L->emb = mbpi_map_file(emb, &ne);
    if (ne != (int64_t)L->V * L->d * 2) { fprintf(stderr, "mb-interp mm: llm %s: emb %lld bytes, V %d d %d\n", m->name, (long long)ne, L->V, L->d); exit(2); }
    (void)stp;
    L->P = L->pr[0];
    const int *u = L->pr + 1 + L->P, *uend = (const int *)((const char *)L->pr + nb);
    L->ustart = calloc(8192, sizeof(int *));
    while (u < uend && L->nutt < 8192) {
        if (u[0] > L->T) { fprintf(stderr, "mb-interp mm: llm %s: utterance of %d tokens > T %d\n", m->name, u[0], L->T); exit(2); }
        L->ustart[L->nutt++] = u; u += 1 + u[0];
    }
    if (!L->nutt) { fprintf(stderr, "mb-interp mm: llm %s: no utterances\n", m->name); exit(2); }
    for (int g = 0; g < L->ng; g++) {               /* the prefix cache (mb-interp llm --kv-out) */
        int64_t kb;
        snprintf(a, sizeof a, "%s.g%d.bin", kvp, g);
        float *kv = mbpi_read_file(a, &kb);
        if (!kv || kb != (int64_t)tb(&m->g[g][0], m->g[g][0].inputs[1])) { fprintf(stderr, "mb-interp mm: llm %s: bad %s\n", m->name, a); exit(2); }
        memcpy(gin(&m->g[g][0], 1), kv, (size_t)kb);
        free(kv);
    }
    L->ncalls = nc;
    L->cos = malloc((size_t)L->T * L->half * 4); L->sin = malloc((size_t)L->T * L->half * 4);
    L->bias = malloc((size_t)L->T * (L->S + L->T) * 4); L->logits = malloc((size_t)L->V * 4);
    L->gen = calloc((size_t)nc, 4);
    m->type = MT_LLM;
    for (int c2 = 0; c2 < nc; c2++)
        for (int g = 0; g <= L->ng; g++) add_unit(m, U_LLM, g, c2 * (L->ng + 1) + g, 0);
    printf("LLMMODEL %s groups=%d T=%d S=%d N=%d d=%d V=%d P=%d utterances=%d calls=%d units=%d\n", m->name, L->ng, L->T, L->S, L->N,
           L->d, L->V, L->P, L->nutt, nc, m->nu);
}

static int g_optime;
static void run_qnn(mm_model *m, int gi)
{
#ifdef XK_QNN
    if (xk_qnn_exec(m->qg[gi])) { fprintf(stderr, "k3mm: %s segment %d failed\n", m->name, gi); _exit(5); }
    m->nexec++;
#else
    (void)m; (void)gi;
#endif
}
#ifdef XK_HTP
/* A12 (vsros): the htp plan's CPU-fallback ops may run on a fallback thread pinned to --htp-fb-cpu F instead of inline
 * on the lane's proxy thread. The proxy hands one op range over and waits (the ops are sequential with the NPU ranges
 * around them, so this moves where they run, not how much runs in parallel). F = -1 (default): inline. */
static int g_fb_cpu = -1;
static _Atomic uint32_t g_fb_req, g_fb_done;
static htp_graph *g_fb_g;
static int g_fb_i0, g_fb_i1;
static void *fb_thread(void *arg)
{
    (void)arg;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(g_fb_cpu, &cs);
    if (pthread_setaffinity_np(pthread_self(), sizeof cs, &cs)) { fprintf(stderr, "k3mm: fallback thread: cannot pin to %d\n", g_fb_cpu); _exit(4); }
    if (g_fifo > 0) { struct sched_param sp = {.sched_priority = g_fifo}; pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp); }
    uint32_t seen = 0;
    for (;;) {
        uint32_t r;
        const int64_t t0 = mm_now();
        while ((r = atomic_load_explicit(&g_fb_req, memory_order_acquire)) == seen) {
            if (mm_now() - t0 < 50000) { cpu_relax(); continue; }
            fx_wait(&g_fb_req, seen, 2000000);
        }
        seen = r;
        for (int i = g_fb_i0; i < g_fb_i1; i++)
            if (g_fb_g->g.ops[i].kind != K_VIEW) mbpi_ref_run(&g_fb_g->g, &g_fb_g->g.ops[i]);
        atomic_store_explicit(&g_fb_done, r, memory_order_release);
        fx_wake(&g_fb_done);
    }
    return NULL;
}
static void fb_run(htp_graph *G, int i0, int i1)
{
    g_fb_g = G; g_fb_i0 = i0; g_fb_i1 = i1;
    const uint32_t r = atomic_load_explicit(&g_fb_req, memory_order_relaxed) + 1;
    atomic_store_explicit(&g_fb_req, r, memory_order_release);
    fx_wake(&g_fb_req);
    const int64_t t0 = mm_now();
    while (atomic_load_explicit(&g_fb_done, memory_order_acquire) != r) {
        if (mm_now() - t0 < 50000) { cpu_relax(); continue; }
        fx_wait(&g_fb_done, atomic_load(&g_fb_done), 2000000);
    }
}
#endif
static void run_xops(mm_model *m, int i0, int i1)
{
#ifdef XK_HTP
    if (m->type == MT_HRUN) {
        htp_graph *G = (htp_graph *)m->xg;
        if (g_fb_cpu < 0) { htp_enqueue_ops(G, i0, i1); htp_finish(); }
        else
            for (int i = i0; i < i1;) {
                int j = i + 1;
                const int npu = !!G->oi[i].npu;      /* NPU ranges as htp_enqueue_ops forms them (npu 1 or 2) */
                while (j < i1 && !!G->oi[j].npu == npu) j++;
                if (npu) { htp_enqueue_ops(G, i, j); htp_finish(); }
                else fb_run(G, i, j);
                i = j;
            }
    }
#endif
#ifdef XK_AOCL
    if (m->type == MT_GRUN) xk_aocl_exec_ops((xk_aocl_graph *)m->xg, i0, i1);
#endif
    (void)m; (void)i0; (void)i1;
    m->nexec++;
}
#ifdef XK_ORT
#include "xk_ort.h"
#endif
static void run_ort(mm_model *m)
{
#ifdef XK_ORT
    if (xk_ort_exec((xk_ort *)m->ort)) { fprintf(stderr, "k3mm: %s ORT run failed\n", m->name); _exit(5); }
    m->nexec++;
#else
    (void)m;
#endif
}
static void run_units(mm_model *m, int kind, int u0, int u1)
{
    if (m->type == MT_HRUN || m->type == MT_GRUN) {       /* coalesce contiguous op units into one device range */
        for (int u = u0; u < u1;) {
            const uint64_t t0 = g_optime ? mbpi_now_ns() : 0;
            int v = u + 1;
            if (m->u[u].type == U_XOP) {
                while (v < u1 && m->u[v].type == U_XOP && m->u[v].op == m->u[v - 1].op + 1) v++;
                run_xops(m, m->u[u].op, m->u[v - 1].op + 1);
            } else run_glue(m, m->u[u].arg, m->u[u].op);
            if (g_optime) {           /* a coalesced range is charged to its first unit */
                m->optime[kind][u] += mbpi_now_ns() - t0;
                m->opcount[kind][u]++;
            }
            u = v;
        }
        return;
    }
    for (int u = u0; u < u1; u++) {
        const mm_unit *x = &m->u[u];
#ifdef XK_ORT_EP
        if (x->type == U_ORT) {     /* A30: one Run of the vendor session of this entry's width (team size) */
            extern __thread void *mbpi_cur_team;
            xk_ort_run((xk_ort_model *)m->ort, mbpi_cur_team ? mbpi_team_size(mbpi_cur_team) : 1);
            continue;
        }
#endif
        if (g_optime) {
            const uint64_t t0 = mbpi_now_ns();
            if (x->type == U_OP) mbpi_run_ops(&m->g[x->graph][kind], x->op, x->op + 1);
            else if (x->type == U_QNN) run_qnn(m, x->graph);
            else if (x->type == U_ORT) run_ort(m);
            else if (x->type == U_SYNTH) run_synth(m, u);
#ifdef MM_SU
            else if (x->type == U_SU) run_su(m, kind, x->op);
#endif
            else if (x->type == U_LLM) run_llm(m, kind, x->op);
            else run_glue(m, x->arg, x->op);
            m->optime[kind][u] += mbpi_now_ns() - t0;
            m->opcount[kind][u]++;
            continue;
        }
        if (x->type == U_OP) mbpi_run_ops(&m->g[x->graph][kind], x->op, x->op + 1);
        else if (x->type == U_QNN) run_qnn(m, x->graph);
        else if (x->type == U_ORT) run_ort(m);
        else if (x->type == U_SYNTH) run_synth(m, u);
#ifdef MM_SU
        else if (x->type == U_SU) run_su(m, kind, x->op);
#endif
        else if (x->type == U_LLM) run_llm(m, kind, x->op);
        else run_glue(m, x->arg, x->op);
        rt_breath();
    }
}

#ifdef XK_QNN
static xk_qnn_be *g_qbe[2];          /* 0 = HTP, 1 = GPU */
static const char *g_qperf = "burst";
static int g_qpoll = 9999;
static void *qbuf(mm_model *m, const char *name, size_t n)
{
    for (int i = 0; i < m->nbuf; i++)
        if (!strcmp(m->bname[i], name)) {
            if (m->bsz[i] != n) { fprintf(stderr, "k3mm: %s tensor %s size %zu vs %zu\n", m->name, name, m->bsz[i], n); exit(2); }
            return m->bptr[i];
        }
    if (m->nbuf == 64) { fprintf(stderr, "k3mm: %s: too many tensors\n", m->name); exit(2); }
    m->bname[m->nbuf] = strdup(name);
    m->bsz[m->nbuf] = n;
    m->bptr[m->nbuf] = aligned_alloc(64, (n + 63) & ~(size_t)63);
    memset(m->bptr[m->nbuf], 0, n);
    return m->bptr[m->nbuf++];
}
/* load the comma-separated contexts; shared: bind IO by name to the model's host buffers (else every segment its own) */
static void qload(mm_model *m, const char *be, int prio, const char *list, int shared)
{
    const int bi = !strcmp(be, "gpu");
    m->qkind = bi ? KIND_GPU : KIND_HTP;
    if (!g_qbe[bi]) {
        g_qbe[bi] = xk_qnn_open(bi ? "libQnnGpu.so" : "libQnnHtp.so", g_qperf, g_qpoll);
        if (!g_qbe[bi]) { fprintf(stderr, "k3mm: QNN backend %s unavailable\n", be); exit(2); }
    }
    char buf[4096];
    snprintf(buf, sizeof buf, "%s", list);
    for (char *sv, *c = strtok_r(buf, ",", &sv); c; c = strtok_r(NULL, ",", &sv)) {
        if (m->nq == MM_MAXQ) { fprintf(stderr, "k3mm: too many segments\n"); exit(2); }
        xk_qnn_graph *g = xk_qnn_load(g_qbe[bi], c, prio);
        if (!g) exit(2);
        for (int o = 0; o < 2; o++)
            for (int i = 0; i < xk_qnn_nio(g, o); i++) {
                if (!shared) continue;
                xk_qnn_bind(g, o, i, qbuf(m, xk_qnn_io_name(g, o, i), xk_qnn_io_bytes(g, o, i)));
            }
        xk_qnn_bind_rest(g);
        printf("QNNSEG %s %d %s graph=%s load_ms=%.1f in=%d out=%d prio=%d\n", m->name, m->nq, be, xk_qnn_graph_name(g),
               xk_qnn_load_ms(g), xk_qnn_nio(g, 0), xk_qnn_nio(g, 1), prio);
        m->qg[m->nq++] = g;
    }
}
static float *qnamed(mm_model *m, int gi, int out, const char *name)
{
    const int i = xk_qnn_io_index(m->qg[gi], out, name);
    if (i < 0) { fprintf(stderr, "k3mm: %s: no tensor %s\n", m->name, name); exit(2); }
    return xk_qnn_buf(m->qg[gi], out, i);
}
#endif
static void add_unit(mm_model *m, int type, int graph, int op, int arg);
static void load_model(const char *line)
{
    mm_model *m = &g_models[g_nmodels];
    char ty[16], a[6][512];
    int steps = 5;
    memset(a, 0, sizeof a);
    if (sscanf(line, "model %31s %15s", m->name, ty) == 2 && !strcmp(ty, "su")) {
#ifdef MM_SU
        const char *sp = strstr(line, " su ") + 4;
        char spec[2048];
        snprintf(spec, sizeof spec, "%s", sp);
        char *bar = strchr(spec, '|');
        if (bar) *bar = 0;
        m->su[0] = su_open(spec);
        if (bar) m->su[1] = su_open(bar + 1);
        if (!m->su[0] || (bar && !m->su[1])) { fprintf(stderr, "mb-interp mm: su model %s: open failed\n", m->name); exit(2); }
        if (bar && su_nunits(m->su[1]) != su_nunits(m->su[0])) { fprintf(stderr, "mb-interp mm: su model %s: X / A unit counts differ\n", m->name); exit(2); }
        m->type = MT_SU;
        m->ng = 0;
        for (int u = 0; u < su_nunits(m->su[0]); u++) add_unit(m, U_SU, 0, u, 0);
        printf("SUMODEL %s kind=%s units=%d split=%d\n", m->name, su_kind(m->su[0]), m->nu, bar != NULL);
        m->unsafe = calloc((size_t)m->nu + 1, 1);
        for (int k = 0; k < 3; k++) { m->optime[k] = calloc((size_t)m->nu, 8); m->opcount[k] = calloc((size_t)m->nu, 4); }
        g_nmodels++;
        return;
#else
        fprintf(stderr, "mb-interp mm: su model %s needs a build with SU=<libsuite_units>\n", m->name); exit(2);
#endif
    }
    if (!strcmp(ty, "llm")) {
        load_llm(m, line);
        goto copies;
    }
    int n = sscanf(line, "model %31s %15s %d %d %511s %511s %511s %511s %511s %511s %d", m->name, ty, &m->attn,
                   &m->rowq, a[0], a[1], a[2], a[3], a[4], a[5], &steps);
    if (n < 6 && !(n >= 2 && (ty[0] == 'q' || !strcmp(ty, "hrun") || !strcmp(ty, "grun") || !strcmp(ty, "ort")))) { fprintf(stderr, "mb-interp mm: bad model line: %s\n", line); exit(2); }
    int64_t sz;
    if (!strcmp(ty, "run")) {
        m->type = MT_RUN;
        m->ng = 1;
        load_prefix(&m->g[0][0], a[0]);
        m->in = mbpi_read_file(a[1], &sz);
    } else if (!strcmp(ty, "ddpm")) {
        m->type = MT_DDPM;
        m->ng = 1;
        load_prefix(&m->g[0][0], a[0]);
        int64_t sb, tbz;
        m->win = mbpi_read_file(a[1], &sz);
        m->sch = mbpi_read_file(a[2], &sb);
        m->temb = mbpi_read_file(a[3], &tbz);
        mbpi_graph *G = &m->g[0][0];
        m->steps = (int)(sb / (6 * 8));
        m->n = (size_t)G->t[G->inputs[0]].nelem;
        m->nc = (size_t)G->t[G->inputs[2]].nelem;
        m->ne = (size_t)G->t[G->inputs[1]].nelem;
        m->x = malloc(m->n * 4);
    } else if (!strcmp(ty, "chunk")) {
        m->type = MT_CHUNK;
        m->ng = 3;
        for (int i = 0; i < 3; i++) load_prefix(&m->g[i][0], a[i]);
        int64_t tbz;
        m->in = mbpi_read_file(a[3], &sz);
        m->temb = mbpi_read_file(a[4], &tbz);
        m->steps = n >= 11 ? steps : 5;
        mbpi_graph *V = &m->g[0][0], *P = &m->g[1][0], *S = &m->g[2][0];
        m->pix = tb(V, V->inputs[0]);
        m->lang = tb(P, P->inputs[1]);
        m->state = tb(P, P->inputs[2]);
        m->noise = tb(S, S->inputs[1]);
        m->x = malloc(m->noise);
    } else if (!strncmp(ty, "q", 1)) {
#ifdef XK_QNN
        /* model NAME qTYPE BE PRIO A0 A1 ...: re-scan with the QNN field layout */
        char be[16];
        int prio;
        memset(a, 0, sizeof a);
        int nq = sscanf(line, "model %31s %15s %15s %d %511s %511s %511s %511s", m->name, ty, be, &prio, a[0], a[1], a[2],
                        a[3]);
        if (nq < 6) { fprintf(stderr, "k3mm: bad QNN model line: %s\n", line); exit(2); }
        m->ng = 0;
        if (!strcmp(ty, "qrun")) {
            m->type = MT_QRUN;
            qload(m, be, prio, a[0], 1);
            add_unit(m, U_GLUE, 0, 0, GL_Q_IN);
            for (int i = 0; i < m->nq; i++) add_unit(m, U_QNN, i, 0, 0);
            FILE *f = fopen(a[1], "r");
            char tok[1024];
            while (f && fscanf(f, "%1023s", tok) == 1) {
                char *e = strstr(tok, ":=");
                if (!e) continue;
                *e = 0;
                int64_t sz2;
                void *src = mbpi_read_file(e + 2, &sz2);
                int bi2 = -1;      /* the model's host buffer of that tensor (any segment's input) */
                for (int q = 0; q < m->nbuf; q++)
                    if (!strcmp(m->bname[q], tok)) bi2 = q;
                if (bi2 < 0 || (size_t)sz2 != m->bsz[bi2] || m->nstage == 8) {
                    fprintf(stderr, "k3mm: %s: input %s missing or wrong size\n", m->name, tok);
                    exit(2);
                }
                m->stage_dst[m->nstage] = m->bptr[bi2];
                m->stage_src[m->nstage] = src;
                m->stage_n[m->nstage++] = (size_t)sz2;
            }
            if (f) fclose(f);
        } else if (!strcmp(ty, "qddpm")) {
            m->type = MT_QDDPM;
            qload(m, be, prio, a[0], 1);
            int64_t sb, tbz;
            m->win = mbpi_read_file(a[1], &sz);
            m->sch = mbpi_read_file(a[2], &sb);
            m->temb = mbpi_read_file(a[3], &tbz);
            m->steps = (int)(sb / (6 * 8));
            m->qx = qnamed(m, 0, 0, "x");
            m->qt = qnamed(m, 0, 0, "temb");
            m->qc = qnamed(m, 0, 0, "cond");
            m->qeps = xk_qnn_buf(m->qg[0], 1, 0);
            m->n = xk_qnn_io_bytes(m->qg[0], 0, xk_qnn_io_index(m->qg[0], 0, "x")) / 4;
            m->ne = xk_qnn_io_bytes(m->qg[0], 0, xk_qnn_io_index(m->qg[0], 0, "temb")) / 4;
            m->nc = xk_qnn_io_bytes(m->qg[0], 0, xk_qnn_io_index(m->qg[0], 0, "cond")) / 4;
            m->x = malloc(m->n * 4);
            add_unit(m, U_GLUE, 0, 0, GL_DD_INIT);
            for (int st = 0; st < m->steps; st++) {
                add_unit(m, U_GLUE, 0, st, GL_DD_PRE);
                add_unit(m, U_QNN, 0, 0, 0);
                add_unit(m, U_GLUE, 0, st, GL_DD_POST);
            }
        } else if (!strcmp(ty, "qseq")) {
            m->type = MT_QSEQ;
            qload(m, be, prio, a[0], 0);
            char ob[1024];
            snprintf(ob, sizeof ob, "%s", a[1]);
            for (char *sv, *c = strtok_r(ob, ",", &sv); c; c = strtok_r(NULL, ",", &sv)) add_unit(m, U_QNN, atoi(c), 0, 0);
        } else {
            fprintf(stderr, "k3mm: model type %s\n", ty);
            exit(2);
        }
#else
        fprintf(stderr, "k3mm: QNN model %s needs a build with -DXK_QNN\n", m->name);
        exit(2);
#endif
    } else if (!strcmp(ty, "hrun") || !strcmp(ty, "grun")) {
        char pp[3][560];
        snprintf(pp[0], sizeof pp[0], "%s.plan", a[0]); snprintf(pp[1], sizeof pp[1], "%s.wblob", a[0]);
        snprintf(pp[2], sizeof pp[2], "%s.cblob", a[0]);
        /* field layout: model NAME hrun PLAN_PREFIX INPUT.bin (no ATTN / ROWQ): re-scan */
        memset(a, 0, sizeof a);
        if (sscanf(line, "model %31s %15s %511s %511s", m->name, ty, a[0], a[1]) != 4) { fprintf(stderr, "k3mm: bad line: %s\n", line); exit(2); }
        snprintf(pp[0], sizeof pp[0], "%s.plan", a[0]); snprintf(pp[1], sizeof pp[1], "%s.wblob", a[0]);
        snprintf(pp[2], sizeof pp[2], "%s.cblob", a[0]);
        m->ng = 0;
        m->in = mbpi_read_file(a[1], &sz);
        int nops = 0;
        if (ty[0] == 'h') {
#ifdef XK_HTP
            static int hinit;
            /* lane sharing with QNN contexts (REPORT 14.1 / 16: --share = init bit 8, VTCM + HMX acquired per range) when the
             * models file also loads a QNN HTP context (g_htp_share) */
            if (!hinit) { htp_init(atoi(getenv("XK_HTP_POWER") ? getenv("XK_HTP_POWER") : "1") | (g_htp_share ? 0x100 : 0)); hinit = 1; }
            htp_graph *G = htp_load(pp[0], pp[1], pp[2], m->name);
            htp_prepare(G);
            m->xg = G; m->type = MT_HRUN; m->qkind = KIND_HTP; nops = G->g.n_ops;
            m->xn_in = G->g.n_in; m->xn_out = G->g.n_out;
            for (int i = 0; i < m->xn_in; i++) m->xin_b[i] = htp_tbytes(G, G->g.inputs[i]);
            for (int i = 0; i < m->xn_out; i++) m->xout_b[i] = htp_tbytes(G, G->g.outputs[i]);
            printf("HTPMODEL %s ops=%d cpu_fallback_ops=%d\n", m->name, nops, G->nfallback);
#else
            fprintf(stderr, "k3mm: hrun model %s needs -DXK_HTP\n", m->name); exit(2);
#endif
        } else {
#ifdef XK_AOCL
            static int ginit;
            if (!ginit) { if (xk_aocl_open()) { fprintf(stderr, "k3mm: aocl unavailable\n"); exit(2); } ginit = 1; }
            xk_aocl_graph *G = xk_aocl_load(pp[0], pp[1], pp[2], m->name);
            m->xg = G; m->type = MT_GRUN; m->qkind = KIND_GPU; nops = xk_aocl_n_ops(G);
            m->xn_in = xk_aocl_nio(G, 0); m->xn_out = xk_aocl_nio(G, 1);
            for (int i = 0; i < m->xn_in; i++) m->xin_b[i] = xk_aocl_io_bytes(G, 0, i);
            for (int i = 0; i < m->xn_out; i++) m->xout_b[i] = xk_aocl_io_bytes(G, 1, i);
            printf("AOCLMODEL %s ops=%d cpu_fallback_ops=%d\n", m->name, nops, xk_aocl_cpu_ops(G));
#else
            fprintf(stderr, "k3mm: grun model %s needs -DXK_AOCL\n", m->name); exit(2);
#endif
        }
        add_unit(m, U_GLUE, 0, 0, GL_X_IN);
        for (int i = 0; i < nops; i++) add_unit(m, U_XOP, 0, i, 0);
    } else if (!strcmp(ty, "ort")) {
#if defined(XK_ORT_EP)
        /* (k3-ort, A30 K3) model NAME ort 0 0 ONNX INPUT.bin: vendor ORT / SpaceMIT EP sessions, one Run per job */
        m->type = MT_ORT;
        m->ng = 0;
        m->ort = xk_ort_load(m->name, a[0], a[1]);
        add_unit(m, U_ORT, 0, 0, 0);
#elif defined(XK_ORT)
        /* model NAME ort ONNX INPUT.raw : one ONNX Runtime CPU inference per job (one unit) */
        memset(a, 0, sizeof a);
        if (sscanf(line, "model %31s %15s %511s %511s", m->name, ty, a[0], a[1]) != 4) { fprintf(stderr, "k3mm: bad ort line: %s\n", line); exit(2); }
        m->type = MT_ORT;
        m->ng = 0;
        m->ort = xk_ort_load(a[0], a[1]);
        if (!m->ort) exit(2);
        add_unit(m, U_ORT, 0, 0, 0);
        printf("ORTMODEL %s %s\n", m->name, a[0]);
#else
        fprintf(stderr, "mb-interp mm: ORT model %s needs -DXK_ORT (VENTUNO, make ventuno) or -DXK_ORT_EP (K3, make k3ort)\n", m->name);
        exit(2);
#endif
    } else if (!strcmp(ty, "synth")) {
        m->type = MT_SYNTH;
        m->ng = 0;
        const int nunits = atoi(a[0]);
        m->synth_work = atoi(a[1]);
        m->synth_out = aligned_alloc(64, 64 * 8);
        for (int u = 0; u < nunits; u++) add_unit(m, U_SYNTH, 0, 0, 0);
    } else {
        fprintf(stderr, "mb-interp mm: model type %s\n", ty);
        exit(2);
    }
copies:
    for (int i = 0; i < m->ng; i++) {
        mbpi_graph *g = &m->g[i][0];
        m->ops0[i] = malloc(sizeof(mbpi_op) * (size_t)g->n_ops);
        memcpy(m->ops0[i], g->ops, sizeof(mbpi_op) * (size_t)g->n_ops);
        m->g[i][1] = *g;
        m->g[i][1].ops = malloc(sizeof(mbpi_op) * (size_t)g->n_ops);
        memcpy(m->g[i][1].ops, m->ops0[i], sizeof(mbpi_op) * (size_t)g->n_ops);
    }
    if (m->type < MT_SYNTH || m->type == MT_SU) build_program(m);   /* consolidated: HEAD (run / ddpm / chunk) + k3 (su) */
    m->unsafe = calloc((size_t)m->nu + 1, 1);
    for (int k = 0; k < 3; k++) {
        m->optime[k] = calloc((size_t)m->nu, 8);
        m->opcount[k] = calloc((size_t)m->nu, 4);
    }
    g_nmodels++;
}

static int model_index_any(const char *name)
{   /* a node's model: NAME, or the first NAME@K */
    for (int i = 0; i < g_nmodels; i++)
        if (!strcmp(g_models[i].name, name)) return i;
    const size_t n = strlen(name);
    for (int i = 0; i < g_nmodels; i++)
        if (!strncmp(g_models[i].name, name, n) && g_models[i].name[n] == '@') return i;
    fprintf(stderr, "k3mm: no model %s\n", name);
    exit(2);
}
static int model_index(const char *name) __attribute__((unused));
static int model_index(const char *name)
{
    for (int i = 0; i < g_nmodels; i++)
        if (!strcmp(g_models[i].name, name)) return i;
    fprintf(stderr, "mb-interp mm: no model %s\n", name);
    exit(2);
}

/* prepare model m for the calling thread's kind; serialised (the fusion switches are process globals) */
static pthread_mutex_t g_prep_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_ddpm_hoist = 1;        /* --ddpm-hoist (default 1, as the mb-interp ddpm driver) */
static void walker_flags(int argc, char **argv);
static void prepare_model(mm_model *m, int kind)   /* kind = the copy: 0 X100, 1 A100, 2 A100 dc (--dc-mix) */
{
    pthread_mutex_lock(&g_prep_mu);
    const char cc = kind == 2 ? 'D' : kind ? 'A' : 'X';
    const int xa = m->xargc && (strchr(m->xcopies, cc) || strchr(m->xcopies, '*'));
    if (xa) {                                       /* A43d: this model's flags first, then the command line */
        char *mv[64 + 256];
        int n = 0;
        mv[n++] = g_cli_argv[0];
        for (int i = 0; i < m->xargc; i++) mv[n++] = m->xargv[i];
        for (int i = 1; i < g_cli_argc && n < 64 + 256; i++) mv[n++] = g_cli_argv[i];
        walker_flags(n, mv);
    }
    extern int k3_attn_mode, k3_rowq_mode;
    k3_attn_mode = m->attn;
    k3_rowq_mode = m->rowq;
    extern int k3_dc; extern const char *k3_dc_ops;
    const int dc_cli = k3_dc; const char *dc_ops_cli = k3_dc_ops;   /* --dc / --dc-ops on the command line */
    /* (k3_m5) producer-side plane writes (s8 / dc 16) live in one copy's op descriptors: a model whose jobs run on both
     * kinds hands its activations over in the NHWC tensors only */
    extern int k3_s8_pw, k3_dc_pw;
    const int s8pw_cli = k3_s8_pw, dcpw_cli = k3_dc_pw;
    if (m->kinds_used == 3 || g_dc_mix) { k3_s8_pw = 0; k3_dc_pw = 0; }
    if (m->dc) {                                    /* A43a dc line: only this model's A100 copy, its own op list */
        const int dcopy = g_dc_mix ? kind == 2 : kind != 0;   /* --dc-mix: copy 2 is the dc copy, copy 1 stays int8 */
        k3_dc = dcopy ? m->dc : 0;
        k3_dc_ops = dcopy && m->dc_ops[0] ? m->dc_ops : NULL;
    }
#if defined(__riscv) && !defined(K3_NO_IME)
    mbpi_backend = kind ? BK_A100 : BK_X100;
#else
    (void)kind;
#endif
    for (int i = 0; i < m->ng; i++) {
        char tag[96];
        snprintf(tag, sizeof tag, "%s_%s_g%d", m->name, kind == 2 ? "Adc" : kind ? "A" : "X", i);
        mbpi_prepare(&m->g[i][kind], tag);
        if (m->type == MT_LLM) mbpi_wblob_release(&m->g[i][kind]);   /* (suite-ports) wmap: raw pages back to the file */
    }
    if (m->type == MT_DDPM && m->steps > 1 && g_ddpm_hoist) {
        mbpi_graph *G = &m->g[0][kind];
        const int var[2] = {G->inputs[0], G->inputs[1]};
        m->ri[kind] = mbpi_rowinv_plan(G, var, 2);
        int ns, nsh;
        mbpi_rowinv_counts(m->ri[kind], &ns, &nsh);
        printf("ROWINV %s kind=%s skipped_ops=%d shortened_ops=%d\n", m->name, kind == 2 ? "Adc" : kind ? "A" : "X", ns, nsh);
    }
    m->prepared[kind] = 1;
    k3_dc = dc_cli; k3_dc_ops = dc_ops_cli; k3_s8_pw = s8pw_cli; k3_dc_pw = dcpw_cli;
    if (xa) {   /* restore the command-line flags; keep the walker-set state as it is after a plain prepare */
        const int be = mbpi_backend, am = k3_attn_mode, rm = k3_rowq_mode;
        walker_flags(g_cli_argc, g_cli_argv);
        mbpi_backend = be; k3_attn_mode = am; k3_rowq_mode = rm;
        k3_dc = dc_cli; k3_dc_ops = dc_ops_cli;
    }
    pthread_mutex_unlock(&g_prep_mu);
}

/* cut safety: a cut before unit u is unsafe if it falls inside a fused chain of a prepared copy:
 * row op + quantize (impl 4 at i, impl 2 at prep.npad) and fused attention (impl-2 ops closed by an impl-3 head) */
static void mark_unsafe(mm_model *m)
{
    extern int k3_dc_span(const mbpi_graph *, int, int *, int *);
    if (g_dc_mix && m->prepared[2])                 /* A43c: direct-conv chains of the dc copy */
        for (int u = 0; u < m->nu; u++) {
            if (m->u[u].type != U_OP || m->u[u].op != 0) continue;
            const mbpi_graph *g = &m->g[m->u[u].graph][2];
            for (int i = 0; i < g->n_ops; i++) {
                int lo, hi;
                if (k3_dc_span(g, i, &lo, &hi))
                    for (int j = lo + 1; j <= hi && j < g->n_ops; j++) m->unsafe[u + j] = 1;
            }
        }
    for (int k = 0; k < 3; k++) {
        if (!m->prepared[k]) continue;
        for (int u = 0; u < m->nu; u++) {
            if (m->u[u].type != U_OP || m->u[u].op != 0) continue;
            const int gi = m->u[u].graph;
            mbpi_graph *g = &m->g[gi][k];
            int open = -1;
            for (int i = 0; i < g->n_ops; i++) {
                const int im = g->ops[i].impl;
                if (im == 4) {
                    const int q = g->ops[i].prep.npad;
                    for (int j = i + 1; j <= q && j < g->n_ops; j++) m->unsafe[u + j] = 1;
                } else if (im == 2 && g->ops[i].dcskip) {
                    /* (k3_m5) skipped by the direct-conv plan: the work is in the direct conv (or its producer's plane
                     * writes); within one copy no hand-off crosses the cut, so it opens no chain (--dc-mix hand-offs
                     * between copies are covered by k3_dc_span above) */
                } else if (im == 2) {
                    int rowq_owned = i > 0 && g->ops[i - 1].impl == 4 && g->ops[i - 1].prep.npad == i;
                    if (!rowq_owned && open < 0) open = i;
                } else if (im == 3) {
                    if (open >= 0)
                        for (int j = open + 1; j <= i; j++) m->unsafe[u + j] = 1;
                    open = -1;
                }
            }
            if (open >= 0)
                for (int j = open + 1; j < g->n_ops; j++) m->unsafe[u + j] = 1;
        }
    }
}

/* ---- teams (gangs) ---------------------------------------------------------------------------------- */
typedef struct mm_team {
    int nw;
    int harts[MM_MAXH];
    _Alignas(64) _Atomic uint32_t sess;     /* token of the open session (futex word of helpers waiting to join) */
    _Atomic uint32_t skip;                  /* token of a session opened in skip mode */
    _Atomic uint32_t close;                 /* token of the closed session */
    _Atomic uint32_t sess_gen;              /* gen at the session's open */
    _Atomic int nsleep_sess;
    _Alignas(64) _Atomic uint32_t gen;      /* fork generation (futex word of helpers between forks) */
    _Atomic int nsleep_gen;
    int64_t n, grain;
    mbpi_range_fn fn;
    void *ctx;
    _Alignas(64) _Atomic int64_t next;      /* --team-dyn: next unclaimed unit of the current fork */
    _Alignas(64) _Atomic uint32_t ndone;    /* helpers done with the current fork (futex word of the master) */
    _Atomic int msleep;
    /* session hand-over: every helper leaves session s before the master opens session s + 1 (otherwise a helper
     * that arrives after a session without forks, e.g. a skipped one, would wait for a token already replaced) */
    _Alignas(64) _Atomic uint32_t left;     /* helper departures, monotone (futex word of the master) */
    _Atomic int lsleep;
    uint32_t nopened;                       /* sessions opened (written by the master hart only) */
    _Atomic uint32_t nospin;                /* A30: token of a session whose helpers sleep without spinning (U_ORT:
                                             * the helpers only reserve their harts; the EP's own workers run there) */
} mm_team;

int mbpi_team_size(void *t) { return ((mm_team *)t)->nw; }
/* --team-dyn 1 (default on --platform vq): forks are split dynamically (chunks of max(grain, n / (4 nw)) units
 * claimed from a shared counter) instead of the static contiguous split: the VENTUNO's A78s run at 2.11 / 2.36 GHz
 * and the NEON kernels are written for dynamic dispatch (neon-a78 INTERFACE.md). */
static int g_team_dyn;
int mbpi_team_static(void) { return !g_team_dyn; }
static void team_dyn_run(mm_team *T, int wid)
{
    const int64_t n = T->n, ch = T->grain > n / (4 * T->nw) ? T->grain : (n / (4 * T->nw) > 0 ? n / (4 * T->nw) : 1);
    for (;;) {
        const int64_t i0 = atomic_fetch_add_explicit(&T->next, ch, memory_order_relaxed);
        if (i0 >= n) break;
        T->fn(T->ctx, i0, i0 + ch < n ? i0 + ch : n, wid);
    }
}

typedef struct {
    uint64_t spins_ok, futex_waits, wakes, safety_to, lost_suspect, forks, fork_sleeps, breaths;
    double cpu_ms;
} mm_cnt;
static __thread mm_cnt *tc;

void mbpi_team_parallel(void *t_, int64_t n, int64_t grain, mbpi_range_fn fn, void *ctx)
{
    mm_team *T = t_;
    if (n <= 0) return;
    if (grain < 1) grain = 1;
    if (T->nw == 1 || n <= grain) {
        fn(ctx, 0, n, 0);
        return;
    }
    T->n = n;
    T->grain = grain;
    T->fn = fn;
    T->ctx = ctx;
    atomic_store_explicit(&T->ndone, 0, memory_order_relaxed);
    atomic_store_explicit(&T->next, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&T->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&T->nsleep_gen, memory_order_seq_cst) > 0) { fx_wake(&T->gen); tc->wakes++; }
    tc->forks++;
    if (g_team_dyn) team_dyn_run(T, 0);
    else {
        const int64_t u1 = n / T->nw;
        if (u1 > 0) fn(ctx, 0, u1, 0);
    }
    const uint32_t need = (uint32_t)(T->nw - 1);
    uint32_t d = atomic_load_explicit(&T->ndone, memory_order_acquire);
    if (d == need) return;
    const int64_t t0 = mm_now();
    while ((d = atomic_load_explicit(&T->ndone, memory_order_acquire)) != need) {
        if (mm_now() - t0 < g_team_spin_ns) { cpu_relax(); continue; }
        atomic_store_explicit(&T->msleep, 1, memory_order_seq_cst);
        d = atomic_load_explicit(&T->ndone, memory_order_seq_cst);
        if (d != need) { fx_wait(&T->ndone, d, 2000000); tc->fork_sleeps++; }
        atomic_store_explicit(&T->msleep, 0, memory_order_relaxed);
    }
}

static void team_leave(mm_team *T)
{
    atomic_fetch_add_explicit(&T->left, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&T->lsleep, memory_order_seq_cst)) fx_wake(&T->left);
}

/* helper side of a session: serve forks until close; returns 0 when served, 1 when the session was a skip */
static int team_serve(mm_team *T, int wid, uint32_t tok)
{
    /* join: wait for the master to open session tok */
    int64_t t0 = mm_now();
    while (atomic_load_explicit(&T->sess, memory_order_acquire) != tok) {
        if (mm_now() - t0 < g_spin_ns) { cpu_relax(); continue; }
        atomic_fetch_add_explicit(&T->nsleep_sess, 1, memory_order_seq_cst);
        const uint32_t s = atomic_load_explicit(&T->sess, memory_order_seq_cst);
        if (s != tok) { fx_wait(&T->sess, s, 2000000); tc->futex_waits++; }
        atomic_fetch_sub_explicit(&T->nsleep_sess, 1, memory_order_relaxed);
    }
    if (atomic_load_explicit(&T->skip, memory_order_acquire) == tok) { team_leave(T); return 1; }
    uint32_t seen = atomic_load_explicit(&T->sess_gen, memory_order_acquire);
    for (;;) {
        uint32_t g = atomic_load_explicit(&T->gen, memory_order_acquire);
        if (g == seen) {
            t0 = mm_now();
            const int64_t lim = atomic_load_explicit(&T->nospin, memory_order_acquire) == tok ? 0 : g_team_spin_ns;
            while ((g = atomic_load_explicit(&T->gen, memory_order_acquire)) == seen) {
                if (mm_now() - t0 < lim) { cpu_relax(); continue; }
                atomic_fetch_add_explicit(&T->nsleep_gen, 1, memory_order_seq_cst);
                g = atomic_load_explicit(&T->gen, memory_order_seq_cst);
                if (g == seen) { fx_wait(&T->gen, seen, 2000000); tc->futex_waits++; }
                atomic_fetch_sub_explicit(&T->nsleep_gen, 1, memory_order_relaxed);
            }
        }
        seen = g;
        if (atomic_load_explicit(&T->close, memory_order_acquire) == tok) { team_leave(T); return 0; }
        const int64_t n = T->n, nw = T->nw;
        if (g_team_dyn) team_dyn_run(T, wid);
        else {
            const int64_t u0 = n * wid / nw, u1 = n * (wid + 1) / nw;
            if (u1 > u0) T->fn(T->ctx, u0, u1, wid);
        }
        const uint32_t v = atomic_fetch_add_explicit(&T->ndone, 1, memory_order_seq_cst) + 1;
        if (v == (uint32_t)(nw - 1) && atomic_load_explicit(&T->msleep, memory_order_seq_cst)) fx_wake(&T->ndone);
        rt_breath();
    }
}

static void team_open(mm_team *T, uint32_t tok, int skip)
{
    const uint32_t need = (uint32_t)(T->nw - 1) * T->nopened;
    uint32_t l = atomic_load_explicit(&T->left, memory_order_acquire);
    if (l != need) {
        const int64_t t0 = mm_now();
        while ((l = atomic_load_explicit(&T->left, memory_order_acquire)) != need) {
            if (mm_now() - t0 < g_spin_ns) { cpu_relax(); continue; }
            atomic_store_explicit(&T->lsleep, 1, memory_order_seq_cst);
            l = atomic_load_explicit(&T->left, memory_order_seq_cst);
            if (l != need) { fx_wait(&T->left, l, 2000000); tc->futex_waits++; }
            atomic_store_explicit(&T->lsleep, 0, memory_order_relaxed);
        }
    }
    T->nopened++;
    if (skip) atomic_store_explicit(&T->skip, tok, memory_order_relaxed);
    atomic_store_explicit(&T->sess_gen, atomic_load_explicit(&T->gen, memory_order_relaxed), memory_order_relaxed);
    atomic_store_explicit(&T->sess, tok, memory_order_seq_cst);
    if (atomic_load_explicit(&T->nsleep_sess, memory_order_seq_cst) > 0) { fx_wake(&T->sess); tc->wakes++; }
}
static void team_close(mm_team *T, uint32_t tok)
{
    atomic_store_explicit(&T->close, tok, memory_order_relaxed);
    atomic_fetch_add_explicit(&T->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&T->nsleep_gen, memory_order_seq_cst) > 0) { fx_wake(&T->gen); tc->wakes++; }
}

/* ---- tables ------------------------------------------------------------------------------------------ */
typedef struct { char name[32]; int model, lane; double period_ms, deadline_ms; } mm_node;
typedef struct {
    int id, node, inst, group, job, u0, u1, root, ncpu, npred, team, kind, model, impl, copy;
    int cpus[MM_MAXH];
    int pred[MM_MAXPRED], eoff[MM_MAXPRED];
    double start_ms, dur_ms, rem_ms, rel_ms, dl_ms;
} mm_entry;
typedef struct { int entry, role, wid; } mm_item;     /* role 0 master, 1 helper */
typedef struct { int32_t entry, epoch; int64_t st, en; int16_t cpu, status; } mm_rec;
typedef struct {
    char path[512];
    double hyper_ms, dur_s;
    int epochs, warm, nnodes, njobs, nent, nteams;
    mm_node *nodes;
    mm_entry *ent;
    mm_item *list[MM_MAXW];       /* per walker slot (S8: slot MM_LANE0 + h = CPU hart h's lane walker) */
    int nlist[MM_MAXW];
    mm_team *teams;
    /* run state */
    _Atomic uint32_t *done;      /* done[e] = epoch + 1 */
    _Atomic uint64_t *wmask;     /* walker slots waiting on entry e */
    _Atomic uint32_t *drop;      /* drop[job] = epoch + 1 */
    int64_t t0;
} mm_table;
static mm_table *g_tab;
static int g_ntab;

static void die(const char *what, const char *path) { fprintf(stderr, "mb-interp mm: %s in %s\n", what, path); exit(2); }

static void load_table(mm_table *T, const char *path)
{
    snprintf(T->path, sizeof T->path, "%s", path);
    FILE *f0 = fopen(path, "r");
    if (!f0) die("cannot open", path);
    /* drop '#' comment lines, then parse the rest as one token stream */
    size_t cap = 1 << 20, len = 0;
    char *txt = malloc(cap), line[1 << 16];
    while (fgets(line, sizeof line, f0)) {
        if (line[0] == '#') continue;
        size_t n = strlen(line);
        if (len + n + 1 > cap) { cap = 2 * (len + n + 1); txt = realloc(txt, cap); }
        memcpy(txt + len, line, n);
        len += n;
    }
    txt[len] = 0;
    fclose(f0);
    FILE *f = fmemopen(txt, len + 1, "r");
    char key[64];
    int ver;
    if (fscanf(f, "%63s %d", key, &ver) != 2 || strcmp(key, "MMTABLE")) die("not a table", path);
    if (ver < 1 || ver > 3) die("table version", path);
    if (fscanf(f, " hyper_ms %lf epochs %d warm %d dur_s %lf", &T->hyper_ms, &T->epochs, &T->warm, &T->dur_s) != 4)
        die("bad header", path);
    if (fscanf(f, " nodes %d", &T->nnodes) != 1) die("nodes", path);
    T->nodes = calloc((size_t)T->nnodes, sizeof(mm_node));
    for (int i = 0; i < T->nnodes; i++) {
        char mn[32];
        if (fscanf(f, " node %31s %31s %lf %lf", T->nodes[i].name, mn, &T->nodes[i].period_ms,
                   &T->nodes[i].deadline_ms) != 4)
            die("node line", path);
        /* MMTABLE 2 (A16a): a fifth field per node, the S8 lane boost (0 = shared walker) */
        if (ver >= 2 && (fscanf(f, "%d", &T->nodes[i].lane) != 1 || T->nodes[i].lane < 0)) die("node lane", path);
        T->nodes[i].model = model_index_any(mn);
    }
    if (fscanf(f, " jobs %d entries %d", &T->njobs, &T->nent) != 2) die("jobs/entries", path);
    T->ent = calloc((size_t)T->nent, sizeof(mm_entry));
    for (int i = 0; i < T->nent; i++) {
        mm_entry *e = &T->ent[i];
        if (fscanf(f, " e %d %d %d %d %d %d %d %lf %lf %lf %lf %lf %d %d", &e->id, &e->node, &e->inst, &e->group,
                   &e->job, &e->u0, &e->u1, &e->start_ms, &e->dur_ms, &e->rem_ms, &e->rel_ms, &e->dl_ms, &e->root,
                   &e->ncpu) != 14 || e->id != i || e->ncpu < 1 || e->ncpu > MM_MAXH)
            die("entry line", path);
        for (int c = 0; c < e->ncpu; c++)
            if (fscanf(f, "%d", &e->cpus[c]) != 1) die("entry cpus", path);
        if (fscanf(f, "%d", &e->npred) != 1 || e->npred > MM_MAXPRED) die("entry preds", path);
        for (int p = 0; p < e->npred; p++)
            if (fscanf(f, "%d %d", &e->pred[p], &e->eoff[p]) != 2) die("entry pred", path);
        e->impl = 0;
        if (ver >= 3 && (fscanf(f, "%d", &e->impl) != 1 || e->impl < 0 || e->impl > 1)) die("entry impl", path);
        e->kind = hart_kind(e->cpus[0]);
        for (int c = 1; c < e->ncpu; c++)
            if (hart_kind(e->cpus[c]) != e->kind) die("entry spans two kinds", path);
        if (e->kind >= KIND_HTP && e->ncpu != 1) die("accelerator entry wider than one lane", path);
        {   /* MODEL@K for this kind if loaded, else MODEL */
            char nm[48];
            snprintf(nm, sizeof nm, "%s", g_models[T->nodes[e->node].model].name);
            if (strchr(nm, '@')) *strchr(nm, '@') = 0;
            snprintf(nm + strlen(nm), sizeof nm - strlen(nm), "@%c", kind_letter(e->kind));
            e->model = T->nodes[e->node].model;
            for (int q = 0; q < g_nmodels; q++)
                if (!strcmp(g_models[q].name, nm)) e->model = q;
        }
        mm_model *m = &g_models[e->model];
        if (m->qkind ? m->qkind != e->kind : e->kind >= KIND_HTP) die("entry kind has no implementation of its model", path);
        /* A43a: a dc model runs only its A100 dc copy (impl 1); impl 1 only for dc models on the A100 */
        if (e->impl && !e->kind) die("impl 1 entry on the X100", path);
        if (e->impl && !m->dc) die("impl 1 entry of a model without a dc line", path);
        if (m->dc && !e->impl && !g_dc_mix) die("dc model entry without impl 1 (one implementation per job)", path);
        /* the prepared copy the entry runs: X100 0; A100 1 (without --dc-mix a dc model's copy 1 is its dc copy);
         * --dc-mix: impl 1 -> the dc copy 2 */
        /* merge note (ventuno-scenarios): accelerator kinds (VENTUNO HTP 2 / GPU 3) keep main's optime slot kind & 1;
         * their models have no U_OP units, so the copy only indexes optime / opcount there */
        e->copy = e->kind >= KIND_HTP ? (e->kind & 1) : !e->kind ? 0 : (g_dc_mix && e->impl ? 2 : 1);
        if (e->u1 == -1) e->u1 = m->nu;     /* (suite-ports) U1 -1 = to the end of the job (profile / gate tables) */
        if (e->u0 < 0 || e->u1 > m->nu || e->u0 >= e->u1) die("entry unit range", path);
        m->kinds_used |= 1 << e->kind;
    }
    int nl;
    if (fscanf(f, " lists %d", &nl) != 1) die("lists", path);
    for (int i = 0; i < nl; i++) {
        int lab, n;
        if (fscanf(f, " l %d %d", &lab, &n) != 2 || n < 0) die("list line", path);
        int *ids = calloc((size_t)n + 1, sizeof(int));
        for (int k = 0; k < n; k++)
            if (fscanf(f, "%d", &ids[k]) != 1 || ids[k] < 0 || ids[k] >= T->nent) die("list entry", path);
        /* S8 lane lists (A16a): label 32 + h; in a version-2 table, label 16 + h holding lane-node entries is the
         * deployed A16a form (proxy-hart lists hold no lane-node entries) */
        int h = lab, lane = 0;
        if (lab >= MM_LANE_FILE0 && lab < MM_LANE_FILE0 + 16) { h = lab - MM_LANE_FILE0; lane = 1; }
        else if (ver >= 2 && lab >= 16 && lab < 32 && n > 0 && T->nodes[T->ent[ids[0]].node].lane) { h = lab - 16; lane = 1; }
        else if (lab < 0 || lab >= MM_MAXH) die("list line", path);
        const int slot = lane ? MM_LANE0 + h : h;
        if (T->list[slot]) die("two lists for one walker", path);
        T->list[slot] = calloc((size_t)n + 1, sizeof(mm_item));
        T->nlist[slot] = n;
        for (int k = 0; k < n; k++) {
            const int e = ids[k];
            /* S8c: a lane walker runs only width-1 entries of lane nodes (no gang slices in a lane) */
            if (lane && (T->ent[e].ncpu != 1 || !T->nodes[T->ent[e].node].lane)) die("lane list entry", path);
            if (!lane && T->nodes[T->ent[e].node].lane) die("lane node entry in a shared list", path);
            T->list[slot][k].entry = e;
            T->list[slot][k].role = T->ent[e].cpus[0] != h;
            int w = -1;
            for (int c = 0; c < T->ent[e].ncpu; c++)
                if (T->ent[e].cpus[c] == h) w = c;
            if (w < 0) die("hart not in entry", path);
            T->list[slot][k].wid = w;
        }
        free(ids);
    }
    fclose(f);
    free(txt);
    /* teams: one per distinct CPU set of width > 1 */
    T->teams = calloc((size_t)T->nent + 1, sizeof(mm_team));
    for (int i = 0; i < T->nent; i++) {
        mm_entry *e = &T->ent[i];
        e->team = -1;
        if (e->ncpu == 1) continue;
        for (int t = 0; t < T->nteams && e->team < 0; t++)
            if (T->teams[t].nw == e->ncpu && !memcmp(T->teams[t].harts, e->cpus, sizeof(int) * (size_t)e->ncpu))
                e->team = t;
        if (e->team < 0) {
            e->team = T->nteams++;
            T->teams[e->team].nw = e->ncpu;
            memcpy(T->teams[e->team].harts, e->cpus, sizeof(int) * (size_t)e->ncpu);
        }
    }
    T->done = calloc((size_t)T->nent, sizeof(uint32_t));
    T->wmask = calloc((size_t)T->nent, sizeof(uint64_t));
    T->drop = calloc((size_t)T->njobs + 1, sizeof(uint32_t));
}

/* ---- walker threads ------------------------------------------------------------------------------- */
typedef struct {
    int hart, slot, lane;                     /* slot = hart (shared / proxy walker) or MM_LANE0 + hart (S8 lane) */
    mm_team solo;                             /* width-1 team: the hart's default mbpi_cur_team */
    _Alignas(64) _Atomic uint32_t wword;      /* own futex word */
    mm_cnt cnt;
    mm_rec *rec;
    int nrec, caprec;
    int ok;
} mm_hart;
static mm_hart g_h[MM_MAXW];
static int g_used[MM_MAXW], g_shed, g_lane_boost = 1;
static pthread_barrier_t g_bar;
static _Atomic uint32_t g_fin;            /* walkers finished with the current table (futex word of main) */
static _Atomic uint32_t g_t0_word;
static int64_t g_t0_ns;

static void publish(mm_table *T, int e, uint32_t v)
{
    atomic_store_explicit(&T->done[e], v, memory_order_seq_cst);
    uint64_t m = atomic_load_explicit(&T->wmask[e], memory_order_seq_cst);
    while (m) {
        const int h = __builtin_ctzll(m);
        m &= m - 1;
        atomic_fetch_add_explicit(&g_h[h].wword, 1, memory_order_seq_cst);
        fx_wake(&g_h[h].wword);
        tc->wakes++;
    }
}

static void wait_done(mm_table *T, mm_hart *me, int e, uint32_t need)
{
    if (atomic_load_explicit(&T->done[e], memory_order_acquire) >= need) return;
    const int64_t t0 = mm_now();
    while (mm_now() - t0 < g_spin_ns)
        if (atomic_load_explicit(&T->done[e], memory_order_acquire) >= need) { me->cnt.spins_ok++; return; }
    atomic_fetch_or_explicit(&T->wmask[e], 1ull << me->slot, memory_order_seq_cst);
    for (;;) {
        const uint32_t w = atomic_load_explicit(&me->wword, memory_order_seq_cst);
        if (atomic_load_explicit(&T->done[e], memory_order_seq_cst) >= need) break;
        me->cnt.futex_waits++;
        if (fx_wait(&me->wword, w, 2000000) < 0) {
            me->cnt.safety_to++;
            if (atomic_load_explicit(&T->done[e], memory_order_seq_cst) >= need) me->cnt.lost_suspect++;
        }
    }
    atomic_fetch_and_explicit(&T->wmask[e], ~(1ull << me->slot), memory_order_seq_cst);
}

static void record(mm_hart *me, int e, int ep, int64_t st, int64_t en, int status)
{
    if (me->nrec == me->caprec) {
        me->caprec = me->caprec ? 2 * me->caprec : 4096;
        me->rec = realloc(me->rec, sizeof(mm_rec) * (size_t)me->caprec);
    }
    me->rec[me->nrec++] = (mm_rec){e, ep, st, en, (int16_t)sched_getcpu(), (int16_t)status};
}

static void walk(mm_table *T, mm_hart *me)
{
    const int h = me->slot, n = T->nlist[h];
    const int64_t H = (int64_t)(T->hyper_ms * 1e6);
    const int64_t t0 = T->t0;
    for (int ep = 0; ep < T->epochs; ep++) {
        const uint32_t v = (uint32_t)ep + 1;
        for (int k = 0; k < n; k++) {
            const mm_item *it = &T->list[h][k];
            mm_entry *e = &T->ent[it->entry];
            mm_team *tm = e->team >= 0 ? &T->teams[e->team] : NULL;
            const uint32_t tok = (uint32_t)(ep + 1) * (uint32_t)T->nent + (uint32_t)e->id + 1u;
            if (it->role == 1) {
                team_serve(tm, it->wid, tok);
                continue;
            }
            mm_model *m = &g_models[e->model];
            for (int p = 0; p < e->npred; p++) {
                const int ne = ep - e->eoff[p];
                if (ne >= 0) wait_done(T, me, e->pred[p], (uint32_t)ne + 1);
            }
            int status = 0;
            const int64_t base = t0 + (int64_t)ep * H;
            if (e->root && H > 0 && !atomic_load_explicit(&g_stop, memory_order_relaxed)) {
                const int64_t gate = base + (int64_t)(e->start_ms * 1e6);
                if (mm_now() < gate - 200000) sleep_until(gate - 200000);
                while (mm_now() < gate && !atomic_load_explicit(&g_stop, memory_order_relaxed)) cpu_relax();
            }
            const int64_t st = mm_now();
            if (atomic_load_explicit(&g_stop, memory_order_relaxed)) status = 3;
            else if (atomic_load_explicit(&T->drop[e->job], memory_order_acquire) == v) status = 1;
            else if (g_shed && H > 0 && st + (int64_t)(e->rem_ms * 1e6) > base + (int64_t)(e->dl_ms * 1e6)) {
                atomic_store_explicit(&T->drop[e->job], v, memory_order_release);
                status = 2;
            }
            if (status) {
                if (tm) team_open(tm, tok, 1);
                const int64_t en = mm_now();
                publish(T, e->id, v);
                record(me, e->id, ep, st, en, status);
                continue;
            }
            if (tm) {
#ifdef XK_ORT_EP
                if (m->type == MT_ORT) atomic_store_explicit(&tm->nospin, tok, memory_order_release);
#endif
                team_open(tm, tok, 0);
                mbpi_cur_team = tm;
            }
            run_units(m, e->copy, e->u0, e->u1);
            if (tm) {
                mbpi_cur_team = &me->solo;
                team_close(tm, tok);
            }
            const int64_t en = mm_now();
            publish(T, e->id, v);
            record(me, e->id, ep, st, en, 0);
        }
    }
}

/* ---- slip-ahead (hw-suite H26 (c) xsa; opt-in XW_SLIP_AHEAD=1, off by default: walk above is the default path) ----------
 * Port of XPU-RT hw-suite-slip-k1 (runtime/walker/src/xw_core.c, walk_epoch_sa) to this walker. A hard periodic entry (node
 * period < hyper_ms, or the nodes named in XW_SLIP_NODES) whose gate (base + start) has passed and whose preds are done may
 * run on a lane before the non-periodic items that precede it in that lane's list and have not started (decisions only at
 * item boundaries, no preemption). A lane's candidate is its first not-run periodic item P with only non-periodic,
 * not-started items before it (P may be its next item). P commits (under one futex lock) when every other lane of P is idle
 * at a boundary with candidate P, and every lane of P then runs it next; a lane holds while each other lane of P is that or
 * busy inside an item, and otherwise continues in order. Items started in order are joined in list order; an in-order start
 * waits while a lane of the item is committed to a slip placed after it (sa_may_start). Waits poll (XW_SLIP_POLL_US, 50 us) with the slip check in
 * between. XWSLIP / SLIPSUM lines after the RESULT line. Not with --shed. */
typedef struct { int32_t ep, entry, skipped, nskip; int64_t t; } sa_slip;
typedef struct {
    uint8_t *per;
    _Atomic uint32_t *started;          /* epoch + 1 once started in order or committed */
    _Atomic uint32_t *committed;        /* epoch + 1 once a slip committed it (every lane of it runs it next) */
    uint8_t *ran[MM_MAXW];
    sa_slip *slip[MM_MAXW];
    int nslip[MM_MAXW], capslip[MM_MAXW];
} sa_tab;
static int g_sa;
static int64_t g_sa_poll_ns = 50000;
static sa_tab *g_sat;
static _Atomic uint32_t g_sa_lk;
static const mm_table *g_sa_tab[MM_MAXW];
static uint32_t g_sa_ev[MM_MAXW];
static int g_sa_k[MM_MAXW];
static int g_sa_busy[MM_MAXW];
static int g_sa_cur[MM_MAXW];
static __thread uint64_t t_sa_wk;

static void sa_lock(void)
{
    uint32_t c = 0;
    for (int i = 0; i < 64; i++) {
        c = 0;
        if (atomic_compare_exchange_strong_explicit(&g_sa_lk, &c, 1, memory_order_acquire, memory_order_relaxed)) return;
        cpu_relax();
    }
    if (c != 2) c = atomic_exchange_explicit(&g_sa_lk, 2, memory_order_acquire);
    while (c != 0) {
        fx_wait(&g_sa_lk, 2, 1000000);
        c = atomic_exchange_explicit(&g_sa_lk, 2, memory_order_acquire);
    }
}
static void sa_unlock(void)
{
    if (atomic_fetch_sub_explicit(&g_sa_lk, 1, memory_order_release) != 1) {
        atomic_store_explicit(&g_sa_lk, 0, memory_order_release);
        fx_wake(&g_sa_lk);
    }
}
static void sa_wake(int s) { t_sa_wk |= 1ull << s; }
static void sa_unlock_wake(void)
{
    uint64_t m = t_sa_wk;
    t_sa_wk = 0;
    sa_unlock();
    while (m) {
        const int s = __builtin_ctzll(m);
        m &= m - 1;
        atomic_fetch_add_explicit(&g_h[s].wword, 1, memory_order_seq_cst);
        fx_wake(&g_h[s].wword);
    }
}
static int sa_slot(const mm_table *T, const mm_entry *e, int c) { return T->nodes[e->node].lane ? MM_MAXH + e->cpus[c] : e->cpus[c]; }
static int sa_preds_done(const mm_table *T, const mm_entry *e, int ep)
{
    for (int p = 0; p < e->npred; p++) {
        const int ne = ep - e->eoff[p];
        if (ne >= 0 && atomic_load_explicit(&T->done[e->pred[p]], memory_order_acquire) < (uint32_t)ne + 1) return 0;
    }
    return 1;
}
static int sa_cand(const mm_table *T, const sa_tab *S, int h, int k, const uint8_t *ran, uint32_t v)
{
    for (int j = k; j < T->nlist[h]; j++) {
        if (ran[j]) continue;
        const int e = T->list[h][j].entry;
        if (S->per[T->ent[e].node]) return j;
        if (atomic_load_explicit(&S->started[e], memory_order_acquire) == v) return -1;
    }
    return -1;
}
enum { SA_NONE, SA_HOLD, SA_RUN };
static int sa_eval(mm_table *T, sa_tab *S, mm_hart *me, int ep, int64_t base, int k, const uint8_t *ran, int *jout)
{
    const int h = me->slot;
    const uint32_t v = (uint32_t)ep + 1;
    const int j = atomic_load_explicit(&g_stop, memory_order_relaxed) ? -1 : sa_cand(T, S, h, k, ran, v);
    if (j < 0) return SA_NONE;
    const mm_item *it = &T->list[h][j];
    const mm_entry *e = &T->ent[it->entry];
    if (atomic_load_explicit(&S->committed[e->id], memory_order_acquire) == v) { *jout = j; return SA_RUN; }
    if (atomic_load_explicit(&S->started[e->id], memory_order_acquire) == v) return SA_NONE;   /* in order: joined in list order */
    if (!sa_preds_done(T, e, ep) || (e->root && T->hyper_ms > 0 && mm_now() < base + (int64_t)(e->start_ms * 1e6))) return SA_NONE;
    int all = 1, hold = 1;
    for (int c = 0; c < e->ncpu; c++) {
        const int s = sa_slot(T, e, c);
        if (s == h) continue;
        if (g_sa_busy[s]) { all = 0; continue; }
        if (g_sa_tab[s] == T && g_sa_ev[s] == v) {
            const int js = sa_cand(T, S, s, g_sa_k[s], S->ran[s], v);
            if (js >= 0 && T->list[s][js].entry == e->id) continue;
        }
        all = hold = 0;
    }
    if (all) {
        atomic_store_explicit(&S->committed[e->id], v, memory_order_release);
        atomic_store_explicit(&S->started[e->id], v, memory_order_release);
        for (int c = 0; c < e->ncpu; c++) {
            const int s = sa_slot(T, e, c);
            if (s != h) sa_wake(s);
        }
        *jout = j;
        return SA_RUN;
    }
    return hold ? SA_HOLD : SA_NONE;
}
/* may `me` start its next item N in order now? Not while another lane of N is inside, or about to run, a committed slip placed
 * after N in that lane's list (XPU-RT hw-suite-slip-k1 sa_may_start; K1 job b09861) */
static int sa_may_start(const mm_table *T, const sa_tab *S, const mm_hart *me, const mm_entry *N, uint32_t v)
{
    for (int c = 0; c < N->ncpu; c++) {
        const int s = sa_slot(T, N, c);
        if (s == me->slot || g_sa_tab[s] != T || g_sa_ev[s] != v) continue;
        int pos = -1;
        for (int q = g_sa_k[s]; q < T->nlist[s] && pos < 0; q++)
            if (T->list[s][q].entry == N->id) pos = q;
        if (pos < 0) continue;
        if (g_sa_busy[s]) {
            if (g_sa_cur[s] > pos) return 0;
            continue;
        }
        const int js = sa_cand(T, S, s, g_sa_k[s], S->ran[s], v);
        if (js > pos && atomic_load_explicit(&S->committed[T->list[s][js].entry], memory_order_acquire) == v) return 0;
    }
    return 1;
}
static void sa_master(mm_table *T, mm_hart *me, int k, int ep, int64_t st)
{
    const mm_item *it = &T->list[me->slot][k];
    mm_entry *e = &T->ent[it->entry];
    mm_team *tm = e->team >= 0 ? &T->teams[e->team] : NULL;
    const uint32_t v = (uint32_t)ep + 1;
    const uint32_t tok = (uint32_t)(ep + 1) * (uint32_t)T->nent + (uint32_t)e->id + 1u;
    mm_model *m = &g_models[T->nodes[e->node].model];
    int status = 0;
    if (atomic_load_explicit(&g_stop, memory_order_relaxed)) status = 3;
    else if (atomic_load_explicit(&T->drop[e->job], memory_order_acquire) == v) status = 1;
    if (status) {
        if (tm) team_open(tm, tok, 1);
        const int64_t en = mm_now();
        publish(T, e->id, v);
        record(me, e->id, ep, st, en, status);
        return;
    }
    if (tm) {
        team_open(tm, tok, 0);
        mbpi_cur_team = tm;
    }
    run_units(m, e->copy, e->u0, e->u1);
    if (tm) {
        mbpi_cur_team = &me->solo;
        team_close(tm, tok);
    }
    const int64_t en = mm_now();
    publish(T, e->id, v);
    record(me, e->id, ep, st, en, 0);
}
static void sa_poll_wait(mm_table *T, mm_hart *me, int pe, int ep, int64_t until)
{
    const int64_t now = mm_now();
    int64_t to = g_sa_poll_ns;
    if (until > 0 && until - now < to) to = until - now;
    if (to <= 0) return;
    const uint32_t w = atomic_load_explicit(&me->wword, memory_order_seq_cst);
    if (pe >= 0) {
        atomic_fetch_or_explicit(&T->wmask[pe], 1u << me->slot, memory_order_seq_cst);
        if (atomic_load_explicit(&T->done[pe], memory_order_seq_cst) < (uint32_t)ep + 1) { fx_wait(&me->wword, w, to); me->cnt.futex_waits++; }
        atomic_fetch_and_explicit(&T->wmask[pe], ~(1u << me->slot), memory_order_seq_cst);
    } else {
        fx_wait(&me->wword, w, to);
        me->cnt.futex_waits++;
    }
}
static void walk_epoch_sa(mm_table *T, sa_tab *S, mm_hart *me, int ep, int64_t base)
{
    const int h = me->slot, n = T->nlist[h];
    const int64_t H = (int64_t)(T->hyper_ms * 1e6);
    const int64_t margin = 200000;
    const uint32_t v = (uint32_t)ep + 1;
    uint8_t *ran = S->ran[h];
    int k = 0;
    sa_lock();
    if (n) memset(ran, 0, (size_t)n);
    g_sa_tab[h] = T; g_sa_ev[h] = v; g_sa_k[h] = 0;
    sa_unlock();
    while (k < n) {
        const mm_item *ik = &T->list[h][k];
        const mm_entry *ek = &T->ent[ik->entry];
        const int64_t gate = ek->root && H > 0 ? base + (int64_t)(ek->start_ms * 1e6) : 0;
        int j = -1;
        const int64_t t_spin = mm_now();
        for (;;) {
            sa_lock();
            int act = sa_eval(T, S, me, ep, base, k, ran, &j);
            if (act == SA_NONE) {
                const int64_t now = mm_now();
                if (ik->role == 0) {
                    if (sa_preds_done(T, ek, ep) && (!gate || now >= gate || atomic_load_explicit(&g_stop, memory_order_relaxed)) &&
                        sa_may_start(T, S, me, ek, v)) {
                        atomic_store_explicit(&S->started[ek->id], v, memory_order_release);
                        for (int c = 1; c < ek->ncpu; c++) sa_wake(sa_slot(T, ek, c));
                        j = k;
                        act = SA_RUN;
                    }
                } else if (atomic_load_explicit(&S->started[ek->id], memory_order_acquire) == v) {
                    j = k;
                    act = SA_RUN;
                }
            }
            if (act == SA_RUN) { g_sa_busy[h] = 1; g_sa_cur[h] = j; }
            sa_unlock_wake();
            if (act == SA_RUN) break;
            const int64_t now = mm_now();
            if (act == SA_NONE && ik->role == 0 && sa_preds_done(T, ek, ep) && gate && now < gate) {
                if (now >= gate - margin) {
                    while (mm_now() < gate && !atomic_load_explicit(&g_stop, memory_order_relaxed)) cpu_relax();
                    continue;
                }
                sa_poll_wait(T, me, -1, ep, gate - margin);
                continue;
            }
            if (now - t_spin < g_spin_ns) { cpu_relax(); continue; }
            int pe = -1;
            if (ik->role == 0)
                for (int p = 0; p < ek->npred && pe < 0; p++) {
                    const int ne = ep - ek->eoff[p];
                    if (ne == ep && atomic_load_explicit(&T->done[ek->pred[p]], memory_order_acquire) < (uint32_t)ne + 1) pe = ek->pred[p];
                }
            sa_poll_wait(T, me, pe, ep, 0);
        }
        const mm_item *it = &T->list[h][j];
        const int64_t st = mm_now();
        if (j != k && S->nslip[h] < S->capslip[h]) {
            int ns = 0;
            for (int q = k; q < j; q++) ns += !ran[q];
            S->slip[h][S->nslip[h]++] = (sa_slip){ep, it->entry, ik->entry, ns, st};
        }
        if (it->role == 1) {
            const mm_entry *e = &T->ent[it->entry];
            team_serve(&T->teams[e->team], it->wid, (uint32_t)(ep + 1) * (uint32_t)T->nent + (uint32_t)e->id + 1u);
        } else sa_master(T, me, j, ep, st);
        sa_lock();
        ran[j] = 1;
        while (k < n && ran[k]) k++;
        g_sa_k[h] = k;
        g_sa_busy[h] = 0;
        sa_unlock();
    }
}
static void walk_sa(mm_table *T, mm_hart *me, int t)
{
    const int64_t H = (int64_t)(T->hyper_ms * 1e6);
    for (int ep = 0; ep < T->epochs; ep++) walk_epoch_sa(T, &g_sat[t], me, ep, T->t0 + (int64_t)ep * H);
}
static void sa_setup(void)
{
    g_sat = calloc((size_t)g_ntab + 1, sizeof *g_sat);
    const char *nl = getenv("XW_SLIP_NODES");
    for (int t = 0; t < g_ntab; t++) {
        mm_table *T = &g_tab[t];
        sa_tab *S = &g_sat[t];
        S->per = calloc((size_t)T->nnodes + 1, 1);
        int np = 0;
        char names[256] = "";
        for (int i = 0; i < T->nnodes; i++) {
            if (nl && *nl) {
                const size_t ln = strlen(T->nodes[i].name);
                for (const char *q = nl; *q;) {
                    const char *end = strchr(q, ',');
                    if (!end) end = q + strlen(q);
                    if ((size_t)(end - q) == ln && !strncmp(q, T->nodes[i].name, ln)) S->per[i] = 1;
                    q = *end ? end + 1 : end;
                }
            } else S->per[i] = T->hyper_ms > 0 && T->nodes[i].period_ms > 0 && T->nodes[i].period_ms < T->hyper_ms;
            np += S->per[i];
            if (S->per[i] && strlen(names) + strlen(T->nodes[i].name) + 2 < sizeof names) {
                if (*names) strcat(names, ",");
                strcat(names, T->nodes[i].name);
            }
        }
        S->started = calloc((size_t)T->nent + 1, sizeof(uint32_t));
        S->committed = calloc((size_t)T->nent + 1, sizeof(uint32_t));
        for (int sl = 0; sl < MM_MAXW; sl++) {
            S->ran[sl] = calloc((size_t)T->nlist[sl] + 1, 1);
            S->capslip[sl] = T->nlist[sl] * (T->epochs > 0 ? T->epochs : 1);
            S->slip[sl] = calloc((size_t)S->capslip[sl] + 1, sizeof(sa_slip));
        }
        printf("SLIPAHEAD table=%s on periodic_nodes=%d (%s%s) poll_us=%lld\n", T->path, np, names, nl && *nl ? "; XW_SLIP_NODES" : "",
               (long long)(g_sa_poll_ns / 1000));
    }
}
static void sa_report(const mm_table *T, int t)
{
    const sa_tab *S = &g_sat[t];
    long tot = 0;
    for (int h = 0; h < MM_MAXW; h++)
        for (int i = 0; i < S->nslip[h]; i++) {
            const sa_slip *x = &S->slip[h][i];
            const mm_entry *e = &T->ent[x->entry], *q = &T->ent[x->skipped];
            printf("XWSLIP %d,%d,%d,%d,%s,%d,%d,%s,%d,%lld,%lld\n", t, h, x->ep, x->entry, T->nodes[e->node].name, e->inst,
                   x->skipped, T->nodes[q->node].name, x->nskip, (long long)x->t, (long long)T->t0);
            tot++;
        }
    printf("SLIPSUM table=%s lane_slips=%ld\n", T->path, tot);
}

static int g_nwalkers;
static void walker_body(mm_hart *me) __attribute__((noinline));
static void walker_body(mm_hart *me)
{
    tc = &me->cnt;
    me->solo.nw = 1;
    me->solo.harts[0] = me->hart;
    mbpi_cur_team = &me->solo;      /* never the classic pools (not started in mm mode) */
    /* prepare: the first used walker of each CPU kind (a hart's shared walker, else its S8 lane walker) prepares
     * every model for that kind (serialised) */
    {
        const int kind = hart_kind(me->hart);
        int first = -1;
        for (int c = 0; c < MM_MAXW && first < 0; c++)
            if (g_used[c] && (c < 16 || c >= MM_LANE0) && hart_kind(c >= MM_LANE0 ? c - MM_LANE0 : c) == kind) first = c;
        if (kind < KIND_HTP && first == me->slot)
            for (int i = 0; i < g_nmodels; i++)
                if (g_models[i].ng) {
                    prepare_model(&g_models[i], kind);
                    if (kind && g_dc_mix && g_models[i].dc) prepare_model(&g_models[i], 2);   /* A43c dc copy */
                }
    }
    pthread_barrier_wait(&g_bar);           /* prepared */
    if (g_fifo > 0) {   /* after preparation: packing weights is long compute with no blocking call (RLIMIT_RTTIME) */
        /* S8 (A16a): a lane walker runs g_lane_boost levels above its hart's shared walker; it preempts it at a
         * gate, and every wait of either thread is bounded spin -> futex, so neither can starve the other.
         * Proxy harts and shared walkers keep g_fifo. */
        const int prio = g_fifo + (me->lane ? g_lane_boost : 0);
        struct sched_param sp = {.sched_priority = prio};
        if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp))
            fprintf(stderr, "mb-interp mm: hart %d: SCHED_FIFO %d refused (%s)\n", me->hart, prio, strerror(errno));
    }
    for (int t = 0; t < g_ntab; t++) {
        pthread_barrier_wait(&g_bar);       /* main publishes t0 after this */
        while (atomic_load_explicit(&g_t0_word, memory_order_acquire) != (uint32_t)t + 1)
            fx_wait(&g_t0_word, atomic_load(&g_t0_word), 1000000);
        g_tab[t].t0 = g_t0_ns;
        t_last_block = mm_now();
        t_breaths = 0;
        struct timespec c0, c1;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
        if (g_sa) walk_sa(&g_tab[t], me, t);
        else walk(&g_tab[t], me);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
        me->cnt.cpu_ms = (c1.tv_sec - c0.tv_sec) * 1e3 + (c1.tv_nsec - c0.tv_nsec) / 1e6;
        me->cnt.breaths = t_breaths;
        atomic_fetch_add_explicit(&g_fin, 1, memory_order_seq_cst);
        fx_wake(&g_fin);
    }
}
static void *walker_entry(void *arg)
{
    mm_hart *me = arg;
    /* placement first, before any frame with RVV spill slots (see k3ir.c main_thread) */
    if (me->hart >= 16) {
        if (g_proxy_cpu[me->hart] >= 0) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(g_proxy_cpu[me->hart], &cs);
            if (pthread_setaffinity_np(pthread_self(), sizeof cs, &cs)) {
                fprintf(stderr, "mb-interp mm: proxy hart %d: cannot pin to CPU %d\n", me->hart, g_proxy_cpu[me->hart]);
                _exit(4);
            }
        }
    } else if (mb_place_current_thread(me->hart)) {
        fprintf(stderr, "mb-interp mm: hart %d could not be placed\n", me->hart);
        _exit(4);
    }
    me->ok = 1;
    walker_body(me);
    return NULL;
}

static void snap_stat(const char *path)
{
    FILE *i = fopen("/proc/stat", "r"), *o = fopen(path, "w");
    char line[512];
    if (i && o)
        while (fgets(line, sizeof line, i))
            if (!strncmp(line, "cpu", 3) && line[3] >= '0' && line[3] <= '9') fputs(line, o);
    if (i) fclose(i);
    if (o) fclose(o);
}

static void write_trace(mm_table *T, const char *path)
{
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "mb-interp mm: cannot write %s\n", path); return; }
    fprintf(f, "entry,epoch,node,inst,group,job,start_ns,end_ns,cpu,status,t0_ns\n");
    for (int h = 0; h < MM_MAXW; h++)
        for (int r = 0; r < g_h[h].nrec; r++) {
            const mm_rec *x = &g_h[h].rec[r];
            const mm_entry *e = &T->ent[x->entry];
            fprintf(f, "%d,%d,%s,%d,%d,%d,%lld,%lld,%d,%d,%lld\n", x->entry, x->epoch, T->nodes[e->node].name, e->inst,
                    e->group, e->job, (long long)x->st, (long long)x->en, x->cpu, x->status, (long long)T->t0);
        }
    fclose(f);
}

static void walker_flags(int argc, char **argv)
{
    mbpi_setup_flags(argc, argv);
    /* activation layouts: off in the walker by default (a graph is prepared per kind and shares its tensors, so a
     * packed tensor's producer and readers can land on different kinds; hand-offs stay row-major) */
    k3_layout_mode = atoi(mbpi_argval(argc, argv, "--layout", "0"));
    { extern int mbpi_pool_mode; mbpi_pool_mode = 1; }
}

int mbpi_mm_main(int argc, char **argv)
{
    walker_flags(argc, argv);
    const char *mf = mbpi_argval(argc, argv, "--models", NULL), *tf = mbpi_argval(argc, argv, "--tables", NULL);
    const char *out = mbpi_argval(argc, argv, "--out", "mm");
    if (!mf) { fprintf(stderr, "mb-interp mm: --models\n"); return 2; }
    g_vq = !strcmp(mbpi_argval(argc, argv, "--platform", "k3"), "vq");
    for (int h = 0; h < MM_MAXH; h++) g_proxy_cpu[h] = -1;
    g_proxy_cpu[16] = 3; g_proxy_cpu[17] = 2; g_proxy_cpu[18] = 1;
    {
        char pb[256];
        snprintf(pb, sizeof pb, "%s", mbpi_argval(argc, argv, "--proxy-cpu", ""));
        for (char *sv, *c = strtok_r(pb, ",", &sv); c; c = strtok_r(NULL, ",", &sv)) {
            int h, cpu;
            if (sscanf(c, "%d:%d", &h, &cpu) == 2 && h >= 16 && h < MM_MAXH) g_proxy_cpu[h] = cpu;
        }
    }
#ifdef XK_QNN
    g_qperf = mbpi_argval(argc, argv, "--qnn-perf", "burst");
    g_qpoll = atoi(mbpi_argval(argc, argv, "--qnn-poll-us", "9999"));
#endif
    g_team_dyn = atoi(mbpi_argval(argc, argv, "--team-dyn", g_vq ? "1" : "0"));
    g_fifo = atoi(mbpi_argval(argc, argv, "--fifo", "0"));
    g_shed = atoi(mbpi_argval(argc, argv, "--shed", "0"));
#ifdef XK_HTP
    g_fb_cpu = atoi(mbpi_argval(argc, argv, "--htp-fb-cpu", "-1"));
    if (g_fb_cpu >= 0) { pthread_t ft; pthread_create(&ft, NULL, fb_thread, NULL); pthread_detach(ft); }
#endif
    g_ddpm_hoist = atoi(mbpi_argval(argc, argv, "--ddpm-hoist", "1"));
    g_dc_mix = atoi(mbpi_argval(argc, argv, "--dc-mix", "0"));
    g_cli_argc = argc; g_cli_argv = argv;
    g_poison = atoi(mbpi_argval(argc, argv, "--poison", "0"));
    g_spin_ns = (int64_t)(atof(mbpi_argval(argc, argv, "--spin-us", "20")) * 1e3);
    g_team_spin_ns = (int64_t)(atof(mbpi_argval(argc, argv, "--team-spin-us", "200")) * 1e3);
    g_breath_ns = g_fifo > 0 ? (int64_t)(atof(mbpi_argval(argc, argv, "--breath-ms", "50")) * 1e6) : 0;
#ifdef MM_SU
    su_set_breath(mm_breath_hook);   /* (suite-ports) su units' barriers / fork points breathe too */
#endif
    for (int i = 0; i < argc; i++) if (!strcmp(argv[i], "--optime")) g_optime = 1;
    int units = 0;
    for (int i = 0; i < argc; i++) if (!strcmp(argv[i], "--units")) units = 1;
    const double grace_s = atof(mbpi_argval(argc, argv, "--grace-s", "5"));
#ifdef XK_ORT_EP
    {   /* A30: the ORT proxy (caller) thread, before any ORT model is loaded */
        FILE *f = fopen(mf, "r");
        char l2[4096]; int any = 0;
        while (f && fgets(l2, sizeof l2, f)) if (!strncmp(l2, "model ", 6) && strstr(l2, " ort ")) any = 1;
        if (f) fclose(f);
        if (any) xk_ort_init(atoi(mbpi_argval(argc, argv, "--ort-caller", "7")),
                             (long)(atof(mbpi_argval(argc, argv, "--spin-us", "20")) * 1e3));
    }
#endif
    {
        FILE *f = fopen(mf, "r");
        if (!f) die("cannot open", mf);
        char line[4096];
        while (fgets(line, sizeof line, f))
            if (!strncmp(line, "model ", 6) && strstr(line, " qrun htp ")) g_htp_share = 1;
        rewind(f);
        while (fgets(line, sizeof line, f)) {
            if (!strncmp(line, "args ", 5)) {          /* A43d: args NAME COPIES TOK... (after the model line) */
                char *sv = NULL, *t = strtok_r(line + 5, " \t\n", &sv);
                if (!t) die("bad args line", mf);
                mm_model *m = &g_models[model_index(t)];
                t = strtok_r(NULL, " \t\n", &sv);
                if (!t || strspn(t, "XAD*") != strlen(t) || strlen(t) >= sizeof m->xcopies) die("bad args copies", mf);
                snprintf(m->xcopies, sizeof m->xcopies, "%s", t);
                while ((t = strtok_r(NULL, " \t\n", &sv)) && m->xargc < 64) m->xargv[m->xargc++] = strdup(t);
                printf("MMARGS %s copies=%s n=%d\n", m->name, m->xcopies, m->xargc);
                continue;
            }
            if (!strncmp(line, "dc ", 3)) {            /* A43a: dc NAME MODE [OPS] (after the model line) */
                char nm[32], ops[512] = "";
                int mode;
                if (sscanf(line, "dc %31s %d %511s", nm, &mode, ops) < 2 || (mode != 16 && mode != 8)) die("bad dc line", mf);
                mm_model *m = &g_models[model_index(nm)];
                m->dc = mode;
                if (g_dc_mix)                       /* A43c: the third copy's op arrays (A100 dc) */
                    for (int i = 0; i < m->ng; i++) {
                        m->g[i][2] = m->g[i][0];
                        m->g[i][2].ops = malloc(sizeof(mbpi_op) * (size_t)m->g[i][0].n_ops);
                        memcpy(m->g[i][2].ops, m->ops0[i], sizeof(mbpi_op) * (size_t)m->g[i][0].n_ops);
                    }
                snprintf(m->dc_ops, sizeof m->dc_ops, "%s", ops);
                printf("MMDC %s mode=%d ops=%s\n", nm, mode, ops[0] ? ops : "all");
                continue;
            }
            if (strncmp(line, "model ", 6)) continue;
            if (g_nmodels == MM_MAXM) die("too many models", mf);
            load_model(line);
        }
        fclose(f);
    }
    /* tables */
    char buf[8192];
    snprintf(buf, sizeof buf, "%s", tf ? tf : "");
    for (char *s = strtok(buf, ","); s; s = strtok(NULL, ",")) g_ntab++;
    g_tab = calloc((size_t)g_ntab + 1, sizeof(mm_table));
    snprintf(buf, sizeof buf, "%s", tf ? tf : "");
    int ti = 0;
    for (char *s = strtok(buf, ","); s; s = strtok(NULL, ",")) load_table(&g_tab[ti++], s);
    /* harts: every CPU of any table, plus the first CPU of each kind any model is prepared for (--kinds) */
    for (int t = 0; t < g_ntab; t++)
        for (int e = 0; e < g_tab[t].nent; e++)
            for (int c = 0; c < g_tab[t].ent[e].ncpu; c++)
                if (!g_tab[t].nodes[g_tab[t].ent[e].node].lane) g_used[g_tab[t].ent[e].cpus[c]] = 1;
    for (int t = 0; t < g_ntab; t++)      /* S8 lane walkers: every lane list of any table */
        for (int sl = MM_LANE0; sl < MM_MAXW; sl++)
            if (g_tab[t].nlist[sl] > 0) g_used[sl] = 1;
    /* the lane boost stays below the watchdog main thread (g_fifo + 10) */
    g_lane_boost = atoi(mbpi_argval(argc, argv, "--lane-boost", "1"));
    if (g_lane_boost < 1 || g_lane_boost > 9) { fprintf(stderr, "k3mm: --lane-boost must be 1-9\n"); return 2; }
    {
        const char *kinds = mbpi_argval(argc, argv, "--kinds", "");
        if (strchr(kinds, 'X')) { int any = 0; for (int c = 0; c < 8; c++) any |= g_used[c]; if (!any) g_used[0] = 1; }
        if (strchr(kinds, 'A')) { int any = 0; for (int c = 8; c < 16; c++) any |= g_used[c]; if (!any) g_used[8] = 1; }
        if (strchr(kinds, 'H') && !g_used[17]) g_used[16] = 1;
    }
#if defined(K3_NO_IME) || !defined(__riscv)
    /* host / Spike: no A100 cluster; CPUs >= 8 are logical harts (no placement) */
#endif
    g_sa = 0;
    if (getenv("XW_SLIP_AHEAD") && atoi(getenv("XW_SLIP_AHEAD")) > 0) {   /* hw-suite H26 (c): opt-in slip-ahead */
        if (g_shed) fprintf(stderr, "mb-interp mm: XW_SLIP_AHEAD ignored (--shed)\n");
        else {
            g_sa = 1;
            if (getenv("XW_SLIP_POLL_US") && atoi(getenv("XW_SLIP_POLL_US")) > 0) g_sa_poll_ns = 1000LL * atoi(getenv("XW_SLIP_POLL_US"));
            sa_setup();
        }
    }
    for (int c = 0; c < MM_MAXW; c++) g_nwalkers += g_used[c];
    if (!g_nwalkers) { fprintf(stderr, "mb-interp mm: no harts\n"); return 2; }
    pthread_barrier_init(&g_bar, NULL, (unsigned)g_nwalkers + 1);
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 64u << 20);
    pthread_t th[MM_MAXW];
    for (int c = 0; c < MM_MAXW; c++) {
        if (!g_used[c]) continue;
        g_h[c].hart = c >= MM_LANE0 ? c - MM_LANE0 : c;
        g_h[c].slot = c;
        g_h[c].lane = c >= MM_LANE0;
        pthread_create(&th[c], &at, walker_entry, &g_h[c]);
    }
    pthread_barrier_wait(&g_bar);           /* every model prepared */
    if (g_fifo > 0) {   /* the main thread is the watchdog: above the walkers */
        struct sched_param sp = {.sched_priority = g_fifo + 10 > 99 ? 99 : g_fifo + 10};
        pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    }
    for (int i = 0; i < g_nmodels; i++) mark_unsafe(&g_models[i]);
    for (int i = 0; i < g_nmodels; i++) {
        mm_model *m = &g_models[i];
        int diff = 0, nops = 0;
        if (m->prepared[0] && m->prepared[1])
            for (int gi = 0; gi < m->ng; gi++)
                for (int o = 0; o < m->g[gi][0].n_ops; o++, nops++) diff += m->g[gi][0].ops[o].impl != m->g[gi][1].ops[o].impl;
        int nsafe = 0;
        for (int u = 1; u < m->nu; u++) nsafe += !m->unsafe[u];
#ifdef XK_ORT_EP
        if (m->type == MT_ORT) printf("MMORT %s\n", m->name);
#endif
        printf("MMMODEL %s units=%d safe_cuts=%d prepared_X=%d prepared_A=%d impl_diff=%d/%d\n", m->name, m->nu, nsafe,
               m->prepared[0], m->prepared[1], diff, nops);
        if (m->kinds_used == 3) printf("MMPW %s both kinds: prepared without producer-side plane writes\n", m->name);
        if (g_dc_mix && m->dc) {                    /* A43c: the dc copy and its chains */
            int nch = 0, ddiff = 0;
            extern int k3_dc_span(const mbpi_graph *, int, int *, int *);
            for (int gi = 0; gi < m->ng && m->prepared[2]; gi++)
                for (int o = 0; o < m->g[gi][2].n_ops; o++) {
                    int lo, hi;
                    if (k3_dc_span(&m->g[gi][2], o, &lo, &hi)) {
                        nch++;
                        if (units) printf("DCSPAN %s g%d op=%d lo=%d hi=%d\n", m->name, gi, o, lo, hi);
                    }
                    if (m->prepared[1]) ddiff += m->g[gi][1].ops[o].impl != m->g[gi][2].ops[o].impl;
                }
            printf("MMDCMIX %s prepared_Adc=%d dc_chains=%d impl_diff_A_Adc=%d safe_cuts=%d\n", m->name, m->prepared[2],
                   nch, ddiff, nsafe);
        }
        if (units)
            for (int u = 0; u < m->nu; u++) {
                const mm_unit *x = &m->u[u];
                const int iX = x->type == U_OP && m->prepared[0] ? m->g[x->graph][0].ops[x->op].impl : -1;
                const int iA = x->type == U_OP && m->prepared[1] ? m->g[x->graph][1].ops[x->op].impl : -1;
                printf("UNIT %s %d %s %d %d %s %d %d %d\n", m->name, u, x->type == U_OP ? "op" : x->type == U_XOP ? "xop" : x->type == U_ORT ? "ort" : "glue", x->graph,
                       x->op, x->type == U_OP ? mbpi_kind_names[m->g[x->graph][0].ops[x->op].kind] : "-", iX, iA,
                       !m->unsafe[u]);
            }
    }
    for (int t = 0; t < g_ntab; t++) {
        mm_table *T = &g_tab[t];
        for (int e = 0; e < T->nent; e++) {
            const mm_entry *x = &T->ent[e];
            if (x->u0 > 0 && g_models[x->model].unsafe[x->u0]) {
                fprintf(stderr, "mb-interp mm: table %s entry %d starts at unsafe cut %d\n", T->path, e, x->u0);
                _exit(2);
            }
        }
        pthread_barrier_wait(&g_bar);
        const int64_t H = (int64_t)(T->hyper_ms * 1e6);
        g_t0_ns = mm_now() + 50000000LL;
        atomic_store_explicit(&g_t0_word, (uint32_t)t + 1, memory_order_seq_cst);
        fx_wake(&g_t0_word);
        char p[600];
        const int64_t wstart = g_t0_ns + (int64_t)T->warm * H, wend = g_t0_ns + (int64_t)T->epochs * H;
        if (H > 0) {
            sleep_until(wstart);
            snprintf(p, sizeof p, "%s.%d.stat0", out, t);
            snap_stat(p);
            sleep_until(wend);
            snprintf(p, sizeof p, "%s.%d.stat1", out, t);
            snap_stat(p);
        }
        /* watchdog: raise stop at the duration (corun tables) or at the end + grace; kill the process if the
         * drain does not finish within 10 s of that (a hang must not keep FIFO threads on the cores) */
        const int64_t stop_at = T->dur_s > 0 ? g_t0_ns + (int64_t)(T->dur_s * 1e9)
                                             : (H > 0 ? wend + (int64_t)(grace_s * 1e9) : 0);
        const int64_t kill_at = stop_at ? stop_at + 10000000000LL : 0;
        for (;;) {
            const uint32_t f = atomic_load_explicit(&g_fin, memory_order_seq_cst);
            if (f == (uint32_t)g_nwalkers) break;
            const int64_t now = mm_now();
            if (stop_at && now >= stop_at && !atomic_load(&g_stop)) atomic_store(&g_stop, 1);
            if (kill_at && now >= kill_at) {
                fprintf(stderr, "mb-interp mm: WATCHDOG: table %s not drained 10 s after stop (%u/%d walkers done)\n", T->path,
                        f, g_nwalkers);
                fflush(stdout);
                _exit(3);
            }
            fx_wait(&g_fin, f, 100000000);
        }
        atomic_store(&g_fin, 0);
        const int stopped = atomic_load(&g_stop);
        atomic_store(&g_stop, 0);
        snprintf(p, sizeof p, "%s.%d.csv", out, t);
        write_trace(T, p);
        uint64_t nrun = 0, nskip = 0, ndrop = 0, nstop = 0;
        for (int h = 0; h < MM_MAXW; h++)
            for (int r = 0; r < g_h[h].nrec; r++) {
                const int s = g_h[h].rec[r].status;
                nrun += s == 0; nskip += s == 1; ndrop += s == 2; nstop += s == 3;
            }
        printf("RESULT mm table=%s entries=%d epochs=%d hyper_ms=%.3f records_run=%llu skipped=%llu dropped_jobs=%llu "
               "stopped=%llu stop_raised=%d shed=%d fifo=%d\n", T->path, T->nent, T->epochs, T->hyper_ms,
               (unsigned long long)nrun, (unsigned long long)nskip, (unsigned long long)ndrop,
               (unsigned long long)nstop, stopped, g_shed, g_fifo);
        if (g_sa) sa_report(T, t);
        for (int i = 0; i < g_nmodels; i++)
            if (g_models[i].type == MT_SYNTH)
                printf("SYNTH %s bad_items=%ld\n", g_models[i].name, (long)atomic_exchange(&g_models[i].synth_bad, 0));
        for (int h = 0; h < MM_MAXW; h++) {
            if (!g_used[h]) continue;
            const mm_cnt *c = &g_h[h].cnt;
            printf("MMSTAT hart=%d lane=%d spins_ok=%llu futex_waits=%llu wakes=%llu safety_timeouts=%llu lost_wake_suspects=%llu "
                   "forks=%llu fork_sleeps=%llu breaths=%llu cpu_ms=%.1f\n", g_h[h].hart, g_h[h].lane, (unsigned long long)c->spins_ok,
                   (unsigned long long)c->futex_waits, (unsigned long long)c->wakes, (unsigned long long)c->safety_to,
                   (unsigned long long)c->lost_suspect, (unsigned long long)c->forks,
                   (unsigned long long)c->fork_sleeps, (unsigned long long)c->breaths, c->cpu_ms);
            memset(&g_h[h].cnt, 0, sizeof g_h[h].cnt);
            g_h[h].nrec = 0;
        }
    }
    for (int c = 0; c < MM_MAXW; c++)
        if (g_used[c]) pthread_join(th[c], NULL);
    for (int i = 0; i < g_nmodels; i++)
#ifdef XK_ORT_EP
        if (g_models[i].type == MT_ORT) printf("XKORT_RUNS %s %ld caller_moved=%ld\n", g_models[i].name, xk_ort_runs((xk_ort_model *)g_models[i].ort), xk_ort_moved());
#endif
    if (mbpi_argval(argc, argv, "--dump", NULL)) {    /* the output of each model's last completed job */
        for (int i = 0; i < g_nmodels; i++) {
            mm_model *m = &g_models[i];
            if (m->type == MT_SYNTH) continue;
            char p[600];
            snprintf(p, sizeof p, "%s.%s.out", mbpi_argval(argc, argv, "--dump", NULL), m->name);
            FILE *f = fopen(p, "wb");
            if (!f) continue;
#ifdef XK_ORT_EP
            if (m->type == MT_ORT) { size_t no; const float *o = xk_ort_out((xk_ort_model *)m->ort, &no); fwrite(o, 4, no, f); }
            else
#endif
            if (m->type == MT_DDPM || m->type == MT_QDDPM) fwrite(m->x, 4, m->n, f);
#ifdef XK_QNN
            else if (m->type == MT_QRUN || m->type == MT_QSEQ) {
                xk_qnn_graph *q = m->qg[m->nq - 1];
                for (int o = 0; o < xk_qnn_nio(q, 1); o++) fwrite(xk_qnn_buf(q, 1, o), 1, xk_qnn_io_bytes(q, 1, o), f);
            }
#endif
            else if (m->type == MT_CHUNK) fwrite(m->x, 1, m->noise, f);
            else if (m->type == MT_HRUN || m->type == MT_GRUN) {
                for (int o = 0; o < m->xn_out; o++) {
                    void *b = malloc(m->xout_b[o]);
#ifdef XK_HTP
                    if (m->type == MT_HRUN) htp_get_output((htp_graph *)m->xg, o, b);
#endif
#ifdef XK_AOCL
                    if (m->type == MT_GRUN) xk_aocl_get_output((xk_aocl_graph *)m->xg, o, b);
#endif
                    fwrite(b, 1, m->xout_b[o], f);
                    free(b);
                }
            }
#ifdef MM_SU
            else if (m->type == MT_SU) {
                su_dump(m->su[0], f);
                if (m->su[1]) su_dump(m->su[1], f);
                printf("SUHASH %s %08x%s", m->name, su_hash(m->su[0]), m->su[1] ? "" : "\n");
                if (m->su[1]) printf(" %08x\n", su_hash(m->su[1]));
            }
#endif
            else if (m->type == MT_LLM) { int32_t ut = m->llm->utt; fwrite(&ut, 4, 1, f); fwrite(m->llm->gen, 4, (size_t)m->llm->ncalls, f); }
            else {
                mbpi_graph *G = &m->g[0][0];
                for (int o = 0; o < G->n_out; o++) fwrite(G->t[G->outputs[o]].data, 1, tb(G, G->outputs[o]), f);
            }
            fclose(f);
        }
    }
    if (g_optime)
        for (int i = 0; i < g_nmodels; i++)
            for (int k = 0; k < 3; k++) {
                mm_model *m = &g_models[i];
                if (!m->prepared[k] && !(m->qkind && k == (m->qkind & 1)) && m->type != MT_SU) continue;
                for (int u = 0; u < m->nu; u++)
                    if (m->opcount[k][u])
                        printf("OPTIME %s %c %d %.3f %u\n", m->name, m->qkind ? kind_letter(m->qkind) : k == 2 ? 'D' : kind_letter(k), u,
                               m->optime[k][u] / (double)m->opcount[k][u] / 1e3, m->opcount[k][u]);
            }
    return 0;
}
