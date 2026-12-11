/* Opt-in HMX / HVX unit trace of the mbhtp skel (vq-unittrace). Compiled in only with -DMBH_UNITTRACE
 * (MBHTP_DSP_CFLAGS); without it every macro below is the plain instruction (or nothing) and the skel is byte-identical
 * to a build without this header. With it, the trace is still off until the host enables it (HTP_UNITTRACE=1: probe 50,
 * buffer = an rpcmem region the host mapped in slot MBH_UT_SLOT) and every hook costs one load + branch while off.
 *
 * Events (per hardware-thread buffer, processor cycles = PCYCLE c15:14, shared by all threads of the cDSP):
 *   OP    executor, one op of a range (run_range)
 *   TASK  thread w inside a parallel-section task (worker_main, mbh_parallel / mbh_join on the executor) = HVX code
 *   HMX   executor, from the first mxclracc after the last syncht to the end of the next syncht (HMX issue span: the
 *         activation / weight streaming from VTCM, the accumulate, the convert stores; HMX completion by syncht)
 *   WAIT  thread w spinning on a flag / counter of another thread (coalesced pause / empty spin iterations)
 *   DMAW  thread w polling for UDMA completion (dma_poll_slot) or for the weight-prefetch thread
 * Nesting decides the unit state at a time: the innermost open event wins (a DMA wait inside an HMX span is DMA, the
 * executor's own packing inside an HMX span is HVX). Range records give qtimer + pcycle at each range start / end. */
#ifndef MBHTP_UT_H
#define MBHTP_UT_H
#include <stdint.h>

#define MBH_UT_SLOT 14
#define MBH_UT_NT 4
enum { MBH_UT_OP = 1, MBH_UT_TASK = 2, MBH_UT_HMX = 3, MBH_UT_WAIT = 4, MBH_UT_DMAW = 5 };

#ifdef MBH_UNITTRACE
extern volatile int g_ut_on;
extern uint32_t g_ut_op, g_ut_slot;
extern int g_ut_hopen;
extern uint64_t g_ut_hs;
static inline uint64_t mbh_ut_pc(void)
{
    uint64_t p;
    __asm__ volatile("%0 = c15:14" : "=r"(p));
    return p;
}
void mbh_ut_rec(int w, int type, uint64_t t0, uint64_t t1);    /* w < 0: the calling thread (stack lookup) */
void mbh_ut_spin(int type);                                     /* one wait-loop iteration of the calling thread */
void mbh_ut_reg(int w, const void *stack, uint32_t size);
void mbh_ut_range(uint32_t slot, uint32_t i0, uint32_t i1, uint32_t seq, uint64_t qt0, uint64_t pc0, uint64_t qt1, uint64_t pc1);
void mbh_ut_hmx_open(void);
void mbh_ut_hmx_close(void);
int mbh_ut_probe(int which, const uint8_t *src, int n, uint8_t *dst, int m, int64_t *st, int ns);
#define UT_T(v) const uint64_t v = g_ut_on ? mbh_ut_pc() : 0
#define UT_REC(w, type, v) do { if (g_ut_on) mbh_ut_rec(w, type, v, mbh_ut_pc()); } while (0)
#define UT_OPSET(slot, i) do { g_ut_op = (uint32_t)(i); g_ut_slot = (uint32_t)(slot); } while (0)
#define MBH_PAUSE(n) do { if (g_ut_on) mbh_ut_spin(MBH_UT_WAIT); __asm__ volatile("pause(#" #n ")"); } while (0)
#define MBH_DPAUSE(n) do { if (g_ut_on) mbh_ut_spin(MBH_UT_DMAW); __asm__ volatile("pause(#" #n ")"); } while (0)
#define MBH_SPIN() do { if (g_ut_on) mbh_ut_spin(MBH_UT_WAIT); } while (0)
/* HMX span hooks: inline, no call on the open path (HMX is issued by the executor only: the HMX lock holder) */
#define UT_HOPEN() do { if (__builtin_expect(g_ut_on && !g_ut_hopen, 0)) { g_ut_hs = mbh_ut_pc(); g_ut_hopen = 1; } } while (0)
#define MBH_HMX_CLR() do { UT_HOPEN(); __asm__ volatile("mxclracc\n" ::: "memory"); } while (0)
#define MBH_HMX_CLRHF() do { UT_HOPEN(); __asm__ volatile("mxclracc.hf\n" ::: "memory"); } while (0)
#define MBH_SYNCHT() do { __asm__ volatile("syncht\n" ::: "memory"); if (__builtin_expect(g_ut_hopen, 0)) mbh_ut_hmx_close(); } while (0)
#define UT_HCLOSE() do { if (__builtin_expect(g_ut_hopen, 0)) mbh_ut_hmx_close(); } while (0)
/* executor-only nested HVX (its own packing inside an open HMX span; workers are inside their task already) */
#define UT_XT(v) const uint64_t v = __builtin_expect(g_ut_hopen, 0) ? mbh_ut_pc() : 0
#define UT_XREC(v) do { if (__builtin_expect(g_ut_hopen, 0) && (v)) mbh_ut_rec(0, MBH_UT_TASK, v, mbh_ut_pc()); } while (0)
/* line-neutral hooks (the skel's FARF calls embed __LINE__: hooks never add lines to mbhtp_dsp.c) */
#define UT_DMA_POLL(x) do { if (g_ut_on && !(x)->done) { const uint64_t u0_ = mbh_ut_pc(); while (!(x)->done) { unsigned r_; \
    __asm__ volatile(" %0 = dmpoll" : "=r"(r_) : : "memory"); } mbh_ut_rec(-1, MBH_UT_DMAW, u0_, mbh_ut_pc()); return; } } while (0)
#define UT_REG(w, st, sz) mbh_ut_reg(w, st, sz)
#define UT_RANGE(m, t0, pc0, t1) do { if (g_ut_on) mbh_ut_range((m)->slot, (m)->i0, (m)->i1, (m)->seq, t0, pc0, t1, mbh_ut_pc()); } while (0)
/* trace builds only: power mode 2 / 3 / 4 = DCVS off at a fixed SVS / SVS2 / NOM corner (core, bus, HMX), for the
 * clock sensitivity of the HMX / HVX shares (the default skel has burst (1) and DCVS default (0) only) */
int mbh_ut_power(void *ctx, int mode);
#define UT_POWER_FIXED(c, mode, bad) do { if ((mode) >= 2 && (mode) <= 4) (bad) |= mbh_ut_power((void *)(c), mode); } while (0)
#define UT_PROBE(which, src, n, dst, m, st, ns) do { if ((which) == 50 || (which) == 51) return mbh_ut_probe(which, src, n, dst, m, st, ns); } while (0)
#else
#define UT_T(v)
#define UT_REC(w, type, v) do { } while (0)
#define UT_OPSET(slot, i) do { } while (0)
#define MBH_PAUSE(n) __asm__ volatile("pause(#" #n ")")
#define MBH_DPAUSE(n) __asm__ volatile("pause(#" #n ")")
#define MBH_SPIN() do { } while (0)
#define MBH_HMX_CLR() __asm__ volatile("mxclracc\n" ::: "memory")
#define MBH_HMX_CLRHF() __asm__ volatile("mxclracc.hf\n" ::: "memory")
#define MBH_SYNCHT() __asm__ volatile("syncht\n" ::: "memory")
#define UT_DMA_POLL(x) do { } while (0)
#define UT_REG(w, st, sz) do { } while (0)
#define UT_RANGE(m, t0, pc0, t1) do { } while (0)
#define UT_PROBE(which, src, n, dst, m, st, ns) do { } while (0)
#define UT_POWER_FIXED(c, mode, bad) do { } while (0)
#define UT_XT(v)
#define UT_XREC(v) do { } while (0)
#define UT_HOPEN() do { } while (0)
#define UT_HCLOSE() do { } while (0)
#endif
/* overhead bisection only (-DMBH_UT_X_PAUSE / _HMX / _TASK / _DMA with -DMBH_UNITTRACE): that hook family compiled out */
#if defined(MBH_UNITTRACE) && defined(MBH_UT_X_PAUSE)
#undef MBH_PAUSE
#undef MBH_DPAUSE
#undef MBH_SPIN
#define MBH_PAUSE(n) __asm__ volatile("pause(#" #n ")")
#define MBH_DPAUSE(n) __asm__ volatile("pause(#" #n ")")
#define MBH_SPIN() do { } while (0)
#endif
#if defined(MBH_UNITTRACE) && defined(MBH_UT_X_HMX)
#undef UT_HOPEN
#undef UT_HCLOSE
#undef MBH_HMX_CLR
#undef MBH_HMX_CLRHF
#undef MBH_SYNCHT
#define UT_HOPEN() do { } while (0)
#define UT_HCLOSE() do { } while (0)
#define MBH_HMX_CLR() __asm__ volatile("mxclracc\n" ::: "memory")
#define MBH_HMX_CLRHF() __asm__ volatile("mxclracc.hf\n" ::: "memory")
#define MBH_SYNCHT() __asm__ volatile("syncht\n" ::: "memory")
#endif
#if defined(MBH_UNITTRACE) && defined(MBH_UT_X_TASK)
#undef UT_T
#undef UT_REC
#undef UT_OPSET
#undef UT_XT
#undef UT_XREC
#define UT_T(v)
#define UT_REC(w, type, v) do { } while (0)
#define UT_OPSET(slot, i) do { } while (0)
#define UT_XT(v)
#define UT_XREC(v) do { } while (0)
#undef UT_RANGE
#define UT_RANGE(m, t0, pc0, t1) do { } while (0)
#endif
#if defined(MBH_UNITTRACE) && defined(MBH_UT_X_DMA)
#undef UT_DMA_POLL
#define UT_DMA_POLL(x) do { } while (0)
#endif
#endif
#ifdef MBH_FIXED_CORNERS
/* power-pareto B1 (opt-in build -DMBH_FIXED_CORNERS, appended so the default skel stays byte-identical): power mode
 * 5 / 6 / 7 / 8 / 9 = DCVS off at a fixed TURBO / NOM_PLUS / NOM / SVS_PLUS / SVS corner (core, bus, HMX; dsp/mbhtp_corner.c),
 * the NPU clock as a planner knob; the default skel has burst (1) and DCVS default (0) only */
int mbh_corner_power(void *ctx, int mode);
#undef UT_POWER_FIXED
#define UT_POWER_FIXED(c, mode, bad) do { if ((mode) >= 5 && (mode) <= 9) (bad) |= mbh_corner_power((void *)(c), mode); } while (0)
#endif
