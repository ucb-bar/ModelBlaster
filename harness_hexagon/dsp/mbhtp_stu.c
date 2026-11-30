/* htp-qnn252-r4-stu: student step (DiffuseLoco denoiser) helpers for the opt-in fp16 HMX variant: trace extension
 * (probe 40) and the student-specific fast paths. Probe numbers taken: 40, 41. */
#include <stdlib.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "qurt.h"

uint64_t g_trpre[2 * MBH_TRN];          /* [0, TRN): before the pump; [TRN, 2 TRN): after it */                 /* per traced op: qtimer before the executor's per-op bookkeeping (pump, kills) */

int g_stu_flags;                           /* probe 40 (host env HTP_STU, hex): bit 0 long worker / prefetch-thread pause (experiment) */

/* probe 40: src[0] = g_stu_flags; probe 41: dst = n | n x pre stamps | n x post-pump stamps of the current trace (read
 * before probe 23 resets it) */
int mbh_stu_probe(int which, const uint8_t *src, int n, uint8_t *dst, int m, int64_t *st, int ns)
{
    (void)st; (void)ns;
    if (which == 40) {
        if (n < 4) return AEE_EBADPARM;
        memcpy(&g_stu_flags, src, 4);
        return 0;
    }
    if (which == 41) {
        const uint32_t k = g_tr_n;
        if ((uint32_t)m < 4 + k * 16) return AEE_EBADPARM;
        memcpy(dst, &k, 4);
        memcpy(dst + 4, g_trpre, k * 8);
        memcpy(dst + 4 + k * 8, g_trpre + MBH_TRN, k * 8);
        return 0;
    }
    return AEE_EBADPARM;
}

/* g_stu_flags bit 18 (experiment): the executor runs one priority level above the workers and the prefetch thread, so
 * a preemption by another DSP thread lands on a worker rather than on the critical path (called by run_range) */
void mbh_stu_prio(void)
{
    static int done;
    if (done || !(g_stu_flags & 0x40000)) return;
    done = 1;
    const int p = qurt_thread_get_priority(qurt_thread_get_id());
    if (p > 1) qurt_thread_set_priority(qurt_thread_get_id(), (unsigned short)(p - 1));
}
