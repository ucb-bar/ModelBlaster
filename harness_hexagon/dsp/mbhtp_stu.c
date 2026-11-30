/* htp-qnn252-r4-stu: student step (DiffuseLoco denoiser) helpers for the opt-in fp16 HMX variant: trace extension
 * (probe 42) and the student-specific fast paths. Probe numbers taken: 42, 43 (renumbered at the round-4 merge; 40 is the r4-clip hexp probe). */
#include <stdlib.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"

uint64_t g_trpre[2 * MBH_TRN];          /* [0, TRN): before the pump; [TRN, 2 TRN): after it */                 /* per traced op: qtimer before the executor's per-op bookkeeping (pump, kills) */

/* probe 42 (host env HTP_STU, hex), every bit opt-in and byte-identical: bit 2 the prefetch thread pauses 255 instead
 * of 8 cycles between polls in own mode, bit 3 own mode (the prefetch thread runs the pump, mbhtp_pf.c), bit 4 the
 * tiny-attention variant (mbhtp_attn_tiny.c), bit 5 the one-row-block linear (mbh_lin16s, mbhtp_f16.c), bit 6 cross-step
 * weight residency (own mode only), bits 24-31 its size in 256 KB units (0: 2.5 MB). Student: HTP_STU=7c. */
int g_stu_flags;

/* probe 42: src[0] = g_stu_flags; probe 43: dst = n | n x pre stamps | n x post-pump stamps of the current trace (read
 * before probe 23 resets it) */
int mbh_stu_probe(int which, const uint8_t *src, int n, uint8_t *dst, int m, int64_t *st, int ns)
{
    (void)st; (void)ns;
    if (which == 42) {
        if (n < 4) return AEE_EBADPARM;
        memcpy(&g_stu_flags, src, 4);
        return 0;
    }
    if (which == 43) {
        const uint32_t k = g_tr_n;
        if ((uint32_t)m < 4 + k * 16) return AEE_EBADPARM;
        memcpy(dst, &k, 4);
        memcpy(dst + 4, g_trpre, k * 8);
        memcpy(dst + 4 + k * 8, g_trpre + MBH_TRN, k * 8);
        return 0;
    }
    return AEE_EBADPARM;
}
