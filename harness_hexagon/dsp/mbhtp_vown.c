/* VTCM ownership across graphs (vq-rt, 2026-12-01). Several graphs in one process (the XPU-RT walker runs five
 * networks on the one NPU and interleaves their op ranges) take turns per range. Kernel state that assumes the previous
 * range was the same graph's dies when a range of another graph (another arena slot) starts:
 *  - the cnn kinds' resident VTCM weight image (mbhtp_cnn.c: kept across runs of one plan, keyed by the plan's image
 *    id, not by who wrote VTCM since);
 *  - the q8 cross-op hand-overs (mbhtp_q8.c: the weights / RT phase buffer a conv issued for the next op, used when that
 *    op starts the next range of the same graph);
 *  - the student's cross-step weight residency (mbhtp_pf.c);
 *  - UDMA still in flight from the previous range (drained before the new owner touches VTCM).
 * One compare per range; on a switch the next range of a cnn plan reloads its weight image. Init mode bit 28 (host
 * HTP_VOWN=0) turns it off (the single-graph behaviour before). */
#include "mbhtp_dsp.h"

int g_vown_on = 1;
static int g_vown = -1;
uint64_t g_vown_switch;                  /* owner changes (probe-free counter for diagnosis) */
void mbh_cnn_forget(void);
void mbh_q8_forget(void);
void mbh_pf_res_drop(void);
void mbh_vtcm_owner(int slot)
{
    if (!g_vown_on || slot == g_vown) return;
    if (g_vown >= 0) {
        mbh_dma_drain();
        mbh_cnn_forget();
        mbh_q8_forget();
        mbh_pf_res_drop();
        g_vown_switch++;
    }
    g_vown = slot;
}
