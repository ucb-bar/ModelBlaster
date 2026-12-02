/* DSP-side internals of the mbhtp skel (Hexagon v75 cDSP, unsigned PD). HMX sequences, the VTCM/HMX resource and
 * power-vote recipe and the UDMA descriptor layout follow llama.cpp ggml-hexagon (via hexagon/npubench). */
#ifndef MBHTP_DSP_H
#define MBHTP_DSP_H
#include <stdint.h>
#include <string.h>
#include "HAP_farf.h"
#include "HAP_perf.h"
#include "qurt.h"
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include "../src/mbhtp_ops.h"
#include "mbhtp_ut.h"

#define MBH_NSLOT 16
#define MBH_MAXW 4                       /* HVX contexts: executor + 3 workers */

static inline uint64_t mbh_qt(void) { return HAP_perf_get_qtimer_count(); }

typedef struct mbh_ctx mbh_ctx;
extern mbh_ctx *g_mbh;

/* VTCM (8 MB, acquired once) */
extern uint8_t *g_vtcm;
extern uint32_t g_vtcm_size;

/* slots: DSP virtual address of each mapped rpcmem buffer */
extern uint8_t *g_slot_va[MBH_NSLOT];
extern uint32_t g_slot_size[MBH_NSLOT];

/* worker pool: fn(ctx, worker, nworkers); the calling (executor) thread is worker 0 */
typedef void (*mbh_task_fn)(void *ctx, int w, int nw);
void mbh_parallel(mbh_task_fn fn, void *ctx, int nw);
int mbh_nworkers(void);

/* UDMA ring (one per thread that issues DMA; the executor owns it) */
typedef struct {
    void *next;
    uint32_t dst_stride : 24, desc_size : 2, dst_comp : 1, src_comp : 1, dst_bypass : 1, src_bypass : 1, order : 1, done : 1;
    uint32_t src, dst;
    uint32_t desc_type : 8, reserved0 : 24;
    uint32_t row_size : 24, nrows_lo : 8;
    uint32_t nrows_hi : 8, src_stride : 24;
    uint32_t offset : 24, reserved1 : 8;
} mbh_dma2d;                             /* 32 bytes, v75 layout */
int mbh_dma_2d(void *dst, const void *src, uint32_t row, uint32_t nrows, uint32_t dst_stride, uint32_t src_stride);
static inline int mbh_dma_1d(void *dst, const void *src, uint32_t n)
{
    int last = -1;
    const uint32_t CH = 1u << 22;
    for (uint32_t o = 0; o < n; o += CH) {
        uint32_t c = n - o < CH ? n - o : CH;
        last = mbh_dma_2d((uint8_t *)dst + o, (const uint8_t *)src + o, c, 1, c, c);
    }
    return last;
}
void mbh_dma_wait(int slot);             /* wait for descriptor slot (and every earlier one) */
void mbh_dma_drain(void);

/* cache maintenance of arena memory written by HVX / scalar stores before UDMA (bypass) or the host reads it, and of
 * memory the DSP is about to read through the cache after the host or UDMA wrote it */
void mbh_clean(const void *p, uint32_t n);
void mbh_inval(const void *p, uint32_t n);

/* kernels: return 0 on success; hard = lanes resolved by the exact scalar path */
int mbh_linear(const mbh_op *op, uint8_t *base, uint32_t *hard);
int mbh_quant(const mbh_op *op, uint8_t *base);
int mbh_lin16(const mbh_op *op, uint8_t *base);
int mbh_conv16(const mbh_op *op, uint8_t *base);
int mbh_glue(const mbh_op *op, uint8_t *base);
int mbh_f16x(const mbh_op *op, uint8_t *base);            /* kinds 32..47 (dsp/mbhtp_f16x.c) */
int mbh_fd(const mbh_op *op, uint8_t *base);              /* kinds 56..63 (dsp/mbhtp_fd.c) */
uint32_t mbh_i2c_scratch(const mbh_op *op, int MB);
int mbh_i2c_rows(const mbh_op *op, uint8_t *base, int rb, int rows, uint8_t *xst, uint32_t xstr, uint8_t *scr, int MB);
void mbh_quant_rows(const uint8_t *x, int xs, const float *ci, int8_t *q, int qs, float *rs, int K, int rows, int in16,
                    const float *ce, uint8_t *vb);
void mbh_qscale(HVX_Vector a, HVX_Vector *s_out, HVX_Vector *inv_out, HVX_VectorPred *bad);
void mbh_ci_order(const float *ci, float *ce, int Kv, int in16);
#define MBH_QV_BYTES 131072u
int mbh_test(int which, const uint8_t *src, int n, uint8_t *dst, int m, int64_t *st, int ns);

/* debug trace (probe 23): per op qtimer stamps, slot 0 = op start, 7 = op end, 1..6 kernel phases */
#define MBH_TRN 512
extern int g_tron;
extern uint32_t g_tr_n, g_tr_op[MBH_TRN];
extern uint64_t g_tr[MBH_TRN][8];
static inline void mbh_tr(int k) { if (g_tron && g_tr_n < MBH_TRN) g_tr[g_tr_n][k] = mbh_qt(); }

/* cross-op weight prefetch (mbhtp_pf.c, opt-in fp16 HMX variant) */
void mbh_pf_start(void);
void mbh_pf_stop(void);
int mbh_pf_begin(const mbh_op *tab, uint32_t i0, uint32_t i1, uint8_t *base, uint32_t ring_kb);
void mbh_pf_pump(uint32_t i);
const uint8_t *mbh_pf_cur(const uint8_t **banks);
void mbh_pf_wait_cur(void);
void mbh_pf_end_op(uint32_t i);
void mbh_pf_end(void);
uint8_t *mbh_handoff(uint32_t bytes);
void mbh_handoff_done(const uint8_t *slot, int dma);
void mbh_fwd_kill(const void *ddr);
void mbh_fwd_pin(const void *ddr, uint32_t rowb, uint32_t rows, const uint8_t *v, uint32_t vstr);
void mbh_fwd_put(const void *ddr, uint32_t rowb, uint32_t rows, const uint8_t *v, uint32_t vstr);
const uint8_t *mbh_fwd_get(const void *ddr, uint32_t rowb, uint32_t rows, uint32_t *vstr);

/* exact scalar arithmetic without double / _Float16 (mbhtp_exact.c): dq = (float)((double)acc * ((double)rs * ws)),
 * f16 conversions with round-to-nearest-even */
float mbh_dq_exact(int32_t acc, float rs, float ws);
uint16_t mbh_f2h(float f);
float mbh_h2f(uint16_t h);

/* HMX */
extern unsigned int g_rctx;
static inline uint32_t mbh_wt_range(uint32_t n_bytes) { return ((n_bytes - 128u) & ~127u) | 0x7Fu; }
static inline uint32_t mbh_cvt_ctrl(uint32_t bank, uint32_t frac_only, uint32_t sat, uint32_t retain)
{
    return (1u << 15) | ((frac_only & 1u) << 14) | ((bank & 3u) << 12) | ((sat & 1u) << 1) | (retain & 1u);
}
static inline void mbh_bias_bank(const void *addr)
{
    uint32_t rs = ((uint32_t)(uintptr_t)addr & ~255u);
    __asm__ volatile("bias = mxmem2(%0)\n" ::"r"(rs) : "memory");
}
#endif
