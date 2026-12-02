/* htp: Hexagon v75 NPU (HTP) backend of the ModelBlaster IR runtime, for the XPU-RT runtime on the Arduino VENTUNO Q
 * (QCS8275). Same plans (harness_k3ir/pack_ir.py), same commands and RESULT lines as harness_k3ir's k3ir and
 * harness_adreno's aocl; the reference C kernels (harness_k3ir/src/kern_ref.c) are the CPU fallback and the numerics
 * model.
 *
 * Interface for a runtime (XPU-RT NPU kernel kind, the same shape as the aocl GPU kind):
 *   htp_init(power_mode)                unsigned PD, libmbhtp_skel.so, HAP power vote (0: DCVS default, 1: burst;
 *                                       bit 8: share VTCM / HMX per range, bit 9: workers spin while a range runs),
 *                                       VTCM + HMX acquired, dspqueue created and exported, HVX workers started
 *   htp_load(plan, wblob, cblob, tag)   plan read; tensors laid out
 *   htp_prepare(g)                      per op: NPU kernel or CPU fallback; one rpcmem arena per graph (tensors,
 *                                       constants, packed weights, op table) mapped once into the DSP (zero copy)
 *   htp_set_input / htp_get_output      host <-> arena (the cDSP is IO-coherent: no cache maintenance on the host)
 *   htp_enqueue_ops(g, i0, i1)          one dspqueue message per run of NPU ops; CPU-fallback ops split the range
 *                                       (op boundaries are the preemption points)
 *   htp_finish()                        wait for the last message
 * Per-op DSP timestamps (qtimer, 19.2 MHz) land in the arena and give the PROFOP rows. */
#ifndef HTP_H
#define HTP_H
#include <stddef.h>
#include <stdint.h>

#include "k3ir.h"
#include "mbhtp_ops.h"

typedef struct {
    int npu;                            /* 1 = NPU kernel, 0 = CPU reference fallback */
    const char *impl;
    double macs, bytes;
} htp_opinfo;

#define HTP_MAX_RTMASK 64
typedef struct htp_graph {
    k3_graph g;
    htp_opinfo *oi;
    char tag[32];
    int slot;                           /* DSP slot of the arena */
    uint8_t *arena;                     /* rpcmem */
    size_t asize;
    int afd;
    uint32_t tab_off, ts_off;
    mbh_op *tab;                        /* in the arena */
    uint64_t *ts;                       /* per op {start, end} qtimer, in the arena */
    uint8_t *wh;                        /* host copy of the weight blob (CPU fallback) */
    double *prof_ms;                    /* per op accumulated ms under htp_prof */
    int nfallback;
    uint32_t wpf_kb;                    /* opt-in cross-op weight prefetch ring (KB, 0: off; sent in mbh_msg.pad) */
    uint64_t hard;                      /* exact-path lanes of the last runs */
    uint32_t tf_off, tf_size;           /* src/htp_tf.c: arena region for merged linear weights (0: none) */
    uint32_t tab2_off;                  /* vq-dlm-resident (src/htp_hoist.c, HTP_HOIST=1): DDPM steps >= 1 op table (0: none) */
    uint32_t tab_run;                   /* op table sent in range messages: tab_off (default) or tab2_off */
    struct htp_hoist *hz;               /* hoist plan + temb-part cache (NULL: off) */
    int nrm;                            /* vq-lang: fused attentions with a runtime (input) mask */
    struct { uint32_t moff; int src, Sq, Sk, mrows; } rm[HTP_MAX_RTMASK];
} htp_graph;

extern int htp_prof, htp_verbose;
extern int htp_power_mode;

int htp_init(int power_mode);
void htp_shutdown(void);
extern double htp_last_range_us;
extern uint64_t htp_last_stamps[5];
htp_graph *htp_load(const char *plan, const char *wb, const char *cb, const char *tag);
void htp_prepare(htp_graph *G);
void htp_set_input(htp_graph *G, int i, const void *src);
void htp_get_output(htp_graph *G, int i, void *dst);
void htp_enqueue_ops(htp_graph *G, int i0, int i1);
void htp_finish(void);
void htp_enqueue_empty(htp_graph *G);
void htp_wait_release(double t_ms);            /* Q351 default: early wakeup HTP_EWAKE_US (1000) before the release */
void htp_early_wakeup(uint32_t us);              /* ovh probe */             /* ovh probe */
extern uint64_t htp_dsp_ticks;                   /* ovh probe: summed DSP range spans */
extern long htp_nmsg;
size_t htp_tbytes(htp_graph *G, int tid);
double htp_now_ms(void);
const char *htp_kind_name(int kind);
void htp_ref_run(htp_graph *G, int i);
int htp_probe(int which, const void *src, int n, void *dst, int m, int64_t *st, int ns);

/* host-side preparation of the NPU kinds (htp_kern.c) */
size_t htp_kern_size(htp_graph *G, int idx);                    /* arena bytes of the op's packed data (0: no NPU) */
int htp_kern_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t dst_off);    /* fills G->tab[idx]; 1 = taken */
uint32_t htp_off(htp_graph *G, int tid);
void htp_attn_masks_refresh(htp_graph *G);       /* vq-lang: rebuild runtime-mask P tiles from the fp32 input */
int htp_fuse16(htp_graph *G);
int htp_fuse_tf(htp_graph *G);
int htp_fuse_dav4(htp_graph *G);                                                                        /* src/htp_dav4.c */
uint32_t htp_tf_wpf_bits(htp_graph *G);
size_t htp_tf_reserve(htp_graph *G, size_t off);                                                      /* src/htp_tf.c */
size_t htp_kern_glue_bytes(htp_graph *G, int idx);                                   /* src/htp_fuse16.c (HTP_F16HMX=1) */
/* vq-dlm-resident: DDPM loop hoisting (src/htp_hoist.c; opt-in HTP_HOIST=1, byte-identical). Around each step s of
 * an action with temb row `key`: htp_hoist_pre (after the inputs are written), run, htp_finish, htp_hoist_post. */
size_t htp_hoist_reserve(htp_graph *G, size_t off);
void htp_hoist_plan(htp_graph *G);
void htp_hoist_pre(htp_graph *G, int s, int key);
void htp_hoist_post(htp_graph *G, int s, int key);
void htp_hoist_stats(htp_graph *G);
uint32_t htp_kern_linear_perm(htp_graph *G, int idx, const float *ci, int IC, int KH, int KW);                        /* arena offset of a tensor */
#endif
