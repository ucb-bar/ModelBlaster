/* mbhtp_ops.h: op table shared by the host (aarch64) and the DSP (hexagon, 32-bit). Fixed-width fields only; all
 * tensor references are byte offsets into the graph's arena (one rpcmem buffer per graph, mapped into a DSP slot). */
#ifndef MBHTP_OPS_H
#define MBHTP_OPS_H
#include <stdint.h>

enum {
    MBH_NONE = 0,          /* CPU fallback (host runs the reference kernel) */
    MBH_LINEAR = 1,        /* K_LINEAR_DQ_S8 / K_LINEAR3_DQ_S8 / K_LINEAR_DQ_ADD_S8: HMX exact int32 + HVX dequant */
    MBH_QUANT = 2,         /* K_QUANTIZE_ROWS_S8 (HVX, exact) */
    MBH_IM2COL = 3,        /* K_IM2COL, 16-bit elements, NHWC (P(13) = 1) or NCHW */
    MBH_COPY2D = 4,        /* strided copies expressible as 2D DMA */
    MBH_EW = 5,            /* elementwise fp16 kinds (add, mul, relu, ewise2, mul_scalar, sigmoid, gelu, ...) */
    MBH_LNORM = 6,         /* layer_norm fp16 */
    MBH_SOFTMAX = 7,       /* softmax fp16 */
    MBH_BMM = 8,           /* bmm_strided / matmul fp16 (fp32 accumulation in the reference order) */
    MBH_SDPA = 9,          /* sdpa fp16 (bounded error) */
    MBH_POOL = 10,         /* maxpool2d fp16, channels-last */
    MBH_ROPE = 13,         /* rope_half fp16, half = 32 */
    MBH_CONV = 14,         /* conv2d fp16, kernel == stride, no padding (patch embedding) */         /* rope_half fp16, half = 32 */
    MBH_TRANS = 12,        /* batched 2D transpose, 16-bit elements */
    MBH_CONVT = 11,        /* conv_transpose2d fp16, kernel == stride (bounded error) */
    MBH_LIN16 = 15,        /* opt-in: fp16 linear on HMX fp16 (+ fused act / addend), bounded error */
    MBH_CONV16 = 16,       /* opt-in: fp16 conv2d NCHW (stride-1 columns) on HMX fp16, bounded error */
    MBH_DWC = 17,
    MBH_MSDA = 18,
    MBH_WATTN = 19,        /* vq-lang-gd: Swin window attention (S 49, D 32), fp16 on HVX (dsp/mbhtp_wattn.c) */         /* vq-lang-gd: multi-scale deformable attention core, fp16 on HVX (dsp/mbhtp_msda.c) */          /* vq-ports: grouped conv2d, one input channel per group (depthwise x m), NCHW fp16 on HVX, exact (dsp/mbhtp_dwc.c) */
    /* 32..47: fp16 HMX variant, model-level fusions (htp-dav2; host passes in src/htp_fuse16.c, kernels in
     * dsp/mbhtp_f16x.c) */
    MBH_RSZH = 32,         /* bilinear resize along H (transpose -> matmul -> transpose of a 2-tap matrix), exact */
    MBH_PWC = 33,          /* 1x1 conv2d with OC <= 4 (+ sigmoid, * scalar), fp32 sums in the reference order */
    MBH_Q8 = 40,           /* opt-in plan variant: static W8A8 kinds (dsp/mbhtp_q8.c, src/htp_q8.c); ip[0] = subkind */
    MBH_FDW = 56,          /* opt-in FastDepth NHWC variant: depthwise conv NHWC binary16 on HVX (dsp/mbhtp_fd.c, src/htp_fd.c) */
    MBH_FDH = 57,          /* opt-in FastDepth NHWC variant: 1x1 conv OC = 1 (head) on HVX */
    MBH_FDSTEM = 59,       /* opt-in FastDepth NHWC variant: stem 3x3 s2 conv from the fp32 NCHW input (cast + im2col in VTCM, HMX) */
    MBH_FDWP = 58,         /* opt-in FastDepth NHWC variant: depthwise (HVX) -> 1x1 conv (HMX fp16) fused in VTCM */
    MBH_NKINDS
};

/* flags */
#define MBH_F_OUT16   (1u << 0)   /* outputs binary16 (else fp32) */
#define MBH_F_IN16    (1u << 1)   /* float input binary16 */
#define MBH_F_BIAS    (1u << 2)
#define MBH_F_ADD     (1u << 3)   /* linear_dq_add: addend in add */
#define MBH_F_ADD16   (1u << 4)
#define MBH_F_QFUSE   (1u << 12)  /* linear: in0 = the quantize op's float input, in1 = its col_inv; rows quantized in VTCM */
#define MBH_F_PRE     (1u << 5)   /* lin16 (htp-dav2): run the UDMA list at ip[23] (arena offset) first (patch-embedding im2col) */
#define MBH_F_I2C     (1u << 13)  /* linear (with QFUSE): in0 = the im2col's input (fp16), ip[0..13] = im2col params; rows built in VTCM */
#define MBH_F_LN      (1u << 15)  /* opt-in fp16 HMX linear: also writes out1 = layer_norm(out0 rows) (ip[20] gamma/beta, ip[21] flags, fp[4] eps) */
#define MBH_F_PIN     (1u << 16)  /* opt-in fp16 HMX linear: output read again much later; keep a forwarded VTCM copy pinned */
#define MBH_F_HOIST   (1u << 17)  /* vq-dlm-resident: skipped on DDPM steps >= 1 (HTP_HOIST); not kept in the step residency */
#define MBH_F_WPF     (1u << 14)  /* opt-in fp16 HMX linear: weights may come from the cross-op prefetch ring (dsp/mbhtp_pf.c) */
#define MBH_F_CHECK   (1u << 8)   /* debug: count hard lanes */
#define MBH_F_V16     (1u << 9)   /* opt-in variant: 16-bit shifted HMX output (not exact; Q222) */
#define MBH_F_REQ     (1u << 10)  /* opt-in variant: requantized output conversion (not exact; Q222) */

typedef struct {
    uint32_t kind, flags;
    int32_t M, K, N, nout;
    int32_t n0, n1, n2;            /* output column split (linear3) */
    int32_t kt, nt;                /* K / 32, N / 32 tile counts (padded) */
    uint32_t in0, in1, in2;        /* linear: A (int8 [M,K]), row_scale (f32 [M]), addend; other kinds: inputs */
    uint32_t out0, out1, out2;
    uint32_t w;                    /* linear: packed weights [nt][kt][1024] */
    uint32_t bank;                 /* linear: bias banks [nt][4][256] */
    uint32_t cs;                   /* linear: per padded column {w_scale, bias} f32 [2][nt*32]; quant: col_inv */
    int32_t ip[24];
    float fp[8];
} mbh_op;                          /* 80 + 96 + 32 = 208 bytes */

/* dspqueue messages */
typedef struct { uint32_t cmd, slot, tab_off, ts_off, i0, i1, seq, pad; } mbh_msg;     /* cmd 1 = run range; pad = weight
                                                                                         * prefetch ring KB (0: off) */
typedef struct { uint32_t seq, status, hard, pad; uint64_t t0, t1; } mbh_rsp;
/* opt-in shared-memory mailbox (fp16 HMX variant): one rpcmem page mapped in slot MBH_MB_SLOT; the host writes the
 * message (cmd 2, seq last) at offset 0 and also sends it on the dspqueue (wakes a sleeping executor); the executor
 * runs each seq once, from whichever path sees it first, and answers only in the mailbox (offset 256) */
#define MBH_MB_SLOT 15
#define MBH_MB_RSP 256
/* r4-stu: qtimer time (19.2 MHz, the host's cntvct) until which the executor is committed to polling the mailbox
 * (written by the DSP at each poll window start); with HTP_MBONLY=1 the host skips the dspqueue doorbell before it */
#define MBH_MB_DL 512
/* r6-hang (C595 diagnosis, opt-in g_stu_flags bit 13 = HTP_MBDIAG=1): executor state block, written + cleaned by the
 * DSP at each executor state change; the host prints it when a mailbox wait times out */
#define MBH_MB_ST 1024
typedef struct { uint32_t where, wseq, mb_last, jhead, jtail, mb_seen, n_mb, n_db, n_drop, n_cmd1, n_sleep, n_take; uint64_t t; } mbh_mbst;

#endif
