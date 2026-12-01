/* kern_s8_ref.c (k3_m5, Q481): reference kernels of the static per-tensor int8 path (s8_pack.py). Portable C, every
 * build. These are the bit-exact host golden of the path: the integer arithmetic of the ModelBlaster int8 golden
 * simulator (extract_graph._requantize_int / a21lib._requant_t, including its int32 wrap) with the float-defined
 * int8 maps (silu, requantize-on-concat, add) as tables computed by s8_pack.py from the simulator's own expressions.
 *
 * Kinds (ip layouts, NHWC int8 activations):
 *   conv_s8    in x, out y; w0 weights [OC][KH][KW][IC] int8, w1 bias int32, w2 multiplier int32, w3 shift int32,
 *              w4 optional table int8[256] (fused silu); ip: IC IH IW OC OH OW KH KW SH SW PH PW act_min act_max
 *              out_offset ldo ooff ldx xoff nchw_in (x is the NCHW graph input) nchw_out (y is an NCHW tensor of ldo
 *              channels, this conv writes channels ooff ..; else NHWC rows of ldo channels at offset ooff)
 *   map_s8     y[p ldo + ooff + c] = T(x[p ldi + ioff + c]), T = w0 table or the identity; ip: P C ldi ioff ldo ooff
 *   cat_s8     channel concat of n <= 4 inputs, input j through table w_j (or copied); ip: n P C0 C1 C2 C3 skip
 *              (bit j: input j was written in place by its producing conv_s8) ld0..ld3 off0..off3 (input j read at
 *              pixel stride ld_j, channel offset off_j: a channel slice of a wider tensor)
 *   ups_s8     NHWC nearest upsampling by an integer factor; ip: C IH IW scale
 *   qin_s8     fp32 -> int8: clamp(round half even(x / s), lo, hi) in float32 (a21lib.quant_input); ip: n lo hi; fp: s
 *   dq_s8      int8 -> fp32: float32(q) * s (a21lib.deq); ip: n; fp: s
 *   add_s8     y = w0[(a + 128) * 256 + b + 128] over [P][C]; ip: P act_min act_max c_float C lda aoff ldb boff;
 *              fp: scale_a scale_b scale_out (for the kernels' arithmetic form, checked against the table)
 *   maxpool_s8 NHWC max over the window (out-of-range taps skipped); ip: C IH IW OH OW KH KW SH SW PH PW */
#include <stdint.h>
#include <math.h>
#include <string.h>

#include "mb_interp.h"

#define IN(i) ((const int8_t *)mbpi_ptr(g, op->in[i]))
#define OUT(i) ((int8_t *)mbpi_ptr(g, op->out[i]))
#define P(i) (op->ip[i])

/* the golden's requantize: prod = (acc m + 2^30) >> 31 wrapped to int32; shift > 0: (prod + 2^(s-1)) >> s wrapped;
 * else prod << -s wrapped */
static inline int32_t s8_requant(int32_t acc, int32_t m, int32_t s)
{
    const int64_t prod64 = ((int64_t)acc * (int64_t)m + (1LL << 30)) >> 31;
    const int32_t prod = (int32_t)(uint32_t)(uint64_t)prod64;
    if (s > 0) return (int32_t)((uint32_t)prod + (uint32_t)(1u << (s - 1))) >> s;
    return (int32_t)((uint32_t)prod << (-s));
}

static void conv_s8_ref(mbpi_graph *g, mbpi_op *op)
{
    const int IC = (int)P(0), IH = (int)P(1), IW = (int)P(2), OC = (int)P(3), OH = (int)P(4), OW = (int)P(5);
    const int KH = (int)P(6), KW = (int)P(7), SH = (int)P(8), SW = (int)P(9), PH = (int)P(10), PW = (int)P(11);
    const int amin = (int)P(12), amax = (int)P(13), ooffs = (int)P(14), ldo = (int)P(15), ooff = (int)P(16);
    const int ldx = (int)P(17), xoff = (int)P(18), nchw = (int)P(19), nchw_out = (int)P(20);
    const int8_t *x = IN(0), *w = op->wp[0], *lut = op->wp[4];
    const int32_t *bias = op->wp[1], *mul = op->wp[2], *sft = op->wp[3];
    int8_t *y = OUT(0);
    for (int oh = 0; oh < OH; oh++)
        for (int ow = 0; ow < OW; ow++)
            for (int oc = 0; oc < OC; oc++) {
                int32_t acc = bias[oc];
                for (int kh = 0; kh < KH; kh++) {
                    const int ih = oh * SH - PH + kh;
                    if (ih < 0 || ih >= IH) continue;
                    for (int kw = 0; kw < KW; kw++) {
                        const int iw = ow * SW - PW + kw;
                        if (iw < 0 || iw >= IW) continue;
                        const int8_t *wr = w + (((size_t)oc * KH + kh) * KW + kw) * IC;
                        for (int ic = 0; ic < IC; ic++) {
                            const int8_t xv = nchw ? x[((size_t)ic * IH + ih) * IW + iw] : x[((size_t)ih * IW + iw) * ldx + xoff + ic];
                            acc += (int32_t)xv * (int32_t)wr[ic];
                        }
                    }
                }
                int32_t v = s8_requant(acc, mul[oc], sft[oc]) + ooffs;
                v = v < amin ? amin : (v > amax ? amax : v);
                const int8_t r = lut ? lut[v + 128] : (int8_t)v;
                if (nchw_out) y[((size_t)ooff + oc) * OH * OW + (size_t)oh * OW + ow] = r;
                else y[((size_t)oh * OW + ow) * ldo + ooff + oc] = r;
            }
}

void k3_s8_ref(mbpi_graph *g, mbpi_op *op)
{
    switch (op->kind) {
    case K_CONV_S8:
        conv_s8_ref(g, op);
        break;
    case K_MAP_S8: {
        const int8_t *x = IN(0), *t = op->wp[0];
        int8_t *y = OUT(0);
        for (int64_t p = 0; p < P(0); p++)
            for (int64_t c = 0; c < P(1); c++) {
                const int8_t v = x[p * P(2) + P(3) + c];
                y[p * P(4) + P(5) + c] = t ? t[v + 128] : v;
            }
        break;
    }
    case K_CAT_S8: {                  /* input j: pixel stride ip[7 + j], channel offset ip[11 + j] */
        int64_t ct = 0;
        for (int j = 0; j < P(0); j++) ct += P(2 + j);
        int8_t *y = OUT(0);
        for (int64_t p = 0; p < P(1); p++)
            for (int j = 0, co = 0; j < P(0); co += (int)P(2 + j), j++) {
                if (P(6) >> j & 1) continue;
                const int8_t *x = IN(j) + p * P(7 + j) + P(11 + j), *t = op->wp[j];
                for (int64_t k = 0; k < P(2 + j); k++) y[p * ct + co + k] = t ? t[x[k] + 128] : x[k];
            }
        break;
    }
    case K_ADD_S8: {                  /* ip: P mn mx c_float C lda aoff ldb boff; y [P][C] */
        int8_t *y = OUT(0);
        const int8_t *t = op->wp[0];
        for (int64_t p = 0; p < P(0); p++) {
            const int8_t *a = IN(0) + p * P(5) + P(6), *b = IN(1) + p * P(7) + P(8);
            for (int64_t c = 0; c < P(4); c++) y[p * P(4) + c] = t[(a[c] + 128) * 256 + b[c] + 128];
        }
        break;
    }
    case K_MAXPOOL_S8: {
        const int C = (int)P(0), IH = (int)P(1), IW = (int)P(2), OH = (int)P(3), OW = (int)P(4), KH = (int)P(5);
        const int KW = (int)P(6), SH = (int)P(7), SW = (int)P(8), PH = (int)P(9), PW = (int)P(10);
        const int8_t *x = IN(0);
        int8_t *y = OUT(0);
        for (int oh = 0; oh < OH; oh++)
            for (int ow = 0; ow < OW; ow++)
                for (int c = 0; c < C; c++) {
                    int8_t m = INT8_MIN;
                    for (int kh = 0; kh < KH; kh++) {
                        const int ih = oh * SH - PH + kh;
                        if (ih < 0 || ih >= IH) continue;
                        for (int kw = 0; kw < KW; kw++) {
                            const int iw = ow * SW - PW + kw;
                            if (iw < 0 || iw >= IW) continue;
                            const int8_t v = x[((size_t)ih * IW + iw) * C + c];
                            if (v > m) m = v;
                        }
                    }
                    y[((size_t)oh * OW + ow) * C + c] = m;
                }
        break;
    }
    case K_QIN_S8: {
        const float *x = (const float *)mbpi_ptr(g, op->in[0]), sc = (float)op->fp[0];
        int8_t *y = OUT(0);
        for (int64_t i = 0; i < P(0); i++) {
            float v = nearbyintf(x[i] / sc);         /* default rounding mode: half even */
            v = v < (float)P(1) ? (float)P(1) : (v > (float)P(2) ? (float)P(2) : v);
            y[i] = (int8_t)v;
        }
        break;
    }
    case K_DQ_S8: {
        const int8_t *x = IN(0);
        float *y = (float *)mbpi_ptr(g, op->out[0]);
        const float sc = (float)op->fp[0];
        for (int64_t i = 0; i < P(0); i++) y[i] = (float)x[i] * sc;
        break;
    }
    case K_UPS_S8: {
        const int64_t C = P(0), IH = P(1), IW = P(2), sc = P(3);
        const int8_t *x = IN(0);
        int8_t *y = OUT(0);
        for (int64_t oh = 0; oh < IH * sc; oh++)
            for (int64_t ow = 0; ow < IW * sc; ow++)
                memcpy(y + (oh * IW * sc + ow) * C, x + ((oh / sc) * IW + ow / sc) * C, (size_t)C);
        break;
    }
    default:
        break;
    }
}

#if defined(K3_NO_IME) || !defined(__riscv)
int k3_s8_prepare(mbpi_graph *g, mbpi_op *op) { (void)g; (void)op; return 0; }
void k3_s8_run(mbpi_graph *g, mbpi_op *op) { k3_s8_ref(g, op); }
void k3_s8_prof_dump(mbpi_graph *g) { (void)g; }
void k3_s8_plan(mbpi_graph *g) { (void)g; }
int k3_s8_pw, k3_s8, k3_s8_vst;
#endif
