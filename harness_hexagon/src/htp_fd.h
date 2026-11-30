/* FastDepth NHWC binary16 plan variant (opt-in, htp-qnn252-fd): host side of the K_FD depthwise kind (src/htp_fd.c).
 * Plans built by harness_hexagon/fd/fd_plan.py carry op kind K_FD (outside the K3 enum, so no other backend runs them).
 * ip: N IC IH IW OC OH OW KH KW SH SW PH PW DH DW G (pack_ir conv2d_grouped keys; IH / IW = upsampled input size),
 * ip[16] = input upsample factor (nearest, 1 or 2), ip[17] = act (0 none, 1 relu, 2 relu6), ip[18] = 1 (NHWC).
 * DSP kind MBH_FDW (56, dsp/mbhtp_fd.c). */
#ifndef HTP_FD_H
#define HTP_FD_H
#include "htp.h"
#define K_FD 156
size_t htp_fd_size(htp_graph *G, int idx);
int htp_fd_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t doff);
void htp_fd_ref(htp_graph *G, int idx);
int htp_fd_fuse(htp_graph *G);          /* prepare pass: relu6 (ewise1 clip 0..6) into the fp16 HMX linear epilogue */
void htp_fd_lstat(int print);            /* HTP_LSTAT: per MBH_FDWP call counters (probe 25), reset (0) / print (1) */
#endif
