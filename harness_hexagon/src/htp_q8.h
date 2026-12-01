/* Static W8A8 kinds (opt-in plan variant, REPORT 16f): host side (src/htp_q8.c). Plans built by
 * harness_hexagon/q8/q8_plan.py carry op kind K_Q8 (outside the K3 enum, so no other backend runs them); ip[0] is the
 * subkind, ip[30] the packed bytes in the weight blob at w[0], ip[31] the offset of the bank / constant part. */
#ifndef HTP_Q8_H
#define HTP_Q8_H
#include "htp.h"
#define K_Q8 100
enum { Q8_IN = 1, Q8_CONV = 2, Q8_POOL = 3, Q8_DCONV = 4, Q8_FC = 5 };
enum { Q8CV_U8 = 0, Q8CV_V16 = 1, Q8CV_ADDI = 2, Q8CV_ADDV = 3 };
#define Q8_KV 5                 /* residual-branch int16 units: s_y / 2^Q8_KV */
int htp_q8_probe(int argc, char **argv);
size_t htp_q8_size(htp_graph *G, int idx);
int htp_q8_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t doff);
void htp_q8_ref(htp_graph *G, int idx);
void htp_q8_stat_print(int iters);
void htp_q8_opstat_print(htp_graph *G, int iters);
int htp_q8_bw(int argc, char **argv);
#endif
