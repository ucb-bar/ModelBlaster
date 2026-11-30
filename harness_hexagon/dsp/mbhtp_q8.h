/* DSP side of the static W8A8 kinds (dsp/mbhtp_q8.c) */
#ifndef MBHTP_Q8_H
#define MBHTP_Q8_H
#include <stdint.h>
#include "../src/mbhtp_ops.h"
int mbh_q8_test(int which, const uint8_t *src, int n, uint8_t *dst, int m, int64_t *st, int ns);
int mbh_q8(const mbh_op *op, uint8_t *base);
#endif
