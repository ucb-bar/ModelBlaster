/* xk_ort.h -- ONNX Runtime CPU unit for the multi-model walker (mb-interp mm), VENTUNO Q (vsros_sweep PREDECLARE A10).
 * One session per model, default SessionOptions (library-default intra-op threading, no affinity), fixed fp32 input. */
#pragma once
typedef struct xk_ort xk_ort;
xk_ort *xk_ort_load(const char *onnx_path, const char *input_raw);
int xk_ort_exec(xk_ort *o);            /* 0 on success */
const float *xk_ort_out(xk_ort *o, int i, long *n);   /* output i of the last exec (NULL past the last) */
