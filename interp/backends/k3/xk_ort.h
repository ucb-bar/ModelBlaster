/* xk_ort.h -- vendor ONNX Runtime (SpaceMIT EP) sessions as one unit kind of the k3ir mm walker (PREDECLARE A30, K3).
 * Model line in MODELS.txt:  model NAME ort 0 0 ONNX INPUT.bin
 * One ORT model is one unit (a whole network job). Sessions for widths 1/2/4/8 are created and warmed at load;
 * xk_ort_run(width) is issued by a proxy thread on the reserved caller hart (--ort-caller, default 7). */
#ifndef XK_ORT_H
#define XK_ORT_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct xk_ort_model xk_ort_model;
void xk_ort_init(int caller_hart, long spin_ns);
xk_ort_model *xk_ort_load(const char *name, const char *onnx, const char *inbin);
void xk_ort_run(xk_ort_model *m, int width);
const float *xk_ort_out(const xk_ort_model *m, size_t *n);
long xk_ort_runs(const xk_ort_model *m);
long xk_ort_moved(void);
#ifdef __cplusplus
}
#endif
#endif
