/* xk_qnn.h -- QAIRT (QNN) context graphs as one kernel kind of the multi-model XPU-RT walker (mb-interp mm).
 *
 * A "graph" is one graph of a QNN context binary (an offline-prepared HTP or GPU context: a whole model or one
 * segment of it). The walker runs it as one unit: xk_qnn_exec() is a blocking graphExecute issued by the walker
 * thread that owns the accelerator (a proxy hart, see mb_interp_mm.c). IO tensors are bound once to host buffers the
 * walker owns (RAW client buffers), so segments of one model hand over through the same host memory.
 *
 * The backend library is dlopen'ed (libQnnHtp.so / libQnnGpu.so from LD_LIBRARY_PATH); nothing of QAIRT is linked,
 * so a build without QAIRT on the machine still compiles (xk_qnn_open fails at run time).
 */
#ifndef XK_QNN_H
#define XK_QNN_H
#include <stddef.h>
#include <stdint.h>

typedef struct xk_qnn_be xk_qnn_be;
typedef struct xk_qnn_graph xk_qnn_graph;

/* perf: "burst" (DCVS off, max corners, sleep disabled), "high" (turbo corners), "default" (no vote).
 * poll_us: FastRPC polling time of the calling thread (0 = interrupt-driven completion, 9999 = spin up to 10 ms). */
xk_qnn_be *xk_qnn_open(const char *lib, const char *perf, int poll_us);
/* load graph 0 of a context binary; prio: QNN priority (0 low .. 100 normal .. 200 high), -1 = backend default */
xk_qnn_graph *xk_qnn_load(xk_qnn_be *be, const char *ctx_path, int prio);
int xk_qnn_nio(const xk_qnn_graph *g, int out);
const char *xk_qnn_io_name(const xk_qnn_graph *g, int out, int i);
size_t xk_qnn_io_bytes(const xk_qnn_graph *g, int out, int i);
int xk_qnn_io_is_f32(const xk_qnn_graph *g, int out, int i);
int xk_qnn_io_index(const xk_qnn_graph *g, int out, const char *name);   /* -1 if absent */
void xk_qnn_bind(xk_qnn_graph *g, int out, int i, void *buf);           /* buf must hold io_bytes */
void *xk_qnn_buf(const xk_qnn_graph *g, int out, int i);
/* bind every unbound IO to a fresh zeroed buffer */
void xk_qnn_bind_rest(xk_qnn_graph *g);
int xk_qnn_exec(xk_qnn_graph *g);      /* 0 on success */
double xk_qnn_load_ms(const xk_qnn_graph *g);
const char *xk_qnn_graph_name(const xk_qnn_graph *g);
#endif
