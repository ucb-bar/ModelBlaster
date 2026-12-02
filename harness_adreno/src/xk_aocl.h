/* xk_aocl.h -- the Adreno OpenCL backend (aocl) as one kernel kind of the multi-model XPU-RT walker (k3ir mm), the
 * counterpart of xk_qnn.h (QNN context graphs) in the ventuno-xpurt branch.
 *
 * A "graph" is one ModelBlaster plan (pack_ir.py: the same plan / wblob / cblob files the K3 kinds run). The walker
 * runs it on the GPU proxy hart (hart 18, kind G) either as one unit (xk_aocl_exec) or op by op
 * (xk_aocl_exec_ops(g, i, i + 1): the U_OP unit of the k3ir kinds, so tables can preempt / interleave at op
 * boundaries). Every call is blocking (enqueue on the backend's in-order queue + clFinish), as xk_qnn_exec is; the
 * non-blocking form for overlap is aocl_enqueue_ops() + aocl_finish() (aocl.h).
 * IO: graph inputs / outputs are device SVM tensors; xk_aocl_set_input / xk_aocl_get_output copy from / to host
 * buffers. Tensor order / sizes are the plan's (k3_graph inputs / outputs).
 * Thread safety: one proxy thread per backend (one context + queue); graphs of several models share it. */
#ifndef XK_AOCL_H
#define XK_AOCL_H
#include <stddef.h>

typedef struct aocl_graph xk_aocl_graph;

int xk_aocl_open(void);                                          /* 0 on success; once per process */
xk_aocl_graph *xk_aocl_load(const char *plan, const char *wblob, const char *cblob, const char *tag);  /* + prepare */
int xk_aocl_n_ops(const xk_aocl_graph *g);
int xk_aocl_nio(const xk_aocl_graph *g, int out);
size_t xk_aocl_io_bytes(const xk_aocl_graph *g, int out, int i);
int xk_aocl_io_is_f32(const xk_aocl_graph *g, int out, int i);
void xk_aocl_set_input(xk_aocl_graph *g, int i, const void *src);
void xk_aocl_get_output(xk_aocl_graph *g, int i, void *dst);
int xk_aocl_exec(xk_aocl_graph *g);                               /* whole graph, blocking; 0 on success */
int xk_aocl_exec_ops(xk_aocl_graph *g, int i0, int i1);           /* ops [i0, i1), blocking */
int xk_aocl_cpu_ops(const xk_aocl_graph *g);                      /* ops left to the CPU reference (0 = all on GPU) */
/* vq-offload: tensor access for cross-kind hand-offs (the XPU-RT walker's xlink): the plan's tensor table (a k3_graph *)
 * and a blocking host map / unmap of one tensor (coarse-grained SVM) */
void *xk_aocl_k3graph(xk_aocl_graph *g);
void *xk_aocl_map(xk_aocl_graph *g, int tid, int write);
void xk_aocl_unmap(xk_aocl_graph *g, int tid);
/* non-blocking SVM copy of one tensor from (to_dev = 1) / to (0) a host buffer; xk_aocl_sync waits for all of them */
void xk_aocl_tcopy(xk_aocl_graph *g, int tid, void *host, int to_dev);
void xk_aocl_sync(void);
#endif
