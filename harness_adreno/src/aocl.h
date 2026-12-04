/* aocl: Adreno OpenCL backend of the ModelBlaster IR runtime.
 *
 * Executes the plans of harness_k3ir/pack_ir.py (the same plan / wblob / cblob the K3 runtime runs) on a Qualcomm
 * Adreno GPU through the vendor OpenCL driver. The structure mirrors harness_k3ir: one k3_graph per plan, a kernel
 * table with one entry per op kind (aocl_kern.c: prepare = pick a kernel, pack weights, set arguments once;
 * enqueue = put the op's kernels on the in-order queue), and the reference C kernels (harness_k3ir/src/kern_ref.c)
 * as the fallback for any op the table does not take and as the numerics model.
 *
 * Interface for a runtime (XPU-RT GPU kernel kind; see README.md "Runtime interface"):
 *   aocl_init()                         one context + in-order queue on the Adreno
 *   aocl_load(plan, wblob, cblob, tag)  every TK_BUF tensor in device-visible SVM; weights / consts uploaded
 *   aocl_prepare(g)                     per-op kernels, packed weights, kernel arguments (once)
 *   aocl_set_input / aocl_get_output    host <-> graph IO (map / unmap; zero-copy on the unified memory)
 *   aocl_enqueue_ops(g, i0, i1)         ops [i0, i1) enqueued without waiting (op boundaries are the preemption
 *                                       points); CPU-fallback ops inside the range synchronise
 *   aocl_finish()                       wait for the queue
 */
#ifndef AOCL_H
#define AOCL_H
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stddef.h>
#include <stdint.h>

#include "k3ir.h"

#define AOCL_MAXK 16                    /* kernels per op */

typedef struct {
    cl_kernel k[AOCL_MAXK];
    cl_uint dims[AOCL_MAXK];
    size_t gws[AOCL_MAXK][3], lws[AOCL_MAXK][3];
    int uselws[AOCL_MAXK];
    int nk;
    int gpu;                            /* 1 = runs on the GPU, 0 = CPU reference fallback, 2 = no-op (fused away) */
    const char *impl;                   /* kernel name, for the profile */
    double flops, bytes;                /* roofline numbers of the op (2 x MACs; minimum DRAM traffic) */
    void *own[4];                       /* SVM allocations owned by the op (packed weights) */
    cl_mem img[2];                      /* images owned by the op */
    double kns[AOCL_MAXK];              /* per-kernel event ns under aocl_prof */
} aocl_op;

typedef struct aocl_graph {
    k3_graph g;
    aocl_op *ao;
    char tag[32];
    void *wsvm, *csvm;                  /* weight / const blobs in SVM */
    uint8_t *wh, *chost;                /* host copies of the blobs (weight packing at prepare) */
    void **base;                        /* per tensor: SVM allocation it lives in */
    size_t *bsize;
    double *prof_ns;                    /* per-op GPU time (events) under aocl_prof */
    int nfallback;
    void *rec;                          /* cl_qcom_recordable_queues recording of the whole graph (AOCL_REC=1) */
    int rec_tried;
} aocl_graph;

extern cl_context aocl_ctx;
extern cl_device_id aocl_dev;
extern cl_command_queue aocl_q;
extern int aocl_prof;                   /* events on every kernel; aocl_enqueue_ops accumulates prof_ns */
extern int aocl_verbose;

int aocl_init(void);
aocl_graph *aocl_load(const char *plan, const char *wb, const char *cb, const char *tag);
void aocl_prepare(aocl_graph *G);
void aocl_set_input(aocl_graph *G, int i, const void *src);
void aocl_get_output(aocl_graph *G, int i, void *dst);
void *aocl_map(aocl_graph *G, int tid, int write);      /* host pointer to a tensor (blocking map) */
void aocl_unmap(aocl_graph *G, int tid);
void aocl_enqueue_ops(aocl_graph *G, int i0, int i1);
void aocl_finish(void);
void aocl_finish_graph(void);                            /* wait for a graph: AOCL_WAIT 0 clFinish / 1 event spin / 3 host flag */
int aocl_wait_mode(void);
extern long aocl_flag_fallbacks;
void aocl_warm(double us, int blocking);                /* GPU spin kernel of `us` on a second queue (warm primitive) */
size_t aocl_tbytes(aocl_graph *G, int tid);

/* kernel table (aocl_kern.c) ----------------------------------------------------------------------------------- */
int aocl_kern_prepare(aocl_graph *G, int idx);          /* 1 if the GPU takes op idx (fills G->ao[idx]) */
int aocl_cnn_prepare(aocl_graph *G);                    /* fused CNN path for the whole graph (aocl_cnn.c), 1 if taken */
cl_kernel aocl_kernel(const char *section, const char *name, const char *defines);
void *aocl_svm(size_t bytes);                            /* SVM allocation, zeroed */
void aocl_svm_write(void *dst, const void *src, size_t n);
void aocl_svm_read(void *dst, const void *src, size_t n);
void aocl_arg_ptr(cl_kernel k, int i, const void *p);
void aocl_arg_i(cl_kernel k, int i, int v);
void aocl_arg_f(cl_kernel k, int i, float v);
void aocl_arg_mem(cl_kernel k, int i, cl_mem m);
void aocl_arg_local(cl_kernel k, int i, size_t bytes);
void aocl_add(aocl_op *o, cl_kernel k, int dims, const size_t *gws, const size_t *lws);
double aocl_now_ms(void);
#endif
