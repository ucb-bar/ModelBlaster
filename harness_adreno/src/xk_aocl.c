/* xk_aocl.c: xk_aocl.h on top of aocl.h */
#include "aocl.h"
#include "xk_aocl.h"
#include <stdio.h>
#include <stdlib.h>
#define XK_CK(e, what) do { cl_int _e = (e); if (_e != CL_SUCCESS) { fprintf(stderr, "aocl: %s failed: %d\n", what, _e); exit(4); } } while (0)

int xk_aocl_open(void) { return aocl_init(); }
xk_aocl_graph *xk_aocl_load(const char *plan, const char *wb, const char *cb, const char *tag)
{
    aocl_graph *G = aocl_load(plan, wb, cb, tag);
    aocl_prepare(G);
    return G;
}
int xk_aocl_n_ops(const xk_aocl_graph *g) { return g->g.n_ops; }
int xk_aocl_nio(const xk_aocl_graph *g, int out) { return out ? g->g.n_out : g->g.n_in; }
static int tid(const xk_aocl_graph *g, int out, int i) { return out ? g->g.outputs[i] : g->g.inputs[i]; }
size_t xk_aocl_io_bytes(const xk_aocl_graph *g, int out, int i) { return aocl_tbytes((aocl_graph *)g, tid(g, out, i)); }
int xk_aocl_io_is_f32(const xk_aocl_graph *g, int out, int i) { return g->g.t[tid(g, out, i)].dtype == DT_F32; }
void xk_aocl_set_input(xk_aocl_graph *g, int i, const void *src) { aocl_set_input(g, i, src); }
void xk_aocl_get_output(xk_aocl_graph *g, int i, void *dst) { aocl_get_output(g, i, dst); }
int xk_aocl_exec(xk_aocl_graph *g) { aocl_enqueue_ops(g, 0, g->g.n_ops); aocl_finish_graph(); return 0; }
int xk_aocl_exec_ops(xk_aocl_graph *g, int i0, int i1) { aocl_enqueue_ops(g, i0, i1); aocl_finish_graph(); return 0; }
int xk_aocl_cpu_ops(const xk_aocl_graph *g) { return g->nfallback; }
void *xk_aocl_k3graph(xk_aocl_graph *g) { return &g->g; }
void *xk_aocl_map(xk_aocl_graph *g, int tid, int write) { return aocl_map(g, tid, write); }
void xk_aocl_unmap(xk_aocl_graph *g, int tid) { aocl_unmap(g, tid); aocl_finish(); }
void xk_aocl_tcopy(xk_aocl_graph *g, int tid, void *host, int to_dev)
{
    const size_t n = (size_t)g->g.t[tid].nelem * k3_esz(g->g.t[tid].dtype);
    XK_CK(to_dev ? clEnqueueSVMMemcpy(aocl_q, CL_FALSE, g->g.t[tid].data, host, n, 0, NULL, NULL)
              : clEnqueueSVMMemcpy(aocl_q, CL_FALSE, host, g->g.t[tid].data, n, 0, NULL, NULL), "SVMMemcpy tcopy");
}
void xk_aocl_sync(void) { aocl_finish(); }
