/* Dry-run stub of the OpenCL API calls harness_adreno/src makes (written from its call sites; the standard Khronos
 * headers provide the types). tools/dryrun links harness_adreno's runtime and kernel table against this so that
 * aocl_prepare's decisions (which ops get GPU kernels, which fall back to the CPU reference, kernel variants, packed
 * sizes) are computed on x86 without the Adreno. No kernel is compiled or run: programs, kernels, queues and images
 * are dummy handles; SVM allocations are lazily committed host memory, so weight packing really happens. The device
 * reports the Adreno 623 limits that the kernel table reads. */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static int g_dummy[64];
#define H(T, i) ((T)(void *)&g_dummy[i])

static cl_int info_str(const char *s, size_t n, void *v, size_t *r)
{
    const size_t l = strlen(s) + 1;
    if (v && n) { strncpy(v, s, n); ((char *)v)[n - 1] = 0; }
    if (r) *r = l;
    return CL_SUCCESS;
}
static cl_int info_val(const void *x, size_t xs, size_t n, void *v, size_t *r)
{
    if (v && n >= xs) memcpy(v, x, xs);
    if (r) *r = xs;
    return CL_SUCCESS;
}

cl_int clGetPlatformIDs(cl_uint n, cl_platform_id *p, cl_uint *np)
{
    if (p && n) p[0] = H(cl_platform_id, 0);
    if (np) *np = 1;
    return CL_SUCCESS;
}
cl_int clGetPlatformInfo(cl_platform_id p, cl_platform_info w, size_t n, void *v, size_t *r)
{
    (void)p; (void)w;
    return info_str("QUALCOMM Snapdragon(TM) (mb dry-run stub)", n, v, r);
}
cl_int clGetDeviceIDs(cl_platform_id p, cl_device_type t, cl_uint n, cl_device_id *d, cl_uint *nd)
{
    (void)p; (void)t;
    if (d && n) d[0] = H(cl_device_id, 1);
    if (nd) *nd = 1;
    return CL_SUCCESS;
}
cl_int clGetDeviceInfo(cl_device_id d, cl_device_info w, size_t n, void *v, size_t *r)
{
    (void)d;
    switch (w) {
    case CL_DEVICE_NAME: return info_str("QUALCOMM Adreno(TM) 623 (mb dry-run stub)", n, v, r);
    case CL_DRIVER_VERSION: return info_str("OpenCL 3.0 QUALCOMM build: dry-run stub Compiler E031", n, v, r);
    case CL_DEVICE_IMAGE_PITCH_ALIGNMENT: { cl_uint x = 64; return info_val(&x, sizeof x, n, v, r); }
    case CL_DEVICE_IMAGE2D_MAX_HEIGHT: case CL_DEVICE_IMAGE2D_MAX_WIDTH: { size_t x = 16384; return info_val(&x, sizeof x, n, v, r); }
    default: if (v && n) memset(v, 0, n); if (r) *r = 0; return CL_SUCCESS;
    }
}
cl_context clCreateContext(const cl_context_properties *p, cl_uint n, const cl_device_id *d,
                           void (CL_CALLBACK *cb)(const char *, const void *, size_t, void *), void *u, cl_int *e)
{
    (void)p; (void)n; (void)d; (void)cb; (void)u;
    if (e) *e = CL_SUCCESS;
    return H(cl_context, 2);
}
cl_command_queue clCreateCommandQueueWithProperties(cl_context c, cl_device_id d, const cl_queue_properties *p, cl_int *e)
{
    (void)c; (void)d; (void)p;
    if (e) *e = CL_SUCCESS;
    return H(cl_command_queue, 3);
}
cl_program clCreateProgramWithSource(cl_context c, cl_uint n, const char **s, const size_t *l, cl_int *e)
{
    (void)c; (void)n; (void)s; (void)l;
    if (e) *e = CL_SUCCESS;
    return H(cl_program, 4);
}
cl_program clCreateProgramWithBinary(cl_context c, cl_uint n, const cl_device_id *d, const size_t *l,
                                     const unsigned char **b, cl_int *bs, cl_int *e)
{
    (void)c; (void)n; (void)d; (void)l; (void)b;
    if (bs) *bs = CL_INVALID_BINARY;
    if (e) *e = CL_INVALID_BINARY;
    return NULL;
}
cl_int clBuildProgram(cl_program p, cl_uint n, const cl_device_id *d, const char *o,
                      void (CL_CALLBACK *cb)(cl_program, void *), void *u)
{
    (void)p; (void)n; (void)d; (void)o; (void)cb; (void)u;
    return CL_SUCCESS;
}
cl_int clGetProgramBuildInfo(cl_program p, cl_device_id d, cl_program_build_info w, size_t n, void *v, size_t *r)
{
    (void)p; (void)d; (void)w;
    return info_str("", n, v, r);
}
cl_int clGetProgramInfo(cl_program p, cl_program_info w, size_t n, void *v, size_t *r)
{
    (void)p; (void)w;
    if (v && n) memset(v, 0, n);       /* binary size 0: nothing is cached */
    if (r) *r = 0;
    return CL_SUCCESS;
}
cl_int clReleaseProgram(cl_program p) { (void)p; return CL_SUCCESS; }
cl_kernel clCreateKernel(cl_program p, const char *name, cl_int *e)
{
    (void)p; (void)name;
    if (e) *e = CL_SUCCESS;
    return (cl_kernel)calloc(1, 16);
}
cl_int clReleaseKernel(cl_kernel k) { (void)k; return CL_SUCCESS; }
cl_int clGetKernelWorkGroupInfo(cl_kernel k, cl_device_id d, cl_kernel_work_group_info w, size_t n, void *v, size_t *r)
{
    (void)k; (void)d; (void)w;
    if (v && n) memset(v, 0, n);
    if (r) *r = 0;
    return CL_SUCCESS;
}
cl_int clSetKernelArg(cl_kernel k, cl_uint i, size_t s, const void *v) { (void)k; (void)i; (void)s; (void)v; return CL_SUCCESS; }
cl_int clSetKernelArgSVMPointer(cl_kernel k, cl_uint i, const void *v) { (void)k; (void)i; (void)v; return CL_SUCCESS; }
void *clSVMAlloc(cl_context c, cl_svm_mem_flags f, size_t n, cl_uint a)
{
    (void)c; (void)f; (void)a;
    void *p = mmap(NULL, n ? n : 1, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}
void clSVMFree(cl_context c, void *p) { (void)c; (void)p; }
cl_mem clCreateBuffer(cl_context c, cl_mem_flags f, size_t n, void *h, cl_int *e)
{
    (void)c; (void)f; (void)n; (void)h;
    if (e) *e = CL_SUCCESS;
    return (cl_mem)calloc(1, 16);
}
cl_mem clCreateImage(cl_context c, cl_mem_flags f, const cl_image_format *fm, const cl_image_desc *d, void *h, cl_int *e)
{
    (void)c; (void)f; (void)fm; (void)d; (void)h;
    if (e) *e = CL_SUCCESS;
    return (cl_mem)calloc(1, 16);
}
#define EV(ev) do { if (ev) *(ev) = (cl_event)calloc(1, 16); } while (0)
cl_int clEnqueueSVMMemcpy(cl_command_queue q, cl_bool b, void *d, const void *s, size_t n, cl_uint ne, const cl_event *w, cl_event *ev)
{
    (void)q; (void)b; (void)ne; (void)w;
    memcpy(d, s, n);
    EV(ev);
    return CL_SUCCESS;
}
cl_int clEnqueueSVMMemFill(cl_command_queue q, void *d, const void *p, size_t ps, size_t n, cl_uint ne, const cl_event *w, cl_event *ev)
{
    (void)q; (void)ne; (void)w;
    for (size_t i = 0; i + ps <= n; i += ps) memcpy((char *)d + i, p, ps);
    EV(ev);
    return CL_SUCCESS;
}
cl_int clEnqueueSVMMap(cl_command_queue q, cl_bool b, cl_map_flags f, void *p, size_t n, cl_uint ne, const cl_event *w, cl_event *ev)
{
    (void)q; (void)b; (void)f; (void)p; (void)n; (void)ne; (void)w;
    EV(ev);
    return CL_SUCCESS;
}
cl_int clEnqueueSVMUnmap(cl_command_queue q, void *p, cl_uint ne, const cl_event *w, cl_event *ev)
{
    (void)q; (void)p; (void)ne; (void)w;
    EV(ev);
    return CL_SUCCESS;
}
cl_int clEnqueueFillBuffer(cl_command_queue q, cl_mem m, const void *p, size_t ps, size_t o, size_t n, cl_uint ne, const cl_event *w, cl_event *ev)
{
    (void)q; (void)m; (void)p; (void)ps; (void)o; (void)n; (void)ne; (void)w;
    EV(ev);
    return CL_SUCCESS;
}
void *clEnqueueMapBuffer(cl_command_queue q, cl_mem m, cl_bool b, cl_map_flags f, size_t o, size_t n, cl_uint ne, const cl_event *w, cl_event *ev, cl_int *e)
{
    (void)q; (void)m; (void)b; (void)f; (void)o; (void)ne; (void)w;
    EV(ev);
    if (e) *e = CL_SUCCESS;
    return calloc(1, n ? n : 1);
}
cl_int clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint d, const size_t *o, const size_t *g, const size_t *l,
                              cl_uint ne, const cl_event *w, cl_event *ev)
{
    (void)q; (void)k; (void)d; (void)o; (void)g; (void)l; (void)ne; (void)w;
    EV(ev);
    return CL_SUCCESS;
}
cl_int clEnqueueMarkerWithWaitList(cl_command_queue q, cl_uint ne, const cl_event *w, cl_event *ev) { (void)q; (void)ne; (void)w; EV(ev); return CL_SUCCESS; }
cl_int clFinish(cl_command_queue q) { (void)q; return CL_SUCCESS; }
cl_int clFlush(cl_command_queue q) { (void)q; return CL_SUCCESS; }
cl_int clGetEventInfo(cl_event e, cl_event_info w, size_t n, void *v, size_t *r)
{
    (void)e; (void)w;
    cl_int st = CL_COMPLETE;
    return info_val(&st, sizeof st, n, v, r);
}
cl_int clGetEventProfilingInfo(cl_event e, cl_profiling_info w, size_t n, void *v, size_t *r)
{
    (void)e; (void)w;
    cl_ulong t = 0;
    return info_val(&t, sizeof t, n, v, r);
}
cl_int clReleaseEvent(cl_event e) { (void)e; return CL_SUCCESS; }
void *clGetExtensionFunctionAddressForPlatform(cl_platform_id p, const char *n) { (void)p; (void)n; return NULL; }
