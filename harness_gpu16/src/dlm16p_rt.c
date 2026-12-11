/* dlm16p_rt.c: runtime of the PERSISTENT variant (dlm16.cl: two co-resident work-groups + device barrier; not robust under the default GPU governor, kept for the record; build/dlm16p). */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dlm16.h"
#include "dlm16_cl.h"            /* static const char dlm16_cl_src[] (generated from dlm16.cl): the persistent variant */

#define NWG 2
#define LSZ 256
struct dlm16_ctx {
    cl_platform_id p; cl_device_id d; cl_context c; cl_command_queue q; cl_program pr;
    cl_kernel ks, ka;
    cl_mem img, P, S, I, O, bar, win, sch, temb;
    int gen, dstep, steps, have_sched, stop, init;
    cl_event ev;
    double kms;
};
double dlm16_now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
#define CKR(e, what) do { cl_int _e = (e); if (_e) { fprintf(stderr, "dlm16: %s: OpenCL error %d\n", what, _e); return NULL; } } while (0)
#define CK(e, what) do { cl_int _e = (e); if (_e) { fprintf(stderr, "dlm16: %s: OpenCL error %d\n", what, _e); exit(3); } } while (0)

dlm16_ctx *dlm16_open(const char *weights, const char *opts)
{
    FILE *f = fopen(weights, "rb");
    if (!f) { perror(weights); return NULL; }
    char magic[8]; unsigned hdr[4];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "DLM16W01", 8) || fread(hdr, 4, 4, f) != 4) { fprintf(stderr, "dlm16: bad weight file\n"); return NULL; }
    char *defs = calloc(1, hdr[3] + 1);
    size_t isz = (size_t)hdr[0] * hdr[1] * 16, psz = (size_t)hdr[2] * 4;
    void *im = malloc(isz), *pm = malloc(psz);
    if (fread(defs, 1, hdr[3], f) != hdr[3] || fread(im, 1, isz, f) != isz || fread(pm, 1, psz, f) != psz) { fprintf(stderr, "dlm16: short weight file\n"); return NULL; }
    fclose(f);
    dlm16_ctx *C = calloc(1, sizeof *C);
    cl_int e;
    CKR(clGetPlatformIDs(1, &C->p, NULL), "platform");
    CKR(clGetDeviceIDs(C->p, CL_DEVICE_TYPE_GPU, 1, &C->d, NULL), "device");
    cl_context_properties cp[5] = {CL_CONTEXT_PLATFORM, (cl_context_properties)C->p, 0, 0, 0};
    const char *ph = getenv("G16_PERF");
    if (ph) {      /* cl_qcom_perf_hint: CL_CONTEXT_PERF_HINT_QCOM 0x40C2; HIGH 0x40C3, NORMAL 0x40C4, LOW 0x40C5 */
        cp[2] = 0x40C2; cp[3] = !strcmp(ph, "high") ? 0x40C3 : !strcmp(ph, "low") ? 0x40C5 : 0x40C4;
    }
    C->c = clCreateContext(cp, 1, &C->d, NULL, NULL, &e); CKR(e, "context");
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    C->q = clCreateCommandQueueWithProperties(C->c, C->d, qp, &e); CKR(e, "queue");
    const char *src = dlm16_cl_src;
    C->pr = clCreateProgramWithSource(C->c, 1, &src, NULL, &e); CKR(e, "program");
    char *o = malloc(strlen(defs) + (opts ? strlen(opts) : 0) + 256);
    sprintf(o, "-cl-std=CL3.0 %s %s", defs, opts ? opts : "");
    if (clBuildProgram(C->pr, 1, &C->d, o, NULL, NULL)) {
        static char log[1 << 16];
        clGetProgramBuildInfo(C->pr, C->d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "dlm16: build failed (%s)\n%s\n", o, log);
        return NULL;
    }
    C->ks = clCreateKernel(C->pr, "dlm_step", &e); CKR(e, "kernel dlm_step");
    C->ka = clCreateKernel(C->pr, "dlm_action", &e); CKR(e, "kernel dlm_action");
    for (int i = 0; i < 2; i++) {
        cl_kernel k = i ? C->ka : C->ks;
        size_t wg = 0; cl_ulong pm_ = 0, lm = 0;
        clGetKernelWorkGroupInfo(k, C->d, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
        clGetKernelWorkGroupInfo(k, C->d, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm_, &pm_, NULL);
        clGetKernelWorkGroupInfo(k, C->d, CL_KERNEL_LOCAL_MEM_SIZE, sizeof lm, &lm, NULL);
        printf("DLM16KINFO %s wgmax=%zu priv=%llu local=%llu opts=%s\n", i ? "dlm_action" : "dlm_step", wg,
               (unsigned long long)pm_, (unsigned long long)lm, opts ? opts : "");
        if (wg < LSZ) { fprintf(stderr, "dlm16: kernel work-group limit %zu < %d (register footprint)\n", wg, LSZ); return NULL; }
    }
    if (getenv("G16_INFO_ONLY")) return NULL;
    cl_image_format fm = {CL_RGBA, CL_UNSIGNED_INT32};
    cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, hdr[0], hdr[1], 0, 0, 0, 0, 0, 0, {NULL}};
    C->img = clCreateImage(C->c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, im, &e); CKR(e, "image");
    C->P = clCreateBuffer(C->c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, psz, pm, &e); CKR(e, "params");
    C->S = clCreateBuffer(C->c, CL_MEM_READ_WRITE, 512 << 10, NULL, &e); CKR(e, "scratch");
    C->I = clCreateBuffer(C->c, CL_MEM_READ_ONLY, 808 * 4, NULL, &e); CKR(e, "in");
    C->O = clCreateBuffer(C->c, CL_MEM_READ_WRITE, 256 * 4, NULL, &e); CKR(e, "out");
    C->bar = clCreateBuffer(C->c, CL_MEM_READ_WRITE, 64, NULL, &e); CKR(e, "bar");
    int z = 0;
    CKR(clEnqueueFillBuffer(C->q, C->bar, &z, 4, 0, 64, 0, NULL, NULL), "fill");
    CKR(clEnqueueFillBuffer(C->q, C->S, &z, 4, 0, 512 << 10, 0, NULL, NULL), "fill");
    free(im); free(pm); free(o); free(defs);
    cl_mem *a[] = {&C->img, &C->P, &C->S, &C->I, &C->O, &C->bar};
    for (int i = 0; i < 6; i++) CKR(clSetKernelArg(C->ks, i, sizeof(cl_mem), a[i]), "args");
    CKR(clSetKernelArg(C->ks, 7, sizeof(int), &C->stop), "args");
    { int z = 0; cl_mem nm = NULL;
      CKR(clSetKernelArg(C->ks, 8, sizeof(int), &z), "args"); CKR(clSetKernelArg(C->ks, 9, sizeof(cl_mem), &nm), "args");
      CKR(clSetKernelArg(C->ks, 10, sizeof(int), &z), "args"); }
    /* learn the barrier count of one step (warm-up on zero inputs) */
    float in0[808] = {0}, eps[192];
    dlm16_step(C, in0, in0 + 192, in0 + 448, eps);
    C->dstep = C->gen;
    return C;
}

void dlm16_close(dlm16_ctx *C)
{
    if (!C) return;
    clFinish(C->q);
    if (C->ev) clReleaseEvent(C->ev);
    cl_mem m[] = {C->img, C->P, C->S, C->I, C->O, C->bar, C->win, C->sch, C->temb};
    for (int i = 0; i < 9; i++) if (m[i]) clReleaseMemObject(m[i]);
    clReleaseKernel(C->ks); clReleaseKernel(C->ka); clReleaseProgram(C->pr); clReleaseCommandQueue(C->q); clReleaseContext(C->c);
    free(C);
}

static void launch(dlm16_ctx *C, cl_kernel k, int gbase_arg)
{
    CK(clSetKernelArg(k, gbase_arg, sizeof(int), &C->gen), "gbase");
    size_t g = NWG * LSZ, l = LSZ;
    if (C->ev) clReleaseEvent(C->ev);
    CK(clEnqueueNDRangeKernel(C->q, k, 1, NULL, &g, &l, 0, NULL, &C->ev), "launch");
}
static void kms(dlm16_ctx *C)
{

    cl_ulong s = 0, e = 0;
    clGetEventProfilingInfo(C->ev, CL_PROFILING_COMMAND_START, sizeof s, &s, NULL);
    clGetEventProfilingInfo(C->ev, CL_PROFILING_COMMAND_END, sizeof e, &e, NULL);
    C->kms = (e - s) * 1e-6;
}

void dlm16_step_enqueue(dlm16_ctx *C, const float *x, const float *temb, const float *cond)
{
    CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 0, 192 * 4, x, 0, NULL, NULL), "write x");
    CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 192 * 4, 256 * 4, temb, 0, NULL, NULL), "write temb");
    CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 448 * 4, 360 * 4, cond, 0, NULL, NULL), "write cond");
    launch(C, C->ks, 6);
    C->gen += C->dstep;
}
void dlm16_finish(dlm16_ctx *C) { clFinish(C->q); }

int dlm16_step(dlm16_ctx *C, const float *x, const float *temb, const float *cond, float *eps)
{
    float o[194];
    int g0 = C->gen;
    CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 0, 192 * 4, x, 0, NULL, NULL), "write x");
    CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 192 * 4, 256 * 4, temb, 0, NULL, NULL), "write temb");
    CK(clEnqueueWriteBuffer(C->q, C->I, CL_FALSE, 448 * 4, 360 * 4, cond, 0, NULL, NULL), "write cond");
    launch(C, C->ks, 6);
    CK(clEnqueueReadBuffer(C->q, C->O, CL_TRUE, 0, 194 * 4, o, 0, NULL, NULL), "read eps");
    memcpy(eps, o, 192 * 4);
    memcpy(&C->gen, o + 192, 4);
    if (o[193] != 0 && !getenv("G16_NOFAIL")) { fprintf(stderr, "dlm16: device barrier timed out (work-groups not co-resident?)\n"); exit(4); }
    if (C->dstep && !C->stop && C->gen - g0 != C->dstep) { fprintf(stderr, "dlm16: barrier count %d != %d\n", C->gen - g0, C->dstep); exit(3); }
    kms(C);
    return 0;
}

int dlm16_set_sched(dlm16_ctx *C, const double *sch, int steps, const float *temb, int nt)
{
    cl_int e;
    float *s = malloc(steps * 6 * 4);
    for (int i = 0; i < steps * 6; i++) s[i] = (float)sch[i];
    if (C->sch) clReleaseMemObject(C->sch);
    if (C->temb) clReleaseMemObject(C->temb);
    if (C->win) clReleaseMemObject(C->win);
    C->sch = clCreateBuffer(C->c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, steps * 6 * 4, s, &e); CK(e, "sched");
    C->temb = clCreateBuffer(C->c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)nt * 1024, (void *)temb, &e); CK(e, "temb");
    C->win = clCreateBuffer(C->c, CL_MEM_READ_ONLY, (360 + 192 + steps * 192) * 4, NULL, &e); CK(e, "win");
    free(s);
    C->steps = steps;
    cl_mem *a[] = {&C->img, &C->P, &C->S, &C->win, &C->sch, &C->temb};
    for (int i = 0; i < 6; i++) CK(clSetKernelArg(C->ka, i, sizeof(cl_mem), a[i]), "args");
    CK(clSetKernelArg(C->ka, 9, sizeof(cl_mem), &C->O), "args");
    CK(clSetKernelArg(C->ka, 10, sizeof(cl_mem), &C->bar), "args");
    C->have_sched = 1;
    return 0;
}

void dlm16_action_begin(dlm16_ctx *C, const float *win)
{
    CK(clEnqueueWriteBuffer(C->q, C->win, CL_FALSE, 0, (360 + 192 + C->steps * 192) * 4, win, 0, NULL, NULL), "write win");
    C->init = 1;
}

int dlm16_action_run(dlm16_ctx *C, int s0, int s1, float *xout)
{
    if (!C->have_sched) { fprintf(stderr, "dlm16: action without schedule\n"); return -1; }
    float o[194];
    CK(clSetKernelArg(C->ka, 6, sizeof(int), &s0), "s0");
    CK(clSetKernelArg(C->ka, 7, sizeof(int), &s1), "s1");
    CK(clSetKernelArg(C->ka, 8, sizeof(int), &C->init), "init");
    launch(C, C->ka, 11);
    C->init = 0;
    CK(clEnqueueReadBuffer(C->q, C->O, CL_TRUE, 0, 194 * 4, o, 0, NULL, NULL), "read x");
    memcpy(xout, o, 192 * 4);
    memcpy(&C->gen, o + 192, 4);
    if (o[193] != 0 && !getenv("G16_NOFAIL")) { fprintf(stderr, "dlm16: device barrier timed out (work-groups not co-resident?)\n"); exit(4); }
    kms(C);
    return 0;
}

int dlm16_action(dlm16_ctx *C, const float *win, float *xout)
{
    dlm16_action_begin(C, win);
    return dlm16_action_run(C, 0, C->steps, xout);
}
double dlm16_last_kernel_ms(dlm16_ctx *C) { return C->kms; }
int dlm16_max_spins(dlm16_ctx *C) { int b[4] = {0}; clEnqueueReadBuffer(C->q, C->bar, CL_TRUE, 0, 16, b, 0, NULL, NULL); return b[2]; }
/* last launch: QUEUED->SUBMIT, SUBMIT->START, START->END (ms) */
void dlm16_last_event_ms(dlm16_ctx *C, double *q2s, double *s2st, double *run)
{
    cl_ulong q = 0, s = 0, st = 0, e = 0;
    clGetEventProfilingInfo(C->ev, CL_PROFILING_COMMAND_QUEUED, sizeof q, &q, NULL);
    clGetEventProfilingInfo(C->ev, CL_PROFILING_COMMAND_SUBMIT, sizeof s, &s, NULL);
    clGetEventProfilingInfo(C->ev, CL_PROFILING_COMMAND_START, sizeof st, &st, NULL);
    clGetEventProfilingInfo(C->ev, CL_PROFILING_COMMAND_END, sizeof e, &e, NULL);
    *q2s = (s - q) * 1e-6; *s2st = (st - s) * 1e-6; *run = (e - st) * 1e-6;
}
/* timing variants of one step on the current inputs: mode 0 launch + blocking read; 1 launch + clFlush + spin on the
 * event status + read; 2 launch + clFinish + read; returns wall ms */
double dlm16_step_variant(dlm16_ctx *C, int mode)
{
    float o[194];
    double a = dlm16_now_ms();
    launch(C, C->ks, 6);
    if (mode == 1) {
        clFlush(C->q);
        cl_int st = 1;
        while (st != CL_COMPLETE) clGetEventInfo(C->ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL);
    } else if (mode == 2) clFinish(C->q);
    CK(clEnqueueReadBuffer(C->q, C->O, CL_TRUE, 0, 194 * 4, o, 0, NULL, NULL), "read eps");
    double w = dlm16_now_ms() - a;
    memcpy(&C->gen, o + 192, 4);
    kms(C);
    return w;
}
void dlm16_set_stop(dlm16_ctx *C, int stop)
{
    C->stop = stop;
    CK(clSetKernelArg(C->ks, 7, sizeof(int), &C->stop), "stop");
}
void dlm16_spin_stats(dlm16_ctx *C, int *timeouts, int *maxspins)
{
    int b[4] = {0};
    CK(clEnqueueReadBuffer(C->q, C->bar, CL_TRUE, 0, 16, b, 0, NULL, NULL), "read bar");
    *timeouts = b[1]; *maxspins = b[2];
}
int dlm16_gen(dlm16_ctx *C) { return C->gen; }
