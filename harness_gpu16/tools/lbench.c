/* lbench: Adreno launch-overhead and load-path microbenchmarks (harness_gpu16).
 *   lbench info
 *   lbench launch FILE.cl KERNEL LX NLAUNCH      empty-ish kernel, 1 work-group of LX: back-to-back throughput,
 *                                               per-launch clFinish round trip, event START..END and END->START gaps
 *   lbench rate FILE.cl KERNEL GX LX OPS [opts]  median of 15 event times; rate = OPS * n * GX / t
 * Kernel signature: (__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
 *   in 16 MB floats (1e-3 * (i % 977)), out 16 MB, img RGBA_UINT32 1024 x 2048 (32 MB), cst 16 KB float4s; n = LB_N (256) */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
#define CK(e) do { cl_int _e = (e); if (_e) { fprintf(stderr, "line %d: err %d\n", __LINE__, _e); exit(1); } } while (0)
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static cl_platform_id P; static cl_device_id D; static cl_context C; static cl_command_queue Q;
static char *readf(const char *fn) { FILE *f = fopen(fn, "rb"); if (!f) { perror(fn); exit(1); } fseek(f, 0, SEEK_END); long n = ftell(f);
    fseek(f, 0, SEEK_SET); char *s = calloc(1, n + 1); if (fread(s, 1, n, f) != (size_t)n) exit(1); fclose(f); return s; }
static cl_kernel build(const char *fn, const char *kn, const char *opts) {
    char *src = readf(fn); cl_int e; cl_program pr = clCreateProgramWithSource(C, 1, (const char **)&src, NULL, &e); CK(e);
    if (clBuildProgram(pr, 1, &D, opts, NULL, NULL)) { static char log[65536];
        clGetProgramBuildInfo(pr, D, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); printf("LB %s BUILD FAIL\n%s\n", kn, log); exit(1); }
    cl_kernel k = clCreateKernel(pr, kn, &e); CK(e);
    size_t wg = 0, pw = 0; cl_ulong pm = 0, lm = 0;
    clGetKernelWorkGroupInfo(k, D, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
    clGetKernelWorkGroupInfo(k, D, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, NULL);
    clGetKernelWorkGroupInfo(k, D, CL_KERNEL_LOCAL_MEM_SIZE, sizeof lm, &lm, NULL);
    clGetKernelWorkGroupInfo(k, D, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof pw, &pw, NULL);
    printf("LBINFO %s wgmax=%zu pwm=%zu priv=%llu local=%llu\n", kn, wg, pw, (unsigned long long)pm, (unsigned long long)lm);
    return k; }
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    CK(clGetPlatformIDs(1, &P, NULL)); CK(clGetDeviceIDs(P, CL_DEVICE_TYPE_GPU, 1, &D, NULL)); cl_int e;
    C = clCreateContext(NULL, 1, &D, NULL, NULL, &e); CK(e);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    Q = clCreateCommandQueueWithProperties(C, D, qp, &e); CK(e);
    if (!strcmp(argv[1], "info")) {
        char s[8192]; size_t z; cl_ulong u; cl_uint ui;
        clGetDeviceInfo(D, CL_DEVICE_NAME, sizeof s, s, NULL); printf("DEV name=%s\n", s);
        clGetDeviceInfo(D, CL_DEVICE_VERSION, sizeof s, s, NULL); printf("DEV version=%s\n", s);
        clGetDeviceInfo(D, CL_DRIVER_VERSION, sizeof s, s, NULL); printf("DEV driver=%s\n", s);
        clGetDeviceInfo(D, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof z, &z, NULL); printf("DEV max_wg=%zu\n", z);
        clGetDeviceInfo(D, CL_DEVICE_LOCAL_MEM_SIZE, sizeof u, &u, NULL); printf("DEV local=%llu\n", (unsigned long long)u);
        clGetDeviceInfo(D, CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, sizeof u, &u, NULL); printf("DEV max_const=%llu\n", (unsigned long long)u);
        clGetDeviceInfo(D, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, sizeof u, &u, NULL); printf("DEV gcache=%llu\n", (unsigned long long)u);
        clGetDeviceInfo(D, CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE, sizeof ui, &ui, NULL); printf("DEV cacheline=%u\n", ui);
        clGetDeviceInfo(D, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof ui, &ui, NULL); printf("DEV cu=%u\n", ui);
        clGetDeviceInfo(D, CL_DEVICE_IMAGE2D_MAX_WIDTH, sizeof z, &z, NULL); printf("DEV img2d_w=%zu\n", z);
        clGetDeviceInfo(D, CL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof z, &z, NULL); printf("DEV img2d_h=%zu\n", z);
        clGetDeviceInfo(D, CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, sizeof z, &z, NULL); printf("DEV img_buf=%zu\n", z);
        clGetDeviceInfo(D, CL_DEVICE_PROFILING_TIMER_RESOLUTION, sizeof z, &z, NULL); printf("DEV timer_res_ns=%zu\n", z);
        { cl_bitfield b = 0; clGetDeviceInfo(D, 0x1063, sizeof b, &b, NULL); printf("DEV atomic_mem_caps=0x%llx\n", (unsigned long long)b);
          b = 0; clGetDeviceInfo(D, 0x1064, sizeof b, &b, NULL); printf("DEV atomic_fence_caps=0x%llx\n", (unsigned long long)b);
          cl_uint ms = 0; clGetDeviceInfo(D, CL_DEVICE_SVM_CAPABILITIES, sizeof ms, &ms, NULL); printf("DEV svm_caps=0x%x\n", ms); }
        clGetDeviceInfo(D, CL_DEVICE_EXTENSIONS, sizeof s, s, NULL); printf("DEV ext=%s\n", s);
        return 0; }
    const char *fn = argv[2], *kn = argv[3];
    int isl = !strcmp(argv[1], "launch");
    char opts[4096] = "-cl-std=CL3.0 ";
    for (int i = isl ? 6 : 7; i < argc; i++) { strcat(opts, argv[i]); strcat(opts, " "); }
    int n = getenv("LB_N") ? atoi(getenv("LB_N")) : 256;
    size_t NB = 16 << 20; float *h = malloc(NB); for (size_t i = 0; i < NB / 4; i++) h[i] = 1e-3f * (float)(i % 977);
    cl_mem in = clCreateBuffer(C, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, NB, h, &e); CK(e);
    cl_mem out = clCreateBuffer(C, CL_MEM_READ_WRITE, NB, NULL, &e); CK(e);
    cl_mem cst = clCreateBuffer(C, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 16384, h, &e); CK(e);
    cl_image_format fm = {CL_RGBA, CL_UNSIGNED_INT32}; size_t IW = getenv("LB_IMGW") ? atol(getenv("LB_IMGW")) : 1024, IH = getenv("LB_IMGH") ? atol(getenv("LB_IMGH")) : 2048;
    cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, IW, IH, 0, 0, 0, 0, 0, 0, {NULL}};
    unsigned *hi = malloc(IW * IH * 16); for (size_t i = 0; i < IW * IH * 4; i++) hi[i] = 0x3c003c00u ^ (unsigned)(i & 0x00ff00ff);
    cl_mem img = clCreateImage(C, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, hi, &e); CK(e);
    cl_kernel k = build(fn, kn, opts);
    CK(clSetKernelArg(k, 0, sizeof in, &in)); CK(clSetKernelArg(k, 1, sizeof out, &out)); CK(clSetKernelArg(k, 2, sizeof img, &img));
    CK(clSetKernelArg(k, 3, sizeof cst, &cst)); CK(clSetKernelArg(k, 4, sizeof n, &n));
    if (isl) {
        size_t l = atol(argv[4]); int N = atoi(argv[5]);
        for (int i = 0; i < 50; i++) CK(clEnqueueNDRangeKernel(Q, k, 1, NULL, &l, &l, 0, NULL, NULL)); clFinish(Q);
        double t0 = now_us(); for (int i = 0; i < N; i++) CK(clEnqueueNDRangeKernel(Q, k, 1, NULL, &l, &l, 0, NULL, NULL));
        double t1 = now_us(); clFinish(Q); double t2 = now_us();
        printf("LAUNCH %s l=%zu n=%d enqueue_us=%.2f backtoback_us=%.2f\n", kn, l, N, (t1 - t0) / N, (t2 - t0) / N);
        double *rt = malloc(N * sizeof(double));
        for (int i = 0; i < N; i++) { double a = now_us(); CK(clEnqueueNDRangeKernel(Q, k, 1, NULL, &l, &l, 0, NULL, NULL)); clFinish(Q); rt[i] = now_us() - a; }
        qsort(rt, N, sizeof(double), cmpd); printf("LAUNCH %s roundtrip_us med=%.2f p10=%.2f p90=%.2f\n", kn, rt[N / 2], rt[N / 10], rt[N * 9 / 10]);
        int M = N < 200 ? N : 200; cl_event *ev = malloc(M * sizeof(cl_event));
        for (int i = 0; i < M; i++) CK(clEnqueueNDRangeKernel(Q, k, 1, NULL, &l, &l, 0, NULL, &ev[i])); clFinish(Q);
        double *du = malloc(M * sizeof(double)), *gp = malloc(M * sizeof(double)); cl_ulong ps = 0, pe = 0;
        for (int i = 0; i < M; i++) { cl_ulong s, en; clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_START, sizeof s, &s, NULL);
            clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_END, sizeof en, &en, NULL); du[i] = (en - s) * 1e-3;
            gp[i] = i ? ((double)s - (double)pe) * 1e-3 : 0; if (!i) ps = s; pe = en; clReleaseEvent(ev[i]); }
        qsort(du, M, sizeof(double), cmpd); qsort(gp + 1, M - 1, sizeof(double), cmpd);
        printf("LAUNCH %s event_dur_us med=%.2f gap_us med=%.2f p90=%.2f span_per_launch_us=%.2f\n", kn, du[M / 2], gp[M / 2], gp[M * 9 / 10], (pe - ps) * 1e-3 / M);
        return 0; }
    size_t g = atol(argv[4]), l = atol(argv[5]); double ops = atof(argv[6]); double t[15], wl[15];
    for (int r = 0; r < 17; r++) { cl_event ev; { int z = 0; CK(clEnqueueFillBuffer(Q, out, &z, 4, 0, 4096, 0, NULL, NULL)); clFinish(Q); }
        double w0 = now_us();
        CK(clEnqueueNDRangeKernel(Q, k, 1, NULL, &g, &l, 0, NULL, &ev)); clWaitForEvents(1, &ev);
        if (r >= 2) wl[r - 2] = now_us() - w0;
        cl_ulong s, en; clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof s, &s, NULL);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof en, &en, NULL); if (r >= 2) t[r - 2] = (en - s) * 1e-9; clReleaseEvent(ev); }
    qsort(t, 15, sizeof(double), cmpd); qsort(wl, 15, sizeof(double), cmpd);
    printf("LBWALL %s wall_us=%.1f event_us=%.1f overhead_us=%.1f\n", kn, wl[7], t[7] * 1e6, wl[7] - t[7] * 1e6);
    { int b[4]; clEnqueueReadBuffer(Q, out, CL_TRUE, 0, 16, b, 0, NULL, NULL); printf("LBBAR timeouts=%d maxspins=%d\n", b[1], b[2]); }
    printf("LB %s g=%zu l=%zu n=%d t_us=%.2f rate_G=%.2f opts=%s\n", kn, g, l, n, t[7] * 1e6, ops * n * (double)g / t[7] * 1e-9, opts);
    return 0; }
