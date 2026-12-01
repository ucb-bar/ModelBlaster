/* cbench: conv kernel microbenchmark (aocl convh layout).
 *   cbench FILE.cl KERNEL IC IH IW OC KH KW S P LX LY [opts]
 * x: zero-bordered NHWC half [IH + 2P][IW + 2P][IC]; weights: RGBA-float image of 8 halves per texel, texel (oc / 8,
 * (kh * KW + kw) * IC + ic); y: NCHW half. Kernel args as kernels.cl convh (dilation 1). Prints the median of 15 event
 * times, GFLOP/s, register footprint (CL_KERNEL_PRIVATE_MEM_SIZE), wave size, and a sampled check against fp64. */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define CK(e) do { cl_int _e = (e); if (_e) { fprintf(stderr, "line %d: err %d\n", __LINE__, _e); exit(1); } } while (0)
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static uint16_t f2h(float x) { _Float16 h = (_Float16)x; uint16_t r; memcpy(&r, &h, 2); return r; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
int main(int argc, char **argv)
{
    if (argc < 12) { fprintf(stderr, "usage\n"); return 2; }
    const char *file = argv[1], *kname = argv[2];
    int IC = atoi(argv[3]), IH = atoi(argv[4]), IW = atoi(argv[5]), OC = atoi(argv[6]), KH = atoi(argv[7]), KW = atoi(argv[8]);
    int S = atoi(argv[9]), P = atoi(argv[10]);
    size_t LX = atoi(argv[11]), LY = atoi(argv[12]);
    char opts[2048] = "-cl-std=CL3.0 ";
    for (int i = 13; i < argc; i++) { strcat(opts, argv[i]); strcat(opts, " "); }
    int OH = (IH + 2 * P - KH) / S + 1, OW = (IW + 2 * P - KW) / S + 1, OCp = (OC + 7) / 8 * 8, KK = KH * KW * IC;
    int IHp = IH + 2 * P, IWp = IW + 2 * P, TP = 4;
    if (getenv("CB_TP")) TP = atoi(getenv("CB_TP"));
    FILE *f = fopen(file, "rb");
    fseek(f, 0, SEEK_END); long sl = ftell(f); fseek(f, 0, SEEK_SET);
    char *src = calloc(1, sl + 1);
    if (fread(src, 1, sl, f) != (size_t)sl) return 1;
    fclose(f);
    cl_platform_id pl; cl_device_id d; cl_int e;
    CK(clGetPlatformIDs(1, &pl, NULL));
    CK(clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &d, NULL));
    cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, &e);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(c, d, qp, &e);
    cl_program pr = clCreateProgramWithSource(c, 1, (const char **)&src, NULL, &e);
    if (clBuildProgram(pr, 1, &d, opts, NULL, NULL)) {
        static char log[65536];
        clGetProgramBuildInfo(pr, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        printf("BUILD FAIL\n%s\n", log); return 1;
    }
    cl_kernel k = clCreateKernel(pr, kname, &e); CK(e);
    size_t nx = (size_t)IHp * IWp * IC;
    uint16_t *x = calloc(nx, 2), *w = malloc((size_t)OC * KK * 2), *wt = calloc((size_t)KK * OCp, 2), *y = calloc((size_t)OCp * OH * OW, 2);
    srand(1);
    for (int h = 0; h < IH; h++) for (int ww = 0; ww < IW; ww++) for (int ic = 0; ic < IC; ic++)
        x[((size_t)(h + P) * IWp + ww + P) * IC + ic] = f2h(rand() / (float)RAND_MAX - 0.5f);
    for (size_t i = 0; i < (size_t)OC * KK; i++) w[i] = f2h(rand() / (float)RAND_MAX - 0.5f);   /* w[oc][kh][kw][ic] */
    for (int oc = 0; oc < OC; oc++) for (int kk = 0; kk < KK; kk++) wt[(size_t)kk * OCp + oc] = w[(size_t)oc * KK + kk];
    float *bias = calloc(OCp + 8, 4);
    cl_mem mx = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nx * 2 + 64, NULL, &e);
    mx = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nx * 2, x, &e); CK(e);
    cl_image_format fm = {CL_RGBA, CL_FLOAT};
    cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, (size_t)OCp / 8, (size_t)KK, 0, 0, 0, 0, 0, 0, {NULL}};
    cl_mem img = clCreateImage(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, wt, &e); CK(e);
    cl_mem mb = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (OCp + 8) * 4, bias, &e);
    cl_mem my = clCreateBuffer(c, CL_MEM_READ_WRITE, (size_t)OCp * OH * OW * 2 + 64, NULL, &e);
    int a = 0, one = 1;
    CK(clSetKernelArg(k, a++, sizeof mx, &mx));
    CK(clSetKernelArg(k, a++, sizeof img, &img));
    CK(clSetKernelArg(k, a++, sizeof mb, &mb));
    CK(clSetKernelArg(k, a++, sizeof my, &my));
    int v[14] = {IC, IH, IW, OC, OH, OW, KH, KW, S, S, P, P, one, one};
    for (int i = 0; i < 14; i++) CK(clSetKernelArg(k, a++, 4, &v[i]));
    size_t g[2] = {(size_t)OCp / 8, (size_t)(OH * OW + TP - 1) / TP}, l[2] = {LX, LY};
    if (g[0] < l[0]) { l[0] = g[0]; l[1] = 128 / l[0]; }
    g[0] = (g[0] + l[0] - 1) / l[0] * l[0];
    g[1] = (g[1] + l[1] - 1) / l[1] * l[1];
    double t[15];
    for (int it = -3; it < 15; it++) {
        cl_event ev;
        CK(clEnqueueNDRangeKernel(q, k, 2, NULL, g, l, 0, NULL, &ev));
        CK(clWaitForEvents(1, &ev));
        cl_ulong s0, s1;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &s0, NULL);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &s1, NULL);
        if (it >= 0) t[it] = (s1 - s0) * 1e-6;
        clReleaseEvent(ev);
    }
    qsort(t, 15, sizeof(double), cmpd);
    CK(clEnqueueReadBuffer(q, my, CL_TRUE, 0, (size_t)OC * OH * OW * 2, y, 0, NULL, NULL));
    int bad = 0; double maxe = 0;
    for (int oc = 0; oc < OC; oc += 3) for (int p = 0; p < OH * OW; p += 97) {
        int oh = p / OW, ow = p % OW; double s = 0;
        for (int kh = 0; kh < KH; kh++) for (int kw = 0; kw < KW; kw++) for (int ic = 0; ic < IC; ic++)
            s += (double)h2f(x[((size_t)(oh * S + kh) * IWp + ow * S + kw) * IC + ic]) * h2f(w[(size_t)oc * KK + (kh * KW + kw) * IC + ic]);
        double er = fabs(h2f(y[(size_t)oc * OH * OW + p]) - s);
        maxe = er > maxe ? er : maxe;
        if (er > 2e-3 * sqrt(KK) + 1e-3 * fabs(s)) bad++;
    }
    size_t pw = 0; cl_ulong pm = 0;
    clGetKernelWorkGroupInfo(k, d, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, NULL);
    clGetKernelWorkGroupInfo(k, d, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof pw, &pw, NULL);
    double fl = 2.0 * OC * OH * OW * KK;
    printf("CB %s IC=%d %dx%d OC=%d k%dx%d s%d L=%zux%zu pwm=%zu priv=%llu ms=%.3f GFLOPS=%.1f maxerr=%.1e bad=%d\n", kname, IC, IH, IW, OC,
           KH, KW, S, l[0], l[1], pw, (unsigned long long)pm, t[7], fl / t[7] / 1e6, maxe, bad);
    return 0;
}
