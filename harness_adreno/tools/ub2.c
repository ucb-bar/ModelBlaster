/* ub2: Adreno microbenchmark runner (ceilings for the aocl kernels: ALU rates, load paths, register footprint).
 *   ub2 FILE.cl KERNEL GX GY LX LY OPS [build options...]
 * Kernel signature: (__global float *in, __global float *out, __read_only image2d_t big, __read_only image2d_t small,
 *                    int n, int mask)
 *   in   : 64 MB float buffer (values 1e-3 * (i % 977)); out: 64 MB float buffer
 *   big  : RGBA float image 2048 x 2048 (64 MB); small: RGBA float image 64 x 64 (64 KB)
 *   n    : env UB_N (default 256), mask: env UB_MASK (default 0xffff)
 * OPS = operations per work-item per unit of n; rate = OPS * n * GX * GY / time. Prints the median of 15 event times,
 * the kernel's work-group info (CL_KERNEL_WORK_GROUP_SIZE drops with the register footprint on Adreno), private memory,
 * the max sub-group size for the ND-range, and the GPU clock read after the run. UB_BIN=path writes the program binary. */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
#define CK(e) do { cl_int _e = (e); if (_e) { fprintf(stderr, "line %d: err %d\n", __LINE__, _e); exit(1); } } while (0)

int main(int argc, char **argv)
{
    if (argc < 8) { fprintf(stderr, "usage: ub2 FILE.cl KERNEL GX GY LX LY OPS [opts]\n"); return 2; }
    const char *file = argv[1], *kname = argv[2];
    size_t g[2] = {(size_t)atol(argv[3]), (size_t)atol(argv[4])}, l[2] = {(size_t)atol(argv[5]), (size_t)atol(argv[6])};
    double ops = atof(argv[7]);
    char opts[4096] = "-cl-std=CL3.0 ";
    for (int i = 8; i < argc; i++) { strcat(opts, argv[i]); strcat(opts, " "); }
    int n = getenv("UB_N") ? atoi(getenv("UB_N")) : 256, mask = getenv("UB_MASK") ? (int)strtol(getenv("UB_MASK"), 0, 0) : 0xffff;
    FILE *f = fopen(file, "rb");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    long sl = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *src = calloc(1, sl + 1);
    if (fread(src, 1, sl, f) != (size_t)sl) return 1;
    fclose(f);
    cl_platform_id p;
    cl_device_id d;
    CK(clGetPlatformIDs(1, &p, NULL));
    CK(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, NULL));
    cl_int e;
    cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, &e);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(c, d, qp, &e);
    cl_program pr = clCreateProgramWithSource(c, 1, (const char **)&src, NULL, &e);
    if (clBuildProgram(pr, 1, &d, opts, NULL, NULL)) {
        static char log[65536];
        clGetProgramBuildInfo(pr, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        printf("UB %s BUILD FAIL\n%s\n", kname, log);
        return 1;
    }
    if (getenv("UB_BIN")) {
        size_t bs = 0;
        clGetProgramInfo(pr, CL_PROGRAM_BINARY_SIZES, sizeof bs, &bs, NULL);
        unsigned char *bin = malloc(bs), *bp = bin;
        clGetProgramInfo(pr, CL_PROGRAM_BINARIES, sizeof bp, &bp, NULL);
        FILE *o = fopen(getenv("UB_BIN"), "wb");
        fwrite(bin, 1, bs, o);
        fclose(o);
    }
    cl_kernel k = clCreateKernel(pr, kname, &e);
    CK(e);
    if (getenv("UB_INFO")) {                /* register footprint / wave size of any kernel, no launch */
        size_t wg = 0, pw = 0;
        cl_ulong pmm = 0;
        clGetKernelWorkGroupInfo(k, d, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
        clGetKernelWorkGroupInfo(k, d, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pmm, &pmm, NULL);
        clGetKernelWorkGroupInfo(k, d, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof pw, &pw, NULL);
        printf("UBINFO %s wgmax=%zu pwm=%zu priv=%llu opts=%s\n", kname, wg, pw, (unsigned long long)pmm, opts);
        return 0;
    }
    size_t NB = 64 << 20;
    float *h = malloc(NB);
    for (size_t i = 0; i < NB / 4; i++) h[i] = 1e-3f * (float)(i % 977);
    cl_mem in = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, NB, h, &e);
    CK(e);
    cl_mem out = clCreateBuffer(c, CL_MEM_READ_WRITE, NB, NULL, &e);
    CK(e);
    cl_image_format fm = {CL_RGBA, CL_FLOAT};
    cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, 2048, 2048, 0, 0, 0, 0, 0, 0, {NULL}};
    cl_mem big = clCreateImage(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, h, &e);
    CK(e);
    cl_image_desc ds2 = {CL_MEM_OBJECT_IMAGE2D, 64, 64, 0, 0, 0, 0, 0, 0, {NULL}};
    cl_mem sm = clCreateImage(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds2, h, &e);
    CK(e);
    CK(clSetKernelArg(k, 0, sizeof in, &in));
    CK(clSetKernelArg(k, 1, sizeof out, &out));
    CK(clSetKernelArg(k, 2, sizeof big, &big));
    CK(clSetKernelArg(k, 3, sizeof sm, &sm));
    CK(clSetKernelArg(k, 4, 4, &n));
    CK(clSetKernelArg(k, 5, 4, &mask));
    double t[15];
    for (int it = -3; it < 15; it++) {
        cl_event ev;
        CK(clEnqueueNDRangeKernel(q, k, 2, NULL, g, l[0] ? l : NULL, 0, NULL, &ev));
        CK(clWaitForEvents(1, &ev));
        cl_ulong s0, s1;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &s0, NULL);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &s1, NULL);
        if (it >= 0) t[it] = (s1 - s0) * 1e-6;
        clReleaseEvent(ev);
    }
    qsort(t, 15, sizeof(double), cmpd);
    size_t wgs = 0, sgmax = 0, pwm = 0;
    cl_ulong pm = 0, lm = 0;
    clGetKernelWorkGroupInfo(k, d, CL_KERNEL_WORK_GROUP_SIZE, sizeof wgs, &wgs, NULL);
    clGetKernelWorkGroupInfo(k, d, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, NULL);
    clGetKernelWorkGroupInfo(k, d, CL_KERNEL_LOCAL_MEM_SIZE, sizeof lm, &lm, NULL);
    clGetKernelWorkGroupInfo(k, d, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof pwm, &pwm, NULL);
    if (l[0]) clGetKernelSubGroupInfo(k, d, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE, sizeof l, l, sizeof sgmax, &sgmax, NULL);
    unsigned long clk = 0;
    FILE *cf = fopen("/sys/class/kgsl/kgsl-3d0/gpuclk", "r");
    if (cf) { if (fscanf(cf, "%lu", &clk) != 1) clk = 0; fclose(cf); }
    double rate = ops * n * (double)g[0] * g[1] / (t[7] * 1e-3) / 1e9;
    printf("UB %-14s g=%zux%zu l=%zux%zu n=%d ms=%.4f min=%.4f rate=%.2f G/s wgmax=%zu pwm=%zu priv=%llu lmem=%llu sg=%zu clk=%lu\n",
           kname, g[0], g[1], l[0], l[1], n, t[7], t[0], rate, wgs, pwm, (unsigned long long)pm, (unsigned long long)lm, sgmax,
           clk / 1000000);
    return 0;
}
