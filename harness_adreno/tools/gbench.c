/* gbench: GEMM kernel microbenchmark on the Adreno (the iteration loop for aocl's GEMM / conv kernels).
 *   gbench FILE.cl KERNEL MODE M N K TM TN LX LY [DEFINES...]
 * C[M,N] = A[M,K] * W[N,K]^T, A / W / C half (fp32 accumulation inside the kernel), checked against a CPU fp64 GEMM.
 * MODE: bkn  = W packed as a buffer Bp[K][Np] (Np = N up to TN)          kernel(A, Bp, C, bias, M, K, N, lda, ldb, ldc)
 *       ikn  = W as an RGBA half image, texel (n/4, k) = Bp[k][n..n+3]   kernel(A, img, C, bias, M, K, N, lda, ldc)
 *       ink  = W as an RGBA half image, texel (k/4, n) = W[n][k..k+3]    kernel(A, img, C, bias, M, K, N, lda, ldc)
 * gws = (ceil(N / TN), ceil(M / TM)) rounded up to (LX, LY); prints the median event time of 20 runs and GFLOP/s. */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static float h2f(uint16_t h)
{
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { float v = ldexpf((float)m, -24); return s ? -v : v; }
    if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r;
    memcpy(&r, &f, 4);
    return r;
}
static uint16_t f2h(float x) { _Float16 h = (_Float16)x; uint16_t r; memcpy(&r, &h, 2); return r; }
#define CK(e) do { cl_int _e = (e); if (_e) { fprintf(stderr, "line %d: err %d\n", __LINE__, _e); exit(1); } } while (0)

int main(int argc, char **argv)
{
    if (argc < 11) { fprintf(stderr, "usage: gbench FILE.cl KERNEL MODE M N K TM TN LX LY [DEFINES]\n"); return 2; }
    const char *file = argv[1], *kname = argv[2], *mode = argv[3];
    int M = atoi(argv[4]), N = atoi(argv[5]), K = atoi(argv[6]), TM = atoi(argv[7]), TN = atoi(argv[8]);
    size_t LX = atoi(argv[9]), LY = atoi(argv[10]);
    char opts[2048] = "-cl-std=CL3.0 ";
    for (int i = 11; i < argc; i++) { strcat(opts, argv[i]); strcat(opts, " "); }
    FILE *f = fopen(file, "rb");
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
        char log[16384];
        clGetProgramBuildInfo(pr, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        printf("BUILD FAIL\n%s\n", log);
        return 1;
    }
    cl_kernel k = clCreateKernel(pr, kname, &e);
    CK(e);
    int Np = (N + 7) / 8 * 8, Kp = (K + 3) / 4 * 4;
    uint16_t *A = malloc((size_t)M * K * 2), *W = malloc((size_t)N * K * 2), *C = calloc((size_t)M * Np, 2);
    srand(1);
    for (long i = 0; i < (long)M * K; i++) A[i] = f2h((rand() / (float)RAND_MAX - 0.5f));
    for (long i = 0; i < (long)N * K; i++) W[i] = f2h((rand() / (float)RAND_MAX - 0.5f));
    float *bias = calloc(Np + 64, 4);
    cl_mem mA = clCreateBuffer(c, CL_MEM_COPY_HOST_PTR, (size_t)M * K * 2 + 64, NULL, &e);
    mA = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)M * K * 2, A, &e);
    CK(e);
    cl_mem mC = clCreateBuffer(c, CL_MEM_READ_WRITE, (size_t)M * Np * 2 + 64, NULL, &e);
    cl_mem mb = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (Np + 64) * 4, bias, &e);
    cl_mem mB;
    int ai = 0;
    if (!strncmp(mode, "iknf", 4)) {
        float *Bp = calloc((size_t)K * Np, 4);
        for (int kk = 0; kk < K; kk++) for (int n = 0; n < N; n++) Bp[(size_t)kk * Np + n] = h2f(W[(size_t)n * K + kk]);
        cl_image_format fm = {CL_RGBA, CL_FLOAT};
        cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, (size_t)Np / 4, (size_t)K, 0, 0, 0, 0, 0, 0, {NULL}};
        mB = clCreateImage(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, Bp, &e);
        CK(e);
    } else if (!strncmp(mode, "ik8", 3)) {          /* 8 halves per RGBA float texel: texel (n/8, k) */
        uint16_t *Bp = calloc((size_t)K * Np, 2);
        for (int kk = 0; kk < K; kk++) for (int n = 0; n < N; n++) Bp[(size_t)kk * Np + n] = W[(size_t)n * K + kk];
        cl_image_format fm = {CL_RGBA, CL_FLOAT};
        cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, (size_t)Np / 8, (size_t)K, 0, 0, 0, 0, 0, 0, {NULL}};
        mB = clCreateImage(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, Bp, &e);
        CK(e);
    } else if (!strncmp(mode, "bkn", 3) || !strncmp(mode, "ikn", 3)) {
        uint16_t *Bp = calloc((size_t)K * Np, 2);
        for (int kk = 0; kk < K; kk++) for (int n = 0; n < N; n++) Bp[(size_t)kk * Np + n] = W[(size_t)n * K + kk];
        if (mode[0] == 'b') mB = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)K * Np * 2, Bp, &e);
        else {
            cl_image_format fm = {CL_RGBA, CL_HALF_FLOAT};
            cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, (size_t)Np / 4, (size_t)K, 0, 0, 0, 0, 0, 0, {NULL}};
            mB = clCreateImage(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, Bp, &e);
        }
        CK(e);
    } else {
        uint16_t *Bt = calloc((size_t)Np * Kp, 2);
        for (int n = 0; n < N; n++) for (int kk = 0; kk < K; kk++) Bt[(size_t)n * Kp + kk] = W[(size_t)n * K + kk];
        cl_image_format fm = {CL_RGBA, CL_HALF_FLOAT};
        cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, (size_t)Kp / 4, (size_t)Np, 0, 0, 0, 0, 0, 0, {NULL}};
        mB = clCreateImage(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, Bt, &e);
        CK(e);
    }
    if (strchr(mode, 'G')) {                /* A as an image2d of RGBA-float texels (8 halves), texel (k / 8, m) */
        cl_image_format fm = {CL_RGBA, CL_FLOAT};
        cl_image_desc ds = {CL_MEM_OBJECT_IMAGE2D, (size_t)K / 8, (size_t)M, 0, 0, 0, 0, 0, 0, {NULL}};
        cl_mem ia = clCreateImage(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fm, &ds, A, &e);
        CK(e);
        mA = ia;
    } else if (strchr(mode, 'F')) {                /* A as an image1d_buffer of RGBA-float texels (8 halves each) */
        cl_image_format fm = {CL_RGBA, CL_FLOAT};
        cl_image_desc ds = {CL_MEM_OBJECT_IMAGE1D_BUFFER, (size_t)M * K / 8, 0, 0, 0, 0, 0, 0, 0, {mA}};
        cl_mem ia = clCreateImage(c, CL_MEM_READ_ONLY, &fm, &ds, NULL, &e);
        CK(e);
        mA = ia;
    } else if (strchr(mode, 'A')) {
        cl_image_format fm = {CL_RGBA, CL_HALF_FLOAT};
        cl_image_desc ds = {CL_MEM_OBJECT_IMAGE1D_BUFFER, (size_t)M * K / 4, 0, 0, 0, 0, 0, 0, 0, {mA}};
        cl_mem ia = clCreateImage(c, CL_MEM_READ_ONLY, &fm, &ds, NULL, &e);
        CK(e);
        mA = ia;
    }
    void *sA = NULL, *sC = NULL;
    if (getenv("GB_SVM")) {                 /* A and C as coarse-grained SVM (what aocl uses for tensors) */
        sA = clSVMAlloc(c, CL_MEM_READ_WRITE, (size_t)M * K * 2 + 256, 128);
        sC = clSVMAlloc(c, CL_MEM_READ_WRITE, (size_t)M * Np * 2 + 256, 128);
        CK(clEnqueueSVMMemcpy(q, CL_TRUE, sA, A, (size_t)M * K * 2, 0, NULL, NULL));
        CK(clSetKernelArgSVMPointer(k, ai++, sA));
        CK(clSetKernelArg(k, ai++, sizeof mB, &mB));
        CK(clSetKernelArgSVMPointer(k, ai++, sC));
    } else {
    CK(clSetKernelArg(k, ai++, sizeof mA, &mA));
    CK(clSetKernelArg(k, ai++, sizeof mB, &mB));
    CK(clSetKernelArg(k, ai++, sizeof mC, &mC));
    }
    CK(clSetKernelArg(k, ai++, sizeof mb, &mb));
    CK(clSetKernelArg(k, ai++, 4, &M));
    CK(clSetKernelArg(k, ai++, 4, &K));
    CK(clSetKernelArg(k, ai++, 4, &N));
    CK(clSetKernelArg(k, ai++, 4, &K));
    if (mode[0] == 'b') CK(clSetKernelArg(k, ai++, 4, &Np));
    CK(clSetKernelArg(k, ai++, 4, &Np));
    size_t g[2] = {(size_t)(N + TN - 1) / TN, (size_t)(M + TM - 1) / TM}, l[2] = {LX, LY};
    g[0] = (g[0] + LX - 1) / LX * LX;
    g[1] = (g[1] + LY - 1) / LY * LY;
    double t[20];
    for (int it = -3; it < 20; it++) {
        cl_event ev;
        CK(clEnqueueNDRangeKernel(q, k, 2, NULL, g, l, 0, NULL, &ev));
        clWaitForEvents(1, &ev);
        cl_ulong s0, s1;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &s0, NULL);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &s1, NULL);
        if (it >= 0) t[it] = (s1 - s0) * 1e-6;
        clReleaseEvent(ev);
    }
    qsort(t, 20, sizeof(double), cmpd);
    if (sC) CK(clEnqueueSVMMemcpy(q, CL_TRUE, C, sC, (size_t)M * Np * 2, 0, NULL, NULL));
    else CK(clEnqueueReadBuffer(q, mC, CL_TRUE, 0, (size_t)M * Np * 2, C, 0, NULL, NULL));
    double maxe = 0, maxr = 0;
    int bad = 0;
    for (int m = 0; m < M; m += (M > 64 ? 7 : 1))
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int kk = 0; kk < K; kk++) s += (double)h2f(A[(size_t)m * K + kk]) * h2f(W[(size_t)n * K + kk]);
            double gv = h2f(C[(size_t)m * Np + n]);
            double er = fabs(gv - s);
            maxe = er > maxe ? er : maxe;
            maxr = fabs(s) > maxr ? fabs(s) : maxr;
            if (er > 2e-3 * sqrt(K) + 1e-3 * fabs(s)) bad++;
        }
    size_t wgs = 0; cl_ulong pm = 0;
    clGetKernelWorkGroupInfo(k, d, CL_KERNEL_WORK_GROUP_SIZE, sizeof wgs, &wgs, NULL);
    clGetKernelWorkGroupInfo(k, d, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, NULL);
    size_t pwm = 0, sgm = 0;
    clGetKernelWorkGroupInfo(k, d, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof pwm, &pwm, NULL);
    clGetKernelSubGroupInfo(k, d, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE, sizeof l, l, sizeof sgm, &sgm, NULL);
    printf("GB wgmax=%zu pwm=%zu sg=%zu priv=%llu ", wgs, pwm, sgm, (unsigned long long)pm);
    printf("GB %s %s M=%d N=%d K=%d TM=%d TN=%d L=%zux%zu ms=%.4f GFLOPS=%.1f maxerr=%.2e (ref max %.1f) bad=%d\n", kname, mode, M, N, K, TM,
           TN, LX, LY, t[10], 2.0 * M * N * K / t[10] / 1e6, maxe, maxr, bad);
    return 0;
}
