/* dqtest: the lins8 dequantisation epilogue on the device vs the K3 reference formula (exact check).
 *   dqtest VARIANT [N] [opts]: VARIANT selects dq_<VARIANT> in tools/dq.cl; N random (acc, rs, ws, bias) cases.
 * Reference (kern_ref.c kernel_linear_dq_s8): y = (float)((double)acc * ((double)rs * ws)) + bias, stored float and half.
 * Also checks the device fma, float(int) and float->half conversions in isolation. */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define CK(e) do { cl_int _e = (e); if (_e) { fprintf(stderr, "line %d: err %d\n", __LINE__, _e); exit(1); } } while (0)
static uint32_t rs_ = 12345;
static uint32_t rnd(void) { rs_ ^= rs_ << 13; rs_ ^= rs_ >> 17; rs_ ^= rs_ << 5; return rs_; }
static float urand(float lo, float hi) { return lo + (hi - lo) * (rnd() >> 8) * (1.0f / 16777216.0f); }
int main(int argc, char **argv)
{
    const char *var = argc > 1 ? argv[1] : "cur";
    int N = argc > 2 ? atoi(argv[2]) : (1 << 22);
    char opts[1024] = "-cl-std=CL3.0 ";
    for (int i = 3; i < argc; i++) { strcat(opts, argv[i]); strcat(opts, " "); }
    FILE *f = fopen("tools/dq.cl", "rb");
    fseek(f, 0, SEEK_END); long sl = ftell(f); fseek(f, 0, SEEK_SET);
    char *src = calloc(1, sl + 1);
    if (fread(src, 1, sl, f) != (size_t)sl) return 1;
    fclose(f);
    cl_platform_id p; cl_device_id d; cl_int e;
    CK(clGetPlatformIDs(1, &p, NULL));
    CK(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, NULL));
    cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, &e);
    cl_command_queue q = clCreateCommandQueueWithProperties(c, d, NULL, &e);
    cl_program pr = clCreateProgramWithSource(c, 1, (const char **)&src, NULL, &e);
    if (clBuildProgram(pr, 1, &d, opts, NULL, NULL)) {
        static char log[65536];
        clGetProgramBuildInfo(pr, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        printf("BUILD FAIL\n%s\n", log); return 1;
    }
    char kn[64]; snprintf(kn, sizeof kn, "dq_%s", var);
    cl_kernel k = clCreateKernel(pr, kn, &e); CK(e);
    int *acc = malloc(N * 4); float *rsv = malloc(N * 4), *wsv = malloc(N * 4), *bias = malloc(N * 4), *yf = malloc(N * 4);
    uint16_t *yh = malloc(N * 2);
    for (int i = 0; i < N; i++) {
        int mag = 1 + rnd() % 27;                       /* |acc| up to 2^27 */
        acc[i] = (int)(rnd() & ((1u << mag) - 1)) * ((rnd() & 1) ? 1 : -1);
        rsv[i] = urand(1e-4f, 4e-2f);
        wsv[i] = urand(1e-5f, 4e-3f);
        bias[i] = (i & 3) ? urand(-0.5f, 0.5f) : 0.0f;
    }
    cl_mem ma = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, N * 4, acc, &e);
    cl_mem mr = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, N * 4, rsv, &e);
    cl_mem mw = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, N * 4, wsv, &e);
    cl_mem mb = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, N * 4, bias, &e);
    cl_mem mf = clCreateBuffer(c, CL_MEM_WRITE_ONLY, N * 4, NULL, &e);
    cl_mem mh = clCreateBuffer(c, CL_MEM_WRITE_ONLY, N * 2, NULL, &e);
    cl_mem args[6] = {ma, mr, mw, mb, mf, mh};
    for (int i = 0; i < 6; i++) CK(clSetKernelArg(k, i, sizeof(cl_mem), &args[i]));
    size_t g = N;
    CK(clEnqueueNDRangeKernel(q, k, 1, NULL, &g, NULL, 0, NULL, NULL));
    CK(clEnqueueReadBuffer(q, mf, CL_TRUE, 0, N * 4, yf, 0, NULL, NULL));
    CK(clEnqueueReadBuffer(q, mh, CL_TRUE, 0, N * 2, yh, 0, NULL, NULL));
    long badf = 0, badh = 0, badh_given_f = 0;
    for (int i = 0; i < N; i++) {
        double s = (double)rsv[i] * (double)wsv[i];
        float y = (float)((double)acc[i] * s);
        y = y + bias[i];
        _Float16 h = (_Float16)y;
        if (!strcmp(var, "fma")) {
            volatile float a = rsv[i], b = wsv[i] * 1e3f, pp = a * b;
            y = (float)((double)a * (double)b - (double)pp);
            h = (_Float16)(bias[i] * 3.0f);
        } uint16_t hb; memcpy(&hb, &h, 2);
        _Float16 hd = (_Float16)yf[i]; uint16_t hdb; memcpy(&hdb, &hd, 2);
        if (memcmp(&y, &yf[i], 4)) { if (badf < 4) printf("  f mismatch acc=%d rs=%a ws=%a b=%a ref=%a dev=%a\n", acc[i], rsv[i], wsv[i], bias[i], y, yf[i]); badf++; }
        if (hb != yh[i]) { badh++; if (hdb == hb) badh_given_f++; }
    }
    printf("DQ %s N=%d float_mismatch=%ld half_mismatch=%ld (half mismatches whose float matched the ref after CPU rounding: %ld)\n",
           var, N, badf, badh, badh_given_f);
    return 0;
}
