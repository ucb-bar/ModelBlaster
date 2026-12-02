/* lb.cl: lbench kernels. k_empty (launch cost); k_path: per loop step one 16-B load from path PATH + R float4 FMA chains.
 * PATH 0 none (ALU only, v = acc0), 1 local uniform float4, 2 local per-fibre float4, 3 __constant uniform float4,
 * 4 global uniform float4, 5 texel per fibre (RGBA_U32, 16 B), 6 local uniform as half8 -> 2 x float4 (+8 converts),
 * 7 global per-fibre float4 (L1), 8 texel uniform */
#ifndef PATH
#define PATH 0
#endif
#ifndef R
#define R 4
#endif
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void k_empty(__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
{ if (n < 0) out[get_global_id(0)] = in[0]; }
__kernel void k_path(__global float *in, __global float *out, __read_only image2d_t img,
                     __constant float4 *cst __attribute__((max_constant_size(16384))), int n)
{
    __local float4 sh[1024];
    int lid = get_local_id(0), ls = get_local_size(0);
    __global float4 *in4 = (__global float4 *)in;
    for (int i = lid; i < 1024; i += ls) sh[i] = in4[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    float4 a0 = (float4)(lid * 1e-3f), a1 = a0 + 1.f, a2 = a0 + 2.f, a3 = a0 + 3.f, a4 = a0 + 4.f, a5 = a0 + 5.f, a6 = a0 + 6.f, a7 = a0 + 7.f;
    float4 w = (float4)(0.999f, 1.001f, 0.998f, 1.002f);
    for (int i = 0; i < n; i++) {
#if PATH == 0
        float4 v = w;
#elif PATH == 1
        float4 v = sh[i & 1023];
#elif PATH == 2
        float4 v = sh[(lid + i) & 1023];
#elif PATH == 3
        float4 v = cst[i & 1023];
#elif PATH == 4
        float4 v = in4[i & 4095];
#elif PATH == 5
        float4 v = as_float4(read_imageui(img, (int2)(lid & 1023, i & 2047)));
#elif PATH == 6
        half8 hv = as_half8(sh[i & 1023]); float8 f = convert_float8(hv); float4 v = f.lo + f.hi;
#elif PATH == 7
        float4 v = in4[(get_global_id(0) * 4 + i) & 0x3ffff];
#elif PATH == 8
        float4 v = as_float4(read_imageui(img, (int2)(i & 1023, 0)));
#endif
        a0 = mad(v, w, a0); a1 = mad(v, w, a1); a2 = mad(v, w, a2); a3 = mad(v, w, a3);
#if R == 8
        a4 = mad(v, w, a4); a5 = mad(v, w, a5); a6 = mad(v, w, a6); a7 = mad(v, w, a7);
#endif
#if PATH == 0
        w = a0 * 1e-30f + w;
#endif
    }
    float4 s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    out[get_global_id(0)] = s.x + s.y + s.z + s.w;
}
