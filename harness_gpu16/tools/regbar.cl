/* regbar.cl: co-residency threshold. R live float4 accumulators + a device spin barrier per round (bounded); out[1] counts
 * timeouts, out[2] max spins. */
#ifndef R
#define R 8
#endif
__kernel void k_reg(__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
{
    volatile __global atomic_int *cnt = (volatile __global atomic_int *)out;
    int nwg = get_num_groups(0), lid = get_local_id(0);
    float4 a[R];
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < R; i++) a[i] = vload4(lid * R + i, in);
    float4 v = vload4(lid, in + 4096);
    for (int r = 1; r <= n; r++) {
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < R; i++) a[i] = mad(a[i], v, a[(i + 1) % R]);
        barrier(CLK_GLOBAL_MEM_FENCE);
        if (lid == 0) {
            atomic_fetch_add_explicit(cnt, 1, memory_order_acq_rel, memory_scope_device);
            int s = 0;
            while (atomic_load_explicit(cnt, memory_order_acquire, memory_scope_device) < r * nwg)
                if (++s > 65536) { atomic_fetch_add_explicit(cnt + 1, 1, memory_order_relaxed, memory_scope_device); break; }
            atomic_fetch_max_explicit(cnt + 2, s, memory_order_relaxed, memory_scope_device);
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
        v = v * 0.999f + a[r % R] * 1e-6f;
    }
    float4 s = 0;
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < R; i++) s += a[i];
    out[1024 + get_global_id(0)] = s.x + s.y + s.z + s.w;
}
