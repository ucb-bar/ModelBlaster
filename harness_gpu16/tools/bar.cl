/* bar.cl: cost of a spin barrier between the work-groups of one launch (device-scope atomics), n rounds */
__kernel void k_bar(__global float *in, __global float *out, __read_only image2d_t img, __constant float4 *cst, int n)
{
    volatile __global atomic_int *cnt = (volatile __global atomic_int *)out;
    int nwg = get_num_groups(0), lid = get_local_id(0);
    float acc = 0;
    for (int r = 1; r <= n; r++) {
        barrier(CLK_GLOBAL_MEM_FENCE);
        if (lid == 0) {
            atomic_fetch_add_explicit(cnt, 1, memory_order_acq_rel, memory_scope_device);
            while (atomic_load_explicit(cnt, memory_order_acquire, memory_scope_device) < r * nwg) ;
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
        acc += in[(r * 64 + lid) & 4095];
    }
    out[1024 + get_global_id(0)] = acc;
}
