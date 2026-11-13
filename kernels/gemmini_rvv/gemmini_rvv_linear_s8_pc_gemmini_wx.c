/* source: curated */
/* algorithm: gemmini_wx */
/* accuracy_class: bit_exact */
/* origin: racing-opt (2026-11-12). Per-channel int8 linear (GEMV, M = 1) on Gemmini
 * as the TRANSPOSED product y^T = W x: the weight matrix [N][K] is the streamed A
 * operand in its natural layout (I = N rows, no transposer), the input vector is
 * the stationary B operand (K x 1). The inherited gemmini_tiled_matmul kernel runs
 * x W^T with I = M = 1 (one useful row of 16) and transpose_B through the
 * transposer. Raw int32 drain (full_C), bias + per-channel requant on RVV
 * (vsmul.vv RNU, vnclip.wv RNU), bit-exact. M != 1 or nonzero offsets: scalar. */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
#include <gemmini.h>
#if defined(__riscv_v_intrinsic) && __riscv_v_intrinsic < 12000
#define __riscv_vsmul_vv_i32m8(a, b, rm, vl) __riscv_vsmul_vv_i32m8(a, b, vl)
#define __riscv_vnclip_wv_i16m4(a, b, rm, vl) __riscv_vnclip_wv_i16m4(a, b, vl)
#ifndef __RISCV_VXRM_RNU
#define __RISCV_VXRM_RNU 0
#endif
#endif

static int32_t mb_lwx_acc[16384] __attribute__((aligned(64)));
static uint16_t mb_lwx_sh16[16384];

void kernel_linear_s8_pc(const int8_t *input, const int8_t *weight,
                         const int32_t *bias, int8_t *output,
                         int M, int K, int N,
                         int input_offset, int filter_offset, int output_offset,
                         const int32_t *output_multiplier,
                         const int32_t *output_shift,
                         int activation_min, int activation_max)
{
    int ok = M == 1 && input_offset == 0 && filter_offset == 0 && N <= 16384 && K > 0;
    for (int n = 0; ok && n < N; n++) {
        if (output_shift[n] < 0 || output_shift[n] > 31) ok = 0;
        else mb_lwx_sh16[n] = (uint16_t)output_shift[n];
    }
    if (!ok) {
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                int32_t acc = bias ? bias[n] : 0;
                for (int k = 0; k < K; k++)
                    acc += ((int32_t)input[(size_t)m * K + k] + input_offset)
                         * ((int32_t)weight[(size_t)n * K + k] + filter_offset);
                int64_t p = ((int64_t)acc * output_multiplier[n] + (1LL << 30)) >> 31;
                int32_t v = (int32_t)p; const int sh = output_shift[n];
                if (sh > 0) v = (int32_t)(((int64_t)v + ((int64_t)1 << (sh - 1))) >> sh);
                else if (sh < 0) v <<= -sh;
                v += output_offset;
                if (v < activation_min) v = activation_min;
                if (v > activation_max) v = activation_max;
                output[(size_t)m * N + n] = (int8_t)v;
            }
        return;
    }
#ifndef MB_UNIT_USERMODE
    asm volatile("csrs mstatus, %0" : : "r"(0x18000) : "memory");
#endif
    gemmini_flush(0);
    asm volatile("fence" ::: "memory");
    /* C[N][1] = W[N][K] @ x[K][1]; B row stride 1 element */
    tiled_matmul_auto((size_t)N, 1, (size_t)K, weight, input, NULL, (void *)mb_lwx_acc,
        (size_t)K, 1, 1, 1,
        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, (scale_acc_t)1,
        NO_ACTIVATION, ACC_SCALE_IDENTITY, (acc_scale_t)0,
        false, false, false, true, false, 0, WS);
    gemmini_fence();
    __asm__ volatile("csrwi vxrm, 0" ::: "memory");
    const int32_t *src = mb_lwx_acc, *m = output_multiplier, *b = bias;
    const uint16_t *sh = mb_lwx_sh16; int8_t *dst = output;
    for (size_t n = (size_t)N; n > 0; ) {
        size_t vl = __riscv_vsetvl_e32m8(n);
        vint32m8_t a = __riscv_vle32_v_i32m8(src, vl);
        if (b) { a = __riscv_vadd_vv_i32m8(a, __riscv_vle32_v_i32m8(b, vl), vl); b += vl; }
        a = __riscv_vsmul_vv_i32m8(a, __riscv_vle32_v_i32m8(m, vl), __RISCV_VXRM_RNU, vl);
        vint16m4_t h = __riscv_vnclip_wv_i16m4(a, __riscv_vle16_v_u16m4(sh, vl), __RISCV_VXRM_RNU, vl);
        if (output_offset) h = __riscv_vadd_vx_i16m4(h, (int16_t)output_offset, vl);
        h = __riscv_vmax_vx_i16m4(h, (int16_t)activation_min, vl);
        h = __riscv_vmin_vx_i16m4(h, (int16_t)activation_max, vl);
        __riscv_vse8_v_i8m2(dst, __riscv_vncvt_x_x_w_i8m2(h, vl), vl);
        src += vl; m += vl; sh += vl; dst += vl; n -= vl;
    }
}
