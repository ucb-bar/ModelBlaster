/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: rvv_x60 (SpaceMiT K1) copy of kernels/rvv/rvv_upsample_nearest_s8_direct.c with a scale-2 path in
 *   front (k1_kernels round, 2026-12-01); FireSim / K3 builds keep the rvv original.
 *
 *   Why: the rvv kernel replicates every input pixel with its own vsetvli + vmv + vse8 (vl = scale), so a
 *   256 x 5 x 5 -> 10 x 10 upsample costs 0.17 ms on one X60 core (6.6 ns per output byte); yolov8_nano's two
 *   upsamples take 0.45 ms.
 *
 *   Scale 2: each input row is loaded once, zero-extended to 16 bits and multiplied by 257, which puts the byte
 *   in both halves of every 16-bit lane: reinterpreted as bytes, that is the row with each pixel doubled. It is
 *   stored to output rows 2*ih and 2*ih + 1. Byte copies only: identical output. Other scales: the rvv code. */

#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

static void mb_x60up_rvv_ref(const int8_t *input, int8_t *output, int N, int C, int IH, int IW, int scale);

void kernel_upsample_nearest_s8(const int8_t *input, int8_t *output,
                                int N, int C, int IH, int IW, int scale) {
    if (scale == 2 && N > 0 && C > 0 && IH > 0 && IW > 0) {
        const size_t rows = (size_t)N * C * IH, OW = (size_t)IW * 2;
        const uint8_t *src = (const uint8_t *)input;
        uint8_t *dst = (uint8_t *)output;
        for (size_t r = 0; r < rows; r++) {
            const uint8_t *s = src + r * (size_t)IW;
            uint8_t *d0 = dst + r * 2 * OW, *d1 = d0 + OW;
            size_t vl;
            for (size_t x = 0; x < (size_t)IW; x += vl) {
                vl = __riscv_vsetvl_e8m2((size_t)IW - x);
                vuint16m4_t w = __riscv_vmul_vx_u16m4(__riscv_vzext_vf2_u16m4(__riscv_vle8_v_u8m2(s + x, vl), vl), 257, vl);
                vuint8m4_t b = __riscv_vreinterpret_v_u16m4_u8m4(w);
                __riscv_vse8_v_u8m4(d0 + 2 * x, b, 2 * vl);
                __riscv_vse8_v_u8m4(d1 + 2 * x, b, 2 * vl);
            }
        }
        return;
    }
    mb_x60up_rvv_ref(input, output, N, C, IH, IW, scale);
}

/* ---- the rvv kernel's code (kernels/rvv/rvv_upsample_nearest_s8_direct.c), renamed ---- */
static void mb_x60up_rvv_ref(const int8_t *input, int8_t *output,
                                 int N, int C, int IH, int IW, int scale) {
    int OH = IH * scale, OW = IW * scale;
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            const int8_t *in_plane  = input  + (n*C + c)*IH*IW;
            int8_t       *out_plane = output + (n*C + c)*OH*OW;
            for (int ih = 0; ih < IH; ih++) {
                const int8_t *in_row = in_plane + ih * IW;
                /* First, build one output row by replicating each input pixel
                 * 'scale' times. We'll write this into the first of the
                 * 'scale' output rows, then memcpy the rest. */
                int8_t *out_row0 = out_plane + ih * scale * OW;

                /* Build the replicated row using RVV */
                int ow = 0;
                for (int iw = 0; iw < IW; iw++) {
                    int8_t val = in_row[iw];
                    int rem = scale;
                    size_t vl;
                    /* Fill 'scale' output positions with val */
                    for (int s = 0; s < rem; ) {
                        vl = __riscv_vsetvl_e8m8(rem - s);
                        vint8m8_t vval = __riscv_vmv_v_x_i8m8(val, vl);
                        __riscv_vse8_v_i8m8(out_row0 + ow + s, vval, vl);
                        s += vl;
                    }
                    ow += scale;
                }

                /* Now copy out_row0 to the remaining (scale-1) output rows */
                for (int sr = 1; sr < scale; sr++) {
                    int8_t *out_rowN = out_row0 + sr * OW;
                    /* Copy OW bytes using RVV */
                    int rem = OW;
                    int off = 0;
                    size_t vl;
                    while (rem > 0) {
                        vl = __riscv_vsetvl_e8m8(rem);
                        vint8m8_t v = __riscv_vle8_v_i8m8(out_row0 + off, vl);
                        __riscv_vse8_v_i8m8(out_rowN + off, v, vl);
                        off += vl;
                        rem -= vl;
                    }
                }
            }
        }
    }
}