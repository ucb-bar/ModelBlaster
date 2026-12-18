/* source: curated */
/* algorithm: direct */
/* accuracy_class: bit_exact */
/* origin: rvv_x60 (SpaceMiT K1) copy of kernels/rvv/rvv_silu_s8_direct.c, found first by the rvv_x60
 *   alias-major probe, so FireSim / K3 builds keep the rvv original (k1_kernels round, 2026-12-01).
 *
 *   Why: the rvv kernel memoises ONE 256-entry table per thread, keyed by (scale_in, scale_out, min, max).
 *   Every silu in a model has its own scales, so a whole-model run rebuilds the table on every call:
 *   256 expf + divisions, about 30 us per call on the X60, against 0.6 ns per element for the lookup
 *   itself. yolov8_nano at 160 x 160 has 57 silu calls: 2.18 ms of its 4.9 ms of non-conv time at one
 *   core (k1a27 profile), and the cost does not shrink with the scheduled width.
 *
 *   Here the memo holds up to MB_X60_SILU_SLOTS tables per thread in an open-addressed table keyed by the
 *   same four values, so in steady state no call rebuilds. Each table is built by the same expression as
 *   the rvv kernel (same expf / roundf / clamp, element by element), and the lookup is the same
 *   register-resident vrgather (vluxei8 fallback for VLEN < 256): the output is byte-identical.
 *   Thread-local, as the rvv kernel's hosted build: pool and walker threads never share a table. */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

#ifndef MB_X60_SILU_SLOTS
#define MB_X60_SILU_SLOTS 128   /* power of two; > the silu count of any K1 network (yolov8: 57) */
#endif

struct mb_x60_silu_slot {
    int8_t lut[256];
    float  si, so;
    int    lo, hi, valid;
};

static inline uint32_t mb_x60_silu_hash(float si, float so, int lo, int hi)
{
    union { float f; uint32_t u; } a = { si }, b = { so };
    uint32_t h = a.u * 0x9E3779B1u ^ (b.u + 0x7F4A7C15u) * 0x85EBCA77u ^ (uint32_t)lo * 0xC2B2AE3Du ^ (uint32_t)hi;
    h ^= h >> 15;
    return h;
}

static const int8_t *mb_x60_silu_table(float scale_in, float scale_out, int activation_min, int activation_max)
{
    static _Thread_local struct mb_x60_silu_slot slots[MB_X60_SILU_SLOTS];
    uint32_t h = mb_x60_silu_hash(scale_in, scale_out, activation_min, activation_max) & (MB_X60_SILU_SLOTS - 1);
    struct mb_x60_silu_slot *s = 0;
    for (int probe = 0; probe < 8; probe++) {
        struct mb_x60_silu_slot *c = &slots[(h + (uint32_t)probe) & (MB_X60_SILU_SLOTS - 1)];
        if (c->valid && c->si == scale_in && c->so == scale_out && c->lo == activation_min && c->hi == activation_max)
            return c->lut;
        if (!c->valid) { s = c; break; }
    }
    if (!s) s = &slots[h];   /* probe window full: overwrite the home slot */
    int8_t *lut = s->lut;
    for (int v = 0; v < 256; v++) {
        int8_t iv = (int8_t)(uint8_t)v;
        float f = (float)iv * scale_in;
        float y = f / (1.0f + expf(-f));
        int32_t q = (int32_t)roundf(y / scale_out);
        if (q < activation_min) q = activation_min;
        if (q > activation_max) q = activation_max;
        lut[v] = (int8_t)q;
    }
    s->si = scale_in; s->so = scale_out; s->lo = activation_min; s->hi = activation_max; s->valid = 1;
    return lut;
}

void kernel_silu_s8(const int8_t *input, int8_t *output, int n,
                    float scale_in, float scale_out,
                    int activation_min, int activation_max) {
    const int8_t *lut = mb_x60_silu_table(scale_in, scale_out, activation_min, activation_max);
    size_t vlmax = __riscv_vsetvlmax_e8m8();
    int i = 0;
    size_t vl;
    if (vlmax >= 256) {
        size_t tvl = __riscv_vsetvl_e8m8(256);
        vuint8m8_t vlut = __riscv_vle8_v_u8m8((const uint8_t *)lut, tvl);
        for (; i < n; i += (int)vl) {
            vl = __riscv_vsetvl_e8m8((size_t)(n - i));
            vuint8m8_t vidx = __riscv_vle8_v_u8m8((const uint8_t *)(input + i), vl);
            __riscv_vse8_v_u8m8((uint8_t *)(output + i), __riscv_vrgather_vv_u8m8(vlut, vidx, vl), vl);
        }
    } else {
        for (; i < n; i += (int)vl) {
            vl = __riscv_vsetvl_e8m8((size_t)(n - i));
            vuint8m8_t vidx = __riscv_vle8_v_u8m8((const uint8_t *)(input + i), vl);
            __riscv_vse8_v_u8m8((uint8_t *)(output + i), __riscv_vluxei8_v_u8m8((const uint8_t *)lut, vidx, vl), vl);
        }
    }
}
