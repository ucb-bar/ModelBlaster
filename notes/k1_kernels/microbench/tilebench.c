/* tilebench.c (k1_kernels): the IME conv kernel's 16-pixel x 8-channel tile asm in isolation (L1-resident operands,
 * planar 3x3 offsets), ns per vmadot for: (cur) mb_ifp_tiles as shipped (offset table, vl4re8 + vl2re8, offsets loaded
 * right before use); (v1) 6 x vl1re8 per slab, offsets loaded one slab ahead; plus the batched epilogue alone
 * (ns per tile). Tiles per call 8, slabs 72 (3x3 x 64 ch) and 8 (1x1 x 64 ch). */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ime/ime_conv2d_s8_pc_ime_vmadot_flat16x8.c"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

/* v1: same tile, operands by 6 x vl1re8, the next slab's B offset loaded one slab ahead (t6) */
static __attribute__((noinline)) void tiles_v1(const int8_t *A, const int64_t *boff, const int8_t *bq, long pairs,
                                               const int32_t *bias, int32_t *acc, long ntiles)
{
    __asm__ volatile(
        "vsetvli t0, zero, e8, m1, ta, ma\n\t"
        "2:\n\t"
        "mv t3, %[a]\n\t mv t4, %[bo]\n\t mv t5, %[np]\n\t"
        "vl8re32.v v8, (%[b0])\n\t"
        "vl8re32.v v16, (%[b1])\n\t"
        "ld t1, 0(t4)\n\t ld t6, 8(t4)\n\t add t1, t1, %[bq]\n\t"
        "vl1re8.v v4, (t1)\n\t addi t2, t1, 32\n\t vl1re8.v v5, (t2)\n\t addi t2, t1, 64\n\t vl1re8.v v6, (t2)\n\t addi t2, t1, 96\n\t vl1re8.v v7, (t2)\n\t"
        "vl1re8.v v0, (t3)\n\t addi t2, t3, 32\n\t vl1re8.v v1, (t2)\n\t"
        "1:\n\t"
        "add t1, t6, %[bq]\n\t ld t6, 16(t4)\n\t"
        "vl1re8.v v24, (t1)\n\t addi t2, t1, 32\n\t vl1re8.v v25, (t2)\n\t addi t2, t1, 64\n\t vl1re8.v v26, (t2)\n\t addi t2, t1, 96\n\t vl1re8.v v27, (t2)\n\t"
        "addi t2, t3, 64\n\t vl1re8.v v2, (t2)\n\t addi t2, t3, 96\n\t vl1re8.v v3, (t2)\n\t"
        MB_IFP_VMA(8, 0, 4) MB_IFP_VMA(10, 0, 5) MB_IFP_VMA(12, 0, 6) MB_IFP_VMA(14, 0, 7)
        MB_IFP_VMA(16, 1, 4) MB_IFP_VMA(18, 1, 5) MB_IFP_VMA(20, 1, 6) MB_IFP_VMA(22, 1, 7)
        "add t1, t6, %[bq]\n\t ld t6, 24(t4)\n\t addi t3, t3, 128\n\t"
        "vl1re8.v v4, (t1)\n\t addi t2, t1, 32\n\t vl1re8.v v5, (t2)\n\t addi t2, t1, 64\n\t vl1re8.v v6, (t2)\n\t addi t2, t1, 96\n\t vl1re8.v v7, (t2)\n\t"
        "vl1re8.v v0, (t3)\n\t addi t2, t3, 32\n\t vl1re8.v v1, (t2)\n\t"
        MB_IFP_VMA(8, 2, 24) MB_IFP_VMA(10, 2, 25) MB_IFP_VMA(12, 2, 26) MB_IFP_VMA(14, 2, 27)
        MB_IFP_VMA(16, 3, 24) MB_IFP_VMA(18, 3, 25) MB_IFP_VMA(20, 3, 26) MB_IFP_VMA(22, 3, 27)
        "addi t4, t4, 16\n\t addi t5, t5, -1\n\t bnez t5, 1b\n\t"
        "vs8r.v v8, (%[acc])\n\t"
        "addi t1, %[acc], 256\n\t vs8r.v v16, (t1)\n\t"
        "addi %[acc], %[acc], 512\n\t addi %[bq], %[bq], 128\n\t addi %[nt], %[nt], -1\n\t bnez %[nt], 2b\n\t"
        : [acc] "+r"(acc), [bq] "+r"(bq), [nt] "+r"(ntiles)
        : [a] "r"(A), [bo] "r"(boff), [np] "r"(pairs), [b0] "r"(bias), [b1] "r"(bias + 64)
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27");
}

static int8_t Abuf[80 * 64] __attribute__((aligned(64)));
static int8_t planes_[8 * 600 * 8] __attribute__((aligned(64)));
static int64_t boffs[80];
static int32_t bias_[128] __attribute__((aligned(64))), accb[8 * 128] __attribute__((aligned(64))), acc2[8 * 128] __attribute__((aligned(64)));

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int cpu = argc > 1 ? atoi(argv[1]) : 0;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s);
    for (int i = 0; i < (int)sizeof Abuf; i++) Abuf[i] = (int8_t)(i * 13);
    for (int i = 0; i < (int)sizeof planes_; i++) planes_[i] = (int8_t)(i * 7);
    for (int i = 0; i < 128; i++) bias_[i] = i;
    const int Wq = 22, PP = 600;
    for (int cfg = 0; cfg < 2; cfg++) {
        int S;
        if (cfg == 0) { S = 72; for (int icg = 0; icg < 8; icg++) for (int kh = 0; kh < 3; kh++) for (int kw = 0; kw < 3; kw++) boffs[(icg * 3 + kh) * 3 + kw] = ((int64_t)icg * PP + kh * Wq + kw) * 8; }
        else { S = 8; for (int icg = 0; icg < 8; icg++) boffs[icg] = (int64_t)icg * PP * 8; }
        boffs[S] = boffs[S + 1] = 0;
        const long R = 4000; double t0;
        t0 = now(); for (long r = 0; r < R; r++) mb_ifp_tiles(Abuf, boffs, planes_, S / 2, bias_, accb, 8);
        double tc = (now() - t0) / R / 8 / (S * 8) * 1e9;
        t0 = now(); for (long r = 0; r < R; r++) tiles_v1(Abuf, boffs, planes_, S / 2, bias_, acc2, 8);
        double tv = (now() - t0) / R / 8 / (S * 8) * 1e9;
        printf("slabs %2d: cur %.3f ns/vmadot (%.1f GMAC/s)  v1 %.3f ns/vmadot (%.1f GMAC/s)  same=%s\n", S, tc, 128 / tc, tv, 128 / tv,
               memcmp(accb, acc2, sizeof accb) ? "NO" : "yes");
    }
    /* epilogue alone: 8 tiles, 2 groups, as in the kernel */
    {
        int32_t mult[64], lsh[64]; uint16_t rsh[64]; int8_t tmp[64] __attribute__((aligned(64))); static int8_t stage[16 * 256] __attribute__((aligned(64)));
        for (int i = 0; i < 64; i++) { mult[i] = 0x50000000 + i; lsh[i] = 0; rsh[i] = 7; }
        const long R = 20000; double t0 = now();
        for (long r = 0; r < R; r++)
            for (int a = 0; a < 2; a++) {
                const size_t vl = 64;
                const vint32m8_t vm = __riscv_vle32_v_i32m8(mult, vl);
                const vuint32m8_t vls = __riscv_vle32_v_u32m8((const uint32_t *)lsh, vl);
                const vuint16m4_t vrs = __riscv_vle16_v_u16m4(rsh, vl);
                for (long t = 0; t < 8; t++) {
                    vint32m8_t v = __riscv_vle32_v_i32m8(accb + 128 * t + 64 * a, vl);
                    v = __riscv_vsmul_vv_i32m8(v, vm, __RISCV_VXRM_RNU, vl);
                    v = __riscv_vsll_vv_i32m8(v, vls, vl);
                    vint16m4_t o16 = __riscv_vnclip_wv_i16m4(v, vrs, __RISCV_VXRM_RNU, vl);
                    o16 = __riscv_vsadd_vx_i16m4(o16, 0, vl);
                    o16 = __riscv_vmax_vx_i16m4(o16, -128, vl);
                    o16 = __riscv_vmin_vx_i16m4(o16, 127, vl);
                    __riscv_vse8_v_i8m2(tmp, __riscv_vnsra_wx_i8m2(o16, 0, vl), vl);
                    vint32m1x4_t rr = __riscv_vlseg4e32_v_i32m1x4((const int32_t *)tmp, 4);
                    int8_t *st = stage + (size_t)(a * 4) * 256 + 16 * t;
                    __riscv_vse32_v_i32m1((int32_t *)st, __riscv_vget_v_i32m1x4_i32m1(rr, 0), 4);
                    __riscv_vse32_v_i32m1((int32_t *)(st + 256), __riscv_vget_v_i32m1x4_i32m1(rr, 1), 4);
                    __riscv_vse32_v_i32m1((int32_t *)(st + 512), __riscv_vget_v_i32m1x4_i32m1(rr, 2), 4);
                    __riscv_vse32_v_i32m1((int32_t *)(st + 768), __riscv_vget_v_i32m1x4_i32m1(rr, 3), 4);
                }
            }
        printf("epilogue: %.1f ns per tile (2 groups)\n", (now() - t0) / R / 8 * 1e9);
        /* E1: same requant, transpose by one vrgatherei16 (e32 m2) + one strided segment store vssseg2e64 (4 rows x
         * 16 bytes at stride Mt); E2: E1 without vsll / vsadd (all shifts >= 0, offset 0) */
        static const uint16_t idx16[16] = {0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15};
        static int8_t stage2[16 * 256] __attribute__((aligned(64))), stage3[16 * 256] __attribute__((aligned(64)));
        for (int var = 1; var <= 2; var++) {
            const vuint16m1_t vix = __riscv_vle16_v_u16m1(idx16, 16);
            t0 = now();
            for (long r = 0; r < R; r++)
                for (int a = 0; a < 2; a++) {
                    const size_t vl = 64;
                    const vint32m8_t vm = __riscv_vle32_v_i32m8(mult, vl);
                    const vuint32m8_t vls = __riscv_vle32_v_u32m8((const uint32_t *)lsh, vl);
                    const vuint16m4_t vrs = __riscv_vle16_v_u16m4(rsh, vl);
                    for (long t = 0; t < 8; t++) {
                        vint32m8_t v = __riscv_vle32_v_i32m8(accb + 128 * t + 64 * a, vl);
                        v = __riscv_vsmul_vv_i32m8(v, vm, __RISCV_VXRM_RNU, vl);
                        if (var == 1) v = __riscv_vsll_vv_i32m8(v, vls, vl);
                        vint16m4_t o16 = __riscv_vnclip_wv_i16m4(v, vrs, __RISCV_VXRM_RNU, vl);
                        if (var == 1) o16 = __riscv_vsadd_vx_i16m4(o16, 0, vl);
                        o16 = __riscv_vmax_vx_i16m4(o16, -128, vl);
                        o16 = __riscv_vmin_vx_i16m4(o16, 127, vl);
                        vint8m2_t o8 = __riscv_vnsra_wx_i8m2(o16, 0, vl);
                        vint32m2_t w = __riscv_vreinterpret_v_i8m2_i32m2(o8);
                        vint32m2_t g = __riscv_vrgatherei16_vv_i32m2(w, vix, 16);
                        vint64m2_t g64 = __riscv_vreinterpret_v_i32m2_i64m2(g);
                        vint64m1x2_t tup = __riscv_vcreate_v_i64m1x2(__riscv_vget_v_i64m2_i64m1(g64, 0), __riscv_vget_v_i64m2_i64m1(g64, 1));
                        int8_t *st = (var == 1 ? stage2 : stage3) + (size_t)(a * 4) * 256 + 16 * t;
                        __riscv_vssseg2e64_v_i64m1x2((int64_t *)st, 256, tup, 4);
                    }
                }
            printf("epilogue E%d: %.1f ns per tile (2 groups)%s\n", var, (now() - t0) / R / 8 * 1e9,
                   var == 1 ? (memcmp(stage, stage2, sizeof stage) ? "  DIFFERS" : "  same bytes") : "");
        }
    }
    return 0;
}
