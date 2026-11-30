/* xbench (k3_kernopt7): X100 IME K loop in the in-situ structure of kern_opt.c gemm_mc_range, and op-issue tests.
 *
 *   xbench issue CPU            vmadot / vle8 issue overlap: 8 independent vmadots + n m1 loads (n 0..8) per iteration
 *   xbench gemm CPUS KERN VAR M K N [reps]
 *        CPUS  comma list, one pinned thread per CPU, each with its own m-chunk of the packed A (shared B, as in situ)
 *        KERN  24g (2x4, grouped loads = default kernel), 24 (2x4, 6 m1 loads), 34 (3x4 over 12-row m-blocks, A as
 *              m2 + m1 + B m4), 43 (4x3 over 16-row m-blocks, A m4 + B m2 + m1), 26 (2x6 over 24-column n-blocks)
 *        VAR   0 in-situ order (chunk of mper m-blocks, every n-block swept over it), 1 A fixed (m-block 0 of the
 *              chunk: A in L1), 2 B fixed (n-block 0), 3 both fixed (pure L1), 4 in-situ order with G=3 n-block groups
 *   Prints per thread MAC/ns (the K loop alone: no epilogue; accumulators stored to an L1 buffer per block). */
#define _GNU_SOURCE
#include <pthread.h>
#include <riscv_vector.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

__asm__(".macro k3_vmadot_s8 vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (3<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x71<<25))\n"
        ".endm\n"
        ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
        " .set v\\n, \\n\n"
        ".endr\n");
#define VMADOT(c, a, b) __asm__ volatile("k3_vmadot_s8 %0, %1, %2" : "+vr"(c) : "vr"(a), "vr"(b))
#define E8M1(n) __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"((long)(n)))
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s); }

enum { TM = 4, TK = 8, TN = 4, TT = 32 };
typedef vint32m2_t acc_t;

/* ---------------------------------------------------------------- issue test */
static void issue(int cpu)
{
    pin(cpu);
    static int8_t buf[4096] __attribute__((aligned(64)));
    memset(buf, 1, sizeof buf);
    const long N = 200000;
    __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n vmv.v.i v2, 1\n vmv.v.i v3, 2\n" ::: "t0", "v2", "v3");
#define V8 "k3_vmadot_s8 v8, v2, v3\n k3_vmadot_s8 v10, v2, v3\n k3_vmadot_s8 v12, v2, v3\n k3_vmadot_s8 v14, v2, v3\n" \
           "k3_vmadot_s8 v16, v2, v3\n k3_vmadot_s8 v18, v2, v3\n k3_vmadot_s8 v20, v2, v3\n k3_vmadot_s8 v22, v2, v3\n"
#define CL "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory"
#define RUN(name, body) do { double t0 = now(); for (long i = 0; i < N; i++) __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n" body :: "r"(buf) : "t0", "t1", "v2", "v3", CL); \
        double ns = (now() - t0) / N * 1e9; printf("ISSUE %-34s %7.2f ns/iter %6.2f cyc/iter (2.2 GHz)\n", name, ns, ns * 2.2); } while (0)
    RUN("8 vmadot", V8);
    RUN("1 vle8 m1", "vle8.v v24, (%0)\n");
    RUN("4 vle8 m1", "vle8.v v24, (%0)\n vle8.v v25, (%0)\n vle8.v v26, (%0)\n vle8.v v27, (%0)\n");
    RUN("8 vle8 m1", "vle8.v v24, (%0)\n vle8.v v25, (%0)\n vle8.v v26, (%0)\n vle8.v v27, (%0)\n"
                     "vle8.v v28, (%0)\n vle8.v v29, (%0)\n vle8.v v30, (%0)\n vle8.v v31, (%0)\n");
    RUN("8 vmadot + 2 vle8 m1", V8 "vle8.v v24, (%0)\n vle8.v v25, (%0)\n");
    RUN("8 vmadot + 4 vle8 m1", V8 "vle8.v v24, (%0)\n vle8.v v25, (%0)\n vle8.v v26, (%0)\n vle8.v v27, (%0)\n");
    RUN("8 vmadot + 6 vle8 m1", V8 "vle8.v v24, (%0)\n vle8.v v25, (%0)\n vle8.v v26, (%0)\n vle8.v v27, (%0)\n"
                                "vle8.v v28, (%0)\n vle8.v v29, (%0)\n");
    RUN("8 vmadot + 8 vle8 m1", V8 "vle8.v v24, (%0)\n vle8.v v25, (%0)\n vle8.v v26, (%0)\n vle8.v v27, (%0)\n"
                                "vle8.v v28, (%0)\n vle8.v v29, (%0)\n vle8.v v30, (%0)\n vle8.v v31, (%0)\n");
    /* loads feeding the vmadots (operand registers rewritten every iteration, as in the K loop) */
    RUN("8 vmadot fed by 6 vle8 m1 (2x4)", "vle8.v v2, (%0)\n vle8.v v3, (%0)\n vle8.v v4, (%0)\n vle8.v v5, (%0)\n"
        "vle8.v v6, (%0)\n vle8.v v7, (%0)\n"
        "k3_vmadot_s8 v8, v2, v4\n k3_vmadot_s8 v10, v3, v4\n k3_vmadot_s8 v12, v2, v5\n k3_vmadot_s8 v14, v3, v5\n"
        "k3_vmadot_s8 v16, v2, v6\n k3_vmadot_s8 v18, v3, v6\n k3_vmadot_s8 v20, v2, v7\n k3_vmadot_s8 v22, v3, v7\n");
    RUN("8 vmadot + 1 vle8 m4 (128 B)", V8 "vsetvli t0, zero, e8, m4, ta, ma\n vle8.v v24, (%0)\n vsetvli t0, zero, e8, m1, ta, ma\n");
    RUN("8 vmadot + 2 vsetvli", V8 "vsetvli t0, zero, e8, m4, ta, ma\n vsetvli t0, zero, e8, m1, ta, ma\n");
    RUN("8 vmadot + 6 ld (scalar 64-bit)", V8 "ld t1, 0(%0)\n ld t1, 8(%0)\n ld t1, 16(%0)\n ld t1, 24(%0)\n ld t1, 32(%0)\n ld t1, 40(%0)\n");
#define LD2 "vsetvli t1, zero, e8, m2, ta, ma\n"
#define LD4 "vsetvli t1, zero, e8, m4, ta, ma\n"
#define LD1 "vsetvli t1, zero, e8, m1, ta, ma\n"
#define V8S0 "k3_vmadot_s8 v8, v2, v4\n k3_vmadot_s8 v10, v3, v4\n k3_vmadot_s8 v12, v2, v5\n k3_vmadot_s8 v14, v3, v5\n" \
             "k3_vmadot_s8 v16, v2, v6\n k3_vmadot_s8 v18, v3, v6\n k3_vmadot_s8 v20, v2, v7\n k3_vmadot_s8 v22, v3, v7\n"
#define V8S1 "k3_vmadot_s8 v8, v26, v28\n k3_vmadot_s8 v10, v27, v28\n k3_vmadot_s8 v12, v26, v29\n k3_vmadot_s8 v14, v27, v29\n" \
             "k3_vmadot_s8 v16, v26, v30\n k3_vmadot_s8 v18, v27, v30\n k3_vmadot_s8 v20, v26, v31\n k3_vmadot_s8 v22, v27, v31\n"
    RUN("T4 ld set1 (m2+m4) -> 8 vmadot on it", LD2 "vle8.v v26, (%0)\n" LD4 "vle8.v v28, (%0)\n" LD1 V8S1);
    RUN("T5 8 vmadot set0 -> reload set0 (WAR)", V8S0 LD2 "vle8.v v2, (%0)\n" LD4 "vle8.v v4, (%0)\n" LD1);
    RUN("T6 8 vmadot set0 -> load set1 (free)", V8S0 LD2 "vle8.v v26, (%0)\n" LD4 "vle8.v v28, (%0)\n" LD1);
    RUN("T7 pipelined pair (2 slabs)", LD2 "vle8.v v26, (%0)\n" LD4 "vle8.v v28, (%0)\n" LD1 V8S0
                                       LD2 "vle8.v v2, (%0)\n" LD4 "vle8.v v4, (%0)\n" LD1 V8S1);
    RUN("T8 2x4 m1 loads immediate use", "vle8.v v2, (%0)\n vle8.v v3, (%0)\n vle8.v v4, (%0)\n vle8.v v5, (%0)\n" V8S0 "vle8.v v6, (%0)\n vle8.v v7, (%0)\n");
    RUN("T9 8 vmadot + vle8 m2 into v24 (no vsetvli)", V8 "vle8.v v24, (%0)\n vle8.v v25, (%0)\n");
    RUN("T10 8 vmadot set0 + 1 dep m1 load mid", "k3_vmadot_s8 v8, v2, v4\n k3_vmadot_s8 v10, v3, v4\n k3_vmadot_s8 v12, v2, v5\n k3_vmadot_s8 v14, v3, v5\n vle8.v v4, (%0)\n"
                                       "k3_vmadot_s8 v16, v2, v6\n k3_vmadot_s8 v18, v3, v6\n k3_vmadot_s8 v20, v2, v7\n k3_vmadot_s8 v22, v3, v7\n");
    RUN("L m1x2", V8 "vle8.v v24, (%0)\n vle8.v v25, (%0)\n");
    RUN("L m1x3", V8 "vle8.v v24, (%0)\n vle8.v v25, (%0)\n vle8.v v26, (%0)\n");
    RUN("L m1x4", V8 "vle8.v v24, (%0)\n vle8.v v25, (%0)\n vle8.v v26, (%0)\n vle8.v v27, (%0)\n");
    RUN("L m1x5", V8 "vle8.v v24, (%0)\n vle8.v v25, (%0)\n vle8.v v26, (%0)\n vle8.v v27, (%0)\n vle8.v v28, (%0)\n");
    RUN("L m2x1", V8 LD2 "vle8.v v24, (%0)\n");
    RUN("L m2x2", V8 LD2 "vle8.v v24, (%0)\n vle8.v v26, (%0)\n");
    RUN("L m2x3", V8 LD2 "vle8.v v24, (%0)\n vle8.v v26, (%0)\n vle8.v v28, (%0)\n");
    RUN("L m2x4", V8 LD2 "vle8.v v24, (%0)\n vle8.v v26, (%0)\n vle8.v v28, (%0)\n vle8.v v30, (%0)\n");
    RUN("L m4x1", V8 LD4 "vle8.v v24, (%0)\n");
    RUN("L m4x2", V8 LD4 "vle8.v v24, (%0)\n vle8.v v28, (%0)\n");
    RUN("L m8x1", V8 "vsetvli t1, zero, e8, m8, ta, ma\n vle8.v v24, (%0)\n");
    RUN("L m4x1 + m2x1", V8 LD4 "vle8.v v24, (%0)\n" LD2 "vle8.v v28, (%0)\n");
    RUN("L m4x1 + m1x2", V8 LD4 "vle8.v v24, (%0)\n" LD1 "vle8.v v28, (%0)\n vle8.v v29, (%0)\n");
    RUN("L m4x1 + m1x3", V8 LD4 "vle8.v v24, (%0)\n" LD1 "vle8.v v28, (%0)\n vle8.v v29, (%0)\n vle8.v v30, (%0)\n");
    RUN("L 12 vmadot + m4 + m2 + m1", V8 "k3_vmadot_s8 v8, v2, v3\n k3_vmadot_s8 v10, v2, v3\n k3_vmadot_s8 v12, v2, v3\n k3_vmadot_s8 v14, v2, v3\n"
                                       LD4 "vle8.v v24, (%0)\n" LD2 "vle8.v v28, (%0)\n" LD1 "vle8.v v30, (%0)\n");
    RUN("L 12 vmadot + m4 + m1x3", V8 "k3_vmadot_s8 v8, v2, v3\n k3_vmadot_s8 v10, v2, v3\n k3_vmadot_s8 v12, v2, v3\n k3_vmadot_s8 v14, v2, v3\n"
                                       LD4 "vle8.v v24, (%0)\n" LD1 "vle8.v v28, (%0)\n vle8.v v29, (%0)\n vle8.v v30, (%0)\n");
    RUN("L 16 vmadot + m4x2", V8 V8 LD4 "vle8.v v24, (%0)\n vle8.v v28, (%0)\n");
    RUN("L 16 vmadot + m8", V8 V8 "vsetvli t1, zero, e8, m8, ta, ma\n vle8.v v24, (%0)\n");
    RUN("L 0 vmadot m8", "vsetvli t1, zero, e8, m8, ta, ma\n vle8.v v24, (%0)\n");
    RUN("L 0 vmadot m4", LD4 "vle8.v v24, (%0)\n");
    RUN("L 0 vmadot m4x2", LD4 "vle8.v v24, (%0)\n vle8.v v28, (%0)\n");
    RUN("L 0 vmadot m2x2", LD2 "vle8.v v24, (%0)\n vle8.v v28, (%0)\n");
    RUN("12 vmadot", V8 "k3_vmadot_s8 v24, v2, v3\n k3_vmadot_s8 v26, v2, v3\n k3_vmadot_s8 v28, v2, v3\n k3_vmadot_s8 v30, v2, v3\n");
    RUN("4 vmadot (4 accs, dep chain 1/iter)", "k3_vmadot_s8 v8, v2, v3\n k3_vmadot_s8 v10, v2, v3\n k3_vmadot_s8 v12, v2, v3\n k3_vmadot_s8 v14, v2, v3\n");
    RUN("2 vmadot (2 accs)", "k3_vmadot_s8 v8, v2, v3\n k3_vmadot_s8 v10, v2, v3\n");
    RUN("1 vmadot (1 acc: latency)", "k3_vmadot_s8 v8, v2, v3\n");
}

/* ---------------------------------------------------------------- GEMM K loops */
/* packed A: [m-block of MB m-tiles][k-slab][MB][TM x TK]; packed B: [n-block of NB n-tiles][k-slab][NB][TN x TK] */
static int KERN, VAR, M, K, N, REPS = 3, MB, NB, ks, mblk, nblk, nthr;
static int8_t *A, *B;
static __thread int kn;   /* slabs per kernel call */
static int KCKB = 16;
static double res[16];
static int cpus[16];

static inline void k24g(const int8_t *ap, const int8_t *bp, int32_t *cb)
{
    size_t vl32 = __riscv_vsetvl_e32m2(16);
    acc_t c00 = __riscv_vmv_v_x_i32m2(0, vl32), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    for (int s = 0; s < kn; s++, ap += 2 * TT, bp += 4 * TT) {
        vint8m2_t A2 = __riscv_vle8_v_i8m2(ap, __riscv_vsetvl_e8m2(2 * TT));
        vint8m4_t B4 = __riscv_vle8_v_i8m4(bp, __riscv_vsetvl_e8m4(4 * TT));
        vint8m1_t a0 = __riscv_vget_v_i8m2_i8m1(A2, 0), a1 = __riscv_vget_v_i8m2_i8m1(A2, 1);
        vint8m1_t b0 = __riscv_vget_v_i8m4_i8m1(B4, 0), b1 = __riscv_vget_v_i8m4_i8m1(B4, 1);
        vint8m1_t b2 = __riscv_vget_v_i8m4_i8m1(B4, 2), b3 = __riscv_vget_v_i8m4_i8m1(B4, 3);
        E8M1(TT);
        VMADOT(c00, a0, b0); VMADOT(c10, a1, b0); VMADOT(c01, a0, b1); VMADOT(c11, a1, b1);
        VMADOT(c02, a0, b2); VMADOT(c12, a1, b2); VMADOT(c03, a0, b3); VMADOT(c13, a1, b3);
    }
    vl32 = __riscv_vsetvl_e32m2(16);
    __riscv_vse32_v_i32m2(cb + 0, c00, vl32); __riscv_vse32_v_i32m2(cb + 16, c01, vl32);
    __riscv_vse32_v_i32m2(cb + 32, c02, vl32); __riscv_vse32_v_i32m2(cb + 48, c03, vl32);
    __riscv_vse32_v_i32m2(cb + 64, c10, vl32); __riscv_vse32_v_i32m2(cb + 80, c11, vl32);
    __riscv_vse32_v_i32m2(cb + 96, c12, vl32); __riscv_vse32_v_i32m2(cb + 112, c13, vl32);
}
static inline void k24(const int8_t *ap, const int8_t *bp, int32_t *cb)
{
    size_t vl32 = __riscv_vsetvl_e32m2(16);
    acc_t c00 = __riscv_vmv_v_x_i32m2(0, vl32), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    const size_t vl8 = __riscv_vsetvl_e8m1(TT);
    for (int s = 0; s < kn; s++, ap += 2 * TT, bp += 4 * TT) {
        vint8m1_t a0 = __riscv_vle8_v_i8m1(ap, vl8), a1 = __riscv_vle8_v_i8m1(ap + TT, vl8);
        vint8m1_t b0 = __riscv_vle8_v_i8m1(bp, vl8), b1 = __riscv_vle8_v_i8m1(bp + TT, vl8);
        VMADOT(c00, a0, b0); VMADOT(c10, a1, b0); VMADOT(c01, a0, b1); VMADOT(c11, a1, b1);
        vint8m1_t b2 = __riscv_vle8_v_i8m1(bp + 2 * TT, vl8), b3 = __riscv_vle8_v_i8m1(bp + 3 * TT, vl8);
        VMADOT(c02, a0, b2); VMADOT(c12, a1, b2); VMADOT(c03, a0, b3); VMADOT(c13, a1, b3);
    }
    vl32 = __riscv_vsetvl_e32m2(16);
    __riscv_vse32_v_i32m2(cb + 0, c00, vl32); __riscv_vse32_v_i32m2(cb + 16, c01, vl32);
    __riscv_vse32_v_i32m2(cb + 32, c02, vl32); __riscv_vse32_v_i32m2(cb + 48, c03, vl32);
    __riscv_vse32_v_i32m2(cb + 64, c10, vl32); __riscv_vse32_v_i32m2(cb + 80, c11, vl32);
    __riscv_vse32_v_i32m2(cb + 96, c12, vl32); __riscv_vse32_v_i32m2(cb + 112, c13, vl32);
}
/* 3x4 in asm: accumulators v8..v31 (12 x m2), A tiles 0, 1 in v2 v3 (one m2 load) + tile 2 in v1 (m1), B 4 tiles in
 * v4..v7 (one m4 load); v0 unused */
static inline void k34(const int8_t *ap, const int8_t *bp, int32_t *cb)
{
    long n = kn;
    __asm__ volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n"
        "vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "li t1, 64\n li t2, 32\n li t3, 128\n"
        "1:\n"
        "vsetvli zero, t3, e8, m4, ta, ma\n"
        "vle8.v v4, (%[b])\n"            /* B tiles 0-3 -> v4..v7 */
        "vsetvli zero, t1, e8, m2, ta, ma\n"
        "vle8.v v2, (%[a])\n"            /* A tiles 0, 1 -> v2, v3 */
        "addi t0, %[a], 64\n"
        "vsetvli zero, t2, e8, m1, ta, ma\n"
        "vle8.v v1, (t0)\n"              /* A tile 2 -> v1 */
        "k3_vmadot_s8 v8, v2, v4\n k3_vmadot_s8 v10, v3, v4\n k3_vmadot_s8 v12, v1, v4\n"
        "k3_vmadot_s8 v14, v2, v5\n k3_vmadot_s8 v16, v3, v5\n k3_vmadot_s8 v18, v1, v5\n"
        "k3_vmadot_s8 v20, v2, v6\n k3_vmadot_s8 v22, v3, v6\n k3_vmadot_s8 v24, v1, v6\n"
        "k3_vmadot_s8 v26, v2, v7\n k3_vmadot_s8 v28, v3, v7\n k3_vmadot_s8 v30, v1, v7\n"
        "addi %[a], %[a], 96\n addi %[b], %[b], 128\n addi %[n], %[n], -1\n bnez %[n], 1b\n"
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "vse32.v v8, (%[c])\n addi t0, %[c], 64\n vse32.v v14, (t0)\n addi t0, %[c], 128\n vse32.v v20, (t0)\n addi t0, %[c], 192\n vse32.v v26, (t0)\n"
        "addi t0, %[c], 256\n vse32.v v10, (t0)\n addi t0, %[c], 320\n vse32.v v16, (t0)\n addi t0, %[c], 384\n vse32.v v22, (t0)\n addi t0, %[c], 448\n vse32.v v28, (t0)\n"
        "addi t0, %[c], 512\n vse32.v v12, (t0)\n addi t0, %[c], 576\n vse32.v v18, (t0)\n addi t0, %[c], 640\n vse32.v v24, (t0)\n addi t0, %[c], 704\n vse32.v v30, (t0)\n"
        : [a] "+r"(ap), [b] "+r"(bp), [n] "+r"(n)
        : [c] "r"(cb)
        : "t0", "t1", "t2", "t3", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
}
/* 4x3: accumulators v8..v31 (12 x m2); A 4 tiles as one m4 load into v4..v7, B 3 tiles as m2 (v2, v3) + m1 (v1) */
static inline void k43(const int8_t *ap, const int8_t *bp, int32_t *cb)
{
    long n = kn;
    __asm__ volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n"
        "vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "li t1, 128\n li t2, 64\n li t3, 32\n"
        "1:\n"
        "vsetvli zero, t1, e8, m4, ta, ma\n"
        "vle8.v v4, (%[a])\n"
        "vsetvli zero, t2, e8, m2, ta, ma\n"
        "vle8.v v2, (%[b])\n"
        "addi t0, %[b], 64\n"
        "vsetvli zero, t3, e8, m1, ta, ma\n"
        "vle8.v v1, (t0)\n"
        "k3_vmadot_s8 v8, v4, v2\n k3_vmadot_s8 v10, v5, v2\n k3_vmadot_s8 v12, v6, v2\n k3_vmadot_s8 v14, v7, v2\n"
        "k3_vmadot_s8 v16, v4, v3\n k3_vmadot_s8 v18, v5, v3\n k3_vmadot_s8 v20, v6, v3\n k3_vmadot_s8 v22, v7, v3\n"
        "k3_vmadot_s8 v24, v4, v1\n k3_vmadot_s8 v26, v5, v1\n k3_vmadot_s8 v28, v6, v1\n k3_vmadot_s8 v30, v7, v1\n"
        "addi %[a], %[a], 128\n addi %[b], %[b], 96\n addi %[n], %[n], -1\n bnez %[n], 1b\n"
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "vse32.v v8, (%[c])\n addi t0, %[c], 64\n vse32.v v10, (t0)\n addi t0, %[c], 128\n vse32.v v12, (t0)\n addi t0, %[c], 192\n vse32.v v14, (t0)\n"
        "addi t0, %[c], 256\n vse32.v v16, (t0)\n addi t0, %[c], 320\n vse32.v v18, (t0)\n addi t0, %[c], 384\n vse32.v v20, (t0)\n addi t0, %[c], 448\n vse32.v v22, (t0)\n"
        "addi t0, %[c], 512\n vse32.v v24, (t0)\n addi t0, %[c], 576\n vse32.v v26, (t0)\n addi t0, %[c], 640\n vse32.v v28, (t0)\n addi t0, %[c], 704\n vse32.v v30, (t0)\n"
        : [a] "+r"(ap), [b] "+r"(bp), [n] "+r"(n)
        : [c] "r"(cb)
        : "t0", "t1", "t2", "t3", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
}
/* 2x6: accumulators v8..v31; A 2 tiles m2 (v2, v3), B 6 tiles as three m2 loads into v4 v5 / v6 v7 / v4 v5 */
static inline void k26(const int8_t *ap, const int8_t *bp, int32_t *cb)
{
    long n = kn;
    __asm__ volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n"
        "vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "li t1, 64\n li t2, 32\n"
        "1:\n"
        "vsetvli zero, t1, e8, m2, ta, ma\n"
        "vle8.v v2, (%[a])\n vle8.v v4, (%[b])\n addi t0, %[b], 64\n vle8.v v6, (t0)\n"
        "vsetvli zero, t2, e8, m1, ta, ma\n"
        "k3_vmadot_s8 v8, v2, v4\n k3_vmadot_s8 v10, v3, v4\n k3_vmadot_s8 v12, v2, v5\n k3_vmadot_s8 v14, v3, v5\n"
        "vsetvli zero, t1, e8, m2, ta, ma\n"
        "addi t0, %[b], 128\n vle8.v v4, (t0)\n"
        "vsetvli zero, t2, e8, m1, ta, ma\n"
        "k3_vmadot_s8 v16, v2, v6\n k3_vmadot_s8 v18, v3, v6\n k3_vmadot_s8 v20, v2, v7\n k3_vmadot_s8 v22, v3, v7\n"
        "k3_vmadot_s8 v24, v2, v4\n k3_vmadot_s8 v26, v3, v4\n k3_vmadot_s8 v28, v2, v5\n k3_vmadot_s8 v30, v3, v5\n"
        "addi %[a], %[a], 64\n addi %[b], %[b], 192\n addi %[n], %[n], -1\n bnez %[n], 1b\n"
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "vse32.v v8, (%[c])\n addi t0, %[c], 64\n vse32.v v12, (t0)\n addi t0, %[c], 128\n vse32.v v16, (t0)\n addi t0, %[c], 192\n vse32.v v20, (t0)\n"
        "addi t0, %[c], 256\n vse32.v v24, (t0)\n addi t0, %[c], 320\n vse32.v v28, (t0)\n addi t0, %[c], 384\n vse32.v v10, (t0)\n addi t0, %[c], 448\n vse32.v v14, (t0)\n"
        "addi t0, %[c], 512\n vse32.v v18, (t0)\n addi t0, %[c], 576\n vse32.v v22, (t0)\n addi t0, %[c], 640\n vse32.v v26, (t0)\n addi t0, %[c], 704\n vse32.v v30, (t0)\n"
        : [a] "+r"(ap), [b] "+r"(bp), [n] "+r"(n)
        : [c] "r"(cb)
        : "t0", "t1", "t2", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
}

/* 2x4, grouped loads, software-pipelined: two operand sets (A m2 + B m4 each: v2 v3 / v4..v7 and v26 v27 / v28..v31),
 * the next slab's loads issued before the current slab's 8 vmadots (the X100 vector unit issues in order: an operand
 * load followed at once by its consumers stalls for the load-to-use latency). No read past the last slab. */
static inline void k24p(const int8_t *ap, const int8_t *bp, int32_t *cb)
{
    long n = kn;
    __asm__ volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n"
        "vmv.v.i v16, 0\n vmv.v.i v18, 0\n vmv.v.i v20, 0\n vmv.v.i v22, 0\n"
        "li t1, 64\n li t2, 128\n li t3, 32\n"
        "vsetvli zero, t1, e8, m2, ta, ma\n vle8.v v2, (%[a])\n"
        "vsetvli zero, t2, e8, m4, ta, ma\n vle8.v v4, (%[b])\n"
        "addi %[a], %[a], 64\n addi %[b], %[b], 128\n"
        "li t0, 2\n"
        "blt %[n], t0, 3f\n"
        "1:\n"
        "vsetvli zero, t1, e8, m2, ta, ma\n vle8.v v26, (%[a])\n"
        "vsetvli zero, t2, e8, m4, ta, ma\n vle8.v v28, (%[b])\n"
        "addi %[a], %[a], 64\n addi %[b], %[b], 128\n addi %[n], %[n], -2\n"
        "vsetvli zero, t3, e8, m1, ta, ma\n"
        "k3_vmadot_s8 v8, v2, v4\n k3_vmadot_s8 v16, v3, v4\n k3_vmadot_s8 v10, v2, v5\n k3_vmadot_s8 v18, v3, v5\n"
        "k3_vmadot_s8 v12, v2, v6\n k3_vmadot_s8 v20, v3, v6\n k3_vmadot_s8 v14, v2, v7\n k3_vmadot_s8 v22, v3, v7\n"
        "beqz %[n], 2f\n"
        "vsetvli zero, t1, e8, m2, ta, ma\n vle8.v v2, (%[a])\n"
        "vsetvli zero, t2, e8, m4, ta, ma\n vle8.v v4, (%[b])\n"
        "addi %[a], %[a], 64\n addi %[b], %[b], 128\n"
        "vsetvli zero, t3, e8, m1, ta, ma\n"
        "2:\n"
        "k3_vmadot_s8 v8, v26, v28\n k3_vmadot_s8 v16, v27, v28\n k3_vmadot_s8 v10, v26, v29\n k3_vmadot_s8 v18, v27, v29\n"
        "k3_vmadot_s8 v12, v26, v30\n k3_vmadot_s8 v20, v27, v30\n k3_vmadot_s8 v14, v26, v31\n k3_vmadot_s8 v22, v27, v31\n"
        "bge %[n], t0, 1b\n"
        "3:\n"
        "beqz %[n], 4f\n"                 /* odd tail: set 0 holds the last slab */
        "vsetvli zero, t3, e8, m1, ta, ma\n"
        "k3_vmadot_s8 v8, v2, v4\n k3_vmadot_s8 v16, v3, v4\n k3_vmadot_s8 v10, v2, v5\n k3_vmadot_s8 v18, v3, v5\n"
        "k3_vmadot_s8 v12, v2, v6\n k3_vmadot_s8 v20, v3, v6\n k3_vmadot_s8 v14, v2, v7\n k3_vmadot_s8 v22, v3, v7\n"
        "4:\n"
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "vse32.v v8, (%[c])\n addi t0, %[c], 64\n vse32.v v10, (t0)\n addi t0, %[c], 128\n vse32.v v12, (t0)\n addi t0, %[c], 192\n vse32.v v14, (t0)\n"
        "addi t0, %[c], 256\n vse32.v v16, (t0)\n addi t0, %[c], 320\n vse32.v v18, (t0)\n addi t0, %[c], 384\n vse32.v v20, (t0)\n addi t0, %[c], 448\n vse32.v v22, (t0)\n"
        : [a] "+r"(ap), [b] "+r"(bp), [n] "+r"(n)
        : [c] "r"(cb)
        : "t0", "t1", "t2", "t3", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
}


/* 2x6 with 3 loads per slab (k3_kernopt8): A 2 tiles m2 (v2 v3), B tiles 0-3 m4 (v4..v7), B tiles 4-5 m2 (v0 v1);
 * accumulators acc(i, j) = v(8 + 4 j + 2 i); B slab stride bs (192: plain 6-tile layout, 384: pair-interleaved);
 * first = 0 continues from cb (K split); tiles stored to cb as [i][j] */
static inline void k27(const int8_t *ap, const int8_t *bp, int32_t *cb, long bs, long first)
{
    long n = kn;
    __asm__ volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "beqz %[f], 5f\n"
        "vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n"
        "vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"
        "j 6f\n5:\n"
        "vle32.v v8, (%[c])\n addi t0, %[c], 64\n vle32.v v12, (t0)\n addi t0, %[c], 128\n vle32.v v16, (t0)\n addi t0, %[c], 192\n vle32.v v20, (t0)\n"
        "addi t0, %[c], 256\n vle32.v v24, (t0)\n addi t0, %[c], 320\n vle32.v v28, (t0)\n addi t0, %[c], 384\n vle32.v v10, (t0)\n addi t0, %[c], 448\n vle32.v v14, (t0)\n"
        "addi t0, %[c], 512\n vle32.v v18, (t0)\n addi t0, %[c], 576\n vle32.v v22, (t0)\n addi t0, %[c], 640\n vle32.v v26, (t0)\n addi t0, %[c], 704\n vle32.v v30, (t0)\n"
        "6:\n"
        "li t1, 64\n li t2, 32\n li t3, 128\n"
        "1:\n"
        "vsetvli zero, t3, e8, m4, ta, ma\n"
        "vle8.v v4, (%[b])\n"
        "vsetvli zero, t1, e8, m2, ta, ma\n"
        "vle8.v v2, (%[a])\n"
        "addi t0, %[b], 128\n"
        "vle8.v v0, (t0)\n"
        "vsetvli zero, t2, e8, m1, ta, ma\n"
        "k3_vmadot_s8 v8, v2, v4\n k3_vmadot_s8 v10, v3, v4\n k3_vmadot_s8 v12, v2, v5\n k3_vmadot_s8 v14, v3, v5\n"
        "k3_vmadot_s8 v16, v2, v6\n k3_vmadot_s8 v18, v3, v6\n k3_vmadot_s8 v20, v2, v7\n k3_vmadot_s8 v22, v3, v7\n"
        "k3_vmadot_s8 v24, v2, v0\n k3_vmadot_s8 v26, v3, v0\n k3_vmadot_s8 v28, v2, v1\n k3_vmadot_s8 v30, v3, v1\n"
        "addi %[a], %[a], 64\n add %[b], %[b], %[bs]\n addi %[n], %[n], -1\n bnez %[n], 1b\n"
        "vsetivli zero, 16, e32, m2, ta, ma\n"
        "vse32.v v8, (%[c])\n addi t0, %[c], 64\n vse32.v v12, (t0)\n addi t0, %[c], 128\n vse32.v v16, (t0)\n addi t0, %[c], 192\n vse32.v v20, (t0)\n"
        "addi t0, %[c], 256\n vse32.v v24, (t0)\n addi t0, %[c], 320\n vse32.v v28, (t0)\n addi t0, %[c], 384\n vse32.v v10, (t0)\n addi t0, %[c], 448\n vse32.v v14, (t0)\n"
        "addi t0, %[c], 512\n vse32.v v18, (t0)\n addi t0, %[c], 576\n vse32.v v22, (t0)\n addi t0, %[c], 640\n vse32.v v26, (t0)\n addi t0, %[c], 704\n vse32.v v30, (t0)\n"
        : [a] "+r"(ap), [b] "+r"(bp), [n] "+r"(n)
        : [c] "r"(cb), [bs] "r"(bs), [f] "r"(first)
        : "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
}

/* check: k27 (both strides, K split continuation) against k24g on the same tiles */
static int check27(void)
{
    enum { S = 37 };
    static int8_t a[S * 2 * TT], b6[S * 6 * TT], b2[2 * S * 12 * TT], b4[S * 4 * TT], b4b[S * 4 * TT];
    static int32_t c27[192], c27p[192], c27k[192], r0[128], r1[128];
    for (int i = 0; i < (int)sizeof a; i++) a[i] = (int8_t)(i * 37 + 11);
    for (int i = 0; i < (int)sizeof b6; i++) b6[i] = (int8_t)(i * 53 + 5);
    memset(b4b, 0, sizeof b4b);
    for (int s = 0; s < S; s++) {
        memcpy(b4 + s * 4 * TT, b6 + s * 6 * TT, 4 * TT); memcpy(b4b + s * 4 * TT, b6 + s * 6 * TT + 4 * TT, 2 * TT);
        memcpy(b2 + s * 12 * TT, b6 + s * 6 * TT, 6 * TT);          /* pair-interleaved: half 0 at 0, half 1 garbage */
        memset(b2 + s * 12 * TT + 6 * TT, 0x5a, 6 * TT);
    }
    kn = S; k24g(a, b4, r0); k24g(a, b4b, r1);
    k27(a, b6, c27, 6 * TT, 1);
    k27(a, b2, c27p, 12 * TT, 1);
    kn = 20; k27(a, b6, c27k, 6 * TT, 1); kn = S - 20; k27(a + 20 * 2 * TT, b6 + 20 * 6 * TT, c27k, 6 * TT, 0);
    int bad = 0;
    for (int i = 0; i < 2; i++) for (int j = 0; j < 6; j++) for (int e = 0; e < 16; e++) {
        const int32_t ref = j < 4 ? r0[i * 64 + j * 16 + e] : r1[i * 64 + (j - 4) * 16 + e];
        const int o = (i * 6 + j) * 16 + e;
        if (c27[o] != ref || c27p[o] != ref || c27k[o] != ref) bad++;
    }
    printf("CHECK27 %s (%d mismatches of 192)\n", bad ? "FAIL" : "OK", bad);
    return bad != 0;
}

static void *worker(void *arg)
{
    const int t = (int)(intptr_t)arg;
    pin(cpus[t]);
    int32_t cb[512] __attribute__((aligned(64)));
    const size_t mbb = (size_t)ks * MB * TT, nbb = (size_t)ks * NB * TT;
    const int mper = (mblk + nthr - 1) / nthr;
    /* in situ: a worker's m-chunk is <= 96 KB (C1: 16 m-blocks of 6 KB); sweep the chunk for every n-block */
    int cmax = (int)(96 * 1024 / mbb); if (cmax < 1) cmax = 1;
    const int mb0 = t * mper, mb1 = mb0 + mper < mblk ? mb0 + mper : mblk;
    double best = 1e30;
    for (int r = 0; r < REPS; r++) {
        double t0 = now();
        for (int c0 = mb0; c0 < mb1; c0 += cmax) {
            const int c1 = c0 + cmax < mb1 ? c0 + cmax : mb1;

            if (VAR == 8 || VAR == 9) {        /* kern_opt.c unit order: whole worker range, nb (or pair) outer, K chunks */
                const int pair = KERN == 27 && VAR == 8;
                const size_t pb = pair ? 2 * nbb : nbb;            /* bytes per (pair of) n-block(s) */
                const int np = pair ? nblk / 2 : nblk;
                int kcs = KCKB > 0 ? (int)((size_t)KCKB * 1024 / (pair ? 2 * NB * TT : NB * TT)) : ks; if (kcs > ks || kcs < 1) kcs = ks;
                static __thread int32_t *acc; if (!acc) acc = aligned_alloc(64, 64 * 24 * 256);
                const long bs = pair ? 2 * NB * TT : NB * TT;
                for (int p = 0; p < np; p++)
                    for (int s0 = 0; s0 < ks; s0 += kcs) {
                        kn = s0 + kcs < ks ? kcs : ks - s0;
                        for (int mb = mb0; mb < mb1; mb++) {
                            const int8_t *ap = A + (size_t)mb * mbb + (size_t)s0 * MB * TT;
                            const int8_t *bp = B + (size_t)p * pb + (size_t)s0 * bs;
                            int32_t *ca = acc + (size_t)(mb - mb0) * 384;
                            if (KERN == 27) { k27(ap, bp, ca, bs, s0 == 0); if (pair) k27(ap, bp + NB * TT, ca + 192, bs, s0 == 0); }
                            else if (KERN == 34) k34(ap, bp, cb);
                            else k24g(ap, bp, cb);
                        }
                    }
                break;
            }
            if (VAR >= 5) {                    /* K split into chunks of KCKB KB of one n-block's weights (kern_opt.c use_kc) */
                int kcs = KCKB * 1024 / (NB * TT); if (kcs > ks) kcs = ks;
                const int G = VAR == 6 ? 2 : VAR == 7 ? 3 : 1;
                for (int nb0 = 0; nb0 < nblk; nb0 += G)
                    for (int s0 = 0; s0 < ks; s0 += kcs) {
                        kn = s0 + kcs < ks ? kcs : ks - s0;
                        for (int mb = c0; mb < c1; mb++)
                            for (int g = 0; g < G && nb0 + g < nblk; g++) {
                                const int8_t *ap = A + (size_t)mb * mbb + (size_t)s0 * MB * TT;
                                const int8_t *bp = B + (size_t)(nb0 + g) * nbb + (size_t)s0 * NB * TT;
                                switch (KERN) {
                                case 24: k24(ap, bp, cb); break;
                                case 34: k34(ap, bp, cb); break;
                                case 43: k43(ap, bp, cb); break;
                                case 26: k26(ap, bp, cb); break;
                                case 27: k27(ap, bp, cb, NB * TT, 1); break;
                                case 25: k24p(ap, bp, cb); break;
                                default: k24g(ap, bp, cb); break;
                                }
                            }
                    }
                continue;
            }
            kn = ks;
            const int G = VAR == 4 ? 3 : 1;
            for (int nb0 = 0; nb0 < nblk; nb0 += G)
                for (int mb = c0; mb < c1; mb++)
                    for (int g = 0; g < G && nb0 + g < nblk; g++) {
                        const int8_t *ap = A + (size_t)((VAR & 1) ? c0 : mb) * mbb;
                        const int8_t *bp = B + (size_t)((VAR == 2 || VAR == 3) ? 0 : nb0 + g) * nbb;
                        switch (KERN) {
                        case 24: k24(ap, bp, cb); break;
                        case 34: k34(ap, bp, cb); break;
                        case 43: k43(ap, bp, cb); break;
                        case 26: k26(ap, bp, cb); break;
                                case 27: k27(ap, bp, cb, NB * TT, 1); break;
                        case 25: k24p(ap, bp, cb); break;
                        default: k24g(ap, bp, cb); break;
                        }
                    }
        }
        const double dt = now() - t0;
        if (dt < best) best = dt;
    }
    const double mac = (double)(mb1 - mb0) * MB * TM * (double)nblk * NB * TN * ks * TK;
    res[t] = mac / best * 1e-9;
    return NULL;
}

/* ---------------------------------------------------------------- A pack (X100 layout [m-block][slab][8 rows x 8 B]) */
static void pack_test(int cpu, int M_, int K_, int mbt)
{
    pin(cpu);
    const int ksl = K_ / 8, R = mbt * 4, nmb = (M_ + R - 1) / R;
    int8_t *x = aligned_alloc(4096, (size_t)nmb * R * K_ + 4096), *d = aligned_alloc(4096, (size_t)nmb * R * K_ + 4096);
    int8_t *ref = aligned_alloc(4096, (size_t)nmb * R * K_ + 4096);
    for (size_t i = 0; i < (size_t)nmb * R * K_; i++) x[i] = (int8_t)(i * 31 + 7);
    const size_t dstr = (size_t)R * 8;   /* bytes per slab of one m-block */
    for (int v = 0; v < 4; v++) {
        double best = 1e30;
        for (int rep = 0; rep < 5; rep++) {
            double t0 = now();
            for (int mb = 0; mb < nmb; mb++) {
                int8_t *dm = d + (size_t)mb * ksl * dstr;
                const int8_t *xm = x + (size_t)mb * R * K_;
                if (v == 0) {          /* current: per row, vle64 of slabs + vsse64 strided store */
                    for (int r = 0; r < R; r++)
                        for (int s = 0; s < ksl;) {
                            size_t vl = __riscv_vsetvl_e64m4(ksl - s);
                            vuint64m4_t vv = __riscv_vle64_v_u64m4((const uint64_t *)(xm + (size_t)r * K_ + (size_t)s * 8), vl);
                            __riscv_vsse64_v_u64m4((uint64_t *)(dm + (size_t)s * dstr + r * 8), (ptrdiff_t)dstr, vv, vl);
                            s += (int)vl;
                        }
                } else if (v == 1) {   /* per slab: vlse64 down the R rows (stride K), one unit-stride store */
                    const size_t vl = __riscv_vsetvl_e64m4(R);
                    for (int s = 0; s < ksl; s++) {
                        vuint64m4_t vv = __riscv_vlse64_v_u64m4((const uint64_t *)(xm + (size_t)s * 8), (ptrdiff_t)K_, vl);
                        __riscv_vse64_v_u64m4((uint64_t *)(dm + (size_t)s * dstr), vv, vl);
                    }
                } else if (v == 2) {   /* 8 slabs x 4 rows per strided segment load (fields = slabs, m1 x 8), one tile store each */
                    const size_t vl = __riscv_vsetvl_e64m1(4);
                    int s = 0;
                    for (; s + 8 <= ksl; s += 8)
                        for (int q = 0; q < R / 4; q++) {
                            vuint64m1x8_t t = __riscv_vlsseg8e64_v_u64m1x8((const uint64_t *)(xm + (size_t)q * 4 * K_ + (size_t)s * 8), (ptrdiff_t)K_, vl);
                            int8_t *o = dm + (size_t)s * dstr + q * 32;
                            __riscv_vse64_v_u64m1((uint64_t *)(o + 0 * dstr), __riscv_vget_v_u64m1x8_u64m1(t, 0), vl);
                            __riscv_vse64_v_u64m1((uint64_t *)(o + 1 * dstr), __riscv_vget_v_u64m1x8_u64m1(t, 1), vl);
                            __riscv_vse64_v_u64m1((uint64_t *)(o + 2 * dstr), __riscv_vget_v_u64m1x8_u64m1(t, 2), vl);
                            __riscv_vse64_v_u64m1((uint64_t *)(o + 3 * dstr), __riscv_vget_v_u64m1x8_u64m1(t, 3), vl);
                            __riscv_vse64_v_u64m1((uint64_t *)(o + 4 * dstr), __riscv_vget_v_u64m1x8_u64m1(t, 4), vl);
                            __riscv_vse64_v_u64m1((uint64_t *)(o + 5 * dstr), __riscv_vget_v_u64m1x8_u64m1(t, 5), vl);
                            __riscv_vse64_v_u64m1((uint64_t *)(o + 6 * dstr), __riscv_vget_v_u64m1x8_u64m1(t, 6), vl);
                            __riscv_vse64_v_u64m1((uint64_t *)(o + 7 * dstr), __riscv_vget_v_u64m1x8_u64m1(t, 7), vl);
                        }
                    for (; s < ksl; s++) {
                        const size_t v4 = __riscv_vsetvl_e64m4(R);
                        __riscv_vse64_v_u64m4((uint64_t *)(dm + (size_t)s * dstr),
                                              __riscv_vlse64_v_u64m4((const uint64_t *)(xm + (size_t)s * 8), (ptrdiff_t)K_, v4), v4);
                    }
                } else if (v == 3) {   /* scalar 64-bit moves */
                    for (int r = 0; r < R; r++) {
                        const uint64_t *sp = (const uint64_t *)(xm + (size_t)r * K_);
                        for (int s = 0; s < ksl; s++) *(uint64_t *)(dm + (size_t)s * dstr + r * 8) = sp[s];
                    }
                }
            }
            const double dt = now() - t0;
            if (dt < best) best = dt;
        }
        if (v == 0) memcpy(ref, d, (size_t)nmb * R * K_);
        const int ok = !memcmp(ref, d, (size_t)nmb * R * K_);
        memset(d, 0, (size_t)nmb * R * K_);
        printf("PACK M %d K %d rows/block %d variant %d: %.3f ms  %.2f GB/s  %s\n", M_, K_, R, v, best * 1e3,
               (double)nmb * R * K_ / best * 1e-9, ok ? "same-as-v0" : "DIFFERENT");
    }
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc >= 2 && !strcmp(argv[1], "check")) return check27();
    if (argc >= 3 && !strcmp(argv[1], "issue")) { issue(atoi(argv[2])); return 0; }
    if (argc >= 6 && !strcmp(argv[1], "pack")) { pack_test(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5])); return 0; }
    if (argc < 8) { fprintf(stderr, "usage: see source\n"); return 2; }
    char *s = argv[2];
    for (nthr = 0; s && *s && nthr < 16;) { cpus[nthr++] = (int)strtol(s, &s, 10); if (*s == ',') s++; }
    KERN = atoi(argv[3]); VAR = atoi(argv[4]); M = atoi(argv[5]); K = atoi(argv[6]); N = atoi(argv[7]);
    if (argc > 8) REPS = atoi(argv[8]);
    if (argc > 9) KCKB = atoi(argv[9]);
    MB = KERN == 34 ? 3 : KERN == 43 ? 4 : 2;
    NB = KERN == 43 ? 3 : (KERN == 26 || KERN == 27) ? 6 : 4;
    ks = (K + TK - 1) / TK;
    mblk = (M + MB * TM - 1) / (MB * TM);
    nblk = (N + NB * TN - 1) / (NB * TN);
    const size_t asz = (size_t)mblk * ks * MB * TT, bsz = (size_t)nblk * ks * NB * TT;
    A = aligned_alloc(4096, asz + 4096); B = aligned_alloc(4096, bsz + 4096);
    for (size_t i = 0; i < asz; i++) A[i] = (int8_t)(i * 13 + 1);
    for (size_t i = 0; i < bsz; i++) B[i] = (int8_t)(i * 7 + 3);
    pthread_t th[16];
    for (int t = 0; t < nthr; t++) pthread_create(&th[t], NULL, worker, (void *)(intptr_t)t);
    double sum = 0;
    for (int t = 0; t < nthr; t++) { pthread_join(th[t], NULL); sum += res[t]; }
    printf("XB kern %d var %d M %d K %d N %d threads %d: per-core MAC/ns", KERN, VAR, M, K, N, nthr);
    for (int t = 0; t < nthr; t++) printf(" %.1f", res[t]);
    printf("  mean %.1f\n", sum / nthr);
    return 0;
}
