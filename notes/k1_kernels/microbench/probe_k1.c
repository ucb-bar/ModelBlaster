/* probe_k1.c (k1_kernels): what the SpaceMiT K1 X60 IME implements, compared with the K3 (k3_dconv imeprobe):
 *  1. SIGILL test (forked child) of vmadot / vmadotu / vmadotsu / vmadotus (f7 0x71, f3 3/0/2/1), the sliding
 *     vmadot1 / vmadot2 / vmadot3 (f7 0x73: f3 3, f3 7, f3 3 with odd vs1, as on the K3), vfwmadot (f7 0x4f, f3 4)
 *     and an RVV e16 fp op (Zvfh), per cpu.
 *  2. vmadot / slide semantics: single-hot scans of A (vs1|vs1+1, 8 rows of 8 int8 at VLEN 256) against
 *     C[i][j] += sum_k A[(i+s)*8+k] * B[j*8+k].
 *  3. throughput (8 independent accumulator pairs) of each implemented form.
 *  4. misaligned vse32 / vsse32 (forked; SIGBUS/SIGSEGV reported) and their cost vs aligned.
 *  5. 256-entry int8 LUT costs: vrgather.vv e8m8 vs vluxei8 m8, ns per element. */
#define _GNU_SOURCE
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <riscv_vector.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); if (sched_setaffinity(0, sizeof s, &s)) { perror("affinity"); exit(2); } }
#define W(f3, f7, vd, vs1, vs2) ".word " #f7 "<<25 | " #vs2 "<<20 | " #vs1 "<<15 | " #f3 "<<12 | " #vd "<<7 | 0x2b\n"
static int8_t A8[64] __attribute__((aligned(64))), B8[32] __attribute__((aligned(64)));
static int32_t C0[16] __attribute__((aligned(64))), C1[16] __attribute__((aligned(64)));
/* A pair v2|v3, B v4, C pair v8|v9 */
#define PRE "vsetvli t0, zero, e8, m1, ta, ma\n vle8.v v2, (%[a])\n addi t1, %[a], 32\n vle8.v v3, (t1)\n vle8.v v4, (%[b])\n" \
            "vle8.v v8, (%[ci])\n addi t1, %[ci], 32\n vle8.v v9, (t1)\n"
#define POST "vse8.v v8, (%[co])\n addi t1, %[co], 32\n vse8.v v9, (t1)\n"
#define RUN(INS) __asm__ volatile(PRE INS POST : : [a] "r"(A8), [b] "r"(B8), [ci] "r"(C0), [co] "r"(C1) : "t0", "t1", "memory", "v2", "v3", "v4", "v8", "v9")
/* odd-vs1 form for vmadot3 hypothesis: A pair v3|v4? use v3 as vs1 with A loaded in v3|v4, B in v6 */
#define PRE3 "vsetvli t0, zero, e8, m1, ta, ma\n vle8.v v3, (%[a])\n addi t1, %[a], 32\n vle8.v v4, (t1)\n vle8.v v6, (%[b])\n" \
             "vle8.v v8, (%[ci])\n addi t1, %[ci], 32\n vle8.v v9, (t1)\n"
#define RUN3(INS) __asm__ volatile(PRE3 INS POST : : [a] "r"(A8), [b] "r"(B8), [ci] "r"(C0), [co] "r"(C1) : "t0", "t1", "memory", "v3", "v4", "v6", "v8", "v9")
static void ins(int k)
{
    switch (k) {
    case 0: RUN(W(3, 0x71, 8, 2, 4)); break;   /* vmadot */
    case 1: RUN(W(0, 0x71, 8, 2, 4)); break;   /* vmadotu */
    case 2: RUN(W(2, 0x71, 8, 2, 4)); break;   /* vmadotsu */
    case 3: RUN(W(1, 0x71, 8, 2, 4)); break;   /* vmadotus */
    case 4: RUN(W(3, 0x73, 8, 2, 4)); break;   /* vmadot1 */
    case 5: RUN(W(7, 0x73, 8, 2, 4)); break;   /* vmadot2 */
    case 6: RUN3(W(3, 0x73, 8, 3, 6)); break;  /* vmadot3 (odd vs1) */
    case 7: __asm__ volatile("vsetvli t0, zero, e16, m1, ta, ma\n" PRE W(4, 0x4f, 8, 2, 4) POST : : [a] "r"(A8), [b] "r"(B8), [ci] "r"(C0), [co] "r"(C1) : "t0", "t1", "memory", "v2", "v3", "v4", "v8", "v9"); break; /* vfwmadot */
    case 8: { _Float16 x[16] = {1}, y[16] = {2}; vfloat16m1_t a = __riscv_vle16_v_f16m1(x, 16); a = __riscv_vfadd_vv_f16m1(a, __riscv_vle16_v_f16m1(y, 16), 16); __riscv_vse16_v_f16m1(x, a, 16); if ((float)x[0] != 3.0f) _exit(3); } break;
    }
}
static const char *iname[] = {"vmadot", "vmadotu", "vmadotsu", "vmadotus", "vmadot1", "vmadot2", "vmadot3(odd vs1)", "vfwmadot", "zvfh vfadd.e16"};
static int try_child(void (*f)(int), int k)
{
    pid_t p = fork();
    if (p == 0) { f(k); _exit(0); }
    int st; waitpid(p, &st, 0);
    if (WIFSIGNALED(st)) return -WTERMSIG(st);
    return WEXITSTATUS(st);
}
/* misaligned stores */
static uint8_t buf[1 << 16] __attribute__((aligned(64)));
static void mis(int k)
{
    vint32m1_t v = __riscv_vmv_v_x_i32m1(0x01020304, 4);
    if (k == 0) __riscv_vse32_v_i32m1((int32_t *)(buf + 1), v, 4);
    if (k == 1) __riscv_vsse32_v_i32m1((int32_t *)(buf + 1), 25, v, 4);
    if (k == 2) { vint32m1_t r = __riscv_vle32_v_i32m1((int32_t *)(buf + 3), 4); __riscv_vse32_v_i32m1((int32_t *)buf, r, 4); }
}
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int cpu = argc > 1 ? atoi(argv[1]) : 0;
    pin(cpu);
    size_t vb; __asm__ volatile("csrr %0, vlenb" : "=r"(vb));
    printf("== probe_k1 cpu %d vlenb %zu\n", cpu, vb);
    int ok[9];
    for (int k = 0; k < 9; k++) { int r = try_child(ins, k); ok[k] = (r == 0); printf("INSN %-18s %s (%d)\n", iname[k], r == 0 ? "OK" : (r == -SIGILL ? "SIGILL" : "FAIL"), r); }
    /* semantics: single-hot A scans */
    if (ok[0]) {
        for (int s = 0; s < 4; s++) {
            int kk = s == 0 ? 0 : 3 + s; if (!ok[kk]) continue;
            int bad = 0;
            for (int e = 0; e < 64; e++) {
                memset(A8, 0, 64); memset(C0, 0, 64); for (int j = 0; j < 32; j++) B8[j] = (int8_t)(1 + j % 8 + 8 * (j / 8)); /* distinct per (j,k) */
                A8[e] = 1; ins(kk);
                int row = e / 8 - s, k = e % 8;
                for (int c = 0; c < 16; c++) { int i = c / 4, j = c % 4; int want = (row == i) ? B8[j * 8 + k] : 0; if (C1[c] != want) bad++; }
            }
            /* random trial incl. accumulation */
            uint64_t r = 88172645463325252ull; int badr = 0;
            for (int t = 0; t < 200; t++) {
                for (int j = 0; j < 64; j++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; A8[j] = (int8_t)r; }
                for (int j = 0; j < 32; j++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; B8[j] = (int8_t)r; }
                for (int j = 0; j < 16; j++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; C0[j] = (int32_t)(r & 0xfffff) - 0x80000; }
                ins(kk);
                for (int c = 0; c < 16; c++) { int i = c / 4, j = c % 4; int32_t want = C0[c]; for (int q = 0; q < 8; q++) want += A8[(i + s) * 8 + q] * B8[j * 8 + q]; if (C1[c] != want) badr++; }
            }
            printf("SEM slide %d (%s): single-hot mismatches %d / 1024, random mismatches %d / 3200\n", s, iname[kk], bad, badr);
        }
    }
    /* throughput */
    const long R = 1 << 20;
#define TP(name, I0, I1, I2, I3, I4, I5, I6, I7) do { double t0 = now(); \
    for (long q = 0; q < R; q++) __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n" I0 I1 I2 I3 I4 I5 I6 I7 ::: "t0", "v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23"); \
    double t = (now() - t0) / R / 8 * 1e9; printf("TPUT %-10s %.3f ns/insn  %.1f GMAC/s\n", name, t, 128.0 / t); } while (0)
    __asm__ volatile("vsetvli t0, zero, e8, m1, ta, ma\n vmv.v.i v2, 1\n vmv.v.i v3, 1\n vmv.v.i v4, 1\n vmv.v.i v5, 1\n vmv.v.i v6, 1\n vmv.v.i v7, 1" ::: "t0", "v2", "v3", "v4", "v5", "v6", "v7");
    if (ok[0]) TP("vmadot8", W(3,0x71,8,2,4), W(3,0x71,10,2,5), W(3,0x71,12,2,6), W(3,0x71,14,2,7), W(3,0x71,16,2,4), W(3,0x71,18,2,5), W(3,0x71,20,2,6), W(3,0x71,22,2,7));
    if (ok[0]) TP("vmadot4", W(3,0x71,8,2,4), W(3,0x71,10,2,5), W(3,0x71,12,2,6), W(3,0x71,14,2,7), W(3,0x71,8,2,4), W(3,0x71,10,2,5), W(3,0x71,12,2,6), W(3,0x71,14,2,7));
    if (ok[0]) TP("vmadot2acc", W(3,0x71,8,2,4), W(3,0x71,10,2,5), W(3,0x71,8,2,6), W(3,0x71,10,2,7), W(3,0x71,8,2,4), W(3,0x71,10,2,5), W(3,0x71,8,2,6), W(3,0x71,10,2,7));
    if (ok[4]) TP("vmadot1", W(3,0x73,8,2,4), W(3,0x73,10,2,5), W(3,0x73,12,2,6), W(3,0x73,14,2,7), W(3,0x73,16,2,4), W(3,0x73,18,2,5), W(3,0x73,20,2,6), W(3,0x73,22,2,7));
    if (ok[5]) TP("vmadot2", W(7,0x73,8,2,4), W(7,0x73,10,2,5), W(7,0x73,12,2,6), W(7,0x73,14,2,7), W(7,0x73,16,2,4), W(7,0x73,18,2,5), W(7,0x73,20,2,6), W(7,0x73,22,2,7));
    /* loads + vmadot: 8x16 tile per slab (2 A + 4 B loads, 8 vmadot), L1-resident operands */
    {
        static int8_t L[4096] __attribute__((aligned(64)));
        if (ok[0]) {
            double t0 = now(); long RR = 1 << 18;
            for (long q = 0; q < RR; q++) __asm__ volatile(
                "vsetvli t0, zero, e8, m1, ta, ma\n mv t1, %[p]\n li t2, 8\n"
                "1: vle8.v v0, (t1)\n addi t3, t1, 32\n vle8.v v1, (t3)\n addi t3, t1, 64\n vle8.v v2, (t3)\n addi t3, t1, 96\n vle8.v v3, (t3)\n"
                "addi t3, t1, 128\n vle8.v v4, (t3)\n addi t3, t1, 160\n vle8.v v5, (t3)\n"
                W(3,0x71,8,0,2) W(3,0x71,10,0,3) W(3,0x71,12,0,4) W(3,0x71,14,0,5) W(3,0x71,16,1,2) W(3,0x71,18,1,3) W(3,0x71,20,1,4) W(3,0x71,22,1,5)
                "addi t1, t1, 192\n addi t2, t2, -1\n bnez t2, 1b\n"
                :: [p] "r"(L) : "t0", "t1", "t2", "t3", "memory", "v0","v1","v2","v3","v4","v5","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23");
            double t = (now() - t0) / RR / 64 * 1e9; printf("TPUT tile8x16_ld6 %.3f ns/vmadot %.1f GMAC/s\n", t, 128.0 / t);
        }
    }
    /* misaligned */
    for (int k = 0; k < 3; k++) { const char *n[] = {"vse32 misaligned", "vsse32 misaligned", "vle32 misaligned"}; int r = try_child(mis, k); printf("MISALIGN %-18s %s (%d)\n", n[k], r == 0 ? "OK" : "FAULT", r); }
    {
        vint32m1_t v = __riscv_vmv_v_x_i32m1(7, 4); long RR = 1 << 20; double t0;
        t0 = now(); for (long q = 0; q < RR; q++) { __riscv_vsse32_v_i32m1((int32_t *)(buf + (q & 1023) * 4), 1600, v, 4); } printf("COST vsse32 aligned  %.2f ns\n", (now() - t0) / RR * 1e9);
        if (try_child(mis, 1) == 0) { t0 = now(); for (long q = 0; q < RR; q++) { __riscv_vsse32_v_i32m1((int32_t *)(buf + 1 + (q & 1023) * 4), 25, v, 4); } printf("COST vsse32 misalign %.2f ns\n", (now() - t0) / RR * 1e9); }
    }
    /* LUT */
    {
        static uint8_t lut[256], in[65536], out[65536];
        for (int i = 0; i < 256; i++) lut[i] = (uint8_t)(i * 7 + 3);
        for (int i = 0; i < 65536; i++) in[i] = (uint8_t)(i * 2654435761u >> 24);
        size_t tvl = __riscv_vsetvl_e8m8(256); vuint8m8_t vl8 = __riscv_vle8_v_u8m8(lut, tvl);
        long RR = 200; double t0 = now();
        for (long q = 0; q < RR; q++) for (int i = 0; i < 65536; i += 256) { vuint8m8_t x = __riscv_vle8_v_u8m8(in + i, 256); __riscv_vse8_v_u8m8(out + i, __riscv_vrgather_vv_u8m8(vl8, x, 256), 256); }
        printf("LUT vrgather.vv e8m8 %.3f ns/elem\n", (now() - t0) / RR / 65536 * 1e9);
        t0 = now();
        for (long q = 0; q < RR; q++) for (int i = 0; i < 65536; i += 256) { vuint8m8_t x = __riscv_vle8_v_u8m8(in + i, 256); __riscv_vse8_v_u8m8(out + i, __riscv_vluxei8_v_u8m8(lut, x, 256), 256); }
        printf("LUT vluxei8 m8      %.3f ns/elem\n", (now() - t0) / RR / 65536 * 1e9);
        t0 = now();
        for (long q = 0; q < RR; q++) for (int i = 0; i < 65536; i += 32) { vuint8m1_t x = __riscv_vle8_v_u8m1(in + i, 32); __riscv_vse8_v_u8m1(out + i, __riscv_vluxei8_v_u8m1(lut, x, 32), 32); }
        printf("LUT vluxei8 m1      %.3f ns/elem\n", (now() - t0) / RR / 65536 * 1e9);
        t0 = now();
        for (long q = 0; q < RR; q++) for (int i = 0; i < 65536; i++) out[i] = lut[in[i]];
        printf("LUT scalar          %.3f ns/elem\n", (now() - t0) / RR / 65536 * 1e9);
        t0 = now();
        for (long q = 0; q < RR; q++) memcpy(out, in, 65536);
        printf("memcpy 64KB         %.3f ns/byte\n", (now() - t0) / RR / 65536 * 1e9);
    }
    return 0;
}
