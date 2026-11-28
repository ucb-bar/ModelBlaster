/* smbench CPU MHZ REPS DYN PRE: A100 softmax tile (kern_attn.c smf_tile, copied verbatim with timing knobs) on CLIPSeg
 * geometry (N 485 keys, NKT 64, 2 m-tiles per unit, p16 = 1). PRE 1: the score tiles are re-stored by e32m2 vector
 * stores before each unit (the Q K pass does this in situ); PRE 0: not. Prints ns / unit and cycles / element. */
#define _GNU_SOURCE
#include <math.h>
#include <riscv_vector.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sched.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
__asm__(".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n .set v\\n, \\n\n.endr\n"
        ".macro k3a_vpack0 vd, vs1, vs2\n .word (0x2b | (\\vd<<7) | (0<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x33<<25))\n.endm\n");
#ifndef NOST1
#define NOST1 0
#endif
#ifndef NOPK
#define NOPK 0
#endif
#ifndef NOEXP
#define NOEXP 0
#endif
#ifndef NOP2
#define NOP2 0
#endif
#define SINK(v) __asm__ volatile("" ::"vr"(v))
#if NOST1
#define ST1(p, v, vl) SINK(v)
#else
#define ST1(p, v, vl) __riscv_vse32_v_f32m4(p, v, vl)
#endif
#if NOPK
#define PKX4(D0, H0, D1, H1, D2, H2, D3, H3) do { SINK(H0); SINK(H1); SINK(H2); SINK(H3); } while (0)
#define PK1(D, H) SINK(H)
#else
#define PKX4 PK64X4
#define PK1 PK64
#endif
#include "smf_var.h"
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static int NKT = 64, T2 = 0;
#define T 64
static __attribute__((noinline)) int work(double mhz, long reps, int dyn, int pre);
int main(int argc, char **argv)
{
    int cpu = atoi(argv[1]); double mhz = atof(argv[2]); long reps = atol(argv[3]); int dyn = atoi(argv[4]), pre = atoi(argv[5]);
    if (argc > 7) T2 = atoi(argv[7]);
    if (argc > 6) NKT = atoi(argv[6]);
    if (cpu >= 8) { char b[32]; int fd = open("/proc/set_ai_thread", O_WRONLY); int l = snprintf(b, 32, "%ld\n", (long)syscall(SYS_gettid)); if (fd < 0 || write(fd, b, l) != l) { perror("ai"); exit(2); } close(fd); }
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpu, &cs); if (sched_setaffinity(0, sizeof cs, &cs)) { perror("aff"); exit(3); } sched_yield();
    return work(mhz, reps, dyn, pre);
}
/* the frame (vlenb-sized spill slots) is allocated after the migration to the A100 */
static __attribute__((noinline)) int work(double mhz, long reps, int dyn, int pre)
{
    int32_t *sacc = aligned_alloc(64, sizeof(int32_t) * 2 * NKT * T), *src = aligned_alloc(64, sizeof(int32_t) * 2 * NKT * T);
    float *skp = aligned_alloc(64, sizeof(float) * NKT * T), *mp = aligned_alloc(64, sizeof(float) * NKT * T), *sqp = aligned_alloc(64, 4 * 2 * T);
    float *ppat = aligned_alloc(64, 4 * 2 * T);
    int8_t *ap2 = aligned_alloc(64, 2 * 16 * NKT * 8 + 1024), *ap2lo = ap2 + 16 * NKT * 8;
    for (int i = 0; i < 2 * NKT * T; i++) src[i] = (int32_t)((i * 2654435761u) >> 12) - (1 << 19);
    for (int i = 0; i < NKT * T; i++) { skp[i] = 1e-6f * (1 + i % 7); mp[i] = (i % (NKT * 8)) >= NKT * 8 - 27 ? -INFINITY : 0.0f; }
    for (int i = 0; i < 2 * T; i++) sqp[i] = 0.01f;
    memcpy(sacc, src, sizeof(int32_t) * 2 * NKT * T);
    double tpre = 0, tall = 0;
    for (int pass = 0; pass < 2; pass++) {
        double t0 = now();
        for (long r = 0; r < reps; r++) {
            if (pre) {
                size_t v = __riscv_vsetvl_e32m2(T);
                for (int e = 0; e < 2 * NKT * T; e += T) __riscv_vse32_v_i32m2(sacc + e, __riscv_vle32_v_i32m2(src + e, v), v);
            }
            if (pass)
                for (int i = 0; i < 2; i++) {
                    float *st = (float *)(sacc + (size_t)i * NKT * T);
                    if (dyn) smf_tile(st, skp, mp, 0, NKT * 8 - 27, NKT, sqp, 65535.0f, 1, ap2 + i * 128, ap2lo + i * 128, ppat + i * T, 1, T2);
                    else smf_tile(st, skp, mp, 0, NKT * 8 - 27, NKT, sqp, 65535.0f, 1, ap2 + i * 128, ap2lo + i * 128, ppat + i * T, 0, T2);
                }
        }
        double t = (now() - t0) / reps;
        if (pass) tall = t; else tpre = t;
    }
    unsigned long ck = 0; for (int i = 0; i < 2 * 16 * NKT * 8; i++) ck = ck * 31 + (uint8_t)ap2[i]; for (int i = 0; i < 2 * T; i++) { uint32_t u; memcpy(&u, ppat + i, 4); ck = ck * 31 + u; }
    printf("CK %016lx T2=%d ", ck, T2);
    double ne = 2.0 * NKT * T, ns = (tall - tpre) * 1e9;
    printf("RES smb NOST1=%d NOPK=%d NOEXP=%d NOP2=%d dyn=%d pre=%d cpu=%d: pre %.0f ns, softmax %.0f ns / unit = %.3f cyc/elem (%.0f elems)\n",
           NOST1, NOPK, NOEXP, NOP2, dyn, pre, sched_getcpu(), tpre * 1e9, ns, ns * mhz / 1000.0 / ne, ne);
    return 0;
}
