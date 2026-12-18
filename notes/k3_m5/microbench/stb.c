/* stb (k3_m5): A100 / X100 cost of storing one s8 conv m-tile result ([4 nt][8 rows][8 B] = 256 B on the A100, held in
 * registers) to its destinations: S0 vse8 256 B unit-stride (floor), S1 vse8 to a stack buffer + 32 scalar 8-byte
 * copies (current), S2 4 x vsse64 (8 rows at stride LD), S3 2 x vsseg2e64 unit-stride (consumer slab = 2 n-tiles),
 * S4 2 x vssseg2e64 stride 8 masked (stride-2 consumer plane), S5 4 x masked vsse64. Placed with mb_placement. */
#define _GNU_SOURCE
#include <riscv_vector.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "mb_placement.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
__attribute__((noinline)) static void bench(int cpu, long LD)
{
    const int vb = (int)__riscv_vlenb();
    printf("placed vlenb %d\n", vb);
    uint8_t *dst = aligned_alloc(64, 1 << 22), *src = aligned_alloc(64, 1024), *hb = aligned_alloc(64, 1024);
    memset(dst, 0, 1 << 22);
    for (int i = 0; i < 1024; i++) src[i] = (uint8_t)i;
    __asm__ volatile("vsetvli t0, zero, e8, m2, ta, ma\n\t vle8.v v28, (%0)\n\t"
                     "vsetvli t0, zero, e64, m1, ta, ma\n\t vid.v v1\n\t vand.vi v1, v1, 1\n\t vmseq.vi v0, v1, 0" :: "r"(src) : "t0", "v0", "v1", "v28", "v29");
    const long R = 20000, span = 16 * LD;
    const char *nm[] = {"vse8_256", "stack+scalar", "4x_vsse64", "2x_vsseg2e64", "2x_vssseg2e64_m", "4x_vsse64_m"};
    for (int S = 0; S < 6; S++) {
        double t0 = now();
        for (long r = 0; r < R; r++) {
            uint8_t *o = dst + (r % 256) * span;
            switch (S) {
            case 0: __asm__ volatile("vsetvli t0, zero, e8, m2, ta, ma\n\t vse8.v v28, (%0)" :: "r"(o) : "t0", "memory"); break;
            case 1:
                __asm__ volatile("vsetvli t0, zero, e8, m2, ta, ma\n\t vse8.v v28, (%0)" :: "r"(hb) : "t0", "memory");
                for (int rr = 0; rr < 8; rr++) for (int nt = 0; nt < 4; nt++) memcpy(o + rr * LD + nt * 8, hb + nt * 64 + rr * 8, 8);
                break;
            case 2:
                __asm__ volatile("vsetivli t0, 8, e64, m1, ta, ma\n\t vsse64.v v28, (%0), %1\n\t add t1, %0, 8\n\t vsse64.v v29, (t1), %1\n\t"
                                 "vslidedown.vi v2, v28, 8\n\t add t1, %0, 16\n\t vsse64.v v2, (t1), %1\n\t vslidedown.vi v3, v29, 8\n\t add t1, %0, 24\n\t vsse64.v v3, (t1), %1"
                                 :: "r"(o), "r"(LD) : "t0", "t1", "v2", "v3", "memory");
                break;
            case 3:
                __asm__ volatile("vsetivli t0, 8, e64, m1, ta, ma\n\t vmv1r.v v4, v28\n\t vslidedown.vi v5, v28, 8\n\t vsseg2e64.v v4, (%0)\n\t"
                                 "vmv1r.v v6, v29\n\t vslidedown.vi v7, v29, 8\n\t add t1, %0, 128\n\t vsseg2e64.v v6, (t1)"
                                 :: "r"(o) : "t0", "t1", "v4", "v5", "v6", "v7", "memory");
                break;
            case 4:
                __asm__ volatile("vsetivli t0, 8, e64, m1, ta, ma\n\t vmv1r.v v4, v28\n\t vslidedown.vi v5, v28, 8\n\t vssseg2e64.v v4, (%0), %1, v0.t\n\t"
                                 "vmv1r.v v6, v29\n\t vslidedown.vi v7, v29, 8\n\t add t1, %0, 128\n\t vssseg2e64.v v6, (t1), %1, v0.t"
                                 :: "r"(o), "r"(8L) : "t0", "t1", "v4", "v5", "v6", "v7", "memory");
                break;
            default:
                __asm__ volatile("vsetivli t0, 8, e64, m1, ta, ma\n\t vsse64.v v28, (%0), %1, v0.t\n\t add t1, %0, 8\n\t vsse64.v v29, (t1), %1, v0.t\n\t"
                                 "vslidedown.vi v2, v28, 8\n\t add t1, %0, 16\n\t vsse64.v v2, (t1), %1, v0.t\n\t vslidedown.vi v3, v29, 8\n\t add t1, %0, 24\n\t vsse64.v v3, (t1), %1, v0.t"
                                 :: "r"(o), "r"(LD) : "t0", "t1", "v2", "v3", "memory");
            }
        }
        const double t = (now() - t0) / R;
        printf("STB cpu %d vlenb %d LD %ld %-16s ns_per_mtile %7.1f\n", cpu, vb, LD, nm[S], t);
    }
}
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const int cpu = atoi(argv[1]);
    printf("start\n");
    if (mb_place_current_thread(cpu)) { printf("place failed\n"); return 1; }
    bench(cpu, atol(argv[2]));
    return 0;
}
