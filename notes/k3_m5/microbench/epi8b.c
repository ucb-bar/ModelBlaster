/* epi8b (k3_m5): A100 / X100 cost of the s8 conv epilogue pieces on 256 (A100) / 64 (X100) int32 lanes (one m-tile),
 * placed with mb_place_current_thread (A100 cores need it). ns per lane. */
#define _GNU_SOURCE
#include <riscv_vector.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "mb_placement.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
int main(int argc, char **argv)
{
    int cpu = atoi(argv[1]);
    if (mb_place_current_thread(cpu)) { printf("place failed\n"); return 1; }
    const int vb = (int)__riscv_vlenb(), L = vb * 2;    /* lanes: e32 m8 */
    int32_t *acc = aligned_alloc(64, 4096), *mp = aligned_alloc(64, 4096), *rp = aligned_alloc(64, 4096);
    int8_t *lut = aligned_alloc(64, 256), *hb = aligned_alloc(64, 1024);
    for (int i = 0; i < 1024; i++) { acc[i] = (i * 7919) % 200000 - 100000; mp[i] = 1500000000 + i; rp[i] = 9 + i % 3; }
    for (int i = 0; i < 256; i++) lut[i] = (int8_t)(255 - i);
    __asm__ volatile("csrwi vxrm, 0");
    const long R = 20000;
    const char *nm[] = {"full", "nolut", "mul_shift", "narrow", "gather_vluxei8", "vrgather_reg", "scalar_lut", "pat_loads", "vsetvli_x6"};
    for (int V = 0; V < 9; V++) {
        double t0 = now();
        for (long r = 0; r < R; r++) {
            switch (V) {
            case 0: case 1:
                __asm__ volatile("vsetvli t0, zero, e32, m8, ta, ma\n\t vle32.v v8, (%[a])\n\t"
                                 "vle32.v v24, (%[mp])\n\t vsmul.vv v8, v8, v24\n\t vle32.v v24, (%[rp])\n\t vssra.vv v8, v8, v24\n\t"
                                 "vmax.vx v8, v8, %[mn]\n\t vmin.vx v8, v8, %[mx]\n\t"
                                 "vsetvli t0, zero, e16, m4, ta, ma\n\t vncvt.x.x.w v24, v8\n\t"
                                 "vsetvli t0, zero, e8, m2, ta, ma\n\t vncvt.x.x.w v28, v24\n\t"
                                 "beqz %[lut], 1f\n\t vxor.vx v30, v28, %[x80]\n\t vluxei8.v v28, (%[lut]), v30\n\t 1:\n\t vse8.v v28, (%[hb])"
                                 :: [a] "r"(acc), [mp] "r"(mp), [rp] "r"(rp), [mn] "r"(-128L), [mx] "r"(127L), [lut] "r"(V ? NULL : lut),
                                    [x80] "r"(0x80L), [hb] "r"(hb) : "t0", "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                                    "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
                break;
            case 2:
                __asm__ volatile("vsetvli t0, zero, e32, m8, ta, ma\n\t vle32.v v8, (%[a])\n\t vle32.v v16, (%[mp])\n\t vle32.v v24, (%[rp])\n\t"
                                 "vsmul.vv v8, v8, v16\n\t vssra.vv v8, v8, v24\n\t vse32.v v8, (%[a2])"
                                 :: [a] "r"(acc), [mp] "r"(mp), [rp] "r"(rp), [a2] "r"(acc + 1024 / 4 * 0 + 512)
                                 : "t0", "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
                break;
            case 3:
                __asm__ volatile("vsetvli t0, zero, e32, m8, ta, ma\n\t vle32.v v8, (%[a])\n\t"
                                 "vsetvli t0, zero, e16, m4, ta, ma\n\t vncvt.x.x.w v24, v8\n\t"
                                 "vsetvli t0, zero, e8, m2, ta, ma\n\t vncvt.x.x.w v28, v24\n\t vse8.v v28, (%[hb])"
                                 :: [a] "r"(acc), [hb] "r"(hb) : "t0", "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v24", "v25", "v26", "v27", "v28", "v29");
                break;
            case 4:
                __asm__ volatile("vsetvli t0, zero, e8, m2, ta, ma\n\t vle8.v v30, (%[hb])\n\t vluxei8.v v28, (%[lut]), v30\n\t vse8.v v28, (%[o])"
                                 :: [hb] "r"(hb), [lut] "r"(lut), [o] "r"(hb + 512) : "t0", "memory", "v28", "v29", "v30", "v31");
                break;
            case 5:
                __asm__ volatile("vsetvli t0, zero, e8, m2, ta, ma\n\t vle8.v v30, (%[hb])\n\t vle8.v v20, (%[lut])\n\t vrgather.vv v28, v20, v30\n\t vse8.v v28, (%[o])"
                                 :: [hb] "r"(hb), [lut] "r"(lut), [o] "r"(hb + 512) : "t0", "memory", "v20", "v21", "v28", "v29", "v30", "v31");
                break;
            case 6:
                for (int i = 0; i < L; i += 4) { hb[512 + i] = lut[(uint8_t)hb[i]]; hb[513 + i] = lut[(uint8_t)hb[i + 1]];
                    hb[514 + i] = lut[(uint8_t)hb[i + 2]]; hb[515 + i] = lut[(uint8_t)hb[i + 3]]; }
                __asm__ volatile("" ::: "memory");
                break;
            case 7:
                __asm__ volatile("vsetvli t0, zero, e32, m8, ta, ma\n\t vle32.v v8, (%[a])\n\t vle32.v v16, (%[mp])\n\t vle32.v v24, (%[rp])"
                                 :: [a] "r"(acc), [mp] "r"(mp), [rp] "r"(rp) : "t0", "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
                break;
            default:
                __asm__ volatile("vsetvli t0, zero, e32, m8, ta, ma\n\t vsetvli t0, zero, e16, m4, ta, ma\n\t vsetvli t0, zero, e8, m2, ta, ma\n\t"
                                 "vsetvli t0, zero, e32, m8, ta, ma\n\t vsetvli t0, zero, e16, m4, ta, ma\n\t vsetvli t0, zero, e8, m2, ta, ma" ::: "t0");
            }
        }
        double t = (now() - t0) / R;
        printf("EPI8B cpu %d vlenb %d lanes %d %-14s ns_per_mtile %8.1f ns_per_lane %.3f\n", cpu, vb, L, nm[V], t, t / L);
    }
    return 0;
}
