/* agg.c (k3_kernopt9): memory aggressor for the 2+2 student-tail study. agg MB SECONDS [DUTY_PCT]: streams vector loads
 * over a private MB-MiB buffer (1: L2-resident on an X100 cluster, 64: DRAM) for SECONDS, busy DUTY_PCT % of each 1 ms */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <riscv_vector.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv)
{
    const size_t n = (size_t)atoi(argv[1]) << 20;
    const double secs = atof(argv[2]), duty = argc > 3 ? atof(argv[3]) / 100.0 : 1.0;
    uint8_t *b = aligned_alloc(64, n);
    memset(b, 1, n);
    vuint8m8_t acc = __riscv_vmv_v_x_u8m8(0, __riscv_vsetvlmax_e8m8());
    const double t0 = now();
    double bytes = 0;
    size_t o = 0;
    while (now() - t0 < secs) {
        const double s = now();
        while (now() - s < duty * 1e-3) {
            for (int k = 0; k < 64; k++) {
                const size_t vl = __riscv_vsetvlmax_e8m8();
                acc = __riscv_vadd_vv_u8m8(acc, __riscv_vle8_v_u8m8(b + o, vl), vl);
                o += vl; if (o + vl > n) o = 0;
                bytes += vl;
            }
        }
        if (duty < 1.0) { struct timespec ts = {0, (long)((1.0 - duty) * 1e6)}; nanosleep(&ts, NULL); }
    }
    uint8_t sink[256]; __riscv_vse8_v_u8m8(sink, acc, __riscv_vsetvlmax_e8m8());
    printf("AGG MB=%d secs=%.1f duty=%.2f GBps=%.2f sink=%d\n", atoi(argv[1]), secs, duty, bytes / secs / 1e9, sink[0]);
    return 0;
}
