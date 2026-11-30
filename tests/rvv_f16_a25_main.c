/* Exhaustive / randomised byte-exact gate for the A25 rvv_f16 curated kernels.
 * Built by tests/test_rvv_f16_a25_kernels.py: ref_* are the KernelSpec
 * reference_impls (compiled with -ffp-contract=off, so they perform the
 * golden's separately rounded operations), kernel_* the curated files.
 * Runs on spike + pk. Prints one "RESULT <test> mismatches=<k> total=<t>
 * nan_both=<m>" line per test and writes outputs for the host golden check
 * into the directory given as argv[1]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "params.h"

#define DECL(op, args) void kernel_##op args; void ref_kernel_##op args;
DECL(cast_i8_to_f16, (const int8_t *, _Float16 *, int, float))
DECL(cast_f16_to_i8, (const _Float16 *, int8_t *, int, float))
DECL(relu6_f16, (const _Float16 *, _Float16 *, int))
DECL(silu_f16, (const _Float16 *, _Float16 *, int))
DECL(add_s8, (const int8_t *, const int8_t *, int8_t *, int, float, float, float, int, int))
DECL(upsample_nearest_f16, (const _Float16 *, _Float16 *, int, int, int, int, int))
DECL(conv2d_s8_pc, (const int8_t *, const int8_t *, const int32_t *, int8_t *, int, int, int, int, int,
                    int, int, int, int, int, int, int, int, int, const int32_t *, const int32_t *, int, int))
DECL(depthwise_conv2d_s8_pc, (const int8_t *, const int8_t *, const int32_t *, int8_t *, int, int, int, int,
                              int, int, int, int, int, int, int, int, int, const int32_t *, const int32_t *, int, int))
DECL(conv2d_f16, (const _Float16 *, const _Float16 *, const _Float16 *, _Float16 *, int, int, int, int, int,
                  int, int, int, int, int, int, int, int))
DECL(depthwise_conv2d_f16, (const _Float16 *, const _Float16 *, const _Float16 *, _Float16 *, int, int, int, int, int,
                            int, int, int, int, int, int))
DECL(add_f16, (const _Float16 *, const _Float16 *, _Float16 *, int))
DECL(relu_f16, (const _Float16 *, _Float16 *, int))
void kernel_cast_i8_to_f16_rvv(const int8_t *, _Float16 *, int, float);
void kernel_add_s8_int(const int8_t *, const int8_t *, int8_t *, int, float, float, float, int, int);
void kernel_conv2d_s8_pc_ihwoc(const int8_t *, const int8_t *, const int32_t *, int8_t *, int, int, int, int, int,
                               int, int, int, int, int, int, int, int, int, const int32_t *, const int32_t *, int, int);
DECL(depthwise_conv2d_s8, (const int8_t *, const int8_t *, const int32_t *, int8_t *, int, int, int, int,
                           int, int, int, int, int, int, int, int, int, int, int, int, int))
void kernel_conv2d_f16_ow(const _Float16 *, const _Float16 *, const _Float16 *, _Float16 *, int, int, int, int, int,
                          int, int, int, int, int, int, int, int);
void kernel_depthwise_conv2d_f16_ow(const _Float16 *, const _Float16 *, const _Float16 *, _Float16 *, int, int, int, int,
                                    int, int, int, int, int, int, int);
DECL(relu6_s8, (const int8_t *, int8_t *, int, int))
DECL(maxpool2d_f16, (const _Float16 *, _Float16 *, int, int, int, int, int, int, int, int, int, int, int, int))

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static float rnd_logu(float lo, float hi) {   /* log-uniform-ish */
    float t = (rnd() & 0xFFFFFF) / 16777216.0f;
    float l = lo; while (t > 0.5f && l * 2 < hi) { l *= 2; t -= 0.5f / 24; }
    return l * (1.0f + (rnd() & 0xFFFF) / 65536.0f);
}
static int isnan16(uint16_t b) { return (b & 0x7C00) == 0x7C00 && (b & 0x3FF); }

static long mism, total, nanboth;
static void cmp16(const void *a, const void *b, size_t n) {
    const uint16_t *x = a, *y = b;
    for (size_t i = 0; i < n; i++) {
        total++;
        if (x[i] == y[i]) continue;
        if (isnan16(x[i]) && isnan16(y[i])) { nanboth++; continue; }
        if (mism < 5) printf("  mismatch[%zu]: cur 0x%04x ref 0x%04x\n", i, x[i], y[i]);
        mism++;
    }
}
static void cmp8(const int8_t *x, const int8_t *y, size_t n) {
    for (size_t i = 0; i < n; i++) {
        total++;
        if (x[i] != y[i]) { if (mism < 5) printf("  mismatch[%zu]: cur %d ref %d\n", i, x[i], y[i]); mism++; }
    }
}
static void begin(void) { mism = total = nanboth = 0; }
static void end(const char *t) {
    printf("RESULT %s mismatches=%ld total=%ld nan_both=%ld\n", t, mism, total, nanboth);
    fflush(stdout);
}
static void dump(const char *dir, const char *name, const void *p, size_t bytes) {
    char path[512]; snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb"); if (f) { fwrite(p, 1, bytes, f); fclose(f); }
}

#define NALL 65536
static _Float16 hin[NALL + 64], hc[NALL + 64], hr[NALL + 64];
static int8_t bc[NALL * 4], br[NALL * 4], ba[NALL], bb[NALL];

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    uint16_t *hin_u = (uint16_t *)hin;
    for (int i = 0; i < NALL; i++) hin_u[i] = (uint16_t)i;

    /* ---- silu_f16 / relu6_f16: every fp16 input, plus tails and in-place ---- */
    begin();
    kernel_silu_f16(hin, hc, NALL); ref_kernel_silu_f16(hin, hr, NALL); cmp16(hc, hr, NALL);
    dump(dir, "silu_f16.bin", hc, NALL * 2);
    for (int n = 0; n < 300; n++) {
        kernel_silu_f16(hin + 1 + n * 37, hc, n); ref_kernel_silu_f16(hin + 1 + n * 37, hr, n); cmp16(hc, hr, n);
    }
    /* in place */
    memcpy(hc, hin, NALL * 2); kernel_silu_f16(hc, hc, NALL);
    ref_kernel_silu_f16(hin, hr, NALL); cmp16(hc, hr, NALL);
    end("silu_f16");

    begin();
    kernel_relu6_f16(hin, hc, NALL); ref_kernel_relu6_f16(hin, hr, NALL); cmp16(hc, hr, NALL);
    dump(dir, "relu6_f16.bin", hc, NALL * 2);
    for (int n = 0; n < 300; n++) {
        kernel_relu6_f16(hin + 3 + n * 41, hc, n); ref_kernel_relu6_f16(hin + 3 + n * 41, hr, n); cmp16(hc, hr, n);
    }
    ref_kernel_relu6_f16(hin, hr, NALL);
    memcpy(hc, hin, NALL * 2); kernel_relu6_f16(hc, hc, NALL); cmp16(hc, hr, NALL);
    end("relu6_f16");

    /* ---- cast_i8_to_f16: all 256 int8 values x scales ---- */
    {
        int8_t in[256 * 3 + 7];
        for (int i = 0; i < (int)sizeof in; i++) in[i] = (int8_t)(i * 7 + 3);
        float scales[N_I2F + 200];
        for (int k = 0; k < N_I2F; k++) scales[k] = I2F_SCALES[k];
        for (int k = 0; k < 200; k++) scales[N_I2F + k] = rnd_logu(1e-6f, 64.0f);
        begin();
        for (int k = 0; k < N_I2F + 200; k++) {
            for (int off = 0; off < 3; off++) {
                int n = 256 * 3 + 4 - off;
                kernel_cast_i8_to_f16(in + off, hc, n, scales[k]);
                ref_kernel_cast_i8_to_f16(in + off, hr, n, scales[k]);
                cmp16(hc, hr, n);
            }
        }
        for (int n = 0; n < 200; n++) {
            kernel_cast_i8_to_f16(in, hc, n, scales[n]); ref_kernel_cast_i8_to_f16(in, hr, n, scales[n]); cmp16(hc, hr, n);
        }
        end("cast_i8_to_f16");
        int8_t all[256]; for (int i = 0; i < 256; i++) all[i] = (int8_t)(i - 128);
        static _Float16 o[256 * (N_I2F + 200)];
        for (int k = 0; k < N_I2F + 200; k++) kernel_cast_i8_to_f16(all, o + 256 * k, 256, scales[k]);
        dump(dir, "cast_i8_to_f16.bin", o, sizeof o);
        dump(dir, "cast_i8_to_f16_scales.bin", scales, sizeof scales);
    }

    /* ---- cast_f16_to_i8: every fp16 input x inv_scales ---- */
    {
        float inv[N_F2I + 40];
        for (int k = 0; k < N_F2I; k++) inv[k] = F2I_INV[k];
        for (int k = 0; k < 40; k++) inv[N_F2I + k] = rnd_logu(1e-3f, 1e5f);
        begin();
        FILE *f = NULL; { char p[512]; snprintf(p, sizeof p, "%s/cast_f16_to_i8.bin", dir); f = fopen(p, "wb"); }
        for (int k = 0; k < N_F2I + 40; k++) {
            kernel_cast_f16_to_i8(hin, bc, NALL, inv[k]);
            ref_kernel_cast_f16_to_i8(hin, br, NALL, inv[k]);
            cmp8(bc, br, NALL);
            if (f) fwrite(bc, 1, NALL, f);
        }
        if (f) fclose(f);
        for (int n = 0; n < 300; n++) {
            kernel_cast_f16_to_i8(hin + 1000 + n, bc, n, inv[n % N_F2I]);
            ref_kernel_cast_f16_to_i8(hin + 1000 + n, br, n, inv[n % N_F2I]);
            cmp8(bc, br, n);
        }
        end("cast_f16_to_i8");
        dump(dir, "cast_f16_to_i8_inv.bin", inv, sizeof inv);
    }

    /* ---- add_s8: every (a, b) pair x scale triples x activation ranges ---- */
    {
        for (int i = 0; i < NALL; i++) { ba[i] = (int8_t)(i & 0xFF); bb[i] = (int8_t)(i >> 8); }
        float tr[N_ADD + 24][3]; int act[N_ADD + 24][2];
        for (int k = 0; k < N_ADD; k++) { tr[k][0] = ADD_P[k][0]; tr[k][1] = ADD_P[k][1]; tr[k][2] = ADD_P[k][2];
                                          act[k][0] = (int)ADD_P[k][3]; act[k][1] = (int)ADD_P[k][4]; }
        for (int k = N_ADD; k < N_ADD + 24; k++) {
            tr[k][0] = rnd_logu(1e-3f, 1.0f); tr[k][1] = rnd_logu(1e-3f, 1.0f); tr[k][2] = rnd_logu(1e-3f, 1.0f);
            act[k][0] = (k & 1) ? 0 : -128; act[k][1] = 127;
        }
        begin();
        FILE *f = NULL; { char p[512]; snprintf(p, sizeof p, "%s/add_s8.bin", dir); f = fopen(p, "wb"); }
        for (int k = 0; k < N_ADD + 24; k++) {
            kernel_add_s8(ba, bb, bc, NALL, tr[k][0], tr[k][1], tr[k][2], act[k][0], act[k][1]);
            ref_kernel_add_s8(ba, bb, br, NALL, tr[k][0], tr[k][1], tr[k][2], act[k][0], act[k][1]);
            cmp8(bc, br, NALL);
            if (f) fwrite(bc, 1, NALL, f);
        }
        if (f) fclose(f);
        for (int n = 0; n < 200; n++) {
            kernel_add_s8(ba + n, bb + 2 * n, bc, n, tr[0][0], tr[0][1], tr[0][2], -128, 127);
            ref_kernel_add_s8(ba + n, bb + 2 * n, br, n, tr[0][0], tr[0][1], tr[0][2], -128, 127);
            cmp8(bc, br, n);
        }
        end("add_s8");
        float trf[N_ADD + 24][5];
        for (int k = 0; k < N_ADD + 24; k++) { trf[k][0] = tr[k][0]; trf[k][1] = tr[k][1]; trf[k][2] = tr[k][2];
                                                trf[k][3] = (float)act[k][0]; trf[k][4] = (float)act[k][1]; }
        dump(dir, "add_s8_params.bin", trf, sizeof trf);
    }

    /* ---- upsample_nearest_f16: IR shapes + random shapes, random bits ---- */
    {
        static _Float16 src[1 << 20], oc[1 << 22], orf[1 << 22];
        uint16_t *su = (uint16_t *)src;
        for (int i = 0; i < (1 << 20); i++) su[i] = (uint16_t)rnd();
        begin();
        for (int k = 0; k < N_UPS + 60; k++) {
            int N, C, IH, IW, s;
            if (k < N_UPS) { N = UPS[k][0]; C = UPS[k][1]; IH = UPS[k][2]; IW = UPS[k][3]; s = UPS[k][4]; }
            else { N = 1 + (rnd() % 2); C = 1 + rnd() % 9; IH = 1 + rnd() % 23; IW = 1 + rnd() % 70; s = 1 + rnd() % 4; }
            if ((long)N * C * IH * IW > (1 << 20) || (long)N * C * IH * IW * s * s > (1 << 22)) continue;
            size_t on = (size_t)N * C * IH * s * IW * s;
            kernel_upsample_nearest_f16(src, oc, N, C, IH, IW, s);
            ref_kernel_upsample_nearest_f16(src, orf, N, C, IH, IW, s);
            cmp16(oc, orf, on);
        }
        end("upsample_nearest_f16");
    }

    /* ---- maxpool2d_f16: spec / yolov8-like / random shapes, specials in data ---- */
    {
        static _Float16 src[1 << 18], oc[1 << 18], orf[1 << 18];
        uint16_t *su = (uint16_t *)src;
        static const uint16_t sp[] = {0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFBFF, 0xFBFF, 0x3C00};
        int shapes[][12] = {   /* N C IH IW KH KW SH SW PH PW DH DW */
            {1, 6, 24, 24, 2, 2, 2, 2, 0, 0, 1, 1}, {1, 8, 16, 16, 2, 2, 2, 2, 1, 1, 3, 3},
            {1, 128, 7, 7, 5, 5, 1, 1, 2, 2, 1, 1}, {1, 128, 10, 10, 5, 5, 1, 1, 2, 2, 1, 1},
            {1, 32, 56, 56, 3, 3, 2, 2, 0, 0, 1, 1}, {1, 16, 13, 13, 3, 3, 2, 2, 1, 1, 1, 1},
        };
        begin();
        for (int k = 0; k < 6 + 150; k++) {
            int s[12];
            if (k < 6) memcpy(s, shapes[k], sizeof s);
            else {
                s[0] = 1; s[1] = 1 + rnd() % 6; s[2] = 1 + rnd() % 20; s[3] = 1 + rnd() % 40;
                s[4] = 1 + rnd() % 5; s[5] = 1 + rnd() % 5; s[6] = 1 + rnd() % 3; s[7] = 1 + rnd() % 3;
                s[8] = rnd() % 3; s[9] = rnd() % 3; s[10] = 1 + rnd() % 2; s[11] = 1 + rnd() % 2;
                if (s[8] > (s[4] - 1) * s[10] / 2 + 1) s[8] = 0;
                if (s[9] > (s[5] - 1) * s[11] / 2 + 1) s[9] = 0;
            }
            int OH = (s[2] + 2 * s[8] - s[10] * (s[4] - 1) - 1) / s[6] + 1;
            int OW = (s[3] + 2 * s[9] - s[11] * (s[5] - 1) - 1) / s[7] + 1;
            if (OH <= 0 || OW <= 0) continue;
            size_t inn = (size_t)s[0] * s[1] * s[2] * s[3], on = (size_t)s[0] * s[1] * OH * OW;
            if (inn > (1 << 18) || on > (1 << 18)) continue;
            for (size_t i = 0; i < inn; i++) {
                uint32_t r = rnd();
                su[i] = (r % 16 == 0) ? sp[(r >> 8) % 9] : (uint16_t)(r >> 4);
            }
            kernel_maxpool2d_f16(src, oc, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]);
            ref_kernel_maxpool2d_f16(src, orf, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]);
            cmp16(oc, orf, on);
        }
        end("maxpool2d_f16");
    }
    /* ---- relu6_s8: every int8 input x qmax ---- */
    {
        static const int qm[] = {-128, -5, 0, 1, 62, 85, 96, 113, 126, 127, 128, 200};
        int8_t in[256 * 2 + 9];
        for (int i = 0; i < (int)sizeof in; i++) in[i] = (int8_t)(i * 5 + 1);
        begin();
        for (int k = 0; k < (int)(sizeof qm / sizeof qm[0]); k++)
            for (int n = 0; n <= (int)sizeof in; n += 7) {
                kernel_relu6_s8(in, bc, n, qm[k]); ref_kernel_relu6_s8(in, br, n, qm[k]); cmp8(bc, br, n);
            }
        end("relu6_s8");
    }
    /* ---- conv2d_s8_pc: yolov8-like and random shapes, per-oc requant ---- */
    {
        static int8_t in[1 << 17], w[1 << 17], oc_[1 << 17], or_[1 << 17];
        static int32_t bias[1024], mult[1024], shift[1024];
        int shapes[][11] = {   /* IC IH IW OC KH KW SH SW PH PW actmin */
            {3, 32, 32, 16, 3, 3, 2, 2, 1, 1, -128}, {256, 7, 7, 80, 3, 3, 1, 1, 1, 1, -128},
            {80, 7, 7, 80, 1, 1, 1, 1, 0, 0, -128}, {64, 14, 14, 64, 3, 3, 1, 1, 1, 1, -128},
            {32, 28, 28, 64, 3, 3, 2, 2, 1, 1, 0}, {16, 20, 20, 33, 1, 1, 1, 1, 0, 0, -128},
            {48, 9, 13, 100, 3, 3, 1, 1, 1, 1, -128}, {8, 11, 11, 7, 5, 5, 2, 2, 2, 2, -128},
        };
        begin();
        for (int k = 0; k < 8 + 60; k++) {
            int s[11];
            if (k < 8) memcpy(s, shapes[k], sizeof s);
            else {
                s[0] = 1 + rnd() % 70; s[1] = 1 + rnd() % 16; s[2] = 1 + rnd() % 16; s[3] = 1 + rnd() % 140;
                s[4] = 1 + 2 * (rnd() % 2); s[5] = s[4]; s[6] = 1 + rnd() % 2; s[7] = s[6];
                s[8] = s[4] / 2; s[9] = s[8]; s[10] = (rnd() & 1) ? 0 : -128;
            }
            int IC = s[0], IH = s[1], IW = s[2], OC = s[3], KH = s[4], KW = s[5];
            int OH = (IH + 2 * s[8] - KH) / s[6] + 1, OW = (IW + 2 * s[9] - KW) / s[7] + 1;
            if (OH <= 0 || OW <= 0) continue;
            if ((long)IC * IH * IW > (1 << 17) || (long)OC * IC * KH * KW > (1 << 17) || (long)OC * OH * OW > (1 << 17)) continue;
            for (int i = 0; i < IC * IH * IW; i++) in[i] = (int8_t)rnd();
            for (int i = 0; i < OC * IC * KH * KW; i++) w[i] = (int8_t)rnd();
            for (int o = 0; o < OC; o++) {
                bias[o] = (int32_t)(rnd() % 200001) - 100000;
                mult[o] = (int32_t)(0x40000000u + (rnd() & 0x3FFFFFFF));
                shift[o] = (int32_t)(rnd() % 16) - 2;   /* -2..13 */
            }
            int oo = (int)(rnd() % 7) - 3;
            kernel_conv2d_s8_pc(in, w, (k & 3) == 3 ? NULL : bias, oc_, 1, IC, IH, IW, OC, KH, KW, s[6], s[7], s[8], s[9],
                                0, 0, oo, mult, shift, s[10], 127);
            ref_kernel_conv2d_s8_pc(in, w, (k & 3) == 3 ? NULL : bias, or_, 1, IC, IH, IW, OC, KH, KW, s[6], s[7], s[8], s[9],
                                    0, 0, oo, mult, shift, s[10], 127);
            cmp8(oc_, or_, (size_t)OC * OH * OW);
        }
        end("conv2d_s8_pc");

        /* depthwise_conv2d_s8_pc: FastDepth shapes (3x3 / 5x5, s1 / s2) + random */
        int dsh[][7] = {  /* C IH IW K S P actmin */
            {32, 112, 112, 3, 1, 1, 0}, {64, 112, 112, 3, 2, 1, 0}, {960, 7, 7, 3, 1, 1, 0},
            {128, 56, 56, 5, 1, 2, -128}, {24, 15, 17, 3, 2, 1, -128}, {7, 9, 9, 5, 2, 2, 0},
        };
        begin();
        for (int k = 0; k < 6 + 80; k++) {
            int C, IH, IW, K, S, P, am;
            if (k < 6) { C = dsh[k][0]; IH = dsh[k][1]; IW = dsh[k][2]; K = dsh[k][3]; S = dsh[k][4]; P = dsh[k][5]; am = dsh[k][6]; }
            else { C = 1 + rnd() % 40; IH = 1 + rnd() % 30; IW = 1 + rnd() % 70; K = 1 + 2 * (rnd() % 3); S = 1 + rnd() % 2;
                   P = rnd() % (K / 2 + 1); am = (rnd() & 1) ? 0 : -128; }
            int OH = (IH + 2 * P - K) / S + 1, OW = (IW + 2 * P - K) / S + 1;
            if (OH <= 0 || OW <= 0) continue;
            if ((long)C * IH * IW > (1 << 17) || (long)C * OH * OW > (1 << 17) || (long)C * K * K > (1 << 17) || C > 1024) {
                if (C * IH * IW > (1 << 17)) { C = (1 << 17) / (IH * IW); if (C < 1) continue; } else continue;
            }
            for (int i = 0; i < C * IH * IW; i++) in[i] = (int8_t)rnd();
            for (int i = 0; i < C * K * K; i++) w[i] = (int8_t)rnd();
            for (int o = 0; o < C; o++) {
                bias[o] = (int32_t)(rnd() % 20001) - 10000;
                mult[o] = (int32_t)(0x40000000u + (rnd() & 0x3FFFFFFF));
                shift[o] = (int32_t)(rnd() % 14) - 2;
            }
            int oo = (int)(rnd() % 5) - 2;
            kernel_depthwise_conv2d_s8_pc(in, w, (k & 3) == 3 ? NULL : bias, oc_, 1, C, IH, IW, K, K, S, S, P, P,
                                          0, 0, oo, mult, shift, am, 127);
            ref_kernel_depthwise_conv2d_s8_pc(in, w, (k & 3) == 3 ? NULL : bias, or_, 1, C, IH, IW, K, K, S, S, P, P,
                                              0, 0, oo, mult, shift, am, 127);
            cmp8(oc_, or_, (size_t)C * OH * OW);
        }
        end("depthwise_conv2d_s8_pc");
    }
    /* ---- existing fp16 kernels the mixed builds run ---- */
    {
        static _Float16 x[1 << 19], wt[1 << 17], bs[2048], o1[1 << 19], o2[1 << 19];
        int cs[][11] = {  /* IC IH IW OC KH KW SH SW PH PW D */
            {80, 56, 56, 16, 1, 1, 1, 1, 0, 0, 1},   /* ow_vec selects oc_blocked (large-plane 1x1) */
            {80, 12, 12, 80, 3, 3, 1, 1, 1, 1, 1},   /* ow_vec selects oc_blocked (3x3, IC 80) */
            {16, 32, 32, 32, 3, 3, 2, 2, 1, 1, 1},   /* ow_vec selects oc_blocked (3x3 s2, IC 16) */
            {32, 64, 64, 1, 1, 1, 1, 1, 0, 0, 1},    /* stays ow_vec (OC 1) */
            {3, 32, 32, 16, 3, 3, 2, 2, 1, 1, 1}, {64, 14, 14, 64, 3, 3, 1, 1, 1, 1, 1},
            {128, 7, 7, 80, 1, 1, 1, 1, 0, 0, 1}, {32, 28, 28, 64, 3, 3, 2, 2, 1, 1, 1},
            {256, 7, 7, 64, 3, 3, 1, 1, 1, 1, 1}, {16, 13, 17, 33, 5, 5, 1, 1, 2, 2, 1},
            {8, 12, 12, 9, 3, 3, 1, 1, 2, 2, 2},
            {64, 28, 28, 80, 3, 3, 1, 1, 1, 1, 1},   /* packed rows, R = 2 at VLEN 256 */
            {7, 9, 9, 5, 3, 3, 1, 1, 1, 1, 1},       /* packed rows, odd OC tail */
            {96, 14, 14, 100, 1, 1, 1, 1, 0, 0, 1},  /* flat 1x1: 6-wide tiles + 4-wide tail */
            {40, 10, 10, 17, 1, 1, 1, 1, 0, 0, 1},
            {128, 14, 14, 40, 3, 3, 2, 2, 1, 1, 1},  /* stride-2 parity-split packed rows (OW 7) */
            {33, 20, 20, 7, 3, 3, 2, 2, 1, 1, 1},    /* stride-2, OW 10, odd OC */
            {8, 12, 12, 3, 5, 5, 2, 2, 2, 2, 1},     /* stride-2 5x5 */
        };
        begin();
        int ncs = (int)(sizeof cs / sizeof cs[0]);
        for (int k = 0; k < ncs + 50; k++) {
            int s[11];
            if (k < ncs) memcpy(s, cs[k], sizeof s);
            else { s[0] = 1 + rnd() % 64; s[1] = 1 + rnd() % 16; s[2] = 1 + rnd() % 16; s[3] = 1 + rnd() % 100;
                   s[4] = 1 + 2 * (rnd() % 2); s[5] = s[4]; s[6] = 1 + rnd() % 2; s[7] = s[6]; s[8] = s[4] / 2; s[9] = s[8]; s[10] = 1; }
            int IC = s[0], IH = s[1], IW = s[2], OC = s[3], KH = s[4], KW = s[5], D = s[10];
            int OH = (IH + 2 * s[8] - D * (KH - 1) - 1) / s[6] + 1, OW = (IW + 2 * s[9] - D * (KW - 1) - 1) / s[7] + 1;
            if (OH <= 0 || OW <= 0) continue;
            if ((long)IC * IH * IW > (1 << 19) || (long)OC * IC * KH * KW > (1 << 17) || (long)OC * OH * OW > (1 << 19)) continue;
            for (int i = 0; i < IC * IH * IW; i++) x[i] = (_Float16)(((int)(rnd() % 4001) - 2000) / 997.0f);
            for (int i = 0; i < OC * IC * KH * KW; i++) wt[i] = (_Float16)(((int)(rnd() % 4001) - 2000) / 3001.0f);
            for (int i = 0; i < OC; i++) bs[i] = (_Float16)(((int)(rnd() % 4001) - 2000) / 1999.0f);
            const _Float16 *bb_ = (k & 3) == 3 ? NULL : bs;
            kernel_conv2d_f16(x, wt, bb_, o1, 1, IC, IH, IW, OC, KH, KW, s[6], s[7], s[8], s[9], D, D);
            ref_kernel_conv2d_f16(x, wt, bb_, o2, 1, IC, IH, IW, OC, KH, KW, s[6], s[7], s[8], s[9], D, D);
            cmp16(o1, o2, (size_t)OC * OH * OW);
            kernel_conv2d_f16_ow(x, wt, bb_, o1, 1, IC, IH, IW, OC, KH, KW, s[6], s[7], s[8], s[9], D, D);
            cmp16(o1, o2, (size_t)OC * OH * OW);
        }
        end("conv2d_f16");
        begin();
        for (int k = 0; k < 140; k++) {
            int C = 1 + rnd() % 200, IH = 1 + rnd() % 30, IW = 1 + rnd() % 30, K = 1 + 2 * (rnd() % 3), S = 1 + rnd() % 2, P = rnd() % (K / 2 + 1);
            if (k >= 60) { S = 1; P = K / 2; }   /* "same" stride-1: packed-rows path of ow_vec */
            if (k == 0) { C = 32; IH = IW = 112; K = 3; S = 1; P = 1; }
            if (k == 1) { C = 960; IH = IW = 7; K = 3; S = 1; P = 1; }
            if (k == 2) { C = 576; IH = IW = 14; K = 3; S = 2; P = 1; }
            if (k == 3) { C = 600; IH = IW = 14; K = 5; S = 1; P = 2; }
            if (k == 4) { C = 160; IH = IW = 28; K = 5; S = 1; P = 2; }
            if (k == 5) { C = 33; IH = 9; IW = 13; K = 5; S = 1; P = 2; }
            if (k == 6) { C = 17; IH = 30; IW = 3; K = 5; S = 1; P = 2; }
            if (k == 7) { C = 5; IH = 2; IW = 1; K = 5; S = 1; P = 2; }
            int OH = (IH + 2 * P - K) / S + 1, OW = (IW + 2 * P - K) / S + 1;
            if (OH <= 0 || OW <= 0 || (long)C * IH * IW > (1 << 17) || C > 2048) continue;
            for (int i = 0; i < C * IH * IW; i++) x[i] = (_Float16)(((int)(rnd() % 4001) - 2000) / 997.0f);
            for (int i = 0; i < C * K * K; i++) wt[i] = (_Float16)(((int)(rnd() % 4001) - 2000) / 3001.0f);
            for (int i = 0; i < C; i++) bs[i] = (_Float16)(((int)(rnd() % 4001) - 2000) / 1999.0f);
            const _Float16 *bb_ = (k & 3) == 3 ? NULL : bs;
            kernel_depthwise_conv2d_f16(x, wt, bb_, o1, 1, C, IH, IW, C, K, K, S, S, P, P);
            ref_kernel_depthwise_conv2d_f16(x, wt, bb_, o2, 1, C, IH, IW, C, K, K, S, S, P, P);
            cmp16(o1, o2, (size_t)C * OH * OW);
            kernel_depthwise_conv2d_f16_ow(x, wt, bb_, o1, 1, C, IH, IW, C, K, K, S, S, P, P);
            cmp16(o1, o2, (size_t)C * OH * OW);
        }
        end("depthwise_conv2d_f16");
        begin();
        for (int n = 0; n < 4000; n += 37) {
            kernel_add_f16(hin + n, hin + 65536 - 4000 - n, hc, 4000 - n / 2);
            ref_kernel_add_f16(hin + n, hin + 65536 - 4000 - n, hr, 4000 - n / 2);
            cmp16(hc, hr, 4000 - n / 2);
        }
        { /* every fp16 a against a fixed set of b */
            for (int j = 0; j < 16; j++) {
                for (int i = 0; i < NALL; i++) hc[i] = hin[(i * 2654435761u + j * 977) & 0xFFFF];
                kernel_add_f16(hin, hc, o1, NALL); ref_kernel_add_f16(hin, hc, o2, NALL); cmp16(o1, o2, NALL);
            }
        }
        end("add_f16");
        begin();
        kernel_relu_f16(hin, hc, NALL); ref_kernel_relu_f16(hin, hr, NALL); cmp16(hc, hr, NALL);
        end("relu_f16");
        begin();
        {
            int8_t in[256 * 3 + 7];
            for (int i = 0; i < (int)sizeof in; i++) in[i] = (int8_t)(i * 7 + 3);
            for (int k = 0; k < N_I2F + 100; k++) {
                float sc = k < N_I2F ? I2F_SCALES[k] : rnd_logu(1e-6f, 64.0f);
                kernel_cast_i8_to_f16_rvv(in, hc, (int)sizeof in - (k % 9), sc);
                ref_kernel_cast_i8_to_f16(in, hr, (int)sizeof in - (k % 9), sc);
                cmp16(hc, hr, sizeof in - (k % 9));
            }
        }
        end("cast_i8_to_f16_rvv");
    }
    /* ---- add_s8 rvv_int_exact: every (a, b) pair x IR, random and tie-heavy scales ---- */
    {
        static const float tie[][3] = {
            {1.0f, 0.5f, 1.0f}, {0.5f, 0.5f, 1.0f}, {0.25f, 0.75f, 0.5f}, {3.0f, 1.0f, 2.0f},
            {0.03125f, 0.015625f, 0.0625f}, {1.0f, 1.0f, 2.0f}, {0.1f, 0.1f, 0.2f}, {0.7f, 0.35f, 0.7f},
            {0.0123f, 0.0123f, 0.0246f}, {1.5f, 0.5f, 1.0f}, {0.2f, 0.6f, 0.4f}, {0.05f, 0.025f, 0.1f},
        };
        int nt = (int)(sizeof tie / sizeof tie[0]);
        begin();
        for (int k = 0; k < N_ADD + nt + 300; k++) {
            float sa, sb, so; int lo = -128, hi = 127;
            if (k < N_ADD) { sa = ADD_P[k][0]; sb = ADD_P[k][1]; so = ADD_P[k][2]; lo = (int)ADD_P[k][3]; hi = (int)ADD_P[k][4]; }
            else if (k < N_ADD + nt) { sa = tie[k - N_ADD][0]; sb = tie[k - N_ADD][1]; so = tie[k - N_ADD][2]; }
            else {
                int m = k % 3;
                sa = rnd_logu(1e-3f, 2.0f); sb = rnd_logu(1e-3f, 2.0f); so = rnd_logu(1e-3f, 2.0f);
                if (m == 1) { so = sa; sb = sa * (float)(1 + rnd() % 4) * 0.25f; }   /* tie-prone */
                if (m == 2) { sa = so * (float)(1 + rnd() % 8) / 8.0f; sb = so / (float)(1 << (rnd() % 6)); }
                if (k & 4) lo = 0;
            }
            kernel_add_s8_int(ba, bb, bc, NALL, sa, sb, so, lo, hi);
            ref_kernel_add_s8(ba, bb, br, NALL, sa, sb, so, lo, hi);
            cmp8(bc, br, NALL);
        }
        for (int n = 0; n < 200; n++) {
            kernel_add_s8_int(ba + n, bb + 3 * n, bc, n, 0.02f, 0.03f, 0.04f, -128, 127);
            ref_kernel_add_s8(ba + n, bb + 3 * n, br, n, 0.02f, 0.03f, 0.04f, -128, 127);
            cmp8(bc, br, n);
        }
        end("add_s8_int");
    }
    /* ---- conv2d_s8_pc rvv_vsmul_vnclip_pc: IHWOC weights (repacked here), yolov8-like + random ---- */
    {
        static int8_t in[1 << 17], w[1 << 17], wi[1 << 17], oc_[1 << 17], or_[1 << 17];
        static int32_t bias[1024], mult[1024], shift[1024];
        int shapes[][11] = {   /* IC IH IW OC KH KW SH SW PH PW actmin */
            {3, 32, 32, 16, 3, 3, 2, 2, 1, 1, -128}, {256, 7, 7, 80, 3, 3, 1, 1, 1, 1, -128},
            {80, 7, 7, 80, 1, 1, 1, 1, 0, 0, -128}, {64, 14, 14, 64, 3, 3, 1, 1, 1, 1, -128},
            {32, 28, 28, 64, 3, 3, 2, 2, 1, 1, 0}, {16, 20, 20, 33, 1, 1, 1, 1, 0, 0, -128},
            {48, 9, 13, 100, 3, 3, 1, 1, 1, 1, -128}, {8, 11, 11, 7, 5, 5, 2, 2, 2, 2, -128},
            {128, 10, 10, 128, 3, 3, 1, 1, 1, 1, -128}, {3, 224, 224, 16, 3, 3, 2, 2, 1, 1, -128},
        };
        int nsh = (int)(sizeof shapes / sizeof shapes[0]);
        begin();
        for (int k = 0; k < nsh + 80; k++) {
            int s[11];
            if (k < nsh) memcpy(s, shapes[k], sizeof s);
            else {
                s[0] = 1 + rnd() % 70; s[1] = 1 + rnd() % 16; s[2] = 1 + rnd() % 16; s[3] = 1 + rnd() % 140;
                s[4] = 1 + 2 * (rnd() % 2); s[5] = s[4]; s[6] = 1 + rnd() % 2; s[7] = s[6];
                s[8] = s[4] / 2; s[9] = s[8]; s[10] = (rnd() & 1) ? 0 : -128;
            }
            int IC = s[0], IH = s[1], IW = s[2], OC = s[3], KH = s[4], KW = s[5];
            int OH = (IH + 2 * s[8] - KH) / s[6] + 1, OW = (IW + 2 * s[9] - KW) / s[7] + 1;
            if (OH <= 0 || OW <= 0) continue;
            if ((long)IC * IH * IW > (1 << 17) || (long)OC * IC * KH * KW > (1 << 17) || (long)OC * OH * OW > (1 << 17)) continue;
            for (int i = 0; i < IC * IH * IW; i++) in[i] = (int8_t)rnd();
            for (int i = 0; i < OC * IC * KH * KW; i++) w[i] = (int8_t)rnd();
            /* OIHW -> IHWOC: wi[((ic*KH+kh)*KW+kw)*OC + oc] */
            for (int o = 0; o < OC; o++) for (int c = 0; c < IC; c++) for (int a = 0; a < KH; a++) for (int b2 = 0; b2 < KW; b2++)
                wi[((c * KH + a) * KW + b2) * OC + o] = w[((o * IC + c) * KH + a) * KW + b2];
            for (int o = 0; o < OC; o++) {
                bias[o] = (int32_t)(rnd() % 200001) - 100000;
                mult[o] = (int32_t)(0x40000000u + (rnd() & 0x3FFFFFFF));
                shift[o] = (int32_t)(rnd() % 16) - 2;
            }
            int oo = (int)(rnd() % 7) - 3;
            const int32_t *bb_ = (k & 3) == 3 ? NULL : bias;
            kernel_conv2d_s8_pc_ihwoc(in, wi, bb_, oc_, 1, IC, IH, IW, OC, KH, KW, s[6], s[7], s[8], s[9],
                                      0, 0, oo, mult, shift, s[10], 127);
            ref_kernel_conv2d_s8_pc(in, w, bb_, or_, 1, IC, IH, IW, OC, KH, KW, s[6], s[7], s[8], s[9],
                                    0, 0, oo, mult, shift, s[10], 127);
            cmp8(oc_, or_, (size_t)OC * OH * OW);
        }
        end("conv2d_s8_pc_ihwoc");
    }
    /* ---- depthwise_conv2d_s8 (per-tensor) rvv_ow_lanes_taps: FastDepth shapes + random ---- */
    {
        static int8_t din[1 << 18], dw[1 << 14], doc[1 << 18], dor[1 << 18];
        static int32_t dbias[2048];
        int dsh[][9] = {  /* C H K S P mult shift amin oo */
            {32, 64, 3, 1, 1, 1933340513, 5, -128, 0}, {64, 64, 5, 1, 2, 1222384550, 7, 0, 0},
            {96, 40, 3, 2, 1, 1114176591, 3, -128, 0}, {960, 7, 3, 1, 1, 1358058400, 2, -128, 0},
            {1280, 14, 5, 1, 2, 1631813784, 6, 0, 0}, {144, 33, 3, 2, 1, 1459823872, 4, -128, 2},
        };
        begin();
        for (int k = 0; k < 6 + 80; k++) {
            int C, IH, IW, K, S, P, mul, shf, am, oo;
            if (k < 6) { C = dsh[k][0]; IH = IW = dsh[k][1]; K = dsh[k][2]; S = dsh[k][3]; P = dsh[k][4];
                         mul = dsh[k][5]; shf = dsh[k][6]; am = dsh[k][7]; oo = dsh[k][8]; }
            else { C = 1 + rnd() % 40; IH = 1 + rnd() % 30; IW = 1 + rnd() % 80; K = 1 + 2 * (rnd() % 3); S = 1 + rnd() % 2;
                   P = rnd() % (K / 2 + 1); mul = (int)(0x40000000u + (rnd() & 0x3FFFFFFF)); shf = (int)(rnd() % 12) - 1;
                   am = (rnd() & 1) ? 0 : -128; oo = (int)(rnd() % 5) - 2; }
            int OH = (IH + 2 * P - K) / S + 1, OW = (IW + 2 * P - K) / S + 1;
            if (OH <= 0 || OW <= 0) continue;
            if ((long)C * IH * IW > (1 << 18) || (long)C * OH * OW > (1 << 18) || C * K * K > (1 << 14)) continue;
            for (int i = 0; i < C * IH * IW; i++) din[i] = (int8_t)rnd();
            for (int i = 0; i < C * K * K; i++) dw[i] = (int8_t)rnd();
            for (int i = 0; i < C; i++) dbias[i] = (int32_t)(rnd() % 20001) - 10000;
            const int32_t *bb_ = (k & 3) == 3 ? NULL : dbias;
            kernel_depthwise_conv2d_s8(din, dw, bb_, doc, 1, C, IH, IW, K, K, S, S, P, P, 0, 0, oo, mul, shf, am, 127);
            ref_kernel_depthwise_conv2d_s8(din, dw, bb_, dor, 1, C, IH, IW, K, K, S, S, P, P, 0, 0, oo, mul, shf, am, 127);
            cmp8(doc, dor, (size_t)C * OH * OW);
        }
        end("depthwise_conv2d_s8");
    }
    printf("DONE\n");
    return 0;
}
