/* hexagon-sim checks of the HVX blocks in dsp/mbhtp_cnn_hvx.h (bit for bit against scalar references).
 * build: hexagon-clang -mv75 -mhvx -mhvx-length=128B -mhvx-ieee-fp -O2 -I../dsp hvx_test.c -o hvx_test; hexagon-sim -mv75 hvx_test */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "mbhtp_cnn_hvx.h"

static uint32_t rs = 12345;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static uint8_t buf[8192] __attribute__((aligned(128)));
static uint8_t ref[8192] __attribute__((aligned(128)));
static int fails;
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 20) printf(__VA_ARGS__); } } while (0)

int main(void)
{
    /* 1. cnn_vstn */
    for (int off = 0; off < 128; off += 1)
        for (int n = 1; n <= 128; n += 7) {
            memset(buf, 0xAA, 512); memset(ref, 0xAA, 512);
            uint8_t src[128] __attribute__((aligned(128)));
            for (int i = 0; i < 128; i++) src[i] = (uint8_t)i;
            cnn_vstn(buf + 64 + off, CV(src), n);
            memcpy(ref + 64 + off, src, n);
            CHECK(!memcmp(buf, ref, 512), "vstn off %d n %d\n", off, n);
        }
    printf("vstn done fails=%d\n", fails);
    /* 2. lut */
    {
        uint8_t lut[256], T[256] __attribute__((aligned(128))), x[128] __attribute__((aligned(128))), o[128] __attribute__((aligned(128)));
        for (int i = 0; i < 256; i++) lut[i] = (uint8_t)rnd();
        for (int t = 0; t < 2; t++) for (int s = 0; s < 4; s++) for (int j = 0; j < 32; j++)
            T[t * 128 + (s & 1) * 64 + 2 * j + (s >> 1)] = lut[128 * t + 32 * s + j];
        for (int it = 0; it < 4; it++) {
            for (int i = 0; i < 128; i++) x[i] = (uint8_t)(it * 128 + i);
            if (it >= 2) for (int i = 0; i < 128; i++) x[i] = (uint8_t)rnd();
            CV(o) = cnn_lut(CV(x), CV(T), CV(T + 128));
            for (int i = 0; i < 128; i++) CHECK(o[i] == lut[x[i]], "lut %d: x %d got %d want %d\n", it, x[i], o[i], lut[x[i]]);
        }
    }
    printf("lut done fails=%d\n", fails);
    /* 3. add */
    {
        int16_t Ma[32], Mb[32]; int32_t C[32];
        uint8_t a[128] __attribute__((aligned(128))), b[128] __attribute__((aligned(128))), o[128] __attribute__((aligned(128)));
        int16_t cf[256] __attribute__((aligned(128))); int32_t cw[128] __attribute__((aligned(128)));
        for (int it = 0; it < 200; it++) {
            int S = 10 + it % 8, S2 = 7, S1 = S - S2;
            for (int l = 0; l < 32; l++) { Ma[l] = (int16_t)(rnd() % 30000); Mb[l] = (int16_t)(rnd() % 30000); C[l] = (int32_t)(rnd() % 20000000) - 10000000; }
            for (int h = 0; h < 64; h++) { cf[h] = Ma[(2 * h) % 32]; cf[64 + h] = Ma[(2 * h + 1) % 32]; cf[128 + h] = Mb[(2 * h) % 32]; cf[192 + h] = Mb[(2 * h + 1) % 32]; }
            for (int w = 0; w < 32; w++) {
                cw[w] = C[(4 * w) % 32]; cw[32 + w] = C[(4 * w + 2) % 32]; cw[64 + w] = C[(4 * w + 1) % 32]; cw[96 + w] = C[(4 * w + 3) % 32];
            }
            cnn_addc c = {CV(cf), CV(cf + 64), CV(cf + 128), CV(cf + 192), CV(cw), CV(cw + 32), CV(cw + 64), CV(cw + 96), S1, S2};
            for (int i = 0; i < 128; i++) { a[i] = (uint8_t)rnd(); b[i] = (uint8_t)rnd(); }
            CV(o) = cnn_add(CV(a), CV(b), &c);
            for (int i = 0; i < 128; i++) {
                int l = i % 32;
                long long v = (long long)a[i] * Ma[l] + (long long)b[i] * Mb[l] + C[l];
                long long q = v >> S1; if (q > 32767) q = 32767; if (q < -32768) q = -32768;
                q >>= S2; if (q < 0) q = 0; if (q > 255) q = 255;
                long long q2 = v >> S; if (q2 < 0) q2 = 0; if (q2 > 255) q2 = 255;
                CHECK(o[i] == q && q == q2, "add it %d i %d got %d want %lld (%lld)\n", it, i, o[i], q, q2);
            }
        }
    }
    printf("add done fails=%d\n", fails);
    /* 4. byte transpose 32 x 128 */
    {
        static uint8_t in[32][128] __attribute__((aligned(128))), out[32][128] __attribute__((aligned(128)));
        for (int k = 0; k < 32; k++) for (int p = 0; p < 128; p++) in[k][p] = (uint8_t)rnd();
        HVX_Vector x[32], y[32];
        for (int k = 0; k < 32; k++) x[k] = CV(in[k]);
        cnn_tr32x128(x, y);
        for (int g = 0; g < 32; g++) CV(out[g]) = y[g];
        int bad = 0;
        for (int k = 0; k < 32; k++) for (int p = 0; p < 128; p++) if (out[p >> 2][(p & 3) * 32 + k] != in[k][p]) bad++;
        if (bad) {   /* find the mapping of the first few */
            printf("tr32x128 bad %d; probe:\n", bad);
            for (int k = 0; k < 32; k++) for (int p = 0; p < 128; p++) in[k][p] = 0;
            for (int t = 0; t < 4; t++) {
                int k = t * 9 % 32, p = t * 37 % 128;
                for (int kk = 0; kk < 32; kk++) for (int pp = 0; pp < 128; pp++) in[kk][pp] = 0;
                in[k][p] = 1;
                for (int kk = 0; kk < 32; kk++) x[kk] = CV(in[kk]);
                cnn_tr32x128(x, y);
                for (int g = 0; g < 32; g++) CV(out[g]) = y[g];
                for (int g = 0; g < 32; g++) for (int i = 0; i < 128; i++) if (out[g][i]) printf("  k %d p %d -> vec %d byte %d\n", k, p, g, i);
            }
            fails++;
        }
    }
    {
        static uint8_t in[32][128] __attribute__((aligned(128))), o1[32][128] __attribute__((aligned(128)));
        static HVX_Vector xs[32], ts[32];
        for (int k = 0; k < 32; k++) for (int p = 0; p < 128; p++) in[k][p] = (uint8_t)rnd();
        for (int k = 0; k < 32; k++) xs[k] = CV(in[k]);
        cnn_tr32x128_2p(xs, ts);
        for (int g = 0; g < 32; g++) CV(o1[g]) = xs[g];
        int bad = 0;
        for (int k = 0; k < 32; k++) for (int p = 0; p < 128; p++) if (o1[p >> 2][(p & 3) * 32 + k] != in[k][p]) bad++;
        if (bad) { printf("tr32x128_2p bad %d\n", bad); fails++; }
    }
    printf("tr32x128 done fails=%d\n", fails);
    /* 5. word transpose 32 x 32 */
    {
        static uint32_t in[32][32] __attribute__((aligned(128))), out[32][32] __attribute__((aligned(128)));
        for (int p = 0; p < 32; p++) for (int w = 0; w < 32; w++) in[p][w] = rnd();
        HVX_Vector x[32], y[32];
        for (int p = 0; p < 32; p++) x[p] = CV(in[p]);
        cnn_tr32w(x, y);
        for (int g = 0; g < 32; g++) CV(out[g]) = y[g];
        int bad = 0;
        for (int p = 0; p < 32; p++) for (int w = 0; w < 32; w++) if (out[w][p] != in[p][w]) bad++;
        if (bad) {
            printf("tr32w bad %d\n", bad);
            for (int p = 0; p < 32; p++) for (int w = 0; w < 32; w++) in[p][w] = p * 32 + w;
            for (int p = 0; p < 32; p++) x[p] = CV(in[p]);
            cnn_tr32w(x, y);
            for (int g = 0; g < 32; g++) CV(out[g]) = y[g];
            for (int g = 0; g < 4; g++) { printf("  out vec %d:", g); for (int i = 0; i < 8; i++) printf(" %u", out[g][i]); printf("\n"); }
            fails++;
        }
    }
    printf("tr32w done fails=%d\n", fails);
    /* 5b. byte transpose 32 x 32 in registers */
    {
        static uint8_t in[8][128] __attribute__((aligned(128))), out[8][128] __attribute__((aligned(128)));
        for (int j = 0; j < 8; j++) for (int i = 0; i < 128; i++) in[j][i] = (uint8_t)rnd();
        HVX_Vector v[8];
        for (int j = 0; j < 8; j++) v[j] = CV(in[j]);
        cnn_tr32b(v);
        for (int j = 0; j < 8; j++) CV(out[j]) = v[j];
        int bad = 0;
        for (int r = 0; r < 32; r++) for (int l = 0; l < 32; l++)
            if (out[l >> 2][(l & 3) * 32 + r] != in[r >> 2][(r & 3) * 32 + l]) bad++;
        if (bad) { printf("tr32b bad %d\n", bad); fails++; }
    }
    printf("tr32b done fails=%d\n", fails);
    /* 5c. paired pack + unpermute round trip (HMX modeled as: output row T = activation tile row T) */
    {
        static uint8_t X[2][128] __attribute__((aligned(128))), A[2][128] __attribute__((aligned(128))), O[2][128] __attribute__((aligned(128))), U[2][128] __attribute__((aligned(128)));
        for (int j = 0; j < 2; j++) for (int i = 0; i < 128; i++) X[j][i] = (uint8_t)rnd();
        HVX_Vector a0, a1;
        cnn_rows2act2(CV(X[0]), CV(X[1]), &a0, &a1);
        CV(A[0]) = a0; CV(A[1]) = a1;
        for (int T = 0; T < 8; T++) for (int k = 0; k < 32; k++) O[T / 4][(T % 4) * 32 + k] = A[T / 4][k * 4 + T % 4];
        cnn_unperm8(CV(O[0]), CV(O[1]), &a0, &a1);
        CV(U[0]) = a0; CV(U[1]) = a1;
        if (memcmp(U, X, 256)) { printf("pack2/unperm mismatch\n"); fails++; }
    }
    printf("pack2 done fails=%d\n", fails);
    /* 5d. 16-bit add */
    {
        uint16_t Ma[32], Mb[32]; int32_t C[32];
        static uint8_t al_[128] __attribute__((aligned(128))), ah[128] __attribute__((aligned(128))), bl[128] __attribute__((aligned(128))), bh[128] __attribute__((aligned(128)));
        static uint8_t ol[128] __attribute__((aligned(128))), oh[128] __attribute__((aligned(128)));
        static uint16_t mav[64] __attribute__((aligned(128))), mbv[64] __attribute__((aligned(128)));
        static int32_t cev[32] __attribute__((aligned(128))), cov[32] __attribute__((aligned(128)));
        for (int it = 0; it < 300; it++) {
            int S = 8 + it % 7;
            for (int l = 0; l < 32; l++) { Ma[l] = rnd() % 16384; Mb[l] = rnd() % 16384; C[l] = (int32_t)(rnd() % 2000000000u) - 1000000000; }
            for (int i = 0; i < 64; i++) { mav[i] = Ma[i % 32]; mbv[i] = Mb[i % 32]; }
            for (int i = 0; i < 32; i++) { cev[i] = C[(2 * i) % 32]; cov[i] = C[(2 * i + 1) % 32]; }
            cnn_add16c cc = {CV(mav), CV(mbv), CV(cev), CV(cov), S};
            for (int i = 0; i < 128; i++) { al_[i] = rnd(); ah[i] = rnd(); bl[i] = rnd(); bh[i] = rnd(); }
            HVX_Vector a0, a1, b0, b1, l, h;
            cnn_join16(CV(al_), CV(ah), &a0, &a1); cnn_join16(CV(bl), CV(bh), &b0, &b1);
            cnn_split16(cnn_add16h(a0, b0, &cc), cnn_add16h(a1, b1, &cc), &l, &h);
            CV(ol) = l; CV(oh) = h;
            for (int i = 0; i < 128; i++) {
                int ln = i % 32;
                long long qa = al_[i] | ah[i] << 8, qb = bl[i] | bh[i] << 8;
                long long v = qa * Ma[ln] + qb * Mb[ln] + C[ln];
                long long w = (long long)(int32_t)(uint32_t)v;      /* int32 wrap as the hardware */
                long long q = w >> S; if (q < 0) q = 0; if (q > 65535) q = 65535;
                int got = ol[i] | oh[i] << 8;
                CHECK(got == q, "add16 it %d i %d got %d want %lld\n", it, i, got, q);
            }
        }
    }
    printf("add16 done fails=%d\n", fails);
    /* 6. lane semantics of the remaining shuffles */
    {
        uint8_t a[256] __attribute__((aligned(128))), o[256] __attribute__((aligned(128)));
        for (int i = 0; i < 256; i++) a[i] = (uint8_t)i;
        HVX_VectorPair p = Q6_W_vdeal_VVR(CV(a + 128), CV(a), -32);
        CV(o) = Q6_V_lo_W(p); CV(o + 128) = Q6_V_hi_W(p);
        printf("vdeal-32 lo: %d %d %d %d | hi: %d %d %d %d\n", o[0], o[32], o[64], o[96], o[128], o[160], o[192], o[224]);
        p = Q6_W_vshuff_VVR(CV(a), CV(a), -32);
        CV(o) = Q6_V_lo_W(p); CV(o + 128) = Q6_V_hi_W(p);
        printf("vshuff(v,v,-32) lo: %d %d %d %d | hi: %d %d %d %d\n", o[0], o[32], o[64], o[96], o[128], o[160], o[192], o[224]);
        p = Q6_W_vdeal_VVR(CV(a + 128), CV(a), -1);
        CV(o) = Q6_V_lo_W(p); CV(o + 128) = Q6_V_hi_W(p);
        printf("vdeal-1 lo: %d %d %d | hi: %d %d %d\n", o[0], o[1], o[2], o[128], o[129], o[130]);
        p = Q6_W_vshuff_VVR(CV(a + 128), CV(a), -1);
        CV(o) = Q6_V_lo_W(p); CV(o + 128) = Q6_V_hi_W(p);
        printf("vshuff(hi=a+128, lo=a, -1): %d %d %d %d .. hi %d %d\n", o[0], o[1], o[2], o[3], o[128], o[129]);
        int16_t h[64] __attribute__((aligned(128))); int32_t w[64] __attribute__((aligned(128)));
        for (int i = 0; i < 64; i++) h[i] = (int16_t)(i - 32);
        HVX_VectorPair q = Q6_Ww_vunpack_Vh(CV(h));
        CV(w) = Q6_V_lo_W(q); CV(w + 32) = Q6_V_hi_W(q);
        printf("vunpack h: lo %d %d %d .. hi %d %d\n", w[0], w[1], w[2], w[32], w[33]);
        float f[32] __attribute__((aligned(128))); int32_t wi[32] __attribute__((aligned(128)));
        for (int i = 0; i < 32; i++) f[i] = 0.5f + i * 0.37f;
        CV(wi) = Q6_Vw_equals_Vsf(CV(f));
        printf("sf->w: %.2f->%d %.2f->%d %.2f->%d\n", f[1], wi[1], f[2], wi[2], f[3], wi[3]);
        int32_t ww[64] __attribute__((aligned(128)));
        for (int i = 0; i < 64; i++) ww[i] = i;
        HVX_Vector hv = Q6_Vh_vpacke_VwVw(CV(ww + 32), CV(ww));
        CV(h) = hv;
        printf("vpacke w: %d %d %d .. [32] %d [33] %d\n", h[0], h[1], h[2], h[32], h[33]);
        HVX_Vector bv = Q6_Vb_vpacke_VhVh(hv, hv);
        CV(o) = bv;
        printf("vpacke h: %d %d %d .. [64] %d\n", o[0], o[1], o[2], o[64]);
    }
    printf("ALL fails=%d\n", fails);
    return fails != 0;
}
