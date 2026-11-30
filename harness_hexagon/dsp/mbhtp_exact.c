/* Scalar exact arithmetic of the reference without double hardware: the v75 scalar double multiply and the binary16
 * conversions are library calls (about 1 us per dequantised lane, measured), so the hard lanes of the int8 linear
 * epilogue use integer emulation of the reference's IEEE double rounding.
 *
 *   mbh_dq_exact(acc, rs, ws) == (float)((double)acc * ((double)rs * (double)ws))
 *
 * rs * ws is exact in double (24 x 24 bits); P = |acc| * mr * mw (<= 79 bits) is rounded to 53 bits (RNE), then to
 * 24 bits (RNE), as the double product and the double -> float conversion do. Results outside the float normal range
 * (and non-finite operands) use the double expression. Checked against it on the DSP (probe 10). */
#include "mbhtp_dsp.h"

static inline int bitlen64(uint64_t x) { return x ? 64 - __builtin_clzll(x) : 0; }

float mbh_dq_exact(int32_t acc, float rs, float ws)
{
    uint32_t ur, uw;
    memcpy(&ur, &rs, 4);
    memcpy(&uw, &ws, 4);
    const uint32_t sgn = (ur ^ uw ^ (acc < 0 ? 0x80000000u : 0)) & 0x80000000u;
    int er = (ur >> 23) & 0xff, ew = (uw >> 23) & 0xff;
    if (er == 0xff || ew == 0xff) return (float)((double)acc * ((double)rs * (double)ws));
    uint32_t mr = ur & 0x7fffff, mw = uw & 0x7fffff;
    if (er) mr |= 0x800000; else er = 1;
    if (ew) mw |= 0x800000; else ew = 1;
    const uint32_t a = acc < 0 ? (uint32_t)(-(int64_t)acc) : (uint32_t)acc;
    if (!a || !mr || !mw) { uint32_t z = sgn; float f; memcpy(&f, &z, 4); return f; }
    const uint64_t m = (uint64_t)mr * mw;                  /* < 2^48 */
    const uint64_t mh = m >> 32, ml = m & 0xffffffffu;
    const uint64_t pl = (uint64_t)a * ml, ph = (uint64_t)a * mh;   /* P = ph * 2^32 + pl */
    uint64_t lo = pl + (ph << 32);
    uint64_t hi = (ph >> 32) + (lo < pl);
    int e = er + ew - 2 * (127 + 23);                       /* value = P * 2^e */
    /* round P to 53 bits */
    int L = hi ? 64 + bitlen64(hi) : bitlen64(lo);
    uint64_t r1;
    if (L <= 53) {
        r1 = lo;
    } else {
        const int sh = L - 53;                              /* 1 .. 26 */
        uint64_t q, rem_hi_bit, sticky;
        if (hi) {
            q = (hi << (64 - sh)) | (lo >> sh);
            rem_hi_bit = (lo >> (sh - 1)) & 1;
            sticky = sh > 1 ? (lo & ((1ull << (sh - 1)) - 1)) != 0 : 0;
        } else {
            q = lo >> sh;
            rem_hi_bit = (lo >> (sh - 1)) & 1;
            sticky = sh > 1 ? (lo & ((1ull << (sh - 1)) - 1)) != 0 : 0;
        }
        if (rem_hi_bit && (sticky || (q & 1))) q++;
        r1 = q;
        e += sh;
    }
    /* round r1 to 24 bits */
    const int L1 = bitlen64(r1);
    uint64_t m24;
    if (L1 <= 24) {
        m24 = r1 << (24 - L1);
        e -= 24 - L1;
    } else {
        const int sh = L1 - 24;
        m24 = r1 >> sh;
        const uint64_t rb = (r1 >> (sh - 1)) & 1, st = sh > 1 ? (r1 & ((1ull << (sh - 1)) - 1)) != 0 : 0;
        if (rb && (st || (m24 & 1))) m24++;
        e += sh;
        if (m24 >> 24) { m24 >>= 1; e++; }
    }
    const int be = e + 23 + 127;                            /* biased exponent of m24 * 2^e, m24 in [2^23, 2^24) */
    if (be < 1 || be > 254) return (float)((double)acc * ((double)rs * (double)ws));
    const uint32_t u = sgn | ((uint32_t)be << 23) | (uint32_t)(m24 & 0x7fffff);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

uint16_t mbh_f2h(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    uint32_t ax = x & 0x7fffffff;
    if (ax >= 0x7f800000) return (uint16_t)(sign | (ax > 0x7f800000 ? 0x7e00 | ((ax >> 13) & 0x3ff) : 0x7c00));
    if (ax >= 0x477ff000) return (uint16_t)(sign | 0x7c00);             /* rounds to >= 65520: inf */
    if (ax < 0x38800000) {                                                /* f16 subnormal (or zero) */
        if (ax < 0x33000000) return (uint16_t)sign;                       /* < 2^-25: rounds to 0 (2^-25 ties to 0) */
        const uint32_t m = (ax & 0x7fffff) | 0x800000;
        const int sh = 126 - (int)(ax >> 23);                             /* 14 .. 24 */
        uint32_t q = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        return (uint16_t)(sign | q);
    }
    uint32_t q = ((ax >> 23) - 112) << 10 | ((ax >> 13) & 0x3ff);
    const uint32_t rem = ax & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (q & 1))) q++;
    return (uint16_t)(sign | q);
}

float mbh_h2f(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0x1f) u = sign | 0x7f800000 | (m << 13);
    else if (e) u = sign | ((e + 112) << 23) | (m << 13);
    else if (!m) u = sign;
    else {
        int s = 0;
        while (!(m & 0x400)) { m <<= 1; s++; }
        u = sign | ((uint32_t)(113 - s) << 23) | ((m & 0x3ff) << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}
