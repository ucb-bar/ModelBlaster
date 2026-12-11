/* Static W8A8 kinds (opt-in plan variant, REPORT 16f), host side: probes of the HMX int8 output convert. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "htp.h"
#include "htp_q8.h"

static inline int a8_idx(int m, int k) { return (m / 4) * 128 + k * 4 + m % 4; }      /* activation tile 64 x 32 */
static inline int w8_idx(int k, int n) { return (k / 4) * 128 + n * 4 + k % 4; }      /* weight tile 32 x 32 */
static uint64_t g_rs = 88172645463325252ull;
static inline uint32_t rnd(void) { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return (uint32_t)g_rs; }

/* q8probe NCALLS SEED OUT [NCONV]: random tiles, per-column random convert words {E << 10 | m, ib}; one record per
 * output element: "acc ib eword ctrl out0 [out1]" (out1: second convert with eword - 8 << 10, same ib) */
/* q8probe above OUT: HMX activation :above(:cm) / :deep:cm probe (probe 30b) - for weight tile t of nw, which
 * activation byte lands at (m, k); prints "mode ar nw t m k offset" */
static int q8_probe_above(const char *out)
{
    FILE *f = fopen(out, "w");
    if (!f) return 2;
    static uint8_t src[8192 + 16], lo[2048], hi[2048];
    const uint32_t ars[2] = {4095, 8191};
    for (uint32_t md = 0; md < 3; md++)
        for (int a = 0; a < 2; a++)
            for (uint32_t nw = 3; nw <= 6; nw += 3)
                for (uint32_t t = 0; t < nw; t++) {
                    uint32_t prm[4] = {ars[a], nw, t, md};
                    int64_t st[1];
                    memcpy(src + 8192, prm, 16);
                    for (int i = 0; i < 8192; i++) src[i] = (uint8_t)((i & 0x7f) + 1);
                    if (htp_probe(30, src, 8192 + 16, lo, 2048, st, 1)) { fclose(f); return 3; }
                    for (int i = 0; i < 8192; i++) src[i] = (uint8_t)(((i >> 7) & 0x7f) + 1);
                    if (htp_probe(30, src, 8192 + 16, hi, 2048, st, 1)) { fclose(f); return 3; }
                    for (int mm = 0; mm < 64; mm++)
                        for (int k = 0; k < 32; k++) {
                            const int i = mm * 32 + k;
                            const int p = lo[i] && hi[i] ? ((hi[i] - 1) << 7) + lo[i] - 1 : -1;
                            fprintf(f, "%u %u %u %u %d %d %d\n", md, ars[a], nw, t, mm, k, p);
                        }
                }
    fclose(f);
    printf("Q8PROBE_ABOVE done\n");
    return 0;
}

/* q8probe inplace OUT (vq-yolo-htp, probe 30d): HMX :deep:cm / :deep / :above:cm reading a k-tile at activation offset
 * aoff = 0, 32, 64, 128, 256, 512, 1024, 2048 bytes past an aligned base; identity weight tile (lane k -> column k), so the
 * output tile shows which activation byte lands at (m, k). Prints "mode aoff m k offset" (offset relative to A; -1 none) */
static int q8_probe_inplace(const char *out)
{
    FILE *f = fopen(out, "w");
    if (!f) return 2;
    static uint8_t src[8192 + 20], lo[2048], hi[2048];
    const uint32_t aos[8] = {0, 32, 64, 128, 256, 512, 1024, 2048}, mds[3] = {2, 3, 0};
    for (int mi = 0; mi < 3; mi++)
        for (int a = 0; a < 8; a++) {
            uint32_t prm[5] = {mds[mi] == 0 ? 4095u : 2047u, 1, 0, mds[mi], aos[a]};
            int64_t st[1];
            memcpy(src + 8192, prm, 20);
            for (int i = 0; i < 8192; i++) src[i] = (uint8_t)((i & 0x7f) + 1);
            if (htp_probe(30, src, 8192 + 20, lo, 2048, st, 1)) { fclose(f); return 3; }
            for (int i = 0; i < 8192; i++) src[i] = (uint8_t)(((i >> 7) & 0x3f) + 1);
            if (htp_probe(30, src, 8192 + 20, hi, 2048, st, 1)) { fclose(f); return 3; }
            int nat = 0;
            for (int mm = 0; mm < 64; mm++)
                for (int k = 0; k < 32; k++) {
                    const int i = mm * 32 + k;
                    const int p = lo[i] && hi[i] ? ((hi[i] - 1) << 7) + lo[i] - 1 : -1;
                    nat += p == i;
                    fprintf(f, "%u %u %d %d %d\n", mds[mi], aos[a], mm, k, p);
                }
            printf("Q8PROBE_INPLACE mode=%u aoff=%u natural_rowmajor=%d/2048\n", mds[mi], aos[a], nat);
        }
    fclose(f);
    return 0;
}

int htp_q8_probe(int argc, char **argv)
{
    if (argc > 3 && !strcmp(argv[2], "inplace")) return q8_probe_inplace(argv[3]);
    if (argc > 3 && !strcmp(argv[2], "above")) return q8_probe_above(argv[3]);
    if (argc > 2 && !strcmp(argv[2], "atime")) {            /* q8probe atime: HMX instruction timing per mode */
        const char *mn[4] = {"above_cm", "deep_cm", "deep", "above"};
        const uint32_t cfg[][3] = {{0, 4095, 3}, {0, 2047, 3}, {0, 4095, 1}, {0, 4095, 6}, {0, 4095, 12}, {3, 4095, 3}, {1, 2047, 1}, {1, 6143, 3},
                                   {1, 2047, 3}, {2, 6143, 3}, {2, 65535, 32}, {1, 65535, 32}, {0, 4095, 3}};
        for (unsigned c = 0; c < sizeof cfg / sizeof cfg[0]; c++)
            for (uint32_t na = 1; na <= 16; na *= 16) {
                uint32_t prm[8] = {cfg[c][0], cfg[c][1], cfg[c][2], 20000, na};
                uint8_t d[4];
                int64_t st[2] = {0, 0};
                int e = htp_probe(30, prm, 32, d, 4, st, 2);
                const double ns = st[1] / 19.2e6 * 1e9 / 20000;
                printf("Q8ATIME rc=%d %s ar=%u nw=%u nact=%u ns/instr=%.1f ns/weight-tile=%.2f\n", e, mn[cfg[c][0]], cfg[c][1], cfg[c][2], na, ns, ns / cfg[c][2]);
            }
        return 0;
    }
    const int ncalls = argc > 2 ? atoi(argv[2]) : 50;
    g_rs ^= (uint64_t)(argc > 3 ? atoll(argv[3]) : 1) * 0x9E3779B97F4A7C15ull;
    FILE *f = fopen(argc > 4 ? argv[4] : "q8probe.txt", "w");
    const int nconv = argc > 5 ? atoi(argv[5]) : 1;
    if (!f) return 2;
    uint8_t src[3600], dst[4096];
    int64_t st[1];
    for (int call = 0; call < ncalls; call++) {
        uint8_t a[64][32];
        int8_t w[32][32];
        const int kt = 1 + (int)(rnd() % (call % 4 == 0 ? 32 : 4));
        for (int mm = 0; mm < 64; mm++) {
            const int amax = 1 + (int)(rnd() % 255);
            for (int k = 0; k < 32; k++) a[mm][k] = (uint8_t)(rnd() % (amax + 1));
        }
        for (int n = 0; n < 32; n++) {
            const int wmax = 1 + (int)(rnd() % 127);
            for (int k = 0; k < 32; k++) w[k][n] = (int8_t)((int)(rnd() % (2 * wmax + 1)) - wmax);
        }
        memset(src, 0, sizeof src);
        for (int mm = 0; mm < 64; mm++) for (int k = 0; k < 32; k++) src[a8_idx(mm, k)] = a[mm][k];
        for (int k = 0; k < 32; k++) for (int n = 0; n < 32; n++) src[2048 + w8_idx(k, n)] = (uint8_t)w[k][n];
        uint32_t ew[32];
        int32_t ib[32];
        for (int n = 0; n < 32; n++) {
            const int E = 8 + (int)(rnd() % 17), mm = (int)(rnd() % 1024);
            ew[n] = ((uint32_t)E << 10) | (uint32_t)mm;
            ib[n] = (int32_t)(rnd() % 2000001) - 1000000;
            if (rnd() % 4 == 0) ib[n] = 0;
            if (rnd() % 8 == 0) ew[n] = (uint32_t)E << 10;
            memcpy(src + 3072 + 4 * n, &ew[n], 4);
            memcpy(src + 3072 + 128 + 4 * n, &ib[n], 4);
            const uint32_t e1 = ew[n] - (8u << 10);
            memcpy(src + 3072 + 256 + 4 * n, &e1, 4);
            memcpy(src + 3072 + 256 + 128 + 4 * n, &ib[n], 4);
        }
        const uint32_t ctrl = (call & 1) ? 0x8002u : 0x8000u, c1 = 0x8002u, nc = (uint32_t)nconv, ktu = (uint32_t)kt;
        memcpy(src + 3584, &ctrl, 4);
        memcpy(src + 3588, &c1, 4);
        memcpy(src + 3592, &nc, 4);
        memcpy(src + 3596, &ktu, 4);
        int e = htp_probe(30, src, 3600, dst, 2048 * nconv, st, 1);
        if (e) { fprintf(stderr, "q8probe: probe 30 failed 0x%x\n", e); fclose(f); return 3; }
        for (int mm = 0; mm < 64; mm++)
            for (int n = 0; n < 32; n++) {
                long acc = 0;
                for (int k = 0; k < 32; k++) acc += (long)a[mm][k] * w[k][n];
                acc *= kt;
                if (nconv == 2)
                    fprintf(f, "%ld %d %u %u %u %u\n", acc, ib[n], ew[n], ctrl, dst[mm * 32 + n], dst[2048 + mm * 32 + n]);
                else
                    fprintf(f, "%ld %d %u %u %u\n", acc, ib[n], ew[n], ctrl, dst[mm * 32 + n]);
            }
    }
    fclose(f);
    printf("Q8PROBE calls=%d records=%d nconv=%d\n", ncalls, ncalls * 2048, nconv);
    return 0;
}

/* ======================= plan kinds: arena size, preparation, CPU reference ======================= */
#define IP(j) ((int)op->ip[j])

size_t htp_q8_size(htp_graph *G, int idx)
{
    const k3_op *op = &G->g.ops[idx];
    return op->ip[30] > 0 ? (size_t)op->ip[30] : 64;
}

static uint32_t toff(htp_graph *G, int tid) { return tid >= 0 ? htp_off(G, tid) : 0; }

/* opt-in VTCM activation arena (HTP_Q8X bit 1): encoder activations produced by q8_in / q8_conv and read only by
 * q8_conv / q8_dconv live in a region at the top of VTCM instead of the DDR arena (intervals [producer, last reader]
 * placed first-fit, 2048-aligned, HTP_Q8ARENA_KB budget, default 3584). The DDR copy of such a tensor is not written,
 * so --check (which feeds each op reference inputs through DDR) runs without this bit. Tensors are placed downward
 * from the top of VTCM: a tensor at [lo, hi) of the arena sits at vtcm_top - hi. Per op: nt = the highest hi of the
 * tensors live at that op (the VTCM the kernel must leave alone), n0 / n1 / n2 = hi of in0 / in1 / out0 (0: DDR). */
static uint32_t *q8rt_bytes;             /* per tensor: RT plane bytes (0: NHWC) */
static int32_t *q8rt_phi;                /* per tensor: column offset phi of an RT tensor */
static uint32_t *q8rt_op;                /* per op: M (1 RT conv, 2 skip RT, 4 output RT, 8 stem writes RT), K = phi_in |
                                          * phi_sk << 8 | phi_out << 16, N = Tpr; packed as M | K << 4 in a table below */
static int32_t *q8rt_K, *q8rt_N;
static uint32_t *q8s2;                   /* per tensor: bytes of its parity flat planes (Q8V_S2F), 0 = not */
static uint8_t *q8dst;                   /* per tensor: fused-downsample output stored as its HMX tiles (Q8V_FRT) */
#define Q8RT_PHI0 4
/* HTP_Q8V bit 24 (Q8V_FRT, round 4): flat RT planes for RT tensors whose row pitch P (W + 2 rounded up to 32) is an odd
 * multiple of 32 px: the plane is one pixel stream, pixel (y, x) at (y + 1) P + 32 + x, HMX tiles run across rows
 * (layer 2: P = 96, 68 output tiles instead of 90); mbh_op N = 0x10000 | P (DSP q8_conv_frt). Also puts layer 2 on RT. */
static int q8_frt(void) { return getenv("HTP_Q8V") && ((strtoul(getenv("HTP_Q8V"), NULL, 0) >> 24) & 1); }
static int q8_fpitch(int W) { const int P = (W + 2 + 31) / 32 * 32; return q8_frt() && (P & 63) == 32 ? P : 0; }
#define Q8FRT_PHI 32
static int q8_is_rtconv(const k3_op *op)
{
    const int64_t *ip = op->ip;
    const int l2 = getenv("HTP_Q8RT_L2") ? atoi(getenv("HTP_Q8RT_L2")) : 0;   /* layer 2 on RT: measured ~0 gain (Tpr = 2 HMX waste) */
    return op->kind == K_Q8 && ip[0] == Q8_CONV && ip[8] == 1 && ip[6] == 3 && ip[7] == 3 && ip[9] == 1 && ip[5] == 1 &&
           (ip[4] == 64 || ((l2 || q8_frt()) && ip[4] == 128)) && ip[12] == ip[4] && ip[23] == 1 && ip[15] == 1 && ip[14] == 0 && ip[13] == ip[12] &&
           (ip[1] == 0 || ip[1] == 2 || ip[1] == 3);
}
static int q8_is_rtgen(const k3_op *op)            /* generic conv that can write its output as RT planes */
{
    const int64_t *ip = op->ip;
    return op->kind == K_Q8 && ip[0] == Q8_CONV && ip[22] != 1 && ((ip[1] == 0 && ip[15] == 1 && ip[13] == ip[12]) ||
           (ip[1] == 1 && ip[15] == 0 && ip[13] == 2 * ip[12])) && ip[14] == 0 && ip[12] >= 64;
}
static int q8_is_rtstem(const k3_op *op)
{
    const int64_t *ip = op->ip;
    return op->kind == K_Q8 && ip[0] == Q8_CONV && ip[22] == 1 && (ip[24] & 1) && ip[12] == 64;
}
static void q8_rt_plan(htp_graph *G, const int *prod, const int *last)
{
    k3_graph *g = &G->g;
    const int nt = g->n_tensors, no = g->n_ops;
    free(q8rt_bytes); free(q8rt_phi); free(q8rt_op); free(q8rt_K); free(q8rt_N);
    q8rt_bytes = calloc((size_t)nt, sizeof *q8rt_bytes); q8rt_phi = calloc((size_t)nt, sizeof *q8rt_phi);
    free(q8dst); q8dst = calloc((size_t)nt, 1);
    free(q8s2); q8s2 = calloc((size_t)nt, sizeof *q8s2);
    q8rt_op = calloc((size_t)no, sizeof *q8rt_op); q8rt_K = calloc((size_t)no, sizeof *q8rt_K); q8rt_N = calloc((size_t)no, sizeof *q8rt_N);
    if (!((strtoul(getenv("HTP_Q8X"), NULL, 0) >> 6) & 1)) return;
    (void)last;
    /* a tensor is RT when its producer is an RT conv or a fused-pool stem and every reader is an RT conv (in0, or in1 of
     * a mode-2 conv) */
    for (int t = 0; t < nt; t++) {
        if (prod[t] < 0) continue;
        const k3_op *p = &g->ops[prod[t]];
        const int gen = !q8_is_rtconv(p) && !q8_is_rtstem(p);
        if (gen && !q8_is_rtgen(p)) continue;
        int ok = 1, nr = 0;
        for (int i = 0; i < no && ok; i++) {
            const k3_op *op = &g->ops[i];
            for (int j = 0; j < op->nin; j++)
                if (op->in[j] == t) {
                    nr++;
                    if (!q8_is_rtconv(op) || j > 1) ok = 0;
                    else if (j == 0 && p->ip[1] == 1) ok = 0;                                  /* int16 only as a mode-3 skip */
                    else if (j == 1 && (op->ip[1] == 3) != (gen && p->ip[1] == 1)) ok = 0;
                }
        }
        const int gphi = q8_fpitch((int)p->ip[11]) ? Q8FRT_PHI : Q8RT_PHI0;
        if (ok && nr) { q8rt_bytes[t] = 1; if (gen) { q8rt_phi[t] = gphi; q8rt_op[prod[t]] = 16; q8rt_K[prod[t]] = gphi << 16; } }
    }
    /* phi: stem output PHI0, an RT conv's output phi = phi(in0) - 1; mode 2 needs phi(skip) = phi_out + 2; a non-RT output
     * of an RT conv is written NHWC and needs phi_out % 4 == 0 */
    for (int i = 0; i < no; i++) {
        const k3_op *op = &g->ops[i];
        const int t = op->nout > 0 ? op->out[0] : -1;
        if (q8_is_rtstem(op) && t >= 0 && q8rt_bytes[t]) { q8rt_phi[t] = Q8RT_PHI0; q8rt_op[i] = 8; q8rt_K[i] = Q8RT_PHI0 << 16; }
        if (!q8_is_rtconv(op) || !q8rt_bytes[op->in[0]]) continue;
        const int pin = q8rt_phi[op->in[0]], pout = pin, mode = (int)op->ip[1];
        int ps = 0, okk = pout >= 1;
        if (mode >= 2) { ps = q8rt_bytes[op->in[1]] ? q8rt_phi[op->in[1]] : -1; okk = okk && ps == pout; }
        if (!q8rt_bytes[t]) okk = okk && (pout & 3) == 0;
        if (!okk) { fprintf(stderr, "htp: q8 RT plan rejected at op %d (phi %d)\n", i, pin); exit(5); }
        if (q8rt_bytes[t]) q8rt_phi[t] = pout;
        q8rt_op[i] = 1 | (mode >= 2 ? 2 : 0) | (q8rt_bytes[t] ? 4 : 0);
        q8rt_K[i] = pin | ps << 8 | pout << 16;
    }
    for (int t = 0; t < nt; t++)
        if (q8rt_bytes[t]) {                 /* geometry of the first reader (all RT convs here are 90 x 160 x 64) */
            int H = 0, W = 0, C = 0;
            for (int i = 0; i < no && !H; i++)
                if (q8_is_rtconv(&g->ops[i]) && (g->ops[i].in[0] == t || (g->ops[i].nin > 1 && g->ops[i].in[1] == t))) {
                    H = (int)g->ops[i].ip[2]; W = (int)g->ops[i].ip[3]; C = (int)g->ops[i].ip[4];
                }
            const int Tpr = (W + Q8RT_PHI0 + 1 + 63) / 64, es = g->ops[prod[t]].ip[1] == 1 && !q8_is_rtconv(&g->ops[prod[t]]) ? 2 : 1;
            const int FP = q8_fpitch(W);
            q8rt_bytes[t] = FP ? (uint32_t)(C / 32) * (((uint32_t)(H + 2) * FP * 32 + 3 * 2048 + 2047) & ~2047u) * es + 4096
                               : (uint32_t)(C / 32) * (H + 2) * Tpr * 2048 * es + 4096;
            for (int i = 0; i < no; i++) if (q8rt_op[i] && ((g->ops[i].nin > 0 && g->ops[i].in[0] == t) || (g->ops[i].nout > 0 && g->ops[i].out[0] == t))) q8rt_N[i] = FP ? 0x10000 | FP : Tpr;
        }
    /* HTP_Q8V bit 27 (Q8V_S2F): the NHWC output of an RT mode-2 conv (C = N = 64) whose readers are one stride-2 3x3 conv
     * writing flat planes (C = 64, mode 0, its input exactly 2x its output) and its 1x1 stride-2 downsample is kept as
     * four parity flat planes of the stride-2 conv's geometry: the producer gets M bit 7, the stride-2 conv M bit 8 */
    if (getenv("HTP_Q8V") && ((strtoul(getenv("HTP_Q8V"), NULL, 0) >> 27) & 1))
        for (int t = 0; t < nt; t++) {
            if (prod[t] < 0 || q8rt_bytes[t]) continue;
            const k3_op *p = &g->ops[prod[t]];
            if (!q8_is_rtconv(p) || !(q8rt_op[prod[t]] & 1) || (q8rt_op[prod[t]] & 4) || p->ip[1] != 2 || p->ip[12] != 64) continue;
            int s2 = -1, ds = -1, bad = 0;
            for (int i = 0; i < no && !bad; i++) {
                const k3_op *op = &g->ops[i];
                for (int j = 0; j < op->nin; j++) {
                    if (op->in[j] != t) continue;
                    const int64_t *ip = op->ip;
                    if (j == 0 && op->kind == K_Q8 && ip[0] == Q8_CONV && ip[1] == 0 && ip[6] == 3 && ip[7] == 3 && ip[8] == 2 && ip[9] == 1 && ip[4] == 64 &&
                        (q8rt_op[i] & 16) && (q8rt_N[i] & 0x10000) && ip[2] == 2 * ip[10] && ip[3] == 2 * ip[11] && s2 < 0) s2 = i;
                    else if (j == 0 && op->kind == K_Q8 && ip[0] == Q8_CONV && ip[1] == 1 && ip[6] == 1 && ip[8] == 2 && ds < 0) ds = i;
                    else bad = 1;
                }
            }
            if (bad || s2 < 0 || ds != s2 + 1) continue;
            const int P = q8rt_N[s2] & 0xffff, OH = (int)g->ops[s2].ip[10];
            q8s2[t] = 4u * 2 * (((uint32_t)(OH + 2) * P * 32 + 3 * 2048 + 2047) & ~2047u) + 4096;
            q8rt_op[prod[t]] |= 128; q8rt_op[s2] |= 256;
        }
}
static htp_graph *q8a_G;
static int32_t *q8a_off;                 /* per tensor: hi, or 0 */
static uint32_t *q8a_res;                /* per op: reserved bytes */
static uint32_t q8a_bytes;
static uint32_t q8_tgen;                 /* table generation (round 5, Q8V_PLC): DSP plan caches are keyed on it (mbh_op fp[6]) */
static uint8_t *q8a_x;                   /* vq-fd-kernels: per op i, an arena tensor is live across the boundary before i */
uint32_t htp_q8_arena_res(htp_graph *G, int i)    /* vq-fd-kernels cut map: 1 = a q8 VTCM-arena tensor lives across the
                                                   * boundary before op i (produced before i, read at or after i) */
{
    return q8a_G == G && q8a_x && i >= 0 && i < G->g.n_ops ? q8a_x[i] : 0;
}
static void q8_arena_plan(htp_graph *G)
{
    {
        static uint32_t cnt;
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        q8_tgen = ((uint32_t)ts.tv_nsec * 2654435761u) ^ ((uint32_t)getpid() << 12) ^ (uint32_t)ts.tv_sec ^ (++cnt * 0x9e3779b9u);
        if (!q8_tgen) q8_tgen = 1;
    }
    k3_graph *g = &G->g;
    const int nt = g->n_tensors;
    free(q8a_off);
    q8a_off = calloc((size_t)nt, sizeof *q8a_off);
    free(q8a_res);
    q8a_res = calloc((size_t)g->n_ops, sizeof *q8a_res);
    free(q8a_x);
    q8a_x = calloc((size_t)g->n_ops + 1, 1);
    q8a_G = G;
    q8a_bytes = 0;
    if (!getenv("HTP_Q8X") || !((strtoul(getenv("HTP_Q8X"), NULL, 0) >> 1) & 1)) return;
    const int rtbit = (strtoul(getenv("HTP_Q8X"), NULL, 0) >> 6) & 1;   /* RT planes are larger: default budget 5 MB */
    const uint32_t budget = (getenv("HTP_Q8ARENA_KB") ? (uint32_t)atoi(getenv("HTP_Q8ARENA_KB")) : rtbit ? 5120 : 3584) << 10;
    int *prod = malloc(sizeof(int) * nt), *last = malloc(sizeof(int) * nt), *ok = malloc(sizeof(int) * nt);
    for (int t = 0; t < nt; t++) { prod[t] = -1; last[t] = -1; ok[t] = 1; }
    for (int t = 0; t < g->n_in; t++) ok[g->inputs[t]] = 0;
    for (int t = 0; t < g->n_out; t++) ok[g->outputs[t]] = 0;
    for (int i = 0; i < g->n_ops; i++) {
        const k3_op *op = &g->ops[i];
        const int sub = op->kind == K_Q8 ? (int)op->ip[0] : 0;
        for (int j = 0; j < op->nout; j++) {
            const int t = op->out[j];
            if (t < 0) continue;
            if (prod[t] < 0) prod[t] = i;
            if (sub != Q8_IN && sub != Q8_CONV) ok[t] = 0;
        }
        for (int j = 0; j < op->nin; j++) {
            const int t = op->in[j];
            if (t < 0) continue;
            if (i > last[t]) last[t] = i;
            if (sub != Q8_CONV && sub != Q8_DCONV) ok[t] = 0;
        }
    }
    /* vq-fd-kernels: HTP_Q8ARENA_CUTS=i,j,..: planned preemption points (a range may end before op i while other graphs
     * run): tensors live across one stay in DDR, so the cut is safe (src/htp_cut.c bit 8 clears there) */
    if (getenv("HTP_Q8ARENA_CUTS")) {
        char *cs = strdup(getenv("HTP_Q8ARENA_CUTS")), *tk, *sv;
        for (tk = strtok_r(cs, ",", &sv); tk; tk = strtok_r(NULL, ",", &sv)) {
            const int c = atoi(tk);
            for (int t = 0; t < nt; t++) if (prod[t] >= 0 && prod[t] < c && last[t] >= c) ok[t] = 0;
        }
        free(cs);
    }
    /* opt-in RT layout (HTP_Q8X bit 6, arena plans): the stride-1 3x3 C = N = 64 phase-layout convs (layer 1) keep
     * their activations in row-tiled "cm" planes [cb][H + 2 rows][Tpr tiles of 64 px][32 ch], pixel x at column
     * x + phi; HMX reads them with activation:above:cm (kw taps = row shifts) and writes its output tiles into them */
    q8_rt_plan(G, prod, last);
    enum { NL = 64 };
    uint32_t lo[NL], hi[NL];
    int ll[NL], nl = 0;
    for (int i = 0; i < g->n_ops; i++)
        for (int j = 0; j < g->ops[i].nout; j++) {
            const int t = g->ops[i].out[j];
            if (t < 0 || prod[t] != i || !ok[t] || last[t] < 0) continue;
            for (int k = 0; k < nl; k++)
                if (ll[k] < i) { lo[k] = lo[nl - 1]; hi[k] = hi[nl - 1]; ll[k] = ll[nl - 1]; nl--; k--; }
            const uint32_t tb = q8s2 && q8s2[t] ? q8s2[t] : q8rt_bytes && q8rt_bytes[t] ? q8rt_bytes[t] : (uint32_t)htp_tbytes(G, t);
            const uint32_t sz = (tb + 256 + 2047) & ~2047u;     /* + slack: vector over-reads stay in VTCM */
            uint32_t at = 0;                                     /* lowest gap that fits */
            for (int moved = 1; moved;) {
                moved = 0;
                for (int k = 0; k < nl; k++)
                    if (at < hi[k] && at + sz > lo[k]) { at = hi[k]; moved = 1; }
            }
            if (at + sz > budget || nl == NL) continue;
            lo[nl] = at; hi[nl] = at + sz; ll[nl] = last[t]; nl++;
            q8a_off[t] = (int32_t)(at + sz);
            if (getenv("HTP_Q8ARENA_DUMP")) printf("Q8ARENA t%d prod %d last %d lo %u hi %u bytes %zu\n", t, i, last[t], at, at + sz, htp_tbytes(G, t));
            if (at + sz > q8a_bytes) q8a_bytes = at + sz;
            for (int q = i; q <= last[t]; q++) if (q8a_res[q] < at + sz) q8a_res[q] = at + sz;
            for (int q = i + 1; q <= last[t]; q++) q8a_x[q] = 1;
        }
    if (getenv("HTP_VERBOSE")) {
        int n = 0;
        for (int t = 0; t < nt; t++) n += q8a_off[t] != 0;
        printf("HTP_Q8ARENA tensors=%d bytes=%u\n", n, q8a_bytes);
    }
    free(prod); free(last); free(ok);
}

int htp_q8_prepare(htp_graph *G, int idx, uint8_t *dst, uint32_t doff)
{
    k3_op *op = &G->g.ops[idx];
    mbh_op *t = &G->tab[idx];
    htp_opinfo *oi = &G->oi[idx];
    memset(t, 0, sizeof *t);
    if (op->ip[30] > 0) memcpy(dst, op->wp[0], (size_t)op->ip[30]);
    t->kind = MBH_Q8;
    for (int j = 0; j < 24; j++) t->ip[j] = (int32_t)op->ip[j];
    t->in0 = toff(G, op->nin > 0 ? op->in[0] : -1);
    t->in1 = toff(G, op->nin > 1 ? op->in[1] : -1);
    t->in2 = toff(G, op->nin > 2 ? op->in[2] : -1);
    t->out0 = toff(G, op->nout > 0 ? op->out[0] : -1);
    t->out1 = toff(G, op->nout > 1 ? op->out[1] : -1);
    t->w = doff;
    if (op->ip[0] == 32 && op->ip[5] == 4 && op->ip[6] == 2) {   /* vq-yolo-htp: a cnn group LOAD shares the data (constants
                                                                 * image + streamed weights) of the plan's first LOAD */
        int j = 0;
        while (j < idx && !(G->g.ops[j].kind == K_Q8 && G->g.ops[j].ip[0] == 32 && G->g.ops[j].ip[6] != 2 && G->g.ops[j].ip[1] == op->ip[1])) j++;
        if (j == idx) { fprintf(stderr, "htp: cnn group LOAD at op %d has no first LOAD\n", idx); exit(5); }
        t->w = G->tab[j].w;
    }
    t->bank = t->cs = doff + (uint32_t)op->ip[31];
    t->fp[0] = (float)op->fp[0];
    if (q8a_G != G) q8_arena_plan(G);
    if (q8a_bytes) {
        int32_t v[3] = {op->nin > 0 && op->in[0] >= 0 ? q8a_off[op->in[0]] : 0, op->nin > 1 && op->in[1] >= 0 ? q8a_off[op->in[1]] : 0,
                        op->nout > 0 && op->out[0] >= 0 ? q8a_off[op->out[0]] : 0};
        if (v[0] || v[1] || v[2]) { t->nt = (int32_t)q8a_res[idx]; t->n0 = v[0]; t->n1 = v[1]; t->n2 = v[2]; }
        else if (q8a_res[idx]) t->nt = (int32_t)q8a_res[idx];      /* tensors live across this op */
        if (IP(0) == Q8_DCONV) t->nt = 0;          /* dconv copies its arena inputs before writing any VTCM (last reader) */
        if (q8rt_op && q8rt_op[idx]) {
            t->M = (int32_t)q8rt_op[idx]; t->K = q8rt_K[idx]; t->N = q8rt_N[idx];
            if (getenv("HTP_Q8ARENA_DUMP")) printf("Q8RT op %d M %d K %x N %d n0 %d n1 %d n2 %d nt %d\n", idx, t->M, t->K, t->N, t->n0, t->n1, t->n2, t->nt);
        }
        if (q8dst && (t->M & 1) && op->nin > 1 && op->in[1] >= 0 && q8dst[op->in[1]]) t->M |= 64 | (q8dst[op->in[1]] == 2 ? 512 : 0);   /* mode-3 skip = ds tiles */
    }
    /* HTP_Q8V bit 22: C = 1 stem32 weights [nt][7 kh][32 slots kw] -> [nt][2][32 slots kw * 4 + kh'] (kh = 4 t + kh') for
     * the two-k-tile RT stem (RT stem only; the device copy only; the CPU reference keeps the plan layout) */
    if (getenv("HTP_Q8V") && ((strtoul(getenv("HTP_Q8V"), NULL, 0) >> 22) & 1) && op->ip[0] == Q8_CONV && op->ip[22] == 1 &&
        op->ip[4] == 1 && op->ip[17] == 7 && op->ip[30] > 0 &&
        q8rt_op && (q8rt_op[idx] & 8) && ((strtoul(getenv("HTP_Q8X"), NULL, 0) >> 7) & 1)) {   /* only the RT stem reads it */
        const int nt = (int)op->ip[12] / 32;
        const int8_t *src = op->wp[0];
        int8_t *d = (int8_t *)dst;
        for (int c = 0; c < nt; c++) {
            int8_t nw[2][1024];
            memset(nw, 0, sizeof nw);
            for (int kh = 0; kh < 7; kh++)
                for (int kw = 0; kw < 8; kw++)
                    for (int n = 0; n < 32; n++)
                        nw[kh >> 2][kw * 128 + n * 4 + (kh & 3)] = src[((size_t)c * 7 + kh) * 1024 + (kw / 4) * 128 + n * 4 + kw % 4];
            memcpy(d + (size_t)c * 2 * 1024, nw, sizeof nw);
        }
        memset(d + (size_t)nt * 2 * 1024, 0, (size_t)nt * 5 * 1024);
    }
    t->flags = (uint32_t)op->ip[24] & 1u;                          /* conv: fused 3x3 s2 maxpool (stem) */
    if (getenv("HTP_Q8X")) t->flags |= (uint32_t)strtoul(getenv("HTP_Q8X"), NULL, 0) << 4;   /* opt-in scheduling options */
    if (getenv("HTP_Q8STAT") && atoi(getenv("HTP_Q8STAT")) == 2) t->flags |= 1u << 31;          /* per-op stage counters */
    if (getenv("HTP_Q8V")) { const uint32_t v = (uint32_t)strtoul(getenv("HTP_Q8V"), NULL, 0); memcpy(&t->fp[7], &v, 4); }   /* vipl3 options (DSP g_q8v) */
    memcpy(&t->fp[6], &q8_tgen, 4);                             /* table generation (DSP plan-cache key, Q8V_PLC) */
    if (getenv("HTP_Q8DIRONLY") && atoi(getenv("HTP_Q8DIRONLY")) != idx) t->flags |= 4u << 4;   /* debug: direct read on one op */
    /* HTP_Q8V bit 21 (arena plans): a downsample conv (1x1 s2, int16 out, arena output) that directly follows the 3x3 s2
     * conv on the same input runs inside that conv on its centre im2col tap (k-tiles 4 C / 32 ..): the conv's table
     * entry gets nout = the downsample's kt, in2 / cs = its weights / banks, out2 / kt = its output (DDR offset / arena
     * hi); the downsample's entry becomes MBH_NONE */
    if (idx > 0 && q8a_bytes && getenv("HTP_Q8V") && ((strtoul(getenv("HTP_Q8V"), NULL, 0) >> 21) & 1) && IP(0) == Q8_CONV) {
        const k3_op *pv = &G->g.ops[idx - 1];
        const int64_t *a = pv->ip, *d = op->ip;
        mbh_op *pt = &G->tab[idx - 1];
        if (pv->kind == K_Q8 && pt->kind == MBH_Q8 && a[0] == Q8_CONV && a[1] == 0 && a[6] == 3 && a[7] == 3 && a[8] == 2 && a[9] == 1 &&
            a[5] == 1 && a[22] != 1 && !(a[24] & 1) && !(pt->M & 1) && d[1] == 1 && d[6] == 1 && d[7] == 1 && d[8] == 2 && d[9] == 0 &&
            d[5] == 1 && pv->in[0] == op->in[0] && d[2] == a[2] && d[3] == a[3] && d[4] == a[4] && d[10] == a[10] && d[11] == a[11] &&
            d[12] == a[12] && d[17] == a[4] / 32 && d[13] == 2 * d[12] && d[14] == 0 && d[15] == 0 && (a[4] & 31) == 0 &&
            op->nout > 0 && op->out[0] >= 0 && q8a_off[op->out[0]] && (!(t->M & 16) || (t->N & 0x10000))) {   /* RT ds output: flat only */
            pt->nout = (int32_t)d[17]; pt->in2 = t->w; pt->cs = t->bank; pt->out2 = t->out0; pt->kt = q8a_off[op->out[0]];
            if ((t->M & 16) && (t->N & 0x10000)) {       /* Q8V_FRT: the downsample output is int16 flat RT planes */
                if (!(pt->M & 16) || pt->N != t->N || pt->K != t->K) { fprintf(stderr, "htp: q8 FRT ds geometry mismatch at op %d\n", idx); exit(5); }
                pt->M |= 32; q8dst[op->out[0]] = (pt->M & 256) ? 2 : 1;   /* 2: flat tiles (S2F conv) */
            }
            if (pt->nt < t->nt) pt->nt = t->nt;
            t->kind = MBH_NONE;
            oi->impl = "fused"; oi->npu = 2;
            return 1;
        }
    }
    for (int j = 0; j < op->nin && q8s2; j++)                    /* parity planes: only the S2F conv and its fused ds read them */
        if (op->in[j] >= 0 && q8s2[op->in[j]] && !(t->M & 256)) { fprintf(stderr, "htp: q8 S2F planes read by op %d (unfused)\n", idx); exit(5); }
    static const char *nm[] = {"?", "q8_in", "q8_conv", "q8_pool", "q8_dconv", "q8_fc"};
    oi->impl = IP(0) >= 1 && IP(0) <= 5 ? nm[IP(0)] : IP(0) >= 32 ? "cnn" : "?";      /* >= 32: cnn kinds (mbhtp_cnn.c) */
    switch (IP(0)) {
    case Q8_CONV: oi->macs = (double)IP(10) * IP(11) * IP(12) * IP(16); break;
    case Q8_DCONV: oi->macs = (double)IP(9) * IP(10) * IP(11) * IP(12) * (IP(1) ? 2 : 1); break;
    case Q8_FC: oi->macs = 2.0 * IP(1) * IP(3); oi->bytes = (double)IP(1) * IP(3); break;
    default: break;
    }
    return 1;
}

static inline int32_t wtile(const int8_t *W, int kt, int k, int n)        /* HMX weight tiles [nt][kt][1024] */
{
    return W[((size_t)(n >> 5) * kt + (k >> 5)) * 1024 + ((k & 31) >> 2) * 128 + (n & 31) * 4 + (k & 3)];
}
static inline int32_t bankw(const int32_t *B, int nb, int n, int which, int word)    /* banks [nt][nb][64] */
{
    return B[((size_t)(n >> 5) * nb + which) * 64 + word * 32 + (n & 31)];
}
static inline int32_t wrap16(int32_t v) { return (int32_t)(int16_t)(uint16_t)(uint32_t)v; }
static inline int32_t sat16(int64_t v) { return v > 32767 ? 32767 : v < -32768 ? -32768 : (int32_t)v; }
static inline int32_t clampi(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline uint32_t rq16(float y, float inv)
{
    if (!(y > 0.0f)) return 0;
    float u = y * inv;
    u = u + 0.5f;
    if (u >= 65535.0f) return 65535;
    return (uint32_t)u;
}

static void ref_in(htp_graph *G, const k3_op *op)
{
    const float *x = G->g.t[op->in[0]].data;
    uint8_t *y = G->g.t[op->out[0]].data;
    const int C = IP(1), H = IP(2), W = IP(3), p = IP(4), Cs = IP(5), Wp = W + 2 * p;
    const float inv = (float)op->fp[0];
    for (int c = 0; c < C; c++)
        for (int r = 0; r < H; r++)
            for (int q = 0; q < W; q++) {
                float t = x[((size_t)c * H + r) * W + q] * inv;
                t = t + 0.5f;
                t = t < 0.0f ? 0.0f : t > 255.0f ? 255.0f : t;
                y[((size_t)(r + p) * Wp + q + p) * Cs + c] = (uint8_t)(int)t;
            }
}

static void ref_pool_buf(const uint8_t *X, uint8_t *Y, int IW, int C, int pin, int OH, int OW, int opad);
static void ref_conv_to(htp_graph *G, const k3_op *op, uint8_t *Y, int opitch, int ocoff, int opad);
static void ref_conv(htp_graph *G, const k3_op *op)
{
    if (op->ip[24] & 1) {                /* stem + maxpool: conv into a padded temporary, then pool */
        const int OH = IP(10), OW = IP(11), N = IP(12);
        uint8_t *tmp = calloc((size_t)(OH + 2) * (OW + 2) * N, 1);
        ref_conv_to(G, op, tmp, N, 0, 1);
        ref_pool_buf(tmp, G->g.t[op->out[0]].data, OW, N, 1, OH / 2, OW / 2, 1);
        free(tmp);
        return;
    }
    ref_conv_to(G, op, G->g.t[op->out[0]].data, IP(13), IP(14), IP(15));
}
static void ref_conv_to(htp_graph *G, const k3_op *op, uint8_t *Y, int opitch, int ocoff, int opad)
{
    const uint8_t *X = G->g.t[op->in[0]].data;
    const int mode = IP(1), IH = IP(2), IW = IP(3), C = IP(4), pin = IP(5), KH = IP(6), KW = IP(7), S = IP(8), P = IP(9);
    const int OH = IP(10), OW = IP(11), N = IP(12), kt = IP(17);
    const int spitch = IP(18), spad = IP(19), R = IP(20), q = IP(21), st32 = IP(22);
    (void)IH;
    const int IWp = IW + 2 * pin, OWp = OW + 2 * opad;
    const int8_t *Wt = op->wp[0];
    const int32_t *Bk = (const int32_t *)((const uint8_t *)op->wp[0] + op->ip[31]);
    const int nb = mode == Q8CV_U8 ? 1 : 2;
    const uint8_t *Sk = op->nin > 1 && op->in[1] >= 0 ? G->g.t[op->in[1]].data : NULL;
    int32_t *acc = malloc(sizeof(int32_t) * N);
    for (int oy = 0; oy < OH; oy++)
        for (int ox = 0; ox < OW; ox++) {
            memset(acc, 0, sizeof(int32_t) * N);
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++) {
                    const uint8_t *px = X + ((size_t)(oy * S - P + kh + pin) * IWp + (ox * S - P + kw + pin)) * C;
                    const int k0 = st32 ? kh * 32 + kw * C : (kh * KW + kw) * C;     /* stem32: one k-tile per kh */
                    for (int c = 0; c < C; c++) {
                        const int a = px[c];
                        if (!a) continue;
                        for (int n = 0; n < N; n++) acc[n] += a * wtile(Wt, kt, k0 + c, n);
                    }
                }
            uint8_t *yp = Y + ((size_t)(oy + opad) * OWp + ox + opad) * opitch + ocoff;
            for (int n = 0; n < N; n++) {
                const int32_t E = bankw(Bk, nb, n, 0, 0) >> 10, ib = bankw(Bk, nb, n, 0, 1), sh = 24 - E;
                const int32_t v = (acc[n] + ib) >> sh;
                if (mode == Q8CV_U8) { yp[n] = (uint8_t)clampi(v, 0, 255); continue; }
                const int32_t vm = wrap16(v);
                if (mode == Q8CV_V16) { int16_t h = (int16_t)vm; memcpy(yp + 2 * n, &h, 2); continue; }
                int32_t vs;
                if (mode == Q8CV_ADDI) {
                    const int x = Sk[((size_t)(oy + spad) * (OW + 2 * spad) + ox + spad) * spitch + n];
                    vs = sat16(((int64_t)x * R + (1 << (q - 1))) >> q);
                } else {
                    int16_t h;
                    memcpy(&h, Sk + ((size_t)(oy + spad) * (OW + 2 * spad) + ox + spad) * spitch + 2 * n, 2);
                    vs = h;
                }
                yp[n] = (uint8_t)clampi((sat16((int64_t)vm + vs) + (1 << (Q8_KV - 1))) >> Q8_KV, 0, 255);
            }
        }
    free(acc);
}

static void ref_pool(htp_graph *G, const k3_op *op)
{
    ref_pool_buf(G->g.t[op->in[0]].data, G->g.t[op->out[0]].data, IP(2), IP(3), IP(4), IP(5), IP(6), IP(7));
}
static void ref_pool_buf(const uint8_t *X, uint8_t *Y, int IW, int C, int pin, int OH, int OW, int opad)
{
    const int IWp = IW + 2 * pin, OWp = OW + 2 * opad;
    for (int oy = 0; oy < OH; oy++)
        for (int ox = 0; ox < OW; ox++)
            for (int c = 0; c < C; c++) {
                int m = 0;
                for (int kh = 0; kh < 3; kh++)
                    for (int kw = 0; kw < 3; kw++) {
                        const int v = X[((size_t)(2 * oy - 1 + kh + pin) * IWp + 2 * ox - 1 + kw + pin) * C + c];
                        if (v > m) m = v;
                    }
                Y[((size_t)(oy + opad) * OWp + ox + opad) * C + c] = (uint8_t)m;
            }
}

static void ref_dconv(htp_graph *G, const k3_op *op)
{
    const int in16 = IP(1), IW = IP(3), C = IP(4), pin = IP(5), KH = IP(6), KW = IP(7), P = IP(8);
    const int OH = IP(9), OW = IP(10), N = IP(11), kt = IP(13), goal = IP(14), IWp = IW + 2 * pin;
    const uint8_t *Xl = G->g.t[op->in[0]].data, *Xh = in16 ? G->g.t[op->in[1]].data : NULL;
    const int8_t *Wt = op->wp[0];
    const float *cs = (const float *)((const uint8_t *)op->wp[0] + op->ip[31]);
    const float *sA = cs, *b = cs + N, *Bc = cs + N, *Ac = cs + N + 9 * N;
    const float inv = (float)op->fp[0];
    uint8_t *Yl = G->g.t[op->out[0]].data, *Yh = G->g.t[op->out[1]].data;
    float Gc[9 * 1024];
    if (goal) {
        const float *g = G->g.t[op->in[2]].data;
        for (int c = 0; c < 9; c++)
            for (int n = 0; n < N; n++) {
                float v = Bc[c * N + n] + Ac[(c * 3 + 0) * N + n] * g[0];
                v = v + Ac[(c * 3 + 1) * N + n] * g[1];
                v = v + Ac[(c * 3 + 2) * N + n] * g[2];
                Gc[c * N + n] = v;
            }
    }
    int32_t *al = malloc(sizeof(int32_t) * N), *ah = malloc(sizeof(int32_t) * N);
    for (int oy = 0; oy < OH; oy++)
        for (int ox = 0; ox < OW; ox++) {
            memset(al, 0, sizeof(int32_t) * N);
            memset(ah, 0, sizeof(int32_t) * N);
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++) {
                    const size_t po = ((size_t)(oy - P + kh + pin) * IWp + (ox - P + kw + pin)) * C;
                    const int k0 = (kh * KW + kw) * C;
                    for (int c = 0; c < C; c++) {
                        const int a = Xl[po + c], h = in16 ? Xh[po + c] : 0;
                        if (!a && !h) continue;
                        for (int n = 0; n < N; n++) {
                            const int32_t w = wtile(Wt, kt, k0 + c, n);
                            al[n] += a * w;
                            ah[n] += h * w;
                        }
                    }
                }
            const int cls = (oy == 0 ? 0 : oy == OH - 1 ? 2 : 1) * 3 + (ox == 0 ? 0 : ox == OW - 1 ? 2 : 1);
            const size_t pix = (size_t)oy * OW + ox;
            for (int n = 0; n < N; n++) {
                float y;
                if (in16) {
                    float t = (float)ah[n] * 256.0f;
                    t = t + (float)al[n];
                    t = t * sA[n];
                    y = t + b[n];
                } else {
                    y = (float)al[n] * sA[n];
                    y = y + (goal ? Gc[cls * N + n] : b[n]);
                }
                const uint32_t qv = rq16(y, inv);
                Yl[pix * N + n] = (uint8_t)(qv & 255);
                Yh[pix * N + n] = (uint8_t)(qv >> 8);
            }
        }
    free(al);
    free(ah);
}

static void ref_fc(htp_graph *G, const k3_op *op)
{
    const int K = IP(1), N = IP(2), Np = IP(3), mode = IP(4);
    const uint8_t *Xl = G->g.t[op->in[0]].data, *Xh = G->g.t[op->in[1]].data;
    const int8_t *Wt = op->wp[0];
    const float *cs = (const float *)((const uint8_t *)op->wp[0] + op->ip[31]), *sA = cs, *b = cs + Np;
    const float inv = (float)op->fp[0];
    for (int n = 0; n < N; n++) {
        int32_t al = 0, ah = 0;
        for (int k = 0; k < K; k++) {
            const int32_t w = (int32_t)((const uint8_t *)Wt)[((size_t)(n >> 5) * (K / 4) + (k >> 2)) * 128 + (n & 31) * 4 + (k & 3)] - 128;
            al += Xl[k] * w;
            ah += Xh[k] * w;
        }
        float t = (float)ah * 256.0f;
        t = t + (float)al;
        t = t * sA[n];
        const float y = t + b[n];
        if (mode == 1) ((float *)G->g.t[op->out[0]].data)[n] = y;
        else {
            const uint32_t qv = rq16(y, inv);
            ((uint8_t *)G->g.t[op->out[0]].data)[n] = (uint8_t)(qv & 255);
            ((uint8_t *)G->g.t[op->out[1]].data)[n] = (uint8_t)(qv >> 8);
        }
    }
}

void htp_q8_ref(htp_graph *G, int idx)
{
    const k3_op *op = &G->g.ops[idx];
    switch (IP(0)) {
    case Q8_IN: ref_in(G, op); break;
    case Q8_CONV: ref_conv(G, op); break;
    case Q8_POOL: ref_pool(G, op); break;
    case Q8_DCONV: ref_dconv(G, op); break;
    case Q8_FC: ref_fc(G, op); break;
    default: fprintf(stderr, "htp: q8 subkind %d has no CPU reference (cnn kinds: compare with cnn/cnn_q.py)\n", IP(0)); exit(4);
    }
}

/* HTP_Q8STAT=1 with --prof: q8 kernel stage counters (probe 30, read and reset), per run */
void htp_q8_stat_print(int iters)
{
    uint64_t st[16] = {0};
    int64_t s1[1];
    htp_probe(30, st, 0, st, 128, s1, 1);
    const char *nm[7] = {"dma_in_wait", "pack", "hmx", "assemble_epi", "dma_out_wait", "weights_wait", "conv_calls"};
    printf("Q8STAT per run (ms):");
    for (int i = 0; i < 6; i++) printf(" %s %.3f", nm[i], st[i] / 19200.0 / iters);
    printf(" %s %.1f wpf_in %.1f wpf_next %.1f wpf_clean %.1f\n", nm[6], (double)st[6] / iters, (double)st[7] / iters, (double)st[8] / iters, (double)st[9] / iters);
    printf("Q8STAT_CNN");
    printf(" st7 %.1f | cnn us: 8 %.1f 9 %.1f 10 %.1f 11 %.1f 12 %.1f 13 %.1f 14 %.1f 15 %.1f\n", (double)st[7] / iters, st[8] / 19.2 / iters, st[9] / 19.2 / iters,
           st[10] / 19.2 / iters, st[11] / 19.2 / iters, st[12] / 19.2 / iters, st[13] / 19.2 / iters, st[14] / 19.2 / iters,
           st[15] / 19.2 / iters);      /* cnn kinds (mbhtp_cnn.c): counters 8..15 */
}
/* HTP_Q8STAT=2: per-op stage table (probe 30, n = 1), us per run */
void htp_q8_opstat_print(htp_graph *G, int iters)
{
    static uint64_t t[64][16];
    int64_t s1[1];
    if (htp_probe(30, t, 1, t, (int)sizeof t, s1, 1)) return;
    if (iters <= 0) return;
    for (int i = 0; i < G->g.n_ops; i++) {
        if (G->tab[i].kind != MBH_Q8) continue;
        for (int k = 0; k < 64; k++) {
            if (t[k][8] != G->tab[i].w || !t[k][0]) continue;
            const double f = 1.0 / 19.2 / iters;
            printf("Q8OP %2d sub %d total %7.1f pro %6.1f dmaw %6.1f hmx %6.1f wslot %6.1f join %6.1f tail %6.1f nblk %d | pack %6.1f out %6.1f pool %6.1f | pro_dma %5.1f pro_pack %5.1f plan %5.1f issued %5.1f\n", i,
                   (int)G->tab[i].ip[0], t[k][0] * f, t[k][1] * f, t[k][2] * f, t[k][3] * f, t[k][4] * f, t[k][5] * f, t[k][6] * f, (int)t[k][7], t[k][9] * f, t[k][10] * f, t[k][11] * f, t[k][12] * f, t[k][13] * f, t[k][14] * f, t[k][15] * f);
        }
    }
}

/* q8bw: UDMA DDR -> VTCM read bandwidth with 1 and 2 issuing threads (probe 31) */
int htp_q8_bw(int argc, char **argv)
{
    (void)argc; (void)argv;
    for (int th = 1; th <= 4; th += (th == 2 ? 1 : 1))
        for (int kb = (th >= 3 ? 2 : 256); kb <= 4096; kb *= 4) {
            if (th == 2 && kb < 256) continue;
            int32_t a[3] = {th, 16, kb};
            int64_t st[3] = {0};
            uint8_t d[4];
            int e = htp_probe(31, a, 12, d, 4, st, 3);
            const double s0 = st[1] / 19.2e6, s1 = st[2] / 19.2e6, mb = 16.0 * 1048576 * (th == 2 ? 2 : 1);
            const double t = th != 2 ? s0 : (s0 > s1 ? s0 : s1);
            printf("Q8BW rc=%d mode=%d chunk_KB=%d MB=%.0f GB/s=%.1f (t0 %.2f ms t1 %.2f ms)\n", e, th, kb, mb / 1048576, mb / t / 1e9, s0 * 1e3, s1 * 1e3);
        }
    return 0;
}
