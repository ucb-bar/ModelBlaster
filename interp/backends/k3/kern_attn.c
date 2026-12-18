/* Fused attention for the plan interpreter.
 *
 * Pattern (found at load time, k3_attn_fuse): S = bmm_strided(Q, K^T) [-> mul_scalar c] [-> ewise2 add mask]
 * -> softmax (rows) -> O = bmm_strided(P, V), every intermediate read only inside the chain; and every sdpa
 * op. The chain runs as one op at the position of the final bmm (all inputs exist by then); the other chain
 * ops are skipped (impl 2). No score matrix is materialised: each unit is one (batch, row block) and keeps
 * its scores in L1/L2.
 *
 * mode 1 (fp32): Q K^T and P V with the RVV fp32 GEMM, accurate exp; held to the fp32 slot bound.
 * mode 3 (int8): Q rows quantised per row (absmax / 127); K smoothed (the per-channel mean over keys is
 *   subtracted: softmax is invariant to the per-query constant q . kmean this removes) and quantised per
 *   key; Q K^T on the IME (s8 x s8). Scores t = acc sq sk c log2e + mask log2e, softmax in base 2 with a
 *   degree-4 exp2; the unnormalised probabilities e in (0, 1] quantised as u8 = round(255 e); V quantised
 *   per channel over keys; P V on the IME (u8 x s8); O = acc sv / (255 sum e). An fp32-island numerics
 *   change, checked by the per-model accuracy metrics, not by bit-exactness.
 */
#include <math.h>
#include <riscv_vector.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mb_interp.h"

int k3_attn_mode = 0;
int k3_attn9_rb = 256;        /* (k3_a100ime) --attn9-rb: query rows per mode-9 unit (multiple of 32) */
int k3_attn9_auto = 1;        /* (k3_a100ime, Q635) --attn9-auto 0/1: with --attn 0 and --hime on, every fp16 attention chain
                                 the A100 IME can take runs as mode 9 (others stay unfused); --attn N != 0 is unchanged */
int k3_attn9_s16 = 0;         /* (k3_a100ime) --attn9-s16 0/1: scores rounded to binary16 (as the unfused chain) by the IME
                                 register epilogue; 0: fp32 scores */
int k3_attn_i8_min = 128;     /* --attn 5: int8 path when N >= this, fp32 fused below */
static int g_dbg = -1;          /* K3_ATTN_DBG bits: 1 no K smoothing, 2 fp32 P V (int8 Q K^T only) */
static uint64_t g_tprep, g_tprepa, g_tmask, g_tunit, g_tcvt, g_tm1, g_nm1, g_tm1p;
static uint64_t g_ph[16][6], g_ph1[16][6];
int k3_smvec2 = -1;           /* --smvec2 0/1: per-row softmax max / sums by register slides (-1 auto: A100) */
int k3_smvec = 0;            /* --smvec 0/1: strided-vector per-row softmax loops (board: A100 CLIPSeg 109.5 -> 112.4 ms, strided ops element-serial; X100 neutral): off */    /* per worker: q, qk, softmax, ppack, pv */
static long g_ncall;

#ifndef K3_NO_IME
__asm__(".macro k3a_vmadot vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (3<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x71<<25))\n"
        ".endm\n"
        ".macro k3a_vmadotus vd, vs1, vs2\n"            /* funct3 1: A unsigned x B signed */
        " .word (0x2b | (\\vd<<7) | (1<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x71<<25))\n"
        ".endm\n"
        ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
        " .set v\\n, \\n\n"
        ".endr\n");
#define VMADOT(c, a, b) __asm__ volatile("k3a_vmadot %0, %1, %2" : "+vr"(c) : "vr"(a), "vr"(b))
#define VMADOTUS(c, a, b) __asm__ volatile("k3a_vmadotus %0, %1, %2" : "+vr"(c) : "vr"(a), "vr"(b))
/* A100 only (k3_kernopt3 probes): smt.vpack.vv vd, vs1, vs2, imm (f7 0x33): vd|vd+1 = vs1, vs2 interleaved in chunks
 * of SEW bytes (imm 0) or 16 bytes (imm 1) */
__asm__(".macro k3a_vpack0 vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (0<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x33<<25))\n"
        ".endm\n");
#define ZIP_SEW(d, a, b) __asm__ volatile("k3a_vpack0 %0, %1, %2" : "=&vr"(d) : "vr"(a), "vr"(b))
#define A_E8M1(n) __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"((long)(n)))
#define A_E64M1(n) __asm__ volatile("vsetvli zero, %0, e64, m1, ta, ma" ::"r"((long)(n)))
#endif
extern int k3_vpack, k3_gload;
void k3_pack_vpack_rows(const int8_t *r0, size_t K, int nrows, int8_t *d0, size_t dstr);

#define NBT 4
#define MBT 2
static __thread int TM, TN, TK;

static void tiles(void)
{
    if (TM) return;
    size_t vb = __riscv_vlenb();
    if (vb == 128) { TM = 8; TN = 8; TK = 16; }
    else if (vb == 32) { TM = 4; TN = 4; TK = 8; }
}

static void *xalloc(size_t n)
{
    void *p = aligned_alloc(64, (n + 127) & ~(size_t)63);
    memset(p, 0, (n + 127) & ~(size_t)63);
    return p;
}

static __thread void *scr_p[8];
static __thread size_t scr_n[8];
static void *scratch(int i, size_t n)
{
    if (scr_n[i] < n) {
        free(scr_p[i]);
        scr_n[i] = (n + 4095) & ~(size_t)4095;
        scr_p[i] = aligned_alloc(64, scr_n[i]);
    }
    return scr_p[i];
}

typedef struct {
    int B0, B1, M, N, D, DV, NB;
    int qt, kt, vt, ot, mt;                 /* tensor ids; mt -1: no mask */
    int64_t qo, qs0, qs1, qsm, ko, ks0, ks1, ksn, vo, vs0, vs1, vsn, oo, os0, os1, osm;
    float scale;
    int64_t *mrow, msn;                     /* mask: element (row r, key n) at mrow[r] + n msn */
    int mask_shared;                        /* mask rows identical for every batch */
    int ops[5], oimpl[5], nops, mode;
    /* int8 geometry and per-call buffers */
    int RB, nrb, Npad, NKT, Dp, ksq, ksp, DVp, ndvb;
    int8_t *k8;                             /* [NB][Npad*Dp] IME B layout */
    float *skp;                             /* [NB][NKT][T] */
    int8_t *v8;                             /* [NB][DVp*Npad] IME B layout (n = dv, k = key) */
    float *svp;                             /* [NB][DVp/TN][T] */
    float *kmean, *vsc, *vinv;              /* [NB][Dp] K channel means; [NB][DVp] V scales and inverses */
    float *mp;                              /* [nmask][MBT][NKT][T] additive pattern (log2 domain), or [NKT][T] */
    int nmask;
    float *kt32;                            /* fp32 mode: [NB][D][N] */
    float *vt32;                            /* fp32 mode, binary16 V: [NB][N][DV] */
    /* binary16 operands (fp16 / mixed builds): Q, K, V, mask, O widened to fp32 views per call (exact), the
     * fused fp32 or int8 kernel runs on the views, O rounded once to fp16. The chain's fp16 intermediates
     * (scores, probabilities) stay fp32 inside the fused op: a numerics change held to the --attn-check
     * bound, like the int8 modes. */
    int f16, nh, hid[5];
    float *hbuf[5];
    /* (k3_a100ime) mode 9: binary16 chain on the A100 IME (kern_hime.c); K / V of every batch packed per call */
    void *hk, *hv;                          /* NB descriptors each (k3_hime_wsize bytes) */
    int8_t *kp, *vp;                        /* [NB][k3_hime_wbytes] */
    size_t kwb, vwb;
} attn_d;

/* ======================================================================== matching */
static int64_t tbytes(mbpi_graph *g, int id) { return g->t[id].nelem * (int64_t)mbpi_esz(g->t[id].dtype); }
static int overlap(mbpi_graph *g, int a, int b)
{
    const char *pa = g->t[a].data, *pb = g->t[b].data;
    return pa < pb + tbytes(g, b) && pb < pa + tbytes(g, a);
}

/* the next op after `from` that reads tensor `t` (same data pointer and size); -1 if none */
static int next_reader(mbpi_graph *g, int from, int t, int *slot)
{
    for (int j = from + 1; j < g->n_ops; j++)
        for (int s = 0; s < g->ops[j].nin; s++) {
            int u = g->ops[j].in[s];
            if (g->t[u].data == g->t[t].data && g->t[u].nelem == g->t[t].nelem) { *slot = s; return j; }
        }
    return -1;
}

static int bmm_contig_out(const int64_t *p)        /* C = [B0][B1][M][N] dense */
{
    const int64_t B1 = p[1], M = p[2], N = p[4];
    return p[15] == 0 && p[19] == 1 && p[18] == N && (B1 == 1 || p[17] == M * N) &&
           (p[0] == 1 || p[16] == B1 * M * N) && p[20] == p[0] * B1 * M * N;
}

static attn_d *match_chain(mbpi_graph *g, int i0)
{
    mbpi_op *b1 = &g->ops[i0];
    const int64_t *p = b1->ip;
    if (b1->kind != K_BMM_STRIDED || p[9] != 1 || p[13] != 1 || !bmm_contig_out(p)) return NULL;
    attn_d a = {0};
    a.B0 = (int)p[0]; a.B1 = (int)p[1]; a.M = (int)p[2]; a.D = (int)p[3]; a.N = (int)p[4];
    a.qt = b1->in[0]; a.kt = b1->in[1];
    a.qo = p[5]; a.qs0 = p[6]; a.qs1 = p[7]; a.qsm = p[8];
    a.ko = p[10]; a.ks0 = p[11]; a.ks1 = p[12]; a.ksn = p[14];
    a.scale = 1.0f;
    a.mt = -1;
    a.ops[a.nops++] = i0;
    int cur = b1->out[0], j, slot;
    int64_t rows = (int64_t)a.B0 * a.B1 * a.M;
    for (;;) {
        j = next_reader(g, a.ops[a.nops - 1], cur, &slot);
        if (j < 0 || a.nops >= 4) return NULL;
        mbpi_op *o = &g->ops[j];
        if (o->kind == K_MUL_SCALAR && o->ip[0] == rows * a.N && a.nops == 1) {
            a.scale = (float)o->fp[0];
        } else if (o->kind == K_EWISE2 && o->ip[0] == 0 && o->fp[0] == 1.0 && a.mt < 0) {
            const int64_t *d = o->ip + 1, *sa = o->ip + 7 + 6 * slot, *sb = o->ip + 7 + 6 * (1 - slot);
            int64_t n = 1, st = 1;
            for (int k = 5; k >= 0; k--) {                   /* chain operand dense in the 6-d space */
                if (d[k] > 1 && sa[k] != st) return NULL;
                st *= d[k];
                n *= d[k];
            }
            if (n != rows * a.N || d[5] % a.N || (sb[5] != 0 && sb[5] != 1)) return NULL;
            a.mt = o->in[1 - slot];
            a.msn = sb[5];
            a.mrow = malloc(sizeof(int64_t) * rows);
            for (int64_t r = 0; r < rows; r++) {
                int64_t f = r * a.N, i5 = f % d[5], t = f / d[5], off = i5 * sb[5];
                for (int k = 4; k >= 0; k--) { off += (t % d[k]) * sb[k]; t /= d[k]; }
                a.mrow[r] = off;
            }
            a.mask_shared = 1;
            for (int64_t r = 0; r < rows; r++)
                if (a.mrow[r] != a.mrow[r % a.M]) { a.mask_shared = 0; break; }
        } else if (o->kind == K_SOFTMAX && o->ip[0] == rows && o->ip[1] == a.N) {
            a.ops[a.nops++] = j;
            cur = o->out[0];
            break;
        } else return NULL;
        a.ops[a.nops++] = j;
        cur = o->out[0];
    }
    /* final bmm: A = the softmax output, dense [B0][B1][M][N]; V with unit dv stride; O unit dv stride */
    int jb = -1;
    for (int k = a.ops[a.nops - 1] + 1; k < g->n_ops && jb < 0; k++) {
        mbpi_op *o = &g->ops[k];
        for (int s = 0; s < o->nin; s++)
            if (overlap(g, o->in[s], cur)) {
                if (o->kind != K_BMM_STRIDED || s != 0) return NULL;
                jb = k;
                break;
            }
    }
    if (jb < 0) return NULL;
    mbpi_op *b2 = &g->ops[jb];
    const int64_t *q = b2->ip;
    const char *pa = (const char *)g->t[b2->in[0]].data + q[5] * (int64_t)mbpi_esz(g->t[b2->in[0]].dtype);
    if (pa != (const char *)g->t[cur].data || q[0] != a.B0 || q[1] != a.B1 || q[2] != a.M || q[3] != a.N ||
        q[9] != 1 || q[8] != a.N || (a.B1 > 1 && q[7] != (int64_t)a.M * a.N) ||
        (a.B0 > 1 && q[6] != (int64_t)a.B1 * a.M * a.N) || q[14] != 1 || q[19] != 1)
        return NULL;
    a.DV = (int)q[4];
    a.vt = b2->in[1]; a.vo = q[10]; a.vs0 = q[11]; a.vs1 = q[12]; a.vsn = q[13];
    a.ot = b2->out[0]; a.oo = q[15]; a.os0 = q[16]; a.os1 = q[17]; a.osm = q[18];
    a.ops[a.nops++] = jb;
    /* intermediates (every chain op's output but the last) read by nothing outside the chain, not outputs;
     * Q, K, V, mask not written between the first and the last chain op */
    for (int c = 0; c < a.nops - 1; c++) {
        int t = g->ops[a.ops[c]].out[0];
        for (int k = 0; k < g->n_ops; k++) {
            int inchain = 0;
            for (int e = 0; e < a.nops; e++) inchain |= a.ops[e] == k;
            if (inchain) continue;
            for (int s = 0; s < g->ops[k].nin; s++)
                if (overlap(g, g->ops[k].in[s], t)) return NULL;
        }
        for (int s = 0; s < g->n_out; s++)
            if (overlap(g, g->outputs[s], t)) return NULL;
    }
    for (int k = a.ops[0] + 1; k < jb; k++) {
        int inchain = 0;
        for (int e = 0; e < a.nops; e++) inchain |= a.ops[e] == k;
        if (inchain) continue;
        for (int s = 0; s < g->ops[k].nout; s++) {
            int w = g->ops[k].out[s];
            if (overlap(g, w, a.qt) || overlap(g, w, a.kt) || overlap(g, w, a.vt) || (a.mt >= 0 && overlap(g, w, a.mt)))
                return NULL;
        }
    }
    attn_d *r = malloc(sizeof a);
    *r = a;
    return r;
}

static attn_d *match_sdpa(mbpi_graph *g, int i)
{
    mbpi_op *o = &g->ops[i];
    attn_d a = {0};
    const int BH = (int)o->ip[0], S = (int)o->ip[1], D = (int)o->ip[2], T = o->ip[3] ? (int)o->ip[3] : S;   /* T: Skv (vq-ports) */
    a.B0 = 1; a.B1 = BH; a.M = S; a.N = T; a.D = D; a.DV = D;
    a.qt = o->in[0]; a.kt = o->in[1]; a.vt = o->in[2]; a.ot = o->out[0]; a.mt = -1;
    a.qs1 = a.os1 = (int64_t)S * D;
    a.ks1 = a.vs1 = (int64_t)T * D;
    a.qsm = a.ksn = a.vsn = a.osm = D;
    a.scale = 1.0f / sqrtf((float)D);
    a.ops[a.nops++] = i;
    attn_d *r = malloc(sizeof a);
    *r = a;
    return r;
}

static void geometry(attn_d *a)
{
    tiles();
    a->NB = a->B0 * a->B1;
#ifndef K3_NO_IME
    if (a->mode == 9) {                         /* (k3_a100ime) IME binary16 attention */
        a->RB = k3_attn9_rb > 0 ? (k3_attn9_rb + 31) / 32 * 32 : 128;
        a->nrb = (a->M + a->RB - 1) / a->RB;
        a->kwb = k3_hime_wbytes(a->N, a->D);
        a->vwb = k3_hime_wbytes(a->DV, a->N);
        a->kp = xalloc((size_t)a->NB * a->kwb);
        a->vp = xalloc((size_t)a->NB * a->vwb);
        a->hk = xalloc((size_t)a->NB * k3_hime_wsize());
        a->hv = xalloc((size_t)a->NB * k3_hime_wsize());
        return;
    }
#endif
    if (a->mode >= 3 && TM) {
        const int T = TM * TN;
        a->RB = MBT * TM;
        a->nrb = (a->M + a->RB - 1) / a->RB;
        a->Npad = (a->N + NBT * TN - 1) / (NBT * TN) * (NBT * TN);
        a->NKT = a->Npad / TN;
        a->Dp = (a->D + TK - 1) / TK * TK;
        a->ksq = a->Dp / TK;
        a->ksp = a->Npad / TK;
        a->DVp = (a->DV + NBT * TN - 1) / (NBT * TN) * (NBT * TN);
        a->ndvb = a->DVp / (NBT * TN);
        a->k8 = xalloc((size_t)a->NB * a->Npad * a->Dp);
        a->skp = xalloc(sizeof(float) * a->NB * a->NKT * T);
        a->v8 = xalloc((size_t)a->NB * a->DVp * a->Npad);
        a->svp = xalloc(sizeof(float) * a->NB * (a->DVp / TN) * T);
        a->kmean = xalloc(sizeof(float) * (size_t)a->NB * a->Dp);
        a->vsc = xalloc(sizeof(float) * (size_t)a->NB * a->DVp);
        a->vinv = xalloc(sizeof(float) * (size_t)a->NB * a->DVp);
        a->nmask = a->mt < 0 ? 0 : (a->mask_shared ? 1 : a->NB) * a->nrb;
        if (a->mt < 0) {                            /* padding keys only */
            a->mp = xalloc(sizeof(float) * a->NKT * T);
            for (int kt = 0; kt < a->NKT; kt++)
                for (int e = 0; e < T; e++) a->mp[kt * T + e] = kt * TN + e % TN < a->N ? 0.0f : -INFINITY;
        } else {
            a->mp = xalloc(sizeof(float) * (size_t)a->nmask * MBT * a->NKT * T);
        }
    } else {
        a->mode = 1;
        a->RB = 32;
        a->nrb = (a->M + 31) / 32;
        a->kt32 = xalloc(sizeof(float) * (size_t)a->NB * a->D * a->N);
        a->vt32 = xalloc(sizeof(float) * (size_t)a->NB * a->N * a->DV);   /* binary16 V widened per call */
    }
}

int k3_attn_fuse(mbpi_graph *g)
{
    extern int k3_hime;
    int am = k3_attn_mode;
#ifndef K3_NO_IME
    if (!am && k3_attn9_auto && k3_hime && __riscv_vlenb() == 128) am = -9;   /* (Q635) auto: eligible chains only */
#endif
    if (!am) return 0;
    int n = 0;
    for (int i = 0; i < g->n_ops; i++) {
        attn_d *a = NULL;
        if (g->ops[i].kind == K_SDPA) a = match_sdpa(g, i);
        else if (g->ops[i].kind == K_BMM_STRIDED && g->ops[i].impl != 2) a = match_chain(g, i);
        if (!a) continue;
        a->mode = am;
        if (k3_attn_mode == 5) a->mode = (int64_t)a->N >= k3_attn_i8_min ? 3 : 1;   /* auto: int8 for long key sets */
        if (k3_attn_mode == 7) a->mode = (int64_t)a->N >= k3_attn_i8_min ? 6 : 1;   /* auto with 16-bit Q */
        if (am == 9 || am == -9) {                   /* (k3_a100ime) IME binary16 chain: A100, every operand binary16 */
            const int ids[4] = {a->qt, a->kt, a->vt, a->ot};
            int ok = __riscv_vlenb() == 128 && a->D >= 8;
            for (int k = 0; k < 4; k++) ok &= g->t[ids[k]].dtype == DT_F16;
            if (a->mt >= 0) ok &= g->t[a->mt].dtype == DT_F16 || g->t[a->mt].dtype == DT_F32;
            a->mode = ok ? 9 : am == -9 ? 0 : 1;
        }
        if (!a->mode) continue;                      /* auto: not eligible, the chain stays unfused */
#ifdef K3_NO_IME
        a->mode = 1;
#endif
        geometry(a);
        if (a->mode != 9) {
            const int ids[5] = {a->qt, a->kt, a->vt, a->mt, a->ot};
            for (int k = 0; k < 5; k++) {
                if (ids[k] < 0 || g->t[ids[k]].dtype != DT_F16) continue;
                int dup = 0;
                for (int h = 0; h < a->nh; h++) dup |= a->hid[h] == ids[k];
                if (dup) continue;
                a->hid[a->nh] = ids[k];
                a->hbuf[a->nh++] = xalloc(sizeof(float) * (size_t)g->t[ids[k]].nelem);
            }
            a->f16 = a->nh > 0;
        }
        for (int e = 0; e < a->nops; e++) a->oimpl[e] = g->ops[a->ops[e]].impl;
        for (int e = 0; e < a->nops - 1; e++) g->ops[a->ops[e]].impl = 2;
        mbpi_op *h = &g->ops[a->ops[a->nops - 1]];
        h->impl = 3;
        h->prep.wpack = a;
        n++;
    }
    return n;
}

void k3_attn_report(mbpi_graph *g, const char *tag)
{
    int n = 0, first = 1;
    for (int i = 0; i < g->n_ops; i++)
        if (g->ops[i].impl == 3) {
            attn_d *a = g->ops[i].prep.wpack;
            if (first)
                printf("ATTN %s mode=%d B=%dx%d M=%d N=%d D=%d DV=%d scale=%g mask=%d shared=%d f16=%d ops=", tag, a->mode,
                       a->B0, a->B1, a->M, a->N, a->D, a->DV, a->scale, a->mt >= 0, a->mask_shared, a->f16);
            if (first) for (int e = 0; e < a->nops; e++) printf("%s%s", e ? "," : "", mbpi_kind_names[g->ops[a->ops[e]].kind]);
            if (first) printf("\n");
            first = 0;
            n++;
        }
    printf("ATTN %s fused_groups=%d\n", tag, n);
}

/* ======================================================================== shared math */
static inline vfloat32m4_t vexp_acc(vfloat32m4_t x, size_t vl)     /* as kern_opt.c's vexp */
{
    x = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(x, -87.3f, vl), 88.3f, vl);
    vfloat32m4_t t = __riscv_vfmul_vf_f32m4(x, 1.44269504088896341f, vl);
    vint32m4_t n = ((k3_frm_bits() & 2) ? __riscv_vfcvt_x_f_v_i32m4(t, vl) : __riscv_vfcvt_x_f_v_i32m4(t, vl));
    vfloat32m4_t nf = __riscv_vfcvt_f_x_v_f32m4(n, vl);
    vfloat32m4_t r = __riscv_vfnmsac_vf_f32m4(x, 0.693359375f, nf, vl);
    r = __riscv_vfnmsac_vf_f32m4(r, -2.12194440e-4f, nf, vl);
    vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.9875691500e-4f, vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.3981999507e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(8.3334519073e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(4.1665795894e-2f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.6666665459e-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(5.0000001201e-1f, vl), vl);
    vfloat32m4_t r2 = __riscv_vfmul_vv_f32m4(r, r, vl);
    p = __riscv_vfmadd_vv_f32m4(p, r2, __riscv_vfadd_vf_f32m4(r, 1.0f, vl), vl);
    vint32m4_t e = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(n, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(e), vl);
}

/* vexp_acc with the dynamic rounding mode (the caller has checked frm == RNE): the same values without the two frm writes
 * of the static-RNE convert */
static inline vfloat32m4_t vexp_dyn(vfloat32m4_t x, size_t vl)
{
    x = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(x, -87.3f, vl), 88.3f, vl);
    vfloat32m4_t t = __riscv_vfmul_vf_f32m4(x, 1.44269504088896341f, vl);
    vint32m4_t n = __riscv_vfcvt_x_f_v_i32m4(t, vl);
    vfloat32m4_t nf = __riscv_vfcvt_f_x_v_f32m4(n, vl);
    vfloat32m4_t r = __riscv_vfnmsac_vf_f32m4(x, 0.693359375f, nf, vl);
    r = __riscv_vfnmsac_vf_f32m4(r, -2.12194440e-4f, nf, vl);
    vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.9875691500e-4f, vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.3981999507e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(8.3334519073e-3f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(4.1665795894e-2f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.6666665459e-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(5.0000001201e-1f, vl), vl);
    vfloat32m4_t r2 = __riscv_vfmul_vv_f32m4(r, r, vl);
    p = __riscv_vfmadd_vv_f32m4(p, r2, __riscv_vfadd_vf_f32m4(r, 1.0f, vl), vl);
    vint32m4_t e = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(n, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(e), vl);
}

/* 2^t for t <= 0 (t clamped at -126), degree-4 Taylor on [-1/2, 1/2]: relative error < 5e-5 */
static inline vfloat32m4_t vexp2_fast(vfloat32m4_t t, size_t vl)
{
    t = __riscv_vfmax_vf_f32m4(t, -125.0f, vl);
    vint32m4_t n = ((k3_frm_bits() & 2) ? __riscv_vfcvt_x_f_v_i32m4(t, vl) : __riscv_vfcvt_x_f_v_i32m4(t, vl));
    vfloat32m4_t f = __riscv_vfsub_vv_f32m4(t, __riscv_vfcvt_f_x_v_f32m4(n, vl), vl);
    vfloat32m4_t p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(f, 9.6181291e-3f, vl), 5.5504109e-2f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 2.4022651e-1f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 6.9314718e-1f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 1.0f, vl);
    vint32m4_t bits = __riscv_vadd_vv_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(p), __riscv_vsll_vx_i32m4(n, 23, vl), vl);
    return __riscv_vreinterpret_v_i32m4_f32m4(bits);
}

static inline int64_t qbase(attn_d *a, int bt) { return a->qo + (int64_t)(bt / a->B1) * a->qs0 + (int64_t)(bt % a->B1) * a->qs1; }
static inline int64_t kbase(attn_d *a, int bt) { return a->ko + (int64_t)(bt / a->B1) * a->ks0 + (int64_t)(bt % a->B1) * a->ks1; }
static inline int64_t vbase(attn_d *a, int bt) { return a->vo + (int64_t)(bt / a->B1) * a->vs0 + (int64_t)(bt % a->B1) * a->vs1; }
static inline int64_t obase(attn_d *a, int bt) { return a->oo + (int64_t)(bt / a->B1) * a->os0 + (int64_t)(bt % a->B1) * a->os1; }

typedef struct { mbpi_graph *g; attn_d *a; int h, rb; } actx;   /* rb: rows per fp32-mode unit */   /* h: binary16 tensors read / written in place (bits AH_*) */
#define AH_Q 1
#define AH_K 2
#define AH_V 4
#define AH_M 8
#define AH_O 16
extern int k3_attn_check;
int k3_attn_qkf = -1;         /* --attn-qkf 0/1 (-1 auto: A100): fused 16-bit Q K passes, scores stored in place */
int k3_attn_smf = -1;         /* --attn-smf 0/1/2 (-1 auto = 2 on the A100): register-resident softmax rows, P packed in the softmax; 2: + m2 reduction tails, dynamic RNE when frm is RNE */
int k3_attn_xpd = -1;         /* --attn-xpd 0/1 (-1 auto: on): X100 softmax stores P straight into the P V A layout (k3_kernopt8) */
int k3_attn_np = 0;           /* --attn-np N: units of one head per K / V pass under --attn-x26 (0 auto: 4; board a6: CLIPSeg 4 X100 np 1 / 2 / 3 / 4: 168.6 / 159.0 / 157.3 / 156.8 ms; k3_kernopt9) */
int k3_attn_x26 = -1;         /* --attn-x26 0/1 (-1 auto: X100 modes 3 / 6): attention K loops in 2 x 6 blocks (k3_kernopt9) */
int k3_attn_xq = -1;          /* --attn-xq 0/1 (-1 auto: X100, D = Dp = 64): Q rows quantised straight into the A layout (k3_kernopt9) */
int k3_attn_xpa = -1;         /* --attn-xpa 0/1 (-1 auto: X100, D, DV <= 64): K mean / V absmax in one pass over the rows (k3_kernopt9) */
int k3_attn_xpb = -1;         /* --attn-xpb 0/1 (-1 auto: X100, D = DV = 64): vector K / V key-block quantisation and packing (k3_kernopt9) */
int k3_attn_xpp = -1;         /* --attn-xpp 0/1 (-1 auto: on): X100 P tiles -> A layout by e32 segment load / strided store */
int k3_attn_pvst = -1;        /* --attn-pvst 0/1 (-1 auto: on): P V output tiles through the GEMM fp16 / fp32 block store */
int k3_attn_grp = -1;         /* --attn-grp 0/1 (-1 auto: A100): grouped K / V key-block quantisation */
int k3_attn_h16 = 1;          /* --attn-h16 0/1: int8 modes read binary16 Q / K / V / mask and write binary16 O in place
                                 (exact widening on load, the conversion pass's RNE narrowing on store) instead of whole-
                                 tensor fp32 views per call: byte-identical */
/* element i of a tensor of fp32 (h 0) or binary16 (h 1) */
#define FP(p, h, i) ((const void *)((const char *)(p) + ((int64_t)(i) << ((h) ? 1 : 2))))
static inline vfloat32m4_t ldf(const void *p, int h, size_t vl)
{
    return h ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2((const _Float16 *)p, vl), vl) : __riscv_vle32_v_f32m4((const float *)p, vl);
}

/* ======================================================================== fp32 fused */
/* k3_sgemm_rows at LMUL 4 (--attn-m1lm, auto): the same per-element fmacc chain over k (so the same bytes), half the
 * column chunks (N = 73 keys: one chunk instead of 64 + 9 on the A100) */
int k3_attn_m1lm = 0;         /* board kernopt5 sv2: SmolVLA fp32-mode attention 80.0 (m4) vs 77.5 ms (m2) */
int k3_attn_m1rb = 0;         /* --attn-m1rb: rows per fp32-mode unit (0 auto: 8 when 32-row units leave workers idle) */
int k3_attn_m1f = -1;         /* --attn-m1f 0/1 (-1 auto: A100): fp32-mode K transposes by strided vector stores, Q rows widened by
                                 scalar code (no scalar reads of vector-written lines in the Q K GEMM), each softmax row held in
                                 one register when N <= VLMAX e32 m4 (one load, one store), dynamic RNE when frm is RNE */
static inline int m1f_on(void) { return k3_attn_m1f > 0 || (k3_attn_m1f < 0 && __riscv_vlenb() == 128); }
static void sgemm_rows4(const float *A, int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc, int m0, int m1,
                        int K, int N)
{
    for (int n0 = 0; n0 < N;) {
        size_t vl = __riscv_vsetvl_e32m4(N - n0);
        int m = m0;
        for (; m + 4 <= m1; m += 4) {
            vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), c1 = c0, c2 = c0, c3 = c0;
            const float *a0 = A + (size_t)m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
            const float *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) {
                vfloat32m4_t bv = __riscv_vle32_v_f32m4(b, vl);
                c0 = __riscv_vfmacc_vf_f32m4(c0, a0[k], bv, vl);
                c1 = __riscv_vfmacc_vf_f32m4(c1, a1[k], bv, vl);
                c2 = __riscv_vfmacc_vf_f32m4(c2, a2[k], bv, vl);
                c3 = __riscv_vfmacc_vf_f32m4(c3, a3[k], bv, vl);
            }
            __riscv_vse32_v_f32m4(C + (size_t)m * ldc + n0, c0, vl);
            __riscv_vse32_v_f32m4(C + (size_t)(m + 1) * ldc + n0, c1, vl);
            __riscv_vse32_v_f32m4(C + (size_t)(m + 2) * ldc + n0, c2, vl);
            __riscv_vse32_v_f32m4(C + (size_t)(m + 3) * ldc + n0, c3, vl);
        }
        for (; m < m1; m++) {
            vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            const float *a0 = A + (size_t)m * lda, *b = B + n0;
            for (int k = 0; k < K; k++, b += ldb) c0 = __riscv_vfmacc_vf_f32m4(c0, a0[k], __riscv_vle32_v_f32m4(b, vl), vl);
            __riscv_vse32_v_f32m4(C + (size_t)m * ldc + n0, c0, vl);
        }
        n0 += (int)vl;
    }
}
/* --attn-m1f: 8 rows per B row load at the smallest LMUL that holds N in one chunk (m1 / m2; A100 cost per instruction
 * scales with LMUL, not vl: N = 23 at m1 4 cycles per fmacc vs m2 5; N = 64 at m2 in one chunk), 4 rows at m4 (N <= 128);
 * the same fmacc chain over k per element */
#define SG8(LM, T) static void sgemm8_##LM(const float *A, int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc, int nr, int K, int N) \
{                                                                                                                       \
    const size_t vl = __riscv_vsetvl_e32##LM(N);                                                                        \
    int m = 0;                                                                                                          \
    for (; m + 8 <= nr; m += 8) {                                                                                       \
        T c0 = __riscv_vfmv_v_f_f32##LM(0.0f, vl), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;       \
        const float *a0 = A + (size_t)m * lda, *b = B;                                                                  \
        for (int k = 0; k < K; k++, b += ldb) {                                                                         \
            const T bv = __riscv_vle32_v_f32##LM(b, vl);                                                                \
            c0 = __riscv_vfmacc_vf_f32##LM(c0, a0[k], bv, vl);                                                          \
            c1 = __riscv_vfmacc_vf_f32##LM(c1, a0[lda + k], bv, vl);                                                    \
            c2 = __riscv_vfmacc_vf_f32##LM(c2, a0[2 * lda + k], bv, vl);                                                \
            c3 = __riscv_vfmacc_vf_f32##LM(c3, a0[3 * lda + k], bv, vl);                                                \
            c4 = __riscv_vfmacc_vf_f32##LM(c4, a0[4 * lda + k], bv, vl);                                                \
            c5 = __riscv_vfmacc_vf_f32##LM(c5, a0[5 * lda + k], bv, vl);                                                \
            c6 = __riscv_vfmacc_vf_f32##LM(c6, a0[6 * lda + k], bv, vl);                                                \
            c7 = __riscv_vfmacc_vf_f32##LM(c7, a0[7 * lda + k], bv, vl);                                                \
        }                                                                                                               \
        float *cc = C + (size_t)m * ldc;                                                                                \
        __riscv_vse32_v_f32##LM(cc, c0, vl); __riscv_vse32_v_f32##LM(cc + ldc, c1, vl);                                 \
        __riscv_vse32_v_f32##LM(cc + 2 * ldc, c2, vl); __riscv_vse32_v_f32##LM(cc + 3 * ldc, c3, vl);                   \
        __riscv_vse32_v_f32##LM(cc + 4 * ldc, c4, vl); __riscv_vse32_v_f32##LM(cc + 5 * ldc, c5, vl);                   \
        __riscv_vse32_v_f32##LM(cc + 6 * ldc, c6, vl); __riscv_vse32_v_f32##LM(cc + 7 * ldc, c7, vl);                   \
    }                                                                                                                   \
    for (; m < nr; m++) {                                                                                               \
        T c0 = __riscv_vfmv_v_f_f32##LM(0.0f, vl);                                                                      \
        const float *a0 = A + (size_t)m * lda, *b = B;                                                                  \
        for (int k = 0; k < K; k++, b += ldb) c0 = __riscv_vfmacc_vf_f32##LM(c0, a0[k], __riscv_vle32_v_f32##LM(b, vl), vl); \
        __riscv_vse32_v_f32##LM(C + (size_t)m * ldc, c0, vl);                                                           \
    }                                                                                                                   \
}
SG8(m1, vfloat32m1_t)
SG8(m2, vfloat32m2_t)
static inline void sgemm_att(const float *A, int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc, int nr, int K, int N)
{
    if (k3_attn_m1f > 0 || (k3_attn_m1f < 0 && __riscv_vlenb() == 128)) {
        if ((size_t)N <= __riscv_vsetvlmax_e32m1()) { sgemm8_m1(A, lda, B, ldb, C, ldc, nr, K, N); return; }
        if ((size_t)N <= __riscv_vsetvlmax_e32m2()) { sgemm8_m2(A, lda, B, ldb, C, ldc, nr, K, N); return; }
        if ((size_t)N <= __riscv_vsetvlmax_e32m4()) { sgemm_rows4(A, lda, B, ldb, C, ldc, 0, nr, K, N); return; }
    }
    if (k3_attn_m1lm) sgemm_rows4(A, lda, B, ldb, C, ldc, 0, nr, K, N);
    else k3_sgemm_rows(A, lda, B, ldb, C, ldc, 0, nr, K, N, NULL, 0);
}
/* rows x n binary16 (row stride ld) -> fp32 rows of n (exact widening) */
static void widen_rows(const _Float16 *x, int64_t ld, int rows, int n, float *y)
{
    for (int r = 0; r < rows; r++)
        for (int k = 0; k < n;) {
            size_t vl = __riscv_vsetvl_e32m4(n - k);
            __riscv_vse32_v_f32m4(y + (size_t)r * n + k, __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(x + r * ld + k, vl), vl), vl);
            k += (int)vl;
        }
}
static void f32_tr(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    actx *c = vc;
    attn_d *a = c->a;
    const void *k = mbpi_ptr(c->g, a->kt), *v = mbpi_ptr(c->g, a->vt);
    const int hk = !!(c->h & AH_K), hv = !!(c->h & AH_V);
    for (int64_t bt = b0; bt < b1; bt++) {
        float *d = a->kt32 + bt * a->D * a->N;
        if (m1f_on()) {                            /* row n of K -> column n of d (exact widening; strided stores) */
            const ptrdiff_t sb = (ptrdiff_t)a->N * 4;
            for (int n = 0; n < a->N; n++)
                for (int j = 0; j < a->D;) {
                    size_t vl = __riscv_vsetvl_e32m4(a->D - j);
                    __riscv_vsse32_v_f32m4(d + (size_t)j * a->N + n, sb, ldf(hk ? (const void *)((const _Float16 *)k + kbase(a, (int)bt) + (int64_t)n * a->ksn + j)
                                                                         : (const void *)((const float *)k + kbase(a, (int)bt) + (int64_t)n * a->ksn + j), hk, vl), vl);
                    j += (int)vl;
                }
        } else
        if (hk) {
            const _Float16 *K = (const _Float16 *)k + kbase(a, (int)bt);
            for (int n = 0; n < a->N; n++)
                for (int j = 0; j < a->D; j++) d[(size_t)j * a->N + n] = (float)K[n * a->ksn + j];
        } else {
            const float *K = (const float *)k + kbase(a, (int)bt);
            for (int n = 0; n < a->N; n++)
                for (int j = 0; j < a->D; j++) d[(size_t)j * a->N + n] = K[n * a->ksn + j];
        }
        if (hv) widen_rows((const _Float16 *)v + vbase(a, (int)bt), a->vsn, a->N, a->DV, a->vt32 + (size_t)bt * a->N * a->DV);
    }
}

/* fp32-mode unit stages (the same ops per unit in either order) */
typedef struct {
    attn_d *a; const void *q, *v, *mk; void *o; int hq, hv, hm, ho, N, RB, nrb, dynrne, m1f; float *mrow, *os;
} f32c;
static void f32_wq(f32c *f, int64_t u, float *qs, const float **Qa, int64_t *lda)
{
    attn_d *a = f->a;
    const int bt = (int)(u / f->nrb), i0 = (int)(u % f->nrb) * f->RB, i1 = i0 + f->RB < a->M ? i0 + f->RB : a->M, nr = i1 - i0;
    if (f->hq) { widen_rows((const _Float16 *)f->q + qbase(a, bt) + (int64_t)i0 * a->qsm, a->qsm, nr, a->D, qs); *Qa = qs; *lda = a->D; }
    else { *Qa = (const float *)f->q + qbase(a, bt) + (int64_t)i0 * a->qsm; *lda = a->qsm; }
}
static void f32_qks(f32c *f, int64_t u, const float *Qa, int64_t lda, float *S, int wid)
{
    attn_d *a = f->a;
    const int N = f->N, bt = (int)(u / f->nrb), i0 = (int)(u % f->nrb) * f->RB, i1 = i0 + f->RB < a->M ? i0 + f->RB : a->M;
    const int nr = i1 - i0;
    uint64_t p0 = mbpi_now_ns(), p1;
#define PH1(k) do { p1 = mbpi_now_ns(); g_ph1[wid & 15][k] += p1 - p0; p0 = p1; } while (0)
    sgemm_att(Qa, lda, a->kt32 + (size_t)bt * a->D * N, N, S, N, nr, a->D, N);
    PH1(1);
    float *mrow = f->mrow;
    for (int r = 0; r < nr; r++) {
        float *y = S + (size_t)r * N;
        const float *mr = NULL;
        size_t vlm0 = __riscv_vsetvlmax_e32m4();
        if (f->m1f && f->mk && f->hm && a->msn == 1 && (size_t)N <= vlm0) {
            /* binary16 mask row widened in the register (exact; scalar binary16 converts are slow on the A100) */
            const _Float16 *m16 = (const _Float16 *)f->mk + a->mrow[(int64_t)bt * a->M + i0 + r];
            const size_t vl = __riscv_vsetvl_e32m4(N);
            vfloat32m4_t t = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(y, vl), a->scale, vl);
            t = __riscv_vfadd_vv_f32m4(t, __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(m16, vl), vl), vl);
            vfloat32m4_t vm = __riscv_vfmax_vv_f32m4_tu(__riscv_vfmv_v_f_f32m4(-INFINITY, vlm0), __riscv_vfmv_v_f_f32m4(-INFINITY, vlm0), t, vl);
            const float mx = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vm, __riscv_vfmv_s_f_f32m1(-INFINITY, 1), vlm0));
            vfloat32m4_t e = f->dynrne ? vexp_dyn(__riscv_vfsub_vf_f32m4(t, mx, vl), vl) : vexp_acc(__riscv_vfsub_vf_f32m4(t, mx, vl), vl);
            vfloat32m4_t vs = __riscv_vfadd_vv_f32m4_tu(__riscv_vfmv_v_f_f32m4(0.0f, vlm0), __riscv_vfmv_v_f_f32m4(0.0f, vlm0), e, vl);
            const float inv = 1.0f / __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vs, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm0));
            __riscv_vse32_v_f32m4(y, __riscv_vfmul_vf_f32m4(e, inv, vl), vl);
            continue;
        }
        if (f->mk) {
            const int64_t mo = a->mrow[(int64_t)bt * a->M + i0 + r];
            if (f->hm) {                              /* the row's mask values widened (exact) */
                const _Float16 *m16 = (const _Float16 *)f->mk + mo;
                if (a->msn) for (int k = 0; k < N; k++) mrow[k] = (float)m16[k * a->msn];
                else mrow[0] = (float)m16[0];
                mr = mrow;
            } else mr = (const float *)f->mk + mo;
        }
        const int msn = f->hm && a->msn ? 1 : (int)a->msn;
        size_t vlm = __riscv_vsetvlmax_e32m4();
        if (f->m1f && (size_t)N <= vlm) {             /* the row in one register: the same ops, reductions and bytes */
            const size_t vl = __riscv_vsetvl_e32m4(N);
            vfloat32m4_t t = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(y, vl), a->scale, vl);
            if (mr) t = __riscv_vfadd_vv_f32m4(t, msn ? __riscv_vle32_v_f32m4(mr, vl) : __riscv_vfmv_v_f_f32m4(mr[0], vl), vl);
            vfloat32m4_t vm = __riscv_vfmax_vv_f32m4_tu(__riscv_vfmv_v_f_f32m4(-INFINITY, vlm), __riscv_vfmv_v_f_f32m4(-INFINITY, vlm), t, vl);
            const float mx = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vm, __riscv_vfmv_s_f_f32m1(-INFINITY, 1), vlm));
            vfloat32m4_t e = f->dynrne ? vexp_dyn(__riscv_vfsub_vf_f32m4(t, mx, vl), vl) : vexp_acc(__riscv_vfsub_vf_f32m4(t, mx, vl), vl);
            vfloat32m4_t vs = __riscv_vfadd_vv_f32m4_tu(__riscv_vfmv_v_f_f32m4(0.0f, vlm), __riscv_vfmv_v_f_f32m4(0.0f, vlm), e, vl);
            const float inv = 1.0f / __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vs, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
            __riscv_vse32_v_f32m4(y, __riscv_vfmul_vf_f32m4(e, inv, vl), vl);
            continue;
        }
        vfloat32m4_t vm = __riscv_vfmv_v_f_f32m4(-INFINITY, vlm);
        for (int k = 0; k < N;) {
            size_t vl = __riscv_vsetvl_e32m4(N - k);
            vfloat32m4_t t = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(y + k, vl), a->scale, vl);
            if (mr) t = __riscv_vfadd_vv_f32m4(t, msn ? __riscv_vle32_v_f32m4(mr + k, vl) : __riscv_vfmv_v_f_f32m4(mr[0], vl), vl);
            __riscv_vse32_v_f32m4(y + k, t, vl);
            vm = __riscv_vfmax_vv_f32m4_tu(vm, vm, t, vl);
            k += (int)vl;
        }
        const float mx = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vm, __riscv_vfmv_s_f_f32m1(-INFINITY, 1), vlm));
        vfloat32m4_t vs = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
        for (int k = 0; k < N;) {
            size_t vl = __riscv_vsetvl_e32m4(N - k);
            vfloat32m4_t e = vexp_acc(__riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(y + k, vl), mx, vl), vl);
            __riscv_vse32_v_f32m4(y + k, e, vl);
            vs = __riscv_vfadd_vv_f32m4_tu(vs, vs, e, vl);
            k += (int)vl;
        }
        const float inv = 1.0f / __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vs, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
        for (int k = 0; k < N;) {
            size_t vl = __riscv_vsetvl_e32m4(N - k);
            __riscv_vse32_v_f32m4(y + k, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(y + k, vl), inv, vl), vl);
            k += (int)vl;
        }
    }
    PH1(2);
}
static void f32_pv(f32c *f, int64_t u, const float *S, int wid)
{
    attn_d *a = f->a;
    const int N = f->N, bt = (int)(u / f->nrb), i0 = (int)(u % f->nrb) * f->RB, i1 = i0 + f->RB < a->M ? i0 + f->RB : a->M;
    const int nr = i1 - i0;
    uint64_t p0 = mbpi_now_ns(), p1;
    const float *Vb = f->hv ? a->vt32 + (size_t)bt * N * a->DV : (const float *)f->v + vbase(a, bt);
    const int64_t ldv = f->hv ? a->DV : a->vsn;
    if (f->ho) {                                      /* fp32 rows, then the conversion pass's narrowing */
        float *os = f->os;
        sgemm_att(S, N, Vb, ldv, os, a->DV, nr, N, a->DV);
        _Float16 *O = (_Float16 *)f->o + obase(a, bt) + (int64_t)i0 * a->osm;
        for (int r = 0; r < nr; r++)
            for (int k = 0; k < a->DV;) {
                size_t vl = __riscv_vsetvl_e32m4(a->DV - k);
                __riscv_vse16_v_f16m2(O + r * a->osm + k, __riscv_vfncvt_f_f_w_f16m2(__riscv_vle32_v_f32m4(os + (size_t)r * a->DV + k, vl), vl), vl);
                k += (int)vl;
            }
    } else sgemm_att(S, N, Vb, ldv, (float *)f->o + obase(a, bt) + (int64_t)i0 * a->osm, a->osm, nr, N, a->DV);
    PH1(4);
#undef PH1
}
static void f32_unit(void *vc, int64_t u0, int64_t u1, int wid)
{
    actx *c = vc;
    attn_d *a = c->a;
    mbpi_graph *g = c->g;
    f32c f = {a, mbpi_ptr(g, a->qt), mbpi_ptr(g, a->vt), a->mt >= 0 ? mbpi_ptr(g, a->mt) : NULL, mbpi_ptr(g, a->ot),
              !!(c->h & AH_Q), !!(c->h & AH_V), !!(c->h & AH_M), !!(c->h & AH_O), a->N, c->rb, 0, 0, m1f_on(), NULL, NULL};
    f.nrb = (a->M + f.RB - 1) / f.RB;
    const int N = f.N, RB = f.RB, pipe = f.m1f && u1 - u0 > 1;
    float *S = scratch(0, sizeof(float) * (size_t)RB * N * (pipe ? 2 : 1));
    float *qs = f.hq ? scratch(1, sizeof(float) * (size_t)RB * a->D * (pipe ? 2 : 1)) : NULL;
    f.os = f.ho ? scratch(2, sizeof(float) * (size_t)RB * a->DV) : NULL;
    f.mrow = f.hm ? scratch(3, sizeof(float) * ((size_t)N + 64)) : NULL;
    if (f.m1f) { long fr; __asm__ volatile("frrm %0" : "=r"(fr)); f.dynrne = fr == 0; }
    const float *Qa[2];
    int64_t lda[2];
    if (!pipe) {
        for (int64_t u = u0; u < u1; u++) {
            uint64_t p0 = mbpi_now_ns();
            f32_wq(&f, u, qs, &Qa[0], &lda[0]);
            g_ph1[wid & 15][0] += mbpi_now_ns() - p0;
            f32_qks(&f, u, Qa[0], lda[0], S, wid);
            f32_pv(&f, u, S, wid);
        }
        return;
    }
    /* --attn-m1f (A100): units pipelined so that no stage reads lines written by vector stores just before by scalar loads
     * (the GEMMs read A by scalar loads: Q rows widened one unit ahead, P rows used one unit later) */
    const size_t sS = (size_t)RB * N, sQ = (size_t)RB * a->D;
    f32_wq(&f, u0, qs, &Qa[0], &lda[0]);
    for (int64_t u = u0; u < u1; u++) {
        const int b = (int)((u - u0) & 1);
        f32_qks(&f, u, Qa[b], lda[b], S + b * sS, wid);
        uint64_t p0 = mbpi_now_ns();
        if (u + 1 < u1) f32_wq(&f, u + 1, qs ? qs + (b ^ 1) * sQ : NULL, &Qa[b ^ 1], &lda[b ^ 1]);
        g_ph1[wid & 15][0] += mbpi_now_ns() - p0;
        if (u > u0) f32_pv(&f, u - 1, S + (b ^ 1) * sS, wid);
    }
    f32_pv(&f, u1 - 1, S + ((u1 - 1 - u0) & 1) * sS, wid);
}

/* absmax of each of n rows (x + r*ld - sub) -> amax[r], without a vector->scalar move per row */
static void rows_absmax(const void *x, int h, int64_t ld, int n, int D, const float *sub, float *amax)
{
    for (int r = 0; r < n; r++) {
        const void *xr = FP(x, h, (int64_t)r * ld);
        size_t vlm = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t m = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
        for (int k = 0; k < D;) {
            size_t vl = __riscv_vsetvl_e32m4(D - k);
            vfloat32m4_t v = ldf(FP(xr, h, k), h, vl);
            if (sub) v = __riscv_vfsub_vv_f32m4(v, __riscv_vle32_v_f32m4(sub + k, vl), vl);
            m = __riscv_vfmax_vv_f32m4_tu(m, m, __riscv_vfabs_v_f32m4(v, vl), vl);
            k += (int)vl;
        }
        vfloat32m1_t red = __riscv_vfredmax_vs_f32m4_f32m1(m, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm);
        __riscv_vse32_v_f32m1(amax + r, red, 1);
    }
}

/* scale s = amax / 127 (1 for a zero row), inv = 1 / s, vectorised over n rows */
static void scales(const float *amax, int n, float *s, float *inv)
{
    for (int k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e32m4(n - k);
        vfloat32m4_t a = __riscv_vle32_v_f32m4(amax + k, vl);
        vfloat32m4_t sc = __riscv_vfmerge_vfm_f32m4(__riscv_vfdiv_vf_f32m4(a, 127.0f, vl), 1.0f,
                                                    __riscv_vmfle_vf_f32m4_b8(a, 0.0f, vl), vl);
        __riscv_vse32_v_f32m4(s + k, sc, vl);
        __riscv_vse32_v_f32m4(inv + k, __riscv_vfrdiv_vf_f32m4(sc, 1.0f, vl), vl);
        k += (int)vl;
    }
}

/* q8[0..n) = round((x - sub) * inv) clamped to +-127 (inv a vector when vinv) */
static inline void quant_row(const void *x, int h, int n, const float *sub, float inv, const float *vinv, int8_t *q8)
{
    for (int k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e32m4(n - k);
        vfloat32m4_t v = ldf(FP(x, h, k), h, vl);
        if (sub) v = __riscv_vfsub_vv_f32m4(v, __riscv_vle32_v_f32m4(sub + k, vl), vl);
        v = vinv ? __riscv_vfmul_vv_f32m4(v, __riscv_vle32_v_f32m4(vinv + k, vl), vl) : __riscv_vfmul_vf_f32m4(v, inv, vl);
        vint32m4_t q = (k3_frm_bits() & 2) ? __riscv_vfcvt_x_f_v_i32m4(v, vl) : __riscv_vfcvt_x_f_v_i32m4(v, vl);
        q = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(q, 127, vl), -127, vl);
        __riscv_vse8_v_i8m1(q8 + k, __riscv_vnsra_wx_i8m1(__riscv_vnsra_wx_i16m2(q, 0, vl), 0, vl), vl);
        k += (int)vl;
    }
}

/* 16-bit row quantisation split in bytes: q16 = round(x * inv) in +-32767, hi = q16 >> 8 (s8), lo = q16 & 255 (u8) */
static inline void quant_row16(const void *x, int h, int n, float inv, int8_t *hi, uint8_t *lo)
{
    for (int k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e32m4(n - k);
        vfloat32m4_t vq = __riscv_vfmul_vf_f32m4(ldf(FP(x, h, k), h, vl), inv, vl);
        vint32m4_t q = (k3_frm_bits() & 2) ? __riscv_vfcvt_x_f_v_i32m4(vq, vl) : __riscv_vfcvt_x_f_v_i32m4(vq, vl);
        q = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(q, 32767, vl), -32767, vl);
        __riscv_vse8_v_i8m1(hi + k, __riscv_vnsra_wx_i8m1(__riscv_vnsra_wx_i16m2(q, 8, vl), 0, vl), vl);
        vuint32m4_t l = __riscv_vand_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(q), 255, vl);
        __riscv_vse8_v_u8m1(lo + k, __riscv_vnsrl_wx_u8m1(__riscv_vnsrl_wx_u16m2(l, 0, vl), 0, vl), vl);
        k += (int)vl;
    }
}

static inline void cp8(void *d, const void *s) { *(uint64_t *)d = *(const uint64_t *)s; }
static inline void cp4(void *d, const void *s) { *(uint32_t *)d = *(const uint32_t *)s; }

/* --attn-xq (k3_kernopt9, X100, D = Dp = 64): the unit's Q rows quantised (q16: hi / lo bytes; else s8) with one e32 m8
 * group per row (the 64 channels) and stored into the A layout by one 8-byte strided store per row and byte plane
 * (slab sl, row r at 64 sl + 8 r = ((sl MBT + r / TM) TM + r % TM) TK for TM 4, TK 8): the same absmax, scale and
 * RNE / dynamic-frm conversion as rows_absmax + scales + quant_row(16), without the per-row scratch rows and the
 * 2 x 64 scalar 8-byte copies per row (each with two divisions by the thread-local TM). Same bytes. */
static void xq_rows(const void *Q, int hq, int64_t qsm, int nrow, int RB, int q16, float *sq, int8_t *ap, int8_t *aplo)
{
    const size_t v = __riscv_vsetvl_e32m8(64);
    if (nrow < RB) { memset(ap, 0, (size_t)RB * 64); if (q16) memset(aplo, 0, (size_t)RB * 64); }
    const int dyn = k3_frm_bits() & 2;
#define QLD(r) (hq ? __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4((const _Float16 *)Q + (int64_t)(r) * qsm, v), v) \
                   : __riscv_vle32_v_f32m8((const float *)Q + (int64_t)(r) * qsm, v))
    float amax[16], iq[16];
    const vfloat32m1_t z = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    int r = 0;
    for (; r + 1 < nrow; r += 2) {               /* pass 1: rows_absmax, two independent chains, maxima stored by vector */
        const vfloat32m8_t x0 = QLD(r), x1 = QLD(r + 1);
        __riscv_vse32_v_f32m1(amax + r, __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(x0, v), z, v), 1);
        __riscv_vse32_v_f32m1(amax + r + 1, __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(x1, v), z, v), 1);
    }
    if (r < nrow) __riscv_vse32_v_f32m1(amax + r, __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(QLD(r), v), z, v), 1);
    scales(amax, nrow, sq, iq);
    if (q16) for (r = 0; r < nrow; r++) { sq[r] *= 127.0f / 32767.0f; iq[r] = 1.0f / sq[r]; }
#define QST(x, r) do { vint32m8_t q_ = dyn ? __riscv_vfcvt_x_f_v_i32m8(x, v) : __riscv_vfcvt_x_f_v_i32m8(x, v);            \
        if (q16) {                                                                                                                   \
            q_ = __riscv_vmax_vx_i32m8(__riscv_vmin_vx_i32m8(q_, 32767, v), -32767, v);                                              \
            const vint8m2_t hi_ = __riscv_vnsra_wx_i8m2(__riscv_vnsra_wx_i16m4(q_, 8, v), 0, v);                                     \
            const vuint8m2_t lo_ = __riscv_vnsrl_wx_u8m2(__riscv_vnsrl_wx_u16m4(__riscv_vand_vx_u32m8(__riscv_vreinterpret_v_i32m8_u32m8(q_), 255, v), 0, v), 0, v); \
            __riscv_vsse64_v_u64m2((uint64_t *)(ap + 8 * (r)), 64, __riscv_vreinterpret_v_i64m2_u64m2(__riscv_vreinterpret_v_i8m2_i64m2(hi_)), 8); \
            __riscv_vsse64_v_u64m2((uint64_t *)(aplo + 8 * (r)), 64, __riscv_vreinterpret_v_u8m2_u64m2(lo_), 8);                    \
        } else {                                                                                                                     \
            q_ = __riscv_vmax_vx_i32m8(__riscv_vmin_vx_i32m8(q_, 127, v), -127, v);                                                  \
            const vint8m2_t b_ = __riscv_vnsra_wx_i8m2(__riscv_vnsra_wx_i16m4(q_, 0, v), 0, v);                                      \
            __riscv_vsse64_v_u64m2((uint64_t *)(ap + 8 * (r)), 64, __riscv_vreinterpret_v_i64m2_u64m2(__riscv_vreinterpret_v_i8m2_i64m2(b_)), 8); \
        } } while (0)
    for (r = 0; r + 1 < nrow; r += 2) {          /* pass 2: quant_row(16), two rows per step */
        const float i0 = iq[r], i1 = iq[r + 1];
        const vfloat32m8_t x0 = __riscv_vfmul_vf_f32m8(QLD(r), i0, v), x1 = __riscv_vfmul_vf_f32m8(QLD(r + 1), i1, v);
        QST(x0, r); QST(x1, r + 1);
    }
    if (r < nrow) { const vfloat32m8_t x0 = __riscv_vfmul_vf_f32m8(QLD(r), iq[r], v); QST(x0, r); }
#undef QST
#undef QLD
    for (r = nrow; r < RB; r++) sq[r] = 0.0f;
}

static inline void tr8(uint64_t x[8])      /* 8x8 byte transpose: byte c of x[r] -> byte r of x[c] */
{
    for (int i = 0; i < 4; i++) {
        const uint64_t a = x[i], b = x[i + 4];
        x[i] = (a & 0x00000000FFFFFFFFull) | (b << 32);
        x[i + 4] = (a >> 32) | (b & 0xFFFFFFFF00000000ull);
    }
    static const int ix[4] = {0, 1, 4, 5};
    for (int t = 0; t < 4; t++) {
        const int i = ix[t];
        const uint64_t a = x[i], b = x[i + 2];
        x[i] = (a & 0x0000FFFF0000FFFFull) | ((b & 0x0000FFFF0000FFFFull) << 16);
        x[i + 2] = ((a >> 16) & 0x0000FFFF0000FFFFull) | (b & 0xFFFF0000FFFF0000ull);
    }
    for (int i = 0; i < 8; i += 2) {
        const uint64_t a = x[i], b = x[i + 1];
        x[i] = (a & 0x00FF00FF00FF00FFull) | ((b & 0x00FF00FF00FF00FFull) << 8);
        x[i + 1] = ((a >> 8) & 0x00FF00FF00FF00FFull) | (b & 0xFF00FF00FF00FF00ull);
    }
}

/* --attn-xpb (k3_kernopt9, X100 auto, D = Dp = DV = DVp = 64): one key block of i8_prepB with vector rows. K: per key
 * row one e32 m8 group (x - mean, |.| max, scales(), (x - mean) inv, the frm-selected conversion, +-127) stored into the
 * B layout by one 8-byte strided store (row r, slab sl at 128 sl + 8 r = ((sl NBT + r / TN) TN + r % TN) TK for TN 4,
 * TK 8, NBT 4); V: per key row quant_row's conversion against vinv into a 16 x 64 scratch, then per 8 keys two vsseg8e8
 * segment stores ([channel][8 keys] = tr8's words) and four 128-byte copies to the four dv blocks. Same values and
 * order as rows_absmax / scales / quant_row / tr8: same bytes. */
static void xpb_block(attn_d *a, const void *K, int hk, int64_t ksn, const void *V, int hv, int64_t vsn, int nk,
                      const float *mean, const float *vinv, int8_t *kb, int8_t *vb, int sl0, float *sk, int8_t *rows)
{
    const size_t v = __riscv_vsetvl_e32m8(64);
    const int dyn = k3_frm_bits() & 2;
    static int pbdbg = -1;                       /* K3_ATTN_PB (timing only, wrong results): 1 no K rows, 2 no V rows, 4 no V transposes */
    if (pbdbg < 0) { const char *e = getenv("K3_ATTN_PB"); pbdbg = e ? atoi(e) : 0; }
#define XLD(P, h, ld, r) ((h) ? __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4((const _Float16 *)(P) + (int64_t)(r) * (ld), v), v) \
                              : __riscv_vle32_v_f32m8((const float *)(P) + (int64_t)(r) * (ld), v))
    float amax[16], ik[16];
    if (!(pbdbg & 1)) {
        const vfloat32m8_t vm = __riscv_vle32_v_f32m8(mean, v);
        const vfloat32m1_t z = __riscv_vfmv_s_f_f32m1(0.0f, 1);
        /* pass 1: rows_absmax (x - mean), two rows per step (independent chains), maxima stored by vector */
        int r = 0;
        for (; r + 1 < nk; r += 2) {
            const vfloat32m8_t x0 = __riscv_vfsub_vv_f32m8(XLD(K, hk, ksn, r), vm, v), x1 = __riscv_vfsub_vv_f32m8(XLD(K, hk, ksn, r + 1), vm, v);
            __riscv_vse32_v_f32m1(amax + r, __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(x0, v), z, v), 1);
            __riscv_vse32_v_f32m1(amax + r + 1, __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(x1, v), z, v), 1);
        }
        if (r < nk) __riscv_vse32_v_f32m1(amax + r, __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(__riscv_vfsub_vv_f32m8(XLD(K, hk, ksn, r), vm, v), v), z, v), 1);
        scales(amax, nk, sk, ik);
        /* pass 2: quant_row (x - mean) ik, two rows per step, each into the B layout by one 8-byte strided store */
#define KQ(x, r) do { vint32m8_t q_ = dyn ? __riscv_vfcvt_x_f_v_i32m8(x, v) : __riscv_vfcvt_x_f_v_i32m8(x, v);          \
            q_ = __riscv_vmax_vx_i32m8(__riscv_vmin_vx_i32m8(q_, 127, v), -127, v);                                                    \
            const vint8m2_t b_ = __riscv_vnsra_wx_i8m2(__riscv_vnsra_wx_i16m4(q_, 0, v), 0, v);                                       \
            __riscv_vsse64_v_u64m2((uint64_t *)(kb + 8 * (r)), 128, __riscv_vreinterpret_v_i64m2_u64m2(__riscv_vreinterpret_v_i8m2_i64m2(b_)), 8); } while (0)
        for (r = 0; r + 1 < nk; r += 2) {
            const float i0 = ik[r], i1 = ik[r + 1];
            const vfloat32m8_t x0 = __riscv_vfmul_vf_f32m8(__riscv_vfsub_vv_f32m8(XLD(K, hk, ksn, r), vm, v), i0, v);
            const vfloat32m8_t x1 = __riscv_vfmul_vf_f32m8(__riscv_vfsub_vv_f32m8(XLD(K, hk, ksn, r + 1), vm, v), i1, v);
            KQ(x0, r); KQ(x1, r + 1);
        }
        if (r < nk) { const vfloat32m8_t x0 = __riscv_vfmul_vf_f32m8(__riscv_vfsub_vv_f32m8(XLD(K, hk, ksn, r), vm, v), ik[r], v); KQ(x0, r); }
#undef KQ
        for (r = nk; r < 16; r++) { __riscv_vsse64_v_u64m2((uint64_t *)(kb + 8 * r), 128, __riscv_vmv_v_x_u64m2(0, 8), 8); sk[r] = 0.0f; }
    }
    if (!(pbdbg & 2)) {
        const vfloat32m8_t vi = __riscv_vle32_v_f32m8(vinv, v);
#define VQ(x, r) do { vint32m8_t q_ = dyn ? __riscv_vfcvt_x_f_v_i32m8(x, v) : __riscv_vfcvt_x_f_v_i32m8(x, v);          \
            q_ = __riscv_vmax_vx_i32m8(__riscv_vmin_vx_i32m8(q_, 127, v), -127, v);                                                    \
            __riscv_vse8_v_i8m2(rows + 64 * (r), __riscv_vnsra_wx_i8m2(__riscv_vnsra_wx_i16m4(q_, 0, v), 0, v), 64); } while (0)
        int r = 0;
        for (; r + 1 < nk; r += 2) {
            const vfloat32m8_t x0 = __riscv_vfmul_vv_f32m8(XLD(V, hv, vsn, r), vi, v), x1 = __riscv_vfmul_vv_f32m8(XLD(V, hv, vsn, r + 1), vi, v);
            VQ(x0, r); VQ(x1, r + 1);
        }
        if (r < nk) { const vfloat32m8_t x0 = __riscv_vfmul_vv_f32m8(XLD(V, hv, vsn, r), vi, v); VQ(x0, r); }
#undef VQ
        for (r = nk; r < 16; r++) __riscv_vse8_v_i8m2(rows + 64 * r, __riscv_vmv_v_x_i8m2(0, 64), 64);
    }
#undef XLD
    int8_t tr[512] __attribute__((aligned(64)));
    const size_t ksp128 = (size_t)a->ksp * 128;
    for (int kg = 0; kg < 16 && !(pbdbg & 4); kg += 8) {
        for (int hf = 0; hf < 2; hf++) {               /* channels 32 hf .. 32 hf + 31 */
            const size_t v32 = __riscv_vsetvl_e8m1(32);
            const int8_t *rq = rows + 64 * kg + 32 * hf;
            vint8m1x8_t t8 = __riscv_vcreate_v_i8m1x8(__riscv_vle8_v_i8m1(rq, v32), __riscv_vle8_v_i8m1(rq + 64, v32),
                                                      __riscv_vle8_v_i8m1(rq + 128, v32), __riscv_vle8_v_i8m1(rq + 192, v32),
                                                      __riscv_vle8_v_i8m1(rq + 256, v32), __riscv_vle8_v_i8m1(rq + 320, v32),
                                                      __riscv_vle8_v_i8m1(rq + 384, v32), __riscv_vle8_v_i8m1(rq + 448, v32));
            __riscv_vsseg8e8_v_i8m1x8(tr + 256 * hf, t8, v32);
        }
        const int sl = sl0 + kg / 8;
        const size_t v128 = __riscv_vsetvl_e8m4(128);
        for (int dvb = 0; dvb < 4; dvb++)
            __riscv_vse8_v_i8m4(vb + dvb * ksp128 + (size_t)sl * 128, __riscv_vle8_v_i8m4(tr + 128 * dvb, v128), v128);
    }
}

/* bench --kind xpb (k3_kernopt9; pure vector, runs on Spike): xpb_block against i8_prepB's generic K / V path (rows_absmax
 * with the mean, scales, quant_row, the cp8 B layout; quant_row with vinv, tr8 words) for one 16-key block of nk keys
 * (binary16 K / V rows of 64 channels with a row stride of 192): mismatching bytes of the packed K, V and of the scales */
long k3_attn_xpb_test(int nk, unsigned seed)
{
    const int ld = 192, ksp = 4;
    attn_d A; memset(&A, 0, sizeof A); A.ksn = ld; A.vsn = ld; A.ksp = ksp;
    _Float16 *K = aligned_alloc(64, sizeof(_Float16) * 16 * ld), *V = aligned_alloc(64, sizeof(_Float16) * 16 * ld);
    float mean[64], vinv[64], sk[16], sr[16], amax[16], ik[16];
    int8_t *kb = aligned_alloc(64, 1024), *kr = aligned_alloc(64, 1024), *vb = aligned_alloc(64, 4 * ksp * 128), *vr = aligned_alloc(64, 4 * ksp * 128);
    int8_t rows[16 * 64], rr[16 * 64];
    long bad = 0;
    for (int i = 0; i < 16 * ld; i++) {
        seed = seed * 1103515245u + 12345u; K[i] = (_Float16)(((int)(seed >> 9 & 0xffff) - 32768) / 2048.0f * ((i / ld) % 5 == 3 ? 50.0f : 1.0f));
        seed = seed * 1103515245u + 12345u; V[i] = (_Float16)(((int)(seed >> 9 & 0xffff) - 32768) / 4096.0f);
    }
    for (int j = 0; j < 64; j++) { seed = seed * 1103515245u + 12345u; mean[j] = ((int)(seed >> 9 & 0xffff) - 32768) / 16384.0f; vinv[j] = 127.0f / (1.0f + j * 0.37f); }
    memset(kb, 0x5a, 1024); memset(vb, 0x5a, 4 * ksp * 128); memset(vr, 0x5a, 4 * ksp * 128);
    const int sl0 = 2;                                   /* block at keys 16 .. 31: slabs 2, 3 */
    xpb_block(&A, K, 1, ld, V, 1, ld, nk, mean, vinv, kb, vb, sl0, sk, rows);
    /* reference (i8_prepB's generic path, TM = TN = 4, TK = 8, NBT = 4, KB = 16) */
    rows_absmax(K, 1, ld, nk, 64, mean, amax);
    scales(amax, nk, sr, ik);
    memset(rr, 0, sizeof rr);
    for (int r = 0; r < nk; r++) quant_row(FP(K, 1, (int64_t)r * ld), 1, 64, mean, ik[r], NULL, rr + r * 64);
    for (int r = 0; r < 16; r++)
        for (int sl = 0; sl < 8; sl++) cp8(kr + ((size_t)sl * 4 + r / 4) * 32 + (r % 4) * 8, rr + r * 64 + sl * 8);
    memset(rr, 0, sizeof rr);
    for (int r = 0; r < nk; r++) quant_row(FP(V, 1, (int64_t)r * ld), 1, 64, NULL, 0.0f, vinv, rr + r * 64);
    for (int kg = 0; kg < 16; kg += 8)
        for (int dg = 0; dg < 64; dg += 8) {
            uint64_t x[8];
            for (int r = 0; r < 8; r++) memcpy(&x[r], rr + (kg + r) * 64 + dg, 8);
            tr8(x);
            const int key = 16 + kg, sl = key / 8, kk0 = key % 8;
            for (int cdv = 0; cdv < 8; cdv++) {
                const int dv = dg + cdv, dvb = dv / 16, jj = (dv / 4) % 4, cc = dv % 4;
                memcpy(vr + ((((size_t)dvb * ksp + sl) * 4 + jj) * 4 + cc) * 8 + kk0, &x[cdv], 8);
            }
        }
    for (int i = 0; i < 1024; i++) bad += kb[i] != kr[i];
    for (int i = 0; i < 4 * ksp * 128; i++) bad += vb[i] != vr[i];
    for (int r = 0; r < nk; r++) bad += memcmp(&sk[r], &sr[r], 4) != 0;
    free(K); free(V); free(kb); free(kr); free(vb); free(vr);
    return bad;
}

/* bench --kind xq (k3_kernopt9; pure vector, runs on Spike): xq_rows against rows_absmax + scales + quant_row(16) + the
 * generic A-layout copies (TM 4, TK 8) on nrow binary16 rows of 64 channels (some zero, some scaled): mismatching
 * bytes / scales, for q16 0 and 1 */
long k3_attn_xq_test(int nrow, unsigned seed)
{
    const int RB = 8, D = 64;
    _Float16 *x = aligned_alloc(64, sizeof(_Float16) * RB * D);
    int8_t *ap = aligned_alloc(64, 4 * RB * D), *aplo = ap + RB * D, *rp = aplo + RB * D, *rplo = rp + RB * D;
    int8_t qr[8 * 64], ql[8 * 64];
    float sq[8], sr[8], iq[8], amx[8];
    long bad = 0;
    for (int r = 0; r < RB * D; r++) {
        seed = seed * 1103515245u + 12345u;
        const float v = ((int)(seed >> 9 & 0xffff) - 32768) / 4096.0f * ((r / D) % 3 == 2 ? 100.0f : 1.0f);
        x[r] = (_Float16)((r / D) == 1 ? 0.0f : v);
    }
    for (int q16 = 0; q16 <= 1; q16++) {
        memset(ap, 0x55, 2 * RB * D);
        xq_rows(x, 1, D, nrow, RB, q16, sq, ap, aplo);
        rows_absmax(x, 1, D, nrow, D, NULL, amx);
        scales(amx, nrow, sr, iq);
        for (int r = nrow; r < RB; r++) sr[r] = 0.0f;
        memset(qr, 0, sizeof qr); memset(ql, 0, sizeof ql);
        for (int r = 0; r < nrow; r++)
            if (q16) { sr[r] *= 127.0f / 32767.0f; quant_row16(FP(x, 1, (int64_t)r * D), 1, D, 1.0f / sr[r], qr + r * D, (uint8_t *)ql + r * D); }
            else quant_row(FP(x, 1, (int64_t)r * D), 1, D, NULL, iq[r], NULL, qr + r * D);
        for (int h = 0; h <= q16; h++)
            for (int r = 0; r < RB; r++)
                for (int sl = 0; sl < D / 8; sl++) cp8((h ? rplo : rp) + ((size_t)sl * 2 + r / 4) * 32 + (r % 4) * 8, (h ? ql : qr) + r * D + sl * 8);
        for (int i = 0; i < RB * D; i++) bad += ap[i] != rp[i];
        if (q16) for (int i = 0; i < RB * D; i++) bad += aplo[i] != rplo[i];
        for (int r = 0; r < RB; r++) bad += memcmp(&sq[r], &sr[r], 4) != 0;
    }
    free(x); free(ap);
    return bad;
}

/* ======================================================================== int8 fused */
#ifndef K3_NO_IME

/* phase A, per batch: K channel mean over keys (smoothing), V per-channel absmax -> scales, patterns */
static void i8_prepA(void *vc, int64_t b0, int64_t b1, int wid)
{
    tiles();
    (void)wid;
    actx *c = vc;
    attn_d *a = c->a;
    mbpi_graph *g = c->g;
    const int T = TM * TN, N = a->N, D = a->D, DV = a->DV;
    const void *k = mbpi_ptr(g, a->kt), *v = mbpi_ptr(g, a->vt);
    const int hk = !!(c->h & AH_K), hv = !!(c->h & AH_V);
    float *vmax = scratch(1, sizeof(float) * (a->DVp + 64));
    for (int64_t bt = b0; bt < b1; bt++) {
        const void *K = FP(k, hk, kbase(a, (int)bt)), *V = FP(v, hv, vbase(a, (int)bt));
        float *mean = a->kmean + bt * a->Dp;
        if (k3_attn_xpa != 0 && __riscv_vlenb() == 32 && D <= 64 && DV <= 64) {
            /* --attn-xpa (k3_kernopt9, X100 auto): all channels of a row in one e32 m8 group, so K and V are read in one
             * pass (m4 chunks of 32 channels walked the 62 KB of K / V rows of a CLIPSeg head twice, from L2); per
             * channel the same sums (even rows into s0, odd into s1, then s0 + s1) and maxima: same bytes */
            const size_t vl = __riscv_vsetvl_e32m8(D);
            vfloat32m8_t s0 = __riscv_vfmv_v_f_f32m8(0.0f, vl), s1 = s0;
            int n = 0;
#define LDF8(p, h, vl_) ((h) ? __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4((const _Float16 *)(p), vl_), vl_) : __riscv_vle32_v_f32m8((const float *)(p), vl_))
            for (; n + 1 < N; n += 2) {
                s0 = __riscv_vfadd_vv_f32m8(s0, LDF8(FP(K, hk, (int64_t)n * a->ksn), hk, vl), vl);
                s1 = __riscv_vfadd_vv_f32m8(s1, LDF8(FP(K, hk, (int64_t)(n + 1) * a->ksn), hk, vl), vl);
            }
            if (n < N) s0 = __riscv_vfadd_vv_f32m8(s0, LDF8(FP(K, hk, (int64_t)n * a->ksn), hk, vl), vl);
            __riscv_vse32_v_f32m8(mean, __riscv_vfmul_vf_f32m8(__riscv_vfadd_vv_f32m8(s0, s1, vl), (g_dbg & 1) ? 0.0f : 1.0f / N, vl), vl);
            const size_t vlv = __riscv_vsetvl_e32m8(DV);
            vfloat32m8_t m0 = __riscv_vfmv_v_f_f32m8(0.0f, vlv), m1 = m0;
            for (n = 0; n + 1 < N; n += 2) {
                m0 = __riscv_vfmax_vv_f32m8(m0, __riscv_vfabs_v_f32m8(LDF8(FP(V, hv, (int64_t)n * a->vsn), hv, vlv), vlv), vlv);
                m1 = __riscv_vfmax_vv_f32m8(m1, __riscv_vfabs_v_f32m8(LDF8(FP(V, hv, (int64_t)(n + 1) * a->vsn), hv, vlv), vlv), vlv);
            }
            if (n < N) m0 = __riscv_vfmax_vv_f32m8(m0, __riscv_vfabs_v_f32m8(LDF8(FP(V, hv, (int64_t)n * a->vsn), hv, vlv), vlv), vlv);
#undef LDF8
            __riscv_vse32_v_f32m8(vmax, __riscv_vfmax_vv_f32m8(m0, m1, vlv), vlv);
        } else {
        for (int j = 0; j < D;) {
            size_t vl = __riscv_vsetvl_e32m4(D - j);
            vfloat32m4_t s0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), s1 = s0;
            int n = 0;
            for (; n + 1 < N; n += 2) {
                s0 = __riscv_vfadd_vv_f32m4(s0, ldf(FP(K, hk, (int64_t)n * a->ksn + j), hk, vl), vl);
                s1 = __riscv_vfadd_vv_f32m4(s1, ldf(FP(K, hk, (int64_t)(n + 1) * a->ksn + j), hk, vl), vl);
            }
            if (n < N) s0 = __riscv_vfadd_vv_f32m4(s0, ldf(FP(K, hk, (int64_t)n * a->ksn + j), hk, vl), vl);
            __riscv_vse32_v_f32m4(mean + j, __riscv_vfmul_vf_f32m4(__riscv_vfadd_vv_f32m4(s0, s1, vl), (g_dbg & 1) ? 0.0f : 1.0f / N, vl), vl);
            j += (int)vl;
        }
        for (int j = 0; j < DV;) {
            size_t vl = __riscv_vsetvl_e32m4(DV - j);
            vfloat32m4_t m0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), m1 = m0;
            int n = 0;
            for (; n + 1 < N; n += 2) {
                m0 = __riscv_vfmax_vv_f32m4(m0, __riscv_vfabs_v_f32m4(ldf(FP(V, hv, (int64_t)n * a->vsn + j), hv, vl), vl), vl);
                m1 = __riscv_vfmax_vv_f32m4(m1, __riscv_vfabs_v_f32m4(ldf(FP(V, hv, (int64_t)(n + 1) * a->vsn + j), hv, vl), vl), vl);
            }
            if (n < N) m0 = __riscv_vfmax_vv_f32m4(m0, __riscv_vfabs_v_f32m4(ldf(FP(V, hv, (int64_t)n * a->vsn + j), hv, vl), vl), vl);
            __riscv_vse32_v_f32m4(vmax + j, __riscv_vfmax_vv_f32m4(m0, m1, vl), vl);
            j += (int)vl;
        }
        }
        float *vs = a->vsc + bt * a->DVp, *vi = a->vinv + bt * a->DVp;
        scales(vmax, DV, vs, vi);
        float *svp = a->svp + (size_t)bt * (a->DVp / TN) * T;
        for (int t = 0; t < a->DVp / TN; t++)
            for (int e = 0; e < T; e++) {
                const int dv = t * TN + e % TN;
                svp[t * T + e] = dv < DV ? vs[dv] : 0.0f;
            }
    }
}


/* ---- A100 (VLEN 1024) grouped K / V key-block quantisation (--attn-grp): 4 rows of 64 channels per e32m8 group, so
 * one vector op covers 4 keys; per-row absmax by a slide tree inside each 64-lane segment (max is exact and
 * order-free), per-row / per-channel factors as tiled patterns. Same values, same RNE conversions, same clamps as
 * rows_absmax / quant_row: byte-identical. */
#define GQ 4
static inline vfloat32m8_t ld_rows4(const void *X, int h, int64_t ld, int r0, int nr)
{
    if (h) {
        vfloat16m4_t c = __riscv_vfmv_v_f_f16m4(0, 256);
        const _Float16 *x = X;
        if (r0 + 0 < nr) c = __riscv_vset_v_f16m1_f16m4(c, 0, __riscv_vle16_v_f16m1(x + (int64_t)(r0 + 0) * ld, 64));
        if (r0 + 1 < nr) c = __riscv_vset_v_f16m1_f16m4(c, 1, __riscv_vle16_v_f16m1(x + (int64_t)(r0 + 1) * ld, 64));
        if (r0 + 2 < nr) c = __riscv_vset_v_f16m1_f16m4(c, 2, __riscv_vle16_v_f16m1(x + (int64_t)(r0 + 2) * ld, 64));
        if (r0 + 3 < nr) c = __riscv_vset_v_f16m1_f16m4(c, 3, __riscv_vle16_v_f16m1(x + (int64_t)(r0 + 3) * ld, 64));
        return __riscv_vfwcvt_f_f_v_f32m8(c, 256);
    }
    vfloat32m8_t c = __riscv_vfmv_v_f_f32m8(0.0f, 256);
    const float *x = X;
    if (r0 + 0 < nr) c = __riscv_vset_v_f32m2_f32m8(c, 0, __riscv_vle32_v_f32m2(x + (int64_t)(r0 + 0) * ld, 64));
    if (r0 + 1 < nr) c = __riscv_vset_v_f32m2_f32m8(c, 1, __riscv_vle32_v_f32m2(x + (int64_t)(r0 + 1) * ld, 64));
    if (r0 + 2 < nr) c = __riscv_vset_v_f32m2_f32m8(c, 2, __riscv_vle32_v_f32m2(x + (int64_t)(r0 + 2) * ld, 64));
    if (r0 + 3 < nr) c = __riscv_vset_v_f32m2_f32m8(c, 3, __riscv_vle32_v_f32m2(x + (int64_t)(r0 + 3) * ld, 64));
    return c;
}
/* per-row absmax of rows [0, nr) (x - sub; sub a tiled 256-lane pattern or NULL): one vfredmax per row on its m2 part
 * of the group (cheaper than a slide tree on the A100: board kernopt5 a4t) */
static void absmax_rows4(const void *X, int h, int64_t ld, int nr, const float *subp, float *amax, float *pat)
{
    const size_t vl = 256;
    const vfloat32m1_t z = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    for (int r0 = 0; r0 < nr; r0 += GQ) {
        vfloat32m8_t v = ld_rows4(X, h, ld, r0, nr);
        if (subp) v = __riscv_vfsub_vv_f32m8(v, __riscv_vle32_v_f32m8(subp, vl), vl);
        v = __riscv_vfabs_v_f32m8(v, vl);
        __riscv_vse32_v_f32m1(pat + 0, __riscv_vfredmax_vs_f32m2_f32m1(__riscv_vget_v_f32m8_f32m2(v, 0), z, 64), 1);
        __riscv_vse32_v_f32m1(pat + 1, __riscv_vfredmax_vs_f32m2_f32m1(__riscv_vget_v_f32m8_f32m2(v, 1), z, 64), 1);
        __riscv_vse32_v_f32m1(pat + 2, __riscv_vfredmax_vs_f32m2_f32m1(__riscv_vget_v_f32m8_f32m2(v, 2), z, 64), 1);
        __riscv_vse32_v_f32m1(pat + 3, __riscv_vfredmax_vs_f32m2_f32m1(__riscv_vget_v_f32m8_f32m2(v, 3), z, 64), 1);
        for (int g = 0; g < GQ && r0 + g < nr; g++) amax[r0 + g] = pat[g];
    }
}
/* the (x - sub) x factor of rows [0, nr) as a 256-lane group: factor = tiled per-channel pattern vinvp, or the per-row
 * inverses inv[] tiled through pat */
static inline vfloat32m8_t scaled_rows4(const void *X, int h, int64_t ld, int r0, int nr, const float *subp, const float *vinvp,
                                        const float *inv, float *pat)
{
    const size_t vl = 256;
    vfloat32m8_t v = ld_rows4(X, h, ld, r0, nr);
    if (subp) v = __riscv_vfsub_vv_f32m8(v, __riscv_vle32_v_f32m8(subp, vl), vl);
    vfloat32m8_t f;
    if (vinvp) f = __riscv_vle32_v_f32m8(vinvp, vl);
    else {
        for (int g = 0; g < GQ; g++) __riscv_vse32_v_f32m2(pat + g * 64, __riscv_vfmv_v_f_f32m2(r0 + g < nr ? inv[r0 + g] : 0.0f, 64), 64);
        f = __riscv_vle32_v_f32m8(pat, vl);
    }
    return __riscv_vfmul_vv_f32m8(v, f, vl);
}
/* rows [0, nr) -> q8 rows of 64 bytes (quant_row's conversion and clamp; rows >= nr not written) */
static void quant_rows4(const void *X, int h, int64_t ld, int nr, const float *subp, const float *vinvp, const float *inv,
                        int8_t *q8, float *pat)
{
    const size_t vl = 256;
    for (int r0 = 0; r0 < nr; r0 += GQ) {
        const vfloat32m8_t v = scaled_rows4(X, h, ld, r0, nr, subp, vinvp, inv, pat);
        vint32m8_t q = (k3_frm_bits() & 2) ? __riscv_vfcvt_x_f_v_i32m8(v, vl) : __riscv_vfcvt_x_f_v_i32m8(v, vl);
        q = __riscv_vmax_vx_i32m8(__riscv_vmin_vx_i32m8(q, 127, vl), -127, vl);
        const vint8m2_t b = __riscv_vnsra_wx_i8m2(__riscv_vnsra_wx_i16m4(q, 0, vl), 0, vl);
        __riscv_vse8_v_i8m2(q8 + (size_t)r0 * 64, b, (size_t)(nr - r0 < GQ ? nr - r0 : GQ) * 64);
    }
}
/* quant_row16 on rows [0, nr): hi / lo rows of 64 bytes */
static void quant_rows4_16(const void *X, int h, int64_t ld, int nr, const float *inv, int8_t *hi, uint8_t *lo, float *pat)
{
    const size_t vl = 256;
    for (int r0 = 0; r0 < nr; r0 += GQ) {
        const vfloat32m8_t v = scaled_rows4(X, h, ld, r0, nr, NULL, NULL, inv, pat);
        vint32m8_t q = (k3_frm_bits() & 2) ? __riscv_vfcvt_x_f_v_i32m8(v, vl) : __riscv_vfcvt_x_f_v_i32m8(v, vl);
        q = __riscv_vmax_vx_i32m8(__riscv_vmin_vx_i32m8(q, 32767, vl), -32767, vl);
        const size_t n = (size_t)(nr - r0 < GQ ? nr - r0 : GQ) * 64;
        __riscv_vse8_v_i8m2(hi + (size_t)r0 * 64, __riscv_vnsra_wx_i8m2(__riscv_vnsra_wx_i16m4(q, 8, vl), 0, vl), n);
        const vuint32m8_t l = __riscv_vand_vx_u32m8(__riscv_vreinterpret_v_i32m8_u32m8(q), 255, vl);
        __riscv_vse8_v_u8m2(lo + (size_t)r0 * 64, __riscv_vnsrl_wx_u8m2(__riscv_vnsrl_wx_u16m4(l, 0, vl), 0, vl), n);
    }
}
static inline void tile4(float *d, const float *x)   /* 64 values -> 4 copies */
{
    for (int g = 0; g < GQ; g++) memcpy(d + g * 64, x, 64 * sizeof(float));
}

/* phase B, per (batch, key block of NBT*TN keys): K quantised per key -> IME B layout (n = key, k = d);
 * V quantised per channel -> IME B layout (n = dv, k = key) through 8x8 byte transposes */
static void i8_prepB(void *vc, int64_t u0, int64_t u1, int wid)
{
    tiles();
    (void)wid;
    actx *c = vc;
    attn_d *a = c->a;
    mbpi_graph *g = c->g;
    const int T = TM * TN, N = a->N, D = a->D, DV = a->DV, ksq = a->ksq, ksp = a->ksp, KB = NBT * TN;
    const int nkb = a->Npad / KB;
    const void *k = mbpi_ptr(g, a->kt), *v = mbpi_ptr(g, a->vt);
    const int hk = !!(c->h & AH_K), hv = !!(c->h & AH_V);
    float *amax = scratch(1, sizeof(float) * 3 * (KB + 16)), *sk = amax + KB + 16, *ik = sk + KB + 16;
    int8_t *rows = scratch(2, (size_t)KB * (a->Dp > a->DVp ? a->Dp : a->DVp) + 64);
    const int grp = (k3_attn_grp > 0 || (k3_attn_grp < 0 && TM == 8)) && __riscv_vlenb() == 128 && D == 64 && a->Dp == 64 &&
                    DV == 64 && a->DVp == 64;
    float *gp = grp ? scratch(0, sizeof(float) * 4 * 256 + 64) : NULL;   /* mean, vinv, row-factor patterns */
    int gbt = -1;
    const int xpb = k3_attn_xpb != 0 && !grp && TM == 4 && TN == 4 && TK == 8 && __riscv_vlenb() == 32 && D == 64 && a->Dp == 64 &&
                    DV == 64 && a->DVp == 64;
    for (int64_t u = u0; u < u1; u++) {
        const int bt = (int)(u / nkb), kb0 = (int)(u % nkb) * KB, nk = N - kb0 < KB ? (N - kb0 > 0 ? N - kb0 : 0) : KB;
        if (xpb) {
            const void *K = FP(k, hk, kbase(a, bt) + (int64_t)kb0 * a->ksn), *V = FP(v, hv, vbase(a, bt) + (int64_t)kb0 * a->vsn);
            xpb_block(a, K, hk, a->ksn, V, hv, a->vsn, nk, a->kmean + (size_t)bt * a->Dp, a->vinv + (size_t)bt * a->DVp,
                      a->k8 + (size_t)bt * a->Npad * a->Dp + (size_t)(kb0 / KB) * ksq * NBT * TN * TK,
                      a->v8 + (size_t)bt * a->DVp * a->Npad, kb0 / TK, sk, rows);
            float *skp = a->skp + ((size_t)bt * a->NKT + kb0 / TN) * T;
            const float cs = a->scale * 1.44269504088896341f;
            for (int e = 0; e < 64; e++) {
                const int r = (e >> 4) * 4 + (e & 3);
                skp[e] = r < nk ? sk[r] * cs : 0.0f;
            }
            continue;
        }
        if (grp) {
            const void *K = FP(k, hk, kbase(a, bt) + (int64_t)kb0 * a->ksn), *V = FP(v, hv, vbase(a, bt) + (int64_t)kb0 * a->vsn);
            if (bt != gbt) { tile4(gp, a->kmean + (size_t)bt * a->Dp); tile4(gp + 256, a->vinv + (size_t)bt * a->DVp); gbt = bt; }
            memset(rows, 0, (size_t)KB * a->Dp);
            absmax_rows4(K, hk, a->ksn, nk, gp, amax, gp + 512);
            scales(amax, nk, sk, ik);
            quant_rows4(K, hk, a->ksn, nk, gp, NULL, ik, rows, gp + 512);
            int8_t *kb = a->k8 + (size_t)bt * a->Npad * a->Dp + (size_t)(kb0 / KB) * ksq * NBT * TN * TK;
            for (int jj = 0; jj < NBT; jj++)               /* [slab][jj][TN rows][TK]: the vpack network per 8 keys */
                k3_pack_vpack_rows(rows + (size_t)jj * TN * a->Dp, (size_t)a->Dp, TN, kb + (size_t)jj * TN * TK, (size_t)NBT * TN * TK);
            float *skp = a->skp + ((size_t)bt * a->NKT + kb0 / TN) * T;
            const float cs = a->scale * 1.44269504088896341f;
            for (int t = 0; t < NBT; t++)
                for (int e = 0; e < T; e++) {
                    const int r = t * TN + e % TN;
                    skp[t * T + e] = r < nk ? sk[r] * cs : 0.0f;
                }
            memset(rows, 0, (size_t)KB * a->DVp);
            quant_rows4(V, hv, a->vsn, nk, NULL, gp + 256, NULL, rows, gp + 512);
            int8_t *vb = a->v8 + (size_t)bt * a->DVp * a->Npad;
            /* 8 keys x 64 channels -> per channel 8 key bytes through 3 rounds of byte zips (smt.vpack e8, as the
             * fp16 im2col's columns -> rows): register kk = channels 16 kk .. 16 kk + 15 x 8 bytes, which land at a
             * 16-byte stride in the B layout (n = dv: TK bytes per channel row) */
            for (int kg = 0; kg < KB; kg += 8) {
                const int key = kb0 + kg, sl = key / TK, kk0 = key % TK;
                const int8_t *rq = rows + (size_t)kg * a->DVp;
                A_E8M1(128);
                vint8m1_t c0 = __riscv_vle8_v_i8m1(rq + 0 * 64, 64), c1 = __riscv_vle8_v_i8m1(rq + 1 * 64, 64);
                vint8m1_t c2 = __riscv_vle8_v_i8m1(rq + 2 * 64, 64), c3 = __riscv_vle8_v_i8m1(rq + 3 * 64, 64);
                vint8m1_t c4 = __riscv_vle8_v_i8m1(rq + 4 * 64, 64), c5 = __riscv_vle8_v_i8m1(rq + 5 * 64, 64);
                vint8m1_t c6 = __riscv_vle8_v_i8m1(rq + 6 * 64, 64), c7 = __riscv_vle8_v_i8m1(rq + 7 * 64, 64);
                vint8m2_t p0, p1, p2, p3, q0, q1, q2, q3, o0, o1;
                A_E8M1(128);
                ZIP_SEW(p0, c0, c4); ZIP_SEW(p1, c1, c5); ZIP_SEW(p2, c2, c6); ZIP_SEW(p3, c3, c7);
#define G0(x) __riscv_vget_v_i8m2_i8m1(x, 0)
#define G1(x) __riscv_vget_v_i8m2_i8m1(x, 1)
                ZIP_SEW(q0, G0(p0), G0(p2)); ZIP_SEW(q1, G1(p0), G1(p2)); ZIP_SEW(q2, G0(p1), G0(p3)); ZIP_SEW(q3, G1(p1), G1(p3));
                ZIP_SEW(o0, G0(q0), G0(q2)); ZIP_SEW(o1, G1(q0), G1(q2));
                const size_t v64 = __riscv_vsetvl_e64m1(16);
#define STV(reg, kk) __riscv_vsse64_v_u64m1((uint64_t *)(vb + (((size_t)((16 * (kk)) / KB) * ksp + sl) * NBT * TN + (16 * (kk)) % KB) * TK + kk0), \
                                            (ptrdiff_t)TK, __riscv_vreinterpret_v_u8m1_u64m1(__riscv_vreinterpret_v_i8m1_u8m1(reg)), v64)
                STV(G0(o0), 0); STV(G1(o0), 1); STV(G0(o1), 2); STV(G1(o1), 3);
#undef STV
#undef G0
#undef G1
            }
            continue;
        }
        const void *K = FP(k, hk, kbase(a, bt) + (int64_t)kb0 * a->ksn), *V = FP(v, hv, vbase(a, bt) + (int64_t)kb0 * a->vsn);
        const float *mean = a->kmean + (size_t)bt * a->Dp;
        /* K */
        rows_absmax(K, hk, a->ksn, nk, D, mean, amax);
        scales(amax, nk, sk, ik);
        memset(rows, 0, (size_t)KB * a->Dp);
        for (int r = 0; r < nk; r++) quant_row(FP(K, hk, (int64_t)r * a->ksn), hk, D, mean, ik[r], NULL, rows + (size_t)r * a->Dp);
        int8_t *kb = a->k8 + (size_t)bt * a->Npad * a->Dp + (size_t)(kb0 / KB) * ksq * NBT * TN * TK;
        for (int r = 0; r < KB; r++) {
            const int jj = r / TN, cc = r % TN;
            for (int sl = 0; sl < ksq; sl++) {
                int8_t *d = kb + ((size_t)sl * NBT + jj) * TN * TK + cc * TK;
                const int8_t *s = rows + (size_t)r * a->Dp + sl * TK;
                cp8(d, s);
                if (TK == 16) cp8(d + 8, s + 8);
            }
        }
        float *skp = a->skp + ((size_t)bt * a->NKT + kb0 / TN) * T;
        const float cs = a->scale * 1.44269504088896341f;
        for (int t = 0; t < NBT; t++)
            for (int e = 0; e < T; e++) {
                const int r = t * TN + e % TN;
                skp[t * T + e] = r < nk ? sk[r] * cs : 0.0f;
            }
        /* V: rows [KB][DVp] int8, then [dv][key] 8x8 blocks into the B layout */
        memset(rows, 0, (size_t)KB * a->DVp);
        const float *vi = a->vinv + (size_t)bt * a->DVp;
        for (int r = 0; r < nk; r++) quant_row(FP(V, hv, (int64_t)r * a->vsn), hv, DV, NULL, 0.0f, vi, rows + (size_t)r * a->DVp);
        int8_t *vb = a->v8 + (size_t)bt * a->DVp * a->Npad;
        for (int kg = 0; kg < KB; kg += 8)
            for (int dg = 0; dg < a->DVp; dg += 8) {
                uint64_t x[8];
                for (int r = 0; r < 8; r++) x[r] = *(const uint64_t *)(rows + (size_t)(kg + r) * a->DVp + dg);
                tr8(x);
                const int key = kb0 + kg, sl = key / TK, kk0 = key % TK;
                for (int cdv = 0; cdv < 8; cdv++) {
                    const int dv = dg + cdv, dvb = dv / KB, jj = (dv / TN) % NBT, cc = dv % TN;
                    *(uint64_t *)(vb + ((((size_t)dvb * ksp + sl) * NBT + jj) * TN + cc) * TK + kk0) = x[cdv];
                }
            }
    }
}

/* additive mask in the tile layout [MBT][NKT][T], log2 domain, -inf on padding keys; one per (mask set, rb) */
static void i8_mask(void *vc, int64_t u0, int64_t u1, int wid)
{
    tiles();
    (void)wid;
    actx *c = vc;
    attn_d *a = c->a;
    const void *mk = mbpi_ptr(c->g, a->mt);
    const int hm = !!(c->h & AH_M);
    const int T = TM * TN;
    for (int64_t u = u0; u < u1; u++) {
        const int bt = a->mask_shared ? 0 : (int)(u / a->nrb), rb = (int)(u % a->nrb);
        float *mp = a->mp + (size_t)u * MBT * a->NKT * T;
        for (int i = 0; i < MBT; i++)
            for (int r = 0; r < TM; r++) {
                const int m = rb * a->RB + i * TM + r;
                const void *mr = m < a->M ? FP(mk, hm, a->mrow[(int64_t)bt * a->M + m]) : NULL;
                for (int n = 0; n < a->Npad; n++) {
                    const float mv = !mr || n >= a->N ? 0.0f : hm ? (float)((const _Float16 *)mr)[n * a->msn] : ((const float *)mr)[n * a->msn];
                    const float val = n >= a->N ? -INFINITY : mr ? mv * 1.44269504088896341f : 0.0f;
                    mp[((size_t)i * a->NKT + n / TN) * T + r * TN + n % TN] = val;
                }
            }
    }
}

static inline void store_rows(float *dst, int64_t ld, const float *y, int rows, int cols)
{
    const int even = !(ld & 1) && !(((uintptr_t)dst) & 7) && cols == TN;
    for (int r = 0; r < rows; r++) {
        if (even) {
            uint64_t *d = (uint64_t *)(dst + r * ld);
            const uint64_t *s = (const uint64_t *)(y + r * TN);
            for (int e = 0; e < TN / 2; e++) d[e] = s[e];
        } else {
            uint32_t *d = (uint32_t *)(dst + r * ld);
            const uint32_t *s = (const uint32_t *)(y + r * TN);
            for (int e = 0; e < cols; e++) d[e] = s[e];
        }
    }
}

/* the 2x4-blocked IME GEMM over ks slabs: C tiles [i][j][T] int32 to cb */
#define IME_BLOCK(OP, A, B, KS, CB) do {                                                                       \
    size_t vl32_ = __riscv_vsetvl_e32m2(T);                                                                    \
    vint32m2_t c00 = __riscv_vmv_v_x_i32m2(0, vl32_), c01 = c00, c02 = c00, c03 = c00;                         \
    vint32m2_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;                                                     \
    const int8_t *pa_ = (A), *pb_ = (B);                                                                       \
    for (int s_ = 0; s_ < (KS); s_++, pa_ += MBT * tt, pb_ += NBT * bt_) {                                     \
        size_t vl8_ = __riscv_vsetvl_e8m1(tt);                                                                 \
        vint8m1_t a0 = __riscv_vle8_v_i8m1(pa_, vl8_), a1 = __riscv_vle8_v_i8m1(pa_ + tt, vl8_);               \
        vint8m1_t b0 = __riscv_vle8_v_i8m1(pb_, vl8_), b1 = __riscv_vle8_v_i8m1(pb_ + bt_, vl8_);              \
        OP(c00, a0, b0); OP(c10, a1, b0); OP(c01, a0, b1); OP(c11, a1, b1);                                    \
        vint8m1_t b2 = __riscv_vle8_v_i8m1(pb_ + 2 * bt_, vl8_), b3 = __riscv_vle8_v_i8m1(pb_ + 3 * bt_, vl8_); \
        OP(c02, a0, b2); OP(c12, a1, b2); OP(c03, a0, b3); OP(c13, a1, b3);                                    \
    }                                                                                                          \
    vl32_ = __riscv_vsetvl_e32m2(T);                                                                           \
    int32_t *cb_ = (CB);                                                                                       \
    __riscv_vse32_v_i32m2(cb_ + 0 * T, c00, vl32_); __riscv_vse32_v_i32m2(cb_ + 1 * T, c01, vl32_);           \
    __riscv_vse32_v_i32m2(cb_ + 2 * T, c02, vl32_); __riscv_vse32_v_i32m2(cb_ + 3 * T, c03, vl32_);           \
    __riscv_vse32_v_i32m2(cb_ + 4 * T, c10, vl32_); __riscv_vse32_v_i32m2(cb_ + 5 * T, c11, vl32_);           \
    __riscv_vse32_v_i32m2(cb_ + 6 * T, c12, vl32_); __riscv_vse32_v_i32m2(cb_ + 7 * T, c13, vl32_);           \
} while (0)

/* the same block with one e8 m2 A load and one e8 m4 B load per slab (kern_opt.c --gload; A100 auto); requires the
 * A tiles and the four B tiles of a slab contiguous (tt == bt_) */
#define IME_BLOCK_G(OP, A, B, KS, CB) do {                                                                     \
    size_t vl32_ = __riscv_vsetvl_e32m2(T);                                                                    \
    vint32m2_t c00 = __riscv_vmv_v_x_i32m2(0, vl32_), c01 = c00, c02 = c00, c03 = c00;                         \
    vint32m2_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;                                                     \
    const int8_t *pa_ = (A), *pb_ = (B);                                                                       \
    for (int s_ = 0; s_ < (KS); s_++, pa_ += MBT * tt, pb_ += NBT * bt_) {                                     \
        vint8m2_t A2 = __riscv_vle8_v_i8m2(pa_, __riscv_vsetvl_e8m2(2 * tt));                                  \
        vint8m4_t B4 = __riscv_vle8_v_i8m4(pb_, __riscv_vsetvl_e8m4(4 * bt_));                                 \
        vint8m1_t a0 = __riscv_vget_v_i8m2_i8m1(A2, 0), a1 = __riscv_vget_v_i8m2_i8m1(A2, 1);                  \
        vint8m1_t b0 = __riscv_vget_v_i8m4_i8m1(B4, 0), b1 = __riscv_vget_v_i8m4_i8m1(B4, 1);                  \
        vint8m1_t b2 = __riscv_vget_v_i8m4_i8m1(B4, 2), b3 = __riscv_vget_v_i8m4_i8m1(B4, 3);                  \
        A_E8M1(tt);                                                                                            \
        OP(c00, a0, b0); OP(c10, a1, b0); OP(c01, a0, b1); OP(c11, a1, b1);                                    \
        OP(c02, a0, b2); OP(c12, a1, b2); OP(c03, a0, b3); OP(c13, a1, b3);                                    \
    }                                                                                                          \
    vl32_ = __riscv_vsetvl_e32m2(T);                                                                           \
    int32_t *cb_ = (CB);                                                                                       \
    __riscv_vse32_v_i32m2(cb_ + 0 * T, c00, vl32_); __riscv_vse32_v_i32m2(cb_ + 1 * T, c01, vl32_);           \
    __riscv_vse32_v_i32m2(cb_ + 2 * T, c02, vl32_); __riscv_vse32_v_i32m2(cb_ + 3 * T, c03, vl32_);           \
    __riscv_vse32_v_i32m2(cb_ + 4 * T, c10, vl32_); __riscv_vse32_v_i32m2(cb_ + 5 * T, c11, vl32_);           \
    __riscv_vse32_v_i32m2(cb_ + 6 * T, c12, vl32_); __riscv_vse32_v_i32m2(cb_ + 7 * T, c13, vl32_);           \
} while (0)
#define IME_BLK(OP, A, B, KS, CB) do { if (gl) IME_BLOCK_G(OP, A, B, KS, CB); else IME_BLOCK(OP, A, B, KS, CB); } while (0)

/* Q K^T block with the 16-bit Q split fused (--attn-qkf, A100 grouped loads): acc = 0, the s8 high-byte pass, acc <<= 8,
 * the u8 low-byte pass onto the same accumulators (= 256 acc_hi + acc_lo, exact in int32 as the separate passes and
 * vadd), tiles stored straight to the score buffer rows of m-tiles 0 / 1 (distinct lines: no repeated stores to one
 * scratch block, which cost the A100 80-155 cycles each, board lmulbench) */
#define QK_SLABS(OP, A) do {                                                                                   \
    const int8_t *pa_ = (A), *pb_ = kbb;                                                                       \
    for (int s_ = 0; s_ < ksq; s_++, pa_ += MBT * tt, pb_ += NBT * bt_) {                                      \
        vint8m2_t A2 = __riscv_vle8_v_i8m2(pa_, __riscv_vsetvl_e8m2(2 * tt));                                  \
        vint8m4_t B4 = __riscv_vle8_v_i8m4(pb_, __riscv_vsetvl_e8m4(4 * bt_));                                 \
        vint8m1_t a0 = __riscv_vget_v_i8m2_i8m1(A2, 0), a1 = __riscv_vget_v_i8m2_i8m1(A2, 1);                  \
        vint8m1_t b0 = __riscv_vget_v_i8m4_i8m1(B4, 0), b1 = __riscv_vget_v_i8m4_i8m1(B4, 1);                  \
        vint8m1_t b2 = __riscv_vget_v_i8m4_i8m1(B4, 2), b3 = __riscv_vget_v_i8m4_i8m1(B4, 3);                  \
        A_E8M1(tt);                                                                                            \
        OP(c00, a0, b0); OP(c10, a1, b0); OP(c01, a0, b1); OP(c11, a1, b1);                                    \
        OP(c02, a0, b2); OP(c12, a1, b2); OP(c03, a0, b3); OP(c13, a1, b3);                                    \
    }                                                                                                          \
} while (0)

/* the chunk's u8 bytes [key tile 2 sl | key tile 2 sl + 1] (128 B) -> the A tile of slab sl (8-byte row zip): vl / vtype
 * saved and restored inside the asm (GCC does not re-issue vsetvli after an asm that changes them) */
#define PK64(dst, h) do { vint8m1_t t_; vint8m2_t z_; const vuint8m1_t h_ = (h);                                \
    __asm__ volatile("csrr t0, vl\n\tcsrr t1, vtype\n\tvsetivli zero, 16, e64, m1, ta, ma\n\t"                  \
                     "vslidedown.vi %0, %2, 8\n\tk3a_vpack0 %1, %2, %0\n\tli t2, 128\n\t"                     \
                     "vsetvli zero, t2, e8, m1, ta, ma\n\tvse8.v %1, (%3)\n\tvsetvl zero, t0, t1"             \
                     : "=&vr"(t_), "=&vr"(z_) : "vr"(h_), "r"(dst) : "t0", "t1", "t2", "memory"); } while (0)
/* four chunks in one vtype window */
#define PK64X4(D0, H0, D1, H1, D2, H2, D3, H3) do { vint8m1_t t_; vint8m2_t z_;                                  \
    const vuint8m1_t h0_ = (H0), h1_ = (H1), h2_ = (H2), h3_ = (H3);                                            \
    __asm__ volatile("csrr t0, vl\n\tcsrr t1, vtype\n\tli t2, 128\n\t"                                         \
                     "vsetivli zero, 16, e64, m1, ta, ma\n\tvslidedown.vi %0, %2, 8\n\tk3a_vpack0 %1, %2, %0\n\t"   \
                     "vsetvli zero, t2, e8, m1, ta, ma\n\tvse8.v %1, (%6)\n\t"                                   \
                     "vsetivli zero, 16, e64, m1, ta, ma\n\tvslidedown.vi %0, %3, 8\n\tk3a_vpack0 %1, %3, %0\n\t"   \
                     "vsetvli zero, t2, e8, m1, ta, ma\n\tvse8.v %1, (%7)\n\t"                                   \
                     "vsetivli zero, 16, e64, m1, ta, ma\n\tvslidedown.vi %0, %4, 8\n\tk3a_vpack0 %1, %4, %0\n\t"   \
                     "vsetvli zero, t2, e8, m1, ta, ma\n\tvse8.v %1, (%8)\n\t"                                   \
                     "vsetivli zero, 16, e64, m1, ta, ma\n\tvslidedown.vi %0, %5, 8\n\tk3a_vpack0 %1, %5, %0\n\t"   \
                     "vsetvli zero, t2, e8, m1, ta, ma\n\tvse8.v %1, (%9)\n\tvsetvl zero, t0, t1"               \
                     : "=&vr"(t_), "=&vr"(z_) : "vr"(h0_), "vr"(h1_), "vr"(h2_), "vr"(h3_), "r"(D0), "r"(D1), "r"(D2), "r"(D3) \
                     : "t0", "t1", "t2", "memory"); } while (0)

/* --attn-smf (A100: TM = TN = 8, TK = 16, T = 64, MBT = 2): the smvec2 softmax of one m-tile with the geometry as
 * constants (no thread-local tile loads or divisions in the loops), its row maxima / sums kept in registers (no
 * scratch round trips), the rounding-mode choice hoisted, and P written straight in the P V A layout (one byte zip
 * of each chunk's two key tiles, what phase 4 did from the u8 tiles). Same values, same order, same bytes. */
#define S_T 64
#define S_TN 8
static inline __attribute__((always_inline)) vfloat32m4_t vexp2_d(vfloat32m4_t t, size_t vl, const int dyn)
{
    t = __riscv_vfmax_vf_f32m4(t, -125.0f, vl);
    vint32m4_t n = dyn ? __riscv_vfcvt_x_f_v_i32m4(t, vl) : __riscv_vfcvt_x_f_v_i32m4(t, vl);
    vfloat32m4_t f = __riscv_vfsub_vv_f32m4(t, __riscv_vfcvt_f_x_v_f32m4(n, vl), vl);
    vfloat32m4_t p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(f, 9.6181291e-3f, vl), 5.5504109e-2f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 2.4022651e-1f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 6.9314718e-1f, vl);
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, f, vl), 1.0f, vl);
    vint32m4_t bits = __riscv_vadd_vv_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(p), __riscv_vsll_vx_i32m4(n, 23, vl), vl);
    return __riscv_vreinterpret_v_i32m4_f32m4(bits);
}
static inline __attribute__((always_inline)) void smf_tile(float *st, const float *skp, const float *mpi, const int mk,
                                                           const int N, const int NKT, const float *sqp, const float pq,
                                                           const int p16, int8_t *ap2i, int8_t *ap2loi, float *ppat_i,
                                                           const int dyn, const int t2)
{
    const size_t vl = __riscv_vsetvl_e32m4(2 * S_T);
    const vfloat32m4_t vsq = __riscv_vle32_v_f32m4(sqp, vl);
    vfloat32m4_t vmx0 = __riscv_vfmv_v_f_f32m4(-INFINITY, vl), vmx1 = vmx0;
    const int nfull = N / S_TN * S_T, ne = NKT * S_T;
    for (int e = 0; e < ne; e += 4 * S_T) {
        vfloat32m4_t t0 = __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4((const int32_t *)st + e, vl), vl);
        vfloat32m4_t t1 = __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4((const int32_t *)st + e + 2 * S_T, vl), vl);
        t0 = __riscv_vfmul_vv_f32m4(t0, __riscv_vfmul_vv_f32m4(vsq, __riscv_vle32_v_f32m4(skp + e, vl), vl), vl);
        t1 = __riscv_vfmul_vv_f32m4(t1, __riscv_vfmul_vv_f32m4(vsq, __riscv_vle32_v_f32m4(skp + e + 2 * S_T, vl), vl), vl);
        if (mk || e + 4 * S_T > nfull) {
            t0 = __riscv_vfadd_vv_f32m4(t0, __riscv_vle32_v_f32m4(mpi + e, vl), vl);
            t1 = __riscv_vfadd_vv_f32m4(t1, __riscv_vle32_v_f32m4(mpi + e + 2 * S_T, vl), vl);
        }
        __riscv_vse32_v_f32m4(st + e, t0, vl);
        __riscv_vse32_v_f32m4(st + e + 2 * S_T, t1, vl);
        vmx0 = __riscv_vfmax_vv_f32m4(vmx0, t0, vl);
        vmx1 = __riscv_vfmax_vv_f32m4(vmx1, t1, vl);
    }
    const vuint32m4_t id = __riscv_vand_vx_u32m4(__riscv_vid_v_u32m4(vl), S_TN - 1, vl);
    vfloat32m4_t w = __riscv_vfmax_vv_f32m4(vmx0, vmx1, vl);
    vfloat32m4_t vrm;
    if (t2) {
        /* --attn-smf 2: the row maxima on the 64 lanes of one m2 group (A100 cost per instruction scales with LMUL, not
         * vl: slides m4 33 cycles, m2 17; board segb / lmulbench), then the two halves of vrm = the same m2 value; fmax
         * is exact, so the same values */
        const size_t v2 = __riscv_vsetvl_e32m2(S_T);
        const vuint32m2_t id2 = __riscv_vand_vx_u32m2(__riscv_vid_v_u32m2(v2), S_TN - 1, v2);
        vfloat32m2_t w2 = __riscv_vfmax_vv_f32m2(__riscv_vget_v_f32m4_f32m2(w, 0), __riscv_vget_v_f32m4_f32m2(w, 1), v2);
        w2 = __riscv_vfmax_vv_f32m2(w2, __riscv_vslidedown_vx_f32m2(w2, 4, v2), v2);
        w2 = __riscv_vfmax_vv_f32m2(w2, __riscv_vslidedown_vx_f32m2(w2, 2, v2), v2);
        w2 = __riscv_vfmax_vv_f32m2(w2, __riscv_vslidedown_vx_f32m2(w2, 1, v2), v2);
        w2 = __riscv_vfmax_vf_f32m2(w2, -126.0f, v2);
        w2 = __riscv_vmerge_vvm_f32m2(w2, __riscv_vslideup_vx_f32m2(w2, w2, 1, v2), __riscv_vmsgeu_vx_u32m2_b16(id2, 1, v2), v2);
        w2 = __riscv_vmerge_vvm_f32m2(w2, __riscv_vslideup_vx_f32m2(w2, w2, 2, v2), __riscv_vmsgeu_vx_u32m2_b16(id2, 2, v2), v2);
        w2 = __riscv_vmerge_vvm_f32m2(w2, __riscv_vslideup_vx_f32m2(w2, w2, 4, v2), __riscv_vmsgeu_vx_u32m2_b16(id2, 4, v2), v2);
        vrm = __riscv_vset_v_f32m2_f32m4(__riscv_vset_v_f32m2_f32m4(__riscv_vundefined_f32m4(), 0, w2), 1, w2);
    } else {
    w = __riscv_vfmax_vv_f32m4(w, __riscv_vslidedown_vx_f32m4(w, S_T, vl), vl);
    w = __riscv_vfmax_vv_f32m4(w, __riscv_vslidedown_vx_f32m4(w, 4, vl), vl);
    w = __riscv_vfmax_vv_f32m4(w, __riscv_vslidedown_vx_f32m4(w, 2, vl), vl);
    w = __riscv_vfmax_vv_f32m4(w, __riscv_vslidedown_vx_f32m4(w, 1, vl), vl);
    w = __riscv_vfmax_vf_f32m4(w, -126.0f, vl);
    w = __riscv_vmerge_vvm_f32m4(w, __riscv_vslideup_vx_f32m4(w, w, 1, vl), __riscv_vmsgeu_vx_u32m4_b8(id, 1, vl), vl);
    w = __riscv_vmerge_vvm_f32m4(w, __riscv_vslideup_vx_f32m4(w, w, 2, vl), __riscv_vmsgeu_vx_u32m4_b8(id, 2, vl), vl);
    w = __riscv_vmerge_vvm_f32m4(w, __riscv_vslideup_vx_f32m4(w, w, 4, vl), __riscv_vmsgeu_vx_u32m4_b8(id, 4, vl), vl);
    vrm = __riscv_vslideup_vx_f32m4(w, w, S_T, vl);
    }
    vfloat32m4_t vs0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), vs1 = vs0;
    for (int e = 0; e < ne; e += 4 * S_T) {
        vfloat32m4_t x0 = vexp2_d(__riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(st + e, vl), vrm, vl), vl, dyn);
        vfloat32m4_t x1 = vexp2_d(__riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(st + e + 2 * S_T, vl), vrm, vl), vl, dyn);
        vs0 = __riscv_vfadd_vv_f32m4(vs0, x0, vl);
        vs1 = __riscv_vfadd_vv_f32m4(vs1, x1, vl);
        vuint16m2_t h0 = dyn ? __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x0, pq, vl), vl) : __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x0, pq, vl), vl);
        vuint16m2_t h1 = dyn ? __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x1, pq, vl), vl) : __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x1, pq, vl), vl);
        const int sl = e >> 7;                     /* e / (2 T) */
        int8_t *d0 = ap2i + (size_t)sl * 256, *d1 = d0 + 256;   /* slab tile (sl MBT + i) TM TK, i folded in ap2i */
        if (p16) {
            int8_t *l0 = ap2loi + (size_t)sl * 256, *l1 = l0 + 256;
            PK64X4(d0, __riscv_vnsrl_wx_u8m1(h0, 8, vl), d1, __riscv_vnsrl_wx_u8m1(h1, 8, vl),
                   l0, __riscv_vnsrl_wx_u8m1(h0, 0, vl), l1, __riscv_vnsrl_wx_u8m1(h1, 0, vl));
        } else {
            PK64(d0, __riscv_vnsrl_wx_u8m1(h0, 0, vl)); PK64(d1, __riscv_vnsrl_wx_u8m1(h1, 0, vl));
        }
    }
    const vfloat32m4_t v = __riscv_vfadd_vv_f32m4(vs0, vs1, vl);
    if (t2) {
        /* --attn-smf 2: row sums on one m2 group: lane r TN of [lanes 0..63] + slides 1..7, then [lanes 64..127] + slides
         * 0..7 = the m4 loop's offsets (j / TN) T + j % TN in the same order (0 + v first, as the m4 loop); the reciprocal
         * and the row pattern on m2 too (vfrdiv m4 193 cycles) */
        const size_t v2 = __riscv_vsetvl_e32m2(S_T);
        const vuint32m2_t id2 = __riscv_vand_vx_u32m2(__riscv_vid_v_u32m2(v2), S_TN - 1, v2);
        const vfloat32m2_t h0 = __riscv_vget_v_f32m4_f32m2(v, 0), h1 = __riscv_vget_v_f32m4_f32m2(v, 1);
        vfloat32m2_t a2 = __riscv_vfadd_vv_f32m2(__riscv_vfmv_v_f_f32m2(0.0f, v2), h0, v2);
        for (int j = 1; j < S_TN; j++) a2 = __riscv_vfadd_vv_f32m2(a2, __riscv_vslidedown_vx_f32m2(h0, j, v2), v2);
        a2 = __riscv_vfadd_vv_f32m2(a2, h1, v2);
        for (int j = 1; j < S_TN; j++) a2 = __riscv_vfadd_vv_f32m2(a2, __riscv_vslidedown_vx_f32m2(h1, j, v2), v2);
        const vbool16_t pos2 = __riscv_vmfgt_vf_f32m2_b16(a2, 0.0f, v2);
        vfloat32m2_t r2 = __riscv_vfrdiv_vf_f32m2(__riscv_vfmul_vf_f32m2(a2, pq, v2), 1.0f, v2);
        r2 = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.0f, v2), r2, pos2, v2);
        r2 = __riscv_vmerge_vvm_f32m2(r2, __riscv_vslideup_vx_f32m2(r2, r2, 1, v2), __riscv_vmsgeu_vx_u32m2_b16(id2, 1, v2), v2);
        r2 = __riscv_vmerge_vvm_f32m2(r2, __riscv_vslideup_vx_f32m2(r2, r2, 2, v2), __riscv_vmsgeu_vx_u32m2_b16(id2, 2, v2), v2);
        r2 = __riscv_vmerge_vvm_f32m2(r2, __riscv_vslideup_vx_f32m2(r2, r2, 4, v2), __riscv_vmsgeu_vx_u32m2_b16(id2, 4, v2), v2);
        __riscv_vse32_v_f32m2(ppat_i, r2, v2);
        return;
    }
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    for (int j = 0; j < 2 * S_TN; j++)
        acc = __riscv_vfadd_vv_f32m4(acc, __riscv_vslidedown_vx_f32m4(v, (j / S_TN) * S_T + j % S_TN, vl), vl);
    const vbool8_t pos = __riscv_vmfgt_vf_f32m4_b8(acc, 0.0f, vl);
    vfloat32m4_t rv = __riscv_vfrdiv_vf_f32m4(__riscv_vfmul_vf_f32m4(acc, pq, vl), 1.0f, vl);
    rv = __riscv_vmerge_vvm_f32m4(__riscv_vfmv_v_f_f32m4(0.0f, vl), rv, pos, vl);
    rv = __riscv_vmerge_vvm_f32m4(rv, __riscv_vslideup_vx_f32m4(rv, rv, 1, vl), __riscv_vmsgeu_vx_u32m4_b8(id, 1, vl), vl);
    rv = __riscv_vmerge_vvm_f32m4(rv, __riscv_vslideup_vx_f32m4(rv, rv, 2, vl), __riscv_vmsgeu_vx_u32m4_b8(id, 2, vl), vl);
    rv = __riscv_vmerge_vvm_f32m4(rv, __riscv_vslideup_vx_f32m4(rv, rv, 4, vl), __riscv_vmsgeu_vx_u32m4_b8(id, 4, vl), vl);
    __riscv_vse32_v_f32m4(ppat_i, rv, __riscv_vsetvl_e32m4(S_T));
}

/* --attn-x26 (k3_kernopt9, X100 auto for modes 3 / 6): the attention K loops in 2 x 6 blocks (kern_opt.c --x26's register
 * plan): A (2 m-tiles: Q or P, one byte plane) by one e8 m2 load (v2 v3), 4 K / V tiles by one e8 m4 load (v4..v7),
 * 2 more by one e8 m2 load (v0 v1; the 6 tiles may span two 4-tile blocks of the slab-major K / V layout), 12 int32
 * accumulators acc(i, j) = v(8 + 4 j + 2 i) (j < 4), v(24 + 4 (j - 4) + 2 i). Board microbenchmark (scripts/abench.c,
 * one X100, L1 operands): 2 x 6 0.70 vmadot / cycle at 62 slabs (2 x 4 with 6 m1 loads, the X100 IME_BLOCK: 0.50; a
 * 4 x 3 over both byte planes: 0.63) and 0.50 at 8 slabs (2 x 4: 0.38). Q K (mode 6): acc = hi-plane slabs, acc <<= 8,
 * lo-plane slabs onto the same registers, the qkf sequence (the same int32). P V: one 2 x 6 pass per byte plane,
 * accumulators stored raw (the fp32 epilogue combines them as before). A trailing 1 or 2 blocks run as 2 x 4. Exact
 * int32 per tile: byte-identical. */
#define XA_SLAB6(OP, A) "vsetvli zero, t3, e8, m4, ta, ma\n vle8.v v4, (t4)\n vsetvli zero, t1, e8, m2, ta, ma\n vle8.v v2, (" A ")\n" \
    "vle8.v v0, (t5)\n vsetvli zero, t2, e8, m1, ta, ma\n"                                                                 \
    OP " v8, v2, v4\n " OP " v10, v3, v4\n " OP " v12, v2, v5\n " OP " v14, v3, v5\n"                                     \
    OP " v16, v2, v6\n " OP " v18, v3, v6\n " OP " v20, v2, v7\n " OP " v22, v3, v7\n"                                    \
    OP " v24, v2, v0\n " OP " v26, v3, v0\n " OP " v28, v2, v1\n " OP " v30, v3, v1\n"                                    \
    "addi " A ", " A ", 64\n addi t4, t4, 128\n addi t5, t5, 128\n addi t6, t6, -1\n"
#define XA_SLAB4(OP, A) "vsetvli zero, t3, e8, m4, ta, ma\n vle8.v v4, (t4)\n vsetvli zero, t1, e8, m2, ta, ma\n vle8.v v2, (" A ")\n" \
    "vsetvli zero, t2, e8, m1, ta, ma\n"                                                                                   \
    OP " v8, v2, v4\n " OP " v10, v3, v4\n " OP " v12, v2, v5\n " OP " v14, v3, v5\n"                                     \
    OP " v16, v2, v6\n " OP " v18, v3, v6\n " OP " v20, v2, v7\n " OP " v22, v3, v7\n"                                    \
    "addi " A ", " A ", 64\n addi t4, t4, 128\n addi t6, t6, -1\n"
#define XA_Z "vsetivli zero, 16, e32, m2, ta, ma\n"                                                                       \
    "vmv.v.i v8, 0\n vmv.v.i v10, 0\n vmv.v.i v12, 0\n vmv.v.i v14, 0\n vmv.v.i v16, 0\n vmv.v.i v18, 0\n"                \
    "vmv.v.i v20, 0\n vmv.v.i v22, 0\n vmv.v.i v24, 0\n vmv.v.i v26, 0\n vmv.v.i v28, 0\n vmv.v.i v30, 0\n"                \
    "li t1, 64\n li t2, 32\n li t3, 128\n mv t4, %[bA]\n mv t5, %[bB]\n mv t6, %[n]\n"
#define XA_RW "vsetivli zero, 16, e32, m2, ta, ma\n mv t4, %[bA]\n mv t5, %[bB]\n mv t6, %[n]\n"
#define XA_SH6 "vsll.vi v8, v8, 8\n vsll.vi v10, v10, 8\n vsll.vi v12, v12, 8\n vsll.vi v14, v14, 8\n vsll.vi v16, v16, 8\n" \
    "vsll.vi v18, v18, 8\n vsll.vi v20, v20, 8\n vsll.vi v22, v22, 8\n vsll.vi v24, v24, 8\n vsll.vi v26, v26, 8\n"        \
    "vsll.vi v28, v28, 8\n vsll.vi v30, v30, 8\n"
#define XA_ST6 "vsetivli zero, 16, e32, m2, ta, ma\n"                                                                     \
    "vse32.v v8, (%[pA])\n addi t0, %[pA], 64\n vse32.v v12, (t0)\n addi t0, %[pA], 128\n vse32.v v16, (t0)\n"            \
    "addi t0, %[pA], 192\n vse32.v v20, (t0)\n vse32.v v24, (%[pB])\n addi t0, %[pB], 64\n vse32.v v28, (t0)\n"            \
    "add t0, %[pA], %[rs]\n vse32.v v10, (t0)\n addi t0, t0, 64\n vse32.v v14, (t0)\n addi t0, t0, 64\n vse32.v v18, (t0)\n" \
    "addi t0, t0, 64\n vse32.v v22, (t0)\n add t0, %[pB], %[rs]\n vse32.v v26, (t0)\n addi t0, t0, 64\n vse32.v v30, (t0)\n"
#define XA_ST4 "vsetivli zero, 16, e32, m2, ta, ma\n"                                                                     \
    "vse32.v v8, (%[pA])\n addi t0, %[pA], 64\n vse32.v v12, (t0)\n addi t0, %[pA], 128\n vse32.v v16, (t0)\n"            \
    "addi t0, %[pA], 192\n vse32.v v20, (t0)\n"                                                                           \
    "add t0, %[pA], %[rs]\n vse32.v v10, (t0)\n addi t0, t0, 64\n vse32.v v14, (t0)\n addi t0, t0, 64\n vse32.v v18, (t0)\n" \
    "addi t0, t0, 64\n vse32.v v22, (t0)\n"
#define XA_CLOB "t0", "t1", "t2", "t3", "t4", "t5", "t6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",  \
    "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",  \
    "v28", "v29", "v30", "v31", "memory"
/* Q K^T, 6 key tiles: tiles of bA (4) -> pA + i rs + 64 j, tiles of bB (2) -> pB + i rs + 64 j (bytes) */
static inline void xa_qk6(const int8_t *ah, const int8_t *al, const int8_t *bA, const int8_t *bB, long n, int32_t *pA, int32_t *pB, long rs)
{
    __asm__ volatile(XA_Z "1:\n" XA_SLAB6("k3a_vmadot", "%[ah]") "bnez t6, 1b\n"
                     XA_RW XA_SH6 "2:\n" XA_SLAB6("k3a_vmadotus", "%[al]") "bnez t6, 2b\n" XA_ST6
                     : [ah] "+r"(ah), [al] "+r"(al) : [bA] "r"(bA), [bB] "r"(bB), [n] "r"(n), [pA] "r"(pA), [pB] "r"(pB), [rs] "r"(rs)
                     : XA_CLOB);
}
static inline void xa_qk4(const int8_t *ah, const int8_t *al, const int8_t *bA, long n, int32_t *pA, long rs)
{
    const int8_t *bB = bA;
    __asm__ volatile(XA_Z "1:\n" XA_SLAB4("k3a_vmadot", "%[ah]") "bnez t6, 1b\n"
                     XA_RW "vsll.vi v8, v8, 8\n vsll.vi v10, v10, 8\n vsll.vi v12, v12, 8\n vsll.vi v14, v14, 8\n"
                     "vsll.vi v16, v16, 8\n vsll.vi v18, v18, 8\n vsll.vi v20, v20, 8\n vsll.vi v22, v22, 8\n"
                     "2:\n" XA_SLAB4("k3a_vmadotus", "%[al]") "bnez t6, 2b\n" XA_ST4
                     : [ah] "+r"(ah), [al] "+r"(al) : [bA] "r"(bA), [bB] "r"(bB), [n] "r"(n), [pA] "r"(pA), [rs] "r"(rs)
                     : XA_CLOB);
}
/* P V, one byte plane (unsigned A) */
static inline void xa_pv6(const int8_t *a, const int8_t *bA, const int8_t *bB, long n, int32_t *pA, int32_t *pB, long rs)
{
    __asm__ volatile(XA_Z "1:\n" XA_SLAB6("k3a_vmadotus", "%[a]") "bnez t6, 1b\n" XA_ST6
                     : [a] "+r"(a) : [bA] "r"(bA), [bB] "r"(bB), [n] "r"(n), [pA] "r"(pA), [pB] "r"(pB), [rs] "r"(rs)
                     : XA_CLOB);
}
static inline void xa_pv4(const int8_t *a, const int8_t *bA, long n, int32_t *pA, long rs)
{
    const int8_t *bB = bA;
    __asm__ volatile(XA_Z "1:\n" XA_SLAB4("k3a_vmadotus", "%[a]") "bnez t6, 1b\n" XA_ST4
                     : [a] "+r"(a) : [bA] "r"(bA), [bB] "r"(bB), [n] "r"(n), [pA] "r"(pA), [rs] "r"(rs)
                     : XA_CLOB);
}
/* xa_tiles over na units of one head (--attn-np): each K / V group is loaded from L2 once and re-read from L1 by the
 * other units' K loops right after (K / V traffic per query row / na). QK: A0[s] / A1[s] the hi / lo planes of unit s,
 * output C[s]; PV: A0[s] / A1[s] the two P planes, each its own pass, plane h to C[s] + h ch (int32 elements). */
static void xa_tiles_n(int qk, int na, int8_t *const *A0, int8_t *const *A1, const int8_t *b, size_t bblk, int nt, long ks,
                       int32_t *const *C, size_t ch, long rs)
{
    int t = 0;
    for (; t + 12 <= nt; t += 12) {
        const int8_t *B0 = b + (size_t)(t / 4) * bblk, *B1 = B0 + bblk, *B2 = B1 + bblk;
        for (int g = 0; g < 2; g++)
            for (int s = 0; s < na; s++)
                for (int h = 0; h < (qk ? 1 : 2); h++) {
                    int32_t *c0 = C[s] + (size_t)h * ch + (size_t)16 * t;
                    const int8_t *a0 = h ? A1[s] : A0[s];
                    if (qk) {
                        if (g == 0) xa_qk6(A0[s], A1[s], B0, B1, ks, c0, c0 + 4 * 16, rs);
                        else xa_qk6(A0[s], A1[s], B2, B1 + 64, ks, c0 + 8 * 16, c0 + 6 * 16, rs);
                    } else {
                        if (g == 0) xa_pv6(a0, B0, B1, ks, c0, c0 + 4 * 16, rs);
                        else xa_pv6(a0, B2, B1 + 64, ks, c0 + 8 * 16, c0 + 6 * 16, rs);
                    }
                }
    }
    for (; t < nt; t += 4)
        for (int s = 0; s < na; s++)
            for (int h = 0; h < (qk ? 1 : 2); h++) {
                int32_t *c0 = C[s] + (size_t)h * ch + (size_t)16 * t;
                if (qk) xa_qk4(A0[s], A1[s], b + (size_t)(t / 4) * bblk, ks, c0, rs);
                else xa_pv4(h ? A1[s] : A0[s], b + (size_t)(t / 4) * bblk, ks, c0, rs);
            }
}
/* every tile of nt (a multiple of 4) through 2 x 6 (3-block chunks: tiles 0-3 + 4-5, then 6-7 + 8-11) and 2 x 4 (the
 * trailing blocks); B tile t at b + (t / 4) bblk + (t % 4) 32, output tile t of row i at c + i rs + 64 t (bytes) */
static void xa_tiles(int qk, const int8_t *a0, const int8_t *a1, const int8_t *b, size_t bblk, int nt, long ks, int32_t *c, long rs)
{
    int t = 0;
    for (; t + 12 <= nt; t += 12) {
        const int8_t *B0 = b + (size_t)(t / 4) * bblk, *B1 = B0 + bblk, *B2 = B1 + bblk;
        int32_t *c0 = (int32_t *)((char *)c + 64 * (size_t)t);
        if (qk) {
            xa_qk6(a0, a1, B0, B1, ks, c0, c0 + 4 * 16, rs);
            xa_qk6(a0, a1, B2, B1 + 64, ks, c0 + 8 * 16, c0 + 6 * 16, rs);
        } else {
            xa_pv6(a0, B0, B1, ks, c0, c0 + 4 * 16, rs);
            xa_pv6(a0, B2, B1 + 64, ks, c0 + 8 * 16, c0 + 6 * 16, rs);
        }
    }
    for (; t < nt; t += 4) {
        int32_t *c0 = (int32_t *)((char *)c + 64 * (size_t)t);
        if (qk) xa_qk4(a0, a1, b + (size_t)(t / 4) * bblk, ks, c0, rs);
        else xa_pv4(a0, b + (size_t)(t / 4) * bblk, ks, c0, rs);
    }
}

/* r8's i8_unit, kept verbatim for every path but the X100 --attn-x26 one (the restructured multi-unit loop below costs the
 * A100 ~4 % in Q K / softmax code generation: board v2 units 81.2 -> 84.6 ms per 5 CLIPSeg runs) */
static void i8_unit_a(void *vc, int64_t u0, int64_t u1, int wid)
{
    tiles();
    actx *c = vc;
    attn_d *a = c->a;
    mbpi_graph *g = c->g;
    const int T = TM * TN, NKT = a->NKT, ksq = a->ksq, ksp = a->ksp, RB = a->RB, tt = TM * TK, bt_ = TN * TK;
    const int p16 = a->mode == 3 || a->mode == 6;           /* P as 16 bits = two u8 IME passes */
    const int q16 = a->mode == 6;                           /* Q as 16 bits too (s8 high byte, u8 low byte) */
    const int gl = k3_gload > 0 || (k3_gload < 0 && TM == 8);    /* grouped operand loads (A100 auto) */
    const int vp = k3_vpack != 0 && TM == 8;                   /* vpack pack networks (A100) */
    const void *q = mbpi_ptr(g, a->qt);
    void *o = mbpi_ptr(g, a->ot);
    const int hq = !!(c->h & AH_Q), ho = !!(c->h & AH_O);
    const int smf = (k3_attn_smf > 0 || (k3_attn_smf < 0 && TM == 8)) && vp && TM == 8 && TN == 8 && TK == 16 && !(NKT & 3);
    const int t2 = smf && (k3_attn_smf == 2 || k3_attn_smf < 0);
    int frm_rne = 0;
    if (t2) { long fr; __asm__ volatile("frrm %0" : "=r"(fr)); frm_rne = fr == 0; }
    const int qkf = k3_attn_qkf != 0;            /* grouped loads in QK_SLABS on both clusters */
    /* --attn-xpd (k3_kernopt8, X100 auto): the softmax's u8 P chunk (two key tiles of 4 rows x 4 keys = slab sl of the
     * P V A layout) leaves through one in-register e32 gather (words 0 4 1 5 2 6 3 7) straight into ap2 / ap2lo: the
     * bytes phase 4 wrote with segment loads / stores (board pb2: 128 cycles per 8 slabs vs ~1.5 cycles per gather) */
    const int xpd = !smf && k3_attn_xpd != 0 && TN == 4 && TK == 8 && TM == 4 && __riscv_vlenb() == 32;
    static const uint32_t xpd_idx[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    static int phdbg = -1;                       /* K3_ATTN_PH (timing only, wrong results): 1 no P V K loop, 2 no P V epilogue, 4 no Q K K loop */
    if (phdbg < 0) { const char *e = getenv("K3_ATTN_PH"); phdbg = e ? atoi(e) : 0; }
    static int pfdbg = -1;                       /* K3_ATTN_PF (probe): 1 prefetch V after Q K, 2 prefetch V at the unit start, 4 next dv block at each P V block */
    if (pfdbg < 0) { const char *e = getenv("K3_ATTN_PF"); pfdbg = e ? atoi(e) : 0; }
    const int grpq = (k3_attn_grp > 0 || (k3_attn_grp < 0 && TM == 8)) && __riscv_vlenb() == 128 && a->D == 64 && a->Dp == 64;
    int8_t *ap = scratch(1, 4 * (size_t)RB * a->Dp + 64), *qrows = ap + (size_t)RB * a->Dp;
    int8_t *aplo = qrows + (size_t)RB * a->Dp, *qlo = aplo + (size_t)RB * a->Dp;
    int32_t *sacc = scratch(2, sizeof(int32_t) * (size_t)MBT * NKT * T + 64);
    uint8_t *p8 = scratch(3, 2 * (size_t)MBT * NKT * T + 64), *p8lo = p8 + (size_t)MBT * NKT * T;
    int8_t *ap2 = scratch(4, 2 * (size_t)RB * a->Npad + 64), *ap2lo = ap2 + (size_t)RB * a->Npad;
    float *pat = scratch(5, sizeof(float) * 8 * T + 64);
    float *sq = scratch(6, sizeof(float) * 3 * (RB + 16)), *iq = sq + RB + 16, *amx = iq + RB + 16;
    int32_t *cb = scratch(7, sizeof(int32_t) * 2 * MBT * NBT * T + 64);
    float *ybt = (float *)scratch(0, sizeof(float) * (MBT * NBT + 2) * T + 64), *ppat = ybt + MBT * NBT * T;
    for (int64_t u = u0; u < u1; u++) {
        const int bt = (int)(u / a->nrb), rb = (int)(u % a->nrb), m0 = rb * RB;
        const int nrow = a->M - m0 < RB ? a->M - m0 : RB;
        uint64_t p0 = mbpi_now_ns(), p1;
#define PH(k) do { p1 = mbpi_now_ns(); g_ph[wid & 15][k] += p1 - p0; p0 = p1; } while (0)
        if (pfdbg & 2) { const int8_t *v_ = a->v8 + (size_t)bt * a->DVp * a->Npad; for (size_t o_ = 0; o_ < (size_t)a->DVp * a->Npad; o_ += 64) __asm__ volatile("prefetch.r 0(%0)" ::"r"(v_ + o_)); }
        /* 1. Q rows -> int8 per-row scale, A layout [ksq][MBT][TM][TK] */
        const void *Q = FP(q, hq, qbase(a, bt) + (int64_t)m0 * a->qsm);
        if (grpq) absmax_rows4(Q, hq, a->qsm, nrow, NULL, amx, pat);
        else rows_absmax(Q, hq, a->qsm, nrow, a->D, NULL, amx);
        scales(amx, nrow, sq, iq);
        for (int r = nrow; r < RB; r++) sq[r] = 0.0f;
        memset(qrows, 0, (size_t)RB * a->Dp);
        if (grpq) {                                            /* grouped rows (A100, D 64): same values */
            if (q16) {
                memset(qlo, 0, (size_t)RB * a->Dp);
                for (int r = 0; r < nrow; r++) { sq[r] *= 127.0f / 32767.0f; iq[r] = 1.0f / sq[r]; }
                quant_rows4_16(Q, hq, a->qsm, nrow, iq, qrows, (uint8_t *)qlo, pat);
            } else quant_rows4(Q, hq, a->qsm, nrow, NULL, NULL, iq, qrows, pat);
        } else
        if (q16) {
            memset(qlo, 0, (size_t)RB * a->Dp);
            for (int r = 0; r < nrow; r++) {
                sq[r] *= 127.0f / 32767.0f;
                quant_row16(FP(Q, hq, (int64_t)r * a->qsm), hq, a->D, 1.0f / sq[r], qrows + (size_t)r * a->Dp, (uint8_t *)qlo + (size_t)r * a->Dp);
            }
        } else
            for (int r = 0; r < nrow; r++) quant_row(FP(Q, hq, (int64_t)r * a->qsm), hq, a->D, NULL, iq[r], NULL, qrows + (size_t)r * a->Dp);
        if (vp)                                                /* A100: the vpack network, same bytes */
            for (int h = 0; h <= q16; h++)
                for (int i = 0; i < MBT; i++)
                    k3_pack_vpack_rows((h ? qlo : qrows) + (size_t)i * TM * a->Dp, (size_t)a->Dp, TM, (h ? aplo : ap) + (size_t)i * tt, (size_t)MBT * tt);
        else
        for (int h = 0; h <= q16; h++)
            for (int r = 0; r < RB; r++)
                for (int sl = 0; sl < ksq; sl++) {
                    int8_t *d = (h ? aplo : ap) + ((size_t)sl * MBT + r / TM) * tt + (r % TM) * TK;
                    const int8_t *s = (h ? qlo : qrows) + (size_t)r * a->Dp + sl * TK;
                    cp8(d, s);
                    if (TK == 16) cp8(d + 8, s + 8);
                }
        PH(0);
        /* 2. scores on the IME -> sacc [MBT][NKT][T] */
        const int8_t *kb = a->k8 + (size_t)bt * a->Npad * a->Dp;
        if (phdbg & 4) ;
        else if (qkf) {
            for (int nb = 0; nb < a->Npad / (NBT * TN); nb++) {
                const int8_t *kbb = kb + (size_t)nb * ksq * NBT * bt_;
                size_t v32 = __riscv_vsetvl_e32m2(T);
                vint32m2_t c00 = __riscv_vmv_v_x_i32m2(0, v32), c01 = c00, c02 = c00, c03 = c00;
                vint32m2_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;
                QK_SLABS(VMADOT, ap);
                if (q16) {
                    v32 = __riscv_vsetvl_e32m2(T);
                    c00 = __riscv_vsll_vx_i32m2(c00, 8, v32); c01 = __riscv_vsll_vx_i32m2(c01, 8, v32);
                    c02 = __riscv_vsll_vx_i32m2(c02, 8, v32); c03 = __riscv_vsll_vx_i32m2(c03, 8, v32);
                    c10 = __riscv_vsll_vx_i32m2(c10, 8, v32); c11 = __riscv_vsll_vx_i32m2(c11, 8, v32);
                    c12 = __riscv_vsll_vx_i32m2(c12, 8, v32); c13 = __riscv_vsll_vx_i32m2(c13, 8, v32);
                    QK_SLABS(VMADOTUS, aplo);
                }
                v32 = __riscv_vsetvl_e32m2(T);
                int32_t *s0 = sacc + (size_t)nb * NBT * T, *s1 = sacc + ((size_t)NKT + nb * NBT) * T;
                __riscv_vse32_v_i32m2(s0 + 0 * T, c00, v32); __riscv_vse32_v_i32m2(s0 + 1 * T, c01, v32);
                __riscv_vse32_v_i32m2(s0 + 2 * T, c02, v32); __riscv_vse32_v_i32m2(s0 + 3 * T, c03, v32);
                __riscv_vse32_v_i32m2(s1 + 0 * T, c10, v32); __riscv_vse32_v_i32m2(s1 + 1 * T, c11, v32);
                __riscv_vse32_v_i32m2(s1 + 2 * T, c12, v32); __riscv_vse32_v_i32m2(s1 + 3 * T, c13, v32);
            }
        } else
        for (int nb = 0; nb < a->Npad / (NBT * TN); nb++) {
            IME_BLK(VMADOT, ap, kb + (size_t)nb * ksq * NBT * bt_, ksq, cb);
            if (q16) {                                         /* acc = 256 acc_hi + acc_lo, exact in int32 */
                int32_t *cl = cb + MBT * NBT * T;
                IME_BLK(VMADOTUS, aplo, kb + (size_t)nb * ksq * NBT * bt_, ksq, cl);
                for (int e = 0; e < MBT * NBT * T;) {
                    size_t vl = __riscv_vsetvl_e32m4(MBT * NBT * T - e);
                    __riscv_vse32_v_i32m4(cb + e, __riscv_vadd_vv_i32m4(__riscv_vsll_vx_i32m4(__riscv_vle32_v_i32m4(cb + e, vl), 8, vl), __riscv_vle32_v_i32m4(cl + e, vl), vl), vl);
                    e += (int)vl;
                }
            }
            for (int i = 0; i < MBT; i++) memcpy(sacc + ((size_t)i * NKT + nb * NBT) * T, cb + (size_t)i * NBT * T, sizeof(int32_t) * NBT * T);
        }
        if (pfdbg & 1) { const int8_t *v_ = a->v8 + (size_t)bt * a->DVp * a->Npad; for (size_t o_ = 0; o_ < (size_t)a->DVp * a->Npad; o_ += 64) __asm__ volatile("prefetch.r 0(%0)" ::"r"(v_ + o_)); }
        PH(1);
        /* 3. per m-tile: t = acc sq sk c log2e + mask; base-2 softmax; P quantised in the tile layout */
        const float *skp = a->skp + (size_t)bt * NKT * T;
        const float *mpb = a->mt < 0 ? NULL : a->mp + (size_t)((a->mask_shared ? 0 : bt) * a->nrb + rb) * MBT * NKT * T;
        float spv[16];
        const float pq = p16 ? 65535.0f : 255.0f;
        if (smf) {
            /* --attn-smf (A100 auto): smf_tile per m-tile, then the P V row-scale pattern */
            /* --attn-smf 2 (A100 auto): m2 reduction tails, and the dynamic rounding mode when frm is RNE on entry
             * (read once per unit call; the static-RNE converts cost two frm writes each, ~25-40 cycles of vector
             * pipeline drain per pair, board p2b: 0.6 of 3.4 cycles per element) */
            const int dyn = (k3_frm_bits() & 2) || (t2 && frm_rne), mk = mpb != NULL;
            for (int i = 0; i < MBT; i++) {
                float *sqp = pat;
                if (t2) {                  /* constant geometry (T, TN are thread-locals: two divisions per lane) */
                    const float *sqi = sq + i * S_TN;
                    for (int e = 0; e < 2 * S_T; e += S_TN) {
                        const float x = sqi[(e & (S_T - 1)) >> 3];
                        for (int c = 0; c < S_TN; c++) sqp[e + c] = x;
                    }
                } else
                for (int e = 0; e < 2 * T; e++) sqp[e] = sq[i * TM + (e % T) / TN];
                const float *mpi = mpb ? mpb + (size_t)i * NKT * T : a->mp;
                float *st = (float *)(sacc + (size_t)i * NKT * T);
                if (t2) smf_tile(st, skp, mpi, mk, a->N, NKT, sqp, pq, p16, ap2 + (size_t)i * 128, ap2lo + (size_t)i * 128, ppat + i * T, dyn, 1);
                else if (dyn) smf_tile(st, skp, mpi, mk, a->N, NKT, sqp, pq, p16, ap2 + (size_t)i * 128, ap2lo + (size_t)i * 128, ppat + i * T, 1, 0);
                else smf_tile(st, skp, mpi, mk, a->N, NKT, sqp, pq, p16, ap2 + (size_t)i * 128, ap2lo + (size_t)i * 128, ppat + i * T, 0, 0);
            }
            memcpy(pat, ppat, sizeof(float) * 2 * T);
        } else
        for (int i = 0; i < MBT; i++) {
            float *sqp = pat, *rmp = pat + 2 * T, *red = pat + 4 * T;
            /* lane e of a 2-tile chunk belongs to row (e % T) / TN; --smvec: the per-row fills, maxima and sums
             * as strided vector ops over the TM rows (column j = lanes h T + c, c < TN, stride TN), in the scalar
             * loops' exact order (sums: lanes added column by column, h then c; vfrdiv = 1 / x): the A100 spent ~30 %
             * of its softmax in the scalar loops (board kernopt4 t3) */
            const int smv = k3_smvec == 1 || (k3_smvec < 0 && TM == 8), smv2 = k3_smvec2 > 0 || (k3_smvec2 < 0 && TM == 8);
            if (smv) {
                const size_t vr = __riscv_vsetvl_e32m1(TM);
                const vfloat32m1_t vq = __riscv_vle32_v_f32m1(sq + i * TM, vr);
                for (int j = 0; j < 2 * TN; j++) __riscv_vsse32_v_f32m1(sqp + (j / TN) * T + j % TN, TN * 4, vq, vr);
            } else
            for (int e = 0; e < 2 * T; e++) sqp[e] = sq[i * TM + (e % T) / TN];
            const float *mpi = mpb ? mpb + (size_t)i * NKT * T : a->mp;
            float *st = (float *)(sacc + (size_t)i * NKT * T);
            const size_t vl = __riscv_vsetvl_e32m4(2 * T);
            const vfloat32m4_t vsq = __riscv_vle32_v_f32m4(sqp, vl);
            vfloat32m4_t vmx0 = __riscv_vfmv_v_f_f32m4(-INFINITY, vl), vmx1 = vmx0;
            for (int e = 0; e < NKT * T; e += 4 * T) {     /* NKT is a multiple of 4: two chunks per step */
                vfloat32m4_t t0 = __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4((const int32_t *)st + e, vl), vl);
                vfloat32m4_t t1 = __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4((const int32_t *)st + e + 2 * T, vl), vl);
                t0 = __riscv_vfmul_vv_f32m4(t0, __riscv_vfmul_vv_f32m4(vsq, __riscv_vle32_v_f32m4(skp + e, vl), vl), vl);
                t1 = __riscv_vfmul_vv_f32m4(t1, __riscv_vfmul_vv_f32m4(vsq, __riscv_vle32_v_f32m4(skp + e + 2 * T, vl), vl), vl);
                if (mpb || e + 4 * T > a->N / TN * T) {      /* no mask: only the padded key tiles */
                    t0 = __riscv_vfadd_vv_f32m4(t0, __riscv_vle32_v_f32m4(mpi + e, vl), vl);
                    t1 = __riscv_vfadd_vv_f32m4(t1, __riscv_vle32_v_f32m4(mpi + e + 2 * T, vl), vl);
                }
                __riscv_vse32_v_f32m4(st + e, t0, vl);
                __riscv_vse32_v_f32m4(st + e + 2 * T, t1, vl);
                vmx0 = __riscv_vfmax_vv_f32m4(vmx0, t0, vl);
                vmx1 = __riscv_vfmax_vv_f32m4(vmx1, t1, vl);
            }
            __riscv_vse32_v_f32m4(red, __riscv_vfmax_vv_f32m4(vmx0, vmx1, vl), vl);
            if (smv2) {                                 /* register slides, no strided ops (A100) */
                const size_t vl2 = __riscv_vsetvl_e32m4(2 * T);
                vfloat32m4_t v = __riscv_vle32_v_f32m4(red, vl2);
                vfloat32m4_t w = __riscv_vfmax_vv_f32m4(v, __riscv_vslidedown_vx_f32m4(v, T, vl2), vl2);   /* h folded */
                for (int sh = TN / 2; sh >= 1; sh /= 2) w = __riscv_vfmax_vv_f32m4(w, __riscv_vslidedown_vx_f32m4(w, sh, vl2), vl2);
                w = __riscv_vfmax_vf_f32m4(w, -126.0f, vl2);          /* lane r TN: row r's clamped max */
                const vuint32m4_t id = __riscv_vand_vx_u32m4(__riscv_vid_v_u32m4(vl2), TN - 1, vl2);
                for (int sh = 1; sh < TN; sh *= 2)                    /* spread lane r TN over its TN lanes */
                    w = __riscv_vmerge_vvm_f32m4(w, __riscv_vslideup_vx_f32m4(w, w, sh, vl2), __riscv_vmsgeu_vx_u32m4_b8(id, sh, vl2), vl2);
                w = __riscv_vslideup_vx_f32m4(w, w, T, vl2);          /* second key tile: the same rows */
                __riscv_vse32_v_f32m4(rmp, w, vl2);
            } else
            if (smv) {                                  /* max is exact and order-free; vfmax(NaN, -126) = -126 */
                const size_t vr = __riscv_vsetvl_e32m1(TM);
                vfloat32m1_t m = __riscv_vfmv_v_f_f32m1(-INFINITY, vr);
                for (int j = 0; j < 2 * TN; j++)
                    m = __riscv_vfmax_vv_f32m1(m, __riscv_vlse32_v_f32m1(red + (j / TN) * T + j % TN, TN * 4, vr), vr);
                m = __riscv_vfmax_vf_f32m1(m, -126.0f, vr);
                for (int j = 0; j < 2 * TN; j++) __riscv_vsse32_v_f32m1(rmp + (j / TN) * T + j % TN, TN * 4, m, vr);
            } else {
            float rm[8];
            for (int r = 0; r < TM; r++) {
                float m = -INFINITY;
                for (int h = 0; h < 2; h++)
                    for (int cc = 0; cc < TN; cc++) m = red[h * T + r * TN + cc] > m ? red[h * T + r * TN + cc] : m;
                rm[r] = m > -126.0f ? m : -126.0f;
            }
            for (int e = 0; e < 2 * T; e++) rmp[e] = rm[(e % T) / TN];
            }
            const vfloat32m4_t vrm = __riscv_vle32_v_f32m4(rmp, vl);
            vfloat32m4_t vs0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), vs1 = vs0;
            uint8_t *pi = p8 + (size_t)i * NKT * T, *pl = p8lo + (size_t)i * NKT * T;
            for (int e = 0; e < NKT * T; e += 4 * T) {
                vfloat32m4_t x0 = vexp2_fast(__riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(st + e, vl), vrm, vl), vl);
                vfloat32m4_t x1 = vexp2_fast(__riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(st + e + 2 * T, vl), vrm, vl), vl);
                vs0 = __riscv_vfadd_vv_f32m4(vs0, x0, vl);
                vs1 = __riscv_vfadd_vv_f32m4(vs1, x1, vl);
                vuint16m2_t h0 = ((k3_frm_bits() & 2) ? __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x0, pq, vl), vl) : __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x0, pq, vl), vl));
                vuint16m2_t h1 = ((k3_frm_bits() & 2) ? __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x1, pq, vl), vl) : __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x1, pq, vl), vl));
                if (xpd) {
                    const vuint32m1_t gi = __riscv_vle32_v_u32m1(xpd_idx, 8);
                    const size_t so = ((size_t)(e / (2 * T)) * MBT + i) * TM * TK, s1 = so + (size_t)MBT * TM * TK;
#define XPD(dst, h, sh) __riscv_vse32_v_u32m1((uint32_t *)(dst), __riscv_vrgather_vv_u32m1(__riscv_vreinterpret_v_u8m1_u32m1(__riscv_vnsrl_wx_u8m1(h, sh, vl)), gi, 8), 8)
                    if (p16) { XPD(ap2 + so, h0, 8); XPD(ap2 + s1, h1, 8); XPD(ap2lo + so, h0, 0); XPD(ap2lo + s1, h1, 0); }
                    else { XPD(ap2 + so, h0, 0); XPD(ap2 + s1, h1, 0); }
#undef XPD
                } else
                if (p16) {
                    __riscv_vse8_v_u8m1(pi + e, __riscv_vnsrl_wx_u8m1(h0, 8, vl), vl);
                    __riscv_vse8_v_u8m1(pi + e + 2 * T, __riscv_vnsrl_wx_u8m1(h1, 8, vl), vl);
                    __riscv_vse8_v_u8m1(pl + e, __riscv_vnsrl_wx_u8m1(h0, 0, vl), vl);
                    __riscv_vse8_v_u8m1(pl + e + 2 * T, __riscv_vnsrl_wx_u8m1(h1, 0, vl), vl);
                } else {
                    __riscv_vse8_v_u8m1(pi + e, __riscv_vnsrl_wx_u8m1(h0, 0, vl), vl);
                    __riscv_vse8_v_u8m1(pi + e + 2 * T, __riscv_vnsrl_wx_u8m1(h1, 0, vl), vl);
                }
            }
            __riscv_vse32_v_f32m4(red, __riscv_vfadd_vv_f32m4(vs0, vs1, vl), vl);
            if (smv2) {                                 /* row sums in the scalar loop's order: column j of every row
                                                           lands on lane r TN by a slide; added j = 0 .. 2 TN - 1 */
                const size_t vl2 = __riscv_vsetvl_e32m4(2 * T);
                vfloat32m4_t v = __riscv_vle32_v_f32m4(red, vl2);
                vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl2);
                for (int j = 0; j < 2 * TN; j++)
                    acc = __riscv_vfadd_vv_f32m4(acc, __riscv_vslidedown_vx_f32m4(v, (j / TN) * T + j % TN, vl2), vl2);
                const vbool8_t pos = __riscv_vmfgt_vf_f32m4_b8(acc, 0.0f, vl2);
                vfloat32m4_t rv = __riscv_vfrdiv_vf_f32m4(__riscv_vfmul_vf_f32m4(acc, pq, vl2), 1.0f, vl2);
                rv = __riscv_vmerge_vvm_f32m4(__riscv_vfmv_v_f_f32m4(0.0f, vl2), rv, pos, vl2);
                __riscv_vse32_v_f32m4(red, rv, vl2);
                for (int r = 0; r < TM; r++) spv[i * TM + r] = red[r * TN];
            } else
            if (smv) {
                const size_t vr = __riscv_vsetvl_e32m1(TM);
                vfloat32m1_t sv = __riscv_vfmv_v_f_f32m1(0.0f, vr);
                for (int j = 0; j < 2 * TN; j++)
                    sv = __riscv_vfadd_vv_f32m1(sv, __riscv_vlse32_v_f32m1(red + (j / TN) * T + j % TN, TN * 4, vr), vr);
                const vbool32_t pos = __riscv_vmfgt_vf_f32m1_b32(sv, 0.0f, vr);
                vfloat32m1_t rv = __riscv_vfrdiv_vf_f32m1(__riscv_vfmul_vf_f32m1(sv, pq, vr), 1.0f, vr);
                rv = __riscv_vmerge_vvm_f32m1(__riscv_vfmv_v_f_f32m1(0.0f, vr), rv, pos, vr);
                __riscv_vse32_v_f32m1(spv + i * TM, rv, vr);
            } else
            for (int r = 0; r < TM; r++) {
                float s = 0.0f;
                for (int h = 0; h < 2; h++)
                    for (int cc = 0; cc < TN; cc++) s += red[h * T + r * TN + cc];
                spv[i * TM + r] = s > 0.0f ? 1.0f / (pq * s) : 0.0f;
            }
        }
        PH(2);
        /* 4. P tiles -> A layout [ksp][MBT][TM][TK] (a slab = TK / TN = 2 key tiles side by side) */
        if (smf || xpd) ;                                      /* written by the softmax */
        else if (vp) {                                              /* A100: slab = zip8(key tile 2sl, key tile 2sl + 1) */
            for (int h = 0; h <= p16; h++) {
                const uint8_t *src = h ? p8lo : p8;
                int8_t *dst = h ? ap2lo : ap2;
                for (int sl = 0; sl < ksp; sl++)
                    for (int i = 0; i < MBT; i++) {
                        const uint8_t *s0 = src + ((size_t)i * NKT + sl * 2) * T;
                        const size_t v64 = __riscv_vsetvl_e8m1(T);
                        vint8m1_t x = __riscv_vle8_v_i8m1((const int8_t *)s0, v64), y = __riscv_vle8_v_i8m1((const int8_t *)s0 + T, v64);
                        vint8m2_t z;
                        A_E64M1(16);
                        ZIP_SEW(z, x, y);
                        __riscv_vse8_v_i8m1(dst + ((size_t)sl * MBT + i) * TM * TK, __riscv_vget_v_i8m2_i8m1(z, 0), __riscv_vsetvl_e8m1(128));
                    }
            }
        } else if (TN == 4 && TK == 8 && k3_attn_xpp != 0) {
            /* X100: a slab's two key tiles (4 rows x 4 bytes each, 32 contiguous bytes) as 8 e32 segment fields,
             * stored as fields (0 4 1 5 2 6 3 7) at the A layout's slab stride: same bytes as the copies below */
            for (int h = 0; h <= p16; h++) {
                const uint8_t *src = h ? p8lo : p8;
                int8_t *dst = h ? ap2lo : ap2;
                for (int i = 0; i < MBT; i++)
                    for (int sl0 = 0; sl0 < ksp; sl0 += 8) {
                        const size_t vs = __riscv_vsetvl_e32m1(ksp - sl0 < 8 ? ksp - sl0 : 8);
                        const vuint32m1x8_t f = __riscv_vlseg8e32_v_u32m1x8((const uint32_t *)(src + ((size_t)i * NKT + sl0 * 2) * T), vs);
                        vuint32m1x8_t o8 = f;
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 0, __riscv_vget_v_u32m1x8_u32m1(f, 0));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 1, __riscv_vget_v_u32m1x8_u32m1(f, 4));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 2, __riscv_vget_v_u32m1x8_u32m1(f, 1));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 3, __riscv_vget_v_u32m1x8_u32m1(f, 5));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 4, __riscv_vget_v_u32m1x8_u32m1(f, 2));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 5, __riscv_vget_v_u32m1x8_u32m1(f, 6));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 6, __riscv_vget_v_u32m1x8_u32m1(f, 3));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 7, __riscv_vget_v_u32m1x8_u32m1(f, 7));
                        __riscv_vssseg8e32_v_u32m1x8((uint32_t *)(dst + ((size_t)sl0 * MBT + i) * TM * TK), (ptrdiff_t)MBT * TM * TK, o8, vs);
                    }
            }
        } else
        for (int h = 0; h <= p16; h++) {
            const uint8_t *src = h ? p8lo : p8;
            int8_t *dst = h ? ap2lo : ap2;
            for (int sl = 0; sl < ksp; sl++)
                for (int i = 0; i < MBT; i++)
                    for (int r = 0; r < TM; r++) {
                        int8_t *d = dst + (((size_t)sl * MBT + i) * TM + r) * TK;
                        const uint8_t *s0 = src + ((size_t)i * NKT + sl * 2) * T + r * TN;
                        if (TN == 8) { cp8(d, s0); cp8(d + 8, s0 + T); }
                        else { cp4(d, s0); cp4(d + 4, s0 + T); }
                    }
        }
        PH(3);
        /* 5. O = P V on the IME: y = (256 acc_hi + acc_lo) sp sv */
        const int8_t *vb = a->v8 + (size_t)bt * a->DVp * a->Npad;
        const float *svp = a->svp + (size_t)bt * (a->DVp / TN) * T;
        if (!smf) for (int e = 0; e < 2 * T; e++) pat[e] = spv[(e / T) * TM + (e % T) / TN];
        const int64_t Oi = obase(a, bt) + (int64_t)m0 * a->osm;
        float *yb = pat + 4 * T;
        k3_epi16 eo;
        const int pvst = k3_attn_pvst != 0 && a->DV % (NBT * TN) == 0;
        if (pvst) {                            /* the unit's O rows as a GEMM output: row stride osm, columns dv */
            memset(&eo, 0, sizeof eo);
            eo.out[0] = (char *)o + (Oi << (ho ? 1 : 2));
            eo.is16[0] = ho;
            eo.M = nrow; eo.N = a->DV; eo.N0 = (int)a->osm; eo.tm = TM; eo.tn = TN; eo.nbt = NBT;
        }
        for (int dvb = 0; dvb < a->ndvb; dvb++) {
            const int8_t *bb = vb + (size_t)dvb * ksp * NBT * bt_;
            if ((pfdbg & 4) && dvb + 1 < a->ndvb) for (size_t o_ = 0; o_ < (size_t)ksp * NBT * bt_; o_ += 64) __asm__ volatile("prefetch.r 0(%0)" ::"r"(bb + (size_t)ksp * NBT * bt_ + o_));
            if (!(phdbg & 1)) {
            IME_BLK(VMADOTUS, ap2, bb, ksp, cb);
            if (p16) IME_BLK(VMADOTUS, ap2lo, bb, ksp, cb + MBT * NBT * T);
            }
            if (phdbg & 2) continue;
            const size_t vl32 = __riscv_vsetvl_e32m2(T);
            if (pvst) {                        /* same y per element into 8 distinct tile slots, one block store */
                float *yt = ybt;
                const int ni = nrow > TM ? 2 : 1;
                for (int i = 0; i < ni; i++) {
                    const vfloat32m2_t vsp = __riscv_vle32_v_f32m2(pat + i * T, vl32);
                    for (int j = 0; j < NBT; j++) {
                        const int dv0 = (dvb * NBT + j) * TN;
                        const int32_t *ch = cb + (size_t)(i * NBT + j) * T;
                        vfloat32m2_t y = __riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(ch, vl32), vl32);
                        if (p16) y = __riscv_vfmacc_vf_f32m2(__riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(ch + MBT * NBT * T, vl32), vl32), 256.0f, y, vl32);
                        y = __riscv_vfmul_vv_f32m2(y, __riscv_vfmul_vv_f32m2(vsp, __riscv_vle32_v_f32m2(svp + (size_t)(dv0 / TN) * T, vl32), vl32), vl32);
                        __riscv_vse32_v_f32m2(yt + (size_t)(i * NBT + j) * T, y, vl32);
                    }
                }
                k3_f16_block_store(&eo, yt, ni, 0, dvb * NBT);
                continue;
            }
            for (int i = 0; i < MBT; i++) {
                const int rows = nrow - i * TM < TM ? nrow - i * TM : TM;
                if (rows <= 0) break;
                const vfloat32m2_t vsp = __riscv_vle32_v_f32m2(pat + i * T, vl32);
                for (int j = 0; j < NBT; j++) {
                    const int dv0 = (dvb * NBT + j) * TN;
                    if (dv0 >= a->DV) break;
                    const int32_t *ch = cb + (size_t)(i * NBT + j) * T;
                    vfloat32m2_t y = __riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(ch, vl32), vl32);
                    if (p16) y = __riscv_vfmacc_vf_f32m2(__riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(ch + MBT * NBT * T, vl32), vl32), 256.0f, y, vl32);
                    y = __riscv_vfmul_vv_f32m2(y, __riscv_vfmul_vv_f32m2(vsp, __riscv_vle32_v_f32m2(svp + (size_t)(dv0 / TN) * T, vl32), vl32), vl32);
                    const int64_t oe = Oi + (int64_t)(i * TM) * a->osm + dv0;
                    const int cols = a->DV - dv0 < TN ? a->DV - dv0 : TN;
                    if (ho) {                          /* the conversion pass's narrowing (dynamic frm), rows of TN halves */
                        _Float16 *y16 = (_Float16 *)yb;
                        __riscv_vse16_v_f16m1(y16, __riscv_vfncvt_f_f_w_f16m1(y, vl32), vl32);
                        _Float16 *d = (_Float16 *)o + oe;
                        for (int r = 0; r < rows; r++) memcpy(d + (int64_t)r * a->osm, y16 + r * TN, sizeof(_Float16) * cols);
                    } else {
                        __riscv_vse32_v_f32m2(yb, y, vl32);
                        store_rows((float *)o + oe, a->osm, yb, rows, cols);
                    }
                }
            }
        }
        PH(4);
#undef PH
    }
}

static void i8_unit(void *vc, int64_t u0, int64_t u1, int wid)
{
    tiles();
    actx *c = vc;
    attn_d *a = c->a;
    mbpi_graph *g = c->g;
    const int T = TM * TN, NKT = a->NKT, ksq = a->ksq, ksp = a->ksp, RB = a->RB, tt = TM * TK, bt_ = TN * TK;
    const int p16 = a->mode == 3 || a->mode == 6;           /* P as 16 bits = two u8 IME passes */
    const int q16 = a->mode == 6;                           /* Q as 16 bits too (s8 high byte, u8 low byte) */
    const int gl = k3_gload > 0 || (k3_gload < 0 && TM == 8);    /* grouped operand loads (A100 auto) */
    const int vp = k3_vpack != 0 && TM == 8;                   /* vpack pack networks (A100) */
    const void *q = mbpi_ptr(g, a->qt);
    void *o = mbpi_ptr(g, a->ot);
    const int hq = !!(c->h & AH_Q), ho = !!(c->h & AH_O);
    const int smf = (k3_attn_smf > 0 || (k3_attn_smf < 0 && TM == 8)) && vp && TM == 8 && TN == 8 && TK == 16 && !(NKT & 3);
    const int t2 = smf && (k3_attn_smf == 2 || k3_attn_smf < 0);
    int frm_rne = 0;
    if (t2) { long fr; __asm__ volatile("frrm %0" : "=r"(fr)); frm_rne = fr == 0; }
    const int qkf = k3_attn_qkf != 0;            /* grouped loads in QK_SLABS on both clusters */
    /* --attn-xpd (k3_kernopt8, X100 auto): the softmax's u8 P chunk (two key tiles of 4 rows x 4 keys = slab sl of the
     * P V A layout) leaves through one in-register e32 gather (words 0 4 1 5 2 6 3 7) straight into ap2 / ap2lo: the
     * bytes phase 4 wrote with segment loads / stores (board pb2: 128 cycles per 8 slabs vs ~1.5 cycles per gather) */
    const int xpd = !smf && k3_attn_xpd != 0 && TN == 4 && TK == 8 && TM == 4 && __riscv_vlenb() == 32;
    static const uint32_t xpd_idx[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    static int phdbg = -1;                       /* K3_ATTN_PH (timing only, wrong results): 1 no P V K loop, 2 no P V epilogue, 4 no Q K K loop; x26: 8 every unit reads the K of head 0 */
    if (phdbg < 0) { const char *e = getenv("K3_ATTN_PH"); phdbg = e ? atoi(e) : 0; }
    static int pfdbg = -1;                       /* K3_ATTN_PF (probe): 1 prefetch V after Q K, 2 prefetch V at the unit start, 4 next dv block at each P V block */
    if (pfdbg < 0) { const char *e = getenv("K3_ATTN_PF"); pfdbg = e ? atoi(e) : 0; }
    const int grpq = (k3_attn_grp > 0 || (k3_attn_grp < 0 && TM == 8)) && __riscv_vlenb() == 128 && a->D == 64 && a->Dp == 64;
    const int x100t = TM == 4 && TN == 4 && TK == 8 && __riscv_vlenb() == 32;
    const int xq = k3_attn_xq != 0 && x100t && a->D == 64 && a->Dp == 64;
    const int x26 = k3_attn_x26 != 0 && x100t && p16;          /* P V in 2 x 6; Q K too when q16 (and qkf) */
    const int NTV = a->ndvb * NBT;                              /* x26 P V: accumulators [2 h + i][NTV][T] */
    /* --attn-np N (k3_kernopt9, X100 x26 auto 4): N consecutive units of one head per step, per-unit buffers in slots */
    const int NPU = x26 ? (k3_attn_np > 0 ? (k3_attn_np > 4 ? 4 : k3_attn_np) : 4) : 1;
#define SZ64(n) (((size_t)(n) + 127) & ~(size_t)63)
    const size_t z1 = SZ64(4 * (size_t)RB * a->Dp), z2 = SZ64(sizeof(int32_t) * (size_t)MBT * NKT * T),
                 z3 = SZ64(2 * (size_t)MBT * NKT * T), z4 = SZ64(2 * (size_t)RB * a->Npad), z5 = SZ64(sizeof(float) * 8 * T),
                 z6 = SZ64(sizeof(float) * 3 * (RB + 16)), z7 = SZ64(sizeof(int32_t) * (x26 ? (size_t)4 * NTV * T : 2 * MBT * NBT * T)),
                 z0 = SZ64(sizeof(float) * (MBT * NBT + 2) * T);
    int8_t *S1 = scratch(1, NPU * z1), *S4 = scratch(4, NPU * z4);
    int32_t *S2 = scratch(2, NPU * z2), *S7 = scratch(7, NPU * z7);
    uint8_t *S3 = scratch(3, NPU * z3);
    float *S5 = scratch(5, NPU * z5), *S6 = scratch(6, NPU * z6), *S0 = (float *)scratch(0, NPU * z0);
    float SPV[4][16];
#define SLOT(s_) const int rb = rb0 + (s_), m0 = rb * RB; const int nrow = a->M - m0 < RB ? a->M - m0 : RB;                   \
    int8_t *ap = S1 + (s_) * z1, *qrows = ap + (size_t)RB * a->Dp, *aplo = qrows + (size_t)RB * a->Dp, *qlo = aplo + (size_t)RB * a->Dp; \
    int32_t *sacc = (int32_t *)((char *)S2 + (s_) * z2); uint8_t *p8 = S3 + (s_) * z3, *p8lo = p8 + (size_t)MBT * NKT * T;     \
    int8_t *ap2 = S4 + (s_) * z4, *ap2lo = ap2 + (size_t)RB * a->Npad; float *pat = (float *)((char *)S5 + (s_) * z5);          \
    float *sq = (float *)((char *)S6 + (s_) * z6), *iq = sq + RB + 16, *amx = iq + RB + 16;                                      \
    int32_t *cb = (int32_t *)((char *)S7 + (s_) * z7); float *ybt = (float *)((char *)S0 + (s_) * z0), *ppat = ybt + MBT * NBT * T; \
    float *spv = SPV[s_];                                                                                                      \
    (void)nrow; (void)ap; (void)qrows; (void)aplo; (void)qlo; (void)sacc; (void)p8; (void)p8lo; (void)ap2; (void)ap2lo;     \
    (void)pat; (void)sq; (void)iq; (void)amx; (void)cb; (void)ybt; (void)ppat; (void)spv;
    for (int64_t u = u0; u < u1;) {
        const int bt = (int)(u / a->nrb), rb0 = (int)(u % a->nrb);
        int np = NPU;
        if (np > u1 - u) np = (int)(u1 - u);
        if (np > a->nrb - rb0) np = a->nrb - rb0;
        uint64_t p0 = mbpi_now_ns(), p1;
#define PH(k) do { p1 = mbpi_now_ns(); g_ph[wid & 15][k] += p1 - p0; p0 = p1; } while (0)
        if (pfdbg & 2) { const int8_t *v_ = a->v8 + (size_t)bt * a->DVp * a->Npad; for (size_t o_ = 0; o_ < (size_t)a->DVp * a->Npad; o_ += 64) __asm__ volatile("prefetch.r 0(%0)" ::"r"(v_ + o_)); }
        for (int s = 0; s < np; s++) { SLOT(s)
        /* 1. Q rows -> int8 per-row scale, A layout [ksq][MBT][TM][TK] */
        const void *Q = FP(q, hq, qbase(a, bt) + (int64_t)m0 * a->qsm);
        if (xq) xq_rows(Q, hq, a->qsm, nrow, RB, q16, sq, ap, aplo);
        else {
        if (grpq) absmax_rows4(Q, hq, a->qsm, nrow, NULL, amx, pat);
        else rows_absmax(Q, hq, a->qsm, nrow, a->D, NULL, amx);
        scales(amx, nrow, sq, iq);
        for (int r = nrow; r < RB; r++) sq[r] = 0.0f;
        memset(qrows, 0, (size_t)RB * a->Dp);
        if (grpq) {                                            /* grouped rows (A100, D 64): same values */
            if (q16) {
                memset(qlo, 0, (size_t)RB * a->Dp);
                for (int r = 0; r < nrow; r++) { sq[r] *= 127.0f / 32767.0f; iq[r] = 1.0f / sq[r]; }
                quant_rows4_16(Q, hq, a->qsm, nrow, iq, qrows, (uint8_t *)qlo, pat);
            } else quant_rows4(Q, hq, a->qsm, nrow, NULL, NULL, iq, qrows, pat);
        } else
        if (q16) {
            memset(qlo, 0, (size_t)RB * a->Dp);
            for (int r = 0; r < nrow; r++) {
                sq[r] *= 127.0f / 32767.0f;
                quant_row16(FP(Q, hq, (int64_t)r * a->qsm), hq, a->D, 1.0f / sq[r], qrows + (size_t)r * a->Dp, (uint8_t *)qlo + (size_t)r * a->Dp);
            }
        } else
            for (int r = 0; r < nrow; r++) quant_row(FP(Q, hq, (int64_t)r * a->qsm), hq, a->D, NULL, iq[r], NULL, qrows + (size_t)r * a->Dp);
        if (vp)                                                /* A100: the vpack network, same bytes */
            for (int h = 0; h <= q16; h++)
                for (int i = 0; i < MBT; i++)
                    k3_pack_vpack_rows((h ? qlo : qrows) + (size_t)i * TM * a->Dp, (size_t)a->Dp, TM, (h ? aplo : ap) + (size_t)i * tt, (size_t)MBT * tt);
        else
        for (int h = 0; h <= q16; h++)
            for (int r = 0; r < RB; r++)
                for (int sl = 0; sl < ksq; sl++) {
                    int8_t *d = (h ? aplo : ap) + ((size_t)sl * MBT + r / TM) * tt + (r % TM) * TK;
                    const int8_t *s = (h ? qlo : qrows) + (size_t)r * a->Dp + sl * TK;
                    cp8(d, s);
                    if (TK == 16) cp8(d + 8, s + 8);
                }
        }
        }
        PH(0);
        /* 2. scores on the IME -> sacc [MBT][NKT][T] */
        const int8_t *kb = a->k8 + (size_t)bt * a->Npad * a->Dp;
        if (phdbg & 4) ;
        else if (x26 && q16 && qkf) {      /* --attn-x26: sacc rows i at sacc + i NKT T; the np units share each K group */
            int8_t *A0[4], *A1[4];
            int32_t *C[4];
            for (int s = 0; s < np; s++) { A0[s] = S1 + s * z1; A1[s] = A0[s] + 2 * (size_t)RB * a->Dp; C[s] = (int32_t *)((char *)S2 + s * z2); }
            xa_tiles_n(1, np, A0, A1, (phdbg & 8) ? a->k8 : kb, (size_t)ksq * NBT * bt_, NKT, ksq, C, 0, (long)NKT * T * 4);
        }
        else for (int s = 0; s < np; s++) { SLOT(s)
        if (qkf) {
            for (int nb = 0; nb < a->Npad / (NBT * TN); nb++) {
                const int8_t *kbb = kb + (size_t)nb * ksq * NBT * bt_;
                size_t v32 = __riscv_vsetvl_e32m2(T);
                vint32m2_t c00 = __riscv_vmv_v_x_i32m2(0, v32), c01 = c00, c02 = c00, c03 = c00;
                vint32m2_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;
                QK_SLABS(VMADOT, ap);
                if (q16) {
                    v32 = __riscv_vsetvl_e32m2(T);
                    c00 = __riscv_vsll_vx_i32m2(c00, 8, v32); c01 = __riscv_vsll_vx_i32m2(c01, 8, v32);
                    c02 = __riscv_vsll_vx_i32m2(c02, 8, v32); c03 = __riscv_vsll_vx_i32m2(c03, 8, v32);
                    c10 = __riscv_vsll_vx_i32m2(c10, 8, v32); c11 = __riscv_vsll_vx_i32m2(c11, 8, v32);
                    c12 = __riscv_vsll_vx_i32m2(c12, 8, v32); c13 = __riscv_vsll_vx_i32m2(c13, 8, v32);
                    QK_SLABS(VMADOTUS, aplo);
                }
                v32 = __riscv_vsetvl_e32m2(T);
                int32_t *s0 = sacc + (size_t)nb * NBT * T, *s1 = sacc + ((size_t)NKT + nb * NBT) * T;
                __riscv_vse32_v_i32m2(s0 + 0 * T, c00, v32); __riscv_vse32_v_i32m2(s0 + 1 * T, c01, v32);
                __riscv_vse32_v_i32m2(s0 + 2 * T, c02, v32); __riscv_vse32_v_i32m2(s0 + 3 * T, c03, v32);
                __riscv_vse32_v_i32m2(s1 + 0 * T, c10, v32); __riscv_vse32_v_i32m2(s1 + 1 * T, c11, v32);
                __riscv_vse32_v_i32m2(s1 + 2 * T, c12, v32); __riscv_vse32_v_i32m2(s1 + 3 * T, c13, v32);
            }
        } else
        for (int nb = 0; nb < a->Npad / (NBT * TN); nb++) {
            IME_BLK(VMADOT, ap, kb + (size_t)nb * ksq * NBT * bt_, ksq, cb);
            if (q16) {                                         /* acc = 256 acc_hi + acc_lo, exact in int32 */
                int32_t *cl = cb + MBT * NBT * T;
                IME_BLK(VMADOTUS, aplo, kb + (size_t)nb * ksq * NBT * bt_, ksq, cl);
                for (int e = 0; e < MBT * NBT * T;) {
                    size_t vl = __riscv_vsetvl_e32m4(MBT * NBT * T - e);
                    __riscv_vse32_v_i32m4(cb + e, __riscv_vadd_vv_i32m4(__riscv_vsll_vx_i32m4(__riscv_vle32_v_i32m4(cb + e, vl), 8, vl), __riscv_vle32_v_i32m4(cl + e, vl), vl), vl);
                    e += (int)vl;
                }
            }
            for (int i = 0; i < MBT; i++) memcpy(sacc + ((size_t)i * NKT + nb * NBT) * T, cb + (size_t)i * NBT * T, sizeof(int32_t) * NBT * T);
        }
        }
        if (pfdbg & 1) { const int8_t *v_ = a->v8 + (size_t)bt * a->DVp * a->Npad; for (size_t o_ = 0; o_ < (size_t)a->DVp * a->Npad; o_ += 64) __asm__ volatile("prefetch.r 0(%0)" ::"r"(v_ + o_)); }
        PH(1);
        for (int s = 0; s < np; s++) { SLOT(s)
        /* 3. per m-tile: t = acc sq sk c log2e + mask; base-2 softmax; P quantised in the tile layout */
        const float *skp = a->skp + (size_t)bt * NKT * T;
        const float *mpb = a->mt < 0 ? NULL : a->mp + (size_t)((a->mask_shared ? 0 : bt) * a->nrb + rb) * MBT * NKT * T;
        const float pq = p16 ? 65535.0f : 255.0f;
        if (smf) {
            /* --attn-smf (A100 auto): smf_tile per m-tile, then the P V row-scale pattern */
            /* --attn-smf 2 (A100 auto): m2 reduction tails, and the dynamic rounding mode when frm is RNE on entry
             * (read once per unit call; the static-RNE converts cost two frm writes each, ~25-40 cycles of vector
             * pipeline drain per pair, board p2b: 0.6 of 3.4 cycles per element) */
            const int dyn = (k3_frm_bits() & 2) || (t2 && frm_rne), mk = mpb != NULL;
            for (int i = 0; i < MBT; i++) {
                float *sqp = pat;
                if (t2) {                  /* constant geometry (T, TN are thread-locals: two divisions per lane) */
                    const float *sqi = sq + i * S_TN;
                    for (int e = 0; e < 2 * S_T; e += S_TN) {
                        const float x = sqi[(e & (S_T - 1)) >> 3];
                        for (int c = 0; c < S_TN; c++) sqp[e + c] = x;
                    }
                } else
                for (int e = 0; e < 2 * T; e++) sqp[e] = sq[i * TM + (e % T) / TN];
                const float *mpi = mpb ? mpb + (size_t)i * NKT * T : a->mp;
                float *st = (float *)(sacc + (size_t)i * NKT * T);
                if (t2) smf_tile(st, skp, mpi, mk, a->N, NKT, sqp, pq, p16, ap2 + (size_t)i * 128, ap2lo + (size_t)i * 128, ppat + i * T, dyn, 1);
                else if (dyn) smf_tile(st, skp, mpi, mk, a->N, NKT, sqp, pq, p16, ap2 + (size_t)i * 128, ap2lo + (size_t)i * 128, ppat + i * T, 1, 0);
                else smf_tile(st, skp, mpi, mk, a->N, NKT, sqp, pq, p16, ap2 + (size_t)i * 128, ap2lo + (size_t)i * 128, ppat + i * T, 0, 0);
            }
            memcpy(pat, ppat, sizeof(float) * 2 * T);
        } else
        for (int i = 0; i < MBT; i++) {
            float *sqp = pat, *rmp = pat + 2 * T, *red = pat + 4 * T;
            /* lane e of a 2-tile chunk belongs to row (e % T) / TN; --smvec: the per-row fills, maxima and sums
             * as strided vector ops over the TM rows (column j = lanes h T + c, c < TN, stride TN), in the scalar
             * loops' exact order (sums: lanes added column by column, h then c; vfrdiv = 1 / x): the A100 spent ~30 %
             * of its softmax in the scalar loops (board kernopt4 t3) */
            const int smv = k3_smvec == 1 || (k3_smvec < 0 && TM == 8), smv2 = k3_smvec2 > 0 || (k3_smvec2 < 0 && TM == 8);
            if (smv) {
                const size_t vr = __riscv_vsetvl_e32m1(TM);
                const vfloat32m1_t vq = __riscv_vle32_v_f32m1(sq + i * TM, vr);
                for (int j = 0; j < 2 * TN; j++) __riscv_vsse32_v_f32m1(sqp + (j / TN) * T + j % TN, TN * 4, vq, vr);
            } else if (x100t)                 /* --attn-xc (X100): T 16, TN 4 as constants (TN, T thread-locals: a division per lane) */
            for (int e = 0; e < 32; e++) sqp[e] = sq[i * 4 + ((e & 15) >> 2)];
            else
            for (int e = 0; e < 2 * T; e++) sqp[e] = sq[i * TM + (e % T) / TN];
            const float *mpi = mpb ? mpb + (size_t)i * NKT * T : a->mp;
            float *st = (float *)(sacc + (size_t)i * NKT * T);
            const size_t vl = __riscv_vsetvl_e32m4(2 * T);
            const vfloat32m4_t vsq = __riscv_vle32_v_f32m4(sqp, vl);
            vfloat32m4_t vmx0 = __riscv_vfmv_v_f_f32m4(-INFINITY, vl), vmx1 = vmx0;
            for (int e = 0; e < NKT * T; e += 4 * T) {     /* NKT is a multiple of 4: two chunks per step */
                vfloat32m4_t t0 = __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4((const int32_t *)st + e, vl), vl);
                vfloat32m4_t t1 = __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4((const int32_t *)st + e + 2 * T, vl), vl);
                t0 = __riscv_vfmul_vv_f32m4(t0, __riscv_vfmul_vv_f32m4(vsq, __riscv_vle32_v_f32m4(skp + e, vl), vl), vl);
                t1 = __riscv_vfmul_vv_f32m4(t1, __riscv_vfmul_vv_f32m4(vsq, __riscv_vle32_v_f32m4(skp + e + 2 * T, vl), vl), vl);
                if (mpb || e + 4 * T > a->N / TN * T) {      /* no mask: only the padded key tiles */
                    t0 = __riscv_vfadd_vv_f32m4(t0, __riscv_vle32_v_f32m4(mpi + e, vl), vl);
                    t1 = __riscv_vfadd_vv_f32m4(t1, __riscv_vle32_v_f32m4(mpi + e + 2 * T, vl), vl);
                }
                __riscv_vse32_v_f32m4(st + e, t0, vl);
                __riscv_vse32_v_f32m4(st + e + 2 * T, t1, vl);
                vmx0 = __riscv_vfmax_vv_f32m4(vmx0, t0, vl);
                vmx1 = __riscv_vfmax_vv_f32m4(vmx1, t1, vl);
            }
            __riscv_vse32_v_f32m4(red, __riscv_vfmax_vv_f32m4(vmx0, vmx1, vl), vl);
            if (smv2) {                                 /* register slides, no strided ops (A100) */
                const size_t vl2 = __riscv_vsetvl_e32m4(2 * T);
                vfloat32m4_t v = __riscv_vle32_v_f32m4(red, vl2);
                vfloat32m4_t w = __riscv_vfmax_vv_f32m4(v, __riscv_vslidedown_vx_f32m4(v, T, vl2), vl2);   /* h folded */
                for (int sh = TN / 2; sh >= 1; sh /= 2) w = __riscv_vfmax_vv_f32m4(w, __riscv_vslidedown_vx_f32m4(w, sh, vl2), vl2);
                w = __riscv_vfmax_vf_f32m4(w, -126.0f, vl2);          /* lane r TN: row r's clamped max */
                const vuint32m4_t id = __riscv_vand_vx_u32m4(__riscv_vid_v_u32m4(vl2), TN - 1, vl2);
                for (int sh = 1; sh < TN; sh *= 2)                    /* spread lane r TN over its TN lanes */
                    w = __riscv_vmerge_vvm_f32m4(w, __riscv_vslideup_vx_f32m4(w, w, sh, vl2), __riscv_vmsgeu_vx_u32m4_b8(id, sh, vl2), vl2);
                w = __riscv_vslideup_vx_f32m4(w, w, T, vl2);          /* second key tile: the same rows */
                __riscv_vse32_v_f32m4(rmp, w, vl2);
            } else
            if (smv) {                                  /* max is exact and order-free; vfmax(NaN, -126) = -126 */
                const size_t vr = __riscv_vsetvl_e32m1(TM);
                vfloat32m1_t m = __riscv_vfmv_v_f_f32m1(-INFINITY, vr);
                for (int j = 0; j < 2 * TN; j++)
                    m = __riscv_vfmax_vv_f32m1(m, __riscv_vlse32_v_f32m1(red + (j / TN) * T + j % TN, TN * 4, vr), vr);
                m = __riscv_vfmax_vf_f32m1(m, -126.0f, vr);
                for (int j = 0; j < 2 * TN; j++) __riscv_vsse32_v_f32m1(rmp + (j / TN) * T + j % TN, TN * 4, m, vr);
            } else if (x100t) {               /* the same loops, constant geometry (TM = TN = 4, T = 16) */
            float rm[4];
            for (int r = 0; r < 4; r++) {
                float m = -INFINITY;
                for (int h = 0; h < 2; h++)
                    for (int cc = 0; cc < 4; cc++) m = red[h * 16 + r * 4 + cc] > m ? red[h * 16 + r * 4 + cc] : m;
                rm[r] = m > -126.0f ? m : -126.0f;
            }
            for (int e = 0; e < 32; e++) rmp[e] = rm[(e & 15) >> 2];
            } else {
            float rm[8];
            for (int r = 0; r < TM; r++) {
                float m = -INFINITY;
                for (int h = 0; h < 2; h++)
                    for (int cc = 0; cc < TN; cc++) m = red[h * T + r * TN + cc] > m ? red[h * T + r * TN + cc] : m;
                rm[r] = m > -126.0f ? m : -126.0f;
            }
            for (int e = 0; e < 2 * T; e++) rmp[e] = rm[(e % T) / TN];
            }
            const vfloat32m4_t vrm = __riscv_vle32_v_f32m4(rmp, vl);
            vfloat32m4_t vs0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), vs1 = vs0;
            uint8_t *pi = p8 + (size_t)i * NKT * T, *pl = p8lo + (size_t)i * NKT * T;
            for (int e = 0; e < NKT * T; e += 4 * T) {
                vfloat32m4_t x0 = vexp2_fast(__riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(st + e, vl), vrm, vl), vl);
                vfloat32m4_t x1 = vexp2_fast(__riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(st + e + 2 * T, vl), vrm, vl), vl);
                vs0 = __riscv_vfadd_vv_f32m4(vs0, x0, vl);
                vs1 = __riscv_vfadd_vv_f32m4(vs1, x1, vl);
                vuint16m2_t h0 = ((k3_frm_bits() & 2) ? __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x0, pq, vl), vl) : __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x0, pq, vl), vl));
                vuint16m2_t h1 = ((k3_frm_bits() & 2) ? __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x1, pq, vl), vl) : __riscv_vfncvt_xu_f_w_u16m2(__riscv_vfmul_vf_f32m4(x1, pq, vl), vl));
                if (xpd) {
                    const vuint32m1_t gi = __riscv_vle32_v_u32m1(xpd_idx, 8);
                    const size_t so = ((size_t)(e / (2 * T)) * MBT + i) * TM * TK, s1 = so + (size_t)MBT * TM * TK;
#define XPD(dst, h, sh) __riscv_vse32_v_u32m1((uint32_t *)(dst), __riscv_vrgather_vv_u32m1(__riscv_vreinterpret_v_u8m1_u32m1(__riscv_vnsrl_wx_u8m1(h, sh, vl)), gi, 8), 8)
                    if (p16) { XPD(ap2 + so, h0, 8); XPD(ap2 + s1, h1, 8); XPD(ap2lo + so, h0, 0); XPD(ap2lo + s1, h1, 0); }
                    else { XPD(ap2 + so, h0, 0); XPD(ap2 + s1, h1, 0); }
#undef XPD
                } else
                if (p16) {
                    __riscv_vse8_v_u8m1(pi + e, __riscv_vnsrl_wx_u8m1(h0, 8, vl), vl);
                    __riscv_vse8_v_u8m1(pi + e + 2 * T, __riscv_vnsrl_wx_u8m1(h1, 8, vl), vl);
                    __riscv_vse8_v_u8m1(pl + e, __riscv_vnsrl_wx_u8m1(h0, 0, vl), vl);
                    __riscv_vse8_v_u8m1(pl + e + 2 * T, __riscv_vnsrl_wx_u8m1(h1, 0, vl), vl);
                } else {
                    __riscv_vse8_v_u8m1(pi + e, __riscv_vnsrl_wx_u8m1(h0, 0, vl), vl);
                    __riscv_vse8_v_u8m1(pi + e + 2 * T, __riscv_vnsrl_wx_u8m1(h1, 0, vl), vl);
                }
            }
            __riscv_vse32_v_f32m4(red, __riscv_vfadd_vv_f32m4(vs0, vs1, vl), vl);
            if (smv2) {                                 /* row sums in the scalar loop's order: column j of every row
                                                           lands on lane r TN by a slide; added j = 0 .. 2 TN - 1 */
                const size_t vl2 = __riscv_vsetvl_e32m4(2 * T);
                vfloat32m4_t v = __riscv_vle32_v_f32m4(red, vl2);
                vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl2);
                for (int j = 0; j < 2 * TN; j++)
                    acc = __riscv_vfadd_vv_f32m4(acc, __riscv_vslidedown_vx_f32m4(v, (j / TN) * T + j % TN, vl2), vl2);
                const vbool8_t pos = __riscv_vmfgt_vf_f32m4_b8(acc, 0.0f, vl2);
                vfloat32m4_t rv = __riscv_vfrdiv_vf_f32m4(__riscv_vfmul_vf_f32m4(acc, pq, vl2), 1.0f, vl2);
                rv = __riscv_vmerge_vvm_f32m4(__riscv_vfmv_v_f_f32m4(0.0f, vl2), rv, pos, vl2);
                __riscv_vse32_v_f32m4(red, rv, vl2);
                for (int r = 0; r < TM; r++) spv[i * TM + r] = red[r * TN];
            } else
            if (smv) {
                const size_t vr = __riscv_vsetvl_e32m1(TM);
                vfloat32m1_t sv = __riscv_vfmv_v_f_f32m1(0.0f, vr);
                for (int j = 0; j < 2 * TN; j++)
                    sv = __riscv_vfadd_vv_f32m1(sv, __riscv_vlse32_v_f32m1(red + (j / TN) * T + j % TN, TN * 4, vr), vr);
                const vbool32_t pos = __riscv_vmfgt_vf_f32m1_b32(sv, 0.0f, vr);
                vfloat32m1_t rv = __riscv_vfrdiv_vf_f32m1(__riscv_vfmul_vf_f32m1(sv, pq, vr), 1.0f, vr);
                rv = __riscv_vmerge_vvm_f32m1(__riscv_vfmv_v_f_f32m1(0.0f, vr), rv, pos, vr);
                __riscv_vse32_v_f32m1(spv + i * TM, rv, vr);
            } else if (x100t)
            for (int r = 0; r < 4; r++) {
                float s = 0.0f;
                for (int h = 0; h < 2; h++)
                    for (int cc = 0; cc < 4; cc++) s += red[h * 16 + r * 4 + cc];
                spv[i * 4 + r] = s > 0.0f ? 1.0f / (pq * s) : 0.0f;
            } else
            for (int r = 0; r < TM; r++) {
                float s = 0.0f;
                for (int h = 0; h < 2; h++)
                    for (int cc = 0; cc < TN; cc++) s += red[h * T + r * TN + cc];
                spv[i * TM + r] = s > 0.0f ? 1.0f / (pq * s) : 0.0f;
            }
        }
        }
        PH(2);
        for (int s = 0; s < np; s++) { SLOT(s)
        /* 4. P tiles -> A layout [ksp][MBT][TM][TK] (a slab = TK / TN = 2 key tiles side by side) */
        if (smf || xpd) ;                                      /* written by the softmax */
        else if (vp) {                                              /* A100: slab = zip8(key tile 2sl, key tile 2sl + 1) */
            for (int h = 0; h <= p16; h++) {
                const uint8_t *src = h ? p8lo : p8;
                int8_t *dst = h ? ap2lo : ap2;
                for (int sl = 0; sl < ksp; sl++)
                    for (int i = 0; i < MBT; i++) {
                        const uint8_t *s0 = src + ((size_t)i * NKT + sl * 2) * T;
                        const size_t v64 = __riscv_vsetvl_e8m1(T);
                        vint8m1_t x = __riscv_vle8_v_i8m1((const int8_t *)s0, v64), y = __riscv_vle8_v_i8m1((const int8_t *)s0 + T, v64);
                        vint8m2_t z;
                        A_E64M1(16);
                        ZIP_SEW(z, x, y);
                        __riscv_vse8_v_i8m1(dst + ((size_t)sl * MBT + i) * TM * TK, __riscv_vget_v_i8m2_i8m1(z, 0), __riscv_vsetvl_e8m1(128));
                    }
            }
        } else if (TN == 4 && TK == 8 && k3_attn_xpp != 0) {
            /* X100: a slab's two key tiles (4 rows x 4 bytes each, 32 contiguous bytes) as 8 e32 segment fields,
             * stored as fields (0 4 1 5 2 6 3 7) at the A layout's slab stride: same bytes as the copies below */
            for (int h = 0; h <= p16; h++) {
                const uint8_t *src = h ? p8lo : p8;
                int8_t *dst = h ? ap2lo : ap2;
                for (int i = 0; i < MBT; i++)
                    for (int sl0 = 0; sl0 < ksp; sl0 += 8) {
                        const size_t vs = __riscv_vsetvl_e32m1(ksp - sl0 < 8 ? ksp - sl0 : 8);
                        const vuint32m1x8_t f = __riscv_vlseg8e32_v_u32m1x8((const uint32_t *)(src + ((size_t)i * NKT + sl0 * 2) * T), vs);
                        vuint32m1x8_t o8 = f;
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 0, __riscv_vget_v_u32m1x8_u32m1(f, 0));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 1, __riscv_vget_v_u32m1x8_u32m1(f, 4));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 2, __riscv_vget_v_u32m1x8_u32m1(f, 1));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 3, __riscv_vget_v_u32m1x8_u32m1(f, 5));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 4, __riscv_vget_v_u32m1x8_u32m1(f, 2));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 5, __riscv_vget_v_u32m1x8_u32m1(f, 6));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 6, __riscv_vget_v_u32m1x8_u32m1(f, 3));
                        o8 = __riscv_vset_v_u32m1_u32m1x8(o8, 7, __riscv_vget_v_u32m1x8_u32m1(f, 7));
                        __riscv_vssseg8e32_v_u32m1x8((uint32_t *)(dst + ((size_t)sl0 * MBT + i) * TM * TK), (ptrdiff_t)MBT * TM * TK, o8, vs);
                    }
            }
        } else
        for (int h = 0; h <= p16; h++) {
            const uint8_t *src = h ? p8lo : p8;
            int8_t *dst = h ? ap2lo : ap2;
            for (int sl = 0; sl < ksp; sl++)
                for (int i = 0; i < MBT; i++)
                    for (int r = 0; r < TM; r++) {
                        int8_t *d = dst + (((size_t)sl * MBT + i) * TM + r) * TK;
                        const uint8_t *s0 = src + ((size_t)i * NKT + sl * 2) * T + r * TN;
                        if (TN == 8) { cp8(d, s0); cp8(d + 8, s0 + T); }
                        else { cp4(d, s0); cp4(d + 4, s0 + T); }
                    }
        }
        }
        PH(3);
        /* 5. O = P V on the IME: y = (256 acc_hi + acc_lo) sp sv */
        const int8_t *vb = a->v8 + (size_t)bt * a->DVp * a->Npad;
        if (x26 && !(phdbg & 1)) {         /* --attn-x26: every dv tile's accumulators first, plane h at cb + 2 h NTV T */
            int8_t *A0[4], *A1[4];
            int32_t *C[4];
            for (int s = 0; s < np; s++) { A0[s] = S4 + s * z4; A1[s] = A0[s] + (size_t)RB * a->Npad; C[s] = (int32_t *)((char *)S7 + s * z7); }
            xa_tiles_n(0, np, A0, A1, vb, (size_t)ksp * NBT * bt_, NTV, ksp, C, 2 * (size_t)NTV * T, (long)NTV * T * 4);
        }
        for (int s = 0; s < np; s++) { SLOT(s)
        const float *svp = a->svp + (size_t)bt * (a->DVp / TN) * T;
        if (!smf && x100t) for (int e = 0; e < 32; e++) pat[e] = spv[(e >> 4) * 4 + ((e & 15) >> 2)];
        else if (!smf) for (int e = 0; e < 2 * T; e++) pat[e] = spv[(e / T) * TM + (e % T) / TN];
        const int64_t Oi = obase(a, bt) + (int64_t)m0 * a->osm;
        float *yb = pat + 4 * T;
        k3_epi16 eo;
        const int pvst = k3_attn_pvst != 0 && a->DV % (NBT * TN) == 0;
        if (pvst) {                            /* the unit's O rows as a GEMM output: row stride osm, columns dv */
            memset(&eo, 0, sizeof eo);
            eo.out[0] = (char *)o + (Oi << (ho ? 1 : 2));
            eo.is16[0] = ho;
            eo.M = nrow; eo.N = a->DV; eo.N0 = (int)a->osm; eo.tm = TM; eo.tn = TN; eo.nbt = NBT;
        }
        const size_t cis = x26 ? (size_t)NTV * T : (size_t)NBT * T, clo = x26 ? 2 * (size_t)NTV * T : (size_t)MBT * NBT * T;
        for (int dvb = 0; dvb < a->ndvb; dvb++) {
            const int8_t *bb = vb + (size_t)dvb * ksp * NBT * bt_;
            const int32_t *cbd = x26 ? cb + (size_t)dvb * NBT * T : cb;
            if ((pfdbg & 4) && dvb + 1 < a->ndvb) for (size_t o_ = 0; o_ < (size_t)ksp * NBT * bt_; o_ += 64) __asm__ volatile("prefetch.r 0(%0)" ::"r"(bb + (size_t)ksp * NBT * bt_ + o_));
            if (!(phdbg & 1) && !x26) {
            IME_BLK(VMADOTUS, ap2, bb, ksp, cb);
            if (p16) IME_BLK(VMADOTUS, ap2lo, bb, ksp, cb + MBT * NBT * T);
            }
            if (phdbg & 2) continue;
            const size_t vl32 = __riscv_vsetvl_e32m2(T);
            if (pvst) {                        /* same y per element into 8 distinct tile slots, one block store */
                float *yt = ybt;
                const int ni = nrow > TM ? 2 : 1;
                for (int i = 0; i < ni; i++) {
                    const vfloat32m2_t vsp = __riscv_vle32_v_f32m2(pat + i * T, vl32);
                    for (int j = 0; j < NBT; j++) {
                        const int dv0 = (dvb * NBT + j) * TN;
                        const int32_t *ch = cbd + i * cis + (size_t)j * T;
                        vfloat32m2_t y = __riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(ch, vl32), vl32);
                        if (p16) y = __riscv_vfmacc_vf_f32m2(__riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(ch + clo, vl32), vl32), 256.0f, y, vl32);
                        y = __riscv_vfmul_vv_f32m2(y, __riscv_vfmul_vv_f32m2(vsp, __riscv_vle32_v_f32m2(svp + (size_t)(dv0 / TN) * T, vl32), vl32), vl32);
                        __riscv_vse32_v_f32m2(yt + (size_t)(i * NBT + j) * T, y, vl32);
                    }
                }
                k3_f16_block_store(&eo, yt, ni, 0, dvb * NBT);
                continue;
            }
            for (int i = 0; i < MBT; i++) {
                const int rows = nrow - i * TM < TM ? nrow - i * TM : TM;
                if (rows <= 0) break;
                const vfloat32m2_t vsp = __riscv_vle32_v_f32m2(pat + i * T, vl32);
                for (int j = 0; j < NBT; j++) {
                    const int dv0 = (dvb * NBT + j) * TN;
                    if (dv0 >= a->DV) break;
                    const int32_t *ch = cbd + i * cis + (size_t)j * T;
                    vfloat32m2_t y = __riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(ch, vl32), vl32);
                    if (p16) y = __riscv_vfmacc_vf_f32m2(__riscv_vfcvt_f_x_v_f32m2(__riscv_vle32_v_i32m2(ch + clo, vl32), vl32), 256.0f, y, vl32);
                    y = __riscv_vfmul_vv_f32m2(y, __riscv_vfmul_vv_f32m2(vsp, __riscv_vle32_v_f32m2(svp + (size_t)(dv0 / TN) * T, vl32), vl32), vl32);
                    const int64_t oe = Oi + (int64_t)(i * TM) * a->osm + dv0;
                    const int cols = a->DV - dv0 < TN ? a->DV - dv0 : TN;
                    if (ho) {                          /* the conversion pass's narrowing (dynamic frm), rows of TN halves */
                        _Float16 *y16 = (_Float16 *)yb;
                        __riscv_vse16_v_f16m1(y16, __riscv_vfncvt_f_f_w_f16m1(y, vl32), vl32);
                        _Float16 *d = (_Float16 *)o + oe;
                        for (int r = 0; r < rows; r++) memcpy(d + (int64_t)r * a->osm, y16 + r * TN, sizeof(_Float16) * cols);
                    } else {
                        __riscv_vse32_v_f32m2(yb, y, vl32);
                        store_rows((float *)o + oe, a->osm, yb, rows, cols);
                    }
                }
            }
        }
        }
        PH(4);
#undef PH
        u += np;
    }
#undef SLOT
#undef SZ64
}
#endif

/* ======================================================================== run */
static void attn_run32(mbpi_graph *g, mbpi_op *op, int hf);
static void attn_run_hime(mbpi_graph *g, mbpi_op *op);
void k3_attn_run(mbpi_graph *g, mbpi_op *op)
{
    attn_d *a = op->prep.wpack;
#ifndef K3_NO_IME
    if (a->mode == 9) { attn_run_hime(g, op); return; }
#endif
    if (!a->f16) { attn_run32(g, op, 0); return; }
    int hf = 0;                                   /* tensors the int8 kernels read / write as binary16 in place */
    if (k3_attn_h16 && (a->mode >= 3 || (a->mode == 1 && k3_attn_h16 != 2)) && !k3_attn_check) {
        const int ids[5] = {a->qt, a->kt, a->vt, a->mt, a->ot}, bit[5] = {AH_Q, AH_K, AH_V, AH_M, AH_O};
        for (int k = 0; k < 5; k++) if (ids[k] >= 0 && g->t[ids[k]].dtype == DT_F16) hf |= bit[k];
    }
    void *orig[5];
    const uint64_t tc0 = mbpi_now_ns();
    for (int h = 0; h < a->nh; h++) {             /* O too: elements the chain does not write round-trip exactly */
        mbpi_tensor *t = &g->t[a->hid[h]];
        if (hf && (a->hid[h] == a->qt || a->hid[h] == a->kt || a->hid[h] == a->vt || a->hid[h] == a->mt || a->hid[h] == a->ot)) continue;
        orig[h] = t->data;
        k3_f16_convert(t->data, a->hbuf[h], t->nelem, 0);
        t->data = a->hbuf[h];
        t->dtype = DT_F32;
    }
    const uint64_t tc1 = mbpi_now_ns();
    attn_run32(g, op, hf);
    const uint64_t tc2 = mbpi_now_ns();
    if (a->mode == 1) { g_tm1 += tc2 - tc1; g_nm1++; }
    for (int h = 0; h < a->nh; h++) {
        mbpi_tensor *t = &g->t[a->hid[h]];
        if (hf && (a->hid[h] == a->qt || a->hid[h] == a->kt || a->hid[h] == a->vt || a->hid[h] == a->mt || a->hid[h] == a->ot)) continue;
        if (a->hid[h] == a->ot) k3_f16_convert(t->data, orig[h], t->nelem, 1);
        t->data = orig[h];
        t->dtype = DT_F16;
    }
    g_tcvt += (tc1 - tc0) + (mbpi_now_ns() - tc2);
}
static void attn_run32(mbpi_graph *g, mbpi_op *op, int hf)
{
    tiles();
    attn_d *a = op->prep.wpack;
    actx c = {g, a, hf};
    const int nw = mbpi_pool_size();
    const int64_t nu = (int64_t)a->NB * a->nrb;
    if (g_dbg < 0) { const char *e = getenv("K3_ATTN_DBG"); g_dbg = e ? atoi(e) : 0; }
    uint64_t t0 = mbpi_now_ns(), t1, t2;
    g_ncall++;
#define PAR(n, fn) do { if (nw == 1 || (n) < 2) fn(&c, 0, (n), 0); else mbpi_parallel((n), 1, fn, &c); } while (0)
#ifndef K3_NO_IME
    if (a->mode >= 3) {
        PAR(a->NB, i8_prepA);
        g_tprepa += mbpi_now_ns() - t0;
        PAR((int64_t)a->NB * (a->Npad / (NBT * TN)), i8_prepB);
        t1 = mbpi_now_ns();
        if (a->mt >= 0) PAR(a->nmask, i8_mask);
        t2 = mbpi_now_ns();
        {   /* the X100 x26 path (modes 3 / 6) in the multi-unit i8_unit, every other path in r8's i8_unit_a */
            const int x26 = k3_attn_x26 != 0 && TM == 4 && TN == 4 && TK == 8 && __riscv_vlenb() == 32 && (a->mode == 3 || a->mode == 6);
            if (x26) PAR(nu, i8_unit); else PAR(nu, i8_unit_a);
        }
        g_tprep += t1 - t0; g_tmask += t2 - t1; g_tunit += mbpi_now_ns() - t2;
        return;
    }
#endif
    c.rb = 32;                                    /* rows per unit; per-row results do not depend on it */
    if (k3_attn_m1rb > 0) c.rb = k3_attn_m1rb;
    else if ((int64_t)a->NB * ((a->M + 31) / 32) < 4 * nw) c.rb = 8;
    const int64_t nu1 = (int64_t)a->NB * ((a->M + c.rb - 1) / c.rb);
    PAR(a->NB, f32_tr);
    t1 = mbpi_now_ns();
    if (g_dbg & 8) printf("ATTN_M1 NB=%d M=%d N=%d D=%d DV=%d rb=%d units=%ld hq=%d hk=%d hv=%d hm=%d ho=%d msn=%ld tr_us=%.1f\n", (int)a->NB, a->M, a->N, a->D, a->DV, c.rb, (long)nu1,
                          !!(hf & AH_Q), !!(hf & AH_K), !!(hf & AH_V), !!(hf & AH_M), !!(hf & AH_O), (long)a->msn, (t1 - t0) / 1e3);
    g_tm1p += t1 - t0;
    PAR(nu1, f32_unit);
    g_tprep += t1 - t0; g_tunit += mbpi_now_ns() - t1;
#undef PAR
}


#ifndef K3_NO_IME
/* ======================================================================== mode 9 (k3_a100ime): IME binary16 attention
 * Per call: K and V of every batch packed into the IME B layouts (K rows = keys, d contiguous; V transposed by the
 * 2-byte vpack network). Per unit (batch, 32 query rows): S = Q K^T on the IME into fp32 (never rounded to binary16,
 * unlike the unfused chain), t = S scale (+ mask), softmax in fp32 (max, exp, sum as mode 1), P rounded once to
 * binary16 (with the subnormal prescale of kern_hime.c's A pack), O = P V on the IME, one rounding to binary16. */
static void hm_prep(void *vc, int64_t b0, int64_t b1, int wid)
{
    (void)wid;
    actx *c = vc;
    attn_d *a = c->a;
    mbpi_graph *g = c->g;
    const _Float16 *k = mbpi_ptr(g, a->kt), *v = mbpi_ptr(g, a->vt);
    for (int64_t b = b0; b < b1; b++) {
        k3_hime_w *kd = (k3_hime_w *)((char *)a->hk + (size_t)b * k3_hime_wsize());
        k3_hime_w *vd = (k3_hime_w *)((char *)a->hv + (size_t)b * k3_hime_wsize());
        k3_hime_pack_into(kd, a->kp + (size_t)b * a->kwb, k + kbase(a, (int)b), a->ksn, 1, a->N, a->D);
        k3_hime_pack_bn_into(vd, a->vp + (size_t)b * a->vwb, v + vbase(a, (int)b), a->vsn, a->DV, a->N);
    }
}
static void hm_unit(void *vc, int64_t u0, int64_t u1, int wid)
{
    actx *c = vc;
    attn_d *a = c->a;
    mbpi_graph *g = c->g;
    const int N = a->N, Np = (N + 15) / 16 * 16, RB = a->RB, s16 = k3_attn9_s16;
    const _Float16 *q = mbpi_ptr(g, a->qt);
    _Float16 *o = mbpi_ptr(g, a->ot);
    const void *mk = a->mt >= 0 ? mbpi_ptr(g, a->mt) : NULL;
    const int hm = a->mt >= 0 && g->t[a->mt].dtype == DT_F16;
    float *S = scratch(0, sizeof(float) * (size_t)RB * Np + 256);
    _Float16 *S16 = (_Float16 *)S;
    _Float16 *P = scratch(1, sizeof(_Float16) * (size_t)RB * Np + 256);
    float *mrow = scratch(3, sizeof(float) * ((size_t)N + 64));
    float *t = scratch(4, sizeof(float) * ((size_t)N + 64));
    long fr;
    __asm__ volatile("frrm %0" : "=r"(fr));
    const int dyn = fr == 0;
    for (int64_t u = u0; u < u1; u++) {
        uint64_t p0 = mbpi_now_ns(), p1;
        const int bt = (int)(u / a->nrb), i0 = (int)(u % a->nrb) * RB, i1 = i0 + RB < a->M ? i0 + RB : a->M, nr = i1 - i0;
        const k3_hime_w *kd = (const k3_hime_w *)((const char *)a->hk + (size_t)bt * k3_hime_wsize());
        const k3_hime_w *vd = (const k3_hime_w *)((const char *)a->hv + (size_t)bt * k3_hime_wsize());
        if (s16) k3_hime_gemm_st(kd, q + qbase(a, bt) + (int64_t)i0 * a->qsm, a->qsm, nr, S16, Np, 1, 0);
        else k3_hime_gemm_st(kd, q + qbase(a, bt) + (int64_t)i0 * a->qsm, a->qsm, nr, S, Np, 0, 0);
        p1 = mbpi_now_ns(); g_ph[wid & 15][1] += p1 - p0; p0 = p1;
        for (int r = 0; r < nr; r++) {
            const float *mr = NULL;
            int msn = (int)a->msn;
            if (mk) {
                const int64_t mo = a->mrow[(int64_t)bt * a->M + i0 + r];
                if (hm) {
                    const _Float16 *m16 = (const _Float16 *)mk + mo;
                    if (a->msn) for (int k = 0; k < N; k++) mrow[k] = (float)m16[k * a->msn];
                    else mrow[0] = (float)m16[0];
                    mr = mrow;
                    msn = a->msn ? 1 : 0;
                } else mr = (const float *)mk + mo;
            }
            const size_t vlm = __riscv_vsetvlmax_e32m4();
            vfloat32m4_t vm = __riscv_vfmv_v_f_f32m4(-INFINITY, vlm);
            for (int k = 0; k < N;) {
                const size_t vl = __riscv_vsetvl_e32m4(N - k);
                vfloat32m4_t x = s16 ? __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(S16 + (size_t)r * Np + k, vl), vl)
                                     : __riscv_vle32_v_f32m4(S + (size_t)r * Np + k, vl);
                x = __riscv_vfmul_vf_f32m4(x, a->scale, vl);
                if (mr) x = __riscv_vfadd_vv_f32m4(x, msn ? __riscv_vle32_v_f32m4(mr + k, vl) : __riscv_vfmv_v_f_f32m4(mr[0], vl), vl);
                __riscv_vse32_v_f32m4(t + k, x, vl);
                vm = __riscv_vfmax_vv_f32m4_tu(vm, vm, x, vl);
                k += (int)vl;
            }
            const float mx = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(vm, __riscv_vfmv_s_f_f32m1(-INFINITY, 1), vlm));
            vfloat32m4_t vs = __riscv_vfmv_v_f_f32m4(0.0f, vlm);
            for (int k = 0; k < N;) {
                const size_t vl = __riscv_vsetvl_e32m4(N - k);
                vfloat32m4_t e = dyn ? vexp_dyn(__riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(t + k, vl), mx, vl), vl)
                                     : vexp_acc(__riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(t + k, vl), mx, vl), vl);
                __riscv_vse32_v_f32m4(t + k, e, vl);
                vs = __riscv_vfadd_vv_f32m4_tu(vs, vs, e, vl);
                k += (int)vl;
            }
            const float inv = 1.0f / __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vs, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
            _Float16 *pr = P + (size_t)r * Np;
            for (int k = 0; k < N;) {
                const size_t vl = __riscv_vsetvl_e32m4(N - k);
                __riscv_vse16_v_f16m2(pr + k, __riscv_vfncvt_f_f_w_f16m2(__riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(t + k, vl), inv, vl), vl), vl);
                k += (int)vl;
            }
        }
        p1 = mbpi_now_ns(); g_ph[wid & 15][2] += p1 - p0; p0 = p1;
        k3_hime_gemm_st(vd, P, Np, nr, o + obase(a, bt) + (int64_t)i0 * a->osm, a->osm, 1, 0);
        p1 = mbpi_now_ns(); g_ph[wid & 15][4] += p1 - p0;
    }
}
static void attn_run_hime(mbpi_graph *g, mbpi_op *op)
{
    attn_d *a = op->prep.wpack;
    actx c = {g, a, 0, 32};
    const int nw = mbpi_pool_size();
    uint64_t t0 = mbpi_now_ns();
    g_ncall++;
    if (nw == 1 || a->NB < 2) hm_prep(&c, 0, a->NB, 0); else mbpi_parallel(a->NB, 1, hm_prep, &c);
    const uint64_t t1 = mbpi_now_ns();
    const int64_t nu = (int64_t)a->NB * a->nrb;
    if (nw == 1 || nu < 2) hm_unit(&c, 0, nu, 0); else mbpi_parallel(nu, 1, hm_unit, &c);
    g_tprep += t1 - t0; g_tunit += mbpi_now_ns() - t1;
}
#endif
/* ======================================================================== --attn-check */
static double g_worst_rel = 0.0, g_worst_l2 = 0.0;
static long g_nverify = 0;
void k3_attn_verify(mbpi_graph *g, mbpi_op *op)
{
    attn_d *a = op->prep.wpack;
    mbpi_tensor *ot = &g->t[a->ot];
    const int h16 = ot->dtype == DT_F16;
    const size_t nb = (size_t)ot->nelem * mbpi_esz(ot->dtype);
    void *fused_raw = malloc(nb);
    memcpy(fused_raw, ot->data, nb);
    for (int e = 0; e < a->nops; e++) {          /* the unfused chain, original kernels */
        mbpi_op *c = &g->ops[a->ops[e]];
        if (a->oimpl[e] == 5) k3_f16_run(g, c);
        else if (a->oimpl[e]) k3_opt_run(g, c);
        else mbpi_ref_run(g, c);
    }
    float *fused = fused_raw, *o = ot->data;
    if (h16) {                                     /* compare in fp32 (exact widening) */
        fused = malloc(sizeof(float) * (size_t)ot->nelem);
        o = malloc(sizeof(float) * (size_t)ot->nelem);
        k3_f16_convert(fused_raw, fused, ot->nelem, 0);
        k3_f16_convert(ot->data, o, ot->nelem, 0);
    }
    /* compare only the elements the chain writes: rows of O (B0 x B1 x M rows of DV) */
    double mx = 0, me = 0, se = 0, sr = 0;
    for (int bt = 0; bt < a->B0 * a->B1; bt++)
        for (int m = 0; m < a->M; m++) {
            const int64_t base = obase(a, bt) + (int64_t)m * a->osm;
            for (int j = 0; j < a->DV; j++) {
                const double r = o[base + j], f = fused[base + j], d = fabs(r - f);
                mx = fabs(r) > mx ? fabs(r) : mx;
                me = d > me ? d : me;
                se += d * d;
                sr += r * r;
            }
        }
    const double rel = mx > 0 ? me / mx : me, l2 = sr > 0 ? sqrt(se / sr) : sqrt(se);
    if (rel > g_worst_rel) g_worst_rel = rel;
    if (l2 > g_worst_l2) g_worst_l2 = l2;
    g_nverify++;
    memcpy(ot->data, fused_raw, nb);               /* downstream sees the fused result */
    if (h16) { free(fused); free(o); }
    free(fused_raw);
}

void k3_attn_summary(void)
{
    if (g_ncall)
        printf("ATTN_TIME calls=%ld prep_ms=%.3f (A %.3f) mask_ms=%.3f units_ms=%.3f f16views_ms=%.3f mode1 calls=%ld ms=%.3f (prep %.3f) (totals) dbg=%d\n", g_ncall, g_tprep / 1e6, g_tprepa / 1e6,
               g_tmask / 1e6, g_tunit / 1e6, g_tcvt / 1e6, (long)g_nm1, g_tm1 / 1e6, g_tm1p / 1e6, g_dbg);
    if (g_ncall) {
        double t[5] = {0};
        for (int w = 0; w < 16; w++) for (int k = 0; k < 5; k++) t[k] += g_ph[w][k] / 1e6;
        printf("ATTN_PHASES (cpu-ms summed over workers) q=%.2f qk=%.2f softmax=%.2f ppack=%.2f pv=%.2f\n", t[0], t[1], t[2], t[3], t[4]);
        double t1[5] = {0};
        for (int w = 0; w < 16; w++) for (int k = 0; k < 5; k++) t1[k] += g_ph1[w][k] / 1e6;
        if (t1[1] > 0) printf("ATTN_M1PH (cpu-ms summed over workers) widenq=%.2f qk=%.2f softmax=%.2f pv_o=%.2f\n", t1[0], t1[1], t1[2], t1[4]);
    }
    if (g_nverify)
        printf("ATTN_CHECK groups_run=%ld worst_maxabs_over_maxref=%.3e worst_rel_l2=%.3e\n", g_nverify, g_worst_rel,
               g_worst_l2);
}
