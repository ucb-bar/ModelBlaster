/* plan interpreter: executes a ModelBlaster IR packed by interp/pack_ir.py.
 * One plan = one graph (e.g. SmolVLA vision / prefix / one flow step). */
#ifndef MB_INTERP_H
#define MB_INTERP_H
#include <stddef.h>
#include <stdint.h>

#define K3_NIN 8
#define K3_NOUT 4
#define K3_NW 6
#define K3_NIP 40
#define K3_NFP 4
#define K3_OPW (3 + K3_NIN + K3_NOUT + K3_NW + K3_NIP + K3_NFP)

enum { DT_F32 = 0, DT_I8 = 1, DT_I32 = 2, DT_F16 = 3 };
enum { TK_BUF = 0, TK_CONST = 1, TK_ALIAS = 2 };

enum {
    K_VIEW, K_STRIDED_COPY, K_CATN, K_EWISE1, K_EWISE2, K_MUL_SCALAR, K_ADD, K_SOFTMAX, K_LAYER_NORM,
    K_RMS_NORM, K_ROPE_HALF, K_SILU_MUL, K_GELU_EXACT, K_LINEAR, K_BMM_STRIDED, K_CONV2D, K_INDEX_SELECT,
    K_QUANTIZE_ROWS_S8, K_LINEAR_DQ_S8, K_LINEAR3_DQ_S8, K_LINEAR_DQ_ADD_S8, K_GELU, K_EWISE_SCALAR,
    K_SILU, K_RELU, K_MATMUL, K_LAYER_NORM_NOAFFINE, K_ATTENTION, K_SOFTMAX_DIM, K_MEAN_DIM, K_SUM_DIM,
    K_SOFTPLUS, K_TANH, K_MUL, K_SDPA, K_CONV_T2D, K_SIGMOID, K_IM2COL,
    K_CAST, K_MAXPOOL2D, K_UPSAMPLE_NEAREST, K_GATHER, K_CONV2D_GROUPED, K_CUMSUM, K_STRIDED_SCATTER, K_REDUCE,
    /* consolidated (MERGE_LOG K3-KINDS): the K1 / VENTUNO line's order. The k3 line had no vq-lang-gd kinds, so its s8
     * plans (s8_pack.py) carry conv_s8 .. dq_s8 ids 4 lower: re-pack them with this tree's s8_pack.py. */
    K_TOPK, K_ROW_GATHER, K_MSDA, K_WATTN,     /* vq-lang-gd */
    K_CONV_S8, K_MAP_S8, K_CAT_S8, K_ADD_S8, K_MAXPOOL_S8, K_UPS_S8, K_QIN_S8, K_DQ_S8,   /* (k3_m5) static per-tensor int8 path (s8_pack.py, kern_s8.c) */
    /* merge note (ventuno-scenarios): the k3_m5 kinds follow the vq-lang-gd kinds; s8_pack.py appends to pack_ir.KINDS,
     * so both orders agree. Plans packed by idle-opt-k3-hgemm before this merge carry s8 kind ids 4 lower: re-pack. */
    K_Q8,                                         /* (k1-vipl) static W8A8 ViPlanner kinds (kern_q8.c); plan kind 100 */
    K_NKINDS
};

extern const char *mbpi_kind_names[K_NKINDS];

typedef struct {
    int dtype, kind;
    int64_t nelem, a, b;
    void *data;
} mbpi_tensor;

struct mbpi_op;
typedef struct mbpi_prep {          /* per-op state built at load time by the optimised backends */
    void *wpack;                  /* packed weights */
    double *wsd;                  /* w_scale as double, padded */
    float *biasp;                 /* bias, padded (zeros when absent) */
    int npad, kpad;
} mbpi_prep;

typedef struct mbpi_op {
    int kind, nin, nout;
    int in[K3_NIN], out[K3_NOUT];
    int64_t w[K3_NW];
    int64_t ip[K3_NIP];
    double fp[K3_NFP];
    const void *wp[K3_NW];        /* resolved weight pointers (NULL when absent) */
    mbpi_prep prep;
    int cl;                       /* pool (cluster) that prepares and runs the op: 0 main, 1 --cpus2 */
    int impl;                     /* 0 = reference, 1 = optimised, 2 = fused into an earlier op (skipped),
                                     3 = fused attention head op (kern_attn.c), 4 = row op + quantize (kern_opt.c),
                                     5 = optimised fp16 (kern_f16.c) */
    int f16;                      /* fp16 storage op: some float tensor or weight of it is DT_F16 */
    float *wf32[K3_NW];           /* reference kernels: fp16 weights widened once (exact) */
    int lay, lay_tm, lay_tk;      /* layout plan (k3_layout_plan): 1 = this quantize writes out[0] in the packed IME
                                     A layout of tile lay_tm x lay_tk, 2 = this int8 GEMM reads in[0] so packed */
    int i2px;                     /* fused im2col + quantize: 0 unchecked, 1 per-pixel path usable, -1 not */
    int i2fuse;                   /* im2col (impl 4): its quantised rows were left to the next GEMM (this run) */
    int relu_to;                  /* > 0: this fp16 GEMM / add also applies the next op's relu and writes its output
                                     (that relu, index relu_to, has relu_to = -1 and is skipped) */
    void *dconv;                  /* --dconv (opt-in numerics): this int8 GEMM runs as a direct conv (kern_opt.c dconv_d), its
                                     im2col (+ quantize) skipped */
    int nfused;                   /* kern_neon.c: computed inside a later op (the int8 GEMM's pack phase); impl 2 */
    void *dc;                     /* (k3_dconv) --dc 8 / 16 (opt-in numerics): this int8 GEMM runs as a direct conv (kern_dconv.c),
                                     its im2col + quantize skipped */
    void *s8;                     /* (k3_m5) kern_s8.c descriptor of a static int8 conv */
    void *ko;                     /* (k1-vipl) --ko: this int8 GEMM runs K-outer with its im2col + quantize produced per K chunk
                                     (kern_opt.c ko_d; byte-identical), the im2col and quantize ops skipped */
    int dcskip;                   /* (k3_m5) impl 2 set by the direct-conv plan (kern_dconv.c): the op's work is done by a
                                     direct conv or its producer; a walker cut before / after it is safe */
    int hime;                     /* (k3_a100ime) 1: this fp16 GEMM runs on the A100 IME (kern_hime.c, --hime 1): not
                                     byte-identical to the reference; --check skips it, --hime-check compares within bounds */
    int fuse3;                    /* fp16 x * sigmoid(c x) chain: > 0 on the mul_scalar (index of the final mul), -1 on
                                     the sigmoid and the mul (computed by the mul_scalar) */
} mbpi_op;
/* fp16 ops (f16_ir.py, ModelBlaster's _f16 contract): ip[K3_IP_WN + j] = element count of weight j,
 * bit j of ip[K3_IP_WF16] set when weight j is stored as binary16 */
#define K3_IP_WN 32
#define K3_IP_WF16 39
#define K3_IP_CATSKIP 31   /* (k3_dconv) catn: bit j set = input j written in place by its producer (kern_dconv.c) */

typedef struct {
    int n_tensors, n_ops, n_in, n_out;
    mbpi_tensor *t;
    mbpi_op *ops;
    int *inputs, *outputs;
    uint8_t *wblob, *cblob;
    int64_t wbytes, cbytes;
    uint64_t *prof;               /* per-op ns accumulated under --prof (NULL when off) */
} mbpi_graph;

void k3_q8_ref(mbpi_graph *g, mbpi_op *op);           /* (k1-vipl) kern_q8.c */
int k3_q8_prepare(mbpi_graph *g, mbpi_op *op);
void k3_q8_run(mbpi_graph *g, mbpi_op *op);
static inline size_t mbpi_esz(int dt) { return dt == DT_I8 ? 1 : dt == DT_F16 ? 2 : 4; }
static inline void *mbpi_ptr(mbpi_graph *g, int id) { return g->t[id].data; }

/* thread pool ------------------------------------------------------------- */
typedef void (*mbpi_range_fn)(void *ctx, int64_t u0, int64_t u1, int worker);
int mbpi_pool_start(const int *cpus, int n);      /* worker 0 = calling thread, placed on cpus[0] */
int mbpi_pool_size(void);
void mbpi_parallel(int64_t nunits, int64_t grain, mbpi_range_fn fn, void *ctx);
void mbpi_pool_stop(void);
/* multi-model walker (mb_interp_mm.c): teams of walker threads; mbpi_cur_team is the calling thread's team or NULL */
extern __thread void *mbpi_cur_team;
int mbpi_team_size(void *team);
void mbpi_team_parallel(void *team, int64_t n, int64_t grain, mbpi_range_fn fn, void *ctx);
int mbpi_mm_main(int argc, char **argv);
/* mb_interp.c exports used by mb_interp_mm.c */
void mbpi_load_graph(mbpi_graph *g, const char *plan, const char *wb, const char *cb);
void mbpi_prepare(mbpi_graph *g, const char *tag);
void mbpi_run_ops(mbpi_graph *g, int i0, int i1);
void mbpi_set_wmap(int on);
void mbpi_wblob_release(mbpi_graph *g);
void *mbpi_map_file(const char *path, int64_t *size);
uint64_t mbpi_run_op_timed(mbpi_graph *g, int i);
void mbpi_setup_flags(int argc, char **argv);
void *mbpi_read_file(const char *path, int64_t *size);
const char *mbpi_argval(int argc, char **argv, const char *k, const char *def);
int mbpi_parse_cpus(const char *s, int *cpus);
int mbpi_pool2_start(const int *cpus, int n);     /* second pool on the other cluster, own leader thread */
void mbpi_remote(int pool, void (*fn)(void *), void *arg);

/* backends ---------------------------------------------------------------- */
enum { BK_REF = 0, BK_A100 = 1, BK_X100 = 2, BK_NEON = 3 };   /* BK_NEON: kern_neon.c (aarch64 builds) */
extern int mbpi_backend;              /* which optimised kernels to use */
extern int k3_opt_mask;             /* bit per kind: 1 = use optimised kernel when available */

void mbpi_ref_run(mbpi_graph *g, mbpi_op *op);
void k3_s8_ref(mbpi_graph *g, mbpi_op *op);                  /* (k3_m5) reference kernels of the static int8 kinds */
int k3_s8_prepare(mbpi_graph *g, mbpi_op *op);              /* 1 if kern_s8.c's optimised kernel takes the op */
void k3_s8_run(mbpi_graph *g, mbpi_op *op);
void k3_s8_plan(mbpi_graph *g);                           /* (k3_m5) producer-side plane writes between s8 convs */                 /* reference (scalar C) kernels */
int k3_opt_prepare(mbpi_graph *g, mbpi_op *op);              /* 1 if an optimised kernel takes the op */
void k3_opt_run(mbpi_graph *g, mbpi_op *op);
int k3_op_is_f16(mbpi_graph *g, mbpi_op *op);                /* any float operand or weight in binary16 */
int k3_f16_prepare(mbpi_graph *g, mbpi_op *op);              /* 1 if kern_f16.c takes the fp16 op */
void k3_f16_run(mbpi_graph *g, mbpi_op *op);
int k3_f16_exact_kind(int kind);
#define K3_RLUT_MARK (-7180)   /* (k1-rung-audit) prep.kpad of an fp16 unary op run through a reference-exact table */
float k3_ref_ew1(int opc, float x, float p0, float p1);
float k3_ref_ews(int opc, float x, float c);                         /* fp16 kernels byte-identical to the reference */
void k3_f16_convert(const void *src, void *dst, int64_t n, int dir);   /* dir 0: f16 -> f32, 1: f32 -> f16 (RNE) */
/* int8 GEMM epilogue with binary16 outputs / addend (kern_opt.c gemm_run -> kern_f16.c): the fp32 block of
 * dequantised (+ bias) values is stored with the addend added in fp32 and one rounding to fp16 per element,
 * i.e. the arithmetic of the separate fp32 -> fp16 conversion pass; --f16-epi 0 restores that pass */
extern int k3_f16_epi;
typedef struct {
    void *out[3];
    int is16[3];
    const void *addend;
    int add16;
    int M, N, N0, N1, N2, tm, tn, nbt;
    int relu;                     /* max(y, 0) before the rounding (= relu of the rounded value: rounding is monotonic) */
    int silu;                     /* (k3_dconv) the next op's silu applied to the stored binary16 values, in place, right
                                     after each block store: the separate silu op's arithmetic on the same values */
} k3_epi16;
void k3_f16_block_store(const k3_epi16 *e, const float *yb, int ni, int mt0, int nt0);

/* (k3_a100ime) fp16 GEMMs on the A100 IME (kern_hime.c) */
extern int k3_hime, k3_hime_dbg, k3_hime_tcm, k3_hime_hg;
typedef struct k3_hime_w k3_hime_w;
k3_hime_w *k3_hime_pack(const void *W, int64_t sn, int64_t sk, int N, int K, const void *bias);
void k3_hime_gemm(const k3_hime_w *w, const void *x, int64_t ldx, int M, void *y, int64_t ldy, int out16, int relu);
void k3_hime_gemm_st(const k3_hime_w *w, const void *x, int64_t ldx, int M, void *y, int64_t ldy, int out16, int relu);
void k3_hime_view(k3_hime_w *v, const k3_hime_w *w, int n0, int nn);
size_t k3_hime_wsize(void);
size_t k3_hime_wbytes(int N, int K);
void k3_hime_pack_into(k3_hime_w *w, void *buf, const void *W, int64_t sn, int64_t sk, int N, int K);
void k3_hime_pack_bn_into(k3_hime_w *w, void *buf, const void *B, int64_t sk, int N, int K);
int k3_hime_bmm_ok(const mbpi_op *op);
/* (k3_a100ime) stride-1 conv2d on the IME (kern_hime.c, --hime-conv) */
extern int k3_hime_conv;
struct k3_hime_conv_d *k3_hime_conv_prep(const void *W, const void *bias, int IC, int OC, int KH, int KW);
void k3_hime_conv_run(struct k3_hime_conv_d *cv, const void *x, int IH, int IW, int PH, int PW, int OH, int OW, void *y);
void k3_hime_bmm(mbpi_graph *g, mbpi_op *op);

/* fused attention (kern_attn.c): QK^T [-> * c] [-> + mask] -> softmax -> PV chains and sdpa ops.
 * k3_attn_mode: 0 off (unfused kernels), 1 fused fp32, 3 int8 QK^T (IME, K smoothed) + u8 P x s8 V (IME) */
extern int k3_attn_mode;
extern int k3_rowq_mode;                                 /* --fuse-rowq: row op + quantize_rows_s8 (impl 4) */
int k3_rowq_fuse(mbpi_graph *g);
void k3_rowq_run(mbpi_graph *g, mbpi_op *op);
int k3_attn_fuse(mbpi_graph *g);                           /* marks chains; returns the number fused */
void k3_attn_run(mbpi_graph *g, mbpi_op *op);
void k3_attn_report(mbpi_graph *g, const char *tag);       /* fused groups, for the log */

/* compile-time activation layout (kern_opt.c): int8 activation tensors whose producer is a quantize_rows_s8
 * (plain, row-op fused, im2col fused) and whose readers are all int8 GEMMs of the same pool get the GEMMs'
 * packed A layout [m-block][k-slab][2][TM x TK] (per core kind: A100 8x16, X100 4x8); the producer writes it
 * through a per-thread m-tile staging buffer, the GEMMs skip their runtime pack. Byte-identical. */
extern int k3_layout_mode;
int k3_layout_plan(mbpi_graph *g);
int8_t *k3_lay_row(const mbpi_op *q, int8_t *out, int64_t K, int64_t m);
void k3_lay_done(const mbpi_op *q, int8_t *out, int64_t K, int64_t m, int64_t M);
void k3_lay_put_block(const mbpi_op *q, int8_t *out, int64_t K, const int8_t *rows, int64_t mb, int nrows);
void k3_lay_par_rows(int64_t M, int rows, int64_t work, mbpi_range_fn fn, void *ctx);
void k3_lay_par(const mbpi_op *q, int64_t M, int64_t work, mbpi_range_fn fn, void *ctx);
void k3_lay_unpack(const int8_t *src, int8_t *dst, int64_t M, int64_t K, int tm, int tk);
void k3_lay_pack(const int8_t *src, int8_t *dst, int64_t M, int64_t K, int tm, int tk);
size_t k3_lay_bytes(int64_t M, int64_t K, int tm, int tk);

/* shared fp32 RVV GEMM (kern_opt.c): C[m, n] (+)= sum_k A[m*lda + k] B[k*ldb + n], rows [m0, m1) */
void k3_sgemm_rows(const float *A, int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc, int m0, int m1,
                   int K, int N, const float *bias, int accumulate);

/* loop-invariant rows of an iterated graph (rowinv.c): the DDPM loop's steps after the first */
typedef struct mbpi_rowinv mbpi_rowinv;
mbpi_rowinv *mbpi_rowinv_plan(mbpi_graph *g, const int *var_in, int nvar);
void mbpi_rowinv_apply(mbpi_graph *g, mbpi_rowinv *r, int on);
void mbpi_rowinv_counts(const mbpi_rowinv *r, int *nskip, int *nshort);

static inline uint64_t mbpi_now_ns(void)
{
#if defined(__riscv)
    uint64_t t;
    __asm__ volatile("rdtime %0" : "=r"(t));
    return t * 125 / 3;            /* 24 MHz timebase on the K3 */
#else
    extern uint64_t mbpi_host_ns(void);
    return mbpi_host_ns();
#endif
}

/* im2col + quantize -> GEMM row production (kern_f16.c <-> kern_opt.c): the GEMM's m-chunk workers produce the
 * packed rows of their chunk right before consuming them */
typedef void (*k3_rowprod_fn)(void *ctx, int64_t r0, int64_t r1);
int k3_gemm_mc_fusable(mbpi_graph *g, mbpi_op *gemm);
void k3_gemm_set_producer(mbpi_op *gemm, k3_rowprod_fn fn, void *ctx);
extern int k3_i2gemm;
extern int k3_frm_once;           /* --frm-once (mb_interp.c): bit 0 one rounding-mode switch per quantised row, bit 1 RNE
                                     converts in the dynamic mode; -1 auto: X100 3, A100 k3_frm_a100 */
extern int k3_frm_a100;
#if defined(__riscv_vector)
#include <riscv_vector.h>
/* Rounding-mode switches. A static-rounding vector convert (the _rm intrinsics) brackets every instruction with
 * fsrm writes, and each frm write drains the vector pipeline: board (kernopt4 qbench), the int8 row quantize of 576
 * values costs 713 ns per row on an X100 / 380 ns on an A100 with an RMM convert per m4 chunk vs 251 / 199 ns with
 * one switch per row. The quantize kernels therefore scale a row in round-to-nearest-even into an L1 buffer, switch
 * frm to RMM once, convert the buffer, and switch back. The memory clobbers keep the scaled stores before the switch
 * and the converts (which read the buffer) after it. RNE converts use the dynamic mode: frm is RNE outside these
 * brackets (checked at start-up, k3_frm_check). */
static inline int k3_frm_bits(void) { return k3_frm_once >= 0 ? k3_frm_once : (__riscv_vlenb() == 32 ? 3 : k3_frm_a100); }
static inline unsigned long k3_frm_rmm(void)
{
    unsigned long o;
    __asm__ volatile("frrm %0\n\tfsrmi 4" : "=r"(o) : : "memory");
    return o;
}
static inline void k3_frm_set(unsigned long o) { __asm__ volatile("fsrm %0" : : "r"(o) : "memory"); }
/* d[k] = s[k] * inv (RNE) */
static inline void k3_scale_f32(float *d, const float *s, int64_t n, float inv)
{
    for (int64_t k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e32m8(n - k);
        __riscv_vse32_v_f32m8(d + k, __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(s + k, vl), inv, vl), vl);
        k += (int64_t)vl;
    }
}
/* int8 <- RMM(v[k]) for k < n, the frm switch inside the same asm block: saturating narrow to int16, max -127,
 * saturating narrow to int8 (for every input the reference's clamp(RMM(v) as int32, -127, 127); NaN -> 127).
 * The convert must not be a compiler-visible dynamic-rounding instruction: GCC's mode switching for the _rm
 * intrinsics restores the function-entry frm before any dynamic-rounding op it schedules (board kernopt4 v5d: a
 * C-level convert inside an asm-bracketed RMM window ran in RNE, 1 byte of DA-V2 op 404 differed). */
static inline void k3_q8_rmm(int8_t *o, const float *v, int64_t n)
{
    if (n <= 0) return;
    unsigned long t, vl, sh;
    __asm__ volatile("frrm %[t]\n\tfsrmi 4\n"
                     "1:\n\tvsetvli %[vl],%[n],e32,m8,ta,ma\n\tvle32.v v8,(%[v])\n\t"
                     "vsetvli zero,%[vl],e16,m4,ta,ma\n\tvfncvt.x.f.w v24,v8\n\tvmax.vx v24,v24,%[m]\n\t"
                     "vsetvli zero,%[vl],e8,m2,ta,ma\n\tvnclip.wi v0,v24,0\n\tvse8.v v0,(%[o])\n\t"
                     "sub %[n],%[n],%[vl]\n\tslli %[sh],%[vl],2\n\tadd %[v],%[v],%[sh]\n\tadd %[o],%[o],%[vl]\n\t"
                     "bnez %[n],1b\n\tfsrm %[t]"
                     : [t] "=&r"(t), [vl] "=&r"(vl), [sh] "=&r"(sh), [n] "+r"(n), [v] "+r"(v), [o] "+r"(o)
                     : [m] "r"(-127L)
                     : "memory", "v0", "v1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v24", "v25", "v26", "v27");
}
static inline void k3_q8_i16(int8_t *o, const float *v, int64_t n) { k3_q8_rmm(o, v, n); }
static inline void k3_q8_i32(int8_t *o, const float *v, int64_t n) { k3_q8_rmm(o, v, n); }

#define K3_Q8R_CONV                                                                                               \
    "frrm %[t]\n\tfsrmi 4\n\t"                                                                                    \
    "vsetvli zero,%[a],e16,m4,ta,ma\n\tvfncvt.x.f.w v24,v8\n\tvmax.vx v24,v24,%[m]\n\t"                            \
    "vsetvli zero,%[a],e8,m2,ta,ma\n\tvnclip.wi v0,v24,0\n\tvse8.v v0,(%[o0])\n\t"                                 \
    "vsetvli zero,%[b],e16,m4,ta,ma\n\tvfncvt.x.f.w v28,v16\n\tvmax.vx v28,v28,%[m]\n\t"                           \
    "vsetvli zero,%[b],e8,m2,ta,ma\n\tvnclip.wi v2,v28,0\n\tvse8.v v2,(%[o1])\n\t"                                 \
    "fsrm %[t]\n\t"
#define K3_Q8R_CLOB "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", \
    "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", \
    "v30", "v31"
/* Register-held batches (bit 2): two e32 m8 groups are scaled in RNE, then one frm switch converts both (i16 path:
 * saturating RMM narrow, max -127, saturating narrow); no buffer round trip (the A100 loses on a store / reload of
 * the scaled row: board kernopt4 v3a). One inline-asm block per batch so that no scaling can be scheduled inside the
 * RMM window. */
/* one batch: o0[0..a) = q8(s0 * inv), o1[0..b) = q8(s1 * inv); a, b <= VLMAX e32 m8 */
static inline void k3_q8r_pair(int8_t *o0, const float *s0, size_t a, int8_t *o1, const float *s1, size_t b, float inv)
{
    unsigned long t;
    __asm__ volatile("vsetvli zero,%[a],e32,m8,ta,ma\n\tvle32.v v8,(%[s0])\n\tvfmul.vf v8,v8,%[inv]\n\t"
                     "vsetvli zero,%[b],e32,m8,ta,ma\n\tvle32.v v16,(%[s1])\n\tvfmul.vf v16,v16,%[inv]\n\t"
                     K3_Q8R_CONV
                     : [t] "=&r"(t)
                     : [a] "r"(a), [b] "r"(b), [s0] "r"(s0), [s1] "r"(s1), [inv] "f"(inv), [m] "r"(-127L),
                       [o0] "r"(o0), [o1] "r"(o1)
                     : K3_Q8R_CLOB);
}
/* three pieces under one frm switch: o_i[0..n_i) = q8(s_i * inv), n_i <= VLMAX e32 m8 */
static inline void k3_q8r_tri(int8_t *o0, const float *s0, size_t a, int8_t *o1, const float *s1, size_t b,
                              int8_t *o2, const float *s2, size_t d, float inv)
{
    unsigned long t;
    __asm__ volatile("vsetvli zero,%[a],e32,m8,ta,ma\n\tvle32.v v8,(%[s0])\n\tvfmul.vf v8,v8,%[inv]\n\t"
                     "vsetvli zero,%[b],e32,m8,ta,ma\n\tvle32.v v16,(%[s1])\n\tvfmul.vf v16,v16,%[inv]\n\t"
                     "vsetvli zero,%[d],e32,m8,ta,ma\n\tvle32.v v24,(%[s2])\n\tvfmul.vf v24,v24,%[inv]\n\t"
                     "frrm %[t]\n\tfsrmi 4\n\t"
                     "vsetvli zero,%[a],e16,m4,ta,ma\n\tvfncvt.x.f.w v0,v8\n\tvmax.vx v0,v0,%[m]\n\t"
                     "vsetvli zero,%[a],e8,m2,ta,ma\n\tvnclip.wi v4,v0,0\n\tvse8.v v4,(%[o0])\n\t"
                     "vsetvli zero,%[b],e16,m4,ta,ma\n\tvfncvt.x.f.w v0,v16\n\tvmax.vx v0,v0,%[m]\n\t"
                     "vsetvli zero,%[b],e8,m2,ta,ma\n\tvnclip.wi v4,v0,0\n\tvse8.v v4,(%[o1])\n\t"
                     "vsetvli zero,%[d],e16,m4,ta,ma\n\tvfncvt.x.f.w v0,v24\n\tvmax.vx v0,v0,%[m]\n\t"
                     "vsetvli zero,%[d],e8,m2,ta,ma\n\tvnclip.wi v4,v0,0\n\tvse8.v v4,(%[o2])\n\t"
                     "fsrm %[t]"
                     : [t] "=&r"(t)
                     : [a] "r"(a), [b] "r"(b), [d] "r"(d), [s0] "r"(s0), [s1] "r"(s1), [s2] "r"(s2), [inv] "f"(inv),
                       [m] "r"(-127L), [o0] "r"(o0), [o1] "r"(o1), [o2] "r"(o2)
                     : K3_Q8R_CLOB);
}
static inline void k3_q8r_f32(int8_t *o, const float *s, int64_t n, float inv)      /* o = q8(s * inv) */
{
    for (int64_t k = 0; k < n;) {
        const size_t a = __riscv_vsetvl_e32m8(n - k), b = n - k - (int64_t)a > 0 ? __riscv_vsetvl_e32m8(n - k - a) : 0;
        k3_q8r_pair(o + k, s + k, a, o + k + a, s + k + a, b, inv);
        k += (int64_t)(a + b);
    }
}
static inline void k3_q8r_f32c(int8_t *o, const float *x, const float *c, int64_t n, float inv)  /* q8(x * c * inv) */
{
    for (int64_t k = 0; k < n;) {
        const size_t a = __riscv_vsetvl_e32m8(n - k), b = n - k - (int64_t)a > 0 ? __riscv_vsetvl_e32m8(n - k - a) : 0;
        unsigned long t;
        __asm__ volatile("vsetvli zero,%[a],e32,m8,ta,ma\n\tvle32.v v8,(%[x0])\n\tvle32.v v16,(%[c0])\n\t"
                         "vfmul.vv v8,v8,v16\n\tvfmul.vf v8,v8,%[inv]\n\t"
                         "vsetvli zero,%[b],e32,m8,ta,ma\n\tvle32.v v16,(%[x1])\n\tvle32.v v24,(%[c1])\n\t"
                         "vfmul.vv v16,v16,v24\n\tvfmul.vf v16,v16,%[inv]\n\t"
                         K3_Q8R_CONV
                         : [t] "=&r"(t)
                         : [a] "r"(a), [b] "r"(b), [x0] "r"(x + k), [x1] "r"(x + k + a), [c0] "r"(c + k), [c1] "r"(c + k + a),
                           [inv] "f"(inv), [m] "r"(-127L), [o0] "r"(o + k), [o1] "r"(o + k + a)
                         : K3_Q8R_CLOB);
        k += (int64_t)(a + b);
    }
}
static inline void k3_q8r_f16c(int8_t *o, const void *x16, const float *c, int64_t n, float inv)  /* x binary16 */
{
    const uint16_t *x = x16;
    for (int64_t k = 0; k < n;) {
        const size_t a = __riscv_vsetvl_e32m8(n - k), b = n - k - (int64_t)a > 0 ? __riscv_vsetvl_e32m8(n - k - a) : 0;
        unsigned long t;
        __asm__ volatile("vsetvli zero,%[a],e16,m4,ta,ma\n\tvle16.v v4,(%[x0])\n\tvfwcvt.f.f.v v8,v4\n\t"
                         "vsetvli zero,%[a],e32,m8,ta,ma\n\tvle32.v v16,(%[c0])\n\t"
                         "vfmul.vv v8,v8,v16\n\tvfmul.vf v8,v8,%[inv]\n\t"
                         "vsetvli zero,%[b],e16,m4,ta,ma\n\tvle16.v v4,(%[x1])\n\tvfwcvt.f.f.v v16,v4\n\t"
                         "vsetvli zero,%[b],e32,m8,ta,ma\n\tvle32.v v24,(%[c1])\n\t"
                         "vfmul.vv v16,v16,v24\n\tvfmul.vf v16,v16,%[inv]\n\t"
                         K3_Q8R_CONV
                         : [t] "=&r"(t)
                         : [a] "r"(a), [b] "r"(b), [x0] "r"(x + k), [x1] "r"(x + k + a), [c0] "r"(c + k), [c1] "r"(c + k + a),
                           [inv] "f"(inv), [m] "r"(-127L), [o0] "r"(o + k), [o1] "r"(o + k + a)
                         : K3_Q8R_CLOB);
        k += (int64_t)(a + b);
    }
}
#endif
#endif
