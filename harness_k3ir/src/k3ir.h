/* K3 IR runtime: executes a ModelBlaster IR packed by harness_k3ir/pack_ir.py.
 * One plan = one graph (e.g. SmolVLA vision / prefix / one flow step). */
#ifndef K3IR_H
#define K3IR_H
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
    K_NKINDS
};
extern const char *k3_kind_names[K_NKINDS];

typedef struct {
    int dtype, kind;
    int64_t nelem, a, b;
    void *data;
} k3_tensor;

struct k3_op;
typedef struct k3_prep {          /* per-op state built at load time by the optimised backends */
    void *wpack;                  /* packed weights */
    double *wsd;                  /* w_scale as double, padded */
    float *biasp;                 /* bias, padded (zeros when absent) */
    int npad, kpad;
} k3_prep;

typedef struct k3_op {
    int kind, nin, nout;
    int in[K3_NIN], out[K3_NOUT];
    int64_t w[K3_NW];
    int64_t ip[K3_NIP];
    double fp[K3_NFP];
    const void *wp[K3_NW];        /* resolved weight pointers (NULL when absent) */
    k3_prep prep;
    int cl;                       /* pool (cluster) that prepares and runs the op: 0 main, 1 --cpus2 */
    int impl;                     /* 0 = reference, 1 = optimised, 2 = fused into an earlier op (skipped),
                                     3 = fused attention head op (kern_attn.c), 4 = row op + quantize (kern_opt.c),
                                     5 = optimised fp16 (kern_f16.c) */
    int f16;                      /* fp16 storage op: some float tensor or weight of it is DT_F16 */
    float *wf32[K3_NW];           /* reference kernels: fp16 weights widened once (exact) */
    int lay, lay_tm, lay_tk;      /* layout plan (k3_layout_plan): 1 = this quantize writes out[0] in the packed IME
                                     A layout of tile lay_tm x lay_tk, 2 = this int8 GEMM reads in[0] so packed */
} k3_op;
/* fp16 ops (f16_ir.py, ModelBlaster's _f16 contract): ip[K3_IP_WN + j] = element count of weight j,
 * bit j of ip[K3_IP_WF16] set when weight j is stored as binary16 */
#define K3_IP_WN 32
#define K3_IP_WF16 39

typedef struct {
    int n_tensors, n_ops, n_in, n_out;
    k3_tensor *t;
    k3_op *ops;
    int *inputs, *outputs;
    uint8_t *wblob, *cblob;
    int64_t wbytes, cbytes;
    uint64_t *prof;               /* per-op ns accumulated under --prof (NULL when off) */
} k3_graph;

static inline size_t k3_esz(int dt) { return dt == DT_I8 ? 1 : dt == DT_F16 ? 2 : 4; }
static inline void *k3_ptr(k3_graph *g, int id) { return g->t[id].data; }

/* thread pool ------------------------------------------------------------- */
typedef void (*k3_range_fn)(void *ctx, int64_t u0, int64_t u1, int worker);
int k3_pool_start(const int *cpus, int n);      /* worker 0 = calling thread, placed on cpus[0] */
int k3_pool_size(void);
void k3_parallel(int64_t nunits, int64_t grain, k3_range_fn fn, void *ctx);
void k3_pool_stop(void);
/* multi-model walker (k3mm.c): teams of walker threads; k3_cur_team is the calling thread's team or NULL */
extern __thread void *k3_cur_team;
int k3mm_team_size(void *team);
void k3mm_team_parallel(void *team, int64_t n, int64_t grain, k3_range_fn fn, void *ctx);
int k3mm_main(int argc, char **argv);
/* --pack-prof (k3_pack): GEMM pack phase timers in kern_opt.c, printed with the --prof block */
extern int k3_pack_prof;
int k3x_prof_live(void);
void k3_pack_print(const k3_graph *g, const char *tag, int iters);
void k3_pack_probe(k3_graph *g, k3_op *op, int iters);
/* k3ir.c exports used by k3mm.c */
void k3x_load_graph(k3_graph *g, const char *plan, const char *wb, const char *cb);
void k3x_prepare(k3_graph *g, const char *tag);
void k3x_run_ops(k3_graph *g, int i0, int i1);
uint64_t k3x_run_op_timed(k3_graph *g, int i);
void k3x_setup_flags(int argc, char **argv);
void *k3x_read_file(const char *path, int64_t *size);
const char *k3x_argval(int argc, char **argv, const char *k, const char *def);
int k3x_parse_cpus(const char *s, int *cpus);
int k3_pool2_start(const int *cpus, int n);     /* second pool on the other cluster, own leader thread */
void k3_remote(int pool, void (*fn)(void *), void *arg);

/* backends ---------------------------------------------------------------- */
enum { BK_REF = 0, BK_A100 = 1, BK_X100 = 2 };
extern int k3_backend;              /* which optimised kernels to use */
extern int k3_opt_mask;             /* bit per kind: 1 = use optimised kernel when available */

void k3_ref_run(k3_graph *g, k3_op *op);                 /* reference (scalar C) kernels */
int k3_opt_prepare(k3_graph *g, k3_op *op);              /* 1 if an optimised kernel takes the op */
void k3_opt_run(k3_graph *g, k3_op *op);
int k3_op_is_f16(k3_graph *g, k3_op *op);                /* any float operand or weight in binary16 */
int k3_f16_prepare(k3_graph *g, k3_op *op);              /* 1 if kern_f16.c takes the fp16 op */
void k3_f16_run(k3_graph *g, k3_op *op);
int k3_f16_exact_kind(int kind);                         /* fp16 kernels byte-identical to the reference */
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
} k3_epi16;
void k3_f16_block_store(const k3_epi16 *e, const float *yb, int ni, int mt0, int nt0);

/* fused attention (kern_attn.c): QK^T [-> * c] [-> + mask] -> softmax -> PV chains and sdpa ops.
 * k3_attn_mode: 0 off (unfused kernels), 1 fused fp32, 3 int8 QK^T (IME, K smoothed) + u8 P x s8 V (IME) */
extern int k3_attn_mode;
extern int k3_rowq_mode;                                 /* --fuse-rowq: row op + quantize_rows_s8 (impl 4) */
int k3_rowq_fuse(k3_graph *g);
void k3_rowq_run(k3_graph *g, k3_op *op);
int k3_attn_fuse(k3_graph *g);                           /* marks chains; returns the number fused */
void k3_attn_run(k3_graph *g, k3_op *op);
void k3_attn_report(k3_graph *g, const char *tag);       /* fused groups, for the log */

/* compile-time activation layout (kern_opt.c): int8 activation tensors whose producer is a quantize_rows_s8
 * (plain, row-op fused, im2col fused) and whose readers are all int8 GEMMs of the same pool get the GEMMs'
 * packed A layout [m-block][k-slab][2][TM x TK] (per core kind: A100 8x16, X100 4x8); the producer writes it
 * through a per-thread m-tile staging buffer, the GEMMs skip their runtime pack. Byte-identical. */
extern int k3_layout_mode;
int k3_layout_plan(k3_graph *g);
int8_t *k3_lay_row(const k3_op *q, int8_t *out, int64_t K, int64_t m);
void k3_lay_done(const k3_op *q, int8_t *out, int64_t K, int64_t m, int64_t M);
void k3_lay_par(const k3_op *q, int64_t M, int64_t work, k3_range_fn fn, void *ctx);
void k3_lay_unpack(const int8_t *src, int8_t *dst, int64_t M, int64_t K, int tm, int tk);
void k3_lay_pack(const int8_t *src, int8_t *dst, int64_t M, int64_t K, int tm, int tk);
size_t k3_lay_bytes(int64_t M, int64_t K, int tm, int tk);

/* shared fp32 RVV GEMM (kern_opt.c): C[m, n] (+)= sum_k A[m*lda + k] B[k*ldb + n], rows [m0, m1) */
void k3_sgemm_rows(const float *A, int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc, int m0, int m1,
                   int K, int N, const float *bias, int accumulate);

/* loop-invariant rows of an iterated graph (rowinv.c): the DDPM loop's steps after the first */
typedef struct k3_rowinv k3_rowinv;
k3_rowinv *k3_rowinv_plan(k3_graph *g, const int *var_in, int nvar);
void k3_rowinv_apply(k3_graph *g, k3_rowinv *r, int on);
void k3_rowinv_counts(const k3_rowinv *r, int *nskip, int *nshort);

static inline uint64_t k3_now_ns(void)
{
#if defined(__riscv)
    uint64_t t;
    __asm__ volatile("rdtime %0" : "=r"(t));
    return t * 125 / 3;            /* 24 MHz timebase on the K3 */
#else
    extern uint64_t k3_host_ns(void);
    return k3_host_ns();
#endif
}
#endif
