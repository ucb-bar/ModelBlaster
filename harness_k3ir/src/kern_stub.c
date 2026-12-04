/* host build without optimised kernels */
#include "k3ir.h"
int k3_opt_prepare(k3_graph *g, k3_op *op) { (void)g; (void)op; return 0; }
void k3_opt_run(k3_graph *g, k3_op *op) { k3_ref_run(g, op); }
int k3_rowop_w;
int k3_par_min, k3_skip_epilogue, k3_prefetch, k3_cbozero, k3_vperm;
int k3_blis, k3_blis_dbg;
double k3_blis_f[3];
int k3_blis_grid[1];
int k3_blis_pf;
int k3_attn_mode;
int k3_t2_parts, k3_t2_ovl, k3_t2_dma, k3_dconv, k3_dconv_wkb;
int k3_copyfast, k3_dc_1x1, k3_silu_fast, k3_dc_nchw, k3_dc_nbmaj, k3_dc_cat, k3_dc_pw, k3_dc_vst, k3_dc_nchwim;
int g_silu_fast_cache[2] = {-1, -1};
int k3_silufuse, k3_hew_w, k3_silu_blk, k3_dc, k3_dc_check, k3_dc_sl;
const char *k3_dc_ops;
long k3_dc_bad;
int k3_dc_plan(k3_graph *g) { (void)g; return 0; }
int k3_dc_span(const k3_graph *g, int i, int *lo, int *hi) { (void)g; (void)i; (void)lo; (void)hi; return 0; }
void k3_dc_report(k3_graph *g, const char *t) { (void)g; (void)t; }
void k3_dc_prof_dump(k3_graph *g) { (void)g; }
void k3_f16_silu_par(void *y, long n) { (void)y; (void)n; }
int k3_dconv_plan(k3_graph *g) { (void)g; return 0; }
void k3_t2_dma_summary(void) {}
int k3_attn_h16, k3_attn_grp, k3_attn_qkf, k3_attn_pvst, k3_attn_smf, k3_attn_xpp, k3_attn_xpd, k3_attn_x26, k3_attn_np, k3_attn_xpb, k3_attn_xpa, k3_attn_xq, k3_attn_m1lm, k3_attn_m1rb, k3_attn_m1f;
int k3_attn_fuse(k3_graph *g) { (void)g; return 0; }
void k3_attn_run(k3_graph *g, k3_op *op) { (void)g; (void)op; }
void k3_attn_report(k3_graph *g, const char *tag) { (void)g; (void)tag; }
void k3_attn_verify(k3_graph *g, k3_op *op) { (void)g; (void)op; }
void k3_attn_summary(void) {}
int k3_rowq_mode;
int k3_rowq_fuse(k3_graph *g) { (void)g; return 0; }
void k3_rowq_run(k3_graph *g, k3_op *op) { (void)g; (void)op; }
int k3_vstore;
int k3_bpf, k3_mtail;
int k3_attn_i8_min;
int k3_f16_prepare(k3_graph *g, k3_op *op) { (void)g; (void)op; return 0; }
void k3_f16_run(k3_graph *g, k3_op *op) { k3_ref_run(g, op); }
int k3_f16_exact_kind(int kind) { (void)kind; return 0; }
int k3_hg_cfg;
int k3_f16_epi;
void k3_f16_convert(const void *src, void *dst, int64_t n, int dir) { (void)src; (void)dst; (void)n; (void)dir; }
void k3_f16_block_store(const k3_epi16 *e, const float *yb, int ni, int mt0, int nt0)
{ (void)e; (void)yb; (void)ni; (void)mt0; (void)nt0; }
int k3_i2cq_enable;
int k3_i2cq_px = 1;
int k3_i2px_b = -1;
int k3_i2px_g = 1;
int k3_i2px_nc = 1;
int k3_i2px_il = 1;
int k3_i2gemm = 0;
int k3_qgelu = 1;
int k3_hlut = 0, k3_hlut_dbg;
int k3_tcm = 0;
int k3_vpstore = -1;
int k3_tcm_minmb = 16;
int k3_mr3 = 0;
int k3_i2px_tcm = 1;
int k3_tseg = -1;
int k3_i2cs = 1;
int k3_relufuse = 1;
int k3_smvec = -1;
int k3_smvec2 = -1;
int k3_i2cs_zip = 1;
int k3_gemm_order, k3_mc_kb;
int k3_apf;
int k3_fstore16;
int k3_epik1, k3_i2gs, k3_epiz, k3_lay_stem, k3_ko, k3_ko_kb, k3_ko_maxmb, k3_ko_minkb, k3_i2px16;
int k3_ko_plan(k3_graph *g) { (void)g; return 0; }
long k3_epik1_n;
int k3_kc_small, k3_kouter, k3_kouter_kb, k3_ktouch, k3_laymb;   /* k1-opt2 knobs (kern_opt.c only) */
int k3_kc_kb;
int k3_xg, k3_xg_kb, k3_ntl;
int k3_x34, k3_x34_g, k3_x34_kc, k3_x34_nmin;
int k3_x26, k3_x26_kc, k3_x26_split, k3_x26_ord, k3_x26_l1;

int k3_vpack, k3_gload;
int k3_layout_mode;
int k3_layout_plan(k3_graph *g) { (void)g; return 0; }
int8_t *k3_lay_row(const k3_op *q, int8_t *out, int64_t K, int64_t m) { (void)q; return out + (size_t)m * K; }
void k3_lay_done(const k3_op *q, int8_t *out, int64_t K, int64_t m, int64_t M) { (void)q; (void)out; (void)K; (void)m; (void)M; }
void k3_lay_par(const k3_op *q, int64_t M, int64_t work, k3_range_fn fn, void *ctx) { (void)q; (void)work; fn(ctx, 0, M, 0); }
int k3_hsmm;
int k3_i2gemm_r;
int k3_i2cq_batch;
long k3_attn_xq_test(int nrow, unsigned seed) { (void)nrow; (void)seed; return -1; }
long k3_attn_xpb_test(int nk, unsigned seed) { (void)nk; (void)seed; return -1; }
int k3_bil;
int k3_bil_plan(k3_graph *g) { (void)g; return 0; }
long k3_bil_test(int H, int W, int C, int H2, int W2, unsigned seed) { (void)H; (void)W; (void)C; (void)H2; (void)W2; (void)seed; return -1; }
int k3_dw_s2, k3_i2c1;
int k3_hgemm32;
/* idle-opt --hime (kern_f16.c, K3 only): flags k3ir.c sets from its arguments (ventuno-scenarios merge: host build links) */
int k3_hime, k3_hime_check, k3_hime_sc, k3_hime_tm, k3_hime_tcm, k3_hime_own, k3_hime_bt, k3_hime_pkv, k3_hime_dbg;
int k3_k1opt, k3_k1sel, k3_hkc;   /* k1-envelope track A (kern_f16.c) */
long k3_hime_bad, k3_hime_nchk;
int k3_is_k1(void) { return 0; }    /* k1-envelope (kern_opt.c on riscv) */
