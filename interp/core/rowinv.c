/* Loop-invariant rows of an iterated graph (the diffusion student's DDPM loop).
 *
 * Within one denoised action the cond input is fixed and only the noisy sample x and the timestep embedding
 * change from step to step. Per tensor the analysis tracks the variant prefix: elements [0, v) may change
 * between steps, [v, nelem) cannot. Inputs named variant start at v = nelem, consts and the other inputs at
 * v = 0; a row-wise op (int8 linears, quantize_rows_s8, layer norm, elementwise kinds of one shape) maps a
 * variant prefix of r rows of its inputs to r rows of its outputs; a concatenation with outer = 1 keeps
 * the prefix up to the end of its last variant part; every other op with a variant input makes its outputs
 * fully variant. On the steps after the first of a window (mbpi_rowinv_apply(.., 1)):
 *   - an op whose inputs are all invariant is skipped (its outputs keep the first step's values),
 *   - a row-wise op whose inputs vary in a prefix of r < M rows runs on those r rows only (ip[0] = r),
 *   - every other op runs as before.
 * Each TK_BUF tensor owns its buffer (load_graph), so the rows that are not recomputed stay valid; ops that
 * write an alias view are never skipped or shortened. Every row of these kinds is computed independently and
 * with the same code at any M, so the results are byte-identical to running the whole graph every step.
 * Student: the obs embedding (ops 0-7) is skipped; the cond encoder (enc1, Mish, enc2) and the cross-attention
 * K / V projections of the 17 memory rows recompute only the timestep row. */
#include <stdlib.h>
#include <string.h>

#include "mb_interp.h"

typedef struct mbpi_rowinv {
    int n;
    int8_t *mode;          /* per op: 0 normal, 1 skip, 2 shortened */
    int64_t *ip0;          /* shortened ip[0] (rows, or elements for elementwise kinds) */
    int64_t *ip0_full;
    int8_t *impl_full;
    int64_t *qip0, *qip0_full;   /* fused quantize of an impl-4 row op */
    int nskip, nshort;
} mbpi_rowinv;

static int ew_kind(int k)
{
    return k == K_ADD || k == K_MUL || k == K_SOFTPLUS || k == K_TANH || k == K_GELU || k == K_SILU ||
           k == K_MUL_SCALAR || k == K_RELU || k == K_SIGMOID || k == K_GELU_EXACT || k == K_SILU_MUL;
}
static int gemm_kind(int k) { return k == K_LINEAR_DQ_S8 || k == K_LINEAR_DQ_ADD_S8 || k == K_LINEAR3_DQ_S8; }
/* backend hook: 1 when this binary16 (impl 5) op computes every row independently with the same code at any row count
 * (kern_neon.c: linears on the --neon-h16 kernels and the row-wise kinds of a graph that uses them); default none */
__attribute__((weak)) int k3_f16_rowwise(mbpi_graph *g, mbpi_op *op) { (void)g; (void)op; return 0; }

static int64_t vin(mbpi_graph *g, const int64_t *v, int id)
{
    const mbpi_tensor *t = &g->t[id];
    if (t->kind == TK_ALIAS) return v[t->a] ? t->nelem : 0;   /* view of a buffer: all or nothing */
    return v[id];
}

static int outs_owned(mbpi_graph *g, mbpi_op *op)
{
    for (int j = 0; j < op->nout; j++) if (g->t[op->out[j]].kind != TK_BUF) return 0;
    return 1;
}

mbpi_rowinv *mbpi_rowinv_plan(mbpi_graph *g, const int *var_in, int nvar)
{
    mbpi_rowinv *r = calloc(1, sizeof *r);
    r->n = g->n_ops;
    r->mode = calloc(g->n_ops, 1);
    r->ip0 = calloc(g->n_ops, 8);
    r->ip0_full = calloc(g->n_ops, 8);
    r->impl_full = calloc(g->n_ops, 1);
    r->qip0 = calloc(g->n_ops, 8);
    r->qip0_full = calloc(g->n_ops, 8);
    int64_t *v = calloc(g->n_tensors, 8);
    for (int i = 0; i < nvar; i++) v[var_in[i]] = g->t[var_in[i]].nelem;
    for (int i = 0; i < g->n_ops; i++) {
        mbpi_op *op = &g->ops[i];
        if (op->impl == 2 && !op->nfused) continue;     /* runs inside its fusion head (kern_neon.c heads come later:
                                                           those producers are analysed as ordinary row ops) */
        const int impl = op->nfused ? 1 : op->impl;
        mbpi_op *q = op->impl == 4 ? &g->ops[op->prep.npad] : NULL;
        int anyv = 0;
        for (int j = 0; j < op->nin; j++) anyv |= vin(g, v, op->in[j]) > 0;
        if (q) for (int j = 0; j < q->nin; j++) if (q->in[j] != op->out[0]) anyv |= vin(g, v, q->in[j]) > 0;
        const int owned = outs_owned(g, op) && (!q || outs_owned(g, q));
        if (!anyv && owned) {                           /* invariant: outputs keep v = 0 */
            r->mode[i] = 1;
            continue;
        }
        int64_t rows = -1, M = -1;                       /* variant rows of a row-wise op, its row count */
        const int rw16 = (op->impl == 5 || (op->impl == 2 && op->nfused)) && k3_f16_rowwise(g, op);
        if (anyv && owned && rw16 && op->kind == K_LINEAR && op->nin == 1) {
            M = op->ip[0];
            rows = (vin(g, v, op->in[0]) + op->ip[1] - 1) / op->ip[1];
        } else if (anyv && owned && impl <= 1 && gemm_kind(op->kind)) {
            M = op->ip[0];
            const int64_t K = op->ip[1];
            rows = (vin(g, v, op->in[0]) + K - 1) / K;
            const int64_t rs = vin(g, v, op->in[1]);    /* row scales: one per row */
            if (rs > rows) rows = rs;
            if (op->kind == K_LINEAR_DQ_ADD_S8) {
                const int64_t N = op->ip[2], a = vin(g, v, op->in[2]);
                if ((a + N - 1) / N > rows) rows = (a + N - 1) / N;
            }
        } else if (anyv && owned && impl <= 1 && op->kind == K_QUANTIZE_ROWS_S8) {
            M = op->ip[0];
            const int64_t K = op->ip[1];
            rows = (vin(g, v, op->in[0]) + K - 1) / K;
            if (vin(g, v, op->in[1]) > 0) rows = M;     /* column scales vary: everything */
        } else if (anyv && owned && q && (op->kind == K_LAYER_NORM || ew_kind(op->kind))) {
            M = q->ip[0];
            const int64_t K = q->ip[1];
            int64_t e = 0;
            for (int j = 0; j < op->nin; j++) if (vin(g, v, op->in[j]) > e) e = vin(g, v, op->in[j]);
            rows = (e + K - 1) / K;
            if (vin(g, v, q->in[1]) > 0) rows = M;
            if (op->kind != K_LAYER_NORM)              /* elementwise inputs must have the output's shape */
                for (int j = 0; j < op->nin; j++) if (g->t[op->in[j]].nelem != M * K) rows = M;
        } else if (anyv && owned && (impl <= 1 || rw16) && ew_kind(op->kind)) {
            M = op->ip[0];                              /* elements */
            int64_t e = 0;
            for (int j = 0; j < op->nin; j++) {
                if (g->t[op->in[j]].nelem != M) e = M;
                if (vin(g, v, op->in[j]) > e) e = vin(g, v, op->in[j]);
            }
            rows = e;
        } else if (anyv && owned && (impl <= 1 || rw16) && op->kind == K_LAYER_NORM) {
            M = op->ip[0];
            rows = (vin(g, v, op->in[0]) + op->ip[1] - 1) / op->ip[1];
        } else if (anyv && owned && op->kind == K_CATN && op->ip[1] == 1) {
            int64_t cpos = 0, e = 0;                    /* outer = 1: parts back to back */
            const int64_t inner = op->ip[2];
            for (int j = 0; j < op->ip[0]; j++) {
                const int64_t c = op->ip[3 + j];
                if (vin(g, v, op->in[j]) > 0) e = (cpos + c) * inner;
                cpos += c;
            }
            v[op->out[0]] = e;                          /* runs whole (cheap); prefix for its readers */
            continue;
        }
        if (rows >= 0 && rows < M) {
            r->mode[i] = 2;
            r->ip0[i] = rows;
            r->ip0_full[i] = M;
            if (op->kind == K_LINEAR) {
                v[op->out[0]] = rows * op->ip[2];
            } else if (gemm_kind(op->kind)) {
                if (op->kind == K_LINEAR3_DQ_S8)
                    for (int j = 0; j < op->nout; j++) v[op->out[j]] = rows * op->ip[2 + j];
                else v[op->out[0]] = rows * op->ip[2];
            } else if (op->kind == K_QUANTIZE_ROWS_S8) {
                v[op->out[0]] = rows * op->ip[1];
                v[op->out[1]] = rows;
            } else if (q) {
                const int64_t K = q->ip[1];
                r->qip0[i] = rows;
                r->qip0_full[i] = q->ip[0];
                r->ip0[i] = op->kind == K_LAYER_NORM ? rows : rows * K;
                r->ip0_full[i] = op->ip[0];
                v[op->out[0]] = rows * K;
                v[q->out[0]] = rows * K;
                v[q->out[1]] = rows;
            } else if (op->kind == K_LAYER_NORM) {
                v[op->out[0]] = rows * op->ip[1];
            } else {
                v[op->out[0]] = rows;                   /* elements */
            }
            continue;
        }
        for (int j = 0; j < op->nout; j++) v[op->out[j]] = g->t[op->out[j]].nelem;
        if (q) for (int j = 0; j < q->nout; j++) v[q->out[j]] = g->t[q->out[j]].nelem;
        if (op->nout && g->t[op->out[0]].kind == TK_ALIAS) {   /* writes into a view: the base varies */
            for (int j = 0; j < op->nout; j++) {
                const mbpi_tensor *t = &g->t[op->out[j]];
                if (t->kind == TK_ALIAS) v[t->a] = g->t[t->a].nelem;
            }
        }
    }
    for (int i = 0; i < g->n_ops; i++) {
        r->impl_full[i] = (int8_t)g->ops[i].impl;
        r->nskip += r->mode[i] == 1;
        r->nshort += r->mode[i] == 2;
    }
    /* graph outputs must be recomputed every step */
    for (int o = 0; o < g->n_out; o++)
        for (int i = 0; i < g->n_ops; i++)
            for (int j = 0; j < g->ops[i].nout; j++)
                if (g->ops[i].out[j] == g->outputs[o] && r->mode[i]) { r->nskip -= r->mode[i] == 1; r->nshort -= r->mode[i] == 2; r->mode[i] = 0; }
    free(v);
    return r;
}

void mbpi_rowinv_apply(mbpi_graph *g, mbpi_rowinv *r, int on)
{
    for (int i = 0; i < r->n; i++) {
        mbpi_op *op = &g->ops[i];
        if (r->mode[i] == 1) op->impl = on ? 2 : r->impl_full[i];
        else if (r->mode[i] == 2) {
            op->ip[0] = on ? r->ip0[i] : r->ip0_full[i];
            if (op->impl == 4) g->ops[op->prep.npad].ip[0] = on ? r->qip0[i] : r->qip0_full[i];
        }
    }
}

void mbpi_rowinv_counts(const mbpi_rowinv *r, int *nskip, int *nshort)
{
    *nskip = r->nskip;
    *nshort = r->nshort;
}
