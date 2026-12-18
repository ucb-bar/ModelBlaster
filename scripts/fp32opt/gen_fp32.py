#!/usr/bin/env python3
"""gen_fp32.py: generator for the fp32-opt curated FP32 RVV kernels (KernelBench L1, Saturn V256/D128).

    python3 scripts/fp32opt/gen_fp32.py            # rewrites the kernel files listed in FILES below

Ports the int8-perf lineage (mb_perf, dw-nhwc) techniques to the FP32 kernels of 4ca8fef:
  * register blocking: one loaded vector operand feeds up to 7 accumulators (OC lanes x 7 pixels for KxK conv and
    transposed conv, i.e. XNNPACK's 7x4v shape; pixel/column lanes x 7 rows for GEMM-shaped ops);
  * no relayout in the inner loop: one zero-padded (and, for stride > 1, phase-split) copy of the input per call, a
    tap-offset table, unit-stride vector loads only (Saturn V256D128 miscomputes large-stride vlse32 on FireSim);
  * transposed conv: polyphase decomposition (each output phase is a stride-1 correlation over the original input with
    its own tap subset), weights packed once per call into [tap][OC];
  * matmul family: packed A row blocks, B^T packed once for the transposed-B variants (scalar tiled transpose);
  * depthwise: lanes over output columns of one channel, unit-stride;
  * every kernel masks machine interrupts (mstatus.MIE) for its body: mitigation for the suspected Rocket
    mepc-after-vector-instruction bug (tracker C1136) behind FireSim-only wrong results; restored on exit.
Shapes the new paths do not cover fall back to the 4ca8fef code of the same file (kept verbatim as a static function).
"""
import os, re, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KD = os.path.join(ROOT, "kernels", "rvv")
BASE = "4ca8fef"
MAXP = 7
# variant knobs (set by --knob name=value); defaults = the committed kernels
KNOBS = {"conv_pix_min_ow": 1 << 30,   # conv2d / stride-1 conv_transpose2d: pixel-lane path when OW >= this
         "conv_pix_max_t": 1 << 30,     # ... only when the tap count (IC*KH*KW, or the phase's taps) is <= this
         "convt_flat_max_ow": 0,        # conv_transpose2d stride 1: OW < this -> flattened 7-pixel blocks
         "convt_wskew": 0,              # conv_transpose2d: packed-weight buffer offset (floats) vs its aligned base
         "convt_wcache": 0,             # conv_transpose2d: keep the packed weights across calls (same weight pointer
                                        # and shape) instead of re-packing per call
         "conv_nophase": 0,             # conv2d stride 2..4: plain padded copy (or none) + stride-S micro-kernels
         "conv_pix2_min_ow": 1 << 30,   # second pixel-lane window: OW in [min, max] and a multiple of the m4 lane
                                        # count (full vectors), regardless of taps
         "conv_pix2_max_ow": 0,
         "conv_flat_max_ow": 0,         # OC-lane conv path: OW < this -> pixel blocks of 7 flattened over (oh, ow)
                                        # (pixels given by pointer, blocks may span output rows)
         "conv_pix_outer": 0,           # OC-lane conv path: 1 = pixel block outer, OC blocks inner (input hot in L1)
         "pmax": 7,                     # register block (accumulators per loaded vector)
         "db": 0,                       # 1: inner loops unrolled by 2 with two loaded vectors (hides load latency)
         "lmul": 4,                     # LMUL of the conv / GEMM micro-kernels (8: pmax should be 3)
         "packb": 0,                    # GEMM: 1 = B column panels packed contiguous ([k][vl]) once per panel, A packed
                                        # once per call; panel-outer loop order
         "btpanel": 0,                  # packb path, matmul_tb / tatb: transpose B per column panel (no full B^T)
         "btvec": 0,                    # packb=2 transposed-B panel pack with vector loads + strided vector stores
         "pki": 0,                      # matmul_tb/tatb: panel-outer GEMM with the next B^T panel packed between row blocks
         "arow": 0,                     # GEMM packb path: 1 = A rows read in place through R row pointers (no A pack)
         "irqonly": 0,                  # 1: also emit sigmoid/swish/softplus = 4ca8fef + interrupt mask
         "first_mul": 0,                # GEMM micro-kernels: first k as vfmul when there is no bias (no splat init)
         "oc_segstore": 0,              # OC-lane conv micro-kernels: segment stores (P contiguous pixels per OC row)
         "act": 0,                      # 1: also emit the selu / leaky_relu rewrites
         "sm_chunk": 0,                 # softmax: >0 = per-chunk max/exp/sum while the chunk is cache-hot, chunks
                                        # rescaled by exp(m_c - M) / sum in the final pass (one fewer DRAM pass)
         "exp_magic": 0,                # softmax expf: round-to-nearest via the 1.5*2^23 magic add instead of vfcvt
                                        # pairs (bit-identical results under RNE)
         }
DB = 0

HDR = """/* source: curated */
/* algorithm: {algo} */
/* accuracy_class: numeric_drift */   /* fp32 accumulation reorder */
/* origin: fp32-opt (2026-12-17), generated by scripts/fp32opt/gen_fp32.py; edit the generator.
{desc} */
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>
"""


def orig(name):
    return subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:kernels/rvv/{name}"], capture_output=True, text=True,
                          check=True).stdout


def orig_as_static(name, op, new):
    """the 4ca8fef body of kernel_<op>, renamed to a static fallback (header comment stripped)."""
    t = orig(name)
    t = re.sub(rf"\bvoid\s+kernel_{op}\s*\(", f"static void {new}(", t)
    t = re.sub(rf"\bkernel_{op}\b", new, t)
    t = t.replace("f32m4", "f32@@4").replace("e32m4", "e32@@4").replace("float32m4_t", "float32@@4_t")   # protected from the LMUL rewrite (see lm())
    return f"/* ---- fallback: the 4ca8fef kernel ({name}), unchanged apart from its name ---- */\n" + t + "\n"


LM_FILES = ("rvv_conv2d_rvv_oc_blocked.c", "rvv_conv_transpose2d_rvv_oc_blocked.c", "rvv_matmul_direct.c",
            "rvv_matmul_ta_direct.c", "rvv_matmul_tb_direct.c", "rvv_matmul_tatb_direct.c", "rvv_bmm_direct.c")


def lm(text):
    """micro-kernel LMUL knob: rewrite the generated m4 code to m<lmul>, leaving the 4ca8fef fallback untouched"""
    L = KNOBS["lmul"]
    if L != 4:
        text = text.replace("f32m4", f"f32m{L}").replace("e32m4", f"e32m{L}").replace("float32m4_t", f"float32m{L}_t")
    return text.replace("f32@@4", "f32m4").replace("e32@@4", "e32m4").replace("float32@@4_t", "float32m4_t")


def irq(p):
    return f"""
/* machine-interrupt mask for the kernel body (C1136 mitigation; Zephyr runs this harness in M-mode) */
static inline unsigned long {p}_irq_off(void)
{{
    unsigned long s;
    __asm__ volatile("csrrc %0, mstatus, 8" : "=r"(s) : : "memory");
    return s;
}}
static inline void {p}_irq_on(unsigned long s)
{{
    if (s & 8UL) __asm__ volatile("csrs mstatus, 8" : : : "memory");
}}
"""


def SEGSTORE(P):
    """vssseg<P> stores of the P pixel accumulators (m4 split into four m1 parts of 8 OC lanes)."""
    if P < 2:
        return None
    lines = ["    if (opix == 1) {   /* segment stores: per 8-OC part, the P pixels of each OC row are contiguous */",
             "        size_t done = 0;"]
    for part in range(4):
        args = ", ".join(f"__riscv_vget_v_f32m4_f32m1(a{j}, {part})" for j in range(P))
        lines.append("        if (done < vl) { size_t n8 = vl - done < 8 ? vl - done : 8;")
        lines.append(f"            __riscv_vssseg{P}e32_v_f32m1x{P}(o + {part * 8} * (ocs / (ptrdiff_t)sizeof(float)), ocs, "
                     f"__riscv_vcreate_v_f32m1x{P}({args}), n8);")
        lines.append("            done += n8; }")
    lines.append("    } else {")
    return lines


def mk_oclane_s(p, P, S):
    """mk_oclane with pixel stride S (pixel i at x[i*S] + toff[t]; immediate offsets): stride-S conv without a
    phase-split input copy."""
    s = [f"static void {p}_mk{P}s{S}(const float *x, const int32_t *toff, int T, const float *w, ptrdiff_t wst,",
         f"                     size_t vl, const float *bias, float *o, ptrdiff_t opix, ptrdiff_t ocs)", "{",
         "    vfloat32m4_t a0 = bias ? __riscv_vle32_v_f32m4(bias, vl) : __riscv_vfmv_v_f_f32m4(0.0f, vl);"]
    for i in range(1, P):
        s.append(f"    vfloat32m4_t a{i} = a0;")
    s += loop2(P, lambda i, j: f"const float *xp{j} = x + toff[t + {i}]; vfloat32m4_t vw{j} = __riscv_vle32_v_f32m4(w + {i} * wst, vl);",
               lambda r, j, i: f"a{r} = __riscv_vfmacc_vf_f32m4(a{r}, xp{j}[{r * S}], vw{j}, vl);",
               lambda i: [f"w += {i} * wst;"])
    seg = SEGSTORE(P) if KNOBS["oc_segstore"] else None
    if seg:
        s += seg
    for i in range(P):
        s.append(f"    {'    ' if seg else ''}__riscv_vsse32_v_f32m4(o + {i} * opix, ocs, a{i}, vl);")
    if seg:
        s.append("    }")
    s.append("}\n")
    return "\n".join(s)


def mks_dispatch(p):
    s = [f"static void {p}_mks(int P, int S, const float *x, const int32_t *toff, int T, const float *w, ptrdiff_t wst,",
         f"                    size_t vl, const float *bias, float *o, ptrdiff_t opix, ptrdiff_t ocs)", "{",
         "    switch (S * 16 + P) {"]
    for S in range(1, 5):
        for P in range(1, MAXP + 1):
            fn = f"{p}_mk{P}" if S == 1 else f"{p}_mk{P}s{S}"
            s.append(f"    case {S * 16 + P}: {fn}(x, toff, T, w, wst, vl, bias, o, opix, ocs); break;")
    s += ["    default: break;", "    }", "}\n"]
    return "\n".join(s)


def mk_oclane(p, P):
    """P pixels x vl OC lanes (m4). x: pixel-0 base, pixel i at x[i] + toff[t]; w: tap-0 weights of this OC block,
    tap stride wst; output pixel i at o + i*opix, OC lanes strided by ocs bytes."""
    a = [f"a{i}" for i in range(P)]
    s = [f"static void {p}_mk{P}(const float *x, const int32_t *toff, int T, const float *w, ptrdiff_t wst,",
         f"                     size_t vl, const float *bias, float *o, ptrdiff_t opix, ptrdiff_t ocs)", "{",
         "    vfloat32m4_t a0 = bias ? __riscv_vle32_v_f32m4(bias, vl) : __riscv_vfmv_v_f_f32m4(0.0f, vl);"]
    for i in range(1, P):
        s.append(f"    vfloat32m4_t a{i} = a0;")
    s += loop2(P, lambda i, j: f"const float *xp{j} = x + toff[t + {i}]; vfloat32m4_t vw{j} = __riscv_vle32_v_f32m4(w + {i} * wst, vl);",
               lambda r, j, i: f"a{r} = __riscv_vfmacc_vf_f32m4(a{r}, xp{j}[{r}], vw{j}, vl);",
               lambda i: [f"w += {i} * wst;"])
    seg = SEGSTORE(P) if KNOBS["oc_segstore"] else None
    if seg:
        s += seg
    for i in range(P):
        s.append(f"    {'    ' if seg else ''}__riscv_vsse32_v_f32m4(o + {i} * opix, ocs, a{i}, vl);")
    if seg:
        s.append("    }")
    s.append("}\n")
    return "\n".join(s)


def loop2(nacc, load, fma, step, T="T", t="t"):
    """inner loop over t < T: load(i, j) -> C stmt loading operand j for iteration offset i; fma(r, j, i) -> stmt;
    step(i) -> pointer bump stmts after iteration offset i. DB=1 unrolls by 2 with two operand registers."""
    s = []
    if DB:
        s += [f"    int {t} = 0;", f"    for (; {t} + 1 < {T}; {t} += 2) {{"]
        s += ["        " + load(0, 0), "        " + load(1, 1)]
        s += ["        " + fma(r, 0, 0) for r in range(nacc)]
        s += ["        " + fma(r, 1, 1) for r in range(nacc)]
        s += ["        " + x for x in step(2)]
        s += ["    }", f"    if ({t} < {T}) {{", "        " + load(0, 0)]
        s += ["        " + fma(r, 0, 0) for r in range(nacc)]
        s += ["    }"]
    else:
        s += [f"    for (int {t} = 0; {t} < {T}; {t}++) {{", "        " + load(0, 0)]
        s += ["        " + fma(r, 0, 0) for r in range(nacc)]
        s += ["        " + x for x in step(1)]
        s += ["    }"]
    return s


def tk_rows(p, R):
    """pixel-lane conv: R output channels x vl output pixels of one row (m4, contiguous in the padded/phase-split
    copy). Per tap: one unit-stride input load feeds R vfmacc with the R contiguous IHWOC weights as scalars."""
    s = [f"static void {p}_tk{R}(const float *x, const int32_t *toff, int T, const float *w, ptrdiff_t wst, size_t vl,",
         f"                     const float *bias, float *o, ptrdiff_t ost)", "{"]
    for r in range(R):
        s.append(f"    vfloat32m4_t c{r} = __riscv_vfmv_v_f_f32m4(bias ? bias[{r}] : 0.0f, vl);")
    s += loop2(R, lambda i, j: f"vfloat32m4_t vx{j} = __riscv_vle32_v_f32m4(x + toff[t + {i}], vl);",
               lambda r, j, i: f"c{r} = __riscv_vfmacc_vf_f32m4(c{r}, w[{i} * wst + {r}], vx{j}, vl);",
               lambda i: [f"w += {i} * wst;"])
    for r in range(R):
        s.append(f"    __riscv_vse32_v_f32m4(o + {r} * ost, c{r}, vl);")
    s.append("}\n")
    s2 = [f"static void {p}_tk(int R, const float *x, const int32_t *toff, int T, const float *w, ptrdiff_t wst,",
          f"                   size_t vl, const float *bias, float *o, ptrdiff_t ost)", "{", "    switch (R) {"]
    for q in range(1, MAXP + 1):
        s2.append(f"    case {q}: {p}_tk{q}(x, toff, T, w, wst, vl, bias, o, ost); break;")
    s2 += ["    default: break;", "    }", "}\n"]
    return "\n".join(s) + ("\n".join(s2) if R == MAXP else "")


def mkg_oclane(p, P):
    """like mk_oclane but pixel i has its own input base xb[i] and output base ob[i] (blocks may span rows)."""
    s = [f"static void {p}_mg{P}(const float *const *xb, const int32_t *toff, int T, const float *w, ptrdiff_t wst,",
         f"                     size_t vl, const float *bias, float *const *ob, ptrdiff_t ocs)", "{"]
    for i in range(P):
        s.append(f"    const float *x{i} = xb[{i}];")
    s.append("    vfloat32m4_t a0 = bias ? __riscv_vle32_v_f32m4(bias, vl) : __riscv_vfmv_v_f_f32m4(0.0f, vl);")
    for i in range(1, P):
        s.append(f"    vfloat32m4_t a{i} = a0;")
    s += loop2(P, lambda i, j: f"const ptrdiff_t o{j} = toff[t + {i}]; vfloat32m4_t vw{j} = __riscv_vle32_v_f32m4(w + {i} * wst, vl);",
               lambda r, j, i: f"a{r} = __riscv_vfmacc_vf_f32m4(a{r}, x{r}[o{j}], vw{j}, vl);",
               lambda i: [f"w += {i} * wst;"])
    for i in range(P):
        s.append(f"    __riscv_vsse32_v_f32m4(ob[{i}], ocs, a{i}, vl);")
    s.append("}\n")
    if P == MAXP:
        s.append(f"static void {p}_mg(int P, const float *const *xb, const int32_t *toff, int T, const float *w, ptrdiff_t wst,")
        s.append(f"                   size_t vl, const float *bias, float *const *ob, ptrdiff_t ocs)\n{{\n    switch (P) {{")
        for q in range(1, MAXP + 1):
            s.append(f"    case {q}: {p}_mg{q}(xb, toff, T, w, wst, vl, bias, ob, ocs); break;")
        s.append("    default: break;\n    }\n}\n")
    return "\n".join(s)


def mk_dispatch_oclane(p):
    s = [f"static void {p}_mk(int P, const float *x, const int32_t *toff, int T, const float *w, ptrdiff_t wst,",
         f"                   size_t vl, const float *bias, float *o, ptrdiff_t opix, ptrdiff_t ocs)", "{",
         "    switch (P) {"]
    for P in range(1, MAXP + 1):
        s.append(f"    case {P}: {p}_mk{P}(x, toff, T, w, wst, vl, bias, o, opix, ocs); break;")
    s += ["    default: break;", "    }", "}\n"]
    return "\n".join(s)


def gk_rows(p, R):
    """R rows x vl column lanes (m4): c[r][j] = bias[r] + sum_k a[k*ast + r] * b[k*bst + j]."""
    s = [f"static void {p}_gk{R}(const float *a, ptrdiff_t ast, const float *b, ptrdiff_t bst, int K, size_t vl,",
         f"                     const float *bias, float *c, ptrdiff_t cst)", "{"]
    if KNOBS["first_mul"]:   # no bias: first k as vfmul (0 + x == x, bit-identical), saves R splats per call
        s.append("    " + " ".join(f"vfloat32m4_t c{r};" for r in range(R)))
        s.append("    if (!bias && K > 0) {")
        s.append("        vfloat32m4_t vb = __riscv_vle32_v_f32m4(b, vl);")
        for r in range(R):
            s.append(f"        c{r} = __riscv_vfmul_vf_f32m4(vb, a[{r}], vl);")
        s.append("        a += ast; b += bst; K--;")
        s.append("    } else {")
        for r in range(R):
            s.append(f"        c{r} = __riscv_vfmv_v_f_f32m4(bias ? bias[{r}] : 0.0f, vl);")
        s.append("    }")
    else:
        for r in range(R):
            s.append(f"    vfloat32m4_t c{r} = __riscv_vfmv_v_f_f32m4(bias ? bias[{r}] : 0.0f, vl);")
    s += loop2(R, lambda i, j: f"vfloat32m4_t vb{j} = __riscv_vle32_v_f32m4(b + {i} * bst, vl);",
               lambda r, j, i: f"c{r} = __riscv_vfmacc_vf_f32m4(c{r}, a[{i} * ast + {r}], vb{j}, vl);",
               lambda i: [f"a += {i} * ast;", f"b += {i} * bst;"], T="K", t="k")
    for r in range(R):
        s.append(f"    __riscv_vse32_v_f32m4(c + {r} * cst, c{r}, vl);")
    s.append("}\n")
    return "\n".join(s)


def gk_rowptr(p, R):
    """R rows x vl column lanes; A(m0+r, k) = a[r*ars + k*aks] read through R row pointers (no packing)."""
    s = [f"static void {p}_gr{R}(const float *a, ptrdiff_t ars, ptrdiff_t aks, const float *b, ptrdiff_t bst, int K,",
         f"                     size_t vl, const float *bias, float *c, ptrdiff_t cst)", "{"]
    for r in range(R):
        s.append(f"    const float *a{r} = a + {r} * ars;")
    if KNOBS["first_mul"]:
        s.append("    " + " ".join(f"vfloat32m4_t c{r};" for r in range(R)))
        s.append("    if (!bias && K > 0) {")
        s.append("        vfloat32m4_t vb = __riscv_vle32_v_f32m4(b, vl);")
        for r in range(R):
            s.append(f"        c{r} = __riscv_vfmul_vf_f32m4(vb, a{r}[0], vl);")
        s.append("        " + " ".join(f"a{r} += aks;" for r in range(R)) + " b += bst; K--;")
        s.append("    } else {")
        for r in range(R):
            s.append(f"        c{r} = __riscv_vfmv_v_f_f32m4(bias ? bias[{r}] : 0.0f, vl);")
        s.append("    }")
    else:
        for r in range(R):
            s.append(f"    vfloat32m4_t c{r} = __riscv_vfmv_v_f_f32m4(bias ? bias[{r}] : 0.0f, vl);")
    s += loop2(R, lambda i, j: f"vfloat32m4_t vb{j} = __riscv_vle32_v_f32m4(b + {i} * bst, vl);",
               lambda r, j, i: f"c{r} = __riscv_vfmacc_vf_f32m4(c{r}, a{r}[{i} * aks], vb{j}, vl);",
               lambda i: [f"a{r} += {i} * aks;" for r in range(R)] + [f"b += {i} * bst;"], T="K", t="k")
    for r in range(R):
        s.append(f"    __riscv_vse32_v_f32m4(c + {r} * cst, c{r}, vl);")
    s.append("}\n")
    return "\n".join(s)


def gemm_driver(p, apack_floats):
    s = [gk_rows(p, R) for R in range(1, MAXP + 1)]
    s.append(f"static float {p}_apack[{apack_floats}] __attribute__((aligned(64)));")
    s.append(f"""
/* C[m][n] = bias[m] + sum_k A(m,k) * B[k*ldb + n], A(m,k) = A[m*ars + k*aks]; rows in blocks of up to 7 (balanced),
 * columns in m4 chunks. A row blocks with ars != 1 are packed to [k][r] first. Returns 0 if a block does not fit. */
static int {p}_gemm(const float *A, ptrdiff_t ars, ptrdiff_t aks, const float *B, ptrdiff_t ldb, float *C,
                    ptrdiff_t ldc, int M, int K, int N, const float *bias)
{{
    if (ars != 1 && (long)K * {MAXP} > {apack_floats}) return 0;
    const int nb = (M + {MAXP - 1}) / {MAXP};
    int m0 = 0;
    for (int bi = 0; bi < nb; bi++) {{
        const int R = M / nb + (bi < M % nb ? 1 : 0);
        const float *a = A + (ptrdiff_t)m0 * ars;
        ptrdiff_t ast = aks;
        if (ars != 1) {{
            for (int r = 0; r < R; r++) {{
                const float *src = A + (ptrdiff_t)(m0 + r) * ars;
                float *dst = {p}_apack + r;
                for (int k = 0; k < K; k++) dst[(ptrdiff_t)k * R] = src[(ptrdiff_t)k * aks];
            }}
            a = {p}_apack; ast = R;
        }}
        const float *bb = bias ? bias + m0 : NULL;
        for (int n0 = 0; n0 < N; ) {{
            size_t vl = __riscv_vsetvl_e32m4((size_t)(N - n0));
            float *c = C + (ptrdiff_t)m0 * ldc + n0;
            const float *b = B + n0;
            switch (R) {{""")
    for R in range(1, MAXP + 1):
        s.append(f"            case {R}: {p}_gk{R}(a, ast, b, ldb, K, vl, bb, c, ldc); break;")
    s.append("""            default: break;
            }
            n0 += (int)vl;
        }
        m0 += R;
    }
    return 1;
}
""")
    if KNOBS["packb"]:
        AROW = KNOBS["arow"]
        s += [gk_rowptr(p, R) for R in range(1, MAXP + 1)]   # referenced by the (constant-folded) row-pointer branch
        s.append(f"""
#define {p.upper()}_AALL (1L << 20)
#define {p.upper()}_BPK (4096L * 64)
static float {p}_aall[{p.upper()}_AALL] __attribute__((aligned(64)));
static float {p}_bpk[{p.upper()}_BPK] __attribute__((aligned(64)));
/* packed variant: A row blocks packed once ([block][k][r]), then for each B column panel: copy the panel to a
 * contiguous [k][vl] buffer and run every row block over it (unit-stride, sequential B loads). */
static int {p}_gemm_pk(const float *A, ptrdiff_t ars, ptrdiff_t aks, const float *B, ptrdiff_t ldb, float *C,
                       ptrdiff_t ldc, int M, int K, int N, const float *bias, int btr)
{{
    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    if ((long)M * K > {p.upper()}_AALL || (long)K * (long)vlmax > {p.upper()}_BPK)
        return btr ? 0 : {p}_gemm(A, ars, aks, B, ldb, C, ldc, M, K, N, bias);
    const int nb = (M + {MAXP - 1}) / {MAXP};
    if (ars != 1 && !{AROW}) {{
        int m0 = 0;
        for (int bi = 0; bi < nb; bi++) {{
            const int R = M / nb + (bi < M % nb ? 1 : 0);
            for (int r = 0; r < R; r++) {{
                const float *src = A + (ptrdiff_t)(m0 + r) * ars;
                float *dst = {p}_aall + (ptrdiff_t)m0 * K + r;
                for (int k = 0; k < K; k++) dst[(ptrdiff_t)k * R] = src[(ptrdiff_t)k * aks];
            }}
            m0 += R;
        }}
    }}
    for (int n0 = 0; n0 < N; ) {{
        size_t vl = __riscv_vsetvl_e32m4((size_t)(N - n0));
        if (btr) {{   /* B stored [N][K]: transpose the panel's vl rows into the (cache-resident) [k][vl] buffer */
            for (int k0 = 0; k0 < K; k0 += 16) {{   /* 16-k tiles keep the touched panel lines L1-resident */
                const int k1 = k0 + 16 < K ? k0 + 16 : K;
                for (int j = 0; j < (int)vl; j++) {{
                    const float *row = B + (ptrdiff_t)(n0 + j) * ldb;
                    float *d = {p}_bpk + j;
                    for (int k = k0; k < k1; k++) d[(ptrdiff_t)k * vl] = row[k];
                }}
            }}
        }} else
            for (int k = 0; k < K; k++)
                __riscv_vse32_v_f32m4({p}_bpk + (ptrdiff_t)k * vl, __riscv_vle32_v_f32m4(B + (ptrdiff_t)k * ldb + n0, vl), vl);
        int m0 = 0;
        for (int bi = 0; bi < nb; bi++) {{
            const int R = M / nb + (bi < M % nb ? 1 : 0);
            const float *bb = bias ? bias + m0 : NULL;
            float *c = C + (ptrdiff_t)m0 * ldc + n0;
            if (ars != 1 && {AROW}) {{
                const float *a = A + (ptrdiff_t)m0 * ars;
                switch (R) {{""")
        for R in range(1, MAXP + 1):
            s.append(f"                case {R}: {p}_gr{R}(a, ars, aks, {p}_bpk, (ptrdiff_t)vl, K, vl, bb, c, ldc); break;")
        s.append(f"""                default: break;
                }}
                m0 += R;
                continue;
            }}
            const float *a = ars != 1 ? {p}_aall + (ptrdiff_t)m0 * K : A + (ptrdiff_t)m0 * ars;
            const ptrdiff_t ast = ars != 1 ? R : aks;
            switch (R) {{""")
        for R in range(1, MAXP + 1):
            s.append(f"            case {R}: {p}_gk{R}(a, ast, {p}_bpk, (ptrdiff_t)vl, K, vl, bb, c, ldc); break;")
        s.append("""            default: break;
            }
            m0 += R;
        }
        n0 += (int)vl;
    }
    return 1;
}
""")
        if KNOBS["pki"]:
            s.append(f"""
#define {p.upper()}_PKI (4096L * 64)
static float {p}_pki[2][{p.upper()}_PKI] __attribute__((aligned(64)));
/* B stored [N][K] (transposed operand): rows [j0, j1) of the column panel starting at n0 (width vl) -> buf[k][vl] */
static inline void {p}_pki_rows(const float *B, ptrdiff_t ldb, int K, int n0, size_t vl, int j0, int j1, float *buf)
{{
    for (int j = j0; j < j1; j++) {{
        const float *row = B + (ptrdiff_t)(n0 + j) * ldb;
        for (int k = 0; k < K; ) {{
            size_t kv = __riscv_vsetvl_e32m8((size_t)(K - k));
            __riscv_vsse32_v_f32m8(buf + (ptrdiff_t)k * vl + j, (ptrdiff_t)(vl * sizeof(float)),
                                   __riscv_vle32_v_f32m8(row + k, kv), kv);
            k += (int)kv;
        }}
    }}
}}
/* panel-outer GEMM for a transposed B: the next panel's transposition is interleaved with the current panel's row
 * blocks (the strided stores overlap the FMAs instead of running as a separate pass) */
static int {p}_gemm_pki(const float *A, ptrdiff_t ars, ptrdiff_t aks, const float *B, ptrdiff_t ldb, float *C,
                        ptrdiff_t ldc, int M, int K, int N, const float *bias)
{{
    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    if ((long)K * (long)vlmax > {p.upper()}_PKI) return 0;
    const int nb = (M + {MAXP - 1}) / {MAXP};
    size_t vl = __riscv_vsetvl_e32m4((size_t)N);
    {p}_pki_rows(B, ldb, K, 0, vl, 0, (int)vl, {p}_pki[0]);
    int cur = 0;
    for (int n0 = 0; n0 < N; ) {{
        const int n1 = n0 + (int)vl;
        const size_t vln = n1 < N ? __riscv_vsetvl_e32m4((size_t)(N - n1)) : 0;
        const float *pb = {p}_pki[cur];
        float *nbuf = {p}_pki[cur ^ 1];
        int m0 = 0;
        for (int bi = 0; bi < nb; bi++) {{
            const int R = M / nb + (bi < M % nb ? 1 : 0);
            if (vln) {{
                const int j0 = (int)((long)bi * (long)vln / nb), j1 = (int)((long)(bi + 1) * (long)vln / nb);
                {p}_pki_rows(B, ldb, K, n1, vln, j0, j1, nbuf);
            }}
            const float *a = A + (ptrdiff_t)m0 * ars;
            const float *bb = bias ? bias + m0 : NULL;
            float *c = C + (ptrdiff_t)m0 * ldc + n0;
            if (ars != 1) {{
                switch (R) {{""")
            for R in range(1, MAXP + 1):
                s.append(f"                case {R}: {p}_gr{R}(a, ars, aks, pb, (ptrdiff_t)vl, K, vl, bb, c, ldc); break;")
            s.append("""                default: break;
                }
            } else {
                switch (R) {""")
            for R in range(1, MAXP + 1):
                s.append(f"                case {R}: {p}_gk{R}(a, aks, pb, (ptrdiff_t)vl, K, vl, bb, c, ldc); break;")
            s.append("""                default: break;
                }
            }
            m0 += R;
        }
        n0 = n1; vl = vln; cur ^= 1;
    }
    return 1;
}
""")
        if KNOBS["packb"] == 2:
            if KNOBS["btvec"] == 2:   # scalar 4x4 register-block transpose (contiguous 4-float panel writes)
                BTPACK = """            int j = 0;
            for (; j + 4 <= (int)vl; j += 4) {
                const float *r0 = B + (ptrdiff_t)(n0 + j) * ldb, *r1 = r0 + ldb, *r2 = r1 + ldb, *r3 = r2 + ldb;
                float *d = pb + j;
                int k = 0;
                for (; k + 4 <= K; k += 4) {
                    const float a0 = r0[k], a1 = r0[k + 1], a2 = r0[k + 2], a3 = r0[k + 3];
                    const float b0 = r1[k], b1 = r1[k + 1], b2 = r1[k + 2], b3 = r1[k + 3];
                    const float c0 = r2[k], c1 = r2[k + 1], c2 = r2[k + 2], c3 = r2[k + 3];
                    const float e0 = r3[k], e1 = r3[k + 1], e2 = r3[k + 2], e3 = r3[k + 3];
                    float *d0 = d + (ptrdiff_t)k * vl;
                    d0[0] = a0; d0[1] = b0; d0[2] = c0; d0[3] = e0; d0 += vl;
                    d0[0] = a1; d0[1] = b1; d0[2] = c1; d0[3] = e1; d0 += vl;
                    d0[0] = a2; d0[1] = b2; d0[2] = c2; d0[3] = e2; d0 += vl;
                    d0[0] = a3; d0[1] = b3; d0[2] = c3; d0[3] = e3;
                }
                for (; k < K; k++) {
                    float *d0 = d + (ptrdiff_t)k * vl;
                    d0[0] = r0[k]; d0[1] = r1[k]; d0[2] = r2[k]; d0[3] = r3[k];
                }
            }
            for (; j < (int)vl; j++) {
                const float *row = B + (ptrdiff_t)(n0 + j) * ldb;
                for (int k = 0; k < K; k++) pb[(ptrdiff_t)k * vl + j] = row[k];
            }"""
            elif KNOBS["btvec"]:   # unit-stride vector row loads + one strided vector store per row segment
                BTPACK = """            for (int j = 0; j < (int)vl; j++) {
                const float *row = B + (ptrdiff_t)(n0 + j) * ldb;
                for (int k = 0; k < K; ) {
                    size_t kv = __riscv_vsetvl_e32m8((size_t)(K - k));
                    __riscv_vsse32_v_f32m8(pb + (ptrdiff_t)k * vl + j, (ptrdiff_t)(vl * sizeof(float)),
                                           __riscv_vle32_v_f32m8(row + k, kv), kv);
                    k += (int)kv;
                }
            }"""
            else:
                BTPACK = """            for (int k0 = 0; k0 < K; k0 += 16) {
                const int k1 = k0 + 16 < K ? k0 + 16 : K;
                for (int j = 0; j < (int)vl; j++) {
                    const float *row = B + (ptrdiff_t)(n0 + j) * ldb;
                    for (int k = k0; k < k1; k++) pb[(ptrdiff_t)k * vl + j] = row[k];
                }
            }"""
            s.append(f"""
#define {p.upper()}_BPA (1L << 20)
static float {p}_bpa[{p.upper()}_BPA] __attribute__((aligned(64)));
/* pack-all variant: every B column panel packed once ([panel][k][vl], panel n0 at n0*K), then row blocks outer
 * (the block's A rows stay L1-resident across panels), panels inner. */
static int {p}_gemm_pa(const float *A, ptrdiff_t ars, ptrdiff_t aks, const float *B, ptrdiff_t ldb, float *C,
                       ptrdiff_t ldc, int M, int K, int N, const float *bias, int btr)
{{
    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    if ((long)K * (long)(N + (long)vlmax) > {p.upper()}_BPA) return {p}_gemm_pk(A, ars, aks, B, ldb, C, ldc, M, K, N, bias, btr);
    for (int n0 = 0; n0 < N; ) {{
        size_t vl = __riscv_vsetvl_e32m4((size_t)(N - n0));
        float *pb = {p}_bpa + (ptrdiff_t)n0 * K;
        if (btr) {{
{BTPACK}
        }} else
            for (int k = 0; k < K; k++)
                __riscv_vse32_v_f32m4(pb + (ptrdiff_t)k * vl, __riscv_vle32_v_f32m4(B + (ptrdiff_t)k * ldb + n0, vl), vl);
        n0 += (int)vl;
    }}
    const int nb = (M + {MAXP - 1}) / {MAXP};
    int m0 = 0;
    for (int bi = 0; bi < nb; bi++) {{
        const int R = M / nb + (bi < M % nb ? 1 : 0);
        const float *a = A + (ptrdiff_t)m0 * ars;
        const float *bb = bias ? bias + m0 : NULL;
        for (int n0 = 0; n0 < N; ) {{
            size_t vl = __riscv_vsetvl_e32m4((size_t)(N - n0));
            const float *pb = {p}_bpa + (ptrdiff_t)n0 * K;
            float *c = C + (ptrdiff_t)m0 * ldc + n0;
            if (ars != 1) {{
                switch (R) {{""")
            for R in range(1, MAXP + 1):
                s.append(f"                case {R}: {p}_gr{R}(a, ars, aks, pb, (ptrdiff_t)vl, K, vl, bb, c, ldc); break;")
            s.append("""                default: break;
                }
            } else {
                switch (R) {""")
            for R in range(1, MAXP + 1):
                s.append(f"                case {R}: {p}_gk{R}(a, aks, pb, (ptrdiff_t)vl, K, vl, bb, c, ldc); break;")
            s.append("""                default: break;
                }
            }
            n0 += (int)vl;
        }
        m0 += R;
    }
    return 1;
}
""")
    return "\n".join(s)


def pixel_blocks():
    return f"""
#define FP32OPT_PMAX {MAXP}
""" + """
/* split n pixels into ceil(n/PMAX) balanced blocks: block b has n/nb (+1 for the first n%nb) pixels */
#define FP32OPT_BLOCKS(n_, BODY)                                         \\
    do {                                                                \\
        const int nb_ = ((n_) + FP32OPT_PMAX - 1) / FP32OPT_PMAX;        \\
        int u0 = 0;                                                     \\
        for (int b_ = 0; b_ < nb_; b_++) {                              \\
            const int P = (n_) / nb_ + (b_ < (n_) % nb_ ? 1 : 0);         \\
            BODY;                                                       \\
            u0 += P;                                                    \\
        }                                                               \\
    } while (0)
"""


def zero_fill(p):
    return f"""
static void {p}_zero(float *d, long n)
{{
    vfloat32m8_t z = __riscv_vfmv_v_f_f32m8(0.0f, __riscv_vsetvlmax_e32m8());
    for (long i = 0; i < n; ) {{
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        __riscv_vse32_v_f32m8(d + i, z, vl);
        i += (long)vl;
    }}
}}
static void {p}_copy(float *d, const float *s, long n)
{{
    for (long i = 0; i < n; ) {{
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        __riscv_vse32_v_f32m8(d + i, __riscv_vle32_v_f32m8(s + i, vl), vl);
        i += (long)vl;
    }}
}}
/* one zero-padded, phase-split plane: dst[ihp][s][j] = src[ihp-PH][j*SW+s-PW] (0 outside), row pitch SW*Jw */
static void {p}_pad_plane(float *dst, const float *src, int IH, int IW, int PH, int PW, int SW, int IHp, int Jw)
{{
    const int rp = SW * Jw;
    for (int ihp = 0; ihp < IHp; ihp++) {{
        float *d = dst + (long)ihp * rp;
        const int ih = ihp - PH;
        if (ih < 0 || ih >= IH) {{ {p}_zero(d, rp); continue; }}
        const float *s = src + (long)ih * IW;
        if (SW == 1) {{
            {p}_zero(d, PW);
            {p}_copy(d + PW, s, IW);
            {p}_zero(d + PW + IW, rp - PW - IW);
        }} else {{
            for (int ph = 0; ph < SW; ph++)
                for (int j = 0; j < Jw; j++) {{
                    const int c = j * SW + ph - PW;
                    d[ph * Jw + j] = (c >= 0 && c < IW) ? s[c] : 0.0f;
                }}
        }}
    }}
}}
"""


# --------------------------------------------------------------------------------------------------------- conv2d
def gen_conv2d():
    p = "mbc2"
    desc = """ * conv2d, NCHW input/output, weights IHWOC ([IC][KH][KW][OC], OC contiguous; MODELBLASTER_RVV_IHWOC_WEIGHTS=1).
 * 1x1 stride 1 unpadded: GEMM, lanes = output pixels (m4), 7 output channels per pass (weights as scalars),
 *   contiguous stores.
 * Otherwise: one zero-padded, phase-split copy of the input (skipped when unpadded and stride 1), a tap-offset table,
 *   then lanes = output channels (m4, unit-stride IHWOC weight loads) x up to 7 output pixels of one row
 *   (input pixels as scalars; 7 vfmacc per weight load), OC lanes stored with one strided store per pixel.
 * Same accumulation per output element as before except the order (bias, then taps in (ic, kh, kw) order)."""
    out = [HDR.format(algo="rvv_oc_blocked", desc=desc), irq(p), pixel_blocks(), zero_fill(p)]
    out += [mk_oclane(p, P) for P in range(1, MAXP + 1)]
    out.append(mk_dispatch_oclane(p))
    out += [tk_rows(p, R) for R in range(1, MAXP + 1)]
    out += [mkg_oclane(p, P) for P in range(1, MAXP + 1)]
    out += [mk_oclane_s(p, P, S) for S in range(2, 5) for P in range(1, MAXP + 1)]
    out.append(mks_dispatch(p))
    out.append(gemm_driver(p, 7 * 4096))
    out.append(orig_as_static("rvv_conv2d_rvv_oc_blocked.c", "conv2d", f"{p}_orig"))
    out.append(f"""
#define {p.upper()}_XBUF (1L << 20)      /* floats: padded input copy (4 MB) */
#define {p.upper()}_TMAX 65536           /* taps */
#define {p.upper()}_PIXMIN {KNOBS["conv_pix_min_ow"]}   /* OW threshold of the pixel-lane path */
#define {p.upper()}_PIXMAXT {KNOBS["conv_pix_max_t"]}   /* ... and at most this many taps */
#define {p.upper()}_PIXMIN2 {KNOBS["conv_pix2_min_ow"]}   /* or: OW in [PIXMIN2, PIXMAX2], a multiple of the m4 lane count, any taps */
#define {p.upper()}_PIXMAX2 {KNOBS["conv_pix2_max_ow"]}
#define {p.upper()}_NOPHASE {KNOBS["conv_nophase"]}   /* stride 2..4: no phase-split copy, strided pixel offsets */
#define {p.upper()}_FLATMAX {KNOBS["conv_flat_max_ow"]}   /* OW below which pixel blocks span rows */
#define {p.upper()}_PIXOUTER {KNOBS["conv_pix_outer"]}   /* pixel block outer, OC blocks inner */
static float {p}_x[{p.upper()}_XBUF] __attribute__((aligned(64)));
static int32_t {p}_toff[{p.upper()}_TMAX];

void kernel_conv2d(const float *input, const float *weight, const float *bias,
                   float *output,
                   int N, int IC, int IH, int IW, int OC,
                   int KH, int KW, int SH, int SW, int PH, int PW,
                   int DH, int DW)
{{
    const int OH = (IH + 2*PH - DH*(KH-1) - 1) / SH + 1;
    const int OW = (IW + 2*PW - DW*(KW-1) - 1) / SW + 1;
    const unsigned long irq = {p}_irq_off();
    const long P1 = (long)OH * OW;
    if (KH == 1 && KW == 1 && SH == 1 && SW == 1 && PH == 0 && PW == 0) {{
        /* pointwise: out[n][oc][p] = bias[oc] + sum_ic w[ic*OC+oc] * in[n][ic][p] */
        int ok = 1;
        for (int n = 0; n < N && ok; n++)
            ok = {p}_gemm(weight, 1, OC, input + (long)n * IC * P1, P1, output + (long)n * OC * P1, P1,
                          OC, IC, (int)P1, bias);
        if (ok) {{ {p}_irq_on(irq); return; }}
    }}
    /* PS = pixel stride in the input copy: 1 = phase-split layout (or stride 1); SW (2..4) = plain padded rows,
     * stride handled by the micro-kernel's immediate offsets (no phase split) */
    const int PS = ({p.upper()}_NOPHASE && SW >= 2 && SW <= 4) ? SW : 1;
    const int SWc = PS > 1 ? 1 : SW;       /* stride of the copy's layout */
    const int direct = (PH == 0 && PW == 0 && SWc == 1);
    const int IHp = IH + 2*PH, IWp = IW + 2*PW;
    const int Jw = direct ? IW : (IWp + SWc - 1) / SWc;
    const int rp = direct ? IW : SWc * Jw;
    const long plane = (long)(direct ? IH : IHp) * rp;
    const long T = (long)IC * KH * KW;
    if (T > {p.upper()}_TMAX || (!direct && (long)IC * plane > {p.upper()}_XBUF)) {{
        {p}_orig(input, weight, bias, output, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW, DH, DW);
        {p}_irq_on(irq);
        return;
    }}
    {{
        int t = 0;
        for (int ic = 0; ic < IC; ic++)
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++, t++) {{
                    const int c = kw * DW;
                    {p}_toff[t] = (int32_t)((long)ic * plane + (long)kh * DH * rp + (c % SWc) * Jw + c / SWc);
                }}
    }}
    const ptrdiff_t ocs = (ptrdiff_t)P1 * (ptrdiff_t)sizeof(float);
    for (int n = 0; n < N; n++) {{
        const float *X;
        if (direct) X = input + (long)n * IC * IH * IW;
        else {{
            for (int ic = 0; ic < IC; ic++)
                {p}_pad_plane({p}_x + (long)ic * plane, input + ((long)n * IC + ic) * IH * IW, IH, IW, PH, PW, SWc,
                              IHp, Jw);
            X = {p}_x;
        }}
        if (PS == 1 && ((OW >= {p.upper()}_PIXMIN && T <= {p.upper()}_PIXMAXT) ||
                        (OW >= {p.upper()}_PIXMIN2 && OW <= {p.upper()}_PIXMAX2 && OW % (int)__riscv_vsetvlmax_e32m4() == 0))) {{
            /* pixel lanes x up to 7 output channels, contiguous stores */
            for (int oh = 0; oh < OH; oh++) {{
                const float *xr = X + (long)oh * SH * rp;
                float *orow = output + (long)n * OC * P1 + (long)oh * OW;
                FP32OPT_BLOCKS(OC, {{
                    for (int ow0 = 0; ow0 < OW; ) {{
                        size_t vl = __riscv_vsetvl_e32m4((size_t)(OW - ow0));
                        {p}_tk(P, xr + ow0, {p}_toff, (int)T, weight + u0, OC, vl, bias ? bias + u0 : NULL,
                               orow + (long)u0 * P1 + ow0, P1);
                        ow0 += (int)vl;
                    }}
                }});
            }}
            continue;
        }}
        if (OW < {p.upper()}_FLATMAX) {{
            /* small rows: pixel blocks of up to PMAX over the flattened (oh, ow) plane */
            const float *xb[FP32OPT_PMAX];
            float *ob[FP32OPT_PMAX];
            for (int oc0 = 0; oc0 < OC; ) {{
                size_t vl = __riscv_vsetvl_e32m4((size_t)(OC - oc0));
                float *oc_base = output + ((long)n * OC + oc0) * P1;
                FP32OPT_BLOCKS((int)P1, {{
                    for (int i = 0; i < P; i++) {{
                        const int q = u0 + i;
                        xb[i] = X + (long)(q / OW) * SH * rp + (long)(q % OW) * PS;
                        ob[i] = oc_base + q;
                    }}
                    {p}_mg(P, xb, {p}_toff, (int)T, weight + oc0, OC, vl, bias ? bias + oc0 : NULL, ob, ocs);
                }});
                oc0 += (int)vl;
            }}
            continue;
        }}
        for (int oh = 0; oh < OH; oh++) {{
            const float *xr = X + (long)oh * SH * rp;
            if ({p.upper()}_PIXOUTER) {{
                FP32OPT_BLOCKS(OW, {{
                    for (int oc0 = 0; oc0 < OC; ) {{
                        size_t vl = __riscv_vsetvl_e32m4((size_t)(OC - oc0));
                        {p}_mks(P, PS, xr + (long)u0 * PS, {p}_toff, (int)T, weight + oc0, OC, vl, bias ? bias + oc0 : NULL,
                               output + ((long)n * OC + oc0) * P1 + (long)oh * OW + u0, 1, ocs);
                        oc0 += (int)vl;
                    }}
                }});
                continue;
            }}
            for (int oc0 = 0; oc0 < OC; ) {{
                size_t vl = __riscv_vsetvl_e32m4((size_t)(OC - oc0));
                float *orow = output + ((long)n * OC + oc0) * P1 + (long)oh * OW;
                FP32OPT_BLOCKS(OW, {p}_mks(P, PS, xr + (long)u0 * PS, {p}_toff, (int)T, weight + oc0, OC, vl,
                                           bias ? bias + oc0 : NULL, orow + u0, 1, ocs));
                oc0 += (int)vl;
            }}
        }}
    }}
    {p}_irq_on(irq);
}}
""")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------- conv_transpose2d
def gen_convt():
    p = "mbct"
    desc = """ * conv_transpose2d (groups 1), NCHW, weights [OC][KH][KW][IC] (the pipeline's perm of [IC][OC][KH][KW]).
 * Polyphase gather form: output (oh, ow) with oh = a*SH + ph, ow = u*SW + pw receives the taps (ic, kh, kw) with
 *   (ph + PH - kh*DH) % SH == 0 and (pw + PW - kw*DW) % SW == 0, from input (a + qh, u + qw). Each (ph, pw) phase is a
 *   stride-1 correlation over one zero-padded copy of the input with its own tap list, so stride 1 has one phase.
 *   Weights are packed once per call into [tap][OC] in phase order (every tap belongs to exactly one phase).
 * Lanes = output channels (m4) x up to 7 output pixels of one phase in one row (7 vfmacc per weight load).
 * groups > 1 run the 4ca8fef kernel."""
    out = [HDR.format(algo="rvv_oc_blocked", desc=desc), irq(p), pixel_blocks(), zero_fill(p)]
    out += [mk_oclane(p, P) for P in range(1, MAXP + 1)]
    out.append(mk_dispatch_oclane(p))
    out += [tk_rows(p, R) for R in range(1, MAXP + 1)]
    out += [mkg_oclane(p, P) for P in range(1, MAXP + 1)]
    out.append(orig_as_static("rvv_conv_transpose2d_rvv_oc_blocked.c", "conv_transpose2d", f"{p}_orig"))
    out.append(f"""
#define {p.upper()}_XBUF (1L << 20)      /* floats: padded input copy (4 MB) */
#define {p.upper()}_WBUF (1L << 19)      /* floats: packed weights (2 MB) */
#define {p.upper()}_TMAX 65536
#define {p.upper()}_PHMAX 64
#define {p.upper()}_FLATMAX {KNOBS["convt_flat_max_ow"]}   /* stride-1 OW below which pixel blocks span rows */
#define {p.upper()}_PIXMIN {KNOBS["conv_pix_min_ow"]}   /* OW threshold of the pixel-lane path (stride 1) */
#define {p.upper()}_PIXMAXT {KNOBS["conv_pix_max_t"]}   /* ... and at most this many taps */
#define {p.upper()}_PIXMIN2 {KNOBS["conv_pix2_min_ow"]}   /* or: OW in [PIXMIN2, PIXMAX2], a multiple of the m4 lane count, any taps */
#define {p.upper()}_PIXMAX2 {KNOBS["conv_pix2_max_ow"]}
static float {p}_x[{p.upper()}_XBUF] __attribute__((aligned(64)));
static float {p}_wbuf[{p.upper()}_WBUF + {KNOBS["convt_wskew"]}] __attribute__((aligned(64)));
#define {p}_w ({p}_wbuf + {KNOBS["convt_wskew"]})   /* skew (floats) of the packed weights vs the input copy */
static int32_t {p}_toff[{p.upper()}_TMAX];
static int32_t {p}_tmap[{p.upper()}_TMAX];
static int {p}_seg0[{p.upper()}_PHMAX], {p}_segn[{p.upper()}_PHMAX];

static inline int {p}_mod(int x, int m) {{ int r = x % m; return r < 0 ? r + m : r; }}

void kernel_conv_transpose2d(const float *input, const float *weight,
                             const float *bias, float *output,
                             int N, int IC, int IH, int IW,
                             int OC, int OH, int OW,
                             int KH, int KW, int SH, int SW,
                             int PH, int PW, int DH, int DW, int G)
{{
    const unsigned long irq = {p}_irq_off();
    /* quotient ranges of the tap offsets over all phases */
    int qh0 = 1 << 30, qh1 = -(1 << 30), qw0 = 1 << 30, qw1 = -(1 << 30);
    for (int ph = 0; ph < SH; ph++)
        for (int kh = 0; kh < KH; kh++) {{
            const int v = ph + PH - kh * DH;
            if ({p}_mod(v, SH)) continue;
            if (v / SH < qh0) qh0 = v / SH;
            if (v / SH > qh1) qh1 = v / SH;
        }}
    for (int pw = 0; pw < SW; pw++)
        for (int kw = 0; kw < KW; kw++) {{
            const int v = pw + PW - kw * DW;
            if ({p}_mod(v, SW)) continue;
            if (v / SW < qw0) qw0 = v / SW;
            if (v / SW > qw1) qw1 = v / SW;
        }}
    const int Qh = qh0 < 0 ? -qh0 : 0, Qw = qw0 < 0 ? -qw0 : 0;
    int IHp = (OH - 1) / SH + qh1 + 1; if (IHp < IH) IHp = IH; IHp += Qh;
    int IWp = (OW - 1) / SW + qw1 + 1; if (IWp < IW) IWp = IW; IWp += Qw;
    const long plane = (long)IHp * IWp;
    const long T = (long)IC * KH * KW;
    if (G != 1 || SH * SW > {p.upper()}_PHMAX || T > {p.upper()}_TMAX || T * OC > {p.upper()}_WBUF ||
        (long)IC * plane > {p.upper()}_XBUF || qh1 < qh0 || qw1 < qw0) {{
        {p}_orig(input, weight, bias, output, N, IC, IH, IW, OC, OH, OW, KH, KW, SH, SW, PH, PW, DH, DW, G);
        {p}_irq_on(irq);
        return;
    }}
    /* tap lists and packed weights, phase by phase (with convt_wcache: done once per weight tensor and shape, like
     * XNNPACK's packing at load time; the weights are constant model data) */
    static const float *{p}_cw; static int {p}_cdim[12]; static int {p}_cvalid;
    const int cdim[12] = {{IC, OC, KH, KW, SH, SW, PH, PW, DH, DW, OH, OW}};
    int same = {KNOBS["convt_wcache"]} && {p}_cvalid && {p}_cw == weight;
    for (int i = 0; same && i < 12; i++) same = ({p}_cdim[i] == cdim[i]);
    if (!same) {{
        int t = 0;
        for (int ph = 0; ph < SH; ph++)
            for (int pw = 0; pw < SW; pw++) {{
                {p}_seg0[ph * SW + pw] = t;
                for (int ic = 0; ic < IC; ic++)
                    for (int kh = 0; kh < KH; kh++) {{
                        const int vh = ph + PH - kh * DH;
                        if ({p}_mod(vh, SH)) continue;
                        for (int kw = 0; kw < KW; kw++) {{
                            const int vw = pw + PW - kw * DW;
                            if ({p}_mod(vw, SW)) continue;
                            {p}_toff[t] = (int32_t)((long)ic * plane + (long)(vh / SH + Qh) * IWp + vw / SW + Qw);
                            {p}_tmap[((long)ic * KH + kh) * KW + kw] = t;
                            t++;
                        }}
                    }}
                {p}_segn[ph * SW + pw] = t - {p}_seg0[ph * SW + pw];
            }}
        /* pack weights [OC][KH][KW][IC] -> [tap][OC] in 16-OC tiles: 16 sequential IC streams in, 64 B lines out */
        for (int oc0 = 0; oc0 < OC; oc0 += 16) {{
            const int oc1 = oc0 + 16 < OC ? oc0 + 16 : OC;
            for (int kh = 0; kh < KH; kh++)
                for (int kw = 0; kw < KW; kw++)
                    for (int ic = 0; ic < IC; ic++) {{
                        float *dst = {p}_w + (long){p}_tmap[((long)ic * KH + kh) * KW + kw] * OC;
                        const float *src = weight + ((long)kh * KW + kw) * IC + ic;
                        for (int oc = oc0; oc < oc1; oc++) dst[oc] = src[(long)oc * KH * KW * IC];
                    }}
        }}
        {p}_cw = weight; for (int i = 0; i < 12; i++) {p}_cdim[i] = cdim[i]; {p}_cvalid = 1;
    }}
    const long P1 = (long)OH * OW;
    const ptrdiff_t ocs = (ptrdiff_t)P1 * (ptrdiff_t)sizeof(float);
    for (int n = 0; n < N; n++) {{
        for (int ic = 0; ic < IC; ic++) {{
            float *d = {p}_x + (long)ic * plane;
            {p}_zero(d, (long)Qh * IWp);
            for (int ih = 0; ih < IH; ih++) {{
                float *r = d + (long)(ih + Qh) * IWp;
                {p}_zero(r, Qw);
                {p}_copy(r + Qw, input + (((long)n * IC + ic) * IH + ih) * IW, IW);
                {p}_zero(r + Qw + IW, IWp - Qw - IW);
            }}
            {p}_zero(d + (long)(IH + Qh) * IWp, (long)(IHp - IH - Qh) * IWp);
        }}
        if (SH == 1 && SW == 1 && OW < {p.upper()}_FLATMAX) {{
            /* small rows, stride 1: pixel blocks of up to PMAX over the flattened (oh, ow) plane */
            const float *xb[FP32OPT_PMAX];
            float *ob[FP32OPT_PMAX];
            const int sn = {p}_segn[0];
            for (int oc0 = 0; oc0 < OC; ) {{
                size_t vl = __riscv_vsetvl_e32m4((size_t)(OC - oc0));
                float *oc_base = output + ((long)n * OC + oc0) * P1;
                FP32OPT_BLOCKS((int)P1, {{
                    for (int i = 0; i < P; i++) {{
                        const int q = u0 + i;
                        xb[i] = {p}_x + (long)(q / OW) * IWp + (q % OW);
                        ob[i] = oc_base + q;
                    }}
                    {p}_mg(P, xb, {p}_toff, sn, {p}_w + oc0, OC, vl, bias ? bias + oc0 : NULL, ob, ocs);
                }});
                oc0 += (int)vl;
            }}
            continue;
        }}
        for (int oh = 0; oh < OH; oh++) {{
            const int ph = oh % SH, a = oh / SH;
            const float *xr = {p}_x + (long)a * IWp;
            if (SW == 1 && ((OW >= {p.upper()}_PIXMIN && {p}_segn[ph * SW] <= {p.upper()}_PIXMAXT) ||
                            (OW >= {p.upper()}_PIXMIN2 && OW <= {p.upper()}_PIXMAX2 && OW % (int)__riscv_vsetvlmax_e32m4() == 0))) {{
                const int s0 = {p}_seg0[ph * SW], sn = {p}_segn[ph * SW];
                float *orow = output + (long)n * OC * P1 + (long)oh * OW;
                FP32OPT_BLOCKS(OC, {{
                    for (int ow0 = 0; ow0 < OW; ) {{
                        size_t vl = __riscv_vsetvl_e32m4((size_t)(OW - ow0));
                        {p}_tk(P, xr + ow0, {p}_toff + s0, sn, {p}_w + (long)s0 * OC + u0, OC, vl,
                               bias ? bias + u0 : NULL, orow + (long)u0 * P1 + ow0, P1);
                        ow0 += (int)vl;
                    }}
                }});
                continue;
            }}
            for (int pw = 0; pw < SW && pw < OW; pw++) {{
                const int U = (OW - pw + SW - 1) / SW;
                const int s0 = {p}_seg0[ph * SW + pw], sn = {p}_segn[ph * SW + pw];
                for (int oc0 = 0; oc0 < OC; ) {{
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(OC - oc0));
                    float *orow = output + ((long)n * OC + oc0) * P1 + (long)oh * OW + pw;
                    FP32OPT_BLOCKS(U, {p}_mk(P, xr + u0, {p}_toff + s0, sn, {p}_w + (long)s0 * OC + oc0, OC, vl,
                                             bias ? bias + oc0 : NULL, orow + (long)u0 * SW, SW, ocs));
                    oc0 += (int)vl;
                }}
            }}
        }}
    }}
    {p}_irq_on(irq);
}}
""")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------------- depthwise
def gen_dw():
    p = "mbdw"
    desc = """ * depthwise conv2d, NCHW, weights IHWOC ([KH][KW][C]). Per channel: zero-padded, phase-split copy of the plane
 * (skipped when unpadded and stride 1); lanes = output columns of one row (m8), one unit-stride load + one vfmacc per
 * tap (weight as a scalar). No strided vector access (the 4ca8fef kernel's channel-strided vlse32 miscomputes on
 * FireSim). Accumulation per output: bias, then taps in (kh, kw) order, as before."""
    out = [HDR.format(algo="rvv_oc_blocked", desc=desc), irq(p), zero_fill(p)]
    out.append(orig_as_static("rvv_conv2d_dw_rvv_oc_blocked.c", "conv2d_dw", f"{p}_orig"))
    out.append(f"""
#define {p.upper()}_XBUF (1L << 18)      /* floats: one padded channel plane (1 MB) */
#define {p.upper()}_TMAX 256
static float {p}_x[{p.upper()}_XBUF] __attribute__((aligned(64)));

void kernel_conv2d_dw(const float *input, const float *weight, const float *bias,
                      float *output,
                      int N, int C, int IH, int IW,
                      int KH, int KW, int SH, int SW, int PH, int PW)
{{
    const int OH = (IH + 2*PH - KH) / SH + 1;
    const int OW = (IW + 2*PW - KW) / SW + 1;
    const unsigned long irq = {p}_irq_off();
    const int direct = (PH == 0 && PW == 0 && SW == 1);
    const int IHp = IH + 2*PH, IWp = IW + 2*PW;
    const int Jw = direct ? IW : (IWp + SW - 1) / SW;
    const int rp = direct ? IW : SW * Jw;
    const int T = KH * KW;
    if (T > {p.upper()}_TMAX || (!direct && (long)IHp * rp > {p.upper()}_XBUF)) {{
        {p}_orig(input, weight, bias, output, N, C, IH, IW, KH, KW, SH, SW, PH, PW);
        {p}_irq_on(irq);
        return;
    }}
    int32_t toff[{p.upper()}_TMAX];
    float wv[{p.upper()}_TMAX];
    for (int kh = 0, t = 0; kh < KH; kh++)
        for (int kw = 0; kw < KW; kw++, t++)
            toff[t] = (int32_t)((long)kh * rp + (kw % SW) * Jw + kw / SW);
    for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++) {{
            const float *src = input + ((long)n * C + c) * IH * IW;
            const float *X = src;
            if (!direct) {{ {p}_pad_plane({p}_x, src, IH, IW, PH, PW, SW, IHp, Jw); X = {p}_x; }}
            for (int t = 0; t < T; t++) wv[t] = weight[(long)t * C + c];
            const float b = bias ? bias[c] : 0.0f;
            float *oc = output + ((long)n * C + c) * OH * OW;
            for (int oh = 0; oh < OH; oh++) {{
                const float *xr = X + (long)oh * SH * rp;
                for (int ow0 = 0; ow0 < OW; ) {{
                    size_t vl = __riscv_vsetvl_e32m8((size_t)(OW - ow0));
                    vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(b, vl);
                    for (int t = 0; t < T; t++)
                        acc = __riscv_vfmacc_vf_f32m8(acc, wv[t], __riscv_vle32_v_f32m8(xr + toff[t] + ow0, vl), vl);
                    __riscv_vse32_v_f32m8(oc + (long)oh * OW + ow0, acc, vl);
                    ow0 += (int)vl;
                }}
            }}
        }}
    {p}_irq_on(irq);
}}
""")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------- matmul
def gen_mm(op, fname, desc, call_body, extra_args="int M, int K, int N", bt=False):
    p = {"matmul": "mbmm", "matmul_ta": "mbmt", "matmul_tb": "mbmb", "matmul_tatb": "mbm2", "bmm": "mbbm"}[op]
    out = [HDR.format(algo="direct", desc=desc), irq(p), gemm_driver(p, 7 * 8192)]
    out.append(orig_as_static(fname, op, f"{p}_orig"))
    if bt:
        out.append(f"""
#define {p.upper()}_BBUF (1L << 20)      /* floats: B^T (4 MB) */
static float {p}_bt[{p.upper()}_BBUF] __attribute__((aligned(64)));
/* bt[k][n] = B[n][k] (B is [N][K]); 16x16 tiles */
static void {p}_transpose(const float *B, int N, int K)
{{
    for (int n0 = 0; n0 < N; n0 += 16)
        for (int k0 = 0; k0 < K; k0 += 16) {{
            const int n1 = n0 + 16 < N ? n0 + 16 : N, k1 = k0 + 16 < K ? k0 + 16 : K;
            for (int n = n0; n < n1; n++) {{
                const float *s = B + (long)n * K;
                for (int k = k0; k < k1; k++) {p}_bt[(long)k * N + n] = s[k];
            }}
        }}
}}
""")
    P = p.upper()
    G = {0: "_gemm", 1: "_gemm_pk", 2: "_gemm_pa"}[KNOBS["packb"]]
    BT0 = ", 0" if KNOBS["packb"] else ""
    if KNOBS["packb"] and KNOBS["pki"]:
        tb = f"if (!{p}_gemm_pki(A, K, 1, B, K, C, N, M, K, N, NULL)) {p}_orig(A, B, C, M, K, N);"
        tatb = f"if (!{p}_gemm_pki(A, 1, M, B, K, C, N, M, K, N, NULL)) {p}_orig(A, B, C, M, K, N);"
    elif KNOBS["packb"] and KNOBS["btpanel"]:
        tb = f"if (!{p}{G}(A, K, 1, B, K, C, N, M, K, N, NULL, 1)) {p}_orig(A, B, C, M, K, N);"
        tatb = f"if (!{p}{G}(A, 1, M, B, K, C, N, M, K, N, NULL, 1)) {p}_orig(A, B, C, M, K, N);"
    else:
        tb = (f"if ((long)K * N <= {P}_BBUF && (long)K * 7 <= 7 * 8192) {{\n        {p}_transpose(B, N, K);\n"
              f"        {p}{G}(A, K, 1, {p}_bt, N, C, N, M, K, N, NULL{BT0});\n    }} else {p}_orig(A, B, C, M, K, N);")
        tatb = (f"if ((long)K * N <= {P}_BBUF) {{\n        {p}_transpose(B, N, K);\n"
                f"        {p}{G}(A, 1, M, {p}_bt, N, C, N, M, K, N, NULL{BT0});\n    }} else {p}_orig(A, B, C, M, K, N);")
    out.append(call_body.format(p=p, P=P, G=G, BT0=BT0, TBBODY=tb, TATBBODY=tatb))
    return "\n".join(out)


def gen_matmuls():
    files = {}
    G = "_gemm_pk" if KNOBS["packb"] else "_gemm"
    d0 = """ * C = A @ B, all row-major. Register-blocked GEMM: 7 rows of A (packed [k][7]) as scalars x one m4 vector of B
 * columns per k (7 vfmacc per B load), C rows stored contiguously. K reduction order per output unchanged."""
    files["rvv_matmul_direct.c"] = gen_mm("matmul", "rvv_matmul_direct.c", d0, """
void kernel_matmul(const float *A, const float *B, float *C,
                   int M, int K, int N) {{
    const unsigned long irq = {p}_irq_off();
    if (!{p}{G}(A, K, 1, B, N, C, N, M, K, N, NULL{BT0})) {p}_orig(A, B, C, M, K, N);
    {p}_irq_on(irq);
}}
""")
    d1 = """ * C = A^T @ B with A stored [K][M]: the 7 A scalars of a row block are contiguous at each k (no packing);
 * otherwise as rvv_matmul_direct (7 vfmacc per m4 B load, contiguous C stores)."""
    files["rvv_matmul_ta_direct.c"] = gen_mm("matmul_ta", "rvv_matmul_ta_direct.c", d1, """
void kernel_matmul_ta(const float *A, const float *B, float *C,
                      int M, int K, int N) {{
    const unsigned long irq = {p}_irq_off();
    if (!{p}{G}(A, 1, M, B, N, C, N, M, K, N, NULL{BT0})) {p}_orig(A, B, C, M, K, N);
    {p}_irq_on(irq);
}}
""")
    d2 = """ * C = A @ B^T with B stored [N][K]: B^T is built once per call by a scalar tiled transpose (no strided vector
 * loads, which Saturn V256D128 miscomputes on FireSim), then the register-blocked GEMM of rvv_matmul_direct."""
    files["rvv_matmul_tb_direct.c"] = gen_mm("matmul_tb", "rvv_matmul_tb_direct.c", d2, """
void kernel_matmul_tb(const float *A, const float *B, float *C,
                      int M, int K, int N) {{
    const unsigned long irq = {p}_irq_off();
    {TBBODY}
    {p}_irq_on(irq);
}}
""", bt=True)
    d3 = """ * C = A^T @ B^T with A stored [K][M] and B stored [N][K]: B^T built once per call (scalar tiled transpose), A row
 * blocks contiguous per k; register-blocked GEMM as rvv_matmul_direct."""
    files["rvv_matmul_tatb_direct.c"] = gen_mm("matmul_tatb", "rvv_matmul_tatb_direct.c", d3, """
void kernel_matmul_tatb(const float *A, const float *B, float *C,
                        int M, int K, int N) {{
    const unsigned long irq = {p}_irq_off();
    {TATBBODY}
    {p}_irq_on(irq);
}}
""", bt=True)
    d4 = """ * batched C[b] = A[b] @ B[b]; per batch the register-blocked GEMM of rvv_matmul_direct."""
    files["rvv_bmm_direct.c"] = gen_mm("bmm", "rvv_bmm_direct.c", d4, """
void kernel_bmm(const float *A, const float *B, float *C,
                int batch, int M, int K, int N) {{
    const unsigned long irq = {p}_irq_off();
    int ok = 1;
    for (int b = 0; b < batch && ok; b++)
        ok = {p}{G}(A + (long)b * M * K, K, 1, B + (long)b * K * N, N, C + (long)b * M * N, N, M, K, N, NULL{BT0});
    if (!ok) {p}_orig(A, B, C, batch, M, K, N);
    {p}_irq_on(irq);
}}
""")
    return files


# --------------------------------------------------------------------------------------------------------- softmax
def exp_core(p):
    """Cephes expf for x <= 0 (m8), as 4ca8fef's activations, with fused range reduction; returns C text."""
    if KNOBS["exp_magic"]:
        rnd = """    /* n = rne(fx) via the 1.5*2^23 magic add; the low bits of the sum's encoding hold n, so (bits << 23) = n << 23 */
    vfloat32m8_t tm = __riscv_vfadd_vf_f32m8(fx, 12582912.0f, vl);
    fx = __riscv_vfsub_vf_f32m8(tm, 12582912.0f, vl);
    vint32m8_t n = __riscv_vreinterpret_v_f32m8_i32m8(tm);"""
    else:
        rnd = """    vint32m8_t n = __riscv_vfcvt_x_f_v_i32m8(fx, vl);
    fx = __riscv_vfcvt_f_x_v_f32m8(n, vl);"""
    return f"""
static inline vfloat32m8_t {p}_exp(vfloat32m8_t x, size_t vl)
{{
    x = __riscv_vfmax_vf_f32m8(x, -87.3f, vl);   /* exp(-87.3) ~ 1.2e-38 stays normal */
    vfloat32m8_t fx = __riscv_vfmul_vf_f32m8(x, 1.44269504088896341f, vl);
{rnd}
    x = __riscv_vfnmsac_vf_f32m8(x, 0.693359375f, fx, vl);
    x = __riscv_vfnmsac_vf_f32m8(x, -2.12194440e-4f, fx, vl);
    vfloat32m8_t z = __riscv_vfmul_vv_f32m8(x, x, vl);
    vfloat32m8_t y = __riscv_vfmul_vf_f32m8(x, 1.9875691500E-4f, vl);
    y = __riscv_vfadd_vf_f32m8(y, 1.3981999507E-3f, vl);
    y = __riscv_vfmul_vv_f32m8(y, x, vl); y = __riscv_vfadd_vf_f32m8(y, 8.3334519073E-3f, vl);
    y = __riscv_vfmul_vv_f32m8(y, x, vl); y = __riscv_vfadd_vf_f32m8(y, 4.1665795894E-2f, vl);
    y = __riscv_vfmul_vv_f32m8(y, x, vl); y = __riscv_vfadd_vf_f32m8(y, 1.6666665459E-1f, vl);
    y = __riscv_vfmul_vv_f32m8(y, x, vl); y = __riscv_vfadd_vf_f32m8(y, 5.0000001201E-1f, vl);
    y = __riscv_vfmacc_vv_f32m8(x, y, z, vl);
    y = __riscv_vfadd_vf_f32m8(y, 1.0f, vl);
    n = __riscv_vsll_vx_i32m8(n, 23, vl);
    return __riscv_vreinterpret_v_i32m8_f32m8(
        __riscv_vadd_vv_i32m8(__riscv_vreinterpret_v_f32m8_i32m8(y), n, vl));
}}
"""


def gen_selu():
    p = "mbse"
    desc = """ * SELU = scale*(x > 0 ? x : alpha*(exp(x) - 1)) without masks: scale*max(x, 0) + (scale*alpha)*(exp(min(x, 0)) - 1)
 * (exp(0) is exactly 1 in this polynomial, so x > 0 gives scale*x as before). Same Cephes expf as 4ca8fef with fused
 * range reduction; the 4ca8fef form used a compare mask + vmerge."""
    out = [HDR.format(algo="direct", desc=desc), irq(p), exp_core(p)]
    out.append(f"""
void kernel_selu(const float *input, float *output, int n) {{
    const float alpha = 1.6732632423543772f;
    const float scale = 1.0507009873554805f;
    const float sa = scale * alpha;
    const unsigned long irq = {p}_irq_off();
    size_t vl;
    for (int i = 0; i < n; i += (int)vl) {{
        vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vfloat32m8_t v = __riscv_vle32_v_f32m8(input + i, vl);
        vfloat32m8_t e = {p}_exp(__riscv_vfmin_vf_f32m8(v, 0.0f, vl), vl);
        e = __riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(e, 1.0f, vl), sa, vl);
        e = __riscv_vfmacc_vf_f32m8(e, scale, __riscv_vfmax_vf_f32m8(v, 0.0f, vl), vl);
        __riscv_vse32_v_f32m8(output + i, e, vl);
    }}
    {p}_irq_on(irq);
}}
""")
    return "\n".join(out)


def gen_leaky():
    p = "mblr"
    desc = """ * leaky_relu, out = max(x, x*slope) (0 <= slope <= 1), as 4ca8fef, with the loop unrolled to two independent m4
 * load/compute/store streams per iteration."""
    out = [HDR.format(algo="direct", desc=desc), irq(p)]
    out.append(f"""
void kernel_leaky_relu(const float *input, float *output,
                       int n, float negative_slope) {{
    const unsigned long irq = {p}_irq_off();
    const int vm = (int)__riscv_vsetvlmax_e32m4();
    int i = 0;
    for (; i + 2 * vm <= n; i += 2 * vm) {{
        vfloat32m4_t a = __riscv_vle32_v_f32m4(input + i, (size_t)vm);
        vfloat32m4_t b = __riscv_vle32_v_f32m4(input + i + vm, (size_t)vm);
        a = __riscv_vfmax_vv_f32m4(a, __riscv_vfmul_vf_f32m4(a, negative_slope, (size_t)vm), (size_t)vm);
        b = __riscv_vfmax_vv_f32m4(b, __riscv_vfmul_vf_f32m4(b, negative_slope, (size_t)vm), (size_t)vm);
        __riscv_vse32_v_f32m4(output + i, a, (size_t)vm);
        __riscv_vse32_v_f32m4(output + i + vm, b, (size_t)vm);
    }}
    while (i < n) {{
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t a = __riscv_vle32_v_f32m4(input + i, vl);
        a = __riscv_vfmax_vv_f32m4(a, __riscv_vfmul_vf_f32m4(a, negative_slope, vl), vl);
        __riscv_vse32_v_f32m4(output + i, a, vl);
        i += (int)vl;
    }}
    {p}_irq_on(irq);
}}
""")
    return "\n".join(out)


def gen_leaky_pipe():
    p = "mblr"
    desc = """ * leaky_relu, out = max(x, x*slope) (0 <= slope <= 1), as 4ca8fef (m8), software-pipelined: the next chunk's load
 * is issued before the current chunk's store, so the vector load does not wait behind the store."""
    out = [HDR.format(algo="direct", desc=desc), irq(p)]
    out.append(f"""
void kernel_leaky_relu(const float *input, float *output,
                       int n, float negative_slope) {{
    const unsigned long irq = {p}_irq_off();
    if (n > 0) {{
        size_t vl = __riscv_vsetvl_e32m8((size_t)n);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(input, vl);
        int i = 0;
        for (;;) {{
            const int inext = i + (int)vl;
            vfloat32m8_t r = __riscv_vfmax_vv_f32m8(v, __riscv_vfmul_vf_f32m8(v, negative_slope, vl), vl);
            size_t vln = 0;
            if (inext < n) {{
                vln = __riscv_vsetvl_e32m8((size_t)(n - inext));
                v = __riscv_vle32_v_f32m8(input + inext, vln);
            }}
            __riscv_vse32_v_f32m8(output + i, r, vl);
            if (inext >= n) break;
            i = inext; vl = vln;
        }}
    }}
    {p}_irq_on(irq);
}}
""")
    return "\n".join(out)


def gen_leaky_batch(L, NB):
    p = "mblr"
    desc = f""" * leaky_relu, out = max(x, x*slope) (0 <= slope <= 1), as 4ca8fef, with loads and stores batched: {NB} m{L}
 * loads, then {NB} computes, then {NB} stores per iteration (fewer read/write turnarounds on the memory side)."""
    out = [HDR.format(algo="direct", desc=desc), irq(p)]
    T = f"vfloat32m{L}_t"
    lines = [f"void kernel_leaky_relu(const float *input, float *output,", f"                       int n, float negative_slope) {{",
             f"    const unsigned long irq = {p}_irq_off();", f"    const int vm = (int)__riscv_vsetvlmax_e32m{L}();", "    int i = 0;",
             f"    for (; i + {NB} * vm <= n; i += {NB} * vm) {{"]
    for b in range(NB):
        lines.append(f"        {T} v{b} = __riscv_vle32_v_f32m{L}(input + i + {b} * vm, (size_t)vm);")
    for b in range(NB):
        lines.append(f"        v{b} = __riscv_vfmax_vv_f32m{L}(v{b}, __riscv_vfmul_vf_f32m{L}(v{b}, negative_slope, (size_t)vm), (size_t)vm);")
    for b in range(NB):
        lines.append(f"        __riscv_vse32_v_f32m{L}(output + i + {b} * vm, v{b}, (size_t)vm);")
    lines += ["    }", "    while (i < n) {", f"        size_t vl = __riscv_vsetvl_e32m{L}((size_t)(n - i));",
              f"        {T} a = __riscv_vle32_v_f32m{L}(input + i, vl);",
              f"        a = __riscv_vfmax_vv_f32m{L}(a, __riscv_vfmul_vf_f32m{L}(a, negative_slope, vl), vl);",
              f"        __riscv_vse32_v_f32m{L}(output + i, a, vl);", "        i += (int)vl;", "    }",
              f"    {p}_irq_on(irq);", "}", ""]
    out.append("\n".join(lines))
    return "\n".join(out)


def gen_softmax():
    p = "mbsm"
    desc = """ * row-wise softmax over the last axis of [M, K]. Same three passes as 4ca8fef (max, exp(x - max) stored + summed,
 * scale by 1/sum) and the same Cephes expf polynomial, but the max and the sum are kept in m8 vector accumulators
 * (tail-undisturbed) and reduced once per row instead of a loop-carried vfredmax / vfredusum per 64 elements; the
 * range reduction uses fused vfnmsac and the input is <= 0 so only the lower clamp is kept."""
    P = p.upper()
    SMCHUNK = ""
    if KNOBS["sm_chunk"]:
        SMCHUNK = f"""#define {P}_CH {KNOBS["sm_chunk"]}
#define {P}_MAXCH 1024
static float {p}_cm[{P}_MAXCH], {p}_cs[{P}_MAXCH];
static inline float {p}_exp1(float x)
{{
    return __riscv_vfmv_f_s_f32m8_f32({p}_exp(__riscv_vfmv_v_f_f32m8(x, 1), 1));
}}
/* chunked softmax: chunk c gets exp(x - m_c) and its sum s_c while it is cache-hot; then every chunk is scaled by
 * exp(m_c - M) / sum_c' s_c' exp(m_c' - M), M = max_c m_c. Same expf; summation order differs. */
static void {p}_chunked(const float *input, float *output, int M, int K)
{{
    const size_t vlm = __riscv_vsetvlmax_e32m8();
    for (int m = 0; m < M; m++) {{
        const float *in = input + (long)m * K;
        float *out = output + (long)m * K;
        const int nch = (K + {P}_CH - 1) / {P}_CH;
        float gmax = in[0];
        for (int c = 0; c < nch; c++) {{
            const int k0 = c * {P}_CH, k1 = k0 + {P}_CH < K ? k0 + {P}_CH : K;
            vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(in[k0], vlm);
            for (int k = k0; k < k1; ) {{
                size_t vl = __riscv_vsetvl_e32m8((size_t)(k1 - k));
                vmax = __riscv_vfmax_vv_f32m8_tu(vmax, vmax, __riscv_vle32_v_f32m8(in + k, vl), vl);
                k += (int)vl;
            }}
            const float mc = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredmax_vs_f32m8_f32m1(vmax, __riscv_vfmv_s_f_f32m1(in[k0], 1), vlm));
            vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlm);
            for (int k = k0; k < k1; ) {{
                size_t vl = __riscv_vsetvl_e32m8((size_t)(k1 - k));
                vfloat32m8_t v = {p}_exp(__riscv_vfsub_vf_f32m8(__riscv_vle32_v_f32m8(in + k, vl), mc, vl), vl);
                __riscv_vse32_v_f32m8(out + k, v, vl);
                vsum = __riscv_vfadd_vv_f32m8_tu(vsum, vsum, v, vl);
                k += (int)vl;
            }}
            {p}_cm[c] = mc;
            {p}_cs[c] = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m8_f32m1(vsum, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
            if (mc > gmax) gmax = mc;
        }}
        float tot = 0.0f;
        for (int c = 0; c < nch; c++) {{ {p}_cm[c] = {p}_exp1({p}_cm[c] - gmax); tot += {p}_cs[c] * {p}_cm[c]; }}
        const float inv = 1.0f / tot;
        for (int c = 0; c < nch; c++) {{
            const int k0 = c * {P}_CH, k1 = k0 + {P}_CH < K ? k0 + {P}_CH : K;
            const float f = {p}_cm[c] * inv;
            for (int k = k0; k < k1; ) {{
                size_t vl = __riscv_vsetvl_e32m8((size_t)(k1 - k));
                __riscv_vse32_v_f32m8(out + k, __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(out + k, vl), f, vl), vl);
                k += (int)vl;
            }}
        }}
    }}
}}
"""
    out = [HDR.format(algo="direct", desc=desc), irq(p), exp_core(p)]
    out.append(f"""
{SMCHUNK}
void kernel_softmax(const float *input, float *output, int M, int K) {{
    const unsigned long irq = {p}_irq_off();
#ifdef {P}_CH
    if ((K + {P}_CH - 1) / {P}_CH <= {P}_MAXCH) {{
        {p}_chunked(input, output, M, K);
        {p}_irq_on(irq);
        return;
    }}
#endif
    const size_t vlm = __riscv_vsetvlmax_e32m8();
    for (int m = 0; m < M; m++) {{
        const float *in = input + (long)m * K;
        float *out = output + (long)m * K;
        vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(in[0], vlm);
        for (int k = 0; k < K; ) {{
            size_t vl = __riscv_vsetvl_e32m8((size_t)(K - k));
            vmax = __riscv_vfmax_vv_f32m8_tu(vmax, vmax, __riscv_vle32_v_f32m8(in + k, vl), vl);
            k += (int)vl;
        }}
        const float maxv = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredmax_vs_f32m8_f32m1(vmax, __riscv_vfmv_s_f_f32m1(in[0], 1), vlm));
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlm);
        for (int k = 0; k < K; ) {{
            size_t vl = __riscv_vsetvl_e32m8((size_t)(K - k));
            vfloat32m8_t v = __riscv_vfsub_vf_f32m8(__riscv_vle32_v_f32m8(in + k, vl), maxv, vl);
            v = {p}_exp(v, vl);
            __riscv_vse32_v_f32m8(out + k, v, vl);
            vsum = __riscv_vfadd_vv_f32m8_tu(vsum, vsum, v, vl);
            k += (int)vl;
        }}
        const float sum = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32m8_f32m1(vsum, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlm));
        const float inv = 1.0f / sum;
        for (int k = 0; k < K; ) {{
            size_t vl = __riscv_vsetvl_e32m8((size_t)(K - k));
            __riscv_vse32_v_f32m8(out + k, __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(out + k, vl), inv, vl), vl);
            k += (int)vl;
        }}
    }}
    {p}_irq_on(irq);
}}
""")
    return "\n".join(out)


# --------------------------------------------------------------------------- interrupt mask only (unchanged math)
def irq_only(fname, op, args_decl, args_call, p):
    """4ca8fef kernel unchanged, wrapped with the C1136 interrupt mask."""
    t = orig(fname)
    t = re.sub(rf"\bvoid\s+kernel_{op}\s*\(", f"static void {p}_body(", t)
    t = t.replace("/* origin:", "/* origin: fp32-opt (2026-12-17): 4ca8fef kernel unchanged, body run with machine interrupts "
                  "masked (mitigation for the suspected Rocket mepc-after-vector-instruction bug, tracker C1136; "
                  "generated by scripts/fp32opt/gen_fp32.py).\n   4ca8fef origin:", 1)
    return t.rstrip() + "\n" + irq(p) + f"""
void kernel_{op}({args_decl}) {{
    const unsigned long irq = {p}_irq_off();
    {p}_body({args_call});
    {p}_irq_on(irq);
}}
"""


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=KD, help="output dir (default: kernels/rvv)")
    ap.add_argument("--knob", action="append", default=[], help="name=value")
    a = ap.parse_args()
    global MAXP, DB
    for kv in a.knob:
        k, v = kv.split("="); assert k in KNOBS, k; KNOBS[k] = int(v)
    MAXP, DB = KNOBS["pmax"], KNOBS["db"]
    files = {"rvv_conv2d_rvv_oc_blocked.c": lm(gen_conv2d()),
             "rvv_conv_transpose2d_rvv_oc_blocked.c": lm(gen_convt()),
             "rvv_conv2d_dw_rvv_oc_blocked.c": gen_dw(),
             "rvv_softmax_direct.c": gen_softmax()}
    if KNOBS["act"]:
        files.update({"rvv_selu_direct.c": gen_selu(),
                      "rvv_leaky_relu_direct.c": gen_leaky_pipe() if KNOBS["act"] == 2 else
                      gen_leaky_batch(8, 3) if KNOBS["act"] == 3 else gen_leaky_batch(4, 6) if KNOBS["act"] == 4 else gen_leaky()})
    files.update({k: lm(v) for k, v in gen_matmuls().items()})
    if KNOBS["irqonly"]:   # measured 2026-12-17: not needed (the unchanged kernels are valid in per-problem ELFs)
        for f, op, p in (("rvv_sigmoid_direct.c", "sigmoid", "mbsg"), ("rvv_swish_direct.c", "swish", "mbsw"),
                         ("rvv_softplus_direct.c", "softplus", "mbsp")):
            files[f] = irq_only(f, op, "const float *input, float *output, int n", "input, output, n", p)
    os.makedirs(a.out, exist_ok=True)
    for f, t in files.items():
        if f not in LM_FILES:   # only undo the fallback protection
            t = t.replace("f32@@4", "f32m4").replace("e32@@4", "e32m4").replace("float32@@4_t", "float32m4_t")
        open(os.path.join(a.out, f), "w").write(t)
        print("wrote", os.path.join(a.out, f))


if __name__ == "__main__":
    main()
