"""PyTorch model -> IR JSON + weights.npz + io.npz.

IR shape (v1):
  {
    "name": <model name>,
    "version": 1,
    "input":  {"tensor": <name>},
    "output": {"tensor": <name>},
    "tensors": {
      <name>: {"shape": [...], "dtype": "f32", "quant": null}
    },
    "ops": [
      {"name": <node name>, "op": "linear",
       "inputs": [<name>], "outputs": [<name>],
       "weight": <name>, "bias": <name>,
       "shape": {"M": ..., "K": ..., "N": ...},
       /* dispatch fields, post-processed by _annotate_dispatches: */
       "dispatch_id": <int|null>,        # null for view ops; else 0..N-1
       "hardware_target": "any",         # "scalar","rvv","gemmini",...; "any" = whatever the build picks
       "depends_on": [<dispatch_id>...]  # other dispatches that must complete first (data deps)
      },
      ...
    ],
    "dispatches": [<dispatch_id>...]      # ordered list of non-view dispatch_ids
  }

Quantization fields are reserved (`dtype`/`quant` per tensor) so the int8 PT2E
flow can land without changing the schema. fp32 first cut.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import numpy as np
import torch
import torch.fx
from torch.fx.passes.shape_prop import ShapeProp

# precision_policy.extract sets this to a list to receive the fp32 golden output (A2); None = off
GOLDEN_SINK = None



# ---------------------------------------------------------------------------------------
# Fused attention: a COLLAPSING REWRITE, not a fused emitter.
# ---------------------------------------------------------------------------------------
_FUSE_ATTENTION = os.environ.get("MB_INT8_FUSE_ATTENTION", "0") == "1"


def _collapse_attention(ops: list[dict]) -> list[int]:
    """Collapse each SDPA triple into one `attention_s8` dispatch, KEEPING the three records.

    WHY A REWRITE AND NOT AN EMITTER.  The three records the SDPA branches emit -- `.qk`
    matmul_b_s8, `.softmax` softmax_s8, `.av` matmul_b_s8 -- are already measured bit-exact on
    the board.  Collapsing rather than replacing leaves them in the IR as the SPECIFICATION of
    what the fused kernel must compute, so the fused kernel is checked against three references
    nobody wrote for this purpose.  A fused emitter would replace them with a new golden and a
    new reference written together from one reading of the semantics and checked only against
    each other -- the shape of three defects this campaign has already had to correct.

    PROVENANCE, NOT A SHAPE HEURISTIC.  Both emitters give the triple a common prefix that is the
    SDPA node's own name -- `extract_graph` uses a dot (`x.qk`) and `extract_graph_export` an
    underscore (`x_qk`).  Matching on that is exact; matching on "a matmul, a softmax and a
    matmul that happen to be adjacent" is a guess, and this pass does not make it.

    THE THREE RECORDS MUST NOT LOOK LIVE.  They keep their fields but get `fused_into`, and
    `_annotate_dispatches` gives them `dispatch_id = None` -- so a per-kind table does not report
    three dispatches that never ran.  Anything downstream that wants the specification still has
    it; anything that walks dispatches does not see it.

    Off unless MB_INT8_FUSE_ATTENTION=1, so the default IR is byte-identical.
    Returns the number of triples collapsed.
    """
    if not _FUSE_ATTENTION:
        return 0
    by_name = {o["name"]: o for o in ops}
    reads: dict[str, int] = {}
    for o in ops:
        for t in o.get("inputs", []) or []:
            reads[t] = reads.get(t, 0) + 1
    fused = 0
    out: list[dict] = []
    for op in ops:
        out.append(op)
        if op.get("op") != "matmul_b_s8" or op.get("fused_into"):
            continue
        for sep in (".", "_"):
            tail = sep + "av"
            if not op["name"].endswith(tail):
                continue
            base = op["name"][: -len(tail)]
            qk, sm = by_name.get(base + sep + "qk"), by_name.get(base + sep + "softmax")
            if qk is None or sm is None:
                break
            if qk.get("op") != "matmul_b_s8" or sm.get("op") != "softmax_s8":
                break
            scores = (qk.get("outputs") or [None])[0]
            probs = (sm.get("outputs") or [None])[0]
            # the dataflow must be exactly qk -> softmax -> av, and the two intermediates must
            # have no other reader: a fused unit materialises neither, so a second consumer
            # would silently lose its input.
            if (sm.get("inputs") != [scores] or not op.get("inputs")
                    or op["inputs"][0] != probs
                    or reads.get(scores) != 1 or reads.get(probs) != 1):
                break
            q_n, k_n = qk["inputs"][0], qk["inputs"][1]
            v_n = op["inputs"][1]
            qs, aq = qk["shape"], qk["quant"]
            vs, av = op["shape"], op["quant"]
            out.append({
                "name": base + sep + "attn", "op": "attention_s8",
                "inputs": [q_n, k_n, v_n], "outputs": list(op["outputs"]),
                "shape": {"B": qs["B"], "M": qs["M"], "Dk": qs["K"], "S": qs["N"],
                          "Dv": vs["N"]},
                "quant": {"scale_q": aq["scale_a"], "scale_k": aq["scale_b"],
                          "scale_scores": aq["scale_out"],
                          "scale_div_sqrt_dk": aq["scale_div_sqrt_dk"],
                          "scale_probs": av["scale_a"], "scale_v": av["scale_b"],
                          "scale_out": av["scale_out"],
                          "activation_min": -128, "activation_max": 127},
                "fused_from": [qk["name"], sm["name"], op["name"]],
            })
            for spec in (qk, sm, op):
                spec["fused_into"] = base + sep + "attn"
            fused += 1
            break
    if fused:
        ops[:] = out
    return fused


# What the last trace evaluated at trace time on value-specialized inputs (concrete_trace.py); written to graph.json
_VALUE_SPECIALIZED: list = [None]

# The fx node extract() is lowering; read by its generic-lowering retry.
_LOWERING_NODE: list = [None]


def _trace(model: torch.nn.Module, sample_inputs) -> torch.fx.GraphModule:
    """fx-trace `model`, specializing shape-dependent Python to the sample
    inputs (see pipeline/concrete_trace.py). MB_FX_TRACER=symbolic restores
    plain torch.fx.symbolic_trace."""
    # Models that declare an mb_fx_leaf module, and MB_FX_TRACER=symbolic,
    # take _mb_symbolic_trace (plain symbolic_trace unless a leaf exists).
    if (os.environ.get("MB_FX_TRACER") == "symbolic"
            or any(getattr(m, "mb_fx_leaf", False) for m in model.modules())):
        return _mb_symbolic_trace(model)
    from modelblaster.pipeline.concrete_trace import concrete_trace
    gm = concrete_trace(model, sample_inputs)
    _VALUE_SPECIALIZED[0] = gm.meta.get("value_specialized")
    if _VALUE_SPECIALIZED[0]:
        vs = _VALUE_SPECIALIZED[0]
        print(f"[extract] note: DATA-SPECIALIZED IR: {vs['n']} data-dependent op(s) {vs['ops']} evaluated at trace time on "
              f"input(s) {[i['name'] for i in vs['inputs']]} (graph.json data_specialized)")
    if gm.meta.get("value_branches"):
        print(f"[extract] note: control flow specialized to the sample input "
              f"at {gm.meta['value_branches']}")
    return gm


def _annotate_dispatches(ops: list[dict]) -> list[int]:
    """Promote each non-view op to a first-class dispatch.

    Adds three fields to each op (in-place):
      * dispatch_id: 0..N-1 across non-view ops in execution order.
        view ops get None — they're zero-cost tensor aliases, not
        runnable dispatches.
      * hardware_target: forward-compat for the heterogeneous core
        registry (task 62). Defaults to "any" — the build picks.
      * depends_on: list of dispatch_ids whose outputs feed this op,
        derived from the data-flow graph. view ops propagate their
        producer transitively so dependents see the real source.

    Returns the ordered list of dispatch_ids (= ir["dispatches"])."""
    producer_of: dict[str, int] = {}
    next_id = 0
    dispatches: list[int] = []
    for op in ops:
        if op.get("fused_into"):
            # kept as the fused op's specification; never executed, so never a dispatch.
            op["dispatch_id"] = None
            op["hardware_target"] = "any"
            op["depends_on"] = []
            continue
        if op["op"] == "view":
            # view aliases input tensor; propagate producer info so
            # downstream ops see the real upstream dispatch.
            for t_in, t_out in zip(op.get("inputs", []), op.get("outputs", [])):
                if t_in in producer_of:
                    producer_of[t_out] = producer_of[t_in]
            op["dispatch_id"] = None
            op["hardware_target"] = "any"
            op["depends_on"] = []
            continue

        deps: set[int] = set()
        for t_in in op.get("inputs", []):
            if t_in in producer_of:
                deps.add(producer_of[t_in])
        op["dispatch_id"] = next_id
        op["hardware_target"] = "any"
        op["depends_on"] = sorted(deps)
        for t_out in op.get("outputs", []):
            producer_of[t_out] = next_id
        dispatches.append(next_id)
        next_id += 1
    return dispatches


# ---------------------------------------------------------------------------
# Compound-activation pattern recognizer. Walks the FX graph from the
# output node backward; if the entire forward expression matches a known
# multi-op activation (Swish, Softsign, MinGPT-style exact GELU), we
# replace the subgraph with a single sentinel call_function node so the
# downstream per-node IR emit loop sees one tidy op instead of 4-8.
# ---------------------------------------------------------------------------

import operator as _operator


def _round_half_away(x):
    """Round half away from zero, like C's round()/roundf().

    numpy's np.round is half-to-EVEN (banker's rounding), so a value landing
    exactly on .5 goes the other way from the generated C. On an int8 grid that
    is a whole LSB of disagreement between the golden simulator and the device,
    and it shows up as a verify FAIL with max_abs_err=1 that no amount of extra
    float precision fixes -- the two are computing the same real number and
    disagreeing about how to round it.
    """
    import numpy as _np
    return _np.sign(x) * _np.floor(_np.abs(x) + 0.5)


def _check_traced_shapes(gm, tensors) -> None:
    """Every IR tensor named after an fx node must have the traced shape.

    The per-op branches compute output shapes by hand; one that is wrong
    but has the right numel (a dropped keepdim, say) produces correct
    buffers until a later op reads the shape, then silently wrong output.
    Some branches squeeze on purpose (LSTM's [1, H] for a traced [1, 1, H]),
    so this warns; MB_STRICT_SHAPES=1 makes it an error.
    """
    strict = os.environ.get("MB_STRICT_SHAPES") == "1"
    for node in gm.graph.nodes:
        meta = node.meta.get("tensor_meta")
        t = tensors.get(node.name)
        if t is None or not hasattr(meta, "shape"):
            continue
        want = [int(d) for d in meta.shape]
        if list(t["shape"]) != want and int(np.prod(t["shape"])) == int(np.prod(want)):
            msg = f"IR tensor {node.name} has shape {list(t['shape'])}, traced {want}"
            if strict:
                raise RuntimeError(msg)
            print(f"[extract_graph] warning: {msg}", file=sys.stderr)


def _keepdim_arg(node) -> bool:
    """keepdim of a torch.max/min(x, dim, keepdim) call (positional or kw)."""
    if "keepdim" in (node.kwargs or {}):
        return bool(node.kwargs["keepdim"])
    return len(node.args) > 2 and bool(node.args[2])


def _find_getitem_consumer(node, index: int):
    """Return the unique operator.getitem consumer of `node` selecting
    `index`, or None. Used by the torch.max/min handlers to find the
    [0] (values) consumer so the parent reduction can write directly
    into that tensor's buffer."""
    op_getitem = _operator.getitem
    for user in node.users:
        if user.op != "call_function" or user.target is not op_getitem:
            continue
        args = user.args
        if len(args) >= 2 and isinstance(args[1], int) and args[1] == index:
            return user
    return None


def _is_const(node, value: float, tol: float = 1e-9) -> bool:
    """Constants in FX show up as literal Python values in node.args
    (not as separate get_attr nodes for these compact benches), so a
    plain float compare suffices."""
    return isinstance(node, (int, float)) and abs(float(node) - value) < tol


def _match_swish(out, x):
    """Pattern: out = mul(x, sigmoid(x)). Order-insensitive."""
    if out.op != "call_function":
        return False
    if out.target not in (_operator.mul, torch.mul):
        return False
    a, b = out.args
    sig_node = None
    other = None
    for cand, alt in ((a, b), (b, a)):
        if (hasattr(cand, "op") and cand.op == "call_function"
                and cand.target in (torch.sigmoid,
                                    torch.nn.functional.sigmoid)):
            sig_node = cand
            other = alt
            break
    if sig_node is None:
        return False
    if other is not x:
        return False
    if len(sig_node.args) != 1 or sig_node.args[0] is not x:
        return False
    return True


def _match_softsign(out, x):
    """Pattern: out = div(x, add(1.0, abs(x))). PyTorch traces
    `x / (1 + |x|)` to operator.truediv with operator.add and
    torch.abs."""
    if out.op != "call_function":
        return False
    if out.target not in (_operator.truediv, torch.div):
        return False
    if len(out.args) != 2 or out.args[0] is not x:
        return False
    add = out.args[1]
    if not (hasattr(add, "op") and add.op == "call_function"
            and add.target in (_operator.add, torch.add)):
        return False
    a, b = add.args
    abs_node, one_val = None, None
    for cand, alt in ((a, b), (b, a)):
        if (hasattr(cand, "op") and cand.op == "call_function"
                and cand.target in (torch.abs, _operator.abs)):
            abs_node = cand
            one_val = alt
            break
    if abs_node is None or not _is_const(one_val, 1.0):
        return False
    if len(abs_node.args) != 1 or abs_node.args[0] is not x:
        return False
    return True


def _match_gelu_exact(out, x):
    """Pattern: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
    Tolerant of FX's typical AST flattening: the outer 0.5*x*... can
    show up either as mul(0.5, mul(x, ...)) or mul(mul(0.5, x), ...).
    We walk a small DFS looking for tanh of the right shape."""
    if out.op != "call_function":
        return False
    if out.target not in (_operator.mul, torch.mul):
        return False
    # Find a `tanh(...)` somewhere two levels deep, with a half scalar
    # and an `x` factor in the chain.
    seen_half = [False]
    seen_x = [False]
    tanh_node = [None]

    def _walk(n, depth=0):
        if depth > 6:
            return
        if isinstance(n, (int, float)):
            if abs(float(n) - 0.5) < 1e-6:
                seen_half[0] = True
            return
        if not hasattr(n, "op"):
            return
        if n is x:
            seen_x[0] = True
            return
        if n.op == "call_function":
            if n.target in (torch.tanh, torch.nn.functional.tanh):
                tanh_node[0] = n
            for a in n.args:
                _walk(a, depth + 1)

    _walk(out)
    if not (seen_half[0] and seen_x[0] and tanh_node[0] is not None):
        return False

    # Check the tanh argument is `k * (x + c * pow(x, 3))`-shaped.
    inner = tanh_node[0].args[0]
    has_pow_x3 = [False]
    has_const_k = [False]
    has_const_c = [False]

    def _walk2(n, depth=0):
        if depth > 6:
            return
        if isinstance(n, (int, float)):
            v = float(n)
            if abs(v - 0.7978845608028654) < 1e-3 \
                    or abs(v * v - 2.0 / 3.141592653589793) < 1e-3:
                has_const_k[0] = True
            if abs(v - 0.044715) < 1e-4:
                has_const_c[0] = True
            return
        if not hasattr(n, "op"):
            return
        if n.op == "call_function":
            if n.target in (torch.pow, _operator.pow):
                # pow(x, 3)
                if (n.args[0] is x and isinstance(n.args[1], (int, float))
                        and abs(float(n.args[1]) - 3.0) < 1e-3):
                    has_pow_x3[0] = True
            for a in n.args:
                _walk2(a, depth + 1)

    _walk2(inner)
    return has_pow_x3[0] and has_const_c[0] and has_const_k[0]


def _match_l1_norm(out, x):
    """Pattern: out = div(x, sum(abs(x), dim=K, keepdim=True)). The
    sum is a single torch.sum call; abs may be torch.abs or
    operator.abs."""
    if out.op != "call_function":
        return False
    if out.target not in (_operator.truediv, torch.div):
        return False
    if len(out.args) != 2 or out.args[0] is not x:
        return False
    sum_node = out.args[1]
    if not (hasattr(sum_node, "op") and sum_node.op == "call_function"
            and sum_node.target is torch.sum):
        return False
    abs_node = sum_node.args[0]
    if not (hasattr(abs_node, "op") and abs_node.op == "call_function"
            and abs_node.target in (torch.abs, _operator.abs)):
        return False
    if len(abs_node.args) != 1 or abs_node.args[0] is not x:
        return False
    return True


def _is_norm_target(node) -> bool:
    """torch.norm / torch.linalg.norm / torch.linalg.vector_norm —
    matched by either identity OR the trailing `__name__` since FX
    sometimes records bound CFunction wrappers whose identity comparison
    against the public `torch.norm` reference fails."""
    if not hasattr(node, "op") or node.op != "call_function":
        return False
    t = node.target
    if t in (torch.norm, torch.linalg.norm,
             getattr(torch.linalg, "vector_norm", None)):
        return True
    name = getattr(t, "__name__", "")
    return name in ("norm", "vector_norm")


def _match_l2_norm(out, x):
    """Pattern: out = div(x, torch.norm(x, p=2, dim=K, keepdim=True)).
    FX trace fills in default kwargs even when user-omitted, so we
    treat `dim=None` as "no dim" rather than relying on key presence."""
    if out.op != "call_function":
        return False
    if out.target not in (_operator.truediv, torch.div):
        return False
    if len(out.args) != 2 or out.args[0] is not x:
        return False
    norm_node = out.args[1]
    if not _is_norm_target(norm_node):
        return False
    kw = norm_node.kwargs or {}
    p = kw.get("p", 2)
    dim = kw.get("dim", None)
    if p not in (2, "2") or dim is None:
        return False
    if len(norm_node.args) < 1 or norm_node.args[0] is not x:
        return False
    return True


def _match_frobenius_norm(out, x):
    """Pattern: out = div(x, torch.norm(x, p='fro')). The Frobenius
    norm is a global scalar — `dim` either absent OR explicitly None."""
    if out.op != "call_function":
        return False
    if out.target not in (_operator.truediv, torch.div):
        return False
    if len(out.args) != 2 or out.args[0] is not x:
        return False
    norm_node = out.args[1]
    if not _is_norm_target(norm_node):
        return False
    kw = norm_node.kwargs or {}
    p = kw.get("p", 2)
    dim = kw.get("dim", None)
    if p != "fro" and p not in (2, "2"):
        return False
    if dim is not None:
        return False
    if len(norm_node.args) < 1 or norm_node.args[0] is not x:
        return False
    return True


def _match_rms_norm(out, x):
    """Pattern: out = x / sqrt(mean(x**2, dim=1, keepdim=True) + eps).
    Returns eps (float) on match, else None (KernelBench 36_RMSNorm)."""
    if out.op != "call_function" or out.target not in (_operator.truediv, torch.div):
        return None
    if len(out.args) != 2 or out.args[0] is not x:
        return None
    sqrt_node = out.args[1]
    if not (hasattr(sqrt_node, "op") and sqrt_node.op == "call_function"
            and getattr(sqrt_node.target, "__name__", "") == "sqrt"):
        return None
    add_node = sqrt_node.args[0]
    if not (hasattr(add_node, "op") and add_node.op == "call_function"
            and add_node.target in (_operator.add, torch.add)):
        return None
    mean_node, eps = add_node.args[0], add_node.args[1]
    if not isinstance(eps, (int, float)):
        mean_node, eps = add_node.args[1], add_node.args[0]
    if not isinstance(eps, (int, float)):
        return None
    if not (hasattr(mean_node, "op") and mean_node.op == "call_function"
            and getattr(mean_node.target, "__name__", "") == "mean"):
        return None
    mkw = mean_node.kwargs or {}
    dim = mkw.get("dim", None)
    if dim is None and len(mean_node.args) > 1:
        dim = mean_node.args[1]
    if dim != 1:
        return None
    pow_node = mean_node.args[0]
    if not (hasattr(pow_node, "op") and pow_node.op == "call_function"
            and pow_node.target in (_operator.pow, torch.pow)):
        return None
    if len(pow_node.args) < 2 or pow_node.args[0] is not x or pow_node.args[1] != 2:
        return None
    return float(eps)


def _match_mean_abs_norm(out, x):
    """Pattern: out = x / mean(abs(x), dim=1, keepdim=True) (KernelBench 38,
    L1 normalization). Returns True on match."""
    if out.op != "call_function" or out.target not in (_operator.truediv, torch.div):
        return False
    if len(out.args) != 2 or out.args[0] is not x:
        return False
    mean_node = out.args[1]
    if not (hasattr(mean_node, "op") and mean_node.op == "call_function"
            and getattr(mean_node.target, "__name__", "") == "mean"):
        return False
    mkw = mean_node.kwargs or {}
    dim = mkw.get("dim", None)
    if dim is None and len(mean_node.args) > 1:
        dim = mean_node.args[1]
    if dim != 1:
        return False
    abs_node = mean_node.args[0]
    if not (hasattr(abs_node, "op") and abs_node.op == "call_function"
            and abs_node.target in (torch.abs, _operator.abs)):
        return False
    return len(abs_node.args) >= 1 and abs_node.args[0] is x


def _agents_loss_mse(a, b):
    return a


def _agents_loss_hinge(a, b):
    return a


def _is_mean_all(node) -> bool:
    """torch.mean with no dim → scalar (mean over all elements)."""
    if not (hasattr(node, "op") and node.op == "call_function"
            and getattr(node.target, "__name__", "") == "mean"):
        return False
    kw = node.kwargs or {}
    return kw.get("dim") is None and len(node.args) < 2


def _maybe_fuse_loss(gm) -> None:
    """Fuse whole-graph loss patterns that produce a scalar from 2 inputs into
    a single op: MSE = mean((a-b)^2), Hinge = mean(clamp(1 - a*b, min=0)).
    Single-node losses (cross_entropy, smooth_l1, kl_div, TripletMarginLoss)
    are handled directly in the per-node loop, not here."""
    outputs = [n for n in gm.graph.nodes if n.op == "output"]
    if len(outputs) != 1:
        return
    out_arg = outputs[0].args[0]
    if not (hasattr(out_arg, "op") and _is_mean_all(out_arg)):
        return
    inner = out_arg.args[0]  # the tensor being mean-reduced

    sentinel = None
    # MSE: mean(pow(sub(a, b), 2))
    if (hasattr(inner, "op") and inner.op == "call_function"
            and inner.target in (_operator.pow, torch.pow)
            and len(inner.args) >= 2 and inner.args[1] == 2):
        sub = inner.args[0]
        if (hasattr(sub, "op") and sub.op == "call_function"
                and sub.target in (_operator.sub, torch.sub)
                and all(isinstance(x, torch.fx.Node) for x in sub.args[:2])):
            a, b = sub.args[0], sub.args[1]
            sentinel = _agents_loss_mse
    # Hinge: mean(clamp(sub(1, mul(a, b)), min=0))
    if sentinel is None and (hasattr(inner, "op") and inner.op == "call_function"
            and getattr(inner.target, "__name__", "") == "clamp"):
        rsub = inner.args[0]
        if (hasattr(rsub, "op") and rsub.op == "call_function"
                and rsub.target in (_operator.sub, torch.sub, torch.rsub)):
            mul = rsub.args[1] if rsub.args[0] == 1 else (
                rsub.args[0] if rsub.target is torch.rsub else None)
            if (hasattr(mul, "op") and mul.op == "call_function"
                    and mul.target in (_operator.mul, torch.mul)
                    and all(isinstance(x, torch.fx.Node) for x in mul.args[:2])):
                a, b = mul.args[0], mul.args[1]
                sentinel = _agents_loss_hinge
    if sentinel is None:
        return

    n = int(np.prod(list(inner.meta["tensor_meta"].shape)))
    with gm.graph.inserting_before(outputs[0]):
        new_node = gm.graph.call_function(sentinel, args=(a, b))
    new_node.meta["loss_n"] = n
    if "tensor_meta" in out_arg.meta:
        new_node.meta["tensor_meta"] = out_arg.meta["tensor_meta"]
    outputs[0].args = (new_node,)
    gm.graph.eliminate_dead_code()
    gm.recompile()


def _match_exclusive_cumsum(out, x):
    """Pattern (KernelBench 92): cumsum(cat([zeros_like(...), x])[:-1], dim=1).
    x is 2D [B, N]; output is [B-1, N+1]. Returns True on match."""
    if not (out.op == "call_function"
            and getattr(out.target, "__name__", "") == "cumsum"):
        return False
    gi = out.args[0]
    if not (hasattr(gi, "op") and gi.op == "call_function"
            and getattr(gi.target, "__name__", "") == "getitem"):
        return False
    cat = gi.args[0]
    if not (hasattr(cat, "op") and cat.op == "call_function"
            and getattr(cat.target, "__name__", "") == "cat"):
        return False
    seq = cat.args[0]
    if not (isinstance(seq, (tuple, list)) and len(seq) == 2 and seq[1] is x):
        return False
    zl = seq[0]
    return (hasattr(zl, "op") and zl.op == "call_function"
            and getattr(zl.target, "__name__", "") == "zeros_like")


def _maybe_fuse_compound_activation(gm) -> None:
    """If the entire forward graph matches a known compound activation,
    rewrite the FX graph in place: remove the multi-op subgraph and
    replace it with a single call_function to one of the
    `_agents_compound_*` sentinels. Caller's per-node loop then emits
    a single IR op for it.

    No-op when the graph doesn't match — full networks (DroNet,
    MobileNet, ...) fall through to the standard per-node handling."""
    nodes = list(gm.graph.nodes)
    placeholders = [n for n in nodes if n.op == "placeholder"]
    outputs = [n for n in nodes if n.op == "output"]
    if len(placeholders) != 1 or len(outputs) != 1:
        return
    x = placeholders[0]
    out_node = outputs[0]
    out_arg = out_node.args[0]
    if isinstance(out_arg, (tuple, list)):
        return

    if _match_swish(out_arg, x):
        sentinel = _agents_compound_swish
    elif _match_softsign(out_arg, x):
        sentinel = _agents_compound_softsign
    elif _match_gelu_exact(out_arg, x):
        sentinel = _agents_compound_gelu_exact
    elif _match_l1_norm(out_arg, x):
        sentinel = _agents_compound_l1_norm
    elif _match_l2_norm(out_arg, x):
        sentinel = _agents_compound_l2_norm
    elif _match_frobenius_norm(out_arg, x):
        sentinel = _agents_compound_frobenius_norm
    elif (_rms_eps := _match_rms_norm(out_arg, x)) is not None:
        sentinel = _agents_compound_rms_norm
    elif _match_mean_abs_norm(out_arg, x):
        sentinel = _agents_compound_mean_abs_norm
    elif _match_exclusive_cumsum(out_arg, x):
        sentinel = _agents_compound_excl_cumsum
    else:
        return

    # Rewrite: insert a fused sentinel node, retarget the output, drop
    # everything else via dead-code elimination.
    with gm.graph.inserting_before(out_node):
        new_node = gm.graph.call_function(sentinel, args=(x,))
    # Copy tensor_meta onto the new node. Most compounds are shape-preserving
    # (copy the input's meta); exclusive_cumsum reshapes, so copy the original
    # output node's meta instead.
    if sentinel is _agents_compound_excl_cumsum:
        if "tensor_meta" in out_arg.meta:
            new_node.meta["tensor_meta"] = out_arg.meta["tensor_meta"]
    elif "tensor_meta" in x.meta:
        new_node.meta["tensor_meta"] = x.meta["tensor_meta"]
    if sentinel is _agents_compound_rms_norm:
        new_node.meta["rms_eps"] = _rms_eps
    out_node.args = (new_node,)
    gm.graph.eliminate_dead_code()
    gm.recompile()


# Sentinel call-targets used to mark compound-activation subgraphs that
# we rewrite into a single FX node before the per-node IR-emit loop.
# Each accepts a single tensor and returns it unchanged (the FX
# rewriter never actually invokes them — it only records them as the
# `target` of a fused node so the call_function branch can detect
# them by identity). See _maybe_fuse_compound_activation below.
def _agents_compound_swish(x):
    return x


def _agents_compound_softsign(x):
    return x


def _agents_compound_gelu_exact(x):
    return x


def _agents_compound_l1_norm(x):
    return x


def _agents_compound_l2_norm(x):
    return x


def _agents_compound_frobenius_norm(x):
    return x


def _agents_compound_rms_norm(x):
    return x


def _agents_compound_mean_abs_norm(x):
    return x


def _agents_compound_excl_cumsum(x):
    return x


SUPPORTED_MODULES = (
    torch.nn.Linear,
    torch.nn.ReLU,
    torch.nn.ReLU6,        # MobileNetV2 activations — clamped at 6
    # KernelBench Phase 2 activations (module surfaces).
    torch.nn.LeakyReLU,
    torch.nn.Tanh,
    torch.nn.GELU,
    torch.nn.SELU,
    torch.nn.Hardsigmoid,
    torch.nn.Softplus,
    torch.nn.Softsign,
    torch.nn.Hardtanh,
    torch.nn.ELU,
    torch.nn.Conv2d,
    torch.nn.ConvTranspose2d,  # transposed / fractionally-strided 2D conv
    torch.nn.Conv1d,  # mapped to conv2d with a unit height dim
    torch.nn.ConvTranspose1d,  # mapped to conv_transpose2d with unit height
    torch.nn.Conv3d,  # 3D conv (NCDHW)
    torch.nn.ConvTranspose3d,  # 3D transposed conv
    torch.nn.MaxPool2d,
    torch.nn.MaxPool1d,  # mapped to maxpool2d with a unit height dim
    torch.nn.MaxPool3d,  # 3D max pool
    torch.nn.AvgPool2d,  # fixed-window 2D average pool (KernelBench 45)
    torch.nn.AvgPool1d,  # mapped to avgpool2d with a unit height dim
    torch.nn.AvgPool3d,  # 3D average pool
    # RMSNorm only exists in newer torch; tolerate its absence.
    *((torch.nn.RMSNorm,) if hasattr(torch.nn, "RMSNorm") else ()),
    torch.nn.AdaptiveAvgPool2d,  # global avg pool head used by classifiers
    torch.nn.Dropout,  # eval-mode no-op; we still record a passthrough alias
    torch.nn.BatchNorm2d,  # pre-folded into a per-channel scale + bias
    torch.nn.LayerNorm,  # normalize over trailing normalized_shape dims
    torch.nn.GroupNorm,  # per-(sample,group) normalize; InstanceNorm is G==C
    torch.nn.InstanceNorm2d,  # per-(sample,channel) spatial normalize
    torch.nn.TripletMarginLoss,  # 3-input margin loss → scalar
    torch.nn.Sigmoid,
    # YOLOv8 backbone uses SiLU activation throughout; neck uses Upsample.
    torch.nn.SiLU,
    torch.nn.Upsample,
    torch.nn.LSTM,   # decomposed into per-layer lstm ops (fp32 + int8 paths)
)


def _pair(v) -> tuple[int, int]:
    """Coerce int or 2-tuple to a (h, w) pair."""
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


def _as_tuple1(v) -> tuple[int]:
    """Coerce int or 1-tuple (the 1D nn.Conv1d/Pool1d param form) to (x,)."""
    if isinstance(v, (tuple, list)):
        return (int(v[0]),)
    return (int(v),)


def _triple(v) -> tuple[int, int, int]:
    """Coerce int or 3-tuple to a (d, h, w) triple (nn.Conv3d/Pool3d params)."""
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1]), int(v[2])
    return int(v), int(v), int(v)


def _tensor_meta(node: torch.fx.Node) -> dict[str, Any]:
    tm = node.meta.get("tensor_meta")
    if tm is None:
        raise RuntimeError(f"missing tensor_meta on node {node.name}; ShapeProp failed")
    shape = list(tm.shape)
    dtype = {torch.float32: "f32", torch.float16: "f16", torch.int8: "i8",
             torch.int32: "i32", torch.int64: "i64", torch.bool: "b8"}.get(tm.dtype)
    if dtype is None:
        raise RuntimeError(f"unsupported dtype {tm.dtype} on {node.name}")
    return {"shape": shape, "dtype": dtype, "quant": None}


# ---------------------------------------------------------------------------
# int8 PTQ helpers (per-tensor symmetric)
# ---------------------------------------------------------------------------

# Symmetric int8 has 127 positive levels (we deliberately give up the -128
# slot so multiplier math doesn't need to handle the asymmetric range).
_INT8_RANGE = 127.0

# SUB-BYTE WEIGHT GRIDS.  The same symmetric rule at b bits has 2^(b-1) - 1
# positive levels; b = 8 reproduces _INT8_RANGE exactly, so every existing
# extract is byte-for-byte unchanged.
#
# WHY THE GRID HAS TO BE CHOSEN HERE AND NOT IN THE IMAGE BUILDER.  Every
# Moonshine decoder weight tensor has max|w8| = 127 exactly (_scale_from_max_abs
# saturates), so a board-side restack of the deployed int8 codes to a 63-level
# grid with an exact 127/31 factor folded into the per-dispatch multiplier looks
# free -- no extractor, no lowering.  Measured (Lab B75, 765 utterances, paired
# bootstrap) that double quantisation costs +0.740 WER points [+0.251, +1.238]
# MORE than quantising the float weights direct, because 255 levels do not
# divide into 63 (4.05) and the second rounding is a moire that does not average
# out.  The grid must come from the float weights, which only this file sees.
#
# ACTIVATIONS ARE NOT AFFECTED.  This is a WEIGHT grid: `_record(..., dtype="i8")`
# and every activation scale stay on the int8 rule.  The engine's requantiser
# (mbxr_quant) carries ONE Q0.31 multiplier and ONE shift per dispatch, so it can
# express a per-TENSOR weight scale and nothing finer -- which is why 6 bits is
# the reachable grid and 4 is not (int4 per-tensor: 118.9 % WER, B75).
_WEIGHT_BITS_DEFAULT = 8
_WEIGHT_BITS_SUPPORTED = (8, 6, 4)


def _sym_range(bits: int = 8) -> float:
    """Positive levels of a symmetric `bits`-wide grid: 127, 31, 7."""
    if bits not in _WEIGHT_BITS_SUPPORTED:
        raise NotImplementedError(
            f"weight_bits={bits!r} not supported (have: "
            f"{', '.join(str(b) for b in _WEIGHT_BITS_SUPPORTED)})")
    return float(2 ** (bits - 1) - 1)


def _scale_from_max_abs(t: torch.Tensor, bits: int = 8) -> float:
    """Per-tensor symmetric scale: maps [-max_abs, max_abs] onto [-qmax, qmax]."""
    m = float(t.detach().abs().max().item())
    return max(m, 1e-8) / _sym_range(bits)


def _quantize_per_tensor_sym(t: torch.Tensor, scale: float,
                             bits: int = 8) -> np.ndarray:
    """Codes on the `bits`-wide symmetric grid, stored ONE PER BYTE as int8.

    Sub-byte codes are NOT packed here.  Unpacked codes keep the whole
    downstream -- the numpy golden simulator, kernel_linear_s8, the curated and
    generated C, every max_abs_err gate -- bit-exact and unmodified, because a
    code in [-31, 31] is a perfectly ordinary int8 weight.  That is what makes
    the ACCURACY half of a sub-byte grid shippable on the deployed bitstream
    today, with only the byte saving waiting on RTL.  `pack_sub_byte_rows`
    below is the packing the weight image needs, kept separate for exactly
    that reason.
    """
    qmax = _sym_range(bits)
    q = torch.round(t.detach() / scale).clamp(-qmax, qmax).to(torch.int8)
    return q.cpu().numpy()


def pack_sub_byte_rows(codes: np.ndarray, bits: int) -> np.ndarray:
    """[N, K] int8 codes -> [N, K*bits/8] uint8, little-endian bit order.

    THE BIT ORDER IS THE CONTRACT with the engine's read-port unpacker and with
    mbxr_wimage_build_fn's row_fn: code k of a row occupies bits
    [k*bits, (k+1)*bits) of the row's packed byte string, least-significant
    bit first, so a 64-bit scratchpad word read little-endian yields codes in
    ascending k with no byte swap.  Codes are stored two's-complement in `bits`
    bits; the unpacker sign-extends.

    K*bits must be a multiple of 64 so a row is a whole number of scratchpad
    words -- Moonshine's decoder K of 288 and 1152 give 27 and 108 words at
    6 bits, and 18 and 72 at 4 bits, all exact.
    """
    if bits not in _WEIGHT_BITS_SUPPORTED:
        raise NotImplementedError(f"pack: weight_bits={bits!r} not supported")
    c = np.asarray(codes, dtype=np.int8)
    if c.ndim != 2:
        raise ValueError(f"pack: expected [N, K], got {c.shape}")
    N, K = c.shape
    if bits == 8:
        return c.view(np.uint8)
    if (K * bits) % 64 != 0:
        raise ValueError(
            f"pack: K={K} at {bits} bits is {K * bits} bits per row, not a whole "
            f"number of 64-bit words; the image's row stride would not be integral")
    qmax = int(_sym_range(bits))
    if int(c.max(initial=0)) > qmax or int(c.min(initial=0)) < -qmax:
        raise ValueError(f"pack: codes outside [-{qmax}, {qmax}] for {bits} bits")
    u = (c.astype(np.int32) & ((1 << bits) - 1)).astype(np.uint64)   # two's complement
    out = np.zeros((N, K * bits // 8), dtype=np.uint8)
    # scatter each code into the row's bit string; a code may straddle two bytes
    for k in range(K):
        lo = k * bits
        byte, off = lo // 8, lo % 8
        v = u[:, k] << np.uint64(off)
        out[:, byte] |= (v & np.uint64(0xFF)).astype(np.uint8)
        if off + bits > 8:
            out[:, byte + 1] |= ((v >> np.uint64(8)) & np.uint64(0xFF)).astype(np.uint8)
    return out


def unpack_sub_byte_rows(packed: np.ndarray, K: int, bits: int) -> np.ndarray:
    """Inverse of `pack_sub_byte_rows`: [N, K*bits/8] uint8 -> [N, K] int8.

    The host-side mirror of the read-port unpacker, so the packed image can be
    validated against the unpacked codes before any bitstream exists.
    """
    if bits not in _WEIGHT_BITS_SUPPORTED:
        raise NotImplementedError(f"unpack: weight_bits={bits!r} not supported")
    p = np.asarray(packed, dtype=np.uint8)
    if bits == 8:
        return p.view(np.int8)
    N = p.shape[0]
    out = np.zeros((N, K), dtype=np.int8)
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    for k in range(K):
        lo = k * bits
        byte, off = lo // 8, lo % 8
        v = p[:, byte].astype(np.int32) >> off
        if off + bits > 8:
            v |= p[:, byte + 1].astype(np.int32) << (8 - off)
        v &= mask
        out[:, k] = ((v ^ sign) - sign).astype(np.int8)     # sign-extend
    return out


def sub_byte_row_bytes(K: int, bits: int) -> int:
    """Packed bytes per weight row -- the `Kp` mbxr_wimage_plan_ex must be given.

    The planner derives G = Kp / 8 words per row, so handing it the PACKED row
    width is the whole software-side plan change: K=288 at 6 bits is Kp=216,
    G=27, and every other field falls out.  (The planner does still need the
    true K kept separately: act_extent() sizes the ACTIVATION fetch from
    img->K, and the activations stay int8.)
    """
    if (K * bits) % 8 != 0:
        raise ValueError(f"K={K} at {bits} bits is not a whole number of bytes")
    return K * bits // 8


def _requantize_int(acc: np.ndarray, multiplier: int, shift: int) -> np.ndarray:
    """Bit-exact Python mirror of the requantize step in kernel_linear_s8.

    Implements `(acc * multiplier + (1<<30)) >> 31`, then a positive arithmetic
    right shift with rounding (or a left shift if `shift` is negative).
    Operates in int64 to avoid overflow.
    """
    acc64 = acc.astype(np.int64)
    prod = acc64 * np.int64(multiplier)
    # Round-to-nearest (ties to +inf, matching the kernel's `+ (1<<30)` term).
    prod = (prod + (1 << 30)) >> 31
    if shift > 0:
        round_term = 1 << (shift - 1)
        return (prod.astype(np.int32) + round_term) >> shift
    else:
        return prod.astype(np.int32) << (-shift)


# Targets where the NEW extended-fusion ops (conv2d_silu_s8, conv2d_pool_s8)
# are safe to fire today. Neither op has ANY curated/vectorized kernel yet
# on ANY backend (both are new, first-cut -- see their KernelSpecs in
# reference_kernels.py) -- so firing them always costs the acceleration the
# UNFUSED ops already have there (conv2d_s8's curated RVV/gemmini kernel,
# silu_s8's / maxpool2d_s8's own curated kernels), in exchange for one
# fewer dispatch + no intermediate DRAM round trip. On RVV that trade is a
# clear net loss today: dronet's best-validated RVV config (7,496,398
# cycles) uses a tuned conv2d_s8 AND a 3.44x-optimised maxpool2d_s8: fusing
# them into a reference-only conv2d_pool_s8 would silently regress it.
#
# This list USED to hold {gemmini, gemmini_q31, gemmini_q31_rvv}, on the
# stated assumption that "on Gemmini the trade is directionally the
# intended one" because Gemmini's accumulator drains straight into
# activation+pool hardware. That assumption has now been FALSIFIED by
# FPGA measurement on every entry it contained:
#
#   conv2d_pool_s8  dronet   gemmini_q31       14,147,329 ->    110,818,876   7.84x SLOWER
#   conv2d_silu_s8  yolov8n  gemmini_q31      315,521,575 -> 12,819,955,173  40.6x SLOWER
#   conv2d_pool_s8  dronet   gemmini_q31_rvv    2,478,782 ->    105,675,367  42.6x SLOWER
#
# All three are numerically exact (max_abs_err=0) -- they are pure
# performance losses. Two distinct causes, both structural:
#
#   1. conv2d_silu_s8 has NO curated kernel on ANY backend (its only
#      algorithm is `direct`, the scalar reference), so fusing always
#      discards a curated conv2d_s8 and lands on scalar.
#   2. conv2d_pool_s8's gemmini_tiled_conv_pool is affinity-tagged
#      ('gemmini','gemmini_q31') only -- NOT gemmini_q31_rvv -- so on that
#      target it also falls all the way back to the scalar reference,
#      costing 97% of the model in a single op.
#
# Fusion here is a PREREQUISITE for a win, not a win: it only pays once a
# curated fused kernel exists AND is affinity-tagged for the target. So the
# list is now EMPTY and extended fusion fires nowhere. The --enable-fusion
# flag and all the machinery stay in place; re-add a target here only
# alongside an FPGA measurement showing it beats the unfused path.
#
# extract_graph's IR is otherwise target-independent by design (generated/
# holds target-indep IR; generated/<target>/ holds the target-specific
# code) -- this allowlist is a deliberate, narrow exception scoped to ONLY
# the extended-fusion opt-in path, not a general target-coupling of the IR.
_FUSION_SAFE_TARGETS: frozenset = frozenset({"gemmini_q31_rvv"})  # the prior
# 7.8x-42.6x regressions were the conv2d_pool_s8 fused kernel falling back to
# the SCALAR reference: gemmini_tiled_conv_pool was affinity-tagged
# (gemmini, gemmini_q31) only, so on gemmini_q31_rvv it lost the accelerated
# path entirely. Now that a gemmini_q31_rvv-affined curated fused kernel
# exists (kernels/gemmini_q31_rvv/gemmini_q31_rvv_conv2d_pool_s8_gemmini_
# tiled_conv_pool.c), conv2d_pool_s8 folds the maxpool into the conv mvout on
# this target instead. Re-add other targets only alongside their own FPGA
# measurement + affined curated kernel. Fusion is still opt-in per build via
# --enable-fusion / MB_ENABLE_FUSION=1, so this does not fire for models that
# do not request it.


def _fusion_target_is_safe(fusion_target: "str | None") -> bool:
    """True if extended fusion (conv2d_silu_s8 / conv2d_pool_s8) is allowed
    to fire for the given eventual build target. Fails CLOSED: an unknown
    or unspecified target (fusion_target=None, e.g. a caller that hasn't
    been updated to pass --fusion-target) is treated as unsafe, since the
    risk is a SILENT regression on exactly the targets (rvv, scalar) that
    already have good curated kernels for the unfused ops."""
    return fusion_target in _FUSION_SAFE_TARGETS


def _consumer_clamp_bounds(gm: "torch.fx.GraphModule") -> dict[str, float]:
    """{producer node name: upper bound} for tensors whose EVERY consumer is a
    ReLU or ReLU6 -- i.e. tensors from which the graph provably discards
    everything negative (and, for ReLU6, everything above 6) before any other
    op sees it.

    This is the calibration-side counterpart of the conv->relu fusion that
    already happens on the emit side. Without it, a conv feeding a ReLU6 is
    handed an int8 scale sized to its full signed pre-activation range -- on
    FastDepth's MobileNetV2 encoder that range runs to |x|~11-16 while the
    only values the network goes on to USE lie in [0, 6], so a third to a half
    of the 255 codes are spent representing values the very next op deletes.
    ReLU6 in particular keeps its input's scale (see the relu6_s8 emit), so
    that waste is inherited by the post-activation tensor too, and then by
    everything downstream of it.

    Empty (and therefore a complete no-op) unless MB_INT8_CLAMP_AWARE_RANGES=1.
    """
    if os.environ.get("MB_INT8_CLAMP_AWARE_RANGES", "0") != "1":
        return {}
    mods = dict(gm.named_modules())

    def _clamp_hi_of(n) -> "float | None":
        """The upper clamp this node applies, or None if it is not a clamp."""
        if n.op == "call_module":
            m = mods.get(str(n.target))
            if isinstance(m, torch.nn.ReLU6):
                return 6.0
            if isinstance(m, torch.nn.ReLU):
                return float("inf")
            if isinstance(m, torch.nn.Hardtanh) and m.min_val == 0.0:
                return float(m.max_val)
        if n.op == "call_function":
            if n.target in (torch.relu, torch.nn.functional.relu):
                return float("inf")
            if n.target is torch.nn.functional.relu6:
                return 6.0
        if n.op == "call_method" and n.target == "relu":
            return float("inf")
        return None

    out: dict[str, float] = {}
    for node in gm.graph.nodes:
        if node.op in ("output", "placeholder"):
            continue
        users = list(node.users)
        if not users:
            continue
        his = [_clamp_hi_of(u) for u in users]
        # EVERY consumer must clamp, or some other op still sees the raw
        # tensor and narrowing its range would be a real loss.
        if any(h is None for h in his):
            continue
        out[node.name] = min(his)
    return out


_GELU_NEG_FLOOR = 8.0


def _gelu_only_consumers(gm: "torch.fx.GraphModule") -> set:
    """Node names whose EVERY consumer is an exact GELU -- empty unless
    MB_INT8_GELU_AWARE_RANGES=1.

    The GELU counterpart of _consumer_clamp_bounds. A convolution feeding a GELU can
    carry a negative tail two orders of magnitude beyond its positive range --
    Moonshine's stem conv3 spans -1,390 .. +29 on real speech -- and a per-tensor
    max-abs scale sized to that tail leaves the GELU a handful of codes over its whole
    positive range. Measured on Moonshine: the int8 encoder output's cosine against
    float moves from 0.56 to 0.78 with this (and the collapse at that one tensor goes);
    what remains is the per-tensor int8 grid elsewhere, which this does not touch.
    GELU(x <= -8) is 0 to 1e-15, so the scale only has to span
    max(positive max, min(negative max, 8)); anything more negative saturates at the
    producer's int8 floor, which GELU maps to the same 0. Off by default: stock
    calibration, byte-identical IR.
    """
    if os.environ.get("MB_INT8_GELU_AWARE_RANGES", "0") != "1":
        return set()
    mods = dict(gm.named_modules())

    def _is_gelu(n) -> bool:
        if n.op == "call_module":
            m = mods.get(str(n.target))
            return isinstance(m, torch.nn.GELU) and getattr(m, "approximate", "none") == "none"
        if n.op == "call_function":
            return (n.target is torch.nn.functional.gelu
                    and n.kwargs.get("approximate", "none") == "none")
        return False

    out = set()
    for node in gm.graph.nodes:
        if node.op in ("output", "placeholder"):
            continue
        users = list(node.users)
        if users and all(_is_gelu(u) for u in users):
            out.add(node.name)
    return out


def _sim_conv2d_int32_acc(in_4d: np.ndarray, w_q: np.ndarray, b_q: np.ndarray,
                          sh: dict, input_offset: int, filter_offset: int
                          ) -> np.ndarray:
    """Direct sliding-window int32 conv accumulate — the pre-requantize
    stage shared by the conv2d_s8/conv2d_s8_pc and conv2d_silu_s8 IR
    simulator branches (extract_int8's numpy golden). Slow but bit-exact
    against kernel_conv2d_s8 / kernel_conv2d_silu_s8's own accumulate loop
    (both reference C impls, and every algorithm candidate, use the same
    acc = bias + sum((in + input_offset) * (w + filter_offset)) order).
    """
    return _conv2d_acc_exact(in_4d, w_q, b_q, sh, input_offset, filter_offset)


def _conv2d_acc_exact(in_4d, w_q, b_q, sh, input_offset, filter_offset) -> np.ndarray:
    """The int32 conv accumulator, as ONE integer matrix product instead of a Python
    loop per output element.

    Same function, not an approximation: every tap is (x + input_offset) *
    (w + filter_offset) with x = 0 outside the input (the loop form's
    `in_row = input_offset` for an out-of-range tap), summed exactly in int64 and
    then taken to int32 the way the loop form's int32 `+=` wraps. The loop form took
    hours on Moonshine's stem (conv2: 576 x 288 x 7 x 331 Python iterations); this
    takes a second.
    """
    N, IC, IH, IW = (int(sh["N"]), int(sh["IC"]), int(sh["IH"]), int(sh["IW"]))
    OC, OH, OW = int(sh["OC"]), int(sh["OH"]), int(sh["OW"])
    KH, KW = int(sh["KH"]), int(sh["KW"])
    SH, SW = int(sh["SH"]), int(sh["SW"])
    PH, PW = int(sh["PH"]), int(sh["PW"])
    x = np.asarray(in_4d).reshape(N, IC, IH, IW).astype(np.int64)
    # Pad far enough for every tap the output extent can reach, on both sides.
    ph_hi = max(0, (OH - 1) * SH + KH - PH - IH)
    pw_hi = max(0, (OW - 1) * SW + KW - PW - IW)
    xp = np.pad(x, ((0, 0), (0, 0), (PH, ph_hi), (PW, pw_hi))) + int(input_offset)
    out = np.zeros((N, OC, OH, OW), dtype=np.int64)
    w = (np.asarray(w_q).reshape(OC, IC, KH, KW).astype(np.int64)
         + int(filter_offset)).reshape(OC, -1)
    for n in range(N):
        win = np.lib.stride_tricks.sliding_window_view(xp[n], (KH, KW), axis=(1, 2))
        win = win[:, : (OH - 1) * SH + 1: SH, : (OW - 1) * SW + 1: SW]   # [IC,OH,OW,KH,KW]
        cols = np.ascontiguousarray(win.transpose(1, 2, 0, 3, 4)).reshape(OH * OW, -1)
        out[n] = (cols @ w.T).T.reshape(OC, OH, OW)
    out += np.asarray(b_q).astype(np.int64).reshape(1, OC, 1, 1)
    return out.astype(np.int32)


def _requantize_multiplier_shift(real_mult: float) -> tuple[int, int]:
    """Decompose `real_mult` (typically < 1) into (Q0.31 multiplier, shift).

    Convention matches CMSIS-NN / muRISCV-NN: the kernel computes
        acc = (int32_t)(((int64_t)acc * multiplier + (1 << 30)) >> 31);
        acc = (acc + (1 << (shift - 1))) >> shift;   if shift > 0
        acc = acc << -shift;                         if shift < 0
    Multiplier is in [2^30, 2^31), shift adjusts the binary point.
    """
    if real_mult <= 0.0:
        return 0, 0
    # Decompose into mantissa in [0.5, 1.0) and integer exponent.
    mantissa, exp = np.frexp(real_mult)
    multiplier = int(round(mantissa * (1 << 31)))
    if multiplier == (1 << 31):
        multiplier //= 2
        exp += 1
    shift = -exp  # positive shift = right shift after the Q0.31 multiply
    if multiplier > 0x7FFFFFFF:
        multiplier = 0x7FFFFFFF
    return int(multiplier), int(shift)


# ---------------------------------------------------------------------------
# int8 golden-simulator primitives. These are the single source of truth for
# the per-op integer math used both by the standalone op branches and by the
# fused conv2d_batchnorm2d(_silu)_s8 branches — keeping them identical is what
# guarantees a fused op's golden is bit-exact with the unfused conv+bn(+silu)
# it replaces (and hence with the composed C reference kernel).
# ---------------------------------------------------------------------------

def _sim_conv2d_s8(in_arr, sh, q, w_q, b_q):
    """int8 conv2d + Q0.31 requantize (direct sliding window). Weights are
    OIHW ([OC, IC, KH, KW]) — the raw pre-pack layout stored in the blob."""
    in_4d = in_arr.reshape(sh["N"], sh["IC"], sh["IH"], sh["IW"]).astype(np.int32)
    out = _conv2d_acc_exact(in_4d, w_q, b_q, sh, q["input_offset"], q["filter_offset"])
    M_, s_ = int(q["output_multiplier"]), int(q["output_shift"])
    if os.environ.get("MB_SIM_GEMMINI_TILED") == "1" and not (
            sh["KH"] != sh["KW"] or sh["SH"] != sh["SW"] or sh["PH"] != sh["PW"] or q["input_offset"]
            or q["filter_offset"] or q["output_offset"] or s_ < 0 or s_ > 30):
        # hw-suite fs-nets: host emulation of the H8f Gemmini conv2d_s8 kernel gemmini_tiled_conv (with row bands: no
        # workspace fallback), as hw_yolo's gemmini_tiled_emul.py (Spike-validated): acc' = acc + 1,
        # scale = s == 0 ? M : (M + 2^(s-1)) >> s, y = sat8((acc' * scale + 2^30) >> 31), clamp to the activation range.
        # Opt-in (host task-metric gates only); never on for an IR / golden that a build verifies against.
        sc_ = M_ if s_ == 0 else (M_ + (1 << (s_ - 1))) >> s_
        y = ((out.astype(np.int64) + 1) * np.int64(sc_) + (1 << 30)) >> 31
        y = np.clip(np.clip(y, -128, 127), q["activation_min"], q["activation_max"])
        return y.astype(np.int8)
    scaled = _requantize_int(out, M_, s_)
    scaled += q["output_offset"]
    scaled = np.clip(scaled, q["activation_min"], q["activation_max"])
    return scaled.astype(np.int8)


def _sim_depthwise_conv2d_s8(in_arr, sh, q, w_q, b_q):
    """Depthwise int8 conv: output channel c depends ONLY on input channel c.

    Delegates to _sim_conv2d_s8 one channel at a time with a 1-in/1-out shape
    rather than reimplementing the sliding window and the Q0.31 requantize.
    That makes the depthwise golden bit-identical to the standard-conv golden
    BY CONSTRUCTION -- if the requantize is ever changed, both move together
    instead of silently diverging.

    The shape carries IC=1 (channels per group) and `groups`==OC, matching the
    schema already used by ViNT's int8 graph, so the real channel count comes
    from `groups`.
    """
    C = int(sh.get("groups", sh["OC"]))
    N, IH, IW = int(sh["N"]), int(sh["IH"]), int(sh["IW"])
    OH, OW = int(sh["OH"]), int(sh["OW"])
    in_4d = in_arr.reshape(N, C, IH, IW)
    w_q = np.asarray(w_q)
    b_q = np.asarray(b_q)
    out = np.zeros((N, C, OH, OW), dtype=np.int8)
    sub = dict(sh)
    sub["IC"] = 1
    sub["OC"] = 1
    for c in range(C):
        r = _sim_conv2d_s8(in_4d[:, c:c + 1].reshape(-1), sub, q,
                           w_q[c:c + 1], b_q[c:c + 1])
        out[:, c] = r.reshape(N, OH, OW)
    return out.reshape(-1)


def _sim_depthwise_conv2d_s8_pc(in_arr, sh, q, w_q, b_q, mult, shift):
    """Depthwise int8 conv with PER-CHANNEL weight scales.

    Same structure as _sim_depthwise_conv2d_s8 -- delegate one channel at a
    time so the sliding window and the requantize are not reimplemented -- but
    each channel carries its own (multiplier, shift), so the per-channel call
    is to the scalar requantize with THAT channel's pair. Keeping the
    delegation means this stays bit-identical to the per-tensor golden
    whenever every channel happens to share a scale.
    """
    C = int(sh.get("groups", sh["OC"]))
    N, IH, IW = int(sh["N"]), int(sh["IH"]), int(sh["IW"])
    OH, OW = int(sh["OH"]), int(sh["OW"])
    in_4d = in_arr.reshape(N, C, IH, IW)
    w_q = np.asarray(w_q)
    b_q = np.asarray(b_q)
    out = np.zeros((N, C, OH, OW), dtype=np.int8)
    sub = dict(sh)
    sub["IC"] = 1
    sub["OC"] = 1
    for c in range(C):
        qc = dict(q)
        qc["output_multiplier"] = int(mult[c])
        qc["output_shift"] = int(shift[c])
        r = _sim_conv2d_s8(in_4d[:, c:c + 1].reshape(-1), sub, qc,
                           w_q[c:c + 1], b_q[c:c + 1])
        out[:, c] = r.reshape(N, OH, OW)
    return out.reshape(-1)


def _sim_batchnorm2d_s8(in_arr, sh, q, scale_pc, bias_pc):
    """Per-channel BN affine on int8: dequant → gamma*x+beta → requant+clamp."""
    scale_pc = scale_pc.astype(np.float32)
    bias_pc = bias_pc.astype(np.float32)
    in_4d = in_arr.reshape(sh["N"], sh["C"], sh["H"], sh["W"]).astype(np.float32)
    scale_in = np.float32(q["scale_in"])
    scale_out = np.float32(q["scale_out"])
    fv = in_4d * scale_in
    y = scale_pc[None, :, None, None] * fv + bias_pc[None, :, None, None]
    v = np.round(y / scale_out).astype(np.int32)
    v = np.clip(v, q["activation_min"], q["activation_max"])
    return v.astype(np.int8)


def _sim_silu_s8(in_arr, q):
    """int8 SiLU: dequant → x*sigmoid(x) → requant+clamp."""
    fv = in_arr.astype(np.float32) * np.float32(q["scale_in"])
    silu_out = fv / (np.float32(1.0) + np.exp(-fv).astype(np.float32))
    v = np.round(silu_out.astype(np.float32) / np.float32(q["scale_out"])).astype(np.int32)
    v = np.clip(v, q["activation_min"], q["activation_max"])
    return v.astype(np.int8)


class _MbLeafTracer(torch.fx.Tracer):
    """torch.fx.Tracer that also keeps modules declaring `mb_fx_leaf = True` whole.

    A model can then hand the int8 extractor ONE node for a construct that has a
    single kernel (Moonshine's rotary embedding: one `rope_s8` dispatch) instead of
    the eight-node slice/neg/stack/flatten/cat subgraph it would trace to. Only the
    attribute changes anything; torch's own leaf rule is kept for everything else.
    """

    def is_leaf_module(self, m, module_qualified_name):
        if getattr(m, "mb_fx_leaf", False):
            return True
        return super().is_leaf_module(m, module_qualified_name)


def _mb_symbolic_trace(model: torch.nn.Module) -> "torch.fx.GraphModule":
    """torch.fx.symbolic_trace, unless the model declares an `mb_fx_leaf` module.

    A model that declares none takes torch.fx.symbolic_trace itself, so every graph
    that traced before this existed traces identically."""
    if not any(getattr(m, "mb_fx_leaf", False) for m in model.modules()):
        return torch.fx.symbolic_trace(model)
    tracer = _MbLeafTracer()
    graph = tracer.trace(model)
    return torch.fx.GraphModule(tracer.root, graph, model.__class__.__name__)


def _golden_c_float() -> bool:
    """MB_INT8_GOLDEN_C_FLOAT=1: simulate the float-tail ops the way their C
    reference evaluates them, so the golden is bit-exact against the device.

    The default simulator for add_s8, mul_s8, softmax_s8, matmul_s8, gelu_s8 and
    layernorm_s8 is close to, but not the same arithmetic as, the reference C:
    softmax and matmul evaluate in float64 where the C is float32, gelu divides by
    scale_out in float64, layernorm pairwise-sums where the C sums sequentially and
    uses the float64 scale where the C sees the float32 literal, and add_s8 rounds
    half-to-even (np.round) where the C calls roundf. On a block of a few hundred
    elements none of that lands on a rounding boundary. On Moonshine's encoder --
    5.8 M attention-score and 1.3 M softmax elements -- it does, and a golden that
    disagrees with the reference kernels by an LSB is not a golden.

    OFF by default, so every existing model's io.npz is byte-identical. The ops that
    first appear alongside this switch (tanh_s8, groupnorm_s8, rope_s8, matmul_b_s8,
    permute4_s8) are always simulated the C way: they have no earlier golden to keep.
    """
    return os.environ.get("MB_INT8_GOLDEN_C_FLOAT", "0") == "1"


def _rha64(x):
    """roundf / round, half away from zero, applied to the value as a float64.

    A float32 array must be widened BEFORE adding 0.5: in float32,
    0.49999997f + 0.5f rounds to 1.0f and floor() then returns 1, where roundf
    returns 0."""
    return _round_half_away(np.asarray(x).astype(np.float64))


def _exp32(x32: np.ndarray) -> np.ndarray:
    """expf, as the nearest float32 to the (float64) exponential of a float32."""
    return np.exp(x32.astype(np.float64)).astype(np.float32)


class _CaptureTensors(torch.fx.Interpreter):
    """FX Interpreter that records every tensor produced by every node."""
    def __init__(self, gm):
        super().__init__(gm)
        self.tensors: dict[str, torch.Tensor] = {}

    def run_node(self, n):
        result = super().run_node(n)
        if isinstance(result, torch.Tensor):
            self.tensors[n.name] = result.detach().clone()
        return result


def _promote_ops_to_fp16(ops, fp16_names, tensors_meta, weights_blob,
                         fp32_stash) -> list[str]:
    """Mixed precision: turn every op whose IR name is in `fp16_names` from its
    int8 (`*_s8`) kind into the fp16 (`*_f16`) kind, re-store its weights as
    float16 from the fp32 stash, and mark its output (and, for an LSTM, its
    recurrent state) as dtype f16. Everything else stays int8; the int8<->fp16
    boundaries are materialized afterwards by `_insert_casts_i8_f16`.

    Why this exists: the fused sensor net's compute bulk is its int8 encoders,
    but its accuracy is dominated by the recurrent tail. A per-tensor int8
    3-layer LSTM loses the answer; the same tail in fp16 costs ~5% of the
    dispatch time. So precision is chosen per op, not per model.

    Returns the names of the ops that were actually promoted (so a spec naming
    an op that is not in the graph is reported rather than silently ignored).
    """
    promoted: list[str] = []
    out_ops: list[dict] = []
    for op in ops:
        out_ops.append(op)
        if op["name"] not in fp16_names:
            op.setdefault("precision", "int8")
            continue
        op["precision"] = "fp16"
        if op["op"] in _NO_F16_FORM:
            raise NotImplementedError(
                f"int8 extract: fp16 promotion of {op['op']} ({op['name']}) is "
                f"not supported: its fused activation / pool has no _f16 kernel")
        if op["op"].endswith("_s8"):
            op["op"] = op["op"][:-3] + "_f16"
        if op["op"] == "avgpool2d_f16":
            # hw-suite fs-nets: a global average pool (kernel = input, 1 x 1 output) promotes to the existing
            # adaptive_avg_pool2d_f16 kernel (there is no avgpool2d_f16 kernel); same N / C / IH / IW / OH / OW fields
            sh_ = op["shape"]
            if not (sh_.get("OH") == 1 and sh_.get("OW") == 1 and sh_.get("KH") == sh_.get("IH")
                    and sh_.get("KW") == sh_.get("IW") and not sh_.get("PH") and not sh_.get("PW")):
                raise NotImplementedError(f"int8 extract: fp16 promotion of a non-global avgpool ({op['name']})")
            op["op"] = "adaptive_avg_pool2d_f16"
        promoted.append(op["name"])
        relu = _materialize_fused_activation_f16(op, tensors_meta)
        if relu is not None:
            out_ops.append(relu)

        if op["op"] == "lstm_f16":
            # The int8 cell carries separate int32-quantized b_ih / b_hh in the
            # accumulator domain; the fp16 cell takes ONE float bias, so fold
            # them here (PyTorch adds both anyway).
            b_key, bh_key = op.get("bias"), op.get("bias_hh")
            if b_key and b_key in fp32_stash:
                folded = fp32_stash[b_key].astype(np.float32)
                if bh_key and bh_key in fp32_stash:
                    folded = folded + fp32_stash[bh_key].astype(np.float32)
                weights_blob[b_key] = folded.astype(np.float16)
            op.pop("bias_hh", None)
            for wk in ("weight", "weight_hh"):
                key = op.get(wk)
                if key and key in fp32_stash:
                    weights_blob[key] = fp32_stash[key].astype(np.float16)
        else:
            for wk in ("weight", "bias", "weight_hh", "bias_hh"):
                key = op.get(wk)
                if key and key in fp32_stash:
                    weights_blob[key] = fp32_stash[key].astype(np.float16)
                elif key and key in weights_blob and np.asarray(weights_blob[key]).dtype.kind == "f":
                    # float parameters the int8 op already keeps unquantized (batchnorm2d_s8's folded
                    # per-channel scale / bias) have no stash entry: the _f16 kernel reads them as
                    # _Float16, so store them as such rather than leaving fp32 bytes behind a
                    # _Float16 pointer.
                    weights_blob[key] = np.asarray(weights_blob[key]).astype(np.float16)
                elif key and key in weights_blob:
                    raise RuntimeError(
                        f"int8 extract: fp16 promotion of {op['name']}: integer {wk} {key} has no "
                        f"fp32 stash entry to re-store as float16")

        # Outputs and recurrent state become f16 surfaces.
        touched = list(op.get("outputs", []))
        st = op.get("state")
        if isinstance(st, dict):
            touched += [v for v in st.values() if v]
        elif isinstance(st, (list, tuple)):
            touched += [v for v in st if v]
        for t in touched:
            if t in tensors_meta:
                meta = dict(tensors_meta[t])
                meta["dtype"] = "f16"
                meta["quant"] = None
                tensors_meta[t] = meta
    ops[:] = out_ops
    return promoted


# int8 op kinds that fuse a non-clamp epilogue (SiLU LUT, max-pool, BN sub-op)
# and have no _f16 kernel to promote to.
_NO_F16_FORM = ("conv2d_silu_s8", "conv2d_pool_s8", "conv2d_batchnorm2d_s8",
                "conv2d_batchnorm2d_silu_s8")

# Promoted kinds whose int8 form carries its activation in the requantize clamp
# (activation_min / activation_max) but whose _f16 kernel has no activation
# argument.
_F16_CLAMP_FUSED_KINDS = ("conv2d_f16", "depthwise_conv2d_f16", "linear_f16",
                          "add_f16", "batchnorm2d_f16")


def _materialize_fused_activation_f16(op: dict, tensors_meta: dict):
    """An int8 op with a fused ReLU clamps at activation_min = 0 in its
    requantize; the fp16 kernel it is promoted to (conv2d_f16,
    depthwise_conv2d_f16, ...) takes no activation, so promoting it alone
    would silently drop the ReLU. Split it: the promoted op writes a new
    `<out>__pre_act` f16 tensor and an explicit `relu_f16` op writes the
    original output name (which is the absorbed ReLU node's name), so every
    consumer is unchanged. Returns the new op, or None when the op carries no
    fused activation.

    The int8 extractor fuses only ReLU into a clamp (ReLU6 stays a standalone
    relu6_s8, which promotes to relu6_f16), so (0, 127) is the one clamp
    recognised here; any other narrowed clamp raises rather than guessing what
    real-valued bound it encoded."""
    if op["op"] not in _F16_CLAMP_FUSED_KINDS:
        return None
    q = op.get("quant") or {}
    lo = int(q.get("activation_min", -128))
    hi = int(q.get("activation_max", 127))
    if (lo, hi) == (-128, 127):
        return None
    if (lo, hi) != (0, 127):
        raise NotImplementedError(
            f"int8 extract: {op['name']} has fused clamp [{lo}, {hi}]; only a "
            f"fused ReLU ([0, 127]) can be materialized for its fp16 promotion")
    out = op["outputs"][0]
    pre = f"{out}__pre_act"
    meta = dict(tensors_meta[out])
    meta["dtype"] = "f16"
    meta["quant"] = None
    tensors_meta[pre] = meta
    tensors_meta[out] = dict(meta)
    op["outputs"] = [pre] + list(op["outputs"][1:])
    op["fused_activation_materialized"] = "relu"
    n = 1
    for d in meta["shape"]:
        n *= int(d)
    return {
        "name": f"{op['name']}.relu",
        "op": "relu_f16",
        "precision": "fp16",
        "inputs": [pre],
        "outputs": [out],
        "shape": {"n": n},
    }


def _read_fp16_island_list(spec: str) -> "set[str]":
    """An fp16 island list for any network: either comma-separated IR op names or
    `@path` / a path ending in .json naming a JSON list of op names (or a dict with
    an 'fp16_ops' list, the shape get_precision_spec() returns). Used by --fp16-ops
    and MB_FP16_ISLANDS, so a run.sh flow can pass a network's islands without code."""
    spec = spec.strip()
    if spec.startswith("@") or spec.endswith(".json"):
        with open(spec.lstrip("@")) as fh:
            obj = json.load(fh)
        if isinstance(obj, dict):
            obj = obj.get("fp16_ops", [])
        return {str(t).strip() for t in obj if str(t).strip()}
    return {t.strip() for t in spec.split(",") if t.strip()}


def _insert_casts_i8_f16(ops, tensors_meta, scales) -> list[dict]:
    """Materialize `cast_i8_to_f16` / `cast_f16_to_i8` ops at int8<->fp16 tensor
    boundaries. Same pass as `_ExportWalker.insert_casts` in
    extract_graph_export.py, applied to the FX int8 IR -- mixed precision is a
    property of the assembled graph, so each op's emit code stays
    single-precision.
    """
    def consumer_dtype(op) -> str:
        p = op.get("precision")
        if p is None:
            p = "fp16" if op["op"].endswith("_f16") else "int8"
        return "f16" if p == "fp16" else "i8"

    new_ops: list[dict] = []
    cast_intermediates: dict[tuple[str, str], str] = {}
    for op in ops:
        dst = consumer_dtype(op)
        for i, in_name in enumerate(op.get("inputs", [])):
            meta = tensors_meta.get(in_name)
            if meta is None:
                continue
            src = meta.get("dtype", "i8")
            if src == dst or (src, dst) not in (("i8", "f16"), ("f16", "i8")):
                continue
            key = (in_name, dst)
            cast_out = cast_intermediates.get(key)
            if cast_out is None:
                cast_out = f"{in_name}__cast_{dst}"
                scale = scales.get(in_name, 1e-8)
                kind = ("cast_i8_to_f16" if (src == "i8" and dst == "f16")
                        else "cast_f16_to_i8")
                tensors_meta[cast_out] = {
                    "shape": list(meta["shape"]),
                    "dtype": dst,
                    "quant": (None if dst == "f16" else
                              {"scale": float(scale), "zero_point": 0}),
                }
                n = 1
                for d in meta["shape"]:
                    n *= int(d)
                new_ops.append({
                    "name": cast_out,
                    "op": kind,
                    "precision": "fp16" if dst == "f16" else "int8",
                    "inputs": [in_name],
                    "outputs": [cast_out],
                    "shape": {"n": n},
                    "quant": {"scale": float(scale), "zero_point": 0},
                })
                cast_intermediates[key] = cast_out
            op["inputs"][i] = cast_out
        new_ops.append(op)
    return new_ops


# ---- fp16 island simulators (mixed precision) ---------------------------
# Each mirrors its KernelSpec.reference_impl in pipeline/reference_kernels.py:
# _Float16 storage, every load widened to float32, the accumulator float32 in
# the reference's own loop order (acc = bias; acc += v * w per tap, product
# and sum each rounded to float32 -- no fused multiply-add), one rounding to
# fp16 at the store. An out-of-bounds tap the reference skips is added here as
# a zero product, which leaves a float32 sum unchanged. All of them take a
# leading batch dimension inferred from the array, so the same code serves the
# N=1 golden and a batched accuracy walk.

def _sim_conv2d_f16(in_arr, sh, w16, b16):
    """kernel_conv2d_f16 (groups=1, dilation DH/DW)."""
    IC, IH, IW = int(sh["IC"]), int(sh["IH"]), int(sh["IW"])
    OC, KH, KW = int(sh["OC"]), int(sh["KH"]), int(sh["KW"])
    SH, SW, PH, PW = int(sh["SH"]), int(sh["SW"]), int(sh["PH"]), int(sh["PW"])
    DH, DW = int(sh.get("DH", 1)), int(sh.get("DW", 1))
    OH = (IH + 2 * PH - DH * (KH - 1) - 1) // SH + 1
    OW = (IW + 2 * PW - DW * (KW - 1) - 1) // SW + 1
    x = np.asarray(in_arr).astype(np.float16).astype(np.float32).reshape(-1, IC, IH, IW)
    N = x.shape[0]
    ph_hi = max(0, (OH - 1) * SH + DH * (KH - 1) - PH - IH + 1)
    pw_hi = max(0, (OW - 1) * SW + DW * (KW - 1) - PW - IW + 1)
    xp = np.pad(x, ((0, 0), (0, 0), (PH, ph_hi), (PW, pw_hi)))
    w = np.asarray(w16).astype(np.float16).astype(np.float32).reshape(OC, IC, KH, KW)
    acc = np.zeros((N, OC, OH, OW), dtype=np.float32)
    if b16 is not None:
        acc += np.asarray(b16).astype(np.float16).astype(np.float32).reshape(1, OC, 1, 1)
    prod = np.empty_like(acc)
    for ic in range(IC):
        for kh in range(KH):
            h0 = kh * DH
            for kw in range(KW):
                w0 = kw * DW
                tap = xp[:, ic, h0:h0 + (OH - 1) * SH + 1:SH, w0:w0 + (OW - 1) * SW + 1:SW]
                np.multiply(tap[:, None, :, :], w[:, ic, kh, kw].reshape(1, OC, 1, 1), out=prod)
                acc += prod
    return acc.astype(np.float16)


def _sim_depthwise_conv2d_f16(in_arr, sh, w16, b16):
    """kernel_depthwise_conv2d_f16 (groups == IC == OC, no dilation argument)."""
    C, IH, IW = int(sh["OC"]), int(sh["IH"]), int(sh["IW"])
    KH, KW = int(sh["KH"]), int(sh["KW"])
    SH, SW, PH, PW = int(sh["SH"]), int(sh["SW"]), int(sh["PH"]), int(sh["PW"])
    if int(sh.get("DH", 1)) != 1 or int(sh.get("DW", 1)) != 1:
        raise NotImplementedError("depthwise_conv2d_f16 has no dilation argument")
    OH = (IH + 2 * PH - KH) // SH + 1
    OW = (IW + 2 * PW - KW) // SW + 1
    x = np.asarray(in_arr).astype(np.float16).astype(np.float32).reshape(-1, C, IH, IW)
    N = x.shape[0]
    ph_hi = max(0, (OH - 1) * SH + KH - PH - IH)
    pw_hi = max(0, (OW - 1) * SW + KW - PW - IW)
    xp = np.pad(x, ((0, 0), (0, 0), (PH, ph_hi), (PW, pw_hi)))
    w = np.asarray(w16).astype(np.float16).astype(np.float32).reshape(C, KH, KW)
    acc = np.zeros((N, C, OH, OW), dtype=np.float32)
    if b16 is not None:
        acc += np.asarray(b16).astype(np.float16).astype(np.float32).reshape(1, C, 1, 1)
    prod = np.empty_like(acc)
    for kh in range(KH):
        for kw in range(KW):
            tap = xp[:, :, kh:kh + (OH - 1) * SH + 1:SH, kw:kw + (OW - 1) * SW + 1:SW]
            np.multiply(tap, w[:, kh, kw].reshape(1, C, 1, 1), out=prod)
            acc += prod
    return acc.astype(np.float16)


def _sim_upsample_nearest_f16(in_arr, sh):
    """kernel_upsample_nearest_f16: output[oh, ow] = input[oh/scale, ow/scale]."""
    s = int(sh["scale"])
    t = np.asarray(in_arr).astype(np.float16).reshape(-1, int(sh["C"]), int(sh["IH"]), int(sh["IW"]))
    return np.repeat(np.repeat(t, s, axis=2), s, axis=3)


def _sim_add_f16(a, b):
    """kernel_add_f16: output[i] = (_Float16)((float)a[i] + (float)b[i])."""
    a = np.asarray(a).astype(np.float16).astype(np.float32)
    b = np.asarray(b).astype(np.float16).astype(np.float32)
    if a.shape != b.shape:
        a, b = a.reshape(-1), b.reshape(-1)
    return (a + b).astype(np.float16)


def _sim_relu_f16(x):
    """kernel_relu_f16: v > 0 ? v : 0, compared and stored in _Float16."""
    v = np.asarray(x).astype(np.float16)
    return np.where(v > np.float16(0), v, np.float16(0)).astype(np.float16)


def _sim_relu6_f16(x):
    """kernel_relu6_f16 (the fp16 variant synthesized from kernel_relu6):
    float v = input[i]; clamp to [0, 6] in float; one rounding at the store."""
    v = np.asarray(x).astype(np.float16).astype(np.float32)
    v = np.where(v < np.float32(0), np.float32(0), v)
    v = np.where(v > np.float32(6), np.float32(6), v)
    return v.astype(np.float16)


def _sim_silu_f16(x):
    """kernel_silu_f16: float v = input[i]; s = 1 / (1 + expf(-v)); output = (_Float16)(v * s)."""
    v = np.asarray(x).astype(np.float16).astype(np.float32)
    s = (np.float32(1.0) / (np.float32(1.0) + _exp32(-v))).astype(np.float32)
    return (v * s).astype(np.float16)


def _sim_sigmoid_f16(x):
    """kernel_sigmoid_f16: (_Float16)(1 / (1 + expf(-(float)input[i])))."""
    v = np.asarray(x).astype(np.float16).astype(np.float32)
    return (np.float32(1.0) / (np.float32(1.0) + _exp32(-v))).astype(np.float16)


def _sim_maxpool2d_f16(in_arr, sh):
    """kernel_maxpool2d_f16: max over the (dilated) window, OOB taps at -65504 (the most-negative
    finite _Float16) so they never win; a max of fp16 values is exact."""
    C, IH, IW = int(sh["C"]), int(sh["IH"]), int(sh["IW"])
    KH, KW, SH, SW = int(sh["KH"]), int(sh["KW"]), int(sh["SH"]), int(sh["SW"])
    PH, PW = int(sh.get("PH", 0)), int(sh.get("PW", 0))
    DH, DW = int(sh.get("DH", 1)), int(sh.get("DW", 1))
    OH, OW = int(sh["OH"]), int(sh["OW"])
    x = np.asarray(in_arr).astype(np.float16).reshape(-1, C, IH, IW)
    ph_hi = max(PH, (OH - 1) * SH + DH * (KH - 1) - PH - IH + 1)
    pw_hi = max(PW, (OW - 1) * SW + DW * (KW - 1) - PW - IW + 1)
    xp = np.pad(x, ((0, 0), (0, 0), (PH, ph_hi), (PW, pw_hi)), constant_values=np.float16(-65504.0))
    out = None
    for kh in range(KH):
        for kw in range(KW):
            h0, w0 = kh * DH, kw * DW
            tap = xp[:, :, h0:h0 + (OH - 1) * SH + 1:SH, w0:w0 + (OW - 1) * SW + 1:SW]
            out = tap.copy() if out is None else np.maximum(out, tap)
    return out


def _sim_batchnorm2d_f16(in_arr, sh, scale16, bias16, relu: bool):
    """kernel_batchnorm2d_f16: (_Float16)(scale[c] * x + bias[c]) in float32 (the kernel takes no
    activation; `relu` is only for an IR whose fused ReLU was not materialized as relu_f16)."""
    x = np.asarray(in_arr).astype(np.float16).astype(np.float32).reshape(
        -1, int(sh["C"]), int(sh["H"]), int(sh["W"]))
    sc = np.asarray(scale16).astype(np.float16).astype(np.float32).reshape(1, -1, 1, 1)
    bi = np.asarray(bias16).astype(np.float16).astype(np.float32).reshape(1, -1, 1, 1)
    y = (sc * x + bi).astype(np.float16)
    return np.maximum(y, np.float16(0)) if relu else y


_F16_ISLAND_SIM_OPS = ("conv2d_f16", "depthwise_conv2d_f16", "upsample_nearest_f16",
                       "add_f16", "relu_f16", "relu6_f16", "silu_f16", "sigmoid_f16",
                       "maxpool2d_f16", "batchnorm2d_f16", "mul_f16", "mul_c1_f16",
                       "adaptive_avg_pool2d_f16", "linear_f16")


def _sim_f16_island_op(op, activations, weights_blob) -> None:
    """Run one fp16-island op of a mixed int8/fp16 IR (see _F16_ISLAND_SIM_OPS)
    on `activations` in place."""
    k = op["op"]
    a0 = activations[op["inputs"][0]]
    out = op["outputs"][0]
    if k == "conv2d_f16":
        b = weights_blob[op["bias"]] if op.get("bias") else None
        activations[out] = _sim_conv2d_f16(a0, op["shape"], weights_blob[op["weight"]], b)
    elif k == "depthwise_conv2d_f16":
        b = weights_blob[op["bias"]] if op.get("bias") else None
        activations[out] = _sim_depthwise_conv2d_f16(a0, op["shape"], weights_blob[op["weight"]], b)
    elif k == "upsample_nearest_f16":
        activations[out] = _sim_upsample_nearest_f16(a0, op["shape"])
    elif k == "add_f16":
        activations[out] = _sim_add_f16(a0, activations[op["inputs"][1]])
    elif k == "relu_f16":
        activations[out] = _sim_relu_f16(a0)
    elif k == "relu6_f16":
        activations[out] = _sim_relu6_f16(a0)
    elif k == "silu_f16":
        activations[out] = _sim_silu_f16(a0)
    elif k == "sigmoid_f16":
        activations[out] = _sim_sigmoid_f16(a0)
    elif k == "maxpool2d_f16":
        activations[out] = _sim_maxpool2d_f16(a0, op["shape"])
    elif k == "adaptive_avg_pool2d_f16":
        # kernel_adaptive_avg_pool2d_f16 (global pool form): sequential float32 sum over H x W, / count, one rounding
        sh = op["shape"]
        assert int(sh.get("OH", 1)) == 1 and int(sh.get("OW", 1)) == 1, "fs-nets sim: global pool only"
        x = np.asarray(a0).astype(np.float16).astype(np.float32).reshape(
            int(sh["N"]) * int(sh["C"]), int(sh["IH"]) * int(sh["IW"]))
        acc = np.zeros(x.shape[0], np.float32)
        for i in range(x.shape[1]):
            acc = (acc + x[:, i]).astype(np.float32)
        activations[out] = (acc / np.float32(x.shape[1])).astype(np.float16)
    elif k == "linear_f16":
        # kernel_linear_f16: acc = bias (or 0) then sequential float32 += in[m, k] * w[n, k]; one rounding
        sh = op["shape"]; M_, K_, N_ = int(sh["M"]), int(sh["K"]), int(sh["N"])
        x = np.asarray(a0).astype(np.float16).astype(np.float32).reshape(M_, K_)
        w = np.asarray(weights_blob[op["weight"]]).astype(np.float16).astype(np.float32).reshape(N_, K_)
        acc = np.zeros((M_, N_), np.float32)
        if op.get("bias"):
            acc = acc + np.asarray(weights_blob[op["bias"]]).astype(np.float16).astype(np.float32).reshape(1, N_)
        for kk in range(K_):
            acc = (acc + (x[:, kk:kk + 1] * w[:, kk].reshape(1, N_)).astype(np.float32)).astype(np.float32)
        activations[out] = acc.astype(np.float16).reshape(-1)
    elif k == "mul_f16":
        # kernel_mul_f16: (_Float16)((float)a * (float)b) (hw-suite fs-nets)
        b = np.asarray(activations[op["inputs"][1]]).astype(np.float16).astype(np.float32).reshape(-1)
        a = np.asarray(a0).astype(np.float16).astype(np.float32).reshape(-1)
        activations[out] = (a * b).astype(np.float16)
    elif k == "mul_c1_f16":
        # kernel_mul_c1_f16: (_Float16)(gate[c] * x[n, c, i]) in float32 (hw-suite fs-nets)
        sh = op["shape"]
        g = np.asarray(a0).astype(np.float16).astype(np.float32).reshape(1, int(sh["C"]), 1)
        x = np.asarray(activations[op["inputs"][1]]).astype(np.float16).astype(np.float32).reshape(
            int(sh["N"]), int(sh["C"]), int(sh["HW"]))
        activations[out] = (g * x).astype(np.float16).reshape(-1)
    elif k == "batchnorm2d_f16":
        q = op.get("quant") or {}
        relu = (int(q.get("activation_min", -128)) == 0
                and not op.get("fused_activation_materialized"))
        activations[out] = _sim_batchnorm2d_f16(a0, op["shape"], weights_blob[op["weight"]],
                                                weights_blob[op["bias"]], relu)
    else:
        raise NotImplementedError(f"fp16 island simulator: unsupported op {k}")


def _requantize_int_per_oc(acc, mult_arr, shift_arr, oc_axis):
    """Per-output-channel requantize: apply the scalar _requantize_int with each
    channel's own (multiplier, shift) along `oc_axis`."""
    acc = acc.astype(np.int64)
    out = np.empty(acc.shape, dtype=np.int32)
    for oc in range(acc.shape[oc_axis]):
        sl = [slice(None)] * acc.ndim
        sl[oc_axis] = oc
        sl = tuple(sl)
        out[sl] = _requantize_int(acc[sl], int(mult_arr[oc]), int(shift_arr[oc]))
    return out


#: Op kinds `_apply_per_channel` will convert to their _pc variant. Depthwise
#: is opt-in ON TOP of --per-channel (MB_INT8_PC_DEPTHWISE=1 /
#: --per-channel-depthwise) purely so that every IR already extracted with
#: --per-channel keeps reproducing byte-for-byte; on accuracy grounds it is
#: the single highest-value entry in this set. See DEPTHWISE_CONV2D_S8_PC's
#: semantics note for the measurement.
_PC_OPS_BASE = ("conv2d_s8", "linear_s8")
_PC_OPS_DEPTHWISE = ("depthwise_conv2d_s8",)


def _apply_per_channel(ops, tensors_meta, weights_blob, fp32_stash, scales,
                       skip_names, include_depthwise: bool = False,
                       include_dense: bool = True):
    """Re-quantize conv2d_s8 / linear_s8 weights per-OUTPUT-CHANNEL (tighter than
    one per-tensor scale) and switch the op to its _pc kind with per-oc
    multiplier/shift arrays. Ops in `skip_names` (e.g. fp16-promoted) are left
    alone. Mirrors extract_graph_export's per-channel path on the FX IR.

    With `include_depthwise`, depthwise_conv2d_s8 is converted too. The
    arithmetic is the same -- a depthwise weight is [C, 1, KH, KW], so its
    "output channel" axis is axis 0 exactly as for a dense conv -- but the
    payoff is much larger, because each depthwise channel is an independent
    filter and a folded BatchNorm leaves their magnitudes orders of magnitude
    apart.
    """
    kinds = ((_PC_OPS_BASE if include_dense else ())
             + (_PC_OPS_DEPTHWISE if include_depthwise else ()))
    # hw-suite fs-nets (opt-in): MB_INT8_PC_ONLY=<comma op names> restricts the conversion to those ops
    _only = {x for x in os.environ.get("MB_INT8_PC_ONLY", "").split(",") if x}
    for op in ops:
        if op["name"] in skip_names or op["op"] not in kinds:
            continue
        if _only and op["name"] not in _only:
            continue
        wk = op.get("weight")
        w_fp32 = fp32_stash.get(wk)
        if w_fp32 is None:
            continue
        OF = int(w_fp32.shape[0])
        per_oc_max = np.abs(w_fp32).reshape(OF, -1).max(axis=1)
        w_scales = np.maximum(per_oc_max, 1e-8) / 127.0
        w_flat = w_fp32.reshape(OF, -1)
        w_q = np.round(w_flat / w_scales[:, None]).clip(-127, 127).astype(np.int8)
        weights_blob[wk] = w_q.reshape(w_fp32.shape)
        in_scale = float(scales[op["inputs"][0]])
        out_scale = float(scales[op["outputs"][0]])
        bk = op.get("bias")
        if bk and bk in fp32_stash:
            b_fp32 = fp32_stash[bk]
            weights_blob[bk] = np.round(
                b_fp32 / (in_scale * w_scales)).astype(np.int32)
        mult = np.zeros(OF, np.int32); shift = np.zeros(OF, np.int32)
        for oc in range(OF):
            m, s = _requantize_multiplier_shift(
                (in_scale * float(w_scales[oc])) / max(out_scale, 1e-30))
            mult[oc] = m; shift[oc] = s
        mk = f"{op['name']}.output_multiplier_per_oc"
        sk = f"{op['name']}.output_shift_per_oc"
        weights_blob[mk] = mult; weights_blob[sk] = shift
        op["op"] = op["op"] + "_pc"
        q = op["quant"]
        q.pop("output_multiplier", None); q.pop("output_shift", None)
        q["output_multiplier_per_oc_key"] = mk
        q["output_shift_per_oc_key"] = sk


def _get_submodule(root: torch.nn.Module, qualname: str) -> torch.nn.Module:
    obj = root
    for p in qualname.split("."):
        obj = getattr(obj, p)
    return obj


def _set_submodule(root: torch.nn.Module, qualname: str, module: torch.nn.Module) -> None:
    *path, last = qualname.split(".")
    obj = root
    for p in path:
        obj = getattr(obj, p)
    setattr(obj, last, module)


def _fold_conv_bn(gm: "torch.fx.GraphModule") -> list[str]:
    """Graph-level BatchNorm folding: absorb a BatchNorm2d directly
    consuming a Conv2d's output into that conv's weight and bias, in
    float, BEFORE any quantization happens. Mirrors the canonical
    ``torch.nn.utils.fusion.fuse_conv_bn_eval`` (same math the batchnorm2d_s8
    emitter already used to compute its fp32 scale/bias — this just moves
    it upstream of quantization instead of leaving BN as its own op).

    Removing the op is worth doing for every backend: it's a real N×C×H×W
    pass eliminated, and on Gemmini batchnorm2d_s8 can't even be made
    exact (its bias has to land after the multiply; Gemmini's accumulator
    only supports bias before the single mvout scale, so reconciling needs
    a second independent rounding on the bias term — the double-rounding
    failure already proven fatal for conv2d_s8, just relocated).

    Only folds the exact pattern where it is provably lossless:
      * the BN node's sole input is a call_module Conv2d node, AND
      * that conv's output has no OTHER consumer (folding would silently
        change the un-normalized value seen by any other reader), AND
      * the BN is in inference mode with real running stats.
    This deliberately does NOT chase BN-before-conv (pre-activation)
    patterns, or fold across an intervening activation — folding across a
    nonlinearity changes the numerics, not just relocates them. DroNet's
    residual blocks are ``BN -> ReLU -> Conv``, so only the *second* BN in
    each block (which sits directly after a conv, no activation between)
    matches; the first (whose producer is a maxpool/add, and whose output
    feeds a ReLU before the next conv) is correctly left as a standalone
    batchnorm2d_s8 op.
    """
    import torch.nn.utils.fusion as _fusion

    folded: list[str] = []
    for node in list(gm.graph.nodes):
        if node.op != "call_module":
            continue
        bn_mod = _get_submodule(gm, node.target)
        if not isinstance(bn_mod, torch.nn.BatchNorm2d):
            continue
        if bn_mod.running_mean is None or bn_mod.running_var is None:
            continue  # track_running_stats=False: no fixed affine to fold
        if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
            continue
        prod = node.args[0]
        if prod.op != "call_module":
            continue
        conv_mod = _get_submodule(gm, prod.target)
        if not isinstance(conv_mod, torch.nn.Conv2d):
            continue
        if len(prod.users) != 1:
            # conv output feeds something besides this BN (e.g. a residual
            # branch) — folding would change what that other reader sees.
            continue
        fused_conv = _fusion.fuse_conv_bn_eval(conv_mod, bn_mod)
        _set_submodule(gm, prod.target, fused_conv)
        node.replace_all_uses_with(prod)
        gm.graph.erase_node(node)
        folded.append(node.name)

    if folded:
        gm.graph.lint()
        gm.recompile()
    return folded


def extract_int8(
    model: torch.nn.Module,
    sample_input: "torch.Tensor | list[torch.Tensor] | tuple",
    name: str,
    out_dir: str,
    calibration_samples: "list | None" = None,
    input_dtypes: "list[str] | None" = None,
    fp16_op_names: "set[str] | None" = None,
    per_channel: bool = False,
    per_channel_depthwise: bool = False,
    enable_fusion: bool = False,
    fusion_target: "str | None" = None,
    fold_conv_bn: bool = True,
    range_overrides: "dict[str, float] | None" = None,
    weight_bits: int = _WEIGHT_BITS_DEFAULT,
) -> dict[str, Any]:
    """int8 PTQ extractor.

    Approach (intentionally minimal first cut):
      * Per-tensor symmetric quant for both weights and activations
        (zero_point = 0 throughout).
      * Activation scales calibrated from a forward pass on
        `sample_input` (for the IR's tensor shapes + io.npz golden).
        When ``calibration_samples`` is provided, per-tensor activation
        max-abs is aggregated across all of them so the int8 scale of
        each tensor reflects the worst-case dynamic range over the
        whole calibration set (not just the io-pinned single sample).
      * Fuses `linear -> relu` into a single `linear_s8` op with
        `activation_min = 0` (the relu becomes a clamp inside the requantize
        tail). Standalone relu nodes get an explicit `relu_s8` op.

    `enable_fusion` (default False) is the opt-in switch for *extended*
    fusion beyond that always-on relu absorption + graph-level bn->conv
    folding. Today it gates one pattern: conv2d -> silu absorption into a
    single `conv2d_silu_s8` op (mirrors the always-on conv2d -> relu
    absorption, but SiLU needs its own op+kernel since it isn't a plain
    clamp). With the flag off, a conv2d immediately followed by nn.SiLU
    still emits as two ops (conv2d_s8 + silu_s8, byte-identical to the
    pre-flag behavior) — both configurations stay reachable so the two can
    be measured against each other.

    `fusion_target` (default None) names the eventual build target this IR
    is headed for (e.g. "rvv", "gemmini_q31") -- extract_graph's IR is
    otherwise target-independent, but the extended-fusion ops have no
    curated kernel on ANY backend yet, so firing them on a target that
    already has a fast curated kernel for the UNFUSED ops (rvv, scalar)
    would be a silent regression. See _FUSION_SAFE_TARGETS. Passing None
    with enable_fusion=True fails closed (no extended fusion fires) rather
    than assuming safety.

    Supported ops in this first cut: nn.Linear, nn.ReLU, torch.relu.
    Any other op kind raises — extend this function as more ops gain int8
    kernels.
    """
    os.makedirs(out_dir, exist_ok=True)
    model = model.eval()

    # Normalise to a list of input tensors. A multi-input model (the fused
    # sensor net: front_grey, tof_cross, lowdim) passes a tuple/list in
    # placeholder order; a single-input model still passes a bare tensor.
    if isinstance(sample_input, (list, tuple)):
        sample_inputs = list(sample_input)
    else:
        sample_inputs = [sample_input]

    gm = _trace(model, sample_inputs)
    # Graph-level BN folding, BEFORE ShapeProp/calibration/quantization —
    # a folded model has no batchnorm2d nodes at all, so everything
    # downstream (activation calibration, op emission) just never sees them.
    # `fold_conv_bn` (default True) is a knob because folding removes a
    # SCHEDULING degree of freedom on a heterogeneous SoC: an unfused
    # batchnorm2d is its own dispatch and can be placed on whichever core is
    # good at it, whereas conv+bn is indivisible and must run wholly on one.
    #
    # That DOF turns out to be worthless in practice. Controlled A/B on
    # yolov8_nano, both arms on ONE AWS F2 bitstream
    # (f2_dual_small_norose_tacit_q31_60mhz) with one curated kernel set
    # (2026-08-28, kernel_opt_log id bnfold-ab-VERDICT):
    #
    #     folding ON   155 dispatches  best-per-dispatch 67.61 ms  floor 65.97 ms
    #     folding OFF  212 dispatches  best-per-dispatch 68.94 ms  floor 67.25 ms
    #     two-core specialisation gain 2.44x -> 2.41x (unchanged)
    #
    # i.e. unfolding is ~2% WORSE, not better. Folding is essentially free
    # (it is absorbed into the conv's weights and requant scale — conv2d_s8
    # best-per-dispatch only moves 57.76 -> 57.89 ms), so unfolding just adds
    # 1.21 ms of batchnorm2d_s8 and buys no placement freedom: the scheduler
    # puts all 57 BN dispatches on the Saturn core, the same core that already
    # takes all 57 silu_s8 and every other elementwise op. The RVV arm also
    # loses bit-exactness (max_abs_err 0 -> 1 LSB) to the curated BN kernel.
    #
    # An earlier note here claimed 204->155 dispatches and 50.43->66.77 ms
    # (32% worse) with specialisation collapsing 6.71x->2.48x. That comparison
    # was confounded — the two profiles came from different bitstreams
    # (firesim_rocket_saturn vs F2 SatGemDualSmall) AND different graphs — and
    # it does not survive the controlled A/B above. Keep folding ON; this flag
    # is for investigation, not a win.
    folded_bn_names = _fold_conv_bn(gm) if fold_conv_bn else []
    ShapeProp(gm).propagate(*sample_inputs)

    # Capture every node's tensor for activation calibration.
    cap = _CaptureTensors(gm)
    final = cap.run(*sample_inputs)
    # Multi-output is fine — `final` may be a tuple. The IR builder picks up
    # the actual output names from the FX `output` node below; we don't need
    # to special-case here.
    _ = final

    # Per-tensor activation max-abs, aggregated across the full
    # calibration set when one is supplied. Each extra sample widens the
    # per-tensor max-abs to its true distribution-wide bound, which is
    # what fixes the cls-logit saturation seen with single-sample
    # calibration on detection models.
    # Every graph input, in placeholder order, paired 1:1 with the samples.
    placeholder_nodes = [n for n in gm.graph.nodes if n.op == "placeholder"]
    input_node_names = [n.name for n in placeholder_nodes]
    if len(input_node_names) != len(sample_inputs):
        raise RuntimeError(
            f"int8 extract: model has {len(input_node_names)} inputs "
            f"({input_node_names}) but {len(sample_inputs)} sample tensors "
            f"were given")
    input_shapes = {nm: list(si.shape)
                    for nm, si in zip(input_node_names, sample_inputs)}
    # Per-input surface dtype. Default: every input int8. A model declaring
    # get_input_dtypes() may keep one input in float ("f16"/"f32") -- the
    # fused net's lowdim vector, whose optical_flow component is ~1e5x the
    # magnitude of its quaternion components and cannot share one int8 scale.
    in_dtype_list = (list(input_dtypes) if input_dtypes is not None
                     else ["i8"] * len(input_node_names))
    if len(in_dtype_list) != len(input_node_names):
        raise RuntimeError(
            f"int8 extract: input_dtypes has {len(in_dtype_list)} entries for "
            f"{len(input_node_names)} inputs")
    input_dtype_map = dict(zip(input_node_names, in_dtype_list))

    # Opt-in (MB_INT8_CLAMP_AWARE_RANGES=1): when a tensor's only consumers
    # clamp it, calibrate the range on what survives the clamp rather than on
    # the raw tensor. Empty dict = stock behaviour, bit-identical IR.
    clamp_hi = _consumer_clamp_bounds(gm)
    gelu_fed = _gelu_only_consumers(gm)

    # Opt-in (MB_INT8_CALIB_POLICY=pNN[.N], default "max"): calibrate the int8 range on a
    # PERCENTILE of |t| POOLED OVER ALL CALIBRATION SAMPLES, instead of its maximum, so a handful
    # of outlier activations do not set the scale for every ordinary one.  Default "max" is the
    # stock rule and leaves every existing IR bit-identical.
    #
    # POOLED, not per-sample-then-max, and the difference is not academic: the largest per-sample
    # p99.9 is 1.09x the pooled p99.9 at the median tensor but 1.5x on stem conv2/conv3 and 3.11x
    # on stem conv1 -- the very tensors ROCC_DECOUPLED.md s8.12 identifies as the failure -- and
    # that cost 5.32 WER points end to end when it was tried (MOONSHINE_MODEL.md s2.8.1).
    #
    # Measured on Moonshine Tiny's encoder with an unsplit stem: p99.9 scores 12.33 % WER on
    # dev-clean 765 against max's 38.14 % -- the policy is worth 25.81 WER points on a model whose
    # activations have outlier channels.
    _calib_policy = os.environ.get("MB_INT8_CALIB_POLICY", "max")
    if _calib_policy not in ("max", "mse") and not (
            _calib_policy.startswith("p") and _calib_policy[1:].replace(".", "", 1).isdigit()):
        raise SystemExit(f"MB_INT8_CALIB_POLICY={_calib_policy!r}: expected 'max', 'mse' or 'pNN[.N]'")
    # "mse" (hw-suite fs-nets, opt-in): per tensor, the clip c = f * max (f on a 0.2..1.0 grid of 81) minimising the
    # mean squared int8 (127-level symmetric) quantisation error over the pooled calibration |t| samples (the q8 htp
    # build's S3 method). Pooled exactly like the percentile policy; never widens a range.
    _calib_q = (float(_calib_policy[1:]) / 100.0 if _calib_policy.startswith("p") else
                ("mse" if _calib_policy == "mse" else None))
    # |t| samples pooled across calibration samples, bounded so a long calibration cannot grow
    # without limit.  Only populated when a percentile policy is selected.
    _calib_pool: dict[str, list] = {}
    _CALIB_POOL_PER_SAMPLE = 20000

    def _pool(nname: str, t: "torch.Tensor") -> None:
        v = t.detach().abs().reshape(-1).float()
        if v.numel() == 0:
            return
        if v.numel() > _CALIB_POOL_PER_SAMPLE:
            # DETERMINISTIC subsample.  This was torch.randint on the global RNG, which made
            # every pNN extraction irreproducible: the percentile moved run to run, so every
            # activation scale moved, so the quantised input and the baked golden moved too.
            # An evenly spaced stride is as unbiased for a percentile as a random draw and it
            # makes the IR a function of the model and the calibration set alone.
            step = v.numel() / float(_CALIB_POOL_PER_SAMPLE)
            idx = (torch.arange(_CALIB_POOL_PER_SAMPLE, device=v.device).double()
                   * step).long().clamp_(max=v.numel() - 1)
            v = v[idx]
        _calib_pool.setdefault(nname, []).append(v.cpu())

    def _apply_calib_percentile() -> None:
        """Replace each pooled tensor's range with its percentile, never above the max already
        accumulated (so this can only narrow a range, never widen one)."""
        for nname, chunks in _calib_pool.items():
            v = torch.cat(chunks).double()
            if _calib_q == "mse":
                mx = float(v.max().item()); best = None
                for f in np.linspace(0.2, 1.0, 81):
                    c = mx * float(f); sc = c / 127.0
                    if sc <= 0:
                        continue
                    e = float(((v - torch.clamp(torch.round(v / sc), -127, 127) * sc) ** 2).mean().item())
                    if best is None or e < best[0]:
                        best = (e, c)
                r = best[1] if best else 0.0
            else:
                r = float(torch.quantile(v, _calib_q).item())
            if r > 0.0:
                max_abs[nname] = min(max_abs.get(nname, r), r)

    def _cal_range(nname: str, t: "torch.Tensor") -> float:
        """The magnitude this tensor's int8 scale has to span."""
        if _calib_q is not None:
            # Pool the values the stock rule would have taken a maximum of -- the GELU- and
            # clamp-aware narrowings still apply, because what a consumer deletes is deleted
            # whatever the policy -- and return the stock maximum for now.  The percentile is
            # applied once, over the pooled values, by _apply_calib_percentile().
            if nname in gelu_fed:
                pos = t.detach().clamp(min=0.0)
                neg = (-t.detach()).clamp(min=0.0).clamp(max=_GELU_NEG_FLOOR)
                _pool(nname, torch.cat([pos.reshape(-1), neg.reshape(-1)]))
            else:
                hi = clamp_hi.get(nname)
                _pool(nname, t if hi is None else t.detach().clamp(min=0.0, max=hi))
        if nname in gelu_fed:
            # Every consumer is GELU, and GELU(x) for x <= -8 is 0 to within 1e-15:
            # the negative tail beyond -8 is deleted by the consumer, so spending
            # codes on it buys nothing. Saturating it at the int8 floor (which the
            # producer's own clamp does) changes the consumer's output by < 1e-15.
            pos = float(t.detach().clamp(min=0.0).max().item())
            neg = float((-t.detach()).clamp(min=0.0).max().item())
            return max(pos, min(neg, _GELU_NEG_FLOOR))
        hi = clamp_hi.get(nname)
        if hi is None:
            return float(t.detach().abs().max().item())
        # Post-clamp the tensor is non-negative and bounded by `hi`, so the
        # span it needs is just its clamped maximum. Everything excluded here
        # (the negative tail; anything above `hi`) is deleted by the consumer
        # regardless, so spending codes on it buys nothing.
        r = float(t.detach().clamp(min=0.0, max=hi).max().item())
        # A wholly non-positive tensor clamps to all-zero and would otherwise
        # hand this tensor a degenerate ~1e-10 scale (and with it an enormous
        # requantize multiplier downstream). The stock rule only hits that for
        # an all-zero tensor; keep the same exposure by falling back to it.
        return r if r > 0.0 else float(t.detach().abs().max().item())

    max_abs: dict[str, float] = {}
    for nm, si in zip(input_node_names, sample_inputs):
        max_abs[nm] = float(si.detach().abs().max().item())
    for nname, t in cap.tensors.items():
        max_abs[nname] = _cal_range(nname, t)

    # MULTI-HEAD scaled_dot_product_attention ([..., heads, S, D] with more than one
    # head) gets a CALIBRATED attention-score scale: the scores are an internal tensor
    # of that one FX node, so they are recomputed here from the captured q and k, on
    # every calibration sample. The single-head form keeps its fixed heuristic below.
    def _sdpa_mh_nodes():
        out = []
        for n in gm.graph.nodes:
            if not (n.op == "call_function" and getattr(
                    n.target, "__name__", "") == "scaled_dot_product_attention"):
                continue
            tm = n.args[0].meta.get("tensor_meta") if hasattr(n.args[0], "meta") else None
            if tm is not None and len(tm.shape) == 4 and int(np.prod(tm.shape[:-2])) > 1:
                out.append(n)
        return out
    _sdpa_mh = _sdpa_mh_nodes()

    def _sdpa_score_ranges(tensors: dict) -> None:
        for n in _sdpa_mh:
            qt = tensors[n.args[0].name].double()
            kt = tensors[n.args[1].name].double()
            sc = n.kwargs.get("scale")
            sc = float(sc) if sc is not None else 1.0 / float(np.sqrt(qt.shape[-1]))
            r = float((qt @ kt.transpose(-1, -2)).abs().max().item()) * sc
            key = f"{n.name}__scores"
            if r > max_abs.get(key, 0.0):
                max_abs[key] = r
    _sdpa_score_ranges(cap.tensors)

    if calibration_samples:
        extra = [s for s in calibration_samples
                 if s is not sample_input]
        for i, s in enumerate(extra):
            s_list = list(s) if isinstance(s, (list, tuple)) else [s]
            cap_i = _CaptureTensors(gm)
            cap_i.run(*s_list)
            for nm, si in zip(input_node_names, s_list):
                cur = float(si.detach().abs().max().item())
                if cur > max_abs.get(nm, 0.0):
                    max_abs[nm] = cur
            for nname, t in cap_i.tensors.items():
                cur = _cal_range(nname, t)
                if cur > max_abs.get(nname, 0.0):
                    max_abs[nname] = cur
            _sdpa_score_ranges(cap_i.tensors)
        print(f"[extract_int8] calibrated across "
              f"{1 + len(extra)} samples", flush=True)
    if _calib_q is not None:
        _apply_calib_percentile()
        print(f"[extract_int8] calibration policy {_calib_policy}: "
              f"{len(_calib_pool)} tensor ranges set from the pooled percentile", flush=True)

    # patches/0103: a frozen quantisation plan (pipeline/extract_q16.py) supplies the range
    # of every tensor it names, replacing what calibration measured.  None = stock.
    if range_overrides:
        max_abs.update({k: float(v) for k, v in range_overrides.items()})

    # MB_INPUT_MAX_ABS pins the calibration range of the int8 GRAPH INPUTS
    # (placeholders; no intermediate tensor, no float-surface input) instead
    # of measuring it, so the input scale is a contract rather than a property
    # of the calibration set: a deployment that feeds q = pixel - 128 needs
    # max_abs 1.0 (scale exactly 1/127) whatever frames calibrated the rest.
    # Unset or empty by default: the measured range is used, unchanged.
    _pin_in = os.environ.get("MB_INPUT_MAX_ABS", "")
    if _pin_in:
        try:
            _pin = float(_pin_in)
        except ValueError:
            raise SystemExit(f"MB_INPUT_MAX_ABS={_pin_in!r} is not a number")
        if not (np.isfinite(_pin) and _pin > 0.0):
            raise SystemExit(
                f"MB_INPUT_MAX_ABS={_pin_in!r} must be finite and > 0")
        for nm in input_node_names:
            if input_dtype_map.get(nm, "i8") != "i8":
                continue
            print(f"[extract_int8] input {nm}: max_abs pinned "
                  f"{max_abs[nm]:.9g} -> {_pin:.9g} (MB_INPUT_MAX_ABS)",
                  flush=True)
            max_abs[nm] = _pin

    # Opt-in (MB_INT8_CAT_SHARED_SCALE=1): integer-only channel concat. Every input of a
    # torch.cat gets the cat's own (largest) range, walked back through scale-preserving
    # nodes (ReLU/ReLU6, upsample, flatten/view, dropout, maxpool) to the producer that
    # requantises (conv / linear, integer multiplier + shift). The cat then has
    # scales_in == scale_out and is lowered to catN_c1_s8_copy: a byte copy with no
    # requantise, so no float op sits between int8 layers. Default off: stock IR unchanged.
    # Cost: each cat input is quantised on the coarser of the shared grids (which the
    # stock cat already did at its requantise for the finer input), and a tensor that also
    # feeds another op (a U-Net skip) reaches that op on the coarser grid too.
    _cat_shared = os.environ.get("MB_INT8_CAT_SHARED_SCALE", "0") == "1"
    _cat_copy_nodes: set[str] = set()
    if _cat_shared:
        _SP_MODS = (torch.nn.ReLU, torch.nn.ReLU6, torch.nn.Upsample, torch.nn.Dropout,
                    torch.nn.Flatten, torch.nn.MaxPool2d, torch.nn.Identity)
        _SP_FUNCS = {"relu", "relu6", "flatten", "interpolate", "upsample_nearest2d",
                     "dropout", "max_pool2d"}
        _SP_METHODS = {"view", "reshape", "flatten", "relu", "contiguous"}
        _mods = dict(gm.named_modules())

        def _chain(n):
            """n and every scale-preserving ancestor up to (incl.) the requantising producer."""
            out = [n]
            while True:
                tr = False
                if n.op == "call_module" and isinstance(_mods.get(n.target), _SP_MODS):
                    tr = True
                elif n.op == "call_function" and getattr(n.target, "__name__", "") in _SP_FUNCS:
                    tr = True
                elif n.op == "call_method" and n.target in _SP_METHODS:
                    tr = True
                if not tr or not n.args or not isinstance(n.args[0], torch.fx.Node):
                    return out
                n = n.args[0]
                out.append(n)

        _cats = [n for n in gm.graph.nodes if n.op == "call_function"
                 and (n.target is torch.cat or getattr(n.target, "__name__", "") == "cat")]
        for _it in range(16):          # fixed point (a tensor may feed several cats)
            changed = False
            for c in _cats:
                groups = [_chain(t) for t in c.args[0]]
                names = [c.name] + [x.name for g in groups for x in g]
                m = max(max_abs.get(nm, 0.0) for nm in names)
                for nm in names:
                    if nm in max_abs and max_abs[nm] != m:
                        max_abs[nm] = m
                        changed = True
            if not changed:
                break
        _cat_copy_nodes = {c.name for c in _cats}
        print(f"[extract_int8] MB_INT8_CAT_SHARED_SCALE: {len(_cats)} cat(s) share their "
              f"inputs' scale (lowered to catN_c1_s8_copy)", flush=True)

    scales: dict[str, float] = {
        k: max(v, 1e-8) / _INT8_RANGE for k, v in max_abs.items()
    }

    tensors_meta: dict[str, dict] = {}

    def _alias_fused_relu_scale(relu_name: str, producer_scale: float) -> None:
        """A ReLU absorbed into its producer (conv / bn / linear) holds data
        written at the PRODUCER's output scale. Consumers look up
        scales[<relu>] as their in_scale, and the ReLU node was calibrated on
        its own (positive-only) range, so alias both the scale and the meta's
        quant copy to the producer's, exactly as add->relu does. Without it a
        consumer rescales the true value by relu_scale/producer_scale."""
        scales[relu_name] = producer_scale
        tensors_meta[relu_name]["quant"] = dict(
            tensors_meta[relu_name]["quant"], scale=producer_scale)

    weights_blob: dict[str, np.ndarray] = {}
    # fp32 copies of every quantized weight, kept so that an op promoted to
    # fp16 (mixed precision, `fp16_op_names`) can re-store its weights as
    # float16 rather than re-deriving them from the int8 blob.
    fp32_stash: dict[str, np.ndarray] = {}
    ops: list[dict] = []
    input_names: list[str] = []          # placeholder order
    output_name: str | None = None

    # Helper: register a tensor in the IR with its int8 scale + zero_point.
    def _record(nname: str, dtype: str = "i8") -> None:
        t = cap.tensors.get(nname)
        if t is None:
            # Placeholder (input) -- shape from the paired sample tensor.
            shape = input_shapes.get(nname, [])
        else:
            shape = list(t.shape)
        tensors_meta[nname] = {
            "shape": shape,
            "dtype": dtype,
            "quant": {"scale": scales[nname], "zero_point": 0},
        }

    # Default: single-output. The output handler may overwrite this.
    output_names_multi: Optional[list[str]] = None

    # Two-pass walk: first collect linear→relu, conv2d→relu, add→relu, and
    # batchnorm2d→relu fusions so the relu node is absorbed into the
    # producer's op kind. Split by producer type so the passes_applied.json
    # artifact can credit each fusion pattern separately -- that distinction
    # matters when evaluating which pattern is paying off on which workload.
    nodes = list(gm.graph.nodes)
    fused_linear_relu: set[str] = set()
    fused_conv2d_relu: set[str] = set()
    fused_add_relu: set[str] = set()
    # bn→relu fuse: dronet's pre-activation residual blocks
    # (BN → ReLU → Conv) leave the BN's output feeding a standalone ReLU
    # kernel call. Folding the ReLU into the BN's emit (activation_min=0
    # on the existing batchnorm2d_s8 op) removes one full N×C×H×W pass
    # over the activation tensor per BN — a noticeable win on dronet
    # where 6 such pairs exist.
    fused_bn_relu: set[str] = set()
    # conv→silu fuse for the int8 path (mirror of the fp32 detector).
    # Absorbs the standalone silu_s8 dispatch into the producer conv,
    # emitted as a new op_kind 'conv2d_silu_s8' so the kernel picker
    # can offer a specialized fused variant.
    fused_conv2d_silu: set[str] = set()
    # conv→maxpool fuse (extended fusion, gated by enable_fusion like
    # conv2d_silu). Absorbs a MaxPool2d that is a Conv2d's SOLE consumer
    # (and the Conv2d's ONLY node in between is nothing — i.e. the conv
    # feeds the pool directly with no intervening op) into one
    # `conv2d_pool_s8` op. Unlike SiLU, max-pool never rescales (scale_in
    # == scale_out) and commutes with the conv's own round+clamp (both
    # monotonic non-decreasing), so this is exact given the underlying
    # conv computation is exact — see CONV2D_POOL_S8's docstring in
    # reference_kernels.py. Deliberately does NOT reach through an
    # intervening (already-folded) ReLU — dronet's actual conv->maxpool
    # site has zero intervening ops, so the simple adjacent-node check
    # below covers it; extending to "conv -(folded relu)-> maxpool"
    # chains is a documented follow-up, not attempted here.
    fused_conv2d_pool: set[str] = set()
    # Subset of fused_conv2d_relu / fused_linear_relu whose absorbed node is a
    # ReLU6 (clamp at round(6/s) as well as at 0).
    fused_relu6: set[str] = set()
    _fuse_relu6 = os.environ.get("MB_INT8_FUSE_RELU6", "0") == "1"
    # Extended fusion only actually fires when BOTH the opt-in flag is set
    # AND the eventual target is in the safe set (see _fusion_target_is_safe)
    # -- computed once here, used at both gate points below.
    _extended_fusion_ok = enable_fusion and _fusion_target_is_safe(fusion_target)
    for i, node in enumerate(nodes):
        if i + 1 >= len(nodes):
            continue
        nxt = nodes[i + 1]
        is_next_relu = (
            (nxt.op == "call_module"
             and isinstance(gm.get_submodule(nxt.target), torch.nn.ReLU))
            or (nxt.op == "call_function" and nxt.target in (
                torch.relu, torch.nn.functional.relu))
        )
        # Conv2d/Linear -> ReLU6 absorption (opt-in, MB_INT8_FUSE_RELU6=1).
        # relu6_s8 keeps its input's scale and clamps the codes to
        # [0, round(6/s)], so producer-clamp-then-relu6 equals the producer
        # clamping straight to [0, round(6/s)]: the fused IR's golden is
        # bit-identical to the unfused one, minus one elementwise pass per
        # site. Opt-in only so existing extracts (FastDepth's
        # MobileNetV2 relu6 sites) stay byte-for-byte reproducible.
        is_next_relu6 = (
            _fuse_relu6
            and ((nxt.op == "call_module"
                  and isinstance(gm.get_submodule(nxt.target), torch.nn.ReLU6))
                 or (nxt.op == "call_function"
                     and nxt.target is torch.nn.functional.relu6))
        )
        if (is_next_relu6 and len(nxt.args) == 1 and nxt.args[0] is node
                and node.op == "call_module"
                and isinstance(gm.get_submodule(node.target),
                               (torch.nn.Conv2d, torch.nn.Linear))):
            if isinstance(gm.get_submodule(node.target), torch.nn.Linear):
                fused_linear_relu.add(nxt.name)
            else:
                fused_conv2d_relu.add(nxt.name)
            fused_relu6.add(nxt.name)
            continue
        is_next_silu = (
            (nxt.op == "call_module"
             and isinstance(gm.get_submodule(nxt.target), torch.nn.SiLU))
            or (nxt.op == "call_function" and nxt.target in (
                torch.nn.functional.silu,))
        )
        # conv2d -> maxpool2d: separate check (independent gate, only
        # Conv2d producers considered) so it doesn't disturb the
        # relu/silu detection below at all. Handled and `continue`d here
        # rather than folded into the combined is_next_relu/is_next_silu
        # branch, since a MaxPool2d producer-type restriction (Conv2d
        # only) doesn't fit that branch's Linear/Conv2d/BatchNorm2d
        # dispatch cleanly.
        is_next_maxpool = (
            nxt.op == "call_module"
            and isinstance(gm.get_submodule(nxt.target), torch.nn.MaxPool2d)
        )
        if (_extended_fusion_ok and is_next_maxpool
                and len(nxt.args) == 1 and nxt.args[0] is node
                and node.op == "call_module"
                and isinstance(gm.get_submodule(node.target), torch.nn.Conv2d)):
            fused_conv2d_pool.add(nxt.name)
            continue
        if not ((is_next_relu or is_next_silu)
                and len(nxt.args) == 1 and nxt.args[0] is node):
            continue
        if node.op == "call_module":
            producer_mod = gm.get_submodule(node.target)
            if is_next_silu:
                # Only Conv2d→SiLU is currently considered for absorption
                # (yolov8 backbone pattern). Other (BN→SiLU, etc.) fall
                # through without modifying the relu-fold sets.
                # Gated on enable_fusion (unlike the relu absorptions
                # below, which are always on): SiLU is not a plain clamp,
                # so absorbing it needs its own op+kernel
                # (conv2d_silu_s8) rather than reusing conv2d_s8's
                # activation_min/max fields, and it's new/unproven end to
                # end. Off by default keeps the pre-existing two-op
                # (conv2d_s8 + silu_s8) behavior reachable for comparison.
                if _extended_fusion_ok and isinstance(producer_mod, torch.nn.Conv2d):
                    fused_conv2d_silu.add(nxt.name)
            elif isinstance(producer_mod, torch.nn.Linear):
                fused_linear_relu.add(nxt.name)
            elif isinstance(producer_mod, torch.nn.Conv2d):
                fused_conv2d_relu.add(nxt.name)
            elif isinstance(producer_mod, torch.nn.BatchNorm2d):
                fused_bn_relu.add(nxt.name)
        elif node.op == "call_function":
            t = node.target
            tname = getattr(t, "__name__", "")
            if (tname == "add" or t is torch.add
                    or t is __import__("operator").add):
                fused_add_relu.add(nxt.name)
    fused_relu_after: set[str] = (
        fused_linear_relu | fused_conv2d_relu | fused_add_relu | fused_bn_relu
    )

    # ------------------------------------------------------------------
    # Conv2d → BatchNorm2d (→ ReLU | SiLU) fusion detection.
    #
    # The XPU-RT schedule puts every heavy conv on the gemmini hart and
    # every elementwise glue op (batchnorm2d_s8 / silu_s8 / relu_s8) on
    # rvv; that cross-core ping-pong leaves gemmini stalled. Absorbing the
    # BN (and the trailing activation) into the producing conv collapses
    # the whole block into ONE op that runs on a single hart:
    #   * conv2d_batchnorm2d_s8       (conv→bn, and conv→bn→relu — the relu
    #                                  is folded into the bn sub-op's clamp)
    #   * conv2d_batchnorm2d_silu_s8  (conv→bn→silu)
    # Each fused op carries its constituents under `sub_ops` (the same
    # shape apply_fusion_hint.py produces), so the existing skeleton /
    # kernel-picker plumbing for those registered op-kinds handles it.
    #
    # Detection is by FX adjacency + single-consumer checks: the conv must
    # feed ONLY the immediately-following BN, and (for the activation) the
    # BN must feed ONLY the immediately-following relu/silu. This mirrors
    # the relu/silu absorb above and correctly leaves alone the dronet
    # blocks where a maxpool or residual-add sits between conv and bn.
    conv_bn_fusion: dict[str, dict] = {}
    conv_bn_consumed: set = set()
    for i, node in enumerate(nodes):
        if node.op != "call_module":
            continue
        if not isinstance(gm.get_submodule(node.target), torch.nn.Conv2d):
            continue
        if i + 1 >= len(nodes) or len(list(node.users)) != 1:
            continue
        bn_node = nodes[i + 1]
        if not (bn_node.op == "call_module"
                and isinstance(gm.get_submodule(bn_node.target),
                               torch.nn.BatchNorm2d)
                and len(bn_node.args) >= 1 and bn_node.args[0] is node):
            continue
        act_node = None
        act_kind = None
        if len(list(bn_node.users)) == 1 and i + 2 < len(nodes):
            cand = nodes[i + 2]
            cand_is_relu = (
                (cand.op == "call_module"
                 and isinstance(gm.get_submodule(cand.target), torch.nn.ReLU))
                or (cand.op == "call_function" and cand.target in (
                    torch.relu, torch.nn.functional.relu)))
            cand_is_silu = (
                (cand.op == "call_module"
                 and isinstance(gm.get_submodule(cand.target), torch.nn.SiLU))
                or (cand.op == "call_function" and cand.target in (
                    torch.nn.functional.silu,)))
            if ((cand_is_relu or cand_is_silu)
                    and len(cand.args) == 1 and cand.args[0] is bn_node):
                act_node = cand
                act_kind = "relu" if cand_is_relu else "silu"
        conv_bn_fusion[node.name] = {
            "bn": bn_node, "act": act_node, "act_kind": act_kind}
        conv_bn_consumed.add(bn_node)
        if act_node is not None:
            conv_bn_consumed.add(act_node)

    # Nodes to skip during the main walk (e.g. getitem consumers of chunk,
    # and the BN / activation nodes absorbed by conv_bn_fusion above).
    _skip_nodes: set = set(conv_bn_consumed)

    for node in nodes:
        if node in _skip_nodes:
            continue
        if node.op == "placeholder":
            input_names.append(node.name)
            _record(node.name, dtype=input_dtype_map.get(node.name, "i8"))

        elif node.op == "call_module":
            mod = gm.get_submodule(node.target)
            in_name = node.args[0].name

            if isinstance(mod, torch.nn.Linear):
                _record(node.name, dtype="i8")
                w_fp32 = mod.weight.detach()
                b_fp32 = mod.bias.detach() if mod.bias is not None else None
                # THE WEIGHT GRID.  `weight_bits` moves only this: the scale that
                # maps the float weights onto the code grid and the clamp on the
                # codes.  Activations, the bias' int32 accumulator domain and the
                # Q0.31 requantiser are all untouched -- `real_mult` below picks
                # the narrower grid up through `w_scale` and nothing else changes,
                # which is why a sub-byte weight grid needs NO requantiser change.
                w_scale = _scale_from_max_abs(w_fp32, weight_bits)
                w_q = _quantize_per_tensor_sym(w_fp32, w_scale, weight_bits)
                in_scale = scales[in_name]
                out_scale = scales[node.name]
                # bias is in scale s_in * s_w (int32 accumulator domain).
                if b_fp32 is not None:
                    b_q = torch.round(b_fp32 / (in_scale * w_scale)).to(
                        torch.int32).cpu().numpy()
                else:
                    b_q = np.zeros((mod.out_features,), dtype=np.int32)
                w_key = f"{node.target}.weight_q"
                b_key = f"{node.target}.bias_q"
                weights_blob[w_key] = w_q
                weights_blob[b_key] = b_q
                # Keep fp32 copies so promoting this linear to fp16 (mixed
                # precision) can re-store float16 weights, instead of trying to
                # invert the int8 quantization.
                fp32_stash[w_key] = w_fp32.cpu().numpy().astype(np.float32)
                fp32_stash[b_key] = (
                    b_fp32.cpu().numpy().astype(np.float32)
                    if b_fp32 is not None
                    else np.zeros((mod.out_features,), np.float32))
                # Requantize: real_mult = s_in * s_w / s_out
                real_mult = (in_scale * w_scale) / out_scale
                multiplier, shift = _requantize_multiplier_shift(real_mult)
                # If a relu follows that we'll fuse, clamp at 0 (zp=0); else
                # clamp at the int8 range.
                next_node = nodes[nodes.index(node) + 1] if nodes.index(node) + 1 < len(nodes) else None
                fuse_relu = (next_node is not None
                             and next_node.name in fused_relu_after)
                act_min = 0 if fuse_relu else -128
                act_max = 127
                if fuse_relu and next_node.name in fused_relu6:
                    act_max = max(1, min(127, int(round(6.0 / out_scale))))
                in_shape = tensors_meta[in_name]["shape"]
                out_shape = tensors_meta[node.name]["shape"]
                M = int(np.prod(in_shape[:-1]))
                K = int(in_shape[-1])
                N = int(out_shape[-1])
                # If the relu is fused, the linear's output IS the relu's
                # output — record an alias so subsequent ops reading from the
                # relu name find this linear's buffer.
                ops.append({
                    "name": str(node.target),
                    "op": "linear_s8",
                    "inputs": [in_name],
                    "outputs": [
                        next_node.name if fuse_relu else node.name
                    ],
                    "weight": w_key,
                    "bias": b_key,
                    "shape": {"M": M, "K": K, "N": N},
                    "quant": {
                        "input_offset": 0,    # zp_in
                        "filter_offset": 0,   # zp_w
                        "output_offset": 0,   # zp_out
                        "output_multiplier": multiplier,
                        "output_shift": shift,
                        "activation_min": act_min,
                        "activation_max": act_max,
                        **({} if weight_bits == 8
                           else {"weight_bits": weight_bits}),
                    },
                })
                if fuse_relu:
                    # The relu output uses the same scale as the linear output,
                    # which is now the linear+relu output.
                    if next_node.name not in tensors_meta:
                        tensors_meta[next_node.name] = dict(tensors_meta[node.name])
                    _alias_fused_relu_scale(next_node.name, out_scale)

            elif isinstance(mod, torch.nn.ReLU):
                if node.name in fused_relu_after:
                    continue  # absorbed
                # relu_s8 is max(x, 0) on the int8 codes: its output IS at
                # the input's scale (as relu6 below). The node's own
                # calibrated scale (positive range only) must not reach the
                # consumer, which would rescale the true value by
                # relu_scale / in_scale.
                scales[node.name] = scales[in_name]
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "relu_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                })

            elif isinstance(mod, torch.nn.ReLU6):
                if node.name in fused_relu_after:
                    continue  # absorbed into its Conv2d/Linear producer
                # Standalone ReLU6: clamp real values to [0, 6]. Keep the
                # output at the input's scale (like relu_s8 keeps scale for
                # plain relu) and express the 6.0 ceiling in int8 units:
                # qmax = round(6 / s), saturated to [1, 127]. zp = 0.
                in_scale = scales[in_name]
                scales[node.name] = in_scale       # relu6 preserves scale
                _record(node.name, dtype="i8")
                qmax = max(1, min(127, int(round(6.0 / in_scale))))
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "relu6_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                    "clamp_max": qmax,
                })

            elif isinstance(mod, torch.nn.Conv2d):
                # groups==1 is a standard conv; groups==IC==OC is depthwise,
                # which is the defining op of the MobileNet family and lowers
                # to depthwise_conv2d_s8 -- an op this tree already has curated
                # int8 kernels for on both backends, and that ViNT's own int8
                # graph already carries. Anything in between is a genuine
                # grouped conv with no kernel behind it, so it still refuses.
                _dw = (mod.groups != 1)
                if _dw and not (mod.groups == mod.in_channels ==
                                mod.out_channels):
                    raise NotImplementedError(
                        f"int8 extract: Conv2d groups={mod.groups} "
                        f"(in={mod.in_channels}, out={mod.out_channels}) not "
                        f"supported at {node.name} -- only groups=1 and "
                        f"groups=in=out (depthwise) lower to a kernel"
                    )
                if mod.dilation != (1, 1):
                    raise NotImplementedError(
                        f"int8 extract: Conv2d dilation={mod.dilation} not "
                        f"supported at {node.name}"
                    )

                # ---- Conv2d → BatchNorm2d (→ ReLU|SiLU) fusion --------------
                fuse = conv_bn_fusion.get(node.name)
                if fuse is not None:
                    bn_node = fuse["bn"]
                    act_node = fuse["act"]
                    act_kind = fuse["act_kind"]
                    bn_mod = gm.get_submodule(bn_node.target)

                    # -- conv sub-op (int8 conv + Q0.31 requantize, full range;
                    #    BN reads the full-range int8 conv output) --
                    w_fp32 = mod.weight.detach()
                    b_fp32 = mod.bias.detach() if mod.bias is not None else None
                    w_scale = _scale_from_max_abs(w_fp32)
                    w_q = _quantize_per_tensor_sym(w_fp32, w_scale)
                    in_scale = scales[in_name]
                    conv_out_scale = scales[node.name]
                    if b_fp32 is not None:
                        b_q = torch.round(
                            b_fp32 / (in_scale * w_scale)).to(
                            torch.int32).cpu().numpy()
                    else:
                        b_q = np.zeros((mod.out_channels,), dtype=np.int32)
                    w_key = f"{node.target}.weight_q"
                    b_key = f"{node.target}.bias_q"
                    weights_blob[w_key] = w_q
                    weights_blob[b_key] = b_q
                    real_mult = (in_scale * w_scale) / conv_out_scale
                    multiplier, shift = _requantize_multiplier_shift(real_mult)
                    in_shape = tensors_meta[in_name]["shape"]
                    conv_out_shape = list(cap.tensors[node.name].shape)
                    N_, IC, IH, IW = (int(s) for s in in_shape)
                    _, OC, OH, OW = (int(s) for s in conv_out_shape)
                    KH, KW = _pair(mod.kernel_size)
                    SH, SW = _pair(mod.stride)
                    PH, PW = _pair(mod.padding)
                    # Depthwise carries IC=1 (channels PER GROUP) plus an
                    # explicit `groups`, matching the schema already in ViNT's
                    # int8 graph; a standard conv keeps IC=in_channels.
                    _cs = {"N": N_, "IC": (1 if _dw else IC),
                           "IH": IH, "IW": IW,
                           "OC": OC, "OH": OH, "OW": OW,
                           "KH": KH, "KW": KW, "SH": SH, "SW": SW,
                           "PH": PH, "PW": PW}
                    if _dw:
                        _cs.update({"DH": 1, "DW": 1, "groups": int(mod.groups)})
                    conv_sub = {
                        "name": str(node.target),
                        "op": "depthwise_conv2d_s8" if _dw else "conv2d_s8",
                        "inputs": [in_name], "outputs": [node.name],
                        "weight": w_key, "bias": b_key,
                        "shape": _cs,
                        "quant": {
                            "input_offset": 0, "filter_offset": 0,
                            "output_offset": 0,
                            "output_multiplier": multiplier,
                            "output_shift": shift,
                            "activation_min": -128, "activation_max": 127,
                        },
                    }

                    # -- bn sub-op (per-channel affine folded to scale + bias) --
                    gamma = (bn_mod.weight.detach().cpu().numpy().astype(np.float32)
                             if bn_mod.weight is not None else
                             np.ones((bn_mod.num_features,), dtype=np.float32))
                    beta = (bn_mod.bias.detach().cpu().numpy().astype(np.float32)
                            if bn_mod.bias is not None else
                            np.zeros((bn_mod.num_features,), dtype=np.float32))
                    bn_mean = bn_mod.running_mean.detach().cpu().numpy().astype(np.float32)
                    bn_var = bn_mod.running_var.detach().cpu().numpy().astype(np.float32)
                    bn_eps = float(bn_mod.eps)
                    bn_scale_pc = (gamma / np.sqrt(bn_var + bn_eps)).astype(np.float32)
                    bn_bias_pc = (beta - bn_mean * bn_scale_pc).astype(np.float32)
                    bn_s_key = f"{bn_node.target}.scale"
                    bn_b_key = f"{bn_node.target}.bias_fused"
                    weights_blob[bn_s_key] = bn_scale_pc
                    weights_blob[bn_b_key] = bn_bias_pc
                    bn_out_scale = scales[bn_node.name]
                    # relu → clamp at 0 on the bn requantize (the relu is the
                    # bn output stage); silu/none → full int8 range.
                    bn_act_min = 0 if act_kind == "relu" else -128
                    # Where the bn writes: for relu the fused output IS the
                    # relu tensor (bn's clamp does the relu); for silu the bn
                    # feeds the silu sub-op; for none the bn IS the output.
                    if act_kind == "relu":
                        bn_out_name = act_node.name
                    else:
                        bn_out_name = bn_node.name
                    bn_sub = {
                        "name": str(bn_node.target), "op": "batchnorm2d_s8",
                        "inputs": [node.name], "outputs": [bn_out_name],
                        "weight": bn_s_key, "bias": bn_b_key,
                        "shape": {"N": N_, "C": OC, "H": OH, "W": OW},
                        "quant": {
                            "scale_in": conv_out_scale,
                            "scale_out": bn_out_scale,
                            "activation_min": bn_act_min,
                            "activation_max": 127,
                        },
                    }

                    sub_ops = [conv_sub, bn_sub]
                    if act_kind == "silu":
                        silu_out_scale = scales[act_node.name]
                        n_elem = int(N_ * OC * OH * OW)
                        sub_ops.append({
                            "name": str(getattr(act_node, "target", act_node.name)),
                            "op": "silu_s8",
                            "inputs": [bn_node.name],
                            "outputs": [act_node.name],
                            "shape": {"n": n_elem},
                            "quant": {
                                "scale_in": bn_out_scale,
                                "scale_out": silu_out_scale,
                                "activation_min": -128,
                                "activation_max": 127,
                            },
                        })
                        fused_op_kind = "conv2d_batchnorm2d_silu_s8"
                        final_out = act_node.name
                        final_scale = silu_out_scale
                    elif act_kind == "relu":
                        fused_op_kind = "conv2d_batchnorm2d_s8"
                        final_out = act_node.name
                        # relu (bn-clamp) keeps the bn output scale, matching
                        # the standalone bn→relu fusion's aliasing.
                        final_scale = bn_out_scale
                    else:
                        fused_op_kind = "conv2d_batchnorm2d_s8"
                        final_out = bn_node.name
                        final_scale = bn_out_scale

                    # Register only the fused OUTPUT tensor; the conv/bn
                    # intermediates live inside the single kernel and need no
                    # global buffer.
                    tensors_meta[final_out] = {
                        "shape": (list(cap.tensors[final_out].shape)
                                  if final_out in cap.tensors
                                  else [N_, OC, OH, OW]),
                        "dtype": "i8",
                        "quant": {"scale": final_scale, "zero_point": 0},
                    }
                    scales[final_out] = final_scale
                    ops.append({
                        "name": str(node.target),
                        "op": fused_op_kind,
                        "inputs": [in_name],
                        "outputs": [final_out],
                        "sub_ops": sub_ops,
                    })
                    continue
                # ---- end Conv2d → BatchNorm2d fusion -----------------------

                _record(node.name, dtype="i8")
                w_fp32 = mod.weight.detach()
                b_fp32 = mod.bias.detach() if mod.bias is not None else None
                w_scale = _scale_from_max_abs(w_fp32)
                w_q = _quantize_per_tensor_sym(w_fp32, w_scale)
                in_scale = scales[in_name]
                out_scale = scales[node.name]
                if b_fp32 is not None:
                    b_q = torch.round(b_fp32 / (in_scale * w_scale)).to(
                        torch.int32).cpu().numpy()
                else:
                    b_q = np.zeros((mod.out_channels,), dtype=np.int32)
                w_key = f"{node.target}.weight_q"
                b_key = f"{node.target}.bias_q"
                weights_blob[w_key] = w_q
                weights_blob[b_key] = b_q
                # fp32 copies for a possible per-channel re-quant or fp16 promotion.
                fp32_stash[w_key] = w_fp32.cpu().numpy().astype(np.float32)
                fp32_stash[b_key] = (b_fp32.cpu().numpy().astype(np.float32)
                                     if b_fp32 is not None
                                     else np.zeros((mod.out_channels,), np.float32))
                real_mult = (in_scale * w_scale) / out_scale
                multiplier, shift = _requantize_multiplier_shift(real_mult)
                next_node = nodes[nodes.index(node) + 1] if nodes.index(node) + 1 < len(nodes) else None
                fuse_relu = (next_node is not None
                             and next_node.name in fused_relu_after)
                # Conv→SiLU: only considered when fused_conv2d_silu is
                # non-empty for this site, which itself only happens when
                # enable_fusion was passed (see the two-pass scan above).
                # Emits the KernelSpec CONV2D_SILU_S8 op instead of a
                # standalone conv2d_s8, and the SiLU branch below skips its
                # own emission (output aliased to the SiLU node's name,
                # same pattern as the always-on relu absorption).
                fuse_silu = (next_node is not None
                             and next_node.name in fused_conv2d_silu)
                # Conv→MaxPool: same alias pattern as the relu absorption
                # (fused_conv2d_pool is only populated when enable_fusion
                # was passed — see the two-pass scan above). Unlike SiLU,
                # pool never rescales, so no new quant scale is needed —
                # activation_min/max still bound the PRE-pool intermediate
                # exactly as they would for a standalone conv2d_s8 (pool
                # then selects the max of already-clamped values, which
                # commutes with the clamp).
                fuse_pool = (next_node is not None
                             and next_node.name in fused_conv2d_pool)
                act_min = 0 if fuse_relu else -128
                act_max = 127
                if fuse_relu and next_node.name in fused_relu6:
                    act_max = max(1, min(127, int(round(6.0 / out_scale))))
                in_shape = tensors_meta[in_name]["shape"]
                out_shape = tensors_meta[node.name]["shape"]
                N_, IC, IH, IW = (int(s) for s in in_shape)
                _, OC, OH, OW = (int(s) for s in out_shape)
                KH, KW = _pair(mod.kernel_size)
                SH, SW = _pair(mod.stride)
                PH, PW = _pair(mod.padding)
                quant = {
                    "input_offset": 0,
                    "filter_offset": 0,
                    "output_offset": 0,
                    "output_multiplier": multiplier,
                    "output_shift": shift,
                    "activation_min": act_min,
                    "activation_max": act_max,
                }
                if fuse_silu:
                    # silu_scale_in is this conv's OWN (intermediate,
                    # pre-SiLU) scale — the calibrated scale the conv would
                    # have used as a standalone op (out_scale, above).
                    # silu_scale_out is the SiLU node's own calibrated
                    # scale (a real requantize happens in the LUT, unlike
                    # the relu case where clamping doesn't rescale).
                    quant["silu_scale_in"] = out_scale
                    quant["silu_scale_out"] = scales[next_node.name]
                shape = {
                    "N": N_, "IC": (1 if _dw else IC), "IH": IH, "IW": IW,
                    "OC": OC, "OH": OH, "OW": OW,
                    "KH": KH, "KW": KW,
                    "SH": SH, "SW": SW,
                    "PH": PH, "PW": PW,
                }
                if _dw:
                    shape.update({"DH": 1, "DW": 1, "groups": int(mod.groups)})
                op_kind = "depthwise_conv2d_s8" if _dw else "conv2d_s8"
                if _dw and (fuse_silu or fuse_pool):
                    raise NotImplementedError(
                        f"int8 extract: depthwise conv fused with "
                        f"{'silu' if fuse_silu else 'pool'} at {node.name} has "
                        f"no kernel -- only depthwise_conv2d_s8 and its "
                        f"conv+bn(+relu) form are implemented")
                if fuse_silu:
                    op_kind = "conv2d_silu_s8"
                elif fuse_pool:
                    op_kind = "conv2d_pool_s8"
                    pool_mod = gm.get_submodule(next_node.target)
                    pKH, pKW = _pair(pool_mod.kernel_size)
                    pSH, pSW = _pair(pool_mod.stride)
                    pPH, pPW = _pair(pool_mod.padding)
                    pDH, pDW = _pair(pool_mod.dilation)
                    shape.update({
                        "pool_KH": pKH, "pool_KW": pKW,
                        "pool_SH": pSH, "pool_SW": pSW,
                        "pool_PH": pPH, "pool_PW": pPW,
                        "pool_DH": pDH, "pool_DW": pDW,
                    })
                ops.append({
                    "name": str(node.target),
                    "op": op_kind,
                    "inputs": [in_name],
                    "outputs": [
                        next_node.name if (fuse_relu or fuse_silu or fuse_pool)
                        else node.name
                    ],
                    "weight": w_key,
                    "bias": b_key,
                    "shape": shape,
                    "quant": quant,
                })
                if fuse_relu:
                    # Relu alias: shape is UNCHANGED by relu, so copying the
                    # conv's whole tensors_meta entry (shape + scale) is
                    # exact.
                    if next_node.name not in tensors_meta:
                        tensors_meta[next_node.name] = dict(tensors_meta[node.name])
                    _alias_fused_relu_scale(next_node.name, out_scale)
                elif fuse_pool and next_node.name not in tensors_meta:
                    # Pool alias: UNLIKE relu, pool changes shape (that's
                    # the whole point) — must NOT blindly copy the conv's
                    # tensors_meta (its shape is the PRE-pool [OH,OW], not
                    # the pool's own [OHp,OWp]). _record() pulls the
                    # correct shape from cap.tensors (ShapeProp already
                    # ran maxpool2d's real forward() on the float graph,
                    # so the pool node's true output shape is there);
                    # the scale is fixed up to the conv's out_scale right
                    # below (no rescale happens in a pool, same as the
                    # standalone maxpool2d_s8 emitter's own
                    # `scales[node.name] = scales[in_name]` line).
                    _record(next_node.name, dtype="i8")
                elif fuse_silu and next_node.name not in tensors_meta:
                    # Unlike the relu alias above, SiLU's output genuinely
                    # requantizes to its own (already-calibrated) scale —
                    # record it properly rather than copying the conv's.
                    _record(next_node.name, dtype="i8")
                if fuse_pool:
                    # No rescale happens in a pool -- force the pooled
                    # tensor's scale to match the conv's out_scale exactly
                    # (mirrors the standalone maxpool2d_s8 emitter's own
                    # `scales[node.name] = scales[in_name]` +
                    # `tensors_meta[node.name]["quant"]["scale"] =
                    # scales[in_name]` pair). _record() above seeded
                    # tensors_meta[next_node.name]["quant"]["scale"] from
                    # the pool's OWN independently-calibrated scale, which
                    # should be numerically close but isn't guaranteed
                    # identical -- both must agree with what the C kernel
                    # (which does zero rescaling) actually produces.
                    scales[next_node.name] = out_scale
                    tensors_meta[next_node.name]["quant"]["scale"] = out_scale

            elif isinstance(mod, torch.nn.MaxPool2d):
                if node.name in fused_conv2d_pool:
                    continue  # absorbed into the producer's conv2d_pool_s8
                _record(node.name, dtype="i8")
                in_shape = tensors_meta[in_name]["shape"]
                out_shape = tensors_meta[node.name]["shape"]
                N_, C, IH, IW = (int(s) for s in in_shape)
                _, _, OH, OW = (int(s) for s in out_shape)
                KH, KW = _pair(mod.kernel_size)
                SH, SW = _pair(mod.stride)
                PH, PW = _pair(mod.padding)
                DH, DW = _pair(mod.dilation)
                ops.append({
                    "name": str(node.target),
                    "op": "maxpool2d_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {
                        "N": N_, "C": C,
                        "IH": IH, "IW": IW,
                        "OH": OH, "OW": OW,
                        "KH": KH, "KW": KW,
                        "SH": SH, "SW": SW,
                        "PH": PH, "PW": PW,
                        "DH": DH, "DW": DW,
                    },
                })
                # MaxPool keeps the same scale as its input (no requantize) —
                # overwrite the calibrated scale to match for downstream
                # consumers that read this tensor's scale.
                tensors_meta[node.name]["quant"]["scale"] = scales[in_name]
                scales[node.name] = scales[in_name]

            elif isinstance(mod, (torch.nn.Dropout, torch.nn.Flatten)):
                # Eval-mode dropout is a view; alias is handled by the
                # skeleton via op="view". nn.Flatten (the module form of
                # torch.flatten, already a view here) is the same contiguous
                # NCHW buffer, so it aliases too.
                _record(node.name, dtype="i8")
                # Same scale as input.
                tensors_meta[node.name]["quant"]["scale"] = scales[in_name]
                scales[node.name] = scales[in_name]
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "view",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                })

            elif isinstance(mod, torch.nn.BatchNorm2d):
                _record(node.name, dtype="i8")
                gamma = (mod.weight.detach().cpu().numpy().astype(np.float32)
                         if mod.weight is not None else
                         np.ones((mod.num_features,), dtype=np.float32))
                beta = (mod.bias.detach().cpu().numpy().astype(np.float32)
                        if mod.bias is not None else
                        np.zeros((mod.num_features,), dtype=np.float32))
                mean = mod.running_mean.detach().cpu().numpy().astype(np.float32)
                var = mod.running_var.detach().cpu().numpy().astype(np.float32)
                eps = float(mod.eps)
                bn_scale = (gamma / np.sqrt(var + eps)).astype(np.float32)
                bn_bias = (beta - mean * bn_scale).astype(np.float32)
                s_key = f"{node.target}.scale"
                b_key = f"{node.target}.bias_fused"
                weights_blob[s_key] = bn_scale
                weights_blob[b_key] = bn_bias
                in_shape = tensors_meta[in_name]["shape"]
                N_, C, H, W = (int(s) for s in in_shape)
                # Same fuse-with-following-relu pattern as conv2d_s8: if the
                # next FX node is a ReLU and was captured in the fusion
                # scan, clamp at 0 on the batchnorm op and route the output
                # tensor name to the ReLU's name. The separate ReLU kernel
                # call then becomes a no-op (its emit branch sees the alias
                # already exists and skips).
                next_node = (nodes[nodes.index(node) + 1]
                             if nodes.index(node) + 1 < len(nodes) else None)
                fuse_relu = (next_node is not None
                             and next_node.name in fused_relu_after
                             and next_node.name in fused_bn_relu)
                act_min = 0 if fuse_relu else -128
                ops.append({
                    "name": str(node.target),
                    "op": "batchnorm2d_s8",
                    "inputs": [in_name],
                    "outputs": [
                        next_node.name if fuse_relu else node.name
                    ],
                    "weight": s_key,
                    "bias": b_key,
                    "shape": {"N": N_, "C": C, "H": H, "W": W},
                    "quant": {
                        "scale_in":   scales[in_name],
                        "scale_out":  scales[node.name],
                        "activation_min": act_min,
                        "activation_max": 127,
                    },
                })
                if fuse_relu:
                    if next_node.name not in tensors_meta:
                        tensors_meta[next_node.name] = dict(tensors_meta[node.name])
                    _alias_fused_relu_scale(next_node.name, scales[node.name])

            elif isinstance(mod, torch.nn.Sigmoid):
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "sigmoid_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                    "quant": {
                        "scale_in":  scales[in_name],
                        "scale_out": scales[node.name],
                        "activation_min": -128,
                        "activation_max": 127,
                    },
                })

            elif isinstance(mod, torch.nn.SiLU):
                if node.name in fused_conv2d_silu:
                    continue  # absorbed into the producing conv2d_silu_s8
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "silu_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                    "quant": {
                        "scale_in":  scales[in_name],
                        "scale_out": scales[node.name],
                        "activation_min": -128,
                        "activation_max": 127,
                    },
                })

            elif isinstance(mod, torch.nn.ELU):
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "elu_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                    "quant": {
                        "scale_in":  scales[in_name],
                        "scale_out": scales[node.name],
                        "activation_min": -128,
                        "activation_max": 127,
                        "alpha": float(mod.alpha),
                    },
                })

            elif isinstance(mod, torch.nn.GELU):
                # gelu_s8 existed as a kernel with no extractor branch, so the
                # op inventory counted it as "covered" while nothing could emit
                # it. Kernel presence is not coverage.
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "gelu_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                    "quant": {
                        "scale_in":  scales[in_name],
                        "scale_out": scales[node.name],
                        "activation_min": -128, "activation_max": 127,
                    },
                })

            elif isinstance(mod, (torch.nn.LayerNorm,
                                  getattr(torch.nn, "RMSNorm", torch.nn.LayerNorm))) \
                    and type(mod).__name__ in ("LayerNorm", "RMSNorm"):
                is_rms = type(mod).__name__ == "RMSNorm"
                _record(node.name, dtype="i8")
                in_shape = tensors_meta[in_name]["shape"]
                K = int(in_shape[-1])
                M = int(np.prod(in_shape[:-1])) if len(in_shape) > 1 else 1
                ns = mod.normalized_shape
                ns = (ns,) if isinstance(ns, int) else tuple(ns)
                if len(ns) != 1 or int(ns[0]) != K:
                    raise NotImplementedError(
                        f"int8 extract: {type(mod).__name__} at {node.name} "
                        f"normalizes over {ns}; only the last dimension is "
                        f"supported")
                base = f"{node.target}"
                g = (mod.weight.detach().cpu().numpy().astype(np.float32)
                     if getattr(mod, "weight", None) is not None
                     else np.ones((K,), np.float32))
                weights_blob[f"{base}.gamma"] = g
                op_rec = {
                    "name": base,
                    "op": "rmsnorm_s8" if is_rms else "layernorm_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "weight": f"{base}.gamma",
                    "shape": {"M": M, "K": K},
                    "quant": {
                        "scale_in": scales[in_name],
                        "scale_out": scales[node.name],
                        "eps": float(getattr(mod, "eps", 1e-5) or 1e-5),
                        "activation_min": -128, "activation_max": 127,
                    },
                }
                if not is_rms:
                    b = (mod.bias.detach().cpu().numpy().astype(np.float32)
                         if getattr(mod, "bias", None) is not None
                         else np.zeros((K,), np.float32))
                    weights_blob[f"{base}.beta"] = b
                    op_rec["bias"] = f"{base}.beta"
                ops.append(op_rec)

            elif isinstance(mod, torch.nn.LSTM):
                # One `lstm_s8` op per layer. The recurrent state is carried in
                # dedicated tensors that are NOT scratch: they must survive
                # across run_model() calls, because a recurrent model's
                # invocation k depends on k-1. generate_skeleton gives any
                # tensor named `<...>.h_state` / `.c_state` a persistent,
                # zero-initialised buffer.
                if mod.batch_first:
                    raise NotImplementedError(
                        "int8 extract: LSTM batch_first=True is not supported; "
                        "the cell expects [seq, batch, feature]")
                if mod.bidirectional:
                    raise NotImplementedError(
                        "int8 extract: bidirectional LSTM is not supported")
                # nn.LSTM returns (output, (h_n, c_n)), so the FX node for the
                # module produces a TUPLE and calibration never assigned it a
                # scale. The tensor everything downstream actually uses arrives
                # via operator.getitem(node, 0); that is the name our op must
                # write, and node.name itself never becomes a buffer.
                out_node = _find_getitem_consumer(node, 0)
                out_node_name = out_node.name if out_node is not None else None
                if out_node_name is None:
                    raise NotImplementedError(
                        f"int8 extract: LSTM at {node.name} has no "
                        f"getitem(0) consumer; the hidden-state tuple output "
                        f"is not supported, only the sequence output")
                H = int(mod.hidden_size)
                in_scale = scales[in_name]
                # The hidden state is a tanh output, so it lives in [-1, 1] and
                # 1/127 covers it exactly. The cell state is NOT bounded --
                # f*c + i*g can grow -- so it gets a wider, separate scale.
                # Sharing one scale between them is the obvious mistake and it
                # saturates c silently.
                h_scale = 1.0 / 127.0
                c_scale = 8.0 / 127.0
                cur_in = in_name
                cur_scale = in_scale
                cur_size = int(tensors_meta[in_name]["shape"][-1])
                for layer in range(int(mod.num_layers)):
                    w_ih = getattr(mod, f"weight_ih_l{layer}").detach()
                    w_hh = getattr(mod, f"weight_hh_l{layer}").detach()
                    s_ih = _scale_from_max_abs(w_ih)
                    s_hh = _scale_from_max_abs(w_hh)
                    q_ih = _quantize_per_tensor_sym(w_ih, s_ih)
                    q_hh = _quantize_per_tensor_sym(w_hh, s_hh)
                    has_bias = 1 if mod.bias else 0
                    # Both bias vectors share the input-side accumulator scale.
                    b_scale = cur_scale * s_ih
                    if has_bias:
                        b_ih = torch.round(
                            getattr(mod, f"bias_ih_l{layer}").detach()
                            / b_scale).to(torch.int32).cpu().numpy()
                        b_hh = torch.round(
                            getattr(mod, f"bias_hh_l{layer}").detach()
                            / b_scale).to(torch.int32).cpu().numpy()
                    else:
                        b_ih = np.zeros((4 * H,), dtype=np.int32)
                        b_hh = np.zeros((4 * H,), dtype=np.int32)
                    base = f"{node.target}.l{layer}"
                    weights_blob[f"{base}.w_ih_q"] = q_ih
                    weights_blob[f"{base}.w_hh_q"] = q_hh
                    weights_blob[f"{base}.b_ih_q"] = b_ih
                    weights_blob[f"{base}.b_hh_q"] = b_hh
                    # fp32 copies for a possible fp16 promotion of this layer.
                    fp32_stash[f"{base}.w_ih_q"] = (
                        w_ih.cpu().numpy().astype(np.float32))
                    fp32_stash[f"{base}.w_hh_q"] = (
                        w_hh.cpu().numpy().astype(np.float32))
                    if has_bias:
                        fp32_stash[f"{base}.b_ih_q"] = (
                            getattr(mod, f"bias_ih_l{layer}").detach()
                            .cpu().numpy().astype(np.float32))
                        fp32_stash[f"{base}.b_hh_q"] = (
                            getattr(mod, f"bias_hh_l{layer}").detach()
                            .cpu().numpy().astype(np.float32))
                    else:
                        fp32_stash[f"{base}.b_ih_q"] = np.zeros((4 * H,), np.float32)
                        fp32_stash[f"{base}.b_hh_q"] = np.zeros((4 * H,), np.float32)
                    h_name = f"{base}.h_state"
                    c_name = f"{base}.c_state"
                    for nm, sc in ((h_name, h_scale), (c_name, c_scale)):
                        tensors_meta[nm] = {
                            "shape": [1, H], "dtype": "i8",
                            "quant": {"scale": sc, "zero_point": 0},
                            "persistent": True,
                        }
                        scales[nm] = sc
                    out_nm = (out_node_name
                              if layer == int(mod.num_layers) - 1
                              else f"{base}.out")
                    if out_nm != out_node_name:
                        tensors_meta[out_nm] = {
                            "shape": [1, H], "dtype": "i8",
                            "quant": {"scale": h_scale, "zero_point": 0},
                        }
                        scales[out_nm] = h_scale
                    ops.append({
                        "name": base,
                        "op": "lstm_s8",
                        "inputs": [cur_in],
                        "outputs": [out_nm],
                        "state": [h_name, c_name],
                        "weight": f"{base}.w_ih_q",
                        "weight_hh": f"{base}.w_hh_q",
                        "bias": f"{base}.b_ih_q",
                        "bias_hh": f"{base}.b_hh_q",
                        "shape": {"input_size": cur_size, "hidden_size": H},
                        "quant": {
                            "scale_in": cur_scale,
                            "scale_w_ih": float(s_ih),
                            "scale_w_hh": float(s_hh),
                            "scale_b": float(b_scale),
                            "scale_h": h_scale,
                            "scale_c": c_scale,
                            "has_bias": has_bias,
                        },
                    })
                    cur_in = out_nm
                    cur_scale = h_scale
                    cur_size = H
                # The final layer's h IS the module output. Register it under
                # the getitem name with the scale the kernel actually writes.
                tensors_meta[out_node_name] = {
                    "shape": [1, H], "dtype": "i8",
                    "quant": {"scale": h_scale, "zero_point": 0},
                }
                scales[out_node_name] = h_scale
                # The getitem that unpacks (output, (h, c)) is now redundant:
                # our op already wrote its tensor. Skip it in the main walk, the
                # same way chunk's getitem consumers are skipped.
                _skip_nodes.add(out_node)
                # `y, _ = self.lstm(x)` also produces a getitem(1) for the
                # (h_n, c_n) tuple. When it is discarded -- which is how both
                # VitFly and this test model use it -- skip it. If something
                # actually consumes it, say so rather than silently dropping
                # the state the caller asked for: the state lives in the
                # persistent buffers and is not exposed as a tensor.
                state_node = _find_getitem_consumer(node, 1)
                if state_node is not None:
                    if len(state_node.users) > 0:
                        raise NotImplementedError(
                            "int8 extract: LSTM (h_n, c_n) output is consumed "
                            "at {}; the recurrent state is held in persistent "
                            "buffers and is not exposed as a tensor".format(
                                state_node.name))
                    _skip_nodes.add(state_node)

            elif isinstance(mod, torch.nn.LeakyReLU):
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "leaky_relu_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                    "quant": {
                        "scale_in":  scales[in_name],
                        "scale_out": scales[node.name],
                        "activation_min": -128,
                        "activation_max": 127,
                        "negative_slope": float(mod.negative_slope),
                    },
                })

            elif isinstance(mod, torch.nn.AvgPool2d):
                _record(node.name, dtype="i8")
                in_shape = tensors_meta[in_name]["shape"]
                out_shape = tensors_meta[node.name]["shape"]
                N_, C, IH, IW = (int(s) for s in in_shape)
                _, _, OH, OW = (int(s) for s in out_shape)
                KH, KW = _pair(mod.kernel_size)
                SH, SW = _pair(mod.stride if mod.stride is not None
                               else mod.kernel_size)
                PH, PW = _pair(mod.padding)
                ops.append({
                    "name": str(node.target),
                    "op": "avgpool2d_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {
                        "N": N_, "C": C,
                        "IH": IH, "IW": IW,
                        "OH": OH, "OW": OW,
                        "KH": KH, "KW": KW,
                        "SH": SH, "SW": SW,
                        "PH": PH, "PW": PW,
                        "count_include_pad": 1 if mod.count_include_pad else 0,
                    },
                })
                # Averaging values on a scale leaves them on that scale, so
                # like MaxPool this does not requantize. Overwrite the
                # calibrated scale so downstream consumers read the right one --
                # leaving the calibrated value here would silently rescale the
                # tensor.
                tensors_meta[node.name]["quant"]["scale"] = scales[in_name]
                scales[node.name] = scales[in_name]

            elif isinstance(mod, torch.nn.Upsample):
                if mod.mode != "nearest":
                    raise NotImplementedError(
                        f"int8 extract: Upsample mode={mod.mode!r} at "
                        f"{node.name}: only 'nearest' is supported."
                    )
                sf = mod.scale_factor
                if sf is None or float(sf) != int(float(sf)):
                    raise NotImplementedError(
                        f"int8 extract: Upsample scale_factor={sf} at "
                        f"{node.name}: only integer scales are supported."
                    )
                sf = int(float(sf))
                _record(node.name, dtype="i8")
                # Nearest upsample copies pixels without change — no requant.
                tensors_meta[node.name]["quant"]["scale"] = scales[in_name]
                scales[node.name] = scales[in_name]
                in_shape = tensors_meta[in_name]["shape"]
                N_, C, IH, IW = (int(s) for s in in_shape)
                ops.append({
                    "name": str(node.target),
                    "op": "upsample_nearest_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"N": N_, "C": C, "IH": IH, "IW": IW,
                              "scale": sf},
                })

            elif isinstance(mod, torch.nn.Tanh):
                # A 256-value pointwise map, the same shape as gelu_s8.
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "tanh_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                    "quant": {
                        "scale_in": scales[in_name],
                        "scale_out": scales[node.name],
                        "activation_min": -128, "activation_max": 127,
                    },
                })

            elif isinstance(mod, torch.nn.GroupNorm):
                # Only ONE group: a layer norm over all of C*H*W per sample with a
                # per-CHANNEL affine. Moonshine's stem is GroupNorm(1, 288). More
                # groups is a different op (per-group statistics) and refuses.
                if int(mod.num_groups) != 1:
                    raise NotImplementedError(
                        f"int8 extract: GroupNorm(num_groups={mod.num_groups}) at "
                        f"{node.name}; only num_groups=1 lowers to groupnorm_s8")
                _record(node.name, dtype="i8")
                in_shape = [int(s) for s in tensors_meta[in_name]["shape"]]
                if len(in_shape) == 4:
                    N_, C, H_, W_ = in_shape
                elif len(in_shape) == 3:
                    N_, C, W_ = in_shape
                    H_ = 1
                else:
                    raise NotImplementedError(
                        f"int8 extract: GroupNorm at {node.name} on rank "
                        f"{len(in_shape)}; only [N,C,L] and [N,C,H,W]")
                base = f"{node.target}"
                g = (mod.weight.detach().cpu().numpy().astype(np.float32)
                     if mod.weight is not None else np.ones((C,), np.float32))
                b = (mod.bias.detach().cpu().numpy().astype(np.float32)
                     if mod.bias is not None else np.zeros((C,), np.float32))
                weights_blob[f"{base}.gamma"] = g
                weights_blob[f"{base}.beta"] = b
                ops.append({
                    "name": base,
                    "op": "groupnorm_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "weight": f"{base}.gamma",
                    "bias": f"{base}.beta",
                    "shape": {"N": N_, "C": C, "H": H_, "W": W_},
                    "quant": {
                        "scale_in": scales[in_name],
                        "scale_out": scales[node.name],
                        "eps": float(mod.eps),
                        "activation_min": -128, "activation_max": 127,
                    },
                })

            elif getattr(mod, "mb_op", None) == "rope_s8":
                # A model's own rotary-embedding LEAF (mb_fx_leaf; see
                # _MbLeafTracer). Contract, per rope_s8's KernelSpec: input
                # [.., T, heads, head_dim], interleaved pairs (2i, 2i+1) rotated by
                # the (t, i) angle for i < rotary_dim/2, the rest passed through.
                if not getattr(mod, "mb_interleaved", False):
                    raise NotImplementedError(
                        f"int8 extract: rope at {node.name} is not interleaved; "
                        f"rope_s8 implements the (2i, 2i+1) pairing only")
                _record(node.name, dtype="i8")
                in_shape = [int(s) for s in tensors_meta[in_name]["shape"]]
                if len(in_shape) < 3 or int(np.prod(in_shape[:-3])) != 1:
                    raise NotImplementedError(
                        f"int8 extract: rope at {node.name} on {in_shape}; expects "
                        f"[1, T, heads, head_dim]")
                T_, H_, D_ = in_shape[-3:]
                R_ = int(mod.rotary_dim)
                cos = mod.cos_tab.detach().cpu().numpy().astype(np.float32)
                sin = mod.sin_tab.detach().cpu().numpy().astype(np.float32)
                if cos.shape != (T_, R_ // 2) or sin.shape != (T_, R_ // 2):
                    raise NotImplementedError(
                        f"int8 extract: rope tables at {node.name} are {cos.shape}, "
                        f"expected ({T_}, {R_ // 2})")
                base = str(getattr(mod, "mb_table_key", None) or node.target)
                for suffix, arr in ((".cos", cos), (".sin", sin)):
                    prev = weights_blob.get(base + suffix)
                    if prev is not None and not np.array_equal(prev, arr.reshape(-1)):
                        raise RuntimeError(
                            f"int8 extract: rope table key {base}{suffix} is shared "
                            f"but {node.name}'s table differs")
                    weights_blob[base + suffix] = arr.reshape(-1)
                ops.append({
                    "name": str(node.target),
                    "op": "rope_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "weight": base + ".cos",
                    "bias": base + ".sin",
                    "shape": {"T": T_, "H": H_, "D": D_, "R": R_},
                    "quant": {
                        "scale_in": scales[in_name],
                        "scale_out": scales[node.name],
                        "activation_min": -128, "activation_max": 127,
                    },
                })
            else:
                raise NotImplementedError(
                    f"int8 extract: unsupported module {type(mod).__name__} "
                    f"at {node.name}"
                )

        elif node.op == "call_function":
            target = node.target
            tname = getattr(target, "__name__", str(target))
            if (tname == "relu" or target is torch.relu
                    or target is torch.nn.functional.relu):
                in_name = node.args[0].name
                if node.name in fused_relu_after:
                    continue
                scales[node.name] = scales[in_name]   # relu_s8 keeps scale
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": node.name,
                    "op": "relu_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                })
            elif tname == "mul" or target is torch.mul \
                    or target is __import__("operator").mul:
                # mul_s8 existed with no call_function branch, the same shape of
                # gap as gelu_s8: a kernel nothing could emit.
                if not all(hasattr(a, "name") for a in node.args[:2]):
                    raise NotImplementedError(
                        f"int8 extract: mul at {node.name} with a scalar "
                        f"operand is not supported; both sides must be tensors")
                a_name = node.args[0].name
                b_name = node.args[1].name
                sa_, sb_ = list(tensors_meta[a_name]["shape"]), list(tensors_meta[b_name]["shape"])
                gate_ = None
                if len(sa_) == 4 and len(sb_) == 4 and sa_[:2] == sb_[:2]:
                    if sa_[2:] == [1, 1] and sb_[2:] != [1, 1]:
                        gate_, x_ = a_name, b_name
                    elif sb_[2:] == [1, 1] and sa_[2:] != [1, 1]:
                        gate_, x_ = b_name, a_name
                if gate_ is not None and int(tensors_meta[x_]["shape"][0]) == 1:
                    # hw-suite fs-nets: channel-gate broadcast ([1, C, 1, 1] x [1, C, H, W], an SE block) ->
                    # mul_c1_s8 (kernel + skeleton call exist; the export extractor emits the same record)
                    _record(node.name, dtype="i8")
                    xs_ = [int(v) for v in tensors_meta[x_]["shape"]]
                    ops.append({
                        "name": node.name, "op": "mul_c1_s8",
                        "inputs": [gate_, x_], "outputs": [node.name],
                        "shape": {"N": xs_[0], "C": xs_[1], "HW": xs_[2] * xs_[3]},
                        "quant": {"scale_gate": scales[gate_], "scale_x": scales[x_],
                                  "scale_out": scales[node.name],
                                  "activation_min": -128, "activation_max": 127},
                    })
                    continue
                if tensors_meta[a_name]["shape"] != tensors_meta[b_name]["shape"]:
                    raise NotImplementedError(
                        f"int8 extract: mul at {node.name} broadcasts "
                        f"{tensors_meta[a_name]['shape']} against "
                        f"{tensors_meta[b_name]['shape']}; only equal shapes "
                        f"are supported")
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[a_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "mul_s8",
                    "inputs": [a_name, b_name], "outputs": [node.name],
                    "shape": {"n": n},
                    "quant": {"scale_a": scales[a_name],
                              "scale_b": scales[b_name],
                              "scale_out": scales[node.name],
                              "activation_min": -128, "activation_max": 127},
                })
            elif tname in ("sin", "cos") or target in (torch.sin, torch.cos):
                kind = "sin_s8" if (tname == "sin" or target is torch.sin) else "cos_s8"
                in_name = node.args[0].name
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": kind,
                    "inputs": [in_name], "outputs": [node.name],
                    "shape": {"n": n},
                    "quant": {"scale_in": scales[in_name],
                              "scale_out": scales[node.name],
                              "activation_min": -128, "activation_max": 127},
                })
            elif tname == "tanh" or target in (torch.tanh, torch.nn.functional.tanh):
                in_name = node.args[0].name
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "tanh_s8",
                    "inputs": [in_name], "outputs": [node.name],
                    "shape": {"n": n},
                    "quant": {"scale_in": scales[in_name],
                              "scale_out": scales[node.name],
                              "activation_min": -128, "activation_max": 127},
                })
            elif tname == "softmax" or target is torch.softmax \
                    or getattr(target, "__name__", "") == "softmax":
                in_name = node.args[0].name
                _record(node.name, dtype="i8")
                shp = tensors_meta[in_name]["shape"]
                K = int(shp[-1]); M = int(np.prod(shp[:-1])) if len(shp) > 1 else 1
                dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else -1)
                if dim not in (-1, len(shp) - 1):
                    raise NotImplementedError(
                        f"int8 extract: softmax at {node.name} over dim={dim}; "
                        f"only the last dimension is supported")
                ops.append({
                    "name": node.name, "op": "softmax_s8",
                    "inputs": [in_name], "outputs": [node.name],
                    "shape": {"M": M, "K": K},
                    "quant": {"scale_in": scales[in_name],
                              "scale_out": scales[node.name]},
                })
            elif getattr(target, "__name__", "") == "scaled_dot_product_attention":
                # Decompose rather than adding a fused kernel: matmul_s8
                # already carries transpose_b and scale_div, which is exactly
                # QK^T/sqrt(d), and softmax_s8 exists. Three existing kernels
                # beat one new one that would duplicate all three.
                q_n, k_n, v_n = (a.name for a in node.args[:3])
                if len(node.args) > 3 or node.kwargs.get("attn_mask") is not None:
                    raise NotImplementedError(
                        f"int8 extract: sdpa at {node.name} with an attention "
                        f"mask is not supported; only the unmasked form")
                if node.kwargs.get("is_causal"):
                    raise NotImplementedError(
                        f"int8 extract: causal sdpa at {node.name} needs a mask "
                        f"kernel; only the unmasked form is supported")
                _qs4 = [int(s) for s in tensors_meta[q_n]["shape"]]
                if len(_qs4) == 4 and int(np.prod(_qs4[:-2])) > 1:
                    # MULTI-HEAD: [B, heads, S, D]. The single-head decomposition
                    # below flattens every leading axis into M and would compute one
                    # S*B-long attention across all heads -- the wrong function, with
                    # nothing to catch it. Lower per head instead: matmul_b_s8 runs B
                    # independent products over contiguous slices, and softmax_s8
                    # needs nothing new because a batch of rows is just more rows.
                    # The operands must already be head-major (the model permutes
                    # them; those permutes are their own permute4_s8 dispatches).
                    ks4 = [int(s) for s in tensors_meta[k_n]["shape"]]
                    vs4 = [int(s) for s in tensors_meta[v_n]["shape"]]
                    if (float(node.kwargs.get("dropout_p", 0.0) or 0.0) != 0.0
                            or len(ks4) != 4 or len(vs4) != 4
                            or ks4[:2] != _qs4[:2] or vs4[:2] != _qs4[:2]
                            or ks4[3] != _qs4[3] or vs4[2] != ks4[2]):
                        raise NotImplementedError(
                            f"int8 extract: multi-head sdpa at {node.name} with q "
                            f"{_qs4}, k {ks4}, v {vs4}: only equal head counts, no "
                            f"dropout and matching key/value lengths lower to "
                            f"matmul_b_s8")
                    _sc = node.kwargs.get("scale")
                    Bh, Mq, Dk = _qs4[0] * _qs4[1], _qs4[2], _qs4[3]
                    Sk, Dv = ks4[2], vs4[3]
                    scale_div = (1.0 / float(_sc)) if _sc is not None else float(np.sqrt(Dk))
                    _record(node.name, dtype="i8")
                    scores = f"{node.name}__scores"
                    probs = f"{node.name}__probs"
                    # calibrated in the capture pass (see _sdpa_score_ranges)
                    sc_scale = max(float(max_abs[scores]), 1e-8) / _INT8_RANGE
                    for nm, sc in ((scores, sc_scale), (probs, 1.0 / 127.0)):
                        tensors_meta[nm] = {"shape": [Bh, Mq, Sk], "dtype": "i8",
                                            "quant": {"scale": sc, "zero_point": 0}}
                        scales[nm] = sc
                    ops.append({
                        "name": f"{node.name}.qk", "op": "matmul_b_s8",
                        "inputs": [q_n, k_n], "outputs": [scores],
                        "shape": {"B": Bh, "M": Mq, "K": Dk, "N": Sk,
                                  "transpose_b": 1},
                        "quant": {"scale_a": scales[q_n], "scale_b": scales[k_n],
                                  "scale_out": sc_scale, "transpose_b": 1,
                                  "scale_div_sqrt_dk": scale_div,
                                  "activation_min": -128, "activation_max": 127},
                    })
                    ops.append({
                        "name": f"{node.name}.softmax", "op": "softmax_s8",
                        "inputs": [scores], "outputs": [probs],
                        "shape": {"M": Bh * Mq, "K": Sk},
                        "quant": {"scale_in": sc_scale, "scale_out": 1.0 / 127.0},
                    })
                    ops.append({
                        "name": f"{node.name}.av", "op": "matmul_b_s8",
                        "inputs": [probs, v_n], "outputs": [node.name],
                        "shape": {"B": Bh, "M": Mq, "K": Sk, "N": Dv,
                                  "transpose_b": 0},
                        "quant": {"scale_a": 1.0 / 127.0, "scale_b": scales[v_n],
                                  "scale_out": scales[node.name], "transpose_b": 0,
                                  "scale_div_sqrt_dk": 1.0,
                                  "activation_min": -128, "activation_max": 127},
                    })
                    continue
                _record(node.name, dtype="i8")
                qs = tensors_meta[q_n]["shape"]; ks = tensors_meta[k_n]["shape"]
                M = int(np.prod(qs[:-1])); D = int(qs[-1]); S = int(np.prod(ks[:-1]))
                scores = f"{node.name}__scores"
                probs = f"{node.name}__probs"
                # Scale for the attention scores.
                #
                # score = (q . k) / sqrt(D). In int8 units each operand has
                # sigma ~ 127/3, so the dot over D terms has sigma
                # ~ sqrt(D)*(127/3)^2 and the 1/sqrt(D) cancels it: the score
                # magnitude is ~independent of D and lands near
                # 3*(127/3)^2 ~ 1800 * scale_q * scale_k at 3 sigma. 32*sq*sk
                # puts 127 levels over ~4060*sq*sk, i.e. roughly 2x headroom on
                # that.
                #
                # The obvious-looking sq*sk*sqrt(D) is what was here first and
                # it CLIPS: measured on attn_block it covered 0.022 against an
                # actual score range of 0.095, and cosine at that step was
                # 0.914 instead of ~0.999.
                sc_scale = scales[q_n] * scales[k_n] * 32.0
                for nm, sc in ((scores, float(sc_scale)), (probs, 1.0 / 127.0)):
                    tensors_meta[nm] = {"shape": [M, S], "dtype": "i8",
                                        "quant": {"scale": sc, "zero_point": 0}}
                    scales[nm] = sc
                ops.append({
                    "name": f"{node.name}.qk", "op": "matmul_s8",
                    "inputs": [q_n, k_n], "outputs": [scores],
                    "shape": {"M": M, "K": D, "N": S, "transpose_b": 1},
                    "quant": {"scale_a": scales[q_n], "scale_b": scales[k_n],
                              "scale_out": float(sc_scale),
                              "scale_div": float(np.sqrt(D)),
                              "activation_min": -128, "activation_max": 127},
                })
                ops.append({
                    "name": f"{node.name}.softmax", "op": "softmax_s8",
                    "inputs": [scores], "outputs": [probs],
                    "shape": {"M": M, "K": S},
                    "quant": {"scale_in": float(sc_scale),
                              "scale_out": 1.0 / 127.0},
                })
                ops.append({
                    "name": f"{node.name}.av", "op": "matmul_s8",
                    "inputs": [probs, v_n], "outputs": [node.name],
                    "shape": {"M": M, "K": S, "N": int(tensors_meta[v_n]["shape"][-1]),
                              "transpose_b": 0},
                    "quant": {"scale_a": 1.0 / 127.0, "scale_b": scales[v_n],
                              "scale_out": scales[node.name], "scale_div": 1.0,
                              "activation_min": -128, "activation_max": 127},
                })
            elif tname == "relu6" or target is torch.nn.functional.relu6:
                if node.name in fused_relu_after:
                    continue  # absorbed into its Conv2d/Linear producer
                in_name = node.args[0].name
                in_scale = scales[in_name]
                scales[node.name] = in_scale       # relu6 preserves scale
                _record(node.name, dtype="i8")
                qmax = max(1, min(127, int(round(6.0 / in_scale))))
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": node.name,
                    "op": "relu6_s8",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                    "clamp_max": qmax,
                })
            elif tname == "flatten" or target is torch.flatten:
                in_name = node.args[0].name
                _record(node.name, dtype="i8")
                tensors_meta[node.name]["quant"]["scale"] = scales[in_name]
                scales[node.name] = scales[in_name]
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                ops.append({
                    "name": node.name,
                    "op": "view",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                })
            elif tname == "add" or target is torch.add or target is __import__("operator").add:
                a_name = node.args[0].name
                b_name = node.args[1].name
                _record(node.name, dtype="i8")
                n = int(np.prod(tensors_meta[a_name]["shape"]))
                # add→relu fusion: clamp at 0 instead of -128 and alias the
                # relu's output name to this add's buffer (mirrors the
                # linear/conv2d fusion logic above).
                next_node = (nodes[nodes.index(node) + 1]
                             if nodes.index(node) + 1 < len(nodes) else None)
                fuse_relu = (next_node is not None
                             and next_node.name in fused_add_relu)
                act_min = 0 if fuse_relu else -128
                if fuse_relu:
                    _skip_nodes.add(next_node)
                ops.append({
                    "name": node.name,
                    "op": "add_s8",
                    "inputs": [a_name, b_name],
                    "outputs": [
                        next_node.name if fuse_relu else node.name
                    ],
                    "shape": {"n": n},
                    "quant": {
                        "scale_a":   scales[a_name],
                        "scale_b":   scales[b_name],
                        "scale_out": scales[node.name],
                        "activation_min": act_min,
                        "activation_max": 127,
                    },
                })
                if fuse_relu and next_node.name not in tensors_meta:
                    tensors_meta[next_node.name] = dict(tensors_meta[node.name])
                    scales[next_node.name] = scales[node.name]
            elif target is torch.cat or tname == "cat":
                tensors_arg = node.args[0]
                if not isinstance(tensors_arg, (list, tuple)):
                    raise NotImplementedError(
                        f"int8 extract: cat at {node.name}: first arg must "
                        f"be a list/tuple of tensors."
                    )
                dim = int(node.args[1] if len(node.args) > 1 else
                          node.kwargs.get("dim", 0))
                if dim != 1:
                    raise NotImplementedError(
                        f"int8 extract: cat at {node.name}: dim={dim}, "
                        f"only dim=1 (channel concat) is supported."
                    )
                in_names = [t.name for t in tensors_arg]
                first_shape = list(tensors_meta[in_names[0]]["shape"])
                # 4D NCHW channel-concat, or 2D [N, C] feature-concat handled
                # as [N, C, 1, 1]. The cat_c1 kernels are layout-agnostic once
                # H=W=1, and the 2D case is the fused net's
                # [vision | depth | lowdim] fuse feeding the LSTM.
                if len(first_shape) == 4:
                    N_, _, H_, W_ = (int(s) for s in first_shape)
                elif len(first_shape) == 2:
                    N_ = int(first_shape[0])
                    H_ = W_ = 1
                else:
                    raise NotImplementedError(
                        f"int8 extract: cat at {node.name}: only 2D [N,C] or "
                        f"4D NCHW inputs supported (got {first_shape})."
                    )
                c_inputs = [int(tensors_meta[n]["shape"][1]) for n in in_names]
                n_inputs = len(in_names)
                if n_inputs not in (2, 3, 4):
                    raise NotImplementedError(
                        f"int8 extract: cat at {node.name}: {n_inputs} "
                        f"inputs; only 2/3/4-input cat is supported."
                    )
                op_kind = f"cat{n_inputs}_c1_s8"
                if _cat_shared and node.name in _cat_copy_nodes:
                    if any(scales[n] != scales[node.name] for n in in_names):
                        raise RuntimeError(
                            f"MB_INT8_CAT_SHARED_SCALE: cat {node.name} inputs did not get the "
                            f"shared scale: {[scales[n] for n in in_names]} vs {scales[node.name]}")
                    op_kind = f"cat{n_inputs}_c1_s8_copy"
                _record(node.name, dtype="i8")
                ops.append({
                    "name": node.name, "op": op_kind,
                    "inputs": in_names, "outputs": [node.name],
                    "shape": {"N": N_, "H": H_, "W": W_,
                              "C_inputs": c_inputs,
                              "C_total": sum(c_inputs)},
                    "quant": {
                        "scales_in": [scales[n] for n in in_names],
                        "scale_out": scales[node.name],
                        "activation_min": -128,
                        "activation_max": 127,
                    },
                })
            else:
                raise NotImplementedError(
                    f"int8 extract: unsupported function {tname} at {node.name}"
                )

        elif node.op == "call_method":
            target_name = node.target
            if target_name == "chunk":
                in_name = node.args[0].name
                n_chunks = int(node.args[1])
                dim_arg = int(node.args[2]) if len(node.args) > 2 else \
                    int(node.kwargs.get("dim", 0))
                if n_chunks != 2 or dim_arg != 1:
                    raise NotImplementedError(
                        f"int8 extract: chunk at {node.name}: only "
                        f"chunk(2, dim=1) is supported."
                    )
                in_shape = list(tensors_meta[in_name]["shape"])
                if len(in_shape) != 4:
                    raise NotImplementedError(
                        f"int8 extract: chunk at {node.name}: only 4D "
                        f"NCHW inputs supported."
                    )
                N_, C, H_, W_ = (int(s) for s in in_shape)
                if C % 2 != 0:
                    raise NotImplementedError(
                        f"int8 extract: chunk at {node.name}: C={C} is "
                        f"odd; can't split evenly."
                    )
                c_each = C // 2
                import operator as _op_mod
                gi0 = gi1 = None
                for user in node.users:
                    if (user.op == "call_function"
                            and user.target is _op_mod.getitem
                            and len(user.args) >= 2
                            and isinstance(user.args[1], int)):
                        if user.args[1] == 0:
                            gi0 = user
                        elif user.args[1] == 1:
                            gi1 = user
                if gi0 is None or gi1 is None:
                    raise NotImplementedError(
                        f"int8 extract: chunk at {node.name}: expected "
                        f"both getitem(_, 0) and getitem(_, 1) consumers."
                    )
                # chunk2_c1 copies the int8 codes unchanged, so each half
                # holds data at the INPUT's scale. The getitem nodes were
                # calibrated on their own (narrower) ranges; using those would
                # make every consumer read the half at the wrong scale (YOLOv8
                # C2f: up to 2.7x too small, int8 COCO mAP 0.14 vs fp32 17.0).
                # Alias both halves to the input scale, as view / flatten do.
                for gi in (gi0, gi1):
                    tensors_meta[gi.name] = {
                        "shape": [N_, c_each, H_, W_],
                        "dtype": "i8",
                        "quant": {
                            "scale": scales[in_name],
                            "zero_point": 0,
                        },
                    }
                    scales[gi.name] = scales[in_name]
                    _skip_nodes.add(gi)
                ops.append({
                    "name": node.name, "op": "chunk2_c1",
                    "inputs": [in_name],
                    "outputs": [gi0.name, gi1.name],
                    "shape": {"N": N_, "C": C, "H": H_, "W": W_,
                              "c_each": c_each},
                })
            elif target_name in ("unsqueeze", "squeeze"):
                # Pure rank changes: the element order and count are unchanged,
                # so this is a view like flatten. LSTM inputs need one of these
                # to reach [seq, batch, feature].
                in_name = node.args[0].name
                _record(node.name, dtype="i8")
                tensors_meta[node.name]["quant"]["scale"] = scales[in_name]
                scales[node.name] = scales[in_name]
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                if n != int(np.prod(tensors_meta[node.name]["shape"])):
                    raise NotImplementedError(
                        f"int8 extract: {target_name} at {node.name} changed "
                        f"the element count; only rank changes are views")
                ops.append({
                    "name": node.name,
                    "op": "view",
                    "inputs": [in_name],
                    "outputs": [node.name],
                    "shape": {"n": n},
                })
            elif target_name in ("view", "reshape", "contiguous", "flatten"):
                # Every IR tensor is a contiguous buffer in its own shape's
                # row-major order -- a permute that reorders is a COPY
                # (permute4_s8 below), never an alias -- so a reshape of any IR
                # tensor is a pure relabelling of the same bytes: a view.
                in_name = node.args[0].name
                _record(node.name, dtype="i8")
                tensors_meta[node.name]["quant"]["scale"] = scales[in_name]
                scales[node.name] = scales[in_name]
                n = int(np.prod(tensors_meta[in_name]["shape"]))
                if n != int(np.prod(tensors_meta[node.name]["shape"])):
                    raise NotImplementedError(
                        f"int8 extract: {target_name} at {node.name} changed "
                        f"the element count")
                ops.append({
                    "name": node.name, "op": "view",
                    "inputs": [in_name], "outputs": [node.name],
                    "shape": {"n": n},
                })
            elif target_name in ("permute", "transpose"):
                in_name = node.args[0].name
                in_shape = [int(s) for s in tensors_meta[in_name]["shape"]]
                rank = len(in_shape)
                if target_name == "permute":
                    dims = list(node.args[1:]) or list(node.kwargs.get("dims", ()))
                    if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
                        dims = list(dims[0])
                    perm = [int(d) % rank for d in dims]
                else:
                    a0 = int(node.args[1] if len(node.args) > 1 else node.kwargs["dim0"]) % rank
                    a1 = int(node.args[2] if len(node.args) > 2 else node.kwargs["dim1"]) % rank
                    perm = list(range(rank))
                    perm[a0], perm[a1] = perm[a1], perm[a0]
                if sorted(perm) != list(range(rank)):
                    raise NotImplementedError(
                        f"int8 extract: {target_name} at {node.name}: {perm} is not "
                        f"a permutation of {rank} axes")
                _record(node.name, dtype="i8")
                # A reorder never changes a value, so the output keeps the input's
                # scale and the copy is a pure data move.
                tensors_meta[node.name]["quant"]["scale"] = scales[in_name]
                scales[node.name] = scales[in_name]
                n = int(np.prod(in_shape))
                moved = [p for p in perm if in_shape[p] != 1]
                if moved == sorted(moved):
                    # Only unit axes moved: the element ORDER is unchanged.
                    ops.append({
                        "name": node.name, "op": "view",
                        "inputs": [in_name], "outputs": [node.name],
                        "shape": {"n": n},
                    })
                else:
                    if rank > 4:
                        raise NotImplementedError(
                            f"int8 extract: {target_name} at {node.name} reorders "
                            f"rank {rank}; permute4_s8 takes at most four axes")
                    pad = 4 - rank
                    d4 = [1] * pad + in_shape
                    p4 = list(range(pad)) + [p + pad for p in perm]
                    ops.append({
                        "name": node.name, "op": "permute4_s8",
                        "inputs": [in_name], "outputs": [node.name],
                        "shape": {"d0": d4[0], "d1": d4[1], "d2": d4[2], "d3": d4[3],
                                  "p0": p4[0], "p1": p4[1], "p2": p4[2], "p3": p4[3]},
                        "quant": {"scale_in": scales[in_name],
                                  "scale_out": scales[in_name],
                                  "activation_min": -128, "activation_max": 127},
                    })
            else:
                raise NotImplementedError(
                    f"int8 extract: unsupported call_method "
                    f"'{target_name}' at {node.name} (the all-int8 extractor; "
                    f"--int8-mixed lowers every generic op, expand included, as fp32)"
                )

        elif node.op == "output":
            arg = node.args[0]
            if isinstance(arg, (tuple, list)):
                output_names_local = [a.name for a in arg]
            else:
                output_names_local = [arg.name]
            output_name = output_names_local[0]
            # Stash full multi-output list for the IR builder.
            if len(output_names_local) > 1:
                output_names_multi = output_names_local
            else:
                output_names_multi = None

        elif node.op == "get_attr":
            raise NotImplementedError(
                f"int8 extract: get_attr {node.name} not supported by the all-int8 extractor; "
                f"--int8-mixed (pipeline/int8_mixed.py) lowers graph constants as fp32 constant "
                f"tensors and quantizes the linears")

    if not input_names or output_name is None:
        raise RuntimeError("int8 extract: graph missing input/output")

    # Per-channel int8: tighten conv/linear weights to per-output-channel scales
    # (skip ops about to be promoted to fp16). Backwards compatible — off by default.
    _pc_dw = (per_channel_depthwise
              or os.environ.get("MB_INT8_PC_DEPTHWISE", "0") == "1")
    # Either flag alone is meaningful and neither silently no-ops:
    # --per-channel is dense conv/linear, --per-channel-depthwise is the
    # depthwise convs, and passing both does both. (An earlier version gated
    # the whole pass on per_channel, so --per-channel-depthwise on its own
    # produced a byte-identical per-TENSOR IR with no warning -- exactly the
    # kind of silent no-op this tree keeps getting bitten by.)
    if per_channel or _pc_dw:
        _apply_per_channel(ops, tensors_meta, weights_blob, fp32_stash, scales,
                           skip_names=(fp16_op_names or set()),
                           include_dense=per_channel,
                           include_depthwise=_pc_dw)

    # Mixed precision: promote the requested ops to fp16 and materialize the
    # int8<->fp16 boundary casts. With no spec this is a no-op and the IR is
    # byte-identical to the all-int8 one.
    if fp16_op_names:
        promoted = _promote_ops_to_fp16(ops, set(fp16_op_names), tensors_meta,
                                        weights_blob, fp32_stash)
        missing = sorted(set(fp16_op_names) - set(promoted))
        if missing:
            raise RuntimeError(
                f"int8 extract: fp16 promotion asked for op(s) {missing} that "
                f"are not in the graph; the graph has "
                f"{sorted(o['name'] for o in ops)}. A precision spec that "
                f"names a nonexistent op would silently leave that op int8.")
        ops = _insert_casts_i8_f16(ops, tensors_meta, scales)
        print(f"[extract_int8] fp16 islands: {promoted}", flush=True)

    output_tensors = (output_names_multi
                      if output_names_multi is not None
                      else [output_name])

    _collapse_attention(ops)
    dispatches = _annotate_dispatches(ops)

    # Quantize each input with its own scale and surface dtype. int8 inputs are
    # symmetric-quantized; f16/f32 inputs pass through as floats (they feed an
    # fp16 island directly, so no cast op is needed at the surface).
    inputs_q: list[np.ndarray] = []
    for nm, si in zip(input_node_names, sample_inputs):
        dt = input_dtype_map.get(nm, "i8")
        if dt == "i8":
            q = _quantize_per_tensor_sym(si, scales[nm]).reshape(
                list(si.shape)).astype(np.int8)
        elif dt == "f16":
            q = si.detach().cpu().numpy().astype(np.float16)
        elif dt == "f32":
            q = si.detach().cpu().numpy().astype(np.float32)
        else:
            raise NotImplementedError(
                f"int8 extract: input dtype {dt!r} for {nm} is not supported "
                f"(supported: i8, f16, f32)")
        inputs_q.append(q)

    # Build the `input` IR field. Single-input keeps the legacy `tensor` key
    # alone. Multi-input adds `packed_inputs`: the harness hands run_model ONE
    # flat buffer holding every input back to back, and each entry says where
    # its tensor starts. `offset` is in elements of the buffer's own element
    # type (valid when every input shares a dtype); `byte_offset` and `dtype`
    # are always present so a MIXED-dtype buffer (i8 images + f16 lowdim) can
    # be addressed by byte and cast at the call site.
    _NP_OF = {"i8": np.int8, "f16": np.float16, "f32": np.float32}
    if len(input_names) == 1:
        ir_input: dict = {"tensor": input_names[0],
                          "tensors": input_names}
    else:
        packed: list[dict] = []
        byte_off = 0
        elem_off = 0
        for nm, q in zip(input_names, inputs_q):
            dt = input_dtype_map.get(nm, "i8")
            itemsize = np.dtype(_NP_OF[dt]).itemsize
            # Keep every slice naturally aligned for its own element type.
            if byte_off % itemsize:
                byte_off += itemsize - (byte_off % itemsize)
            sz = int(np.prod(q.shape))
            packed.append({"name": nm, "offset": elem_off, "size": sz,
                           "dtype": dt, "byte_offset": byte_off})
            byte_off += sz * itemsize
            elem_off += sz
        uniform = len({input_dtype_map.get(nm, "i8") for nm in input_names})
        ir_input = {"tensor": input_names[0],
                    "tensors": input_names,
                    "packed_inputs": packed,
                    "packed_dtype": (input_dtype_map.get(input_names[0], "i8")
                                     if uniform == 1 else "mixed"),
                    "packed_bytes": byte_off}
    ir = {
        "name": name,
        "version": 1,
        "quant": "int8",
        **({} if weight_bits == 8 else {"weight_bits": weight_bits}),
        "input": ir_input,
        "output": {
            "tensors": output_tensors,
            "tensor": output_tensors[0] if len(output_tensors) == 1 else None,
        },
        "tensors": tensors_meta,
        "ops": ops,
        "dispatches": dispatches,
    }

    # Simulate the integer pipeline in Python so the golden output matches
    # bit-exactly what the C kernel will produce. Walking the IR ops:
    activations: dict[str, np.ndarray] = {
        nm: q for nm, q in zip(input_node_names, inputs_q)
    }
    def _mb_golden_sim(activations):
        """the IR's integer / fp16-island simulator (one forward over `activations`, in place); factored out of the
        golden step so MB_GOLDEN_EVAL_NPZ can run the same simulator on more inputs (hw-suite fs-nets)"""
        for op in ops:
            if op["op"] == "attention_s8":
                # The fused op is SPECIFIED by the three records it collapsed, which are still in
                # `ops` marked `fused_into` and which this simulator already knows how to execute.
                # Skipping it here means the golden is produced BY the specification, so the fused
                # kernel is checked against three references written for another purpose rather
                # than against a second reading of its own semantics.
                continue
            in_name = op["inputs"][0]
            out_name = op["outputs"][0]
            in_arr = activations[in_name]
            if op["op"] == "linear_s8":
                w_q = weights_blob[op["weight"]]              # int8 [N, K]
                b_q = weights_blob[op["bias"]]                # int32 [N]
                sh = op["shape"]
                q = op["quant"]
                in_2d = in_arr.reshape(sh["M"], sh["K"]).astype(np.int32)
                w_2d = w_q.reshape(sh["N"], sh["K"]).astype(np.int32)
                # acc = sum over K of (in + zp_in) * (w + zp_w) + bias
                acc = (in_2d + q["input_offset"]) @ (w_2d + q["filter_offset"]).T
                acc += b_q.astype(np.int32)
                scaled = _requantize_int(acc, q["output_multiplier"],
                                         q["output_shift"])
                scaled += q["output_offset"]
                scaled = np.clip(scaled, q["activation_min"], q["activation_max"])
                activations[out_name] = scaled.astype(np.int8)
            elif op["op"] == "linear_s8_pc":
                w_q = weights_blob[op["weight"]]
                b_q = weights_blob[op["bias"]]
                sh = op["shape"]; q = op["quant"]
                mult = weights_blob[q["output_multiplier_per_oc_key"]]
                shift = weights_blob[q["output_shift_per_oc_key"]]
                in_2d = in_arr.reshape(sh["M"], sh["K"]).astype(np.int32)
                w_2d = w_q.reshape(sh["N"], sh["K"]).astype(np.int32)
                acc = in_2d @ w_2d.T + b_q.astype(np.int32)         # [M, N]
                scaled = _requantize_int_per_oc(acc, mult, shift, oc_axis=1)
                scaled = np.clip(scaled, q["activation_min"], q["activation_max"])
                activations[out_name] = scaled.astype(np.int8)
            elif op["op"] == "pad_s8":
                # Constant pad AND the scale_in -> scale_out requantise (integer-only,
                # ties away from zero). Shared with codegen and the tests.
                from modelblaster.pipeline.pad_requant import sim_pad_s8
                activations[out_name] = sim_pad_s8(in_arr, op["shape"], op["quant"])
            elif op["op"] == "relu_s8":
                activations[out_name] = np.maximum(in_arr, 0).astype(np.int8)
            elif op["op"] == "relu6_s8":
                activations[out_name] = np.clip(
                    in_arr, 0, op["clamp_max"]).astype(np.int8)
            elif op["op"] == "depthwise_conv2d_s8":
                activations[out_name] = _sim_depthwise_conv2d_s8(
                    in_arr, op["shape"], op["quant"],
                    weights_blob[op["weight"]], weights_blob[op["bias"]])
            elif op["op"] == "depthwise_conv2d_s8_pc":
                activations[out_name] = _sim_depthwise_conv2d_s8_pc(
                    in_arr, op["shape"], op["quant"],
                    weights_blob[op["weight"]], weights_blob[op["bias"]],
                    weights_blob[op["quant"]["output_multiplier_per_oc_key"]],
                    weights_blob[op["quant"]["output_shift_per_oc_key"]])
            elif op["op"] == "conv2d_s8":
                activations[out_name] = _sim_conv2d_s8(
                    in_arr, op["shape"], op["quant"],
                    weights_blob[op["weight"]], weights_blob[op["bias"]])
            elif op["op"] in ("conv2d_batchnorm2d_s8",
                              "conv2d_batchnorm2d_silu_s8"):
                # Fused conv→bn(→silu): run the sub-ops in sequence through the
                # same primitives as the standalone path so the golden is
                # bit-exact with the composed C reference kernel.
                cur = in_arr
                for sub in op["sub_ops"]:
                    sk = sub["op"]
                    if sk == "conv2d_s8":
                        cur = _sim_conv2d_s8(
                            cur, sub["shape"], sub["quant"],
                            weights_blob[sub["weight"]], weights_blob[sub["bias"]])
                    elif sk == "depthwise_conv2d_s8":
                        cur = _sim_depthwise_conv2d_s8(
                            cur, sub["shape"], sub["quant"],
                            weights_blob[sub["weight"]], weights_blob[sub["bias"]])
                    elif sk == "batchnorm2d_s8":
                        cur = _sim_batchnorm2d_s8(
                            cur, sub["shape"], sub["quant"],
                            weights_blob[sub["weight"]], weights_blob[sub["bias"]])
                    elif sk == "silu_s8":
                        cur = _sim_silu_s8(cur, sub["quant"])
                    else:
                        raise NotImplementedError(
                            f"int8 simulator: fused sub-op {sk!r} unsupported")
                activations[out_name] = cur
            elif op["op"] == "conv2d_s8_pc":
                sh = op["shape"]
                q = op["quant"]
                w_q = weights_blob[op["weight"]].astype(np.int32)  # [OC, IC, KH, KW]
                b_q = weights_blob[op["bias"]].astype(np.int32)    # [OC]
                in_4d = in_arr.reshape(sh["N"], sh["IC"], sh["IH"], sh["IW"]).astype(np.int32)
                # Compute via direct sliding window (slow but correct simulator).
                out = _sim_conv2d_int32_acc(in_4d, w_q, b_q, sh,
                                            q["input_offset"], q["filter_offset"])
                if op["op"] == "conv2d_s8_pc":
                    mult = weights_blob[q["output_multiplier_per_oc_key"]]
                    shift = weights_blob[q["output_shift_per_oc_key"]]
                    scaled = _requantize_int_per_oc(out, mult, shift, oc_axis=1)
                scaled = np.clip(scaled, q["activation_min"], q["activation_max"])
                activations[out_name] = scaled.astype(np.int8)
            elif op["op"] == "conv2d_silu_s8":
                # Fused conv2d + SiLU (extended fusion, gated by --enable-fusion
                # in extract_int8). Same accumulate + requantize as conv2d_s8,
                # but the intermediate is clamped to the PLAIN int8 range
                # (bias/activation_min/max only bound the final SiLU output,
                # per CONV2D_SILU_S8's semantics in reference_kernels.py) —
                # mirrors kernel_conv2d_silu_s8's reference impl exactly,
                # including reusing the intermediate as the SiLU LUT index.
                sh = op["shape"]
                q = op["quant"]
                w_q = weights_blob[op["weight"]].astype(np.int32)
                b_q = weights_blob[op["bias"]].astype(np.int32)
                in_4d = in_arr.reshape(sh["N"], sh["IC"], sh["IH"], sh["IW"]).astype(np.int32)
                out = _sim_conv2d_int32_acc(in_4d, w_q, b_q, sh,
                                            q["input_offset"], q["filter_offset"])
                scaled = _requantize_int(out, q["output_multiplier"], q["output_shift"])
                scaled += q["output_offset"]
                intermediate = np.clip(scaled, -128, 127).astype(np.int8)
                fv = intermediate.astype(np.float32) * np.float32(q["silu_scale_in"])
                silu_out = fv / (np.float32(1.0) + np.exp(-fv).astype(np.float32))
                v = np.round(silu_out.astype(np.float32)
                             / np.float32(q["silu_scale_out"])).astype(np.int32)
                v = np.clip(v, q["activation_min"], q["activation_max"])
                activations[out_name] = v.astype(np.int8)
            elif op["op"] == "conv2d_pool_s8":
                # Fused conv2d + maxpool2d (extended fusion, gated by
                # --enable-fusion). Same accumulate + requantize + clamp as
                # conv2d_s8 (activation_min/max bound the PRE-pool
                # intermediate exactly as a standalone conv2d_s8 would), then
                # the SAME sliding-window max as the standalone maxpool2d_s8
                # branch below, parameterized by this op's pool_* shape keys.
                # No second requantize — pool is scale-preserving.
                sh = op["shape"]
                q = op["quant"]
                w_q = weights_blob[op["weight"]].astype(np.int32)
                b_q = weights_blob[op["bias"]].astype(np.int32)
                in_4d = in_arr.reshape(sh["N"], sh["IC"], sh["IH"], sh["IW"]).astype(np.int32)
                out = _sim_conv2d_int32_acc(in_4d, w_q, b_q, sh,
                                            q["input_offset"], q["filter_offset"])
                scaled = _requantize_int(out, q["output_multiplier"], q["output_shift"])
                scaled += q["output_offset"]
                scaled = np.clip(scaled, q["activation_min"], q["activation_max"])
                conv_out = scaled.astype(np.int8)  # [N, OC, OH, OW]
                pKH, pKW = sh["pool_KH"], sh["pool_KW"]
                pSH, pSW = sh["pool_SH"], sh["pool_SW"]
                pPH, pPW = sh.get("pool_PH", 0), sh.get("pool_PW", 0)
                pDH, pDW = sh.get("pool_DH", 1), sh.get("pool_DW", 1)
                OHp = (sh["OH"] + 2*pPH - pDH*(pKH-1) - 1) // pSH + 1
                OWp = (sh["OW"] + 2*pPW - pDW*(pKW-1) - 1) // pSW + 1
                if pPH or pPW:
                    pool_in = np.pad(conv_out,
                                     ((0, 0), (0, 0), (pPH, pPH), (pPW, pPW)),
                                     mode="constant",
                                     constant_values=np.iinfo(np.int8).min)
                else:
                    pool_in = conv_out
                pooled = np.zeros((sh["N"], sh["OC"], OHp, OWp), dtype=np.int8)
                for ohp in range(OHp):
                    for owp in range(OWp):
                        ih0 = ohp * pSH
                        iw0 = owp * pSW
                        cells = []
                        for kh in range(pKH):
                            for kw in range(pKW):
                                cells.append(pool_in[:, :, ih0 + kh*pDH, iw0 + kw*pDW])
                        pooled[:, :, ohp, owp] = np.stack(cells, axis=-1).max(axis=-1)
                activations[out_name] = pooled
            elif op["op"] == "maxpool2d_s8":
                sh = op["shape"]
                in_4d = in_arr.reshape(sh["N"], sh["C"], sh["IH"], sh["IW"])
                OH, OW = sh["OH"], sh["OW"]
                KH, KW = sh["KH"], sh["KW"]
                SH, SW = sh["SH"], sh["SW"]
                PH, PW = sh.get("PH", 0), sh.get("PW", 0)
                DH, DW = sh.get("DH", 1), sh.get("DW", 1)
                # Pad with int8 minimum so OOB lanes lose every max comparison.
                # Matches torch.nn.MaxPool2d's -inf semantics in the integer domain.
                if PH or PW:
                    in_padded = np.pad(in_4d,
                                       ((0, 0), (0, 0), (PH, PH), (PW, PW)),
                                       mode="constant",
                                       constant_values=np.iinfo(np.int8).min)
                else:
                    in_padded = in_4d
                out = np.zeros((sh["N"], sh["C"], OH, OW), dtype=np.int8)
                for oh in range(OH):
                    for ow in range(OW):
                        ih0 = oh * SH
                        iw0 = ow * SW
                        # Build a (KH, KW, N, C) gather that honors dilation.
                        cells = []
                        for kh in range(KH):
                            for kw in range(KW):
                                cells.append(in_padded[:, :, ih0 + kh*DH, iw0 + kw*DW])
                        out[:, :, oh, ow] = np.stack(cells, axis=-1).max(axis=-1)
                activations[out_name] = out
            elif op["op"] == "view":
                activations[out_name] = in_arr  # alias
            elif op["op"] == "add_s8":
                sh = op["shape"]
                q = op["quant"]
                a = activations[op["inputs"][0]].astype(np.float32) * np.float32(q["scale_a"])
                b = activations[op["inputs"][1]].astype(np.float32) * np.float32(q["scale_b"])
                if a.shape != b.shape and a.size == b.size:
                    # Equal element counts stored at different ranks (a view on one
                    # side): the op is elementwise over the flat buffers.
                    a, b = a.reshape(-1), b.reshape(-1)
                f = (a + b) / np.float32(q["scale_out"])
                # C: (int32_t)roundf(fout) -- half AWAY from zero, not np.round's half-even.
                v = (_rha64(f) if _golden_c_float() else np.round(f)).astype(np.int32)
                v = np.clip(v, q["activation_min"], q["activation_max"])
                activations[out_name] = v.astype(np.int8)
            elif op["op"] == "batchnorm2d_s8":
                activations[out_name] = _sim_batchnorm2d_s8(
                    in_arr, op["shape"], op["quant"],
                    weights_blob[op["weight"]], weights_blob[op["bias"]])
            elif op["op"] == "sigmoid_s8":
                q = op["quant"]
                fv = in_arr.astype(np.float32) * np.float32(q["scale_in"])
                sig = 1.0 / (1.0 + np.exp(-fv.astype(np.float32)))
                v = np.round(sig.astype(np.float32) / np.float32(q["scale_out"])).astype(np.int32)
                v = np.clip(v, q["activation_min"], q["activation_max"])
                activations[out_name] = v.astype(np.int8)
            elif op["op"] == "silu_s8":
                activations[out_name] = _sim_silu_s8(in_arr, op["quant"])
            elif op["op"] == "elu_s8":
                q = op["quant"]
                fv = in_arr.astype(np.float32) * np.float32(q["scale_in"])
                alpha = np.float32(q.get("alpha", 1.0))
                elu_out = np.where(fv > 0, fv, alpha * (np.exp(fv) - np.float32(1.0))).astype(np.float32)
                v = np.round(elu_out / np.float32(q["scale_out"])).astype(np.int32)
                v = np.clip(v, q["activation_min"], q["activation_max"])
                activations[out_name] = v.astype(np.int8)
            elif op["op"] == "mul_s8" and _golden_c_float():
                q = op["quant"]
                a = activations[op["inputs"][0]].reshape(-1).astype(np.float32) \
                    * np.float32(q["scale_a"])
                b = activations[op["inputs"][1]].reshape(-1).astype(np.float32) \
                    * np.float32(q["scale_b"])
                v = _rha64((a * b) / np.float32(q["scale_out"]))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8)
            elif op["op"] == "tanh_s8":
                # C: f = (float)x * scale_in; y = tanhf(f); roundf(y / scale_out).
                # tanhf as the nearest float32 to the float64 tanh of the float32 f.
                q = op["quant"]
                f = in_arr.reshape(-1).astype(np.float32) * np.float32(q["scale_in"])
                y = np.tanh(f.astype(np.float64)).astype(np.float32)
                v = _rha64(y / np.float32(q["scale_out"]))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8)
            elif op["op"] == "groupnorm_s8":
                # The reference in double, in the reference's own summation order:
                # sequential over c, h, w (np.cumsum is sequential; np.sum is pairwise),
                # with the float32 scale/eps literals the C is handed.
                sh = op["shape"]; q = op["quant"]
                N_, C_, H_, W_ = sh["N"], sh["C"], sh["H"], sh["W"]
                HW = H_ * W_
                s_in = float(np.float32(q["scale_in"]))
                s_out = float(np.float32(q["scale_out"]))
                eps = float(np.float32(q["eps"]))
                g = weights_blob[op["weight"]].astype(np.float32).astype(np.float64)
                bta = weights_blob[op["bias"]].astype(np.float32).astype(np.float64)
                x_all = in_arr.reshape(N_, C_ * HW).astype(np.float64)
                out = np.zeros((N_, C_ * HW), dtype=np.int8)
                for n_ in range(N_):
                    xs = x_all[n_] * s_in
                    mu = float(np.cumsum(xs)[-1]) / float(C_ * HW)
                    d = xs - mu
                    var = float(np.cumsum(d * d)[-1]) / float(C_ * HW)
                    inv = 1.0 / np.sqrt(var + eps)
                    xn = d.reshape(C_, HW) * inv
                    y = xn * g[:, None] + bta[:, None]
                    v = _round_half_away(y / s_out)
                    out[n_] = np.clip(v, q["activation_min"],
                                      q["activation_max"]).astype(np.int8).reshape(-1)
                activations[out_name] = out
            elif op["op"] == "rope_s8":
                # C, float32 throughout, the reference's own operand order:
                #   y0 = x0*c + (-x1)*s ;  y1 = x1*c + x0*s ;  pass-through d >= R
                sh = op["shape"]; q = op["quant"]
                T_, H_, D_, R_ = sh["T"], sh["H"], sh["D"], sh["R"]
                R2 = R_ // 2
                x = in_arr.reshape(T_, H_, D_).astype(np.float32) * np.float32(q["scale_in"])
                c = weights_blob[op["weight"]].astype(np.float32).reshape(T_, 1, R2)
                s = weights_blob[op["bias"]].astype(np.float32).reshape(T_, 1, R2)
                y = x.copy()
                x0 = x[:, :, 0:R_:2]
                x1 = x[:, :, 1:R_:2]
                y[:, :, 0:R_:2] = x0 * c + (-x1) * s
                y[:, :, 1:R_:2] = x1 * c + x0 * s
                v = _rha64(y / np.float32(q["scale_out"]))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8).reshape(-1)
            elif op["op"] == "permute4_s8":
                sh = op["shape"]; q = op["quant"]
                d4 = [sh["d0"], sh["d1"], sh["d2"], sh["d3"]]
                p4 = [sh["p0"], sh["p1"], sh["p2"], sh["p3"]]
                t = np.ascontiguousarray(in_arr.reshape(d4).transpose(p4)).reshape(-1)
                if np.float32(q["scale_in"]) != np.float32(q["scale_out"]):
                    # C: f = (float)v * ratio; (int32_t)(f >= 0 ? f + 0.5f : f - 0.5f)
                    ratio = np.float32(q["scale_in"]) / np.float32(q["scale_out"])
                    f = t.astype(np.float32) * ratio
                    r = np.where(f >= 0, f + np.float32(0.5), f - np.float32(0.5))
                    t = np.clip(np.trunc(r.astype(np.float64)),
                                q["activation_min"], q["activation_max"])
                activations[out_name] = t.astype(np.int8)
            elif op["op"] == "matmul_b_s8":
                # C: total = (sa*sb)/(so*sdiv) in float32; v = roundf((float)acc * total)
                sh = op["shape"]; q = op["quant"]
                B_, M_, K_, N_ = sh["B"], sh["M"], sh["K"], sh["N"]
                tb = int(q.get("transpose_b", sh.get("transpose_b", 0)))
                a = activations[op["inputs"][0]].reshape(B_, M_, K_).astype(np.int64)
                bm = activations[op["inputs"][1]]
                bm = (bm.reshape(B_, N_, K_).transpose(0, 2, 1) if tb
                      else bm.reshape(B_, K_, N_)).astype(np.int64)
                acc = a @ bm                                            # [B, M, N], exact
                total = (np.float32(q["scale_a"]) * np.float32(q["scale_b"])) / (
                    np.float32(q["scale_out"]) * np.float32(q.get("scale_div_sqrt_dk", 1.0)))
                v = _rha64(acc.astype(np.float32) * np.float32(total))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8).reshape(-1)
            elif op["op"] == "mul_c1_s8":
                # kernel_mul_c1_s8: float32 g_real = g * sg; prod = g_real * (x * sx); round-half-away(prod / so)
                q = op["quant"]; sh = op["shape"]
                g = activations[op["inputs"][0]].reshape(1, int(sh["C"]), 1).astype(np.float32) * np.float32(q["scale_gate"])
                x = activations[op["inputs"][1]].reshape(int(sh["N"]), int(sh["C"]), int(sh["HW"])).astype(np.float32)
                prod = (g * (x * np.float32(q["scale_x"]))).astype(np.float32)
                v = _round_half_away((prod / np.float32(q["scale_out"])).astype(np.float32))
                activations[out_name] = np.clip(v, -128, 127).astype(np.int8).reshape(-1)
            elif op["op"] == "mul_s8":
                q = op["quant"]
                # Flatten both: activations are stored with whatever rank their
                # producer used, and this op is elementwise over equal shapes.
                a = activations[op["inputs"][0]].reshape(-1).astype(np.float64) \
                    * float(q["scale_a"])
                b = activations[op["inputs"][1]].reshape(-1).astype(np.float64) \
                    * float(q["scale_b"])
                v = _round_half_away((a * b) / float(q["scale_out"]))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8)
            elif op["op"] in ("sin_s8", "cos_s8"):
                q = op["quant"]
                x = in_arr.astype(np.float64) * float(q["scale_in"])
                y = np.sin(x) if op["op"] == "sin_s8" else np.cos(x)
                v = _round_half_away(y / float(q["scale_out"]))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8)
            elif op["op"] == "softmax_s8" and _golden_c_float():
                # C: z = ((float)x - (float)max) * scale_in; sum += expf(z) sequentially
                # in float32; p = expf(z) / sum; roundf(p / scale_out), clamp.
                sh = op["shape"]; q = op["quant"]
                xi = in_arr.reshape(sh["M"], sh["K"]).astype(np.float32)
                z = (xi - xi.max(axis=1, keepdims=True)) * np.float32(q["scale_in"])
                e = _exp32(z)
                ssum = np.add.accumulate(e, axis=1, dtype=np.float32)[:, -1:]
                p = e / ssum
                v = _rha64(p / np.float32(q["scale_out"]))
                activations[out_name] = np.clip(v, -128, 127).astype(np.int8)
            elif op["op"] == "matmul_s8" and _golden_c_float():
                sh = op["shape"]; q = op["quant"]
                a = activations[op["inputs"][0]].reshape(sh["M"], sh["K"]).astype(np.int64)
                bm = activations[op["inputs"][1]]
                bm = (bm.reshape(sh["N"], sh["K"]).T if sh.get("transpose_b")
                      else bm.reshape(sh["K"], sh["N"])).astype(np.int64)
                total = (np.float32(q["scale_a"]) * np.float32(q["scale_b"])) / (
                    np.float32(q["scale_out"]) * np.float32(q.get("scale_div", 1.0)))
                v = _rha64((a @ bm).astype(np.float32) * np.float32(total))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8)
            elif op["op"] == "gelu_s8" and _golden_c_float():
                q = op["quant"]
                import math as _math
                kInvSqrt2 = np.float32(0.70710678118)
                x = in_arr.astype(np.float32) * np.float32(q["scale_in"])
                erf = np.vectorize(_math.erf, otypes=[np.float32])
                y = np.float32(0.5) * x * (np.float32(1.0) + erf(x * kInvSqrt2))
                v = _rha64(y / np.float32(q["scale_out"]))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8)
            elif op["op"] in ("layernorm_s8", "rmsnorm_s8") and _golden_c_float():
                sh = op["shape"]; q = op["quant"]
                M, K = sh["M"], sh["K"]
                s_in = float(np.float32(q["scale_in"]))
                s_out = float(np.float32(q["scale_out"]))
                eps = float(np.float32(q["eps"]))
                xs = in_arr.reshape(M, K).astype(np.float64) * s_in
                g = weights_blob[op["weight"]].astype(np.float32).astype(np.float64)
                if op["op"] == "rmsnorm_s8":
                    # kernel_rmsnorm_s8's own order is not mirrored here; refuse rather
                    # than claim a C-exact golden this branch does not compute.
                    raise NotImplementedError(
                        "MB_INT8_GOLDEN_C_FLOAT=1 has no C-exact rmsnorm_s8 simulator")
                mu = np.cumsum(xs, axis=1)[:, -1:] / float(K)
                d = xs - mu
                var = np.cumsum(d * d, axis=1)[:, -1:] / float(K)
                inv = 1.0 / np.sqrt(var + eps)
                y = (d * inv) * g
                if op.get("bias"):
                    y = y + weights_blob[op["bias"]].astype(np.float32).astype(np.float64)
                v = _round_half_away(y / s_out)
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8)
            elif op["op"] == "softmax_s8":
                sh = op["shape"]; q = op["quant"]
                x = in_arr.reshape(sh["M"], sh["K"]).astype(np.float64) \
                    * float(q["scale_in"])
                x = x - x.max(axis=1, keepdims=True)      # stable, as the kernel does
                e = np.exp(x)
                y = e / e.sum(axis=1, keepdims=True)
                v = _round_half_away(y / float(q["scale_out"]))
                activations[out_name] = np.clip(v, -128, 127).astype(np.int8)
            elif op["op"] == "matmul_s8":
                sh = op["shape"]; q = op["quant"]
                a = activations[op["inputs"][0]].reshape(sh["M"], sh["K"]) \
                    .astype(np.float64) * float(q["scale_a"])
                bm = activations[op["inputs"][1]]
                if sh.get("transpose_b"):
                    bm = bm.reshape(sh["N"], sh["K"]).astype(np.float64).T
                else:
                    bm = bm.reshape(sh["K"], sh["N"]).astype(np.float64)
                y = (a @ (bm * float(q["scale_b"]))) / float(q.get("scale_div", 1.0))
                v = _round_half_away(y / float(q["scale_out"]))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8)
            elif op["op"] == "gelu_s8":
                q = op["quant"]
                import math as _math
                # float32 with the kernel's own constant, not float64 with a more
                # accurate 1/sqrt(2): the golden must reproduce what the device
                # computes, including its constant.
                kInvSqrt2 = np.float32(0.70710678118)
                x = in_arr.astype(np.float32) * np.float32(q["scale_in"])
                erf = np.vectorize(_math.erf, otypes=[np.float32])
                y = np.float32(0.5) * x * (np.float32(1.0) + erf(x * kInvSqrt2))
                v = _round_half_away(y.astype(np.float64)
                                     / float(q["scale_out"]))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8)
            elif op["op"] in ("layernorm_s8", "rmsnorm_s8"):
                sh = op["shape"]; q = op["quant"]
                M, K = sh["M"], sh["K"]
                x = in_arr.reshape(M, K).astype(np.float64) * float(q["scale_in"])
                g = weights_blob[op["weight"]].astype(np.float64)
                eps = float(q["eps"])
                if op["op"] == "rmsnorm_s8":
                    # RMSNorm does NOT subtract the mean; conflating it with a
                    # bias-free LayerNorm is silent and wrong for rows with DC.
                    inv = 1.0 / np.sqrt((x * x).mean(axis=1, keepdims=True) + eps)
                    y = x * inv * g
                else:
                    mu = x.mean(axis=1, keepdims=True)
                    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)  # biased, as torch
                    y = (x - mu) / np.sqrt(var + eps) * g
                    if op.get("bias"):
                        y = y + weights_blob[op["bias"]].astype(np.float64)
                v = _round_half_away(y / float(q["scale_out"]))
                activations[out_name] = np.clip(
                    v, q["activation_min"], q["activation_max"]).astype(np.int8)
            elif op["op"] == "lstm_s8":
                sh = op["shape"]; q = op["quant"]
                H = sh["hidden_size"]; IS = sh["input_size"]
                # float64 throughout, matching the kernel's double: the op is
                # evaluated in floating point, so golden and device agree only if
                # both land well inside half an int8 LSB. float32 on both sides
                # still disagreed by up to 2 LSB.
                w_ih = weights_blob[op["weight"]].astype(np.float64) * float(q["scale_w_ih"])
                w_hh = weights_blob[op["weight_hh"]].astype(np.float64) * float(q["scale_w_hh"])
                b = np.zeros((4 * H,), dtype=np.float64)
                if q["has_bias"]:
                    b = ((weights_blob[op["bias"]] + weights_blob[op["bias_hh"]])
                         .astype(np.float64) * float(q["scale_b"]))
                h_name, c_name = op["state"]
                # Persistent state: zero on the first step, then whatever the
                # previous invocation left. The simulator has to model that or the
                # golden diverges from the device on step 2 onwards.
                h_q = activations.get(h_name)
                c_q = activations.get(c_name)
                h = (np.zeros(H, np.float64) if h_q is None
                     else h_q.reshape(-1).astype(np.float64) * float(q["scale_h"]))
                c = (np.zeros(H, np.float64) if c_q is None
                     else c_q.reshape(-1).astype(np.float64) * float(q["scale_c"]))
                x = in_arr.reshape(-1).astype(np.float64) * float(q["scale_in"])
                g = w_ih @ x[:IS] + w_hh @ h + b
                i_g = 1.0 / (1.0 + np.exp(-g[0:H]))
                f_g = 1.0 / (1.0 + np.exp(-g[H:2*H]))
                g_g = np.tanh(g[2*H:3*H])
                o_g = 1.0 / (1.0 + np.exp(-g[3*H:4*H]))
                c_new = f_g * c + i_g * g_g
                h_new = o_g * np.tanh(c_new)
                cq = np.clip(_round_half_away(c_new / float(q["scale_c"])), -128, 127).astype(np.int8)
                hq = np.clip(_round_half_away(h_new / float(q["scale_h"])), -128, 127).astype(np.int8)
                activations[c_name] = cq.reshape(1, H)
                activations[h_name] = hq.reshape(1, H)
                activations[out_name] = hq.reshape(1, H)
            elif op["op"] == "leaky_relu_s8":
                q = op["quant"]
                fv = in_arr.astype(np.float32) * np.float32(q["scale_in"])
                slope = np.float32(q.get("negative_slope", 0.01))
                y = np.where(fv > 0, fv, slope * fv).astype(np.float32)
                v = np.round(y / np.float32(q["scale_out"])).astype(np.int32)
                v = np.clip(v, q["activation_min"], q["activation_max"])
                activations[out_name] = v.astype(np.int8)
            elif op["op"] == "avgpool2d_s8":
                sh = op["shape"]
                in_4d = in_arr.reshape(sh["N"], sh["C"], sh["IH"], sh["IW"])
                KH, KW = sh["KH"], sh["KW"]
                SH, SW = sh["SH"], sh["SW"]
                PH, PW = sh["PH"], sh["PW"]
                cip = bool(sh.get("count_include_pad", 1))
                OH, OW = sh["OH"], sh["OW"]
                # Pad with the quantized zero, which is the real 0 under symmetric
                # per-tensor quantization -- so padded taps contribute nothing to
                # the sum and only the divisor distinguishes count_include_pad.
                padded = np.pad(in_4d.astype(np.int32),
                                ((0, 0), (0, 0), (PH, PH), (PW, PW)))
                valid = np.pad(np.ones_like(in_4d, dtype=np.int32),
                               ((0, 0), (0, 0), (PH, PH), (PW, PW)))
                out = np.zeros((sh["N"], sh["C"], OH, OW), dtype=np.int8)
                for oh in range(OH):
                    for ow in range(OW):
                        win = padded[:, :, oh*SH:oh*SH+KH, ow*SW:ow*SW+KW]
                        tot = win.sum(axis=(2, 3))
                        if cip:
                            div = np.full_like(tot, KH * KW)
                        else:
                            div = valid[:, :, oh*SH:oh*SH+KH,
                                        ow*SW:ow*SW+KW].sum(axis=(2, 3))
                            div = np.maximum(div, 1)
                        # round half away from zero, matching the C kernel
                        v = np.where(tot >= 0,
                                     (tot + div // 2) // div,
                                     -((-tot + div // 2) // div))
                        out[:, :, oh, ow] = np.clip(v, -128, 127).astype(np.int8)
                activations[out_name] = out
            elif op["op"] == "upsample_nearest_s8":
                sh = op["shape"]
                scale = sh["scale"]
                in_4d = in_arr.reshape(sh["N"], sh["C"], sh["IH"], sh["IW"])
                OH, OW = sh["IH"] * scale, sh["IW"] * scale
                out = np.zeros((sh["N"], sh["C"], OH, OW), dtype=np.int8)
                for oh in range(OH):
                    for ow in range(OW):
                        out[:, :, oh, ow] = in_4d[:, :, oh // scale, ow // scale]
                activations[out_name] = out
            elif op["op"] in ("cat2_c1_s8_copy", "cat3_c1_s8_copy", "cat4_c1_s8_copy"):
                sh = op["shape"]
                N_, H_, W_ = sh["N"], sh["H"], sh["W"]
                activations[out_name] = np.concatenate(
                    [activations[nm].reshape(N_, c, H_, W_).astype(np.int8)
                     for nm, c in zip(op["inputs"], sh["C_inputs"])], axis=1)
            elif op["op"] in ("cat2_c1_s8", "cat3_c1_s8", "cat4_c1_s8"):
                sh = op["shape"]
                q = op["quant"]
                N_, H_, W_ = sh["N"], sh["H"], sh["W"]
                parts = []
                for inp_name, s_in, c in zip(op["inputs"], q["scales_in"],
                                             sh["C_inputs"]):
                    t = activations[inp_name].reshape(N_, c, H_, W_).astype(np.float32)
                    fv = t * np.float32(s_in)
                    v = np.round(fv / np.float32(q["scale_out"])).astype(np.int32)
                    v = np.clip(v, q["activation_min"], q["activation_max"])
                    parts.append(v.astype(np.int8))
                activations[out_name] = np.concatenate(parts, axis=1)
            elif op["op"] == "chunk2_c1":
                sh = op["shape"]
                in_4d = in_arr.reshape(sh["N"], sh["C"], sh["H"], sh["W"])
                c_each = sh["c_each"]
                activations[op["outputs"][0]] = in_4d[:, :c_each, :, :].astype(np.int8)
                activations[op["outputs"][1]] = in_4d[:, c_each:, :, :].astype(np.int8)
            # ---- fp16 islands (mixed precision) --------------------------------
            elif op["op"] == "cast_i8_to_f16":
                activations[out_name] = (
                    in_arr.astype(np.float32)
                    * np.float32(op["quant"]["scale"])).astype(np.float16)
            elif op["op"] == "cast_f16_to_i8":
                inv = np.float32(1.0 / max(float(op["quant"]["scale"]), 1e-30))
                v = _round_half_away(in_arr.astype(np.float32) * inv)
                activations[out_name] = np.clip(v, -128, 127).astype(np.int8)
            elif op["op"] in ("cat2_c1_f16", "cat3_c1_f16", "cat4_c1_f16"):
                # fp16 concat is a pure copy -- no requantization, which is the
                # whole point: the int8 version had to squeeze 512 vision features
                # (max-abs 0.24) onto the optical-flow-dominated output scale.
                sh = op["shape"]
                N_, H_, W_ = sh["N"], sh["H"], sh["W"]
                parts = [activations[n].reshape(N_, c, H_, W_).astype(np.float16)
                         for n, c in zip(op["inputs"], sh["C_inputs"])]
                activations[out_name] = np.concatenate(parts, axis=1)
            elif op["op"] in _F16_ISLAND_SIM_OPS:
                _sim_f16_island_op(op, activations, weights_blob)
            elif op["op"] == "linear_f16":
                # fp16 storage, fp32 accumulate -- matches kernel_linear_f16.
                sh = op["shape"]
                w = weights_blob[op["weight"]].astype(np.float32)
                x = in_arr.reshape(sh["M"], sh["K"]).astype(np.float32)
                y = x @ w.reshape(sh["N"], sh["K"]).T
                if op.get("bias"):
                    y = y + weights_blob[op["bias"]].astype(np.float32)
                activations[out_name] = y.astype(np.float16)
            elif op["op"] == "lstm_f16":
                # Mirrors kernel_lstm_f16: fp16 storage AND fp16 gate-GEMM
                # accumulate (each product rounded to fp16, then added in fp16),
                # with the sigmoid/tanh/cell update in float32. The fp16 accumulate
                # is modelled step by step rather than as one matmul, because the
                # rounding is what the device does.
                sh = op["shape"]
                H = int(sh["hidden_size"]); IS = int(sh["input_size"])
                w_ih = weights_blob[op["weight"]].reshape(4 * H, IS)
                w_hh = weights_blob[op["weight_hh"]].reshape(4 * H, H)
                b = weights_blob[op["bias"]].astype(np.float32)
                h_name, c_name = (op["state"] if isinstance(op["state"], (list, tuple))
                                  else (op["state"]["h"], op["state"]["c"]))
                h_prev = activations.get(h_name)
                c_prev = activations.get(c_name)
                h = (np.zeros(H, np.float16) if h_prev is None
                     else h_prev.reshape(-1).astype(np.float16))
                c = (np.zeros(H, np.float32) if c_prev is None
                     else c_prev.reshape(-1).astype(np.float32))
                x = in_arr.reshape(-1)[:IS].astype(np.float16)
                px = (x.astype(np.float32)
                      * w_ih.astype(np.float32)).astype(np.float16)   # [4H, IS]
                ph = (h.astype(np.float32)
                      * w_hh.astype(np.float32)).astype(np.float16)   # [4H, H]
                ax = np.zeros(4 * H, np.float16)
                for k in range(IS):
                    ax = (ax.astype(np.float32)
                          + px[:, k].astype(np.float32)).astype(np.float16)
                ah = np.zeros(4 * H, np.float16)
                for k in range(H):
                    ah = (ah.astype(np.float32)
                          + ph[:, k].astype(np.float32)).astype(np.float16)
                pre = (ax.astype(np.float32) + ah.astype(np.float32) + b)
                ig = (1.0 / (1.0 + np.exp(-pre[0:H]))).astype(np.float32)
                fg = (1.0 / (1.0 + np.exp(-pre[H:2*H]))).astype(np.float32)
                cg = np.tanh(pre[2*H:3*H]).astype(np.float32)
                og = (1.0 / (1.0 + np.exp(-pre[3*H:4*H]))).astype(np.float32)
                c_new = (fg * c + ig * cg).astype(np.float32)
                out_f16 = (og * np.tanh(c_new).astype(np.float32)).astype(np.float16)
                activations[c_name] = c_new.astype(np.float16).reshape(1, H)
                activations[h_name] = out_f16.reshape(1, H)
                activations[out_name] = out_f16.reshape(1, H)
            elif op['op'] == "relu_f16":
                activations[out_name] = np.maximum(
                    in_arr.astype(np.float16), np.float16(0.0))
            elif op['op'] == "add_f16":
                a = activations[op['inputs'][0]].astype(np.float32)
                b = activations[op['inputs'][1]].astype(np.float32)
                activations[out_name] = (a + b).astype(np.float16)
            elif op['op'] == "batchnorm2d_f16":
                sh = op['shape']; q = op['quant']
                scale_pc = weights_blob[op['weight']].astype(np.float32)
                bias_pc = weights_blob[op['bias']].astype(np.float32)
                x = in_arr.reshape(sh['N'], sh['C'], sh['H'], sh['W']).astype(np.float32)
                y = scale_pc[None, :, None, None] * x + bias_pc[None, :, None, None]
                if q.get('activation_min', -1) == 0:
                    y = np.maximum(y, np.float32(0.0))
                activations[out_name] = y.astype(np.float16)
            else:
                raise NotImplementedError(
                    f"int8 simulator: unsupported op {op['op']}"
                )
    _mb_golden_sim(activations)

    # MB_GOLDEN_EVAL_NPZ=<npz> (hw-suite fs-nets, host accuracy gates): run the same simulator on every frame of the
    # npz (single input: key 'x' [N, *input_shape]; multi-input: 'x0', 'x1', ... in input order), each input quantized
    # exactly as the golden's, and save the dequantized outputs (float32 [N, ...], output-tensor order concatenated) to
    # MB_GOLDEN_EVAL_OUT. Off by default; writes nothing else and changes nothing.
    _evnpz = os.environ.get("MB_GOLDEN_EVAL_NPZ")
    if _evnpz:
        _ez = np.load(_evnpz)
        _keys = ["x"] if len(input_node_names) == 1 else [f"x{i}" for i in range(len(input_node_names))]
        _nfr = int(_ez[_keys[0]].shape[0])
        _outs = []
        for _fi in range(_nfr):
            _acts = {}
            for _k, _nm in zip(_keys, input_node_names):
                _si = torch.from_numpy(np.ascontiguousarray(_ez[_k][_fi]).astype(np.float32))
                _dt = input_dtype_map.get(_nm, "i8")
                if _dt == "i8":
                    _acts[_nm] = _quantize_per_tensor_sym(_si, scales[_nm]).reshape(list(_si.shape)).astype(np.int8)
                elif _dt == "f16":
                    _acts[_nm] = _si.numpy().astype(np.float16)
                else:
                    _acts[_nm] = _si.numpy().astype(np.float32)
            _mb_golden_sim(_acts)
            _row = []
            for _t in output_tensors:
                _a = np.asarray(_acts[_t]).reshape(-1)
                if tensors_meta.get(_t, {}).get("dtype") == "f16":
                    _row.append(_a.astype(np.float32))
                else:
                    _row.append(_a.astype(np.float32) * np.float32(tensors_meta[_t]["quant"]["scale"]))
            _outs.append(np.concatenate(_row))
            print(f"[golden_eval] frame {_fi + 1}/{_nfr}", flush=True)
        np.save(os.environ["MB_GOLDEN_EVAL_OUT"], np.stack(_outs))


    # MB_INT8_DUMP_ACTIVATIONS=<file.npz>: every tensor the simulator produced, flat,
    # under its IR name -- so a host build of the generated C can be compared with the
    # golden at EVERY intermediate, not only at the output. Off by default; writes
    # nothing else and changes nothing.
    _dump = os.environ.get("MB_INT8_DUMP_ACTIVATIONS")
    if _dump:
        np.savez(_dump, **{k: np.asarray(v).reshape(-1) for k, v in activations.items()})

    # Concatenate outputs in IR order (matching multi-output goldens
    # elsewhere). The surface dtype follows the IR: an fp16-promoted tail
    # writes f16 outputs, everything else int8.
    _out_np_dtype = (np.float16
                     if tensors_meta.get(output_tensors[0], {}).get("dtype") == "f16"
                     else np.int8)
    out_q = np.concatenate([
        activations[t].reshape(-1).astype(_out_np_dtype) for t in output_tensors
    ])
    # One flat, native-dtype array per input (input0..N), plus the single
    # packed `input` buffer the harness actually bakes in. When every input
    # shares a dtype the packed buffer is that dtype; when they do not (i8
    # images + f16 lowdim) it is a byte buffer whose slices the generated C
    # re-casts, so the golden must be packed byte-wise the same way.
    inputs_flat = {f"input{i}": q.reshape(-1) for i, q in enumerate(inputs_q)}
    if len(inputs_q) == 1:
        inp_q = inputs_q[0].reshape(-1)
    elif ir_input.get("packed_dtype") != "mixed":
        inp_q = np.concatenate([q.reshape(-1) for q in inputs_q])
    else:
        blob = np.zeros(int(ir_input["packed_bytes"]), dtype=np.int8)
        for entry, q in zip(ir_input["packed_inputs"], inputs_q):
            raw = np.ascontiguousarray(q.reshape(-1)).view(np.int8)
            off = int(entry["byte_offset"])
            blob[off:off + raw.size] = raw
        inp_q = blob

    ir_path = os.path.join(out_dir, "graph.json")
    weights_path = os.path.join(out_dir, "weights.npz")
    io_path = os.path.join(out_dir, "io.npz")
    passes_path = os.path.join(out_dir, "passes_applied.json")
    with open(ir_path, "w") as f:
        json.dump(ir, f, indent=2)
    np.savez(weights_path, **weights_blob)
    np.savez(io_path, input=inp_q, output=out_q, **inputs_flat)
    # passes_applied.json records each fusion / fold pass that fired
    # during this IR extraction plus the IR-side op counts that
    # downstream tooling uses to answer "did my new fusion pattern
    # actually run?" without grepping stdout.
    passes_log = {
        "schema_version": 1,
        "extractor": "extract_graph",
        "enable_fusion": enable_fusion,
        "fusion_target": fusion_target,
        "extended_fusion_active": _extended_fusion_ok,
        "n_fx_nodes": len(nodes),
        "n_ir_ops": len(ir["ops"]),
        "bn_folding_enabled": fold_conv_bn,
        "passes": {
            "linear_relu_fuse": {
                "fired": len(fused_linear_relu),
                "sites": sorted(fused_linear_relu),
            },
            "conv2d_relu_fuse": {
                "fired": len(fused_conv2d_relu),
                "sites": sorted(fused_conv2d_relu),
            },
            "add_relu_fuse": {
                "fired": len(fused_add_relu),
                "sites": sorted(fused_add_relu),
            },
            "bn_relu_fuse": {
                "fired": len(fused_bn_relu),
                "sites": sorted(fused_bn_relu),
            },
            "bn_conv_fuse": {
                "fired": len(folded_bn_names),
                "sites": sorted(folded_bn_names),
            },
            # Gated on --enable-fusion / enable_fusion=True; empty set (and
            # zero-op-count effect) whenever the flag is off, so this key
            # is the flag-on/flag-off diff to grep for on this pass.
            "conv2d_silu_fuse": {
                "fired": len(fused_conv2d_silu),
                "sites": sorted(fused_conv2d_silu),
            },
            "conv2d_pool_fuse": {
                "fired": len(fused_conv2d_pool),
                "sites": sorted(fused_conv2d_pool),
            },
        },
    }
    with open(passes_path, "w") as f:
        json.dump(passes_log, f, indent=2)
    print(f"wrote {ir_path}")
    print(f"wrote {weights_path}  ({len(weights_blob)} tensors)")
    print(f"wrote {io_path}  ({len(inputs_q)} input(s) "
          f"{[str(q.dtype) for q in inputs_q]}, packed dtype={inp_q.dtype}, "
          f"output dtype={out_q.dtype})")
    print(f"wrote {passes_path}  ("
          f"enable_fusion={enable_fusion}, "
          f"linear_relu_fuse={len(fused_linear_relu)}, "
          f"conv2d_relu_fuse={len(fused_conv2d_relu)}, "
          f"add_relu_fuse={len(fused_add_relu)}, "
          f"bn_relu_fuse={len(fused_bn_relu)}, "
          f"bn_conv_fuse={len(folded_bn_names)}, "
          f"conv2d_silu_fuse={len(fused_conv2d_silu)}, "
          f"conv2d_pool_fuse={len(fused_conv2d_pool)})")
    return ir


# ---------------------------------------------------------------------------
# fp32 extractor (unchanged path)
# ---------------------------------------------------------------------------

class _SortedTopk(torch.overrides.TorchFunctionMode):
    """topk(sorted=False) returns its k results in an unspecified order; the
    IR's topk sorts them, so compute the golden with the same (legal) order."""
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func in (torch.topk, torch.Tensor.topk):
            if len(args) > 4:
                args = tuple(args[:4]) + (True,) + tuple(args[5:])
            else:
                kwargs["sorted"] = True
        return func(*args, **kwargs)


# ---------------------------------------------------------------------------
# per-tensor dtypes (--quant native, docs/tensor_dtypes.md)
# ---------------------------------------------------------------------------

# torch dtype of a traced node -> IR tensor dtype (MB has no float64 storage:
# a float64 tensor is stored f32; int8 / int16 never reach a graph input --
# the SOL port refuses that storage -- and are carried as integer-valued f32)
_IR_DTYPE = {torch.float32: "f32", torch.float64: "f32", torch.bfloat16: "bf16", torch.float16: "f16",
             torch.int64: "i64", torch.int32: "i32", torch.int16: "i32", torch.int8: "i32",
             torch.uint8: "u8", torch.bool: "b8"}
_INT_IR = ("i64", "i32", "b8", "u8")
_FLOAT_IR = ("f32", "bf16", "f16")
# data movement: an output the lowering made (no traced node of its own) keeps
# its inputs' float dtype instead of widening to f32
_VALUE_MOVES = {"strided_copy", "strided_scatter", "gather", "gather_dim", "index_select", "cat2_c1",
                "cat3_c1", "cat4_c1", "catn", "flip", "upsample_nearest"}
_ALIAS = ("view", "chunk2_c1")
_TO_FP32_METHODS = {"bfloat16": "float", "half": "float", "double": "float"}


def _fp32_twin(gm: "torch.fx.GraphModule") -> None:
    """Turn a graph traced at the model's own dtypes into its fp32 twin (in
    place): every bf16 / fp16 / fp64 dtype argument becomes float32
    (``x.to(torch.bfloat16)``, ``torch.zeros(..., dtype=...)``), ``.bfloat16()``
    / ``.half()`` / ``.double()`` become ``.float()``, and float parameters,
    buffers and constants are widened (exactly). This is the SOL port's fp32
    rewrite done on the traced graph, so the lowering sees the graph it always
    sees, while the dtypes of the original trace are kept apart."""
    low = (torch.bfloat16, torch.float16, torch.float64)

    def sub(a):
        return torch.float32 if isinstance(a, torch.dtype) and a in low else a
    for n in gm.graph.nodes:
        n.args = torch.fx.node.map_aggregate(n.args, sub)
        n.kwargs = torch.fx.node.map_aggregate(n.kwargs, sub)
        if n.op == "call_method" and n.target in _TO_FP32_METHODS:
            n.target = _TO_FP32_METHODS[n.target]
    gm.float()
    for n in gm.graph.nodes:
        if n.op != "get_attr":
            continue
        *path, leaf = str(n.target).split(".")
        obj = gm
        for p in path:
            obj = getattr(obj, p)
        v = getattr(obj, leaf, None)
        if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != torch.float32:
            if isinstance(v, torch.nn.Parameter):
                v.data = v.data.float()
            elif leaf in getattr(obj, "_buffers", {}):
                obj._buffers[leaf] = v.float()
            else:
                setattr(obj, leaf, v.float())
    gm.recompile()


def _native_trace(model: torch.nn.Module, sample_inputs: list):
    """--quant native: trace ``model`` on ``sample_inputs`` at their own dtypes,
    record every node's dtype (``gm.meta["mb_native_dtypes"]``: node name ->
    IR dtype), then make the graph its fp32 twin (``_fp32_twin``) for the
    lowering -> (gm, reference, the inputs with float tensors widened to
    float32). ``reference`` is the twin before the compound-activation /
    loss rewrites (whose marker nodes do not compute): the golden's model."""
    gm = _trace(model, sample_inputs)
    ShapeProp(gm).propagate(*sample_inputs)
    native = {}
    for n in gm.graph.nodes:
        tm = n.meta.get("tensor_meta")
        dt = getattr(tm, "dtype", None)
        if dt is not None:
            if dt not in _IR_DTYPE:
                # (the wording extract-failure classifiers match, as _f_cast's)
                raise NotImplementedError(f"{n.name}: {dt}: no fp8/fp4 storage in the IR"
                                          if "float8" in str(dt) or "float4" in str(dt) else
                                          f"{n.name}: no IR storage for {dt}")
            native[n.name] = _IR_DTYPE[dt]
    _fp32_twin(gm)
    f32 = [t.float() if torch.is_tensor(t) and t.is_floating_point() else t for t in sample_inputs]
    ShapeProp(gm).propagate(*f32)
    import copy
    ref = copy.deepcopy(gm)
    _maybe_fuse_compound_activation(gm)
    _maybe_fuse_loss(gm)
    gm.meta["mb_native_dtypes"] = native
    return gm, ref, f32


def _native_storage(ops, tensors, weights, input_names, output_names, native, ints) -> dict:
    """Storage dtype of every IR tensor of a mixed IR (docs/tensor_dtypes.md):

    * graph inputs and outputs: the source's dtype (integer / bool ones as
      real integers: i64 / i32 / b8 / u8);
    * every other tensor of a traced node: its float dtype; integer-valued
      ones (indices, masks) are exact f32 inside the graph, as in an fp32 IR;
    * argmax / argmin outputs: i64 (their kernels write int64_t);
    * float constants: their traced dtype; integer constants keep their array;
    * tensors the lowering made (no node of their own): an alias' or a data
      movement's keeps its input's dtype, a computed one is f32 -- a torch op
      on bf16 computes in fp32 and rounds once, at its output."""
    S = {}
    for t, m in tensors.items():
        nat = native.get(t)
        if m.get("const"):
            arr = weights.get(m["const"])
            S[t] = None if arr is not None and arr.dtype.kind in "iub" else \
                (nat if nat in _FLOAT_IR else "f32")
        elif t in ints:
            S[t] = "i64"
        elif t in input_names or t in output_names:
            S[t] = nat or "f32"
        elif nat is not None:
            S[t] = nat if nat in _FLOAT_IR else "f32"
    for o in ops:                         # lowering-made tensors, in op order
        for t in o["outputs"]:
            if t in S:
                continue
            fl = {S.get(i) for i in o["inputs"] if S.get(i) in _FLOAT_IR}
            if (o["op"] in _ALIAS or o["op"] in _VALUE_MOVES) and len(fl) == 1:
                S[t] = fl.pop()
            else:
                S[t] = "f32"
    for t in tensors:
        S.setdefault(t, None if tensors[t].get("const") else "f32")
    return S


def _cast_path(src: str, dst: str) -> list:
    from modelblaster.pipeline.cuda_dtypes import CASTS
    if (src, dst) in CASTS:
        return [(src, dst)]
    return [(src, "f32"), ("f32", dst)]


class _Retyper:
    """Rebuilds a mixed IR's op list with the casts its dtypes need."""

    def __init__(self, tensors, S):
        self.tensors, self.S, self.ops, self.memo = tensors, S, [], {}

    def _new(self, base: str, dt: str) -> str:
        name, k = f"{base}__{dt}", 1
        while name in self.tensors:
            name, k = f"{base}__{dt}{k}", k + 1
        self.tensors[name] = {"shape": list(self.tensors[base]["shape"]), "dtype": dt, "quant": None}
        self.S[name] = dt
        return name

    def cast(self, src: str, dst_t: str) -> None:
        """Append the cast(s) writing tensor dst_t from tensor src."""
        from modelblaster.pipeline.cuda_dtypes import cast_kind
        steps = _cast_path(self.S[src], self.S[dst_t])
        cur = src
        for k, (a, b) in enumerate(steps):
            out = dst_t if k == len(steps) - 1 else self._new(src, b)
            n = int(np.prod(self.tensors[src]["shape"])) if self.tensors[src]["shape"] else 1
            self.ops.append({"name": f"{out}__cast", "op": cast_kind(a, b), "inputs": [cur], "outputs": [out],
                             "shape": {"n": n}})
            cur = out

    def as_dtype(self, t: str, dt: str) -> str:
        """Tensor t at storage dt (a cast, made once per (t, dt))."""
        if self.S.get(t) in (None, dt):
            return t
        if (t, dt) not in self.memo:
            out = self._new(t, dt)
            self.cast(t, out)
            self.memo[(t, dt)] = out
        return self.memo[(t, dt)]


def _native_views(ops, tensors, S, input_names) -> list:
    """First pass of the retyping (before output views are materialized): the
    integer graph inputs are read through an f32 copy, and an alias whose two
    sides differ in dtype (a traced ``.to()`` / ``.float()`` lowers to a view)
    becomes a cast -- of its window when it is not the whole input."""
    R = _Retyper(tensors, S)
    int_in = {t for t in input_names if S.get(t) in _INT_IR}
    for o in ops:
        o["inputs"] = [R.as_dtype(t, "f32") if t in int_in else t for t in o["inputs"]]
        if o["op"] not in _ALIAS:
            R.ops.append(o)
            continue
        src = o["inputs"][0]
        bad = [t for t in o["outputs"] if S[t] != S[src]]
        if not bad:
            R.ops.append(o)
            continue
        n_src = int(np.prod(tensors[src]["shape"])) if tensors[src]["shape"] else 1
        if o["op"] == "view" and not o.get("offset") and o["shape"].get("n") == n_src:
            R.cast(src, o["outputs"][0])          # a pure dtype conversion
            continue
        ren = {}
        for t in bad:
            ren[t] = R._new(t, S[src])
        o["outputs"] = [ren.get(t, t) for t in o["outputs"]]
        R.ops.append(o)
        for t, tmp in ren.items():
            R.cast(tmp, t)
    return R.ops


def _native_ops(ops, tensors, S, weight_roles, ints=frozenset()) -> tuple[list, dict]:
    """Second pass: every kernel op gets one float storage dtype. When all of
    its float tensors share bf16 / fp16 it becomes that op's `_bf16` / `_f16`
    kind; otherwise (fp32 tensors, integer-valued operands, a mix) it runs as
    the fp32 op, reading its bf16 / fp16 inputs through exact casts to f32 and
    writing f32, cast once to each output's dtype. An integer graph output that
    other ops also read (topk indices fed to a gather) is read through its f32
    copy, as an integer input is. -> (ops, weight key -> dtype)."""
    from modelblaster.pipeline.cuda_dtypes import SUFFIX, FLOAT_TENSOR
    R = _Retyper(tensors, S)
    wdt = {}
    for o in ops:
        if o["op"] in _ALIAS or o["op"].startswith("cast_"):
            R.ops.append(o)
            continue
        o["inputs"] = [R.as_dtype(t, "f32") if S.get(t) in _INT_IR and t not in ints else t
                       for t in o["inputs"]]
        fl = [t for t in o["inputs"] + o["outputs"] if S.get(t) in _FLOAT_IR]
        dts = {S[t] for t in fl}
        st = FLOAT_TENSOR[dts.pop()] if len(dts) == 1 else "fp32"
        for role in weight_roles:
            if isinstance(o.get(role), str):
                wdt[o[role]] = {"fp32": "f32", "fp16": "f16", "bf16": "bf16"}[st]
        if st in SUFFIX:
            o["op"] = o["op"] + SUFFIX[st]
            R.ops.append(o)
            continue
        o["inputs"] = [R.as_dtype(t, "f32") if S.get(t) in ("bf16", "f16") else t for t in o["inputs"]]
        ren = {t: R._new(t, "f32") for t in o["outputs"] if S.get(t) not in (None, "f32", "i64")
               or (S.get(t) == "i64" and not o["op"].startswith(("argmax", "argmin")))}
        o["outputs"] = [ren.get(t, t) for t in o["outputs"]]
        for k, v in list((o.get("state") or {}).items()):
            o["state"][k] = ren.get(v, v)
        R.ops.append(o)
        for t, tmp in ren.items():
            R.cast(tmp, t)
    for t, m in tensors.items():
        if S.get(t) is not None:
            m["dtype"] = S[t]
    return R.ops, wdt


def _lowering_signature(node: "torch.fx.Node"):
    """What extract()'s specific branches look at: op, target, each argument's
    kind and shape (or literal value), and the output shape."""
    def arg(a):
        if isinstance(a, torch.fx.Node):
            tm = a.meta.get("tensor_meta")
            return (a.op, tuple(tm.shape) if hasattr(tm, "shape") else None)
        if isinstance(a, (tuple, list)):
            return tuple(arg(x) for x in a)
        if isinstance(a, dict):
            return tuple(sorted((k, arg(v)) for k, v in a.items()))
        if isinstance(a, slice):
            return ("slice", arg(a.start), arg(a.stop), arg(a.step))
        return repr(a)
    tm = node.meta.get("tensor_meta")
    return (node.op, node.target, arg(node.args), arg(node.kwargs),
            tuple(tm.shape) if hasattr(tm, "shape") else None)


def extract(
    model: torch.nn.Module,
    sample_input: "torch.Tensor | list[torch.Tensor]",
    name: str,
    out_dir: str,
    quant: str = "fp32",
    calibration_samples: "list[torch.Tensor] | None" = None,
    input_dtypes: "list[str] | None" = None,
    fp16_op_names: "set[str] | None" = None,
    per_channel: bool = False,
    per_channel_depthwise: bool = False,
    enable_fusion: bool = False,
    fusion_target: "str | None" = None,
    fold_conv_bn: bool = True,
    weight_bits: int = _WEIGHT_BITS_DEFAULT,
    int8_mixed: "str | dict | None" = None,
    _generic: "set[str] | None" = None,
    _gm: "torch.fx.GraphModule | None" = None,
) -> dict[str, Any]:
    """Trace `model`, dump IR + weights + I/O into `out_dir`.

    int8 with `int8_mixed` (a policy name, JSON string or dict;
    pipeline/int8_mixed.py): the model is lowered by the fp32 path
    (constants, broadcasts, slices and every generic op as fp32), then the
    policy's ops (the linears) move to int8 -- an int8 IR with fp32 islands
    (`quant: int8_mixed`) for models the all-int8 extractor cannot lower
    (SmolVLA). calibration_samples (model samples) set the smoothing factors.

    `quant` is recorded in the IR top-level field so downstream stages (and
    cache-key naming) can branch on it. Supported: fp32, fp16, int8.

    `weight_bits` (int8 only) narrows the WEIGHT grid of nn.Linear to 6 or 4
    bits while activations, biases and the requantiser stay exactly int8; it is
    recorded top-level and on each linear_s8 op's `quant` so the image builder
    knows to pack. 8 (the default) reproduces every existing extract
    byte-for-byte.

    fp16 mode: the graph is traced at fp32 (more stable for ShapeProp —
    a few ops error out on half tensors during tracing), but weights,
    inputs, and the golden output are saved as np.float16, and op names
    get a "_f16" suffix so downstream picks the half-precision kernel
    variants. The golden is recomputed via `model.half()` on
    `input.half()` so we're comparing genuine fp16 numerics, not
    fp32-traced numerics down-cast at the boundary.

    bf16 mode (docs/bf16_cuda.md): extracted exactly like fp32 (same trace,
    same shapes, fp32 weight folding), then op kinds get a "_bf16" suffix,
    float tensors dtype "bf16", and every float weight, the inputs and the
    golden are rounded to bfloat16. numpy has no bfloat16, so the npz arrays
    are float32 holding bf16-exact values (cuda_dtypes.round_bf16). The
    golden is the fp32 model on the bf16-rounded inputs, stored as bf16.

    native mode (per-tensor dtypes, docs/tensor_dtypes.md): `model` and
    `sample_input` are the model at its own dtypes (bf16 / fp32 / integer
    tensors as the source has them). It is traced at those dtypes (each
    node's dtype is recorded), then lowered as its fp32 twin (_fp32_twin).
    Every tensor keeps the source's dtype (_native_storage), each op gets one
    float storage dtype and casts are inserted where they differ
    (_native_views, _native_ops). Integer graph inputs / outputs are real
    integer tensors. io.npz holds each input / output at its own dtype
    (`in.<name>`, `out.<name>`) next to the flat float32 `input` / `output`;
    the golden is the fp32 twin on the inputs, each output stored at its dtype.
    """
    if quant == "int8" and int8_mixed:
        import shutil
        import tempfile
        from modelblaster.pipeline import int8_mixed as _i8m
        tmp = tempfile.mkdtemp(prefix="mb_int8_mixed_fp32_")
        try:
            extract(model, sample_input, name, tmp, quant="fp32")
            return _i8m.extract_mixed(tmp, out_dir, calibration_samples, int8_mixed)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    if quant == "int8":
        return extract_int8(
            model, sample_input, name, out_dir,
            calibration_samples=calibration_samples,
            input_dtypes=input_dtypes,
            fp16_op_names=fp16_op_names,
            per_channel=per_channel,
            per_channel_depthwise=per_channel_depthwise,
            enable_fusion=enable_fusion,
            fusion_target=fusion_target,
            fold_conv_bn=fold_conv_bn,
            weight_bits=weight_bits,
        )
    if weight_bits != _WEIGHT_BITS_DEFAULT:
        raise NotImplementedError(
            f"weight_bits={weight_bits!r} is an int8-path option; it has no "
            f"meaning for quant={quant!r}")
    if quant not in ("fp32", "fp16", "bf16", "native"):
        raise NotImplementedError(
            f"quant={quant!r} not supported (have: fp32, fp16, bf16, native, int8)"
        )
    native = quant == "native"
    # bf16: everything below runs as fp32; the bf16 rounding is applied when
    # the artifacts are written (numpy has no bfloat16)
    weight_dtype = np.float16 if quant == "fp16" else np.float32
    op_suffix = {"fp16": "_f16", "bf16": "_bf16"}.get(quant, "")
    store_dtype = {"fp16": "f16", "bf16": "bf16"}.get(quant)
    os.makedirs(out_dir, exist_ok=True)
    model = model.eval()

    # Normalise sample_input to a list so multi-input models (matmul A+B,
    # bmm) work with the same code path as single-input ones.
    if isinstance(sample_input, torch.Tensor):
        sample_inputs: list[torch.Tensor] = [sample_input]
    else:
        sample_inputs = list(sample_input)

    if native and _gm is None:
        # trace at the model's own dtypes; lower (and compute the golden on)
        # its fp32 twin, which then stands in for the model
        gm, ref, f32_inputs = _native_trace(model, sample_inputs)
        return extract(ref, f32_inputs, name, out_dir, quant=quant, _gm=gm)
    if _gm is not None:
        gm = _gm
    else:
        gm = _trace(model, sample_inputs)
        ShapeProp(gm).propagate(*sample_inputs)
        _maybe_fuse_compound_activation(gm)
        _maybe_fuse_loss(gm)

    if _generic is None:
        # Lower every node with its specific branch below; a node that branch
        # rejects is retried through generic_lowering (shape-generic ops)
        # when that can express it. Graphs that extracted before are
        # unchanged. Each retry re-runs the lowering loop on the same traced
        # graph, so only nodes that actually fail pay for it.
        from modelblaster.pipeline.generic_lowering import GenericLowering
        probe = GenericLowering(gm, {}, [], {}, weight_dtype, set())
        generic = {n.name for n in gm.graph.nodes if probe.obviously_generic(n)}
        while True:
            _LOWERING_NODE[0] = None
            try:
                return extract(model, sample_input, name, out_dir, quant=quant,
                               calibration_samples=calibration_samples,
                               input_dtypes=input_dtypes,
                               fp16_op_names=fp16_op_names,
                               per_channel=per_channel, _generic=generic, _gm=gm)
            except (NotImplementedError, AttributeError, TypeError, KeyError,
                    IndexError, ValueError):
                node = _LOWERING_NODE[0]
                if node is None or node.name in generic or not probe.can_lower(node):
                    raise
                # the specific branches decide from op, target, shapes and
                # argument kinds, so a node's structural twins (one per step
                # of an unrolled loop) would be rejected the same way: route
                # them together rather than paying one re-lowering each
                sig = _lowering_signature(node)
                generic.update(n.name for n in gm.graph.nodes
                               if n.name not in generic and _lowering_signature(n) == sig
                               and probe.can_lower(n))
                generic.add(node.name)

    # KernelBench Phase 2 has a few compound activations that don't
    # appear as a single FX node — they're hand-rolled with primitive
    # ops (mul/add/abs/pow/div/tanh/sigmoid). When the entire forward
    # graph matches one of those known shapes we collapse it into a
    # single fused op via _maybe_fuse_compound_activation, which
    # rewrites the FX graph in place by replacing the multi-node
    # subgraph with a single call to a stub `_agents_compound_<name>`
    # marker function. The per-node iteration below then sees that
    # marker and emits a clean single-op IR. (Applied right after tracing.)

    tensors: dict[str, dict] = {}
    ops: list[dict] = []
    weights: dict[str, np.ndarray] = {}

    input_names: list[str] = []
    output_names: list[str] = []

    # Pre-scan: mark transpose nodes that feed directly into matmul/mm as
    # skip — they get fused into matmul_ta/matmul_tb/matmul_tatb op variants
    # and must not emit their own IR op or allocate a buffer.
    # Two FX forms for transpose:
    #   • A.t()  → call_method  target="t"
    #   • A.T    → call_function target=builtins.getattr, args=(A, 'T')
    def _is_transpose_node(n: Any) -> bool:
        if not isinstance(n, torch.fx.Node):
            return False
        if n.op == "call_method" and n.target == "t":
            return True
        if (n.op == "call_function" and
                getattr(n.target, "__name__", "") == "getattr" and
                len(n.args) == 2 and n.args[1] == "T"):
            return True
        return False

    _skip_nodes: set = set()
    for _n in gm.graph.nodes:
        # `@` traces to operator.matmul (name "matmul"), not torch.matmul —
        # match by name too so the diag/transpose fusions fire for both.
        if (_n.op == "call_function" and
                (_n.target in (torch.matmul, torch.mm, _operator.matmul)
                 or getattr(_n.target, "__name__", "") in ("matmul", "mm"))):
            for _arg in _n.args[:2]:
                if _is_transpose_node(_arg):
                    _skip_nodes.add(_arg)
                # diag(A) @ B is fused into diag_matmul; the diag node itself
                # emits no op.
                elif (isinstance(_arg, torch.fx.Node)
                      and _arg.op == "call_function"
                      and getattr(_arg.target, "__name__", "") == "diag"):
                    _skip_nodes.add(_arg)

    from modelblaster.pipeline.generic_lowering import GenericLowering
    _gl = GenericLowering(gm, tensors, ops, weights, weight_dtype, _skip_nodes)

    for node in gm.graph.nodes:
        if node in _skip_nodes:
            continue
        _LOWERING_NODE[0] = node
        if node.name in _generic:
            _gl.lower(node)
            continue
        if node.op == "placeholder":
            input_names.append(node.name)
            tensors[node.name] = _tensor_meta(node)

        elif node.op == "call_module":
            mod = gm.get_submodule(node.target)
            if not isinstance(mod, SUPPORTED_MODULES):
                raise NotImplementedError(
                    f"unsupported module {type(mod).__name__} at node {node.name}"
                )
            if type(mod).__name__ == "RMSNorm":
                # nn.RMSNorm has no branch of its own below: lower it as F.rms_norm
                # is (it used to fall through every branch and emit nothing, leaving
                # its output a tensor no op writes)
                _gl.lower(node)
                continue
            in_name = node.args[0].name
            out_name = node.name
            # nn.LSTM returns a tuple (output, (h,c)); _tensor_meta can't read a
            # tuple node's shape. The LSTM branch registers its own per-layer
            # output tensors below, so skip the scalar-meta assignment here.
            if not isinstance(mod, torch.nn.LSTM):
                tensors[out_name] = _tensor_meta(node)

            if isinstance(mod, torch.nn.Linear):
                w_key = f"{node.target}.weight"
                b_key = f"{node.target}.bias" if mod.bias is not None else None
                weights[w_key] = mod.weight.detach().cpu().numpy().astype(weight_dtype)
                if b_key is not None:
                    weights[b_key] = mod.bias.detach().cpu().numpy().astype(weight_dtype)
                in_shape = tensors[in_name]["shape"]
                out_shape = tensors[out_name]["shape"]
                M = int(np.prod(in_shape[:-1]))
                K = int(in_shape[-1])
                N = int(out_shape[-1])
                ops.append({
                    "name": str(node.target),
                    "op": "linear",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "weight": w_key,
                    "bias": b_key,
                    "shape": {"M": M, "K": K, "N": N},
                })

            elif isinstance(mod, torch.nn.ReLU):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "relu",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                })

            elif isinstance(mod, torch.nn.ELU):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "elu",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                    "alpha": float(mod.alpha),
                })

            elif isinstance(mod, torch.nn.Conv2d):
                w_key = f"{node.target}.weight"
                b_key = f"{node.target}.bias" if mod.bias is not None else None
                weights[w_key] = mod.weight.detach().cpu().numpy().astype(weight_dtype)
                if b_key is not None:
                    weights[b_key] = mod.bias.detach().cpu().numpy().astype(weight_dtype)
                in_shape = tensors[in_name]["shape"]
                out_shape = tensors[out_name]["shape"]
                # NCHW.
                N_, IC, IH, IW = (int(s) for s in in_shape)
                _, OC, OH, OW = (int(s) for s in out_shape)
                KH, KW = _pair(mod.kernel_size)
                SH, SW = _pair(mod.stride)
                PH, PW = _pair(mod.padding)
                DH, DW = _pair(mod.dilation)
                # Depthwise conv: each output channel reads from one input
                # channel via its own [1, KH, KW] filter. Detected when
                # groups == in_channels == out_channels. Different memory
                # access pattern (no IC reduction) so it gets its own kernel.
                if mod.groups == 1:
                    ops.append({
                        "name": str(node.target),
                        "op": "conv2d",
                        "inputs": [in_name],
                        "outputs": [out_name],
                        "weight": w_key,
                        "bias": b_key,
                        "shape": {
                            "N": N_, "IC": IC, "IH": IH, "IW": IW,
                            "OC": OC, "OH": OH, "OW": OW,
                            "KH": KH, "KW": KW,
                            "SH": SH, "SW": SW,
                            "PH": PH, "PW": PW,
                            "DH": DH, "DW": DW,
                        },
                    })
                elif mod.groups == IC and IC == OC and DH == 1 and DW == 1:
                    ops.append({
                        "name": str(node.target),
                        "op": "conv2d_dw",
                        "inputs": [in_name],
                        "outputs": [out_name],
                        "weight": w_key,
                        "bias": b_key,
                        "shape": {
                            "N": N_, "C": IC,
                            "IH": IH, "IW": IW,
                            "OH": OH, "OW": OW,
                            "KH": KH, "KW": KW,
                            "SH": SH, "SW": SW,
                            "PH": PH, "PW": PW,
                        },
                    })
                else:
                    raise NotImplementedError(
                        f"Conv2d with groups={mod.groups} (IC={IC}, OC={OC}) "
                        f"not supported — only groups=1 (standard) and "
                        f"groups=IC=OC (depthwise) are wired up at "
                        f"{node.name}"
                    )

            elif isinstance(mod, torch.nn.Conv1d):
                # 1D conv → conv2d with a unit height dim: input [N,C,L] is
                # [N,C,1,L]; weight [OC,IC,K] → [OC,IC,1,K]; KH=1, KW=K.
                # Dilation maps to DW (the height dim is degenerate, DH=1).
                (Dl,) = _as_tuple1(mod.dilation)
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                out_shape = [int(s) for s in tensors[out_name]["shape"]]
                N_, IC, IW = in_shape
                OC, OW = out_shape[1], out_shape[2]
                (K,) = _as_tuple1(mod.kernel_size)
                (S,) = _as_tuple1(mod.stride)
                (P,) = _as_tuple1(mod.padding)
                w_key = f"{node.target}.weight"
                b_key = f"{node.target}.bias" if mod.bias is not None else None
                w = mod.weight.detach().cpu().numpy().astype(weight_dtype)
                weights[w_key] = w.reshape(w.shape[0], w.shape[1], 1, w.shape[2])
                if b_key is not None:
                    weights[b_key] = mod.bias.detach().cpu().numpy().astype(weight_dtype)
                if mod.groups == 1:
                    ops.append({
                        "name": str(node.target), "op": "conv2d",
                        "inputs": [in_name], "outputs": [out_name],
                        "weight": w_key, "bias": b_key,
                        "shape": {"N": N_, "IC": IC, "IH": 1, "IW": IW,
                                  "OC": OC, "OH": 1, "OW": OW,
                                  "KH": 1, "KW": K, "SH": 1, "SW": S,
                                  "PH": 0, "PW": P, "DH": 1, "DW": Dl},
                    })
                elif mod.groups == IC and IC == OC and Dl == 1:
                    ops.append({
                        "name": str(node.target), "op": "conv2d_dw",
                        "inputs": [in_name], "outputs": [out_name],
                        "weight": w_key, "bias": b_key,
                        "shape": {"N": N_, "C": IC, "IH": 1, "IW": IW,
                                  "OH": 1, "OW": OW, "KH": 1, "KW": K,
                                  "SH": 1, "SW": S, "PH": 0, "PW": P},
                    })
                else:
                    raise NotImplementedError(
                        f"Conv1d groups={mod.groups} (IC={IC},OC={OC}) "
                        f"dilation={Dl} at {node.name}: only standard and "
                        f"non-dilated depthwise wired")

            elif isinstance(mod, torch.nn.ConvTranspose1d):
                # 1D transposed conv → conv_transpose2d, unit height dim.
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                out_shape = [int(s) for s in tensors[out_name]["shape"]]
                N_, IC, IW = in_shape
                OC, OW = out_shape[1], out_shape[2]
                (K,) = _as_tuple1(mod.kernel_size)
                (S,) = _as_tuple1(mod.stride)
                (P,) = _as_tuple1(mod.padding)
                (Dl,) = _as_tuple1(mod.dilation)
                w_key = f"{node.target}.weight"
                b_key = f"{node.target}.bias" if mod.bias is not None else None
                w = mod.weight.detach().cpu().numpy().astype(weight_dtype)
                weights[w_key] = w.reshape(w.shape[0], w.shape[1], 1, w.shape[2])
                if b_key is not None:
                    weights[b_key] = mod.bias.detach().cpu().numpy().astype(weight_dtype)
                ops.append({
                    "name": str(node.target), "op": "conv_transpose2d",
                    "inputs": [in_name], "outputs": [out_name],
                    "weight": w_key, "bias": b_key,
                    "shape": {"N": N_, "IC": IC, "IH": 1, "IW": IW,
                              "OC": OC, "OH": 1, "OW": OW,
                              "KH": 1, "KW": K, "SH": 1, "SW": S,
                              "PH": 0, "PW": P, "DH": 1, "DW": Dl,
                              "G": int(mod.groups)},
                })

            elif isinstance(mod, torch.nn.ConvTranspose2d):
                # Transposed conv. Weight is [IC, OC/G, KH, KW]. OH/OW come from
                # the traced output shape, so output_padding is already folded
                # in. The rvv backend repacks this 4D weight to IHWO like any
                # conv weight; the kernel honors that via its IHWOC branch.
                w_key = f"{node.target}.weight"
                b_key = f"{node.target}.bias" if mod.bias is not None else None
                weights[w_key] = mod.weight.detach().cpu().numpy().astype(weight_dtype)
                if b_key is not None:
                    weights[b_key] = mod.bias.detach().cpu().numpy().astype(weight_dtype)
                in_shape = tensors[in_name]["shape"]
                out_shape = tensors[out_name]["shape"]
                N_, IC, IH, IW = (int(s) for s in in_shape)
                _, OC, OH, OW = (int(s) for s in out_shape)
                KH, KW = _pair(mod.kernel_size)
                SH, SW = _pair(mod.stride)
                PH, PW = _pair(mod.padding)
                DH, DW = _pair(mod.dilation)
                G = int(mod.groups)
                ops.append({
                    "name": str(node.target),
                    "op": "conv_transpose2d",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "weight": w_key,
                    "bias": b_key,
                    "shape": {
                        "N": N_, "IC": IC, "IH": IH, "IW": IW,
                        "OC": OC, "OH": OH, "OW": OW,
                        "KH": KH, "KW": KW,
                        "SH": SH, "SW": SW,
                        "PH": PH, "PW": PW,
                        "DH": DH, "DW": DW,
                        "G": G,
                    },
                })

            elif isinstance(mod, torch.nn.Conv3d):
                # 3D conv (NCDHW). Weight [OC, IC/G, KD, KH, KW] is 5D so the
                # backend leaves it in OIDHW (no IHWO repack for 5D).
                w_key = f"{node.target}.weight"
                b_key = f"{node.target}.bias" if mod.bias is not None else None
                weights[w_key] = mod.weight.detach().cpu().numpy().astype(weight_dtype)
                if b_key is not None:
                    weights[b_key] = mod.bias.detach().cpu().numpy().astype(weight_dtype)
                N_, IC, ID, IH, IW = (int(s) for s in tensors[in_name]["shape"])
                _, OC, OD, OH, OW = (int(s) for s in tensors[out_name]["shape"])
                KD, KH, KW = _triple(mod.kernel_size)
                SD, SH, SW = _triple(mod.stride)
                PD, PH, PW = _triple(mod.padding)
                DD, DH, DW = _triple(mod.dilation)
                ops.append({
                    "name": str(node.target), "op": "conv3d",
                    "inputs": [in_name], "outputs": [out_name],
                    "weight": w_key, "bias": b_key,
                    "shape": {"N": N_, "IC": IC, "ID": ID, "IH": IH, "IW": IW,
                              "OC": OC, "OD": OD, "OH": OH, "OW": OW,
                              "KD": KD, "KH": KH, "KW": KW,
                              "SD": SD, "SH": SH, "SW": SW,
                              "PD": PD, "PH": PH, "PW": PW,
                              "DD": DD, "DH": DH, "DW": DW, "G": int(mod.groups)},
                })

            elif isinstance(mod, torch.nn.ConvTranspose3d):
                # 3D transposed conv. Weight [IC, OC/G, KD, KH, KW] (5D). OD/OH/
                # OW come from the traced output shape (output_padding folded in).
                w_key = f"{node.target}.weight"
                b_key = f"{node.target}.bias" if mod.bias is not None else None
                weights[w_key] = mod.weight.detach().cpu().numpy().astype(weight_dtype)
                if b_key is not None:
                    weights[b_key] = mod.bias.detach().cpu().numpy().astype(weight_dtype)
                N_, IC, ID, IH, IW = (int(s) for s in tensors[in_name]["shape"])
                _, OC, OD, OH, OW = (int(s) for s in tensors[out_name]["shape"])
                KD, KH, KW = _triple(mod.kernel_size)
                SD, SH, SW = _triple(mod.stride)
                PD, PH, PW = _triple(mod.padding)
                DD, DH, DW = _triple(mod.dilation)
                ops.append({
                    "name": str(node.target), "op": "conv_transpose3d",
                    "inputs": [in_name], "outputs": [out_name],
                    "weight": w_key, "bias": b_key,
                    "shape": {"N": N_, "IC": IC, "ID": ID, "IH": IH, "IW": IW,
                              "OC": OC, "OD": OD, "OH": OH, "OW": OW,
                              "KD": KD, "KH": KH, "KW": KW,
                              "SD": SD, "SH": SH, "SW": SW,
                              "PD": PD, "PH": PH, "PW": PW,
                              "DD": DD, "DH": DH, "DW": DW, "G": int(mod.groups)},
                })

            elif isinstance(mod, torch.nn.MaxPool3d):
                N_, C, ID, IH, IW = (int(s) for s in tensors[in_name]["shape"])
                _, _, OD, OH, OW = (int(s) for s in tensors[out_name]["shape"])
                KD, KH, KW = _triple(mod.kernel_size)
                SD, SH, SW = _triple(mod.stride if mod.stride is not None
                                     else mod.kernel_size)
                PD, PH, PW = _triple(mod.padding)
                DD, DH, DW = _triple(mod.dilation)
                ops.append({
                    "name": str(node.target), "op": "maxpool3d",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"N": N_, "C": C, "ID": ID, "IH": IH, "IW": IW,
                              "OD": OD, "OH": OH, "OW": OW,
                              "KD": KD, "KH": KH, "KW": KW,
                              "SD": SD, "SH": SH, "SW": SW,
                              "PD": PD, "PH": PH, "PW": PW,
                              "DD": DD, "DH": DH, "DW": DW},
                })

            elif isinstance(mod, torch.nn.AvgPool3d):
                N_, C, ID, IH, IW = (int(s) for s in tensors[in_name]["shape"])
                _, _, OD, OH, OW = (int(s) for s in tensors[out_name]["shape"])
                KD, KH, KW = _triple(mod.kernel_size)
                SD, SH, SW = _triple(mod.stride if mod.stride is not None
                                     else mod.kernel_size)
                PD, PH, PW = _triple(mod.padding)
                if not mod.count_include_pad and (PD or PH or PW):
                    raise NotImplementedError(
                        f"AvgPool3d count_include_pad=False with padding at "
                        f"{node.name}")
                ops.append({
                    "name": str(node.target), "op": "avgpool3d",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"N": N_, "C": C, "ID": ID, "IH": IH, "IW": IW,
                              "OD": OD, "OH": OH, "OW": OW,
                              "KD": KD, "KH": KH, "KW": KW,
                              "SD": SD, "SH": SH, "SW": SW,
                              "PD": PD, "PH": PH, "PW": PW},
                })

            elif isinstance(mod, torch.nn.MaxPool2d):
                in_shape = tensors[in_name]["shape"]
                out_shape = tensors[out_name]["shape"]
                N_, C, IH, IW = (int(s) for s in in_shape)
                _, _, OH, OW = (int(s) for s in out_shape)
                KH, KW = _pair(mod.kernel_size)
                SH, SW = _pair(mod.stride)
                PH, PW = _pair(mod.padding)
                DH, DW = _pair(mod.dilation)
                if (OH != (IH + 2 * PH - DH * (KH - 1) - 1) // SH + 1 or
                        OW != (IW + 2 * PW - DW * (KW - 1) - 1) // SW + 1):
                    # ceil_mode=True: kernel_maxpool2d derives OH/OW with
                    # floor and would mis-index; maxpool2d_ex takes them.
                    raise NotImplementedError(
                        f"MaxPool2d ceil_mode at {node.name}")
                ops.append({
                    "name": str(node.target),
                    "op": "maxpool2d",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {
                        "N": N_, "C": C,
                        "IH": IH, "IW": IW,
                        "OH": OH, "OW": OW,
                        "KH": KH, "KW": KW,
                        "SH": SH, "SW": SW,
                        "PH": PH, "PW": PW,
                        "DH": DH, "DW": DW,
                    },
                })

            elif isinstance(mod, torch.nn.AvgPool2d):
                in_shape = tensors[in_name]["shape"]
                out_shape = tensors[out_name]["shape"]
                N_, C, IH, IW = (int(s) for s in in_shape)
                _, _, OH, OW = (int(s) for s in out_shape)
                KH, KW = _pair(mod.kernel_size)
                # nn.AvgPool2d.stride defaults to None → same as kernel_size.
                SH, SW = _pair(mod.stride if mod.stride is not None
                               else mod.kernel_size)
                PH, PW = _pair(mod.padding)
                if not mod.count_include_pad and (PH or PW):
                    raise NotImplementedError(
                        f"AvgPool2d count_include_pad=False with padding is not "
                        f"supported at {node.name}")
                ops.append({
                    "name": str(node.target),
                    "op": "avgpool2d",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {
                        "N": N_, "C": C,
                        "IH": IH, "IW": IW,
                        "OH": OH, "OW": OW,
                        "KH": KH, "KW": KW,
                        "SH": SH, "SW": SW,
                        "PH": PH, "PW": PW,
                    },
                })

            elif isinstance(mod, torch.nn.MaxPool1d):
                # 1D max pool → maxpool2d with a unit height dim.
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                out_shape = [int(s) for s in tensors[out_name]["shape"]]
                N_, C, IW = in_shape
                OW = out_shape[2]
                (K,) = _as_tuple1(mod.kernel_size)
                (S,) = _as_tuple1(mod.stride if mod.stride is not None
                                  else mod.kernel_size)
                (P,) = _as_tuple1(mod.padding)
                (Dl,) = _as_tuple1(mod.dilation)
                ops.append({
                    "name": str(node.target), "op": "maxpool2d",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"N": N_, "C": C, "IH": 1, "IW": IW,
                              "OH": 1, "OW": OW, "KH": 1, "KW": K,
                              "SH": 1, "SW": S, "PH": 0, "PW": P,
                              "DH": 1, "DW": Dl},
                })

            elif isinstance(mod, torch.nn.AvgPool1d):
                # 1D average pool → avgpool2d with a unit height dim.
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                out_shape = [int(s) for s in tensors[out_name]["shape"]]
                N_, C, IW = in_shape
                OW = out_shape[2]
                (K,) = _as_tuple1(mod.kernel_size)
                (S,) = _as_tuple1(mod.stride if mod.stride is not None
                                  else mod.kernel_size)
                (P,) = _as_tuple1(mod.padding)
                ops.append({
                    "name": str(node.target), "op": "avgpool2d",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"N": N_, "C": C, "IH": 1, "IW": IW,
                              "OH": 1, "OW": OW, "KH": 1, "KW": K,
                              "SH": 1, "SW": S, "PH": 0, "PW": P},
                })

            elif isinstance(mod, torch.nn.LayerNorm):
                # LayerNorm over the trailing normalized_shape dims. K = product
                # of normalized_shape, M = product of the leading dims. gamma /
                # beta are flattened to length K (ones/zeros if affine is off).
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                ns = tuple(int(s) for s in mod.normalized_shape)
                K = int(np.prod(ns)) if ns else 1
                total = int(np.prod(in_shape))
                if K == 0 or total % K != 0:
                    raise NotImplementedError(
                        f"LayerNorm at {node.name}: normalized_shape {ns} does "
                        f"not divide input {in_shape}")
                M = total // K
                g_key = f"{node.target}.weight"
                b_key = f"{node.target}.bias"
                if mod.elementwise_affine and mod.weight is not None:
                    weights[g_key] = mod.weight.detach().cpu().numpy(
                        ).astype(weight_dtype).reshape(-1)
                    weights[b_key] = mod.bias.detach().cpu().numpy(
                        ).astype(weight_dtype).reshape(-1)
                else:
                    weights[g_key] = np.ones(K, dtype=weight_dtype)
                    weights[b_key] = np.zeros(K, dtype=weight_dtype)
                ops.append({
                    "name": str(node.target),
                    "op": "layer_norm",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "gamma_key": g_key,
                    "beta_key": b_key,
                    "eps": float(mod.eps),
                    "shape": {"M": M, "K": K},
                })

            elif isinstance(mod, (torch.nn.GroupNorm, torch.nn.InstanceNorm2d)):
                # Both normalize over (channels-in-group × spatial) per sample;
                # InstanceNorm2d is the num_groups == num_channels case. gamma /
                # beta are per-channel (ones/zeros when affine is off).
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                N_ = in_shape[0]
                C = in_shape[1]
                HW = int(np.prod(in_shape[2:])) if len(in_shape) > 2 else 1
                if isinstance(mod, torch.nn.GroupNorm):
                    G = int(mod.num_groups)
                    affine = bool(mod.affine)
                    eps = float(mod.eps)
                else:  # InstanceNorm2d: one group per channel
                    G = C
                    affine = bool(mod.affine)
                    eps = float(mod.eps)
                if C % G != 0:
                    raise NotImplementedError(
                        f"group_norm at {node.name}: C={C} not divisible by "
                        f"G={G}")
                g_key = f"{node.target}.weight"
                b_key = f"{node.target}.bias"
                if affine and getattr(mod, "weight", None) is not None:
                    weights[g_key] = mod.weight.detach().cpu().numpy(
                        ).astype(weight_dtype).reshape(-1)
                    weights[b_key] = mod.bias.detach().cpu().numpy(
                        ).astype(weight_dtype).reshape(-1)
                else:
                    weights[g_key] = np.ones(C, dtype=weight_dtype)
                    weights[b_key] = np.zeros(C, dtype=weight_dtype)
                ops.append({
                    "name": str(node.target),
                    "op": "group_norm",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "gamma_key": g_key,
                    "beta_key": b_key,
                    "eps": eps,
                    "shape": {"N": N_, "C": C, "G": G, "HW": HW},
                })

            elif isinstance(mod, torch.nn.TripletMarginLoss):
                # 3 inputs (anchor, positive, negative), p=2, reduction=mean.
                a_name = node.args[0].name
                p_name = node.args[1].name
                n_name = node.args[2].name
                a_shape = [int(s) for s in tensors[a_name]["shape"]]
                B = a_shape[0]
                Feat = int(np.prod(a_shape[1:])) if len(a_shape) > 1 else 1
                ops.append({
                    "name": str(node.target), "op": "triplet_loss",
                    "inputs": [a_name, p_name, n_name],
                    "outputs": [out_name],
                    "margin": float(mod.margin),
                    "shape": {"B": B, "F": Feat},
                })

            elif isinstance(mod, (torch.nn.Dropout, torch.nn.Flatten)):
                # Eval-mode dropout is identity. Record as a view: the output
                # tensor aliases the input.
                ops.append({
                    "name": str(node.target),
                    "op": "view",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": int(np.prod(tensors[in_name]["shape"]))},
                })

            elif isinstance(mod, torch.nn.BatchNorm2d):
                # Pre-fold the running statistics + affine into a single
                # per-channel (scale, bias) pair so the runtime kernel only
                # needs to do one multiply-add per element.
                gamma = mod.weight.detach().cpu().numpy().astype(np.float32) \
                    if mod.weight is not None \
                    else np.ones((mod.num_features,), dtype=np.float32)
                beta = mod.bias.detach().cpu().numpy().astype(np.float32) \
                    if mod.bias is not None \
                    else np.zeros((mod.num_features,), dtype=np.float32)
                mean = mod.running_mean.detach().cpu().numpy().astype(np.float32)
                var = mod.running_var.detach().cpu().numpy().astype(np.float32)
                eps = float(mod.eps)
                scale = gamma / np.sqrt(var + eps)
                bias_fused = beta - mean * scale
                s_key = f"{node.target}.scale"
                b_key = f"{node.target}.bias_fused"
                # Fold in fp32 for accuracy, cast to weight_dtype at save.
                weights[s_key] = scale.astype(weight_dtype)
                weights[b_key] = bias_fused.astype(weight_dtype)
                in_shape = tensors[in_name]["shape"]
                N_, C, H, W = (int(s) for s in in_shape)
                ops.append({
                    "name": str(node.target),
                    "op": "batchnorm2d",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "weight": s_key,
                    "bias": b_key,
                    "shape": {"N": N_, "C": C, "H": H, "W": W},
                })

            elif isinstance(mod, torch.nn.Sigmoid):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "sigmoid",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                })

            elif isinstance(mod, torch.nn.ReLU6):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target),
                    "op": "relu6",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                })

            elif isinstance(mod, torch.nn.AdaptiveAvgPool2d):
                in_shape = tensors[in_name]["shape"]
                N_, C, IH, IW = (int(s) for s in in_shape)
                out_shape = tensors[out_name]["shape"]
                # Only output_size=(1,1) is wired up — that's what classifier
                # heads use. Detect by checking the output spatial dims.
                out_h = int(out_shape[2]) if len(out_shape) >= 4 else 1
                out_w = int(out_shape[3]) if len(out_shape) >= 4 else 1
                if out_h != 1 or out_w != 1:
                    raise NotImplementedError(
                        f"AdaptiveAvgPool2d only supports output_size=(1,1) "
                        f"for now; got {(out_h, out_w)} at {node.name}"
                    )
                ops.append({
                    "name": str(node.target),
                    "op": "adaptive_avg_pool2d",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"N": N_, "C": C, "IH": IH, "IW": IW},
                })

            # KernelBench Phase 2 activation modules. All pointwise — same
            # IR shape as the existing ReLU / Sigmoid / ELU module branches.
            elif isinstance(mod, torch.nn.LeakyReLU):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target), "op": "leaky_relu",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                    "negative_slope": float(mod.negative_slope),
                })
            elif isinstance(mod, torch.nn.Tanh):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target), "op": "tanh",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif isinstance(mod, torch.nn.GELU):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target), "op": "gelu",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif isinstance(mod, torch.nn.SELU):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target), "op": "selu",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif isinstance(mod, torch.nn.Hardsigmoid):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target), "op": "hardsigmoid",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif isinstance(mod, torch.nn.Softplus):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target), "op": "softplus",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif isinstance(mod, torch.nn.Softsign):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target), "op": "softsign",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif isinstance(mod, torch.nn.Hardtanh):
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target), "op": "hardtanh",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                    "min_val": float(mod.min_val),
                    "max_val": float(mod.max_val),
                })

            elif isinstance(mod, torch.nn.SiLU):
                # SiLU = x * sigmoid(x). Pointwise; same IR shape as ReLU.
                # YOLOv8's Conv block ends with this.
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": str(node.target), "op": "silu",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })

            elif isinstance(mod, torch.nn.Upsample):
                # Only nearest-neighbor with integer scale_factor is wired
                # up — that's what YOLOv8's neck uses (×2 nearest). Bilinear
                # / arbitrary scales would need a different kernel.
                if mod.mode != "nearest":
                    raise NotImplementedError(
                        f"Upsample mode={mod.mode!r} at {node.name}: only "
                        f"'nearest' is supported."
                    )
                sf = mod.scale_factor
                if sf is None or float(sf) != int(sf):
                    raise NotImplementedError(
                        f"Upsample scale_factor={sf} at {node.name}: only "
                        f"integer scales are supported."
                    )
                sf = int(sf)
                in_shape = tensors[in_name]["shape"]
                N_, C, IH, IW = (int(s) for s in in_shape)
                ops.append({
                    "name": str(node.target), "op": "upsample_nearest",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"N": N_, "C": C, "IH": IH, "IW": IW,
                              "scale": sf},
                })

            elif isinstance(mod, torch.nn.LSTM):
                # fp32 mirror of the int8 lstm_s8 decomposition: one `lstm` op
                # per layer, chained via its output tensor, with persistent
                # float h/c state (seq-len-1 unroll; state persists between
                # run_model calls, BSS-zeroed => correct step-0 init).
                if mod.bidirectional:
                    raise NotImplementedError("fp32 LSTM: bidirectional unsupported")
                if (len(node.args) > 1 or node.kwargs or
                        int(np.prod(tensors[in_name]["shape"][:-1])) > 1):
                    # This branch is the streaming (seq-len-1, batch-1,
                    # persistent-state) cell; whole sequences / explicit
                    # (h0, c0) go to generic_lowering's lstm_seq.
                    raise NotImplementedError(f"sequence LSTM at {node.name}")
                L = int(mod.num_layers)
                H = int(mod.hidden_size)
                in_size0 = int(tensors[in_name]["shape"][-1])
                gi0 = _find_getitem_consumer(node, 0)
                gi1 = _find_getitem_consumer(node, 1)
                final_name = gi0.name if gi0 is not None else node.name
                if gi0 is not None:
                    _skip_nodes.add(gi0)
                if gi1 is not None:
                    _skip_nodes.add(gi1)
                prefix = node.name
                x_name = in_name
                for lyr in range(L):
                    wih = getattr(mod, f"weight_ih_l{lyr}").detach()
                    whh = getattr(mod, f"weight_hh_l{lyr}").detach()
                    bias = torch.zeros(4 * H)
                    bih = getattr(mod, f"bias_ih_l{lyr}", None)
                    bhh = getattr(mod, f"bias_hh_l{lyr}", None)
                    if bih is not None:
                        bias = bias + bih.detach()
                    if bhh is not None:
                        bias = bias + bhh.detach()
                    in_l = in_size0 if lyr == 0 else H
                    wih_key = f"{prefix}_wih_l{lyr}"
                    whh_key = f"{prefix}_whh_l{lyr}"
                    bias_key = f"{prefix}_bias_l{lyr}"
                    weights[wih_key] = wih.cpu().numpy().reshape(
                        4 * H, in_l).astype(weight_dtype)
                    weights[whh_key] = whh.cpu().numpy().reshape(
                        4 * H, H).astype(weight_dtype)
                    weights[bias_key] = bias.cpu().numpy().astype(weight_dtype)
                    h_name = f"{prefix}_h_l{lyr}"
                    c_name = f"{prefix}_c_l{lyr}"
                    out_nm = final_name if lyr == L - 1 else f"{prefix}_out_l{lyr}"
                    dt = "f16" if weight_dtype == np.float16 else "f32"
                    for nm in (h_name, c_name, out_nm):
                        tensors[nm] = {"shape": [1, H], "dtype": dt, "quant": None}
                    ops.append({
                        "name": f"{node.target}_l{lyr}",
                        "op": "lstm",   # _f16 suffix added by the rename pass below
                        "inputs": [x_name],
                        "outputs": [out_nm],
                        "state": {"h": h_name, "c": c_name},
                        "weight_ih": wih_key,
                        "weight_hh": whh_key,
                        "bias": bias_key,
                        "shape": {"in_size": in_l, "H": H},
                    })
                    x_name = out_nm

        elif node.op == "call_function":
            out_name = node.name
            target = node.target
            tname = getattr(target, "__name__", str(target))
            # `_tensor_meta` only works for tensor outputs. torch.max /
            # torch.min with dim return NamedTuples (TensorMetadata is a
            # list, no `.shape`). The branches that handle them populate
            # tensors[out_name] manually; for everything else, run the
            # auto-call up front.
            _named_tuple_targets = (torch.max, torch.min)
            _is_named_tuple_output = (
                target in _named_tuple_targets
                and (len(node.args) > 1 or "dim" in (node.kwargs or {}))
            )
            if not _is_named_tuple_output:
                tensors[out_name] = _tensor_meta(node)
            if tname == "relu" or target is torch.relu or target is torch.nn.functional.relu:
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name,
                    "op": "relu",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif tname == "flatten" or target is torch.flatten:
                # Reshape that doesn't move bytes — emitted as a view in C.
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name,
                    "op": "view",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif tname == "add" or target is torch.add or target is __import__("operator").add:
                # 2-input elementwise add (residual connection).
                a_name = node.args[0].name
                b_name = node.args[1].name
                a_shape = tensors[a_name]["shape"]
                b_shape = tensors[b_name]["shape"]
                if a_shape != b_shape:
                    raise NotImplementedError(
                        f"add at {node.name}: broadcasting not supported "
                        f"(a={a_shape} b={b_shape})"
                    )
                n = int(np.prod(a_shape))
                ops.append({
                    "name": node.name,
                    "op": "add",
                    "inputs": [a_name, b_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif tname == "adaptive_avg_pool2d" or \
                    target is torch.nn.functional.adaptive_avg_pool2d:
                # Functional global avg pool. Only output_size=(1,1) is wired.
                in_name = node.args[0].name
                in_shape = tensors[in_name]["shape"]
                N_, C, IH, IW = (int(s) for s in in_shape)
                out_shape = tensors[out_name]["shape"]
                out_h = int(out_shape[2]) if len(out_shape) >= 4 else 1
                out_w = int(out_shape[3]) if len(out_shape) >= 4 else 1
                if out_h != 1 or out_w != 1:
                    raise NotImplementedError(
                        f"adaptive_avg_pool2d only supports output_size=(1,1) "
                        f"for now; got {(out_h, out_w)} at {node.name}"
                    )
                ops.append({
                    "name": node.name,
                    "op": "adaptive_avg_pool2d",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"N": N_, "C": C, "IH": IH, "IW": IW},
                })
            elif tname == "relu6" or \
                    target is torch.nn.functional.relu6:
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name,
                    "op": "relu6",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif tname == "sigmoid" or target is torch.sigmoid \
                    or target is torch.nn.functional.sigmoid:
                # KernelBench 21_Sigmoid uses torch.sigmoid (functional);
                # mirror nn.Sigmoid module-side handling.
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name,
                    "op": "sigmoid",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif tname == "softmax" or target is torch.softmax \
                    or target is torch.nn.functional.softmax:
                # KernelBench 23_Softmax: torch.softmax(x, dim=...). The
                # reference kernel normalizes over contiguous rows, so only a
                # last-axis softmax is supported (M = leading dims, K = last).
                in_name = node.args[0].name
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                ndim = len(in_shape)
                dim = node.kwargs.get("dim") if node.kwargs else None
                if dim is None and len(node.args) > 1:
                    dim = node.args[1]
                if dim is None:
                    raise NotImplementedError(
                        f"softmax at {node.name}: implicit dim not supported")
                dim = int(dim)
                if dim < 0:
                    dim += ndim
                if dim != ndim - 1:
                    raise NotImplementedError(
                        f"softmax at {node.name}: only last-axis softmax "
                        f"supported (got dim={dim} of {ndim}D)")
                K = in_shape[-1]
                M = int(np.prod(in_shape[:-1])) if ndim > 1 else 1
                ops.append({
                    "name": node.name,
                    "op": "softmax",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"M": M, "K": K},
                })
            elif tname == "log_softmax" or target is torch.log_softmax \
                    or target is torch.nn.functional.log_softmax:
                # KernelBench 24_LogSoftmax. Last-axis only, as with softmax.
                in_name = node.args[0].name
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                ndim = len(in_shape)
                dim = node.kwargs.get("dim") if node.kwargs else None
                if dim is None and len(node.args) > 1:
                    dim = node.args[1]
                if dim is None:
                    raise NotImplementedError(
                        f"log_softmax at {node.name}: implicit dim not supported")
                dim = int(dim)
                if dim < 0:
                    dim += ndim
                if dim != ndim - 1:
                    raise NotImplementedError(
                        f"log_softmax at {node.name}: only last-axis supported "
                        f"(got dim={dim} of {ndim}D)")
                K = in_shape[-1]
                M = int(np.prod(in_shape[:-1])) if ndim > 1 else 1
                ops.append({
                    "name": node.name,
                    "op": "log_softmax",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"M": M, "K": K},
                })
            elif tname == "log" or target is torch.log:
                # Elementwise natural log (used before F.kl_div, KernelBench 98).
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "log",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif tname == "smooth_l1_loss" \
                    or target is torch.nn.functional.smooth_l1_loss:
                # Huber / smooth-L1 loss (KernelBench 96). beta defaults to 1.0.
                a_name = node.args[0].name
                b_name = node.args[1].name
                n = int(np.prod(tensors[a_name]["shape"]))
                beta = float((node.kwargs or {}).get("beta", 1.0))
                ops.append({
                    "name": node.name, "op": "huber_loss",
                    "inputs": [a_name, b_name], "outputs": [out_name],
                    "beta": beta, "shape": {"n": n},
                })
            elif tname == "cross_entropy" \
                    or target is torch.nn.functional.cross_entropy:
                # Mean cross-entropy (KernelBench 95). logits [N, C], targets [N]
                # class indices (carried as floats in the flat io buffer).
                a_name = node.args[0].name
                b_name = node.args[1].name
                a_shape = [int(s) for s in tensors[a_name]["shape"]]
                if len(a_shape) != 2:
                    raise NotImplementedError(
                        f"cross_entropy at {node.name}: only [N, C] logits "
                        f"supported (got {a_shape})")
                ops.append({
                    "name": node.name, "op": "cross_entropy_loss",
                    "inputs": [a_name, b_name], "outputs": [out_name],
                    "shape": {"N": a_shape[0], "C": a_shape[1]},
                })
            elif tname == "scaled_dot_product_attention" \
                    or target is torch.nn.functional.scaled_dot_product_attention:
                # SDPA (KernelBench 97). Q/K/V are [B, H, S, D]; flatten B*H.
                # The sdpa kind is the plain softmax(q k^T / sqrt(D)) v: a mask, causal flag, explicit scale or dropout
                # would be dropped silently (wrong outputs, no error), so they are refused here as the int8 path does.
                _kw = node.kwargs or {}
                if (len(node.args) > 3 or _kw.get("attn_mask") is not None or _kw.get("is_causal")
                        or _kw.get("scale") is not None or float(_kw.get("dropout_p", 0.0) or 0.0) != 0.0):
                    raise NotImplementedError(
                        f"sdpa at {node.name}: attn_mask / is_causal / scale / dropout are not supported by the sdpa "
                        f"kind (only the plain form); write the attention out (q @ k^T, + mask, softmax, @ v)")
                q_name = node.args[0].name
                k_name = node.args[1].name
                v_name = node.args[2].name
                q_shape = [int(s) for s in tensors[q_name]["shape"]]
                if len(q_shape) != 4:
                    raise NotImplementedError(
                        f"sdpa at {node.name}: only [B,H,S,D] supported "
                        f"(got {q_shape})")
                B, H, S, D = q_shape
                sdpa_sh = {"BH": B * H, "S": S, "D": D}
                Skv = int(tensors[k_name]["shape"][-2])
                if Skv != S:        # vq-ports: unequal query / key-value lengths (SegFormer's spatial reduction)
                    sdpa_sh["Skv"] = Skv
                ops.append({
                    "name": node.name, "op": "sdpa",
                    "inputs": [q_name, k_name, v_name], "outputs": [out_name],
                    "shape": sdpa_sh,
                })
            elif tname == "kl_div" or target is torch.nn.functional.kl_div:
                # KL divergence, reduction='batchmean' (KernelBench 98). First
                # arg is already log(pred).
                a_name = node.args[0].name
                b_name = node.args[1].name
                a_shape = [int(s) for s in tensors[a_name]["shape"]]
                red = (node.kwargs or {}).get("reduction", "mean")
                if red != "batchmean":
                    raise NotImplementedError(
                        f"kl_div at {node.name}: only reduction='batchmean' "
                        f"supported (got {red!r})")
                N = a_shape[0]
                C = int(np.prod(a_shape[1:])) if len(a_shape) > 1 else 1
                ops.append({
                    "name": node.name, "op": "kldiv_loss",
                    "inputs": [a_name, b_name], "outputs": [out_name],
                    "shape": {"N": N, "C": C},
                })
            elif tname == "elu" or target is torch.nn.functional.elu:
                # KernelBench 31_ELU may use functional too. nn.ELU's
                # alpha defaults to 1.0; functional takes alpha kwarg.
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                alpha = float(node.kwargs.get("alpha", 1.0)) if node.kwargs else 1.0
                if alpha != 1.0:
                    raise NotImplementedError(
                        f"elu at {node.name}: alpha={alpha} != 1.0 not yet wired"
                    )
                ops.append({
                    "name": node.name,
                    "op": "elu",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                })
            # KernelBench Phase 2 activations — single-call-function shapes.
            # Multi-op activations (Swish, Softsign, MinGPTNewGelu) are
            # handled by a post-trace recognizer below since their forward
            # is composed of multiple primitive ops in the FX graph.
            elif (tname == "leaky_relu"
                    or target is torch.nn.functional.leaky_relu):
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                # functional surface uses kwarg "negative_slope" (default 0.01).
                neg_slope = 0.01
                if node.kwargs and "negative_slope" in node.kwargs:
                    neg_slope = float(node.kwargs["negative_slope"])
                elif len(node.args) > 1 and isinstance(node.args[1], (int, float)):
                    neg_slope = float(node.args[1])
                ops.append({
                    "name": node.name,
                    "op": "leaky_relu",
                    "inputs": [in_name],
                    "outputs": [out_name],
                    "shape": {"n": n},
                    "negative_slope": neg_slope,
                })
            elif tname == "tanh" or target is torch.tanh \
                    or target is torch.nn.functional.tanh:
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "tanh",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif tname == "gelu" or target is torch.nn.functional.gelu:
                # PyTorch's `approximate` kwarg picks between exact (erf)
                # and the BERT / MinGPT tanh approximation. We route to
                # different kernels for the two — they agree to ~5e-4
                # but the choice matters for tight-tolerance verify.
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                approx = "none"
                if node.kwargs and "approximate" in node.kwargs:
                    approx = str(node.kwargs["approximate"])
                op_kind = "gelu_exact" if approx == "tanh" else "gelu"
                ops.append({
                    "name": node.name, "op": op_kind,
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif tname == "selu" or target is torch.selu \
                    or target is torch.nn.functional.selu:
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "selu",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif tname == "hardsigmoid" \
                    or target is torch.nn.functional.hardsigmoid:
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "hardsigmoid",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif tname == "softplus" \
                    or target is torch.nn.functional.softplus:
                # PyTorch defaults: beta=1, threshold=20. The reference
                # kernel uses the standard softplus formula and ignores
                # both — matches torch's output to <1e-5 on common
                # inputs since the threshold path only kicks in for
                # extremely large x.
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "softplus",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            # KernelBench Phase 2 reductions over a single dim. The
            # 3D logical shape (outer, reduce, inner) is computed from
            # the input shape and the `dim` argument.
            elif tname in ("cumsum", "cumprod") or target in (torch.cumsum,
                                                              torch.cumprod):
                # Cumulative scan along a dim → {outer, axis, inner}.
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                d = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0)
                d = int(d)
                if d < 0:
                    d += len(in_shape)
                outer = int(np.prod(in_shape[:d])) if d > 0 else 1
                axis = int(in_shape[d])
                inner = int(np.prod(in_shape[d+1:])) if d + 1 < len(in_shape) else 1
                op_name = "cumsum" if (tname == "cumsum" or target is torch.cumsum) \
                    else "cumprod"
                ops.append({
                    "name": node.name, "op": op_name,
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"outer": outer, "axis": axis, "inner": inner},
                })
            elif ((tname == "mul" or target in (torch.mul, _operator.mul))
                  and isinstance(node.args[0], torch.fx.Node)
                  and isinstance(node.args[1], torch.fx.Node)):
                # Elementwise multiply of two tensors (KernelBench 93 x*mask,
                # 100 pred*targets). Scalar mul (one non-Node arg) is handled
                # below. Requires equal shapes (no broadcast).
                a_name = node.args[0].name
                b_name = node.args[1].name
                a_shape = tensors[a_name]["shape"]
                b_shape = tensors[b_name]["shape"]
                if list(a_shape) != list(b_shape):
                    raise NotImplementedError(
                        f"mul at {node.name}: broadcasting not supported "
                        f"(a={a_shape} b={b_shape})")
                n = int(np.prod(a_shape))
                ops.append({
                    "name": node.name, "op": "mul",
                    "inputs": [a_name, b_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif (tname == "mul" or target in (torch.mul, _operator.mul)):
                # Tensor * scalar constant (KernelBench 5, A * s). Exactly one
                # arg is a Node (the tensor), the other a bound Python scalar.
                a, b = node.args[0], node.args[1]
                if isinstance(a, torch.fx.Node) and not isinstance(b, torch.fx.Node):
                    t_node, s = a, b
                elif isinstance(b, torch.fx.Node) and not isinstance(a, torch.fx.Node):
                    t_node, s = b, a
                else:
                    raise NotImplementedError(
                        f"mul at {node.name}: unexpected args {node.args}")
                n = int(np.prod(tensors[t_node.name]["shape"]))
                ops.append({
                    "name": node.name, "op": "mul_scalar",
                    "inputs": [t_node.name], "outputs": [out_name],
                    "scalar": float(s), "shape": {"n": n},
                })
            elif tname == "sum" or target is torch.sum:
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                if "dim" not in node.kwargs and len(node.args) < 2:
                    # full reduction (x.sum()): not a single-axis op
                    raise NotImplementedError(f"{tname} at {node.name}: no dim")
                dim = int(node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0)) % len(in_shape)
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                ops.append({
                    "name": node.name, "op": "sum_dim",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            elif tname == "mean" or target is torch.mean:
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                if "dim" not in node.kwargs and len(node.args) < 2:
                    # full reduction (x.sum()): not a single-axis op
                    raise NotImplementedError(f"{tname} at {node.name}: no dim")
                dim = int(node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0)) % len(in_shape)
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                ops.append({
                    "name": node.name, "op": "mean_dim",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            elif tname == "prod" or target is torch.prod:
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                if "dim" not in node.kwargs and len(node.args) < 2:
                    # full reduction (x.sum()): not a single-axis op
                    raise NotImplementedError(f"{tname} at {node.name}: no dim")
                dim = int(node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0)) % len(in_shape)
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                ops.append({
                    "name": node.name, "op": "prod_dim",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            elif tname == "argmax" or target is torch.argmax:
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                if "dim" not in node.kwargs and len(node.args) < 2:
                    # full reduction (x.sum()): not a single-axis op
                    raise NotImplementedError(f"{tname} at {node.name}: no dim")
                dim = int(node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0)) % len(in_shape)
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                ops.append({
                    "name": node.name, "op": "argmax_dim",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            elif tname == "argmin" or target is torch.argmin:
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                if "dim" not in node.kwargs and len(node.args) < 2:
                    # full reduction (x.sum()): not a single-axis op
                    raise NotImplementedError(f"{tname} at {node.name}: no dim")
                dim = int(node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0)) % len(in_shape)
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                ops.append({
                    "name": node.name, "op": "argmin_dim",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            # torch.max / torch.min with dim return NamedTuples;
            # the bench then takes [0] for values. We emit a single
            # max_dim/min_dim op whose output is the getitem node's
            # name (skipping the intermediate NamedTuple buffer) so
            # the kernel writes directly into the model output buffer
            # when the result is the bench's final tensor. A side
            # effect is the getitem node has to be skipped when we
            # reach it — tracked via `_skip_nodes`.
            elif (tname == "max" or target is torch.max) \
                    and (len(node.args) > 1 or "dim" in (node.kwargs or {})):
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                if "dim" not in node.kwargs and len(node.args) < 2:
                    # full reduction (x.sum()): not a single-axis op
                    raise NotImplementedError(f"{tname} at {node.name}: no dim")
                dim = int(node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0)) % len(in_shape)
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                # Find the getitem(node, 0) consumer (must exist for the
                # values-only pattern; getitem(_, 1) is not supported).
                gi = _find_getitem_consumer(node, 0)
                if gi is None:
                    raise NotImplementedError(
                        f"torch.max with dim at {node.name}: expected a "
                        f"getitem(_, 0) consumer for the values; bare "
                        f"NamedTuple outputs aren't wired up.")
                values_name = gi.name
                _skip_nodes.add(gi)
                # Compute output shape: drop the reduced dim from input.
                out_shape = list(in_shape)
                if _keepdim_arg(node):
                    out_shape[dim] = 1
                else:
                    del out_shape[dim]
                tensors[values_name] = {"shape": out_shape, "dtype": "f32",
                                        "quant": None}
                ops.append({
                    "name": node.name, "op": "max_dim",
                    "inputs": [in_name], "outputs": [values_name],
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            elif (tname == "min" or target is torch.min) \
                    and (len(node.args) > 1 or "dim" in (node.kwargs or {})):
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                if "dim" not in node.kwargs and len(node.args) < 2:
                    # full reduction (x.sum()): not a single-axis op
                    raise NotImplementedError(f"{tname} at {node.name}: no dim")
                dim = int(node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0)) % len(in_shape)
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                gi = _find_getitem_consumer(node, 0)
                if gi is None:
                    raise NotImplementedError(
                        f"torch.min with dim at {node.name}: expected a "
                        f"getitem(_, 0) consumer for the values.")
                values_name = gi.name
                _skip_nodes.add(gi)
                out_shape = list(in_shape)
                if _keepdim_arg(node):
                    out_shape[dim] = 1
                else:
                    del out_shape[dim]
                tensors[values_name] = {"shape": out_shape, "dtype": "f32",
                                        "quant": None}
                ops.append({
                    "name": node.name, "op": "min_dim",
                    "inputs": [in_name], "outputs": [values_name],
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            # Compound-activation sentinels emitted by
            # _maybe_fuse_compound_activation. The fused-up subgraph
            # has been rewritten to a single call_function targeting
            # one of these tags; we just emit the matching IR op.
            elif target is _agents_compound_swish:
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "swish",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif target is _agents_compound_softsign:
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "softsign",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif target is _agents_compound_gelu_exact:
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "gelu_exact",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif target is _agents_compound_l1_norm:
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                # Bench convention: dim=1, keepdim=True. The placeholder
                # shape is preserved (broadcast division), and the
                # reduction collapses along axis 1.
                dim = 1
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                ops.append({
                    "name": node.name, "op": "l1_norm",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            elif target is _agents_compound_l2_norm:
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                dim = 1
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                ops.append({
                    "name": node.name, "op": "l2_norm",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            elif target is _agents_compound_frobenius_norm:
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                ops.append({
                    "name": node.name, "op": "frobenius_norm",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                })
            elif target is _agents_compound_rms_norm:
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                dim = 1  # RMSNorm reduces over the channel axis, keepdim=True
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                ops.append({
                    "name": node.name, "op": "rms_norm",
                    "inputs": [in_name], "outputs": [out_name],
                    "eps": float(node.meta.get("rms_eps", 1e-5)),
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            elif target is _agents_loss_mse or target is _agents_loss_hinge:
                a_name = node.args[0].name
                b_name = node.args[1].name
                n = int(node.meta.get("loss_n",
                                      int(np.prod(tensors[a_name]["shape"]))))
                if target is _agents_loss_mse:
                    ops.append({
                        "name": node.name, "op": "mse_loss",
                        "inputs": [a_name, b_name], "outputs": [out_name],
                        "shape": {"n": n},
                    })
                else:
                    # Hinge: targ may broadcast over pred (targ_len divides n).
                    targ_len = int(np.prod(tensors[b_name]["shape"]))
                    ops.append({
                        "name": node.name, "op": "hinge_loss",
                        "inputs": [a_name, b_name], "outputs": [out_name],
                        "shape": {"n": n, "targ_len": max(1, targ_len)},
                    })
            elif target is _agents_compound_mean_abs_norm:
                in_name = node.args[0].name
                in_shape = list(tensors[in_name]["shape"])
                dim = 1  # L1 norm divides by mean(|x|) over dim=1, keepdim=True
                outer = int(np.prod(in_shape[:dim])) if dim > 0 else 1
                reduce = int(in_shape[dim])
                inner = int(np.prod(in_shape[dim+1:])) if dim + 1 < len(in_shape) else 1
                ops.append({
                    "name": node.name, "op": "mean_abs_norm",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"outer": outer, "reduce": reduce, "inner": inner},
                })
            elif target is _agents_compound_excl_cumsum:
                in_name = node.args[0].name
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                if len(in_shape) != 2:
                    raise NotImplementedError(
                        f"exclusive_cumsum at {node.name}: only 2D supported "
                        f"(got {in_shape})")
                B, N = in_shape
                ops.append({
                    "name": node.name, "op": "exclusive_cumsum",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"Bout": B - 1, "N": N},
                })
            elif tname == "hardtanh" \
                    or target is torch.nn.functional.hardtanh:
                in_name = node.args[0].name
                n = int(np.prod(tensors[in_name]["shape"]))
                min_val = -1.0
                max_val = 1.0
                if node.kwargs:
                    min_val = float(node.kwargs.get("min_val", min_val))
                    max_val = float(node.kwargs.get("max_val", max_val))
                # Positional args: hardtanh(x, min_val, max_val).
                if len(node.args) > 1 and isinstance(node.args[1], (int, float)):
                    min_val = float(node.args[1])
                if len(node.args) > 2 and isinstance(node.args[2], (int, float)):
                    max_val = float(node.args[2])
                ops.append({
                    "name": node.name, "op": "hardtanh",
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"n": n},
                    "min_val": min_val, "max_val": max_val,
                })
            elif (target is torch.matmul or target is torch.mm or
                  tname in ("matmul", "mm")):
                arg_a_node, arg_b_node = node.args[0], node.args[1]
                # diag(A) @ B — A is 1D, diag makes it NxN, then row-scales B.
                # Emit a fused diag_matmul (out[i,j]=A[i]*B[i,j]) rather than
                # materializing the NxN diagonal matrix (KernelBench 12).
                if (isinstance(arg_a_node, torch.fx.Node)
                        and arg_a_node.op == "call_function"
                        and getattr(arg_a_node.target, "__name__", "") == "diag"):
                    a1_node = arg_a_node.args[0]
                    b_shape = list(tensors[arg_b_node.name]["shape"])
                    ops.append({
                        "name": node.name, "op": "diag_matmul",
                        "inputs": [a1_node.name, arg_b_node.name],
                        "outputs": [out_name],
                        "shape": {"N": int(b_shape[0]), "M": int(b_shape[1])},
                    })
                else:
                    trans_a = _is_transpose_node(arg_a_node)
                    trans_b = _is_transpose_node(arg_b_node)
                    a_node = arg_a_node.args[0] if trans_a else arg_a_node
                    b_node = arg_b_node.args[0] if trans_b else arg_b_node
                    a_shape = list(tensors[a_node.name]["shape"])
                    b_shape = list(tensors[b_node.name]["shape"])
                    if len(b_shape) != 2 or (trans_a and len(a_shape) != 2):
                        # Batched B ([..., K, N]) is a bmm with broadcasting —
                        # flattening only A's leading dims would be wrong.
                        raise NotImplementedError(
                            f"matmul at {node.name}: batched operands "
                            f"{a_shape} @ {b_shape}")
                    # N-D @ 2D: flatten A's leading dims into M (contiguous
                    # row-major, so the matmul kernel sees a plain [M,K]). This
                    # covers torch.matmul(A_3d/4d, B_2d) (KernelBench 10) and the
                    # einsum "...l,lk->...k" reduction. Transposed forms stay 2D.
                    if trans_a:
                        K, M = int(a_shape[0]), int(a_shape[1])
                    else:
                        M = int(np.prod(a_shape[:-1]))
                        K = int(a_shape[-1])
                    N = int(b_shape[0]) if trans_b else int(b_shape[-1])
                    if trans_a and trans_b:
                        op_kind = "matmul_tatb"
                    elif trans_a:
                        op_kind = "matmul_ta"
                    elif trans_b:
                        op_kind = "matmul_tb"
                    else:
                        op_kind = "matmul"
                    ops.append({
                        "name": node.name, "op": op_kind,
                        "inputs": [a_node.name, b_node.name],
                        "outputs": [out_name],
                        "shape": {"M": M, "K": K, "N": N},
                    })
            elif target is torch.bmm or tname == "bmm":
                a_name = node.args[0].name
                b_name = node.args[1].name
                a_shape = list(tensors[a_name]["shape"])
                b_shape = list(tensors[b_name]["shape"])
                if (len(a_shape) != 3 or len(b_shape) != 3
                        or a_shape[0] != b_shape[0]):
                    raise NotImplementedError(
                        f"bmm at {node.name}: {a_shape} @ {b_shape}")
                ops.append({
                    "name": node.name, "op": "bmm",
                    "inputs": [a_name, b_name],
                    "outputs": [out_name],
                    "shape": {
                        "batch": int(a_shape[0]),
                        "M": int(a_shape[1]),
                        "K": int(a_shape[2]),
                        "N": int(b_shape[2]),
                    },
                })
            elif tname in ("triu", "tril") or target in (torch.triu, torch.tril):
                # Upper/lower triangular mask of a 2D matrix (KernelBench 14/15,
                # typically triu(matmul(A,B))). diagonal from kwargs/args[1].
                in_name = node.args[0].name
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                if len(in_shape) != 2:
                    raise NotImplementedError(
                        f"{tname} at {node.name}: only 2D supported "
                        f"(got {in_shape})")
                diagonal = 0
                if node.kwargs and "diagonal" in node.kwargs:
                    diagonal = int(node.kwargs["diagonal"])
                elif len(node.args) > 1:
                    diagonal = int(node.args[1])
                op_name = "triu" if (tname == "triu" or target is torch.triu) \
                    else "tril"
                ops.append({
                    "name": node.name, "op": op_name,
                    "inputs": [in_name], "outputs": [out_name],
                    "shape": {"M": in_shape[0], "N": in_shape[1],
                              "diagonal": diagonal},
                })
            elif tname == "einsum" or target is torch.einsum:
                # Only the "<lead>l,lk-><lead>k" reduction (A's last dim
                # contracts with B's first; B is 2D) is wired — it's a plain
                # matmul with A's leading dims flattened into M (KernelBench 11).
                eq = node.args[0]
                operands = node.args[1:]
                if len(operands) == 1 and isinstance(operands[0], (tuple, list)):
                    operands = tuple(operands[0])
                eq_norm = eq.replace(" ", "")
                a_name = operands[0].name
                b_name = operands[1].name
                a_shape = [int(s) for s in tensors[a_name]["shape"]]
                b_shape = [int(s) for s in tensors[b_name]["shape"]]
                lhs, rhs = eq_norm.split("->")
                a_sub, b_sub = lhs.split(",")
                ok = (len(b_sub) == 2 and len(b_shape) == 2
                      and a_sub[-1] == b_sub[0]           # contract A_last · B_0
                      and rhs == a_sub[:-1] + b_sub[1])   # output = lead + B_1
                if not ok:
                    raise NotImplementedError(
                        f"einsum {eq!r} at {node.name}: only "
                        f"'...l,lk->...k' (matmul) is supported")
                M = int(np.prod(a_shape[:-1]))
                K = int(a_shape[-1])
                N = int(b_shape[1])
                ops.append({
                    "name": node.name, "op": "matmul",
                    "inputs": [a_name, b_name], "outputs": [out_name],
                    "shape": {"M": M, "K": K, "N": N},
                })
            elif target is torch.cat or tname == "cat":
                # torch.cat(tensors_list, dim). YOLOv8 uses dim=1 (channel
                # concat) exclusively — restrict to that for now since the
                # other dims need different memory layout in the kernel.
                tensors_arg = node.args[0]
                if not isinstance(tensors_arg, (list, tuple)):
                    raise NotImplementedError(
                        f"cat at {node.name}: first arg must be a list/tuple "
                        f"of tensors, got {type(tensors_arg).__name__}."
                    )
                dim = node.args[1] if len(node.args) > 1 else \
                    node.kwargs.get("dim", 0)
                dim = int(dim)
                if dim != 1:
                    raise NotImplementedError(
                        f"cat at {node.name}: dim={dim}, only dim=1 (channel "
                        f"concat) is supported."
                    )
                in_names = [t.name for t in tensors_arg]
                first_shape = list(tensors[in_names[0]]["shape"])
                # 4D NCHW channel-concat, or 2D [N,C] feature-concat (as
                # [N,C,1,1] for the cat_c1 kernel) — the vision|depth|state fuse.
                if len(first_shape) == 4:
                    N_, _, H_, W_ = (int(s) for s in first_shape)
                elif len(first_shape) == 2:
                    N_ = int(first_shape[0]); H_ = W_ = 1
                else:
                    raise NotImplementedError(
                        f"cat at {node.name}: only 2D [N,C] or 4D NCHW inputs "
                        f"supported (got {first_shape})."
                    )
                c_inputs = [int(tensors[n]["shape"][1]) for n in in_names]
                op_kind = f"cat{len(in_names)}_c1"
                if len(in_names) not in (2, 3, 4):
                    raise NotImplementedError(
                        f"cat at {node.name}: {len(in_names)} inputs; only "
                        f"2/3/4-input cat kernels are wired up."
                    )
                ops.append({
                    "name": node.name, "op": op_kind,
                    "inputs": in_names, "outputs": [out_name],
                    "shape": {"N": N_, "H": H_, "W": W_,
                              "C_inputs": c_inputs,
                              "C_total": sum(c_inputs)},
                })
            else:
                raise NotImplementedError(f"unsupported function {tname} at {node.name}")

        elif node.op == "call_method":
            # Currently only `chunk` is wired in. Tensor.chunk(2, 1) is the
            # split-channel pattern in YOLOv8's C2f block. The chunk node
            # itself doesn't produce a tensor; getitem(_, 0)/(_, 1) do —
            # find them and emit a chunk2_c1 op with both output names.
            target = node.target
            if target == "chunk":
                in_name = node.args[0].name
                n_chunks = int(node.args[1])
                dim = int(node.args[2]) if len(node.args) > 2 \
                    else int(node.kwargs.get("dim", 0))
                if n_chunks != 2 or dim != 1:
                    raise NotImplementedError(
                        f"chunk at {node.name}: only chunk(2, dim=1) is "
                        f"supported; got chunk({n_chunks}, dim={dim})."
                    )
                in_shape = list(tensors[in_name]["shape"])
                if len(in_shape) != 4:
                    raise NotImplementedError(
                        f"chunk at {node.name}: only 4D NCHW inputs supported."
                    )
                N_, C, H_, W_ = (int(s) for s in in_shape)
                if C % 2 != 0:
                    raise NotImplementedError(
                        f"chunk at {node.name}: input C={C} is odd; can't "
                        f"split evenly."
                    )
                c_each = C // 2
                # Find getitem(_, 0) and getitem(_, 1) consumers — both must
                # exist for the IR to be well-defined (we don't emit a
                # tensor for the chunk node itself, only for its halves).
                gi0 = None
                gi1 = None
                op_getitem = __import__("operator").getitem
                for user in node.users:
                    if (user.op == "call_function" and user.target is op_getitem
                            and len(user.args) >= 2 and isinstance(user.args[1], int)):
                        idx = user.args[1]
                        if idx == 0:
                            gi0 = user
                        elif idx == 1:
                            gi1 = user
                if gi0 is None or gi1 is None:
                    raise NotImplementedError(
                        f"chunk at {node.name}: expected both getitem(_, 0) "
                        f"and getitem(_, 1) consumers; got "
                        f"gi0={gi0} gi1={gi1}."
                    )
                # The two output tensors are named after the getitem nodes,
                # not the chunk node. Both halves have shape [N, C/2, H, W].
                tensors[gi0.name] = {"shape": [N_, c_each, H_, W_],
                                     "dtype": "f32", "quant": None}
                tensors[gi1.name] = {"shape": [N_, c_each, H_, W_],
                                     "dtype": "f32", "quant": None}
                _skip_nodes.add(gi0)
                _skip_nodes.add(gi1)
                ops.append({
                    "name": node.name, "op": "chunk2_c1",
                    "inputs": [in_name],
                    "outputs": [gi0.name, gi1.name],
                    "shape": {"N": N_, "C": C, "H": H_, "W": W_,
                              "c_each": c_each},
                })
            elif target == "flip":
                # Tensor.flip(dim) — reverse along one axis. dims may be an int
                # or a 1-elem tuple/list (KernelBench 91 uses a single dim).
                in_name = node.args[0].name
                in_shape = [int(s) for s in tensors[in_name]["shape"]]
                dims = node.args[1] if len(node.args) > 1 \
                    else node.kwargs.get("dims")
                if isinstance(dims, (tuple, list)):
                    if len(dims) != 1:
                        raise NotImplementedError(
                            f"flip at {node.name}: only single-axis supported")
                    d = int(dims[0])
                else:
                    d = int(dims)
                if d < 0:
                    d += len(in_shape)
                outer = int(np.prod(in_shape[:d])) if d > 0 else 1
                axis = int(in_shape[d])
                inner = int(np.prod(in_shape[d+1:])) if d + 1 < len(in_shape) else 1
                tensors[node.name] = _tensor_meta(node)
                ops.append({
                    "name": node.name, "op": "flip",
                    "inputs": [in_name], "outputs": [node.name],
                    "shape": {"outer": outer, "axis": axis, "inner": inner},
                })
            else:
                raise NotImplementedError(
                    f"unhandled call_method '{target}' at {node.name}"
                )

        elif node.op == "output":
            arg = node.args[0]
            if isinstance(arg, (tuple, list)):
                output_names = [a.name for a in arg]
            else:
                output_names = [arg.name]

        elif node.op == "get_attr":
            # Constants — not expected in MLP, fail loud if encountered.
            raise NotImplementedError(f"get_attr nodes not supported yet: {node.name}")

        else:
            raise NotImplementedError(f"unhandled fx op {node.op} at {node.name}")

    _LOWERING_NODE[0] = None
    if not input_names or not output_names:
        raise RuntimeError("graph missing input/output")
    # The fp32 pipeline carries integer / bool tensors (indices, masks) as
    # exact float values: io.npz packs every input as float32 and the kernels
    # read them through float pointers (also via views). The exception is
    # what argmax/argmin write: an int64_t buffer.
    ints = {t for o in ops if o["op"] in ("argmax_dim", "argmin_dim")
            for t in o["inputs"] + o["outputs"]}
    grew = True
    while grew:   # a view shares its base's buffer
        grew = False
        for o in ops:
            io_ = set(o["inputs"] + o["outputs"])
            if o["op"] == "view" and io_ & ints and not io_ <= ints:
                ints |= io_
                grew = True
    for tname_, tmeta in tensors.items():
        if tmeta.get("dtype") in ("i64", "i32", "b8") and tname_ not in ints:
            tmeta["dtype"] = "f32"
    _check_traced_shapes(gm, tensors)
    if native:
        S = _native_storage(ops, tensors, weights, input_names, output_names,
                            gm.meta.get("mb_native_dtypes", {}), ints)
        ops[:] = _native_views(ops, tensors, S, input_names)
    from modelblaster.pipeline.generic_lowering import materialize_output_views
    materialize_output_views(ops, tensors, input_names, output_names)
    # constants nothing reads (a value snapshotted before an in-place write
    # that DCE then dropped) would still be baked into weights
    used = {t for o in ops for t in o["inputs"] + o["outputs"]} | set(input_names) | set(output_names)
    refs = {v for o in ops for v in o.values() if isinstance(v, str)}
    for t in [t for t, m in tensors.items() if m.get("const") and t not in used]:
        key = tensors.pop(t)["const"]
        if key not in refs:
            weights.pop(key, None)

    # In fp16 mode, suffix every op name (and update tensor dtypes) so
    # downstream stages pick the half-precision kernel variants without
    # touching the otherwise-identical graph extraction logic. Done as
    # a post-pass to keep the per-module branches dtype-agnostic.
    weight_dtypes: dict = {}
    if native:
        from modelblaster.pipeline.kernel_abi import WEIGHT_ROLES
        ops[:], weight_dtypes = _native_ops(ops, tensors, S, set(WEIGHT_ROLES.values()), ints)
        for tname, tmeta in tensors.items():
            if tmeta.get("const") and weights[tmeta["const"]].dtype.kind == "f":
                weight_dtypes[tmeta["const"]] = tmeta["dtype"]
    if op_suffix:
        for op in ops:
            if op["op"] != "view":
                op["op"] = op["op"] + op_suffix
        for tname, tmeta in tensors.items():
            if tmeta.get("dtype") == "f32":
                tmeta["dtype"] = store_dtype

    _collapse_attention(ops)
    dispatches = _annotate_dispatches(ops)
    # Build the input IR field. For single-input models the legacy
    # `tensor` key is sufficient. For multi-input (matmul A+B, bmm)
    # we also add `packed_inputs` — a list of {name, offset, size}
    # entries describing how the inputs are concatenated into one flat
    # buffer. generate_skeleton uses this to emit `(input + offset)`.
    if len(input_names) == 1:
        ir_input: dict = {"tensor": input_names[0]}
    else:
        packed: list[dict] = []
        off = 0
        for nm in input_names:
            sz = int(np.prod(tensors[nm]["shape"]))
            packed.append({"name": nm, "offset": off, "size": sz})
            off += sz
        ir_input = {"tensor": input_names[0], "packed_inputs": packed}
    ir = {
        "name": name,
        "version": 1,
        "quant": quant,
        "input": ir_input,
        # `tensors` is the multi-output form; `tensor` retained for back-compat
        # readers but only populated for single-output models.
        "output": {
            "tensors": output_names,
            "tensor": output_names[0] if len(output_names) == 1 else None,
        },
        "tensors": tensors,
        "ops": ops,
        "dispatches": dispatches,
    }
    if _VALUE_SPECIALIZED[0]:
        # the IR is only valid for these input values (indptr / page tables baked as slice bounds and loop counts)
        ir["data_specialized"] = _VALUE_SPECIALIZED[0]
    if native:
        # weights.npz arrays of a mixed IR: bf16 ones are float32 holding
        # bf16-exact values, so the dtype is named here
        ir["weight_dtypes"] = {k: v for k, v in sorted(weight_dtypes.items()) if k in weights}

    # Run reference to capture golden I/O. fp16 mode runs `model.half()`
    # on `input.half()` so the golden reflects genuine half-precision
    # numerics — not an fp32 trace down-cast at the boundary.
    with torch.no_grad():
        if quant == "fp16":
            # The reference kernels use fp16 STORAGE but fp32 MATH (load
            # _Float16 -> float, accumulate in float, store _Float16). Compute
            # the golden the same way: round inputs to fp16, run the model in
            # fp32 on those rounded values, then store the output as fp16. This
            # matches the kernels' numerics (a genuine `model.half()` would
            # instead accumulate in fp16 — e.g. cross_entropy's 4096-class
            # logsumexp drifts ~0.1 — and also lacks CPU Half kernels for some
            # ops like avg_pool3d). ALL tensor inputs (including int class-index
            # targets and bool masks) are round-tripped through fp16 so the
            # golden sees exactly what the kernel reads from the fp16 io buffer
            # — e.g. cross_entropy indices > 2048 aren't representable in fp16,
            # so both golden and kernel must use the same fp16-rounded index.
            ref_inputs_exec = [t.to(torch.float16).to(t.dtype)
                               if torch.is_tensor(t) else t
                               for t in sample_inputs]
            torch_dtype = torch.float16
            out = model.float()(*ref_inputs_exec)
        elif quant == "bf16":
            # as fp16: the fp32 model on the bf16-rounded inputs (every tensor
            # input, ints included, round-trips through the bf16 io buffer;
            # bf16 holds integers exactly only up to 256), stored as bf16
            ref_inputs_exec = [t.to(torch.bfloat16).to(t.dtype)
                               if torch.is_tensor(t) else t
                               for t in sample_inputs]
            torch_dtype = torch.bfloat16
            torch.manual_seed(0)
            with _SortedTopk():
                out = model.float()(*ref_inputs_exec)
        else:
            ref_inputs_exec = list(sample_inputs)
            ref_model = model
            torch_dtype = torch.float32
            # same draws as the trace for tensors sampled inside forward
            torch.manual_seed(0)
            with _SortedTopk():
                out = ref_model(*ref_inputs_exec)

    # precision_policy (A2): the fp32 model output before the storage cast (fp16 storage overflows to inf for
    # e.g. Mamba2); None (default) = no-op
    if GOLDEN_SINK is not None:
        GOLDEN_SINK.append(np.concatenate([o.detach().cpu().float().numpy().reshape(-1) for o in out])
                           if isinstance(out, (tuple, list)) else out.detach().cpu().float().numpy().reshape(-1))

    # Multi-output models return a tuple; flatten in IR-output order so the
    # downstream comparator just needs to do an elementwise compare.
    if isinstance(out, (tuple, list)):
        flat = np.concatenate([
            o.detach().cpu().numpy().astype(weight_dtype).reshape(-1) for o in out
        ])
    else:
        flat = out.detach().cpu().numpy().astype(weight_dtype).reshape(-1)

    # For multi-input models, concatenate all inputs into one flat array
    # (packed layout, matching the offsets in ir["input"]["packed_inputs"]).
    flat_input = np.concatenate([
        t.detach().cpu().numpy().astype(weight_dtype).reshape(-1)
        for t in ref_inputs_exec
    ])
    if quant == "bf16":
        from modelblaster.pipeline.cuda_dtypes import round_bf16
        flat, flat_input = round_bf16(flat), round_bf16(flat_input)
        weights = {k: round_bf16(v) if v.dtype.kind == "f" else v for k, v in weights.items()}
    per_tensor = {}
    if native:
        # every graph input / output at its own dtype; the flat float32 arrays
        # hold the same values (integers exact below 2^24)
        from modelblaster.pipeline.cuda_dtypes import np_storage
        outs = list(out) if isinstance(out, (tuple, list)) else [out]
        for pre, names, vals in (("in.", input_names, ref_inputs_exec), ("out.", output_names, outs)):
            for nm, v in zip(names, vals):
                per_tensor[pre + nm] = np_storage(v.detach().cpu().numpy(), tensors[nm]["dtype"])
        flat_input = np.concatenate([per_tensor["in." + nm].astype(np.float32).reshape(-1)
                                     for nm in input_names])
        flat = np.concatenate([per_tensor["out." + nm].astype(np.float32).reshape(-1)
                               for nm in output_names])
        weights = {k: np_storage(v, weight_dtypes[k]) if k in weight_dtypes and v.dtype.kind == "f" else v
                   for k, v in weights.items()}

    ir_path = os.path.join(out_dir, "graph.json")
    weights_path = os.path.join(out_dir, "weights.npz")
    io_path = os.path.join(out_dir, "io.npz")

    with open(ir_path, "w") as f:
        json.dump(ir, f, indent=2)
    np.savez(weights_path, **weights)
    np.savez(
        io_path,
        input=flat_input,
        output=flat,
        **per_tensor,
    )

    print(f"wrote {ir_path}")
    print(f"wrote {weights_path}  ({len(weights)} tensors)")
    print(f"wrote {io_path}")
    return ir


import contextlib


@contextlib.contextmanager
def _cpu_fp32_tensor_creation(keep_dtype: bool = False):
    """Patch torch tensor-creation ops so benches that hard-code
    device='cuda' and/or dtype=float16 in get_inputs (e.g. 97 SDPA) still
    materialize on CPU in fp32. Restores the originals on exit.
    ``keep_dtype`` (--quant native): only the device is patched."""
    names = ["rand", "randn", "zeros", "ones", "empty", "full", "randint",
             "arange", "tensor", "eye", "linspace"]
    saved = {n: getattr(torch, n) for n in names if hasattr(torch, n)}

    def _wrap(fn):
        def inner(*args, **kwargs):
            if kwargs.get("device") is not None:
                kwargs["device"] = "cpu"
            if not keep_dtype and kwargs.get("dtype") in (torch.float16, torch.bfloat16):
                kwargs["dtype"] = torch.float32
            return fn(*args, **kwargs)
        return inner

    try:
        for n, fn in saved.items():
            setattr(torch, n, _wrap(fn))
        yield
    finally:
        for n, fn in saved.items():
            setattr(torch, n, fn)


# --- utilization-aware sizing -------------------------------------------------
# The legacy `max_elements` policy halves whatever module attr is largest until
# a tiny total element count is met — which collapses conv/matmul channel counts
# to ~16 and leaves XNNPACK/RVV overhead-bound (41 inst/MAC measured). Instead we
# cap the *baked io footprint* (input+golden bytes) and shrink dims by category:
# structural attrs define the op (never touched); batch just replicates work
# (shrunk first); spatial next; channel/feature dims drive vector/GEMM
# utilization so they're protected (shrunk last, with a floor). Categorization is
# by the attr-name vocabulary the level1 benches actually use.
_KB_STRUCT = {"kernel_size", "stride", "padding", "dilation", "groups",
              "num_classes", "num_heads", "num_groups", "stride_w", "stride_h",
              "padding_w", "padding_h", "reduce_dim"}
_KB_BATCH = {"batch_size", "sequence_length"}
_KB_SPATIAL = {"width", "height", "length", "depth", "width_in", "height_in",
               "spatial"}
_KB_CHANNEL = {"in_channels", "out_channels", "channels", "features", "dim",
               "hidden_size", "embed_dim", "k", "m", "l", "n"}
_KB_FLOOR = {"batch": 1, "spatial": 16, "channel": 32}


def _kb_attr_group(name: str) -> "str | None":
    if name in _KB_STRUCT:
        return None            # structural — never shrink
    if name in _KB_BATCH:
        return "batch"
    if name in _KB_SPATIAL:
        return "spatial"
    if name in _KB_CHANNEL:
        return "channel"
    return "spatial"           # unknown dim → treat like spatial (before channels)


def _kb_footprint_bytes(mod) -> int:
    """Baked io footprint (input + golden output) in fp32 bytes at the module's
    current dims. Runs a forward to size the output."""
    ia = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
    m = mod.Model(*ia)
    m.eval()
    ins = mod.get_inputs()
    with torch.no_grad():
        o = m(*ins)
    outs = o if isinstance(o, (list, tuple)) else [o]
    inb = sum(int(np.prod(t.shape)) for t in ins if torch.is_tensor(t))
    outb = sum(int(np.prod(x.shape)) for x in outs if torch.is_tensor(x))
    return (inb + outb) * 4


def _kb_flops(mod) -> int:
    """Total forward FLOPs at the module's current dims, via torch's
    FlopCounterMode (counts matmul/conv/bmm/etc.). Model-agnostic — measures the
    real op cost, so it captures the K-contraction of a matmul or the spatial**3
    of a 3D conv that `_kb_footprint_bytes` (io only) misses. Raises if
    uncountable."""
    from torch.utils.flop_counter import FlopCounterMode
    ia = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
    m = mod.Model(*ia)
    m.eval()
    ins = mod.get_inputs()
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        m(*ins)
    return int(fc.get_total_flops())


def _shrink_for_flops(mod, target_flops: int,
                      target_bytes: "int | None" = None) -> None:
    """Shrink module dims until measured forward FLOPs <= `target_flops` (and io
    bytes <= `target_bytes` if given), preferring batch -> spatial -> channel and
    honoring per-group floors so the shrunk problem still exercises the GEMM/vector
    units (channel/K floor keeps a full vector register busy). Unlike
    `_shrink_for_utilization` (io-byte cap only), this bounds the *compute*, so a
    large-K matmul or a 3D conv shrinks to a size that actually runs on-target
    instead of pinning a tiny-io / huge-FLOP shape. Falls back to a byte cap if
    FLOPs can't be counted; reverts any shrink that makes the forward invalid."""
    order = ["batch", "spatial", "channel"]
    frozen: set = set()   # dims whose halving broke the forward
    for _ in range(400):
        try:
            fl = _kb_flops(mod)
            fp = _kb_footprint_bytes(mod)
        except Exception:
            if target_bytes:
                _shrink_for_utilization(mod, target_bytes)
            return
        if fl <= target_flops and (target_bytes is None or fp <= target_bytes):
            return
        ints = {k: v for k, v in vars(mod).items()
                if isinstance(v, int) and v > 1 and not k.startswith("_")
                and k not in frozen}
        cand = None
        for grp in order:
            pool = {k: v for k, v in ints.items()
                    if _kb_attr_group(k) == grp and v > _KB_FLOOR[grp]}
            if pool:
                cand = max(pool, key=pool.get)
                break
        if cand is None:
            return             # everything at its floor; can't reduce further
        grp = _kb_attr_group(cand)
        oldv = vars(mod)[cand]
        setattr(mod, cand, max(_KB_FLOOR[grp], oldv // 2))
        try:
            _kb_footprint_bytes(mod)   # validate the new dims forward-pass
        except Exception:
            # e.g. num_channels tied to embed_dim: keep it, try the next dim
            setattr(mod, cand, oldv)
            frozen.add(cand)


def _shrink_for_utilization(mod, target_bytes: int) -> None:
    """Shrink module dims to fit `target_bytes` of baked io, preferring
    batch → spatial and protecting channel/feature dims (so the shrunk problem
    still exercises the vector/GEMM units). Reverts any shrink that makes the
    forward invalid."""
    order = ["batch", "spatial", "channel"]
    frozen: set = set()   # dims whose halving broke the forward
    for _ in range(200):
        try:
            fp = _kb_footprint_bytes(mod)
        except Exception:
            return             # can't instantiate at current dims; leave as-is
        if fp <= target_bytes:
            return
        ints = {k: v for k, v in vars(mod).items()
                if isinstance(v, int) and v > 1 and not k.startswith("_")
                and k not in frozen}
        cand = None
        for grp in order:
            pool = {k: v for k, v in ints.items()
                    if _kb_attr_group(k) == grp and v > _KB_FLOOR[grp]}
            if pool:
                cand = max(pool, key=pool.get)
                break
        if cand is None:
            return             # nothing shrinkable without violating a floor
        grp = _kb_attr_group(cand)
        oldv = vars(mod)[cand]
        setattr(mod, cand, max(_KB_FLOOR[grp], oldv // 2))
        try:
            _kb_footprint_bytes(mod)   # validate the new dims forward-pass
        except Exception:
            # e.g. num_channels tied to embed_dim: keep it, try the next dim
            setattr(mod, cand, oldv)
            frozen.add(cand)


def _kb_param_bytes(mod) -> int:
    """fp32 bytes of the Model's parameters + buffers at the current dims."""
    ia = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
    m = mod.Model(*ia)
    return 4 * sum(t.numel() for t in list(m.parameters()) + list(m.buffers()))


def _shrink_for_weights(mod, target_bytes: int) -> None:
    """Halve the largest non-structural dim — including list-valued globals
    such as `layer_sizes = [16384, 16384]`, which the io-based policies never
    touch — until parameters fit `target_bytes` (level3 MLPs / VanillaRNN ship
    2-8 GB of weights). Reverts a shrink that breaks the forward."""
    def is_int(x):
        return isinstance(x, int) and not isinstance(x, bool)
    for _ in range(200):
        try:
            if _kb_param_bytes(mod) <= target_bytes:
                return
        except Exception:
            return
        cands = {}
        for k, v in vars(mod).items():
            if k.startswith("_") or _kb_attr_group(k) is None:
                continue
            if is_int(v) and v > 1:
                cands[k] = v
            elif isinstance(v, list) and v and all(is_int(x) for x in v) and max(v) > 1:
                cands[k] = max(v)
        if not cands:
            return
        k = max(cands, key=cands.get)
        old = vars(mod)[k]
        new = [max(1, x // 2) for x in old] if isinstance(old, list) else max(1, old // 2)
        setattr(mod, k, new)
        try:
            _kb_footprint_bytes(mod)
        except Exception:
            setattr(mod, k, old)
            return


def _load_kernelbench(bench_path: str,
                      max_elements: "int | None" = None,
                      target_bytes: "int | None" = None,
                      target_flops: "int | None" = None,
                      target_weight_bytes: "int | None" = None,
                      native: bool = False,
                      ) -> "tuple[torch.nn.Module, torch.Tensor, str]":
    """Load a KernelBench level1 file (single-input variant only).

    Schema (every level1 file conforms): a `class Model(nn.Module)` with
    `__init__(*init_args)` + `forward(x)`, module-level shape constants, and
    `get_inputs()` / `get_init_inputs()`.

    Returns (model, sample_input, name); `sample_input` is a bare tensor for
    single-input forwards or a list of tensors for multi-input ones (matmul
    A,B; bmm). name is a C-friendly `kb_<basename>`.

    `max_elements` caps the *total* input element count across all forward
    inputs — KernelBench level1 defaults are sized for GPU memory (batch=16,
    256x256 spatial) and overflow Zephyr's 256 MB RAM region when baked into
    rodata. When set, we shrink integer module-level shape attrs by halving the
    largest until the inputs fit, then re-instantiate, so the PyTorch golden
    corresponds to the shrunken shape.

    Multi-input forwards are threaded through extract()'s packed_inputs path.
    Loss-style benches (preds+targets → scalar) load but fail later at the
    unsupported loss op. See modelblaster/notes/kernelbench_rvv_port_plan.md.

    ``native`` (--quant native): the model and inputs at the source's own
    dtypes -- the bench's ``NativeModel`` / ``get_native_inputs()`` when it
    defines them (the SOL-ExecBench port: the original reference on the
    definition's dtypes), else ``Model`` / ``get_inputs()``, with creation
    dtypes left as written.
    """
    import importlib.util
    if not os.path.isfile(bench_path):
        raise FileNotFoundError(f"--bench-file {bench_path} not found")
    spec = importlib.util.spec_from_file_location("_kernelbench_mod", bench_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to import {bench_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "Model"):
        raise RuntimeError(f"{bench_path} missing class Model")
    if not hasattr(mod, "get_inputs"):
        raise RuntimeError(f"{bench_path} missing get_inputs()")

    with _cpu_fp32_tensor_creation(keep_dtype=native):
        if max_elements is not None and max_elements > 0:
            SHAPE_ATTRS_BLOCKLIST = {"num_classes"}  # not a spatial dim
            ints = {k: v for k, v in vars(mod).items()
                    if isinstance(v, int) and v > 1
                    and not k.startswith("_")
                    and k not in SHAPE_ATTRS_BLOCKLIST}
            history: "list[tuple[str, int]]" = []
            for _ in range(64):
                # Cap the TOTAL element count across all forward inputs (matmul
                # A+B, bmm, etc.), not just the first — the second operand can
                # dwarf the first.
                total = sum(int(np.prod(t.shape)) for t in mod.get_inputs()
                            if torch.is_tensor(t))
                if total <= max_elements:
                    break
                if not ints:
                    break
                biggest = max(ints, key=ints.get)
                new = max(1, ints[biggest] // 2)
                if new == ints[biggest]:
                    break
                history.append((biggest, ints[biggest]))
                ints[biggest] = new
                setattr(mod, biggest, new)

            # Some ops (dilated conv) become invalid if a spatial dim is shrunk
            # below the (dilated) kernel extent — the model's own forward then
            # raises. Back off the most recent shrink steps until a forward pass
            # succeeds, so the shape stays valid even if it exceeds max_elements.
            _ia = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
            for _ in range(len(history) + 1):
                try:
                    _m = mod.Model(*_ia)
                    _m.eval()
                    with torch.no_grad():
                        _m(*mod.get_inputs())
                    break
                except Exception:
                    if not history:
                        break
                    attr, oldv = history.pop()
                    setattr(mod, attr, oldv)
        elif target_flops is not None and target_flops > 0:
            # FLOP-budget policy: bound the actual compute (so large-K matmuls /
            # 3D convs shrink to something that runs on-target), while still
            # capping io bytes if a target_bytes ceiling is also supplied.
            _shrink_for_flops(mod, target_flops, target_bytes)
        elif target_bytes is not None and target_bytes > 0:
            # Default policy: cap the baked-io footprint while protecting the
            # channel/feature dims that drive vector/GEMM utilization.
            _shrink_for_utilization(mod, target_bytes)
        if target_weight_bytes:
            _shrink_for_weights(mod, target_weight_bytes)

        init_args = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
        model = (mod.NativeModel if native and hasattr(mod, "NativeModel") else mod.Model)(*init_args)
        model.eval()
        inputs = (mod.get_native_inputs if native and hasattr(mod, "get_native_inputs") else mod.get_inputs)()
        if isinstance(inputs, tuple):
            inputs = list(inputs)
        if not isinstance(inputs, list) or not inputs:
            raise RuntimeError(f"{bench_path} get_inputs() must return non-empty list")
    # Bool masks stay bool for the trace and the golden (`~mask`, `x[mask]`
    # need real bools); like integer index inputs they are packed into io.npz
    # as exact float32 values and carried as f32 in the IR.

    # Bind non-tensor (scalar) forward args as constants so only tensors are
    # graph inputs (KernelBench 5: `A * s` with s a Python float; SOL-ExecBench
    # passes eps / flags / None next to several tensors). The trace then sees
    # `A * <const>`, extracted as a mul_scalar op. fx can't trace a *args
    # wrapper, so the wrapper's forward gets one named parameter per tensor.
    _inputs_before_bind = list(inputs)
    if any(not torch.is_tensor(t) for t in inputs):
        _tensor_pos = [i for i, t in enumerate(inputs) if torch.is_tensor(t)]
        if not _tensor_pos:
            raise NotImplementedError(f"{bench_path}: forward takes no tensor inputs")
        _full = list(inputs)  # concrete scalars + placeholder slots for the tensors
        _orig = model
        # one tensor input is `x`, as the single-input path names it
        _params = ["x"] if len(_tensor_pos) == 1 else [f"x{i}" for i in range(len(_tensor_pos))]
        _ns: dict = {}
        exec(f"def forward(self, {', '.join(_params)}):\n"
             f"    args = list(self._full)\n"
             + "".join(f"    args[{p}] = {nm}\n" for p, nm in zip(_tensor_pos, _params))
             + "    return self.m(*args)\n", _ns)

        class _ScalarBind(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.m = _orig
                self._full = _full

            forward = _ns["forward"]

        model = _ScalarBind()
        model.eval()
        inputs = [inputs[i] for i in _tensor_pos]

    # inputs whose VALUES the workload fixes (SOL: the integer index inputs, MB_VALUE_SPECIALIZED_INPUTS = positions in
    # get_inputs()): data-dependent ops on them are evaluated at trace time (concrete_trace.py, graph.json data_specialized)
    _spec_pos = list(getattr(mod, "MB_VALUE_SPECIALIZED_INPUTS", None) or [])
    if _spec_pos:
        _tp = [i for i, t in enumerate(_inputs_before_bind) if torch.is_tensor(t)]
        model.mb_value_specialized = sorted({_tp.index(i) for i in _spec_pos if i in _tp})

    base = os.path.splitext(os.path.basename(bench_path))[0]
    name = "kb_" + "".join(ch if (ch.isalnum() or ch == "_") else "_"
                           for ch in base).strip("_")
    while "__" in name:
        name = name.replace("__", "_")
    # Single-input → return the bare tensor (legacy path). Multi-input
    # (matmul A+B, bmm) → return the list; extract() threads it through as
    # packed_inputs / a flat io.npz buffer. Loss-style multi-input benches
    # (preds+targets → scalar) still load here but fail later at the
    # unsupported loss op, with a clear per-op error.
    return model, (inputs[0] if len(inputs) == 1 else inputs), name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="model id -> models/<id>.py (the well-known ids have "
                         "explicit imports; any other resolves by dynamic "
                         "import of modelblaster.models.<id>). Mutually "
                         "exclusive with --bench-file.")
    ap.add_argument("--bench-file", default=None,
                    help="path to a KernelBench level1 .py file. "
                         "Mutually exclusive with --model.")
    ap.add_argument("--bench-target-mb", type=int, default=256,
                    help="DEFAULT kernelbench sizing: cap baked io (input+golden) "
                         "to this many MiB, shrinking batch->spatial and "
                         "protecting channel/feature dims for good HW "
                         "utilization (default 256). 0 = stock dims.")
    ap.add_argument("--bench-target-weights-mb", type=int, default=0,
                    help="if >0, also cap the bench's parameter bytes to this "
                         "many MiB (shrinks the largest dims, including "
                         "list-valued ones). 0 = off.")
    ap.add_argument("--bench-max-elements", type=int, default=0,
                    help="LEGACY override: if >0, cap total input ELEMENTS by "
                         "halving the largest int attr (the old tiny-toy policy). "
                         "Overrides --bench-target-mb. 0 = use --bench-target-mb.")
    ap.add_argument("--bench-target-gflops", type=float,
                    default=float(os.environ.get("BENCH_TARGET_GFLOPS", "0")),
                    help="COMPUTE-budget sizing: if >0, size the bench to this "
                         "forward-FLOP budget (measured via FlopCounterMode), "
                         "bounding compute rather than just io — fixes large-K "
                         "matmuls / 3D convs that have tiny io but huge FLOPs. "
                         "--bench-target-mb stays an io ceiling. Overridden by "
                         "--bench-max-elements. Env: BENCH_TARGET_GFLOPS.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--quant", default="fp32", choices=["fp32", "fp16", "bf16", "native", "int8"],
                    help="quantization mode. fp32 = stock float, fp16 = "
                         "half precision (uses torch.float16 model + "
                         "_Float16 C kernels, validated against half-cast "
                         "torch golden), bf16 = bfloat16 storage with fp32 "
                         "math (CUDA path only; docs/bf16_cuda.md; shapes as "
                         "fp32), native = per-tensor dtypes from the source "
                         "(each tensor at the model's own dtype: bf16 / fp32 / "
                         "integer; a bench's get_native_inputs() / NativeModel "
                         "when it has them; CUDA path only; "
                         "docs/tensor_dtypes.md), int8 = symmetric per-tensor PTQ.")
    ap.add_argument("--weight-bits", type=int, default=_WEIGHT_BITS_DEFAULT,
                    choices=list(_WEIGHT_BITS_SUPPORTED),
                    help="int8 only: WEIGHT grid width for nn.Linear. 8 (default) "
                         "is the stock per-tensor int8 grid and reproduces every "
                         "existing extract byte-for-byte. 6 and 4 narrow the "
                         "weight grid alone -- activations, the int32 bias domain "
                         "and the Q0.31 requantiser stay int8, so no requantiser "
                         "change is needed. Codes are still stored one per byte; "
                         "pack_sub_byte_rows() is the packing the weight image "
                         "needs, and the byte saving is not realised until the "
                         "engine unpacks at its read port. The grid CANNOT be "
                         "applied downstream: restacking deployed int8 codes to "
                         "63 levels costs +0.740 WER points more than quantising "
                         "the float weights direct (Lab B75).")
    ap.add_argument("--int8-mixed", default=None,
                    help="int8 only: an int8 IR with fp32 islands (pipeline/int8_mixed.py) instead "
                         "of the all-int8 FX extractor: the model is lowered by the fp32 path and "
                         "the policy's ops go to int8 (dynamic per-row activations, calibrated "
                         "SmoothQuant factors, per-channel weights). POLICY: 'linear' or a JSON "
                         "dict, e.g. '{\"base\": \"linear\", \"alpha\": 0.5, \"keep_fp32\": "
                         "[\"action_out_proj\"]}'. Default: the model's get_int8_mixed_policy(), "
                         "if it has one.")
    ap.add_argument("--fp16-ops", default=None,
                    help="comma-separated IR op names to promote to fp16 in an "
                         "int8 extract (mixed precision), or @FILE with a JSON "
                         "list of names (an fp16 island list for any network). "
                         "Additive to the model's get_precision_spec() and to "
                         "MB_FP16_ISLANDS (same syntax). No-op for fp32/fp16.")
    ap.add_argument("--core-registry", default=None,
                    help="optional path to an modelblaster/cores/*.json registry. "
                         "When provided, the post-extraction pass validates "
                         "every dispatch's hardware_target against the listed "
                         "cores' capabilities and aborts on mismatch.")
    ap.add_argument("--num-calibration", type=int, default=1,
                    help="number of calibration samples for int8 PTQ. With "
                         ">1, per-tensor activation max-abs is aggregated "
                         "across the model's get_calibration_spec() or "
                         "get_calibration_samples() result so scales reflect "
                         "the worst-case dynamic range over the whole set "
                         "instead of a single frame. Detection / segmentation "
                         "models need ~16 to avoid cls-logit saturation. "
                         "No-op for fp32 / fp16.")
    ap.add_argument("--per-channel", action="store_true",
                    help="per-output-channel int8 weight quant for conv/linear "
                         "(tighter than per-tensor). No-op for fp32 / fp16.")
    ap.add_argument("--per-channel-depthwise", action="store_true",
                    default=os.environ.get("MB_INT8_PC_DEPTHWISE", "0") == "1",
                    help="extend --per-channel to depthwise_conv2d_s8 "
                         "(emits depthwise_conv2d_s8_pc). Separate opt-in so "
                         "IRs already extracted with --per-channel keep "
                         "reproducing byte-for-byte. This is the highest-value "
                         "half of per-channel quant on any MobileNet-shaped "
                         "net: on trained FastDepth, weights-only int8 costs "
                         "0.148 d1 per-tensor and 0.024 with the depthwise "
                         "convs per-channel, because a folded BatchNorm leaves "
                         "each depthwise channel's filter magnitude orders of "
                         "magnitude apart and one shared scale gives the "
                         "median channel ~33 of 255 codes. Also settable via "
                         "MB_INT8_PC_DEPTHWISE=1.")
    ap.add_argument("--no-bn-folding", dest="fold_conv_bn",
                    action="store_false",
                    default=os.environ.get("MB_NO_BN_FOLDING", "0") != "1",
                    help="disable graph-level batchnorm->conv folding (on by "
                         "default). Unfolding hands the scheduler a placement "
                         "choice back (a standalone batchnorm2d is its own "
                         "dispatch; conv+bn must run whole on one core), but a "
                         "controlled same-bitstream A/B on yolov8_nano showed "
                         "that choice is worth nothing: 155 -> 212 dispatches, "
                         "best-per-dispatch 67.61 -> 68.94 ms and greedy floor "
                         "makespan 65.97 -> 67.25 ms (both ~2%% WORSE), "
                         "two-core specialisation gain flat at 2.44x -> 2.41x, "
                         "and the RVV arm drops from bit-exact to 1 LSB. Use "
                         "for investigation, not as an optimization. Also "
                         "settable via MB_NO_BN_FOLDING=1.")
    ap.add_argument("--enable-fusion", action="store_true",
                    default=os.environ.get("MB_ENABLE_FUSION", "0") == "1",
                    help="opt-in extended operator fusion (beyond the "
                         "always-on linear/conv2d/add/bn -> relu absorption "
                         "and graph-level bn->conv folding). Currently "
                         "gates two patterns: (1) conv2d -> silu absorption "
                         "into a single conv2d_silu_s8 op (bit-exact vs the "
                         "unfused conv2d_s8 + silu_s8 pair); (2) conv2d -> "
                         "maxpool2d absorption into a single conv2d_pool_s8 "
                         "op when the pool is the conv's SOLE, DIRECT "
                         "consumer (numeric_drift on gemmini targets, "
                         "bit-exact elsewhere — see CONV2D_POOL_S8 in "
                         "reference_kernels.py for the accuracy bound; the "
                         "fast alternative to gemmini's exact-but-6x-slower "
                         "separate conv2d_s8 + maxpool2d_s8 pair). Off by "
                         "default so the unfused path stays available for "
                         "comparison. Can also be set via "
                         "MB_ENABLE_FUSION=1. No-op for fp32 / fp16 "
                         "(int8-only today).")
    ap.add_argument("--fusion-target", default=os.environ.get("MB_FUSION_TARGET"),
                    help="eventual build target this IR is headed for (e.g. "
                         "'rvv', 'gemmini_q31') -- required (with "
                         "--enable-fusion) for the extended-fusion ops "
                         "(conv2d_silu_s8, conv2d_pool_s8) to actually "
                         "fire. Neither has a curated kernel on ANY "
                         "backend yet, so firing on a target that already "
                         "has good curated kernels for the UNFUSED ops "
                         "(rvv, scalar) would silently regress it -- so "
                         "this is restricted to gemmini/gemmini_q31/"
                         "gemmini_q31_rvv (see _FUSION_SAFE_TARGETS in "
                         "this file) and fails CLOSED (no extended fusion) "
                         "if omitted. Also settable via MB_FUSION_TARGET.")
    args = ap.parse_args()

    if (args.model is None) == (args.bench_file is None):
        ap.error("pass exactly one of --model or --bench-file")

    model_mod = None
    if args.bench_file is not None:
        # Legacy element-cap wins if explicitly set (>0); else if a FLOP budget is
        # given, bound compute (io stays capped by --bench-target-mb as a ceiling);
        # otherwise the default byte-budget / utilization-aware policy applies.
        _tgt = None if args.bench_max_elements else args.bench_target_mb * 2**20
        _tflops = (int(args.bench_target_gflops * 1e9)
                   if args.bench_target_gflops and args.bench_target_gflops > 0
                   else None)
        model, sample, name = _load_kernelbench(
            args.bench_file,
            max_elements=(args.bench_max_elements or None),
            target_bytes=_tgt,
            target_flops=_tflops,
            target_weight_bytes=(args.bench_target_weights_mb * 2**20 or None),
            native=args.quant == "native")
    else:
        if args.model == "mlp_generic":
            from modelblaster.models import mlp_generic as model_mod
        elif args.model == "mlp_control":
            from modelblaster.models import mlp_control as model_mod
        elif args.model == "lenet":
            from modelblaster.models import lenet as model_mod
        elif args.model == "relu6net":
            from modelblaster.models import relu6net as model_mod
        elif args.model == "dronet":
            from modelblaster.models import dronet as model_mod
        elif args.model == "mobilenet_v2":
            from modelblaster.models import mobilenet_v2 as model_mod
        elif args.model == "yolov8_nano":
            from modelblaster.models import yolov8_nano as model_mod
        elif args.model == "yolov8_nano_64":
            from modelblaster.models import yolov8_nano_64 as model_mod
        elif args.model == "vitfly_frontend":
            from modelblaster.models import vitfly_frontend as model_mod
        elif args.model == "lstm_tiny":
            from modelblaster.models import lstm_tiny as model_mod
        elif args.model == "vitfly_lstm":
            from modelblaster.models import vitfly_lstm as model_mod
        elif args.model == "norm_block":
            from modelblaster.models import norm_block as model_mod
        elif args.model == "attn_block":
            from modelblaster.models import attn_block as model_mod
        elif args.model == "fused_vision":
            from modelblaster.models import fused_vision as model_mod
        elif args.model == "fused_depth":
            from modelblaster.models import fused_depth as model_mod
        elif args.model == "fused_full":
            from modelblaster.models import fused_full as model_mod
        else:
            # Dynamic import so a new models/<name>.py needs no edit here.
            import importlib
            try:
                model_mod = importlib.import_module(
                    f"modelblaster.models.{args.model}")
            except ModuleNotFoundError:
                raise SystemExit(f"unknown model {args.model}")
        model = model_mod.get_model()
        sample = model_mod.get_sample_input()
        name = args.model

    int8_mixed = args.int8_mixed
    if (args.quant == "int8" and int8_mixed is None and model_mod is not None
            and hasattr(model_mod, "get_int8_mixed_policy")):
        int8_mixed = model_mod.get_int8_mixed_policy()
        print(f"[extract_graph] int8 with fp32 islands, the model's policy: {int8_mixed}", flush=True)

    calibration_samples = None
    _bank = os.environ.get("MB_CALIB_BANK", "")
    if _bank and model_mod is not None and args.quant == "int8" and args.num_calibration > 1:
        # An explicit calibration bank (npz with 'calib' [N, *input_shape]; sample 0 = the io.npz golden
        # anchor), e.g. the vsros_sweep A8 sets. Takes precedence over the model's own calibration hooks.
        _z = np.load(_bank)
        calibration_samples = [torch.from_numpy(_c.copy()) for _c in _z["calib"][:args.num_calibration]]
        if len(calibration_samples) < args.num_calibration:
            raise SystemExit(f"MB_CALIB_BANK={_bank}: {len(calibration_samples)} samples < --num-calibration {args.num_calibration}")
        if tuple(calibration_samples[0].shape) != tuple(sample.shape):
            raise SystemExit(f"MB_CALIB_BANK={_bank}: sample shape {tuple(calibration_samples[0].shape)} != model input {tuple(sample.shape)}")
        print(f"[extract_graph] {args.num_calibration} calibration samples from MB_CALIB_BANK={_bank}", flush=True)
        sample = calibration_samples[0]
    elif model_mod is not None and args.quant == "int8" and args.num_calibration > 1:
        # A model may define get_calibration_spec and still decline to
        # produce one at runtime (returning None) -- e.g. fastdepth, whose
        # calibration source is configured by env var and is simply absent on
        # the untrained shape/throughput path. Treat that as "no spec" and
        # fall through, rather than handing None to the resolver.
        spec = (model_mod.get_calibration_spec(args.num_calibration)
                if hasattr(model_mod, "get_calibration_spec") else None)
        if spec is not None:
            from modelblaster.mb_datasets import materialize_calibration_samples  # noqa: PLC0415
            print(f"[extract_graph] resolving calibration spec "
                  f"({args.num_calibration} samples) ...", flush=True)
            materialized = materialize_calibration_samples(spec)
            # FX path is single-input; pull the first declared input tensor
            # out of each sample dict (preserves spec ordering).
            input_keys = list(spec["inputs"].keys())
            primary = input_keys[0]
            calibration_samples = [d[primary] for d in materialized]
            # The first sample becomes the io.npz golden anchor so the
            # in-binary verify continues to match. Order is preserved by
            # get_calibration_spec; the rest just widen activation ranges.
            sample = calibration_samples[0]
        elif hasattr(model_mod, "get_calibration_samples"):
            print(f"[extract_graph] loading {args.num_calibration} "
                  f"calibration samples via {args.model}."
                  f"get_calibration_samples ...", flush=True)
            calibration_samples = list(model_mod.get_calibration_samples(
                args.num_calibration))
            if not int8_mixed:
                # (an int8_mixed IR keeps get_sample_input() as its golden: the
                # calibration set only sets the smoothing factors)
                sample = calibration_samples[0]
        else:
            print(f"[extract_graph] WARN: --num-calibration "
                  f"{args.num_calibration} requested but {args.model} "
                  f"defines neither get_calibration_spec nor "
                  f"get_calibration_samples; falling back to single "
                  f"get_sample_input()", flush=True)

    # Optional per-input surface dtype for multi-input / multi-dtype models
    # ("i8" / "f16" / "f32" in placeholder order). Defaults to all-int8.
    input_dtypes = None
    if hasattr(model_mod, "get_input_dtypes"):
        input_dtypes = list(model_mod.get_input_dtypes())
        print(f"[extract_graph] input dtypes: {input_dtypes}", flush=True)

    # Mixed precision (int8 base + fp16 islands): resolve the model's
    # get_precision_spec() to the set of IR op names to run in fp16. Only
    # 'fp16_ops' (explicit names) is honoured on the FX path; --fp16-ops adds
    # to it. With no spec the IR is byte-identical to the all-int8 one.
    fp16_op_names: "set[str] | None" = None
    if args.quant == "int8":
        _names: set[str] = set()
        if hasattr(model_mod, "get_precision_spec"):
            spec = model_mod.get_precision_spec() or {}
            _names |= set(spec.get("fp16_ops", []))
        if args.fp16_ops:
            _names |= _read_fp16_island_list(args.fp16_ops)
        if os.environ.get("MB_FP16_ISLANDS"):
            _names |= _read_fp16_island_list(os.environ["MB_FP16_ISLANDS"])
        fp16_op_names = _names or None
        if fp16_op_names:
            print(f"[extract_graph] fp16 ops: {sorted(fp16_op_names)}",
                  flush=True)
    extract(model, sample, name=name, out_dir=args.out_dir,
            quant=args.quant,
            calibration_samples=calibration_samples,
            input_dtypes=input_dtypes,
            fp16_op_names=fp16_op_names,
            per_channel=getattr(args, "per_channel", False),
            per_channel_depthwise=getattr(args, "per_channel_depthwise", False),
            enable_fusion=getattr(args, "enable_fusion", False),
            fold_conv_bn=getattr(args, "fold_conv_bn", True),
            weight_bits=getattr(args, "weight_bits", _WEIGHT_BITS_DEFAULT),
            fusion_target=getattr(args, "fusion_target", None),
            int8_mixed=int8_mixed if args.quant == "int8" else None)

    if args.bench_file is not None:
        # a SOL-ExecBench bench (SOL_TOLERANCE at module level): its tolerance goes into graph.json (sol_tolerance;
        # docs/sol_gate.md) -- nothing happens for a KernelBench file. $MB_SOL_REF=1 also writes sol_ref.npz: SOL's
        # reference outputs, run on the GPU if this host has one (what the SOL gate compares against).
        try:
            from modelblaster.pipeline import sol_tolerance
            rec = sol_tolerance.record_in_ir(args.out_dir, args.bench_file)
            if rec is not None:
                print(f"[extract_graph] sol_tolerance recorded: {rec['outputs'][0]}", flush=True)
                if os.environ.get("MB_SOL_REF", "").strip().lower() in ("1", "on", "true", "yes", "gpu", "auto"):
                    p = sol_tolerance.ensure_reference(args.out_dir, args.bench_file)
                    print(f"[extract_graph] SOL reference outputs: {p}", flush=True)
        except Exception as e:  # noqa: BLE001 -- metadata only: the extraction stands
            print(f"[extract_graph] WARN: sol_tolerance not recorded: {type(e).__name__}: {e}", flush=True)

    if args.core_registry:
        from modelblaster.pipeline import core_registry
        reg = core_registry.load(args.core_registry)
        ir = json.load(open(os.path.join(args.out_dir, "graph.json")))
        errs = core_registry.validate_dispatch_targets(reg, ir.get("ops", []))
        if errs:
            for e in errs:
                print(f"core_registry: {e}")
            raise SystemExit(
                f"{len(errs)} dispatch(es) cannot run on registry "
                f"{reg.system!r}; refine hardware_target or pick a different "
                f"system descriptor.")
        print(f"core_registry: validated against {reg.system}: "
              f"{len(ir.get('ops', []))} ops match")


if __name__ == "__main__":
    main()
