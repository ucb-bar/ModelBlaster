"""Tensor-level fidelity of an int8 FX extraction against its fp32 model.

The int8 gates elsewhere compare the generated C kernels with extract_graph's numpy golden simulator. Both are
derived from the same IR, so a wrong scale in the IR passes those gates: kernels and golden agree with each other
while both are wrong against the network. (This is how the chunk2_c1 scale bug survived: each C2f half was
registered with its own calibrated scale although chunk2_c1 copies the codes unchanged, so consumers read 8 of
YOLOv8-nano's 16 halves 1.02-2.7x too small; int8 COCO mAP 0.14 vs fp32 17.0.)

This module checks the IR against the network itself. For each evaluation input it

  1. extracts the int8 IR with the given calibration set (``extract(quant="int8")``, the extract_graph entry point),
     with the evaluation input as the golden sample. The input is drawn from the calibration set, so the per-tensor
     ranges (a max over the same set) and therefore every scale and constant are the IR under test;
  2. runs the IR through extract_graph's own integer reference simulator (the io.npz golden) and dumps every tensor
     (``MB_INT8_DUMP_ACTIVATIONS``);
  3. dequantises each int8 tensor at its IR scale and compares it with the fp32 tensor of the same name in the
     BN-folded fp32 FX graph (the graph extract_int8 lowers).

Per tensor it reports the rel-L2 ||q*s - x|| / ||x|| pooled over the evaluation inputs (cumulative: the full int8
walk, not one op in isolation). It also checks the structural rule that an op which only moves int8 codes
(chunk2_c1, view, maxpool2d_s8, upsample_nearest_s8) leaves the scale unchanged.

Declared bound (REL_L2_BOUND = 0.5): an int8 tensor further than that from fp32 has cosine below ~0.87 and is no
longer a quantised copy of the network's tensor. Tensors whose fp32 RMS is below half their own int8 step are below
int8 resolution (quantising them to ~0 is the expected outcome) and are reported, not judged.

CLI (one network; prints the table, exits 1 on a violation):
  python -m modelblaster.pipeline.int8_tensor_fidelity <model> <bank.npz> [--n-eval N] [--json out.json]
bank.npz holds 'calib' [N, *input_shape] (sample 0 = golden anchor), as the vsros A8 / A11 / A14 banks do.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import tempfile

import numpy as np
import torch

from modelblaster.pipeline import extract_graph as eg

REL_L2_BOUND = 0.5
# ops whose int8 output is a copy (or a selection / repetition) of input codes: the scale must carry through
SCALE_PRESERVING = ("chunk2_c1", "view", "maxpool2d_s8", "upsample_nearest_s8")


def scale_rule_violations(graph: dict) -> list[str]:
    """Ops that move int8 codes unchanged but whose output scale differs from the input scale."""
    T = graph["tensors"]
    bad = []
    for op in graph["ops"]:
        if op["op"] not in SCALE_PRESERVING:
            continue
        qi = (T.get(op["inputs"][0]) or {}).get("quant")
        if not qi or T[op["inputs"][0]].get("dtype") != "i8":
            continue
        for o in op["outputs"]:
            qo = (T.get(o) or {}).get("quant")
            if qo and T[o].get("dtype") == "i8" and float(qo["scale"]) != float(qi["scale"]):
                bad.append(f"{op['op']} {op['name']}: {o} scale {float(qo['scale']):.6g} != "
                           f"input {op['inputs'][0]} scale {float(qi['scale']):.6g}")
    return bad


def _fp32_tensors(model: torch.nn.Module, x: torch.Tensor) -> dict[str, np.ndarray]:
    """Every node tensor of the BN-folded fp32 FX graph (extract_int8's own trace + fold)."""
    gm = eg._trace(model, [x])
    eg._fold_conv_bn(gm)
    cap = eg._CaptureTensors(gm)
    with torch.no_grad():
        cap.run(x)
    out = {k: v.detach().double().numpy() for k, v in cap.tensors.items()}
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            out[n.name] = x.detach().double().numpy()
    return out


def tensor_fidelity(model: torch.nn.Module, calib: list[torch.Tensor], n_eval: int = 2, name: str = "net",
                    input_dtypes: "list[str] | None" = None, keep_dir: "str | None" = None) -> dict:
    """Per-tensor rel-L2 of the int8 IR (calibrated on `calib`) vs fp32, on calib[0:n_eval]."""
    model = model.eval()
    num = {}
    den = {}
    meta = {}
    graph0 = None
    graph_key = None
    with tempfile.TemporaryDirectory(prefix="mb_tfid_") as tmp:
        for i in range(n_eval):
            x = calib[i]
            out = os.path.join(keep_dir or tmp, f"e{i}")
            dump = os.path.join(tmp, f"act{i}.npz")
            prev = os.environ.get("MB_INT8_DUMP_ACTIVATIONS")
            os.environ["MB_INT8_DUMP_ACTIVATIONS"] = dump
            try:
                eg.extract(model, x, name, out, quant="int8", calibration_samples=list(calib),
                           input_dtypes=input_dtypes)
            finally:
                if prev is None:
                    os.environ.pop("MB_INT8_DUMP_ACTIVATIONS", None)
                else:
                    os.environ["MB_INT8_DUMP_ACTIVATIONS"] = prev
            g = json.load(open(os.path.join(out, "graph.json")))
            key = json.dumps(g["tensors"], sort_keys=True) + json.dumps(g["ops"], sort_keys=True)
            if graph0 is None:
                graph0, graph_key = g, key
            elif key != graph_key:
                raise RuntimeError(f"eval input {i}: the IR changed with the golden sample (scales must depend on "
                                   f"the calibration set only)")
            act = np.load(dump)
            ref = _fp32_tensors(model, x)
            for t, tm in g["tensors"].items():
                if t not in act.files or t not in ref or tm.get("dtype") != "i8" or not tm.get("quant"):
                    continue
                r = ref[t].reshape(-1)
                q = act[t].reshape(-1)
                if q.size != r.size:
                    continue
                s = float(tm["quant"]["scale"])
                d = q.astype(np.float64) * s
                num[t] = num.get(t, 0.0) + float(np.sum((d - r) ** 2))
                den[t] = den.get(t, 0.0) + float(np.sum(r ** 2))
                m = meta.setdefault(t, dict(scale=s, n=0, sumsq=0.0))
                m["n"] += r.size
                m["sumsq"] += float(np.sum(r ** 2))
    order = {}
    for k, op in enumerate(graph0["ops"]):
        for o in op["outputs"]:
            order.setdefault(o, (k, op["op"], op["name"]))
    rows = []
    for t in num:
        rms = (meta[t]["sumsq"] / max(meta[t]["n"], 1)) ** 0.5
        below = rms < 0.5 * meta[t]["scale"]
        rel = float(np.sqrt(num[t] / den[t])) if den[t] > 0 else float("inf")
        k, kind, opn = order.get(t, (-1, "input", ""))
        rows.append(dict(tensor=t, idx=k, kind=kind, op=opn, scale=meta[t]["scale"], ref_rms=rms, rel_l2=rel,
                         below_resolution=bool(below), ok=bool(below or rel <= REL_L2_BOUND)))
    rows.sort(key=lambda r: r["idx"])
    judged = [r for r in rows if not r["below_resolution"]]
    return dict(name=name, n_eval=n_eval, n_calib=len(calib), bound=REL_L2_BOUND, rows=rows,
                n_tensors=len(rows), n_judged=len(judged), n_below_resolution=len(rows) - len(judged),
                max_rel_l2=max((r["rel_l2"] for r in judged), default=0.0),
                worst=max(judged, key=lambda r: r["rel_l2"])["tensor"] if judged else None,
                violations=[r["tensor"] for r in rows if not r["ok"]],
                scale_rule_violations=scale_rule_violations(graph0))


def load_bank(path: str) -> list[torch.Tensor]:
    z = np.load(path)
    return [torch.from_numpy(np.ascontiguousarray(c)) for c in z["calib"]]


def model_and_dtypes(model_name: str):
    mod = importlib.import_module(f"modelblaster.models.{model_name}")
    torch.manual_seed(0)  # extract_graph main(): seeded models get the same weights as the build
    net = mod.get_model().eval()
    dt = list(mod.get_input_dtypes()) if hasattr(mod, "get_input_dtypes") else None
    return net, dt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("bank")
    ap.add_argument("--n-eval", type=int, default=2)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    net, dt = model_and_dtypes(a.model)
    res = tensor_fidelity(net, load_bank(a.bank), n_eval=a.n_eval, name=a.model, input_dtypes=dt)
    res.update(model=a.model, bank=a.bank)
    print(f"{'#':>4} {'tensor':28s} {'kind':20s} {'scale':>10s} {'relL2':>8s}")
    for r in res["rows"]:
        flag = "  (below int8 resolution)" if r["below_resolution"] else ("" if r["ok"] else "  <-- over bound")
        print(f"{r['idx']:4d} {r['tensor'][:28]:28s} {r['kind'][:20]:20s} {r['scale']:10.4g} {r['rel_l2']:8.4f}{flag}")
    for v in res["scale_rule_violations"]:
        print("SCALE RULE:", v)
    print(f"TFID {a.model}: {res['n_judged']} tensors judged ({res['n_below_resolution']} below resolution), max rel-L2 "
          f"{res['max_rel_l2']:.4f} at {res['worst']} (bound {REL_L2_BOUND}), {len(res['violations'])} over bound, "
          f"{len(res['scale_rule_violations'])} scale-rule violations")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return 1 if (res["violations"] or res["scale_rule_violations"]) else 0


if __name__ == "__main__":
    sys.exit(main())
