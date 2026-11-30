#!/usr/bin/env python3
"""A26: verify-ELF inputs for one build. Checks the host walker against the build's own test_golden.bin (every backend
dir), then writes the declared subset's input codes and host goldens, split into chunks of at most --chunk inputs:
  <out>/<m>/c<k>/{vfy_inputs.bin, vfy_goldens.bin, vfy_meta.json}  and  <out>/<m>/host.npz (all inputs, goldens, info).
  make_inputs.py <model> [--chunk N] [--out DIR]"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a26lib as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--chunk", type=int, default=1000)
ap.add_argument("--out", default=f"{A.A26}/vfy")
a = ap.parse_args()
m = a.model
gd = A.gen_dir(m)

# 1) walker vs the build's own golden (every backend's test_golden.bin, and the extractor's io.npz)
chk = {}
if m in A.FP32_BUILDS:
    out_dt = np.float32
else:
    _g, _ = A.load_build(m)
    _dts = {_g["tensors"][t].get("dtype", "i8") for t in _g["output"]["tensors"]}
    out_dt = np.float16 if _dts == {"f16"} else np.int8
    if _dts not in ({"f16"}, {"i8"}):
        sys.exit(f"### mixed output dtypes {_dts} not supported")
    z = np.load(f"{gd}/io.npz")
    xq0 = z["input"].reshape(1, *_g["tensors"][_g["input"]["tensor"]]["shape"][1:])
    mine0 = A.golden_from_q(_g, _, xq0).reshape(-1)
    g0 = z["output"].reshape(-1)
    ok0 = mine0.dtype == g0.dtype and np.array_equal(mine0.view(np.uint8), g0.view(np.uint8))
    chk["io.npz"] = dict(n=int(g0.size), differing=int((mine0 != g0).sum()), ok=bool(ok0))
    print(f"walker-check {m} io.npz: size {g0.size} differing {chk['io.npz']['differing']} {'OK' if ok0 else 'FAIL'}",
          flush=True)
for d in sorted(glob.glob(f"{gd}/*/test_golden.bin")):
    bs = d.split("/")[-2]
    gold = np.fromfile(d, out_dt)
    if m in A.FP32_BUILDS:
        xin = np.fromfile(f"{gd}/{bs}/test_input.bin", np.float32)[None]
        mine = A.fp32_golden(m, xin).reshape(-1)
        err = float(np.max(np.abs(mine - gold)))
        ok = err <= 1e-6
    else:
        g, W = A.load_build(m)
        tin = g["input"]["tensor"]
        xq = np.fromfile(f"{gd}/{bs}/test_input.bin", np.int8).reshape(1, *g["tensors"][tin]["shape"][1:])
        mine = A.golden_from_q(g, W, xq).reshape(-1)
        err = float(np.max(np.abs(mine.astype(np.float64) - gold.astype(np.float64)))) if mine.size == gold.size else -1
        ok = mine.size == gold.size and mine.dtype == gold.dtype and np.array_equal(mine.view(np.uint8), gold.view(np.uint8))
    chk[bs] = dict(n=int(gold.size), max_abs_err=err, ok=bool(ok))
    print(f"walker-check {m} {bs}: size {gold.size} max_abs_err {err} {'OK' if ok else 'FAIL'}", flush=True)
if not any(k != "io.npz" for k in chk) and not os.environ.get("A26_HOST_ONLY"):
    sys.exit(f"### {m}: no backend test_golden.bin in {gd} (generated code missing)")
if not all(v["ok"] for v in chk.values()):
    sys.exit(f"### walker does not reproduce {m}'s test_golden.bin: {chk}")

# 2) subset -> input codes + host goldens
X, info = A.subset(m)
xq, gold = A.host_goldens(m, X)
od = f"{a.out}/{m}"
os.makedirs(od, exist_ok=True)
el_in = xq.reshape(len(xq), -1)
chunks = []
for k, s in enumerate(range(0, len(el_in), a.chunk)):
    cd = f"{od}/c{k}"
    os.makedirs(cd, exist_ok=True)
    e = min(s + a.chunk, len(el_in))
    np.ascontiguousarray(el_in[s:e]).tofile(f"{cd}/vfy_inputs.bin")
    np.ascontiguousarray(gold[s:e]).tofile(f"{cd}/vfy_goldens.bin")
    meta = dict(model=m, n=e - s, first=s, in_elems=int(el_in.shape[1]), out_elems=int(gold.shape[1]),
                in_dtype=str(el_in.dtype), out_dtype=str(gold.dtype))
    json.dump(meta, open(f"{cd}/vfy_meta.json", "w"), indent=1)
    chunks.append(meta)
np.savez(f"{od}/host.npz", xq=el_in, gold=gold)
json.dump(dict(model=m, walker_check=chk, n=len(el_in), chunks=chunks), open(f"{od}/inputs.json", "w"), indent=1)
print(f"wrote {od}: n={len(el_in)} in={el_in.shape[1]} {el_in.dtype} out={gold.shape[1]} {gold.dtype} "
      f"chunks={len(chunks)}", flush=True)
