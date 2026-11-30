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

# 1) walker vs the build's own golden
chk = {}
for d in sorted(glob.glob(f"{gd}/*/test_golden.bin")):
    bs = d.split("/")[-2]
    gold = np.fromfile(d, np.float32 if m in A.FP32_BUILDS else np.int8)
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
        err = float(np.max(np.abs(mine.astype(np.int32) - gold.astype(np.int32)))) if mine.size == gold.size else -1
        ok = mine.size == gold.size and err == 0
    chk[bs] = dict(n=int(gold.size), max_abs_err=err, ok=bool(ok))
    print(f"walker-check {m} {bs}: size {gold.size} max_abs_err {err} {'OK' if ok else 'FAIL'}", flush=True)
if not chk or not all(v["ok"] for v in chk.values()):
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
