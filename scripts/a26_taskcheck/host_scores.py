#!/usr/bin/env python3
"""A26: fp32 and host-golden task metrics on each build's declared subset (no FireSim output needed).
  host_scores.py <model> [<model> ...]  -> appends one JSON line per model to work/host_scores.jsonl"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a26lib as A  # noqa: E402

out = f"{A.A26}/work/host_scores.jsonl"
os.makedirs(os.path.dirname(out), exist_ok=True)
for m in sys.argv[1:]:
    gold = np.load(f"{A.A26}/vfy/{m}/host.npz")["gold"]
    X, info = A.subset(m)
    wd = f"{A.A26}/work/coco"
    ref = A.fp32_reference(m, info, wd)
    s = A.score(m, A.dequant_outputs(m, gold), info, "host", wd)
    r = dict(model=m, metric=s["metric"], fp32=ref["value"], fp32_extra=ref.get("extra"), bar=ref["bar"],
             host_golden=s["value"], host_extra=s.get("extra"), host_pass=A.passes(m, s, ref))
    print(json.dumps(r, default=float), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps(r, default=float) + "\n")
