#!/usr/bin/env python3
"""set_pick.py <model_dir> <op> <algorithm> <curated .c>: point one op's kernel_picks.json entry at a curated source
(algorithm may change; fs-kernels) and re-emit kernels.c / kernels.h, nothing else. The result is gated separately
(Spike unit gate on every shape + full-network golden check)."""
import json, os, sys
from modelblaster.pipeline import backends as B
from modelblaster.pipeline.reference_kernels import KERNEL_SPECS
from modelblaster.pipeline.generate_kernels import emit_kernels_h, emit_kernels_c
md, op, alg, src = sys.argv[1:5]
assert f"/* algorithm: {alg} */" in open(src).read(), "source header does not declare that algorithm"
pj = os.path.join(md, "kernel_picks.json"); P = json.load(open(pj))
P["picks"][op] = {"source": "curated", "algorithm": alg, "path": os.path.abspath(src)}
json.dump(P, open(pj, "w"), indent=2)
ops = sorted(P["picks"]); specs = [KERNEL_SPECS[o] for o in ops]
impls = {o: (open(P["picks"][o]["path"]).read() if P["picks"][o].get("path") else KERNEL_SPECS[o].reference_impl) for o in ops}
name = json.load(open(os.path.join(os.path.dirname(md.rstrip("/")), "graph.json"))).get("name")
emit_kernels_h(specs, md, model_name=name)
emit_kernels_c(impls, "reference", md, backend=B.get(P.get("target") or os.path.basename(md.rstrip("/"))), model_name=name)
print("SET", op, alg, src)
