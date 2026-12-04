#!/usr/bin/env python3
"""swap_pick.py <model_dir> <op> <curated .c>: point one op's kernel_picks.json entry at another curated source of the SAME
algorithm and re-emit kernels.c / kernels.h (generate_kernels.emit_kernels_*), nothing else. Used for build-infrastructure
variants whose output must be byte-identical (H8f-gt: Gemmini identity-matmul transposes inside gemmini_tiled_conv)."""
import json, os, sys
from modelblaster.pipeline import backends as B
from modelblaster.pipeline.reference_kernels import KERNEL_SPECS
from modelblaster.pipeline.generate_kernels import emit_kernels_h, emit_kernels_c
md, op, src = sys.argv[1:4]
pj = os.path.join(md, "kernel_picks.json"); P = json.load(open(pj))
alg = P["picks"][op]["algorithm"]
assert f"/* algorithm: {alg} */" in open(src).read(), "source is not the same algorithm"
P["picks"][op]["path"] = os.path.abspath(src)
json.dump(P, open(pj, "w"), indent=2)
ops = sorted(P["picks"]); specs = [KERNEL_SPECS[o] for o in ops]
impls = {o: (open(P["picks"][o]["path"]).read() if P["picks"][o].get("path") else KERNEL_SPECS[o].reference_impl) for o in ops}
name = json.load(open(os.path.join(os.path.dirname(md), "graph.json"))).get("name")
emit_kernels_h(specs, md, model_name=name)
emit_kernels_c(impls, "reference", md, backend=B.get(os.path.basename(md.rstrip("/"))), model_name=name)
print("SWAPPED", op, alg, src)
