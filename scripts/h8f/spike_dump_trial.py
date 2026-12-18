#!/usr/bin/env python3
"""H8 FireSim diagnostic: one Spike whole-model run of a generated gemmini_q31 model with the impls of its
kernel_picks.json, optionally one op swapped for another curated source, dumping the FULL output tensor
(MODELBLASTER_DUMP_OUTPUT_MAX_ELEMS) so a host emulation can be compared element by element. Private copies of the
model dir and build dir; nothing in the example tree changes.
  spike_dump_trial.py <generated_dir> <target> <out.npy> [<op>=<curated .c path>]"""
import json, os, shutil, sys, tempfile
import numpy as np
from modelblaster.pipeline import backends as B
from modelblaster.pipeline.reference_kernels import KERNEL_SPECS
from modelblaster.pipeline.profile_kernel import build_and_run
gen, tgt, out = sys.argv[1:4]
swap = dict(a.split("=", 1) for a in sys.argv[4:])
md0 = os.path.join(gen, tgt)
picks = json.load(open(os.path.join(md0, "kernel_picks.json")))["picks"]
ops = sorted(picks)
specs = [KERNEL_SPECS[o] for o in ops]
impls = {}
for o in ops:
    p = swap.get(o) or picks[o].get("path")
    impls[o] = open(p).read() if p else KERNEL_SPECS[o].reference_impl
backend = B.get(tgt)
tmp = tempfile.mkdtemp(prefix="spikedump_", dir=os.path.dirname(os.path.abspath(out)))
ir = os.path.join(tmp, "ir"); md = os.path.join(ir, tgt); shutil.copytree(md0, md)
for f in os.listdir(gen):
    if os.path.isfile(os.path.join(gen, f)):
        shutil.copy2(os.path.join(gen, f), os.path.join(ir, f))
os.environ["MODELBLASTER_EXTRA_CMAKE_ARGS"] = "-DEXTRA_CFLAGS=-DMODELBLASTER_DUMP_OUTPUT_MAX_ELEMS=1000000"
repo = os.environ["MB"]
r = build_and_run(impls, specs, backend=backend, model_dir=md, build_dir=os.path.join(tmp, "build"), repo_root=repo,
                  harness_dir=os.path.join(repo, "harness"), io_path=os.path.join(gen, "io.npz"), timeout=86400, atol=1e9)
# build_and_run leaves r.output empty when the harness also prints the VERIFY summary; parse the dump block itself
from modelblaster.validation.spike_runner import parse_output
o = parse_output(r.raw_stdout)
assert o is not None and np.asarray(o).size > 0, "no MODELBLASTER_OUTPUT block in the spike stdout"
o = np.asarray(o)
np.save(out, o)
print("SPIKE_DUMP", out, o.shape, o.dtype, "golden_max_abs", r.golden_max_abs_err, "swap", swap, flush=True)
shutil.rmtree(tmp, ignore_errors=True)
