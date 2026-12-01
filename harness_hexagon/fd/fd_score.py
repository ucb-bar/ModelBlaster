#!/usr/bin/env python3
"""fd_score.py NAME PRED.bin [OUT_DIR]: NYU val (654) d1 / rel of fp32 [654, 1, 224, 224] predictions (val frames in the
sorted raw order of a9_ventuno/fd_eval/raw = fd_eval.py's chunk order), RoSE fastdepth_int8 protocol (fd_common)."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/scripts")
import fd_common as C
name, f = sys.argv[1], sys.argv[2]
od = sys.argv[3] if len(sys.argv) > 3 else os.path.dirname(os.path.abspath(f))
rgb, gt, names = C.load_val()
pred = np.fromfile(f, np.float32).reshape(-1, 224, 224)
assert len(pred) == len(gt), (pred.shape, gt.shape)
ev = C.aggregate([C.per_image(pred[i], gt[i]) for i in range(len(gt))])
print(C.fmt(ev, name))
json.dump(dict(name=name, n=len(gt), metrics=ev, file=f), open(os.path.join(od, name + ".json"), "w"), indent=1)
