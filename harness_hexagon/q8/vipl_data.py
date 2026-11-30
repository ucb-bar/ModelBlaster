#!/usr/bin/env python3
"""ViPlanner frame sets of the W8A8 study (REPORT 16f, /scratch/dima/ventuno/vipl_w8a8/PREDECLARE.md): inputs and fp32
reference outputs of the upstream network, preprocessed exactly as k3_stacks/scripts/vipl_inputs.py one().

  vipl_data.py calw OUT.npz     episodes 1-2, every second label (64 frames)  [primary calibration]
  vipl_data.py evalx3 OUT.npz   episode 3, all labels (64 frames)             [extended held-out evaluation]
Writes depth, sem, goal, ref_kp, ref_fear, idx, family (the forest_in.npz keys + family)."""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, "/scratch2/dima/k3_stacks/scripts")
import vipl_inputs as VI

def main():
    which, out = sys.argv[1], sys.argv[2]
    labs = [json.loads(l) for l in open(f"{VI.RUN}/labels.jsonl")]
    if which == "calw":
        sel = [l for l in labs if l["episode"] in (1, 2)][::2]
    elif which == "evalx3":
        sel = [l for l in labs if l["episode"] == 3]
    else:
        raise SystemExit("set: calw | evalx3")
    D, S, G = zip(*[VI.one(l) for l in sel])
    D, S, G = np.stack(D), np.stack(S), np.stack(G)
    sys.path.insert(0, os.environ["MB"] + "/models")
    import viplanner as V
    ref = V.reference_model()
    kp, fe = [], []
    with torch.no_grad():
        for i in range(len(D)):
            k, c = ref(torch.from_numpy(D[i:i + 1]), torch.from_numpy(S[i:i + 1]), torch.from_numpy(G[i:i + 1]))
            kp.append(k[0].numpy()); fe.append(c[0].numpy())
    np.savez(out, depth=D, sem=S, goal=G, ref_kp=np.stack(kp), ref_fear=np.stack(fe),
             idx=np.array([l["idx"] for l in sel]), family=np.array([l["family"] for l in sel]))
    print(which, len(D), "frames ->", out)

if __name__ == "__main__":
    main()
