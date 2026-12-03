"""sup_eval.py OUT.jsonl NAME|POLICY_JSON ... : DINOv2-S support net (loco-vision supf_s_224x308) int8_mixed policies
(opt-in): 16 recorded frames (loco_vision up/supf_s_224x308/eval.bin), calibration on 0..7, held-out 8..15; support
height / traversability / confidence abs error vs the fp32 IR walk (loco-vision acc_sup.py metrics; fp16 board: height
mean 0.19 mm / max 2.1 cm)."""
import json, os, sys
import numpy as np, torch
torch.set_num_threads(4)
from mbir import load_ir
from modelblaster.pipeline import int8_mixed as M
out = sys.argv[1]
ir = load_ir("/scratch2/dima/loco_vision/ir/supf_s_224x308/fp32")
X = np.fromfile("/scratch2/dima/loco_vision/up/supf_s_224x308/eval.bin", np.float32).reshape(16, 4, 224, 308)
on = ir.output_names()[0]
run = lambda g: np.stack([M.walk(g, {"x": torch.from_numpy(X[j:j + 1])})[g.output_names()[0]].reshape(3, 26, 21).numpy() for j in range(16)])
y32 = run(ir)
for spec in sys.argv[2:]:
    name, pol = spec.split("|")[0], json.loads(spec.split("|")[1])
    g, w, rep = M.quantize_graph(ir, [{"x": torch.from_numpy(X[j:j + 1])} for j in range(8)], pol)
    q = M.as_ir(g, w); y = run(q); d = np.abs(y - y32)
    r = {"name": name, "policy": pol, "n_int8": rep.get("n_int8_linears"),
         "height_abs_mean_mm": round(1000 * float(d[:, 0].mean()), 3), "height_abs_max_cm": round(100 * float(d[:, 0].max()), 2),
         "height_abs_mean_heldout_mm": round(1000 * float(d[8:, 0].mean()), 3), "trav_abs_max": round(float(d[:, 1].max()), 4),
         "conf_abs_max": round(float(d[:, 2].max()), 4)}
    print(json.dumps(r), flush=True); open(out, "a").write(json.dumps(r) + "\n")
    if os.environ.get("SAVE_DIR"):
        import f16_ir
        g["int8_mixed"] = {"policy": pol, **{k: rep[k] for k in rep if k in ("op_kinds", "n_int8_linears", "fp32_linears")}}
        f16_ir._save(g, w, f"{os.environ['SAVE_DIR']}/{name}", X[0].reshape(-1), y[0].reshape(-1))
        print("saved", name, flush=True)
