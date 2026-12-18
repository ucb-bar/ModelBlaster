"""sweep_stu.py TAG OUT.jsonl NAME|POLICY_JSON[|CALSET] ... : opt-in int8_mixed policies for a 2-pass DiffuseLoco student,
the k3ir ddpm loop replayed on the host (fp32 glue exactly as cmd_ddpm). Windows (win.bin, 64): calibration = the
denoiser inputs of the fp32-IR loop on windows 0..31 (CALSET 'w32'; 'model' = the model's own smoke-trajectory samples),
evaluation = windows 32..63 against ref.bin (host fp32). TAG: ft3 (blind) | dg5 (perceptive stairs)."""
import json, os, sys, time
import numpy as np, torch
torch.set_num_threads(4)
from mbir import load_ir
from modelblaster.pipeline import int8_mixed as M
TAGS = {"ft3": ("/scratch2/dima/vq_newcomp/dlm_ft3/ir/ft3/fp32", "/scratch2/dima/k1_envelope/stage/stu/stu_ft3"),
        "dg5": ("/scratch2/dima/vq_stairs_port/ir/stu_dg5ft3/fp32", "/scratch2/dima/k1_envelope/stage/stu/stu_dg5ft3")}
tag, out = sys.argv[1], sys.argv[2]
IRD, U = TAGS[tag]
ir = load_ir(IRD)
names = [p["name"] for p in ir.graph["input"]["packed_inputs"]]           # x, temb, cond
sz = {p["name"]: p["size"] for p in ir.graph["input"]["packed_inputs"]}
n, ne, nc = sz["x"], sz["temb"], sz["cond"]
sch = np.fromfile(f"{U}/sched.bin", np.float64).reshape(-1, 6); steps = len(sch)
temb = np.fromfile(f"{U}/temb.bin", np.float32).reshape(-1, ne)
win = np.fromfile(f"{U}/win.bin", np.float32); rec = nc + n + steps * n; NW = win.size // rec; win = win.reshape(NW, rec)
ref = np.fromfile(f"{U}/ref.bin", np.float32).reshape(NW, n)
on = ir.output_names()[0]


def loop(g, w, record=None):
    cond = w[:nc]; x = w[nc:nc + n].copy()
    for s in range(steps):
        c = sch[s]
        inp = {"x": torch.from_numpy(x.copy()), "temb": torch.from_numpy(temb[int(c[0])].copy()), "cond": torch.from_numpy(cond.copy())}
        if record is not None:
            record.append({k: v.clone() for k, v in inp.items()})
        eps = M.walk(g, inp)[g.output_names()[0]].reshape(-1).numpy().astype(np.float32)
        nz = w[nc + n + s * n: nc + n + (s + 1) * n]
        x0 = np.clip((x - np.float32(c[1]) * eps) / np.float32(c[2]), -1, 1).astype(np.float32)
        m = (np.float32(c[3]) * x0 + np.float32(c[4]) * x).astype(np.float32)
        if c[5] > 0:
            m = (m + np.float32(c[5]) * nz).astype(np.float32)
        x = m
    return x


def rel(ys, idx):
    e = [float(np.linalg.norm(y - ref[i]) / np.linalg.norm(ref[i])) for y, i in zip(ys, idx)]
    return {"relL2_med": float(np.median(e)), "relL2_max": float(np.max(e))}


EV = list(range(32, NW))
calw = []
for i in range(32):
    loop(ir, win[i], calw)
base = rel([loop(ir, win[i]) for i in EV], EV)
print(json.dumps({"name": "fp32_ir_loop", **base}), flush=True)
for spec in sys.argv[3:]:
    p = spec.split("|"); name, pol = p[0], json.loads(p[1]); cs = p[2] if len(p) > 2 else "w32"
    os.environ["MB_INT8_CALIB_POLICY"] = p[3] if len(p) > 3 else "max"
    t0 = time.time()
    if cs == "model":
        os.environ.setdefault("MB_DLM_CKPT", ""); sys.path.insert(0, "/scratch2/dima/k1_envelope/wt_i8num/models")
        import dlm_student as S
        samples = S.get_calibration_samples(64)
    else:
        samples = calw
    g, w, rep = M.quantize_graph(ir, samples, pol)
    q = M.as_ir(g, w)
    r = {"name": name, "tag": tag, "policy": pol, "calset": cs, "n_int8": rep.get("n_int8_linears"), **rel([loop(q, win[i]) for i in EV], EV),
         "s": round(time.time() - t0)}
    print(json.dumps(r), flush=True); open(out, "a").write(json.dumps(r) + "\n")
    if os.environ.get("SAVE_DIR"):                 # the int8_mixed IR of this variant (golden = window 32's first pass)
        import f16_ir
        g["int8_mixed"] = {"policy": pol, **{k: rep[k] for k in rep if k in ("op_kinds", "n_int8_linears", "fp32_linears")}}
        gi = calw[0] if False else None
        smp = []; loop(ir, win[32], smp)
        y = M.walk(q, smp[0])[q.output_names()[0]].reshape(-1).numpy()
        xin = np.concatenate([smp[0][k].reshape(-1).numpy() for k in names]).astype(np.float32)
        f16_ir._save(g, w, f"{os.environ['SAVE_DIR']}/{name}", xin, y)
        print("saved", name, flush=True)
