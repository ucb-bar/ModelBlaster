"""make_ddpm.py OUT_DIR N [EXPORT.json]: inputs of `mb-interp ddpm` for a diffusion student and its fp32 PyTorch reference
(adapted from Dima's mb_k3_ports/work/dlm/make_ddpm.py for explicit timesteps; k3-rocky).

Timesteps: MB_DLM_TS, else the EXPORT.json `timesteps`, else the checkpoint scheduler's own. Writes
  sched_S.bin  per step [t, sqrt(1-a_t), sqrt(a_t), sqrt(a_p) cb / b_t, sqrt(ca) b_p / b_t, sigma] float64, the
               glue rows the runtime applies (checked against EXPORT.json `sched_rows` when given)
  temb.bin     temb(t) for t = 0..9, [10, 256] fp32
  win_S.bin    per window: cond [8 Do] (normalised) | x_T [192] | S x noise [192] (the per-step noise policies.DDPM.step
               draws after the model call; zero at t = 0), fp32
  ref_S.bin    the fp32 PyTorch student (the release module) run on the same x_T and noise: final x [16, 12] per window
  norm.json    action scale / offset (for err.py)
Windows: dlm_student.windows(N, offset=4242, stride=53) of MB_DLM_DATA, held out from the calibration windows
(offset 11)."""
import json, os, sys
import numpy as np
import torch
from modelblaster.models import dlm_student as D

out, N = sys.argv[1], int(sys.argv[2])
exp = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
if exp and not os.environ.get("MB_DLM_TS"):
    os.environ["MB_DLM_TS"] = ",".join(str(t) for t in exp["timesteps"])
os.makedirs(out, exist_ok=True)
s, d = D._parts()
ts = D.timesteps()
S = len(ts)
sch = []
for i, t in enumerate(ts):
    pt = t - s.sched.Tn // S
    a_t = float(s.sched.ac[t]); a_p = float(s.sched.ac[pt]) if pt >= 0 else 1.0
    b_t, b_p = 1 - a_t, 1 - a_p; ca = a_t / a_p; cb = 1 - ca
    sig = max(b_p / b_t * cb, 1e-20) ** 0.5 if t > 0 else 0.0
    sch.append([t, b_t ** 0.5, a_t ** 0.5, a_p ** 0.5 * cb / b_t, ca ** 0.5 * b_p / b_t, sig])
sch = np.array(sch, np.float64)
if exp:
    dev = float(np.abs(sch - np.array(exp["sched_rows"], np.float64)).max())
    assert dev < 1e-9, f"glue rows differ from the export: {dev}"
sch.tofile(f"{out}/sched_{S}.bin")
np.stack([D.temb(t)[0].numpy() for t in range(10)]).astype(np.float32).tofile(f"{out}/temb.bin")
recs, refs = [], []
for i, h in enumerate(D.windows(N, offset=4242, stride=53)):
    cond = (h * s.o_scale + s.o_off)[None]
    g = torch.Generator().manual_seed(9000 + i)
    x = torch.randn((1, 16, 12), generator=g); x0 = x.clone(); nz = []
    with torch.no_grad():
        for t in ts:                                   # policies.DDPM.step draws its noise after the model call
            eps = s.model(x, torch.tensor(t), cond)
            st = g.get_state(); n_ = torch.randn(eps.shape, generator=g); g.set_state(st)
            nz.append(n_ if t > 0 else torch.zeros_like(n_))
            x = s.sched.step(eps, t, x, S, g)
    recs.append(np.concatenate([cond.numpy().ravel(), x0.numpy().ravel()] + [z.numpy().ravel() for z in nz]))
    refs.append(x.numpy().ravel())
np.stack(recs).astype(np.float32).tofile(f"{out}/win_{S}.bin")
np.stack(refs).astype(np.float32).tofile(f"{out}/ref_{S}.bin")
json.dump({"a_scale": s.a_scale.tolist(), "a_off": s.a_off.tolist(), "timesteps": ts, "cond_dim": int(cond.shape[-1])},
          open(f"{out}/norm.json", "w"))
print(json.dumps({"windows": N, "steps": S, "timesteps": ts, "cond_dim": int(cond.shape[-1]), "record_floats": int(recs[0].size)}))
