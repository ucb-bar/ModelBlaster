"""Fewer-step DiffuseLoco student schedules for `htp ddpm` (vq-newcomp; not a default: closed-loop acceptance is with
the fewer-steps study, /scratch2/dima/dlm_fewstep). The denoiser plan is unchanged (the deployed dlm f16 plan); a
schedule is a sched rows table ([t, c1, c2, c3, c4, sigma] float64 per denoiser pass, cmd_ddpm glue in htp_main.c)
plus windows (cond[360] | x_T[192] | steps x noise[192] f32).
  python fewstep_glue.py make WIN_5.bin TEMB.bin ONNX OUT_DIR   -> sched_<s>.bin, win_<s>.bin, ref_<s>.bin (host fp32 glue
                                                                  with the fp32 ONNX denoiser on onnxruntime), temb.bin
  python fewstep_glue.py cmp OUT_DIR BOARD_DIR                  -> NPU (htp ddpm --out chk.<s>.h<0|1>.out) vs host
Schedules: ddpm5 (deployed: rows of WIN_5's sched_5.bin), ddpm2_81 (DDPM, timesteps 8, 1, x_T ~ N(0, I): win_5's x_T and
first two noise blocks), ddim2_61z (DDIM, timesteps 6, 1, x_T = 0, no noise). Rows from dlm_fewstep fs.glue_rows."""
import json, os, sys
import numpy as np
NC, N = 360, 192
ROWS = {
    "ddpm5": [[9, 0.9999879542203689, 0.004908300536985865, 0.30659739366913036, 0.01450035656961164, 0.9517059080877136],
              [7, 0.951816363992675, 0.30666856577706747, 0.46657294980029407, 0.3822239309590345, 0.7258339059059824],
              [5, 0.8119054049171844, 0.583789014513174, 0.5781571165306948, 0.38798811391045174, 0.503279941604688],
              [3, 0.5937354437398993, 0.8046603151933025, 0.7517489390214438, 0.24389433736086275, 0.2834157325020529],
              [1, 0.31826724726231514, 0.9480010333960973, 1.0, 0.0, 1e-10]],
    "ddpm2_81": [[8, 0.9878806991199165, 0.15521509045948137, 0.9453632813484838, 0.01699417266584687, 0.3178241597349071],
                 [1, 0.31826724726231514, 0.9480010333960973, 1.0, 0.0, 1e-10]],
    "ddim2_61z": [[6, 0.8926805316434334, 0.4506899914850529, 0.7873166027694432, 0.3565298401617229, 0.0],
                  [1, 0.31826724726231514, 0.9480010333960973, 1.0, 0.0, 0.0]],
}

def glue(sess, temb, win, rows):
    out = np.zeros((win.shape[0], N), np.float32)
    for w in range(win.shape[0]):
        r = win[w]; cond = r[:NC].reshape(1, 8, 45); x = r[NC:NC + N].copy()
        for k, c in enumerate(rows):
            e = sess.run(None, {"x": x.reshape(1, 16, 12), "temb": temb[int(c[0])][None], "cond": cond})[0].reshape(-1)
            x0 = np.clip((x - np.float32(c[1]) * e) / np.float32(c[2]), np.float32(-1), np.float32(1)).astype(np.float32)
            m = (np.float32(c[3]) * x0 + np.float32(c[4]) * x).astype(np.float32)
            if c[5] > 0: m = (m + np.float32(c[5]) * r[NC + N + k * N: NC + N + (k + 1) * N]).astype(np.float32)
            x = m
        out[w] = x
    return out

def stats(a, b):
    rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    return dict(rel_l2_median=float(np.median(rel)), rel_l2_max=float(rel.max()), max_abs=float(np.abs(a - b).max()))

if sys.argv[1] == "make":
    import onnxruntime as ort
    w5f, tf, onnx, O = sys.argv[2:6]; os.makedirs(O, exist_ok=True)
    w5 = np.fromfile(w5f, np.float32).reshape(-1, NC + 6 * N); nw = w5.shape[0]
    temb = np.fromfile(tf, np.float32).reshape(-1, 256); temb.tofile(f"{O}/temb.bin")
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    for name, rows in ROWS.items():
        rows = np.array(rows, np.float64); st = len(rows)
        if name == "ddpm5": win = w5
        else:
            win = np.zeros((nw, NC + N + st * N), np.float32); win[:, :NC] = w5[:, :NC]
            if name.startswith("ddpm"): win[:, NC:] = w5[:, NC:NC + N + st * N]
        win.tofile(f"{O}/win_{name}.bin"); rows.tofile(f"{O}/sched_{name}.bin"); glue(sess, temb, win, rows).tofile(f"{O}/ref_{name}.bin")
        print(name, "steps", st, "windows", nw)
else:
    O, B = sys.argv[2:4]; r = {}
    for name in ROWS:
        ref = np.fromfile(f"{O}/ref_{name}.bin", np.float32).reshape(-1, N)
        for h in (0, 1):
            f = f"{B}/chk.{name}.h{h}.out"
            if os.path.exists(f): r[f"{name}_hoist{h}_npu_vs_host"] = stats(np.fromfile(f, np.float32).reshape(-1, N), ref)
        r[f"{name}_host_vs_host_ddpm5"] = stats(ref, np.fromfile(f"{O}/ref_ddpm5.bin", np.float32).reshape(-1, N))
    print(json.dumps(r, indent=1))
