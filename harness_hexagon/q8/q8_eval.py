#!/usr/bin/env python3
"""Calibration + bit-exact simulation of the static W8A8 ViPlanner plan (q8_model.py) on the frame sets of
/scratch/dima/ventuno/vipl_w8a8/PREDECLARE.md.

  q8_eval.py calib CALSET OUT.pkl                 CALSET: calq | calw  (activation statistics)
  q8_eval.py eval STATS.pkl METHOD EVALSET [--json OUT] [--save OUT.npz]
                                                  METHOD S1 | S2 | S3; EVALSET evalk3 | evalx3
  q8_eval.py contrib STATS.pkl METHOD EVALSET     per-layer error contributors (fake-quant, one layer in fp32)
"""
import argparse, json, os, pickle, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q8_model as Q

D = "/scratch/dima/ventuno/vipl_w8a8"
FOREST = "/scratch2/dima/k3_stacks/work/vipl/forest_in.npz"


def frameset(name):
    if name == "calq":
        return np.load(FOREST), list(range(0, 8))
    if name == "evalk3":
        return np.load(FOREST), list(range(8, 32))
    if name == "calw":
        z = np.load(f"{D}/calw.npz"); return z, list(range(len(z["goal"])))
    if name == "evalx3":
        z = np.load(f"{D}/evalx3.npz"); return z, list(range(len(z["goal"])))
    raise SystemExit(name)


def fr(z, i):
    return z["depth"][i:i + 1], z["sem"][i:i + 1], z["goal"][i:i + 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("a"); ap.add_argument("b", nargs="?"); ap.add_argument("c", nargs="?")
    ap.add_argument("--json"); ap.add_argument("--save")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 6)))
    m = Q.load_model()
    if a.cmd == "calib":
        z, idx = frameset(a.a)
        st = Q.calibrate(m, z, idx)
        pickle.dump(st, open(a.b, "wb"))
        print("calibrated", a.a, len(idx), "frames ->", a.b)
        return
    st = pickle.load(open(a.a, "rb"))
    sc = Q.scales_from(st, a.b)
    z, idx = frameset(a.c)
    if a.cmd == "eval":
        qm = Q.Q8Model(m, sc)
        kps, fes = [], []
        for i in idx:
            d, s, g = fr(z, i)
            kp, fe = qm.run(d, s, g)
            kps.append(kp[0]); fes.append(fe[0])
        kp, fe = np.stack(kps), np.stack(fes)
        rk, rf = z["ref_kp"][idx], z["ref_fear"][idx]
        res = {"stats": a.a, "method": a.b, "set": a.c, "all": Q.metrics(kp, fe, rk, rf)}
        if "family" in z.files:
            fam = z["family"][idx]
            for f in sorted(set(fam)):
                w = fam == f
                res[f] = Q.metrics(kp[w], fe[w], rk[w], rf[w])
        u = np.concatenate([c.util for c in qm.convs.values()])
        res["enc_weight_util_mean"] = float(u.mean()); res["enc_weight_util_min"] = float(u.min())
        print(json.dumps(res))
        if a.json: json.dump(res, open(a.json, "w"), indent=1)
        if a.save: np.savez(a.save, kp=kp, fear=fe, idx=np.array(idx))
    elif a.cmd == "contrib":
        contrib(m, sc, z, idx)


def contrib(m, sc, z, idx):
    """fake-quant float simulation: every activation quantized to its static scale and every weight to int8 per channel
    (power-of-two-constrained for the encoder convs, as the plan), then one tensor at a time back in fp32"""
    import torch.nn.functional as F
    names = Q.U8 + Q.U16
    qm = Q.Q8Model(m, sc)
    # weights: replace module weights by their dequantized int8 versions (encoder: the plan's constrained scales)
    import copy
    mq = copy.deepcopy(m)
    for e in Q.ENC:
        enc = Q.enc_mod(mq, e)
        def deq(cv, s_x):
            sw = (cv.s_y / s_x) * np.exp2(-cv.sh.astype(np.float64))
            return cv.Wq * sw[:, None]
        c = qm.convs[f"{e}.stem"]
        W = deq(c, c.s_x)[:, :c.K1].reshape(c.N, c.KH, c.KW, c.C).transpose(0, 3, 1, 2)
        enc.conv1.weight.data = torch.from_numpy(W.astype(np.float32))
    def run(qset):
        def q(n, t):
            if n not in qset:
                return t
            L = 255 if n in Q.U8 else 65535
            s = sc[n]
            return torch.clamp(torch.floor(t / s + 0.5), 0, L) * s
        kps = []
        for i in idx:
            d, s_, g = fr(z, i)
            kp, _ = Q.fwd_float(m, torch.from_numpy(d), torch.from_numpy(s_), torch.from_numpy(g), q=q)
            kps.append(kp[0].numpy())
        kp = np.stack(kps)
        e = np.linalg.norm(kp - z["ref_kp"][idx], axis=-1)
        return 100 * e.mean(), 100 * e.max()
    allq = set(names)
    base = run(allq)
    print(json.dumps({"activations_only_all_quantized_wp_mean_max_cm": base}))
    for n in names:
        r = run(allq - {n})
        print(json.dumps({"fp32_tensor": n, "wp_mean_cm": r[0], "wp_max_cm": r[1], "delta_mean_cm": r[0] - base[0]}))
    for n in names:
        r = run({n})
        print(json.dumps({"only_quantized": n, "wp_mean_cm": r[0], "wp_max_cm": r[1]}))


if __name__ == "__main__":
    main()
