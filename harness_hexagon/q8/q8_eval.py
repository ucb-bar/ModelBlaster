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
    if name.startswith("npz:"):          # any npz with depth / sem (/ 255) / goal (/ ref_kp / ref_fear for eval)
        z = np.load(name[4:]); return z, list(range(len(z["goal"])))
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
    """fake-quant float model of the plan (int8 weights as dequantized by the plan, every activation rounded to its
    static grid), then one layer at a time back in fp32 (its float weights, its output not rounded)"""
    import torch.nn.functional as F
    qm = Q.Q8Model(m, sc)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    sub = os.environ.get("Q8_CONTRIB_FRAMES")              # e.g. "0:24:2" (subset of the set's frames, for speed)
    if sub:
        a_, b_, c_ = (int(v) for v in sub.split(":"))
        idx = idx[a_:b_:c_]
    if os.environ.get("Q8_CONTRIB_NOTRAIL") and "family" in z.files:
        idx = [i for i in idx if z["family"][i] != "on_trail"][:12]
    print(json.dumps({"frames": [int(i) for i in idx]}), flush=True)

    def wdeq(cv, s_in):
        unit = cv.s_y if cv.mode == "u8" else cv.s_y / 2 ** Q.KV
        sw = (unit / s_in) * np.exp2(-cv.sh.astype(np.float64))
        return (cv.Wq * sw[:, None]).reshape(cv.N, cv.KH, cv.KW, cv.C).transpose(0, 3, 1, 2)

    def fq(x, s, L):
        return torch.clamp(torch.floor(x / s + 0.5), 0, L) * s

    d = m.decoder
    @torch.no_grad()
    def run(fl):
        kps = []
        for i in idx:
            feats = []
            for e, xin in (("d", z["depth"][i:i + 1]), ("s", z["sem"][i:i + 1])):
                enc = Q.enc_mod(m, e)
                x = T(xin)
                x = x if "in" in fl else fq(x, sc[f"{e}.in"], 255)
                cv = qm.convs[f"{e}.stem"]
                W = T(enc.conv1.weight.detach().numpy()) if f"{e}.stem" in fl else T(wdeq(cv, sc[f"{e}.in"]))
                x = F.relu(F.conv2d(x, W, stride=2, padding=3))
                x = x if f"{e}.stem" in fl else fq(x, sc[f"{e}.stem"], 255)
                x = F.max_pool2d(x, 3, 2, 1)
                for li, _, st in Q.LAYERS:
                    for bi, blk in enumerate(getattr(enc, f"layer{li}")):
                        hn, yn = f"{e}.l{li}.{bi}.h", f"{e}.l{li}.{bi}.y"
                        stride = st if bi == 0 else 1
                        sx = sc[f"{e}.stem"] if (li == 1 and bi == 0) else sc[f"{e}.l{li}.{bi - 1}.y" if bi else f"{e}.l{li - 1}.1.y"]
                        W1 = T(blk.conv1.weight.detach().numpy()) if hn in fl else T(wdeq(qm.convs[hn], sx))
                        h = F.relu(F.conv2d(x, W1, stride=stride, padding=1))
                        h = h if hn in fl else fq(h, sc[hn], 255)
                        W2 = T(blk.conv2.weight.detach().numpy()) if yn in fl else T(wdeq(qm.convs[yn], sc[hn]))
                        v = F.conv2d(h, W2, padding=1)
                        sk = qm.skips[yn]
                        if isinstance(sk, Q.Q8Conv):
                            Wd = T(blk.downsample[0].weight.detach().numpy()) if yn in fl else T(wdeq(sk, sx))
                            r = F.conv2d(x, Wd, stride=stride)
                        else:
                            r = x
                        x = F.relu(v + r)
                        x = x if yn in fl else fq(x, sc[yn], 255)
                feats.append(x)
            cat = torch.cat(feats, 1)
            g = d.fg(torch.from_numpy(z["goal"][i:i + 1])).float()
            cat = torch.cat((cat, g[:, :, None, None].expand(-1, -1, 12, 20)), 1)
            W1 = d.conv1.weight.detach().float()
            if "dc1" not in fl:
                cs = np.concatenate([np.full(512, sc["d.l4.1.y"]), np.full(512, sc["s.l4.1.y"])])
                Wq = qm.c1_Wq.reshape(512, 5, 5, 1024).transpose(0, 3, 1, 2) * qm.c1_sA.astype(np.float64)[:, None, None, None]
                W1 = torch.cat([T(Wq / cs[None, :, None, None]), W1[:, 1024:]], 1)
            y = F.relu(F.conv2d(cat, W1, d.conv1.bias.detach().float(), padding=1))
            y = y if "dc1" in fl else fq(y, sc["dc1"], 65535)
            W2 = d.conv2.weight.detach().float()
            if "dc2" not in fl:
                W2 = T(qm.c2_Wq.reshape(256, 3, 3, 512).transpose(0, 3, 1, 2) * (qm.c2_sA.astype(np.float64) / sc["dc1"])[:, None, None, None])
            y = F.relu(F.conv2d(y, W2, d.conv2.bias.detach().float()))
            y = y if "dc2" in fl else fq(y, sc["dc2"], 65535)
            y = y.permute(0, 2, 3, 1).reshape(1, -1)                        # NHWC flatten (fc1 columns permuted)
            def lin(nm, x, sin, sout, relu=True):
                p = qm.fc[nm]
                lmod = getattr(d, nm)
                if nm in fl:
                    Wf = lmod.weight.detach().float()
                    if nm == "fc1":
                        Wf = Wf.reshape(1024, 256, 8, 16).permute(0, 2, 3, 1).reshape(1024, -1)
                else:
                    Wf = T(p["Wq"] * (p["sA"].astype(np.float64) / sc[sin])[:, None])
                o = F.linear(x, Wf, lmod.bias.detach().float())
                if relu:
                    o = F.relu(o)
                    o = o if (nm in fl or sout is None) else fq(o, sc[sout], 65535)
                return o
            f = lin("fc1", y, "dc2", "f")
            x2 = lin("fc2", f, "f", "x2")
            kp = lin("fc3", x2, "x2", None, relu=False)
            kps.append(kp.numpy().reshape(5, 3))
        kp = np.stack(kps)
        e = np.linalg.norm(kp - z["ref_kp"][idx], axis=-1)
        return float(100 * e.mean()), float(100 * e.max(1).max())
    groups = {"inputs": {"in"}, "stems": {f"{e}.stem" for e in Q.ENC}}
    for li, _, _ in Q.LAYERS:
        for e in Q.ENC:
            groups[f"{e}.layer{li}"] = {f"{e}.l{li}.{bi}.{t}" for bi in (0, 1) for t in ("h", "y")}
    groups["dec_conv"] = {"dc1", "dc2"}
    groups["dec_fc"] = {"fc1", "fc2", "fc3"}
    groups["depth_encoder"] = {"in", "d.stem"} | {n for k, v in list(groups.items()) if k.startswith("d.") for n in v}
    groups["sem_encoder"] = {"s.stem"} | {n for k, v in list(groups.items()) if k.startswith("s.") for n in v}
    allg = set().union(*groups.values())
    base = run(set())
    print(json.dumps({"fakequant_all": True, "wp_mean_cm": base[0], "wp_max_cm": base[1]}), flush=True)
    print(json.dumps({"fp32_all": True, "wp_mean_cm": run(allg)[0]}), flush=True)
    for g, L in groups.items():
        r = run(L)
        print(json.dumps({"fp32_group": g, "wp_mean_cm": r[0], "wp_max_cm": r[1], "delta_mean_cm": r[0] - base[0]}), flush=True)

if __name__ == "__main__":
    main()
