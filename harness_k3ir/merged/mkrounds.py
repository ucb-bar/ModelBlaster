"""Latency rounds for the merged-build study: 8-core flag variants on both clusters, then 1-core runs; parent-binary
reference runs at each parent's best configuration. Packs runs into round files of <= ~150 s estimated board time."""
import sys, os
A8, X8, A1, X1, X4 = "--cpus 8-15 --backend a100", "--cpus 0-7 --backend x100", "--cpus 8 --backend a100", "--cpus 0 --backend x100", "--cpus 0-3 --backend x100"
CF = {"8A": A8, "8X": X8, "1A": A1, "1X": X1, "4X": X4}
# prior latency estimates (ms per inference; svla per chunk, dlm per step) per build and config
EST = {
 ("da2", "int8"): dict(A1=2388, X1=1571, X8=397, A8=404), ("da2", "f16"): dict(A1=4168, X1=1839, X8=384, A8=572),
 ("da2", "mixed"): dict(A1=2491, X1=1488, X8=325, A8=384),
 ("clip", "int8"): dict(A1=1541, X1=1149, X8=421, A8=243), ("clip", "f16"): dict(A1=4354, X1=2797, X8=472, A8=580),
 ("clip", "mixed"): dict(A1=1573, X1=1064, X8=279, A8=239),
 ("yolo", "f16"): dict(A1=6036, X1=3038, X8=791, A8=1022), ("yolo", "mixed"): dict(A1=2161, X1=1459, X8=387, A8=403),
 ("yolo", "int8"): dict(A1=2527, X1=1606, X8=485, A8=650),
 **{("vint", b): dict(A1=160, X1=90, X8=80, A8=135) for b in ("f16", "mixed", "mixedt", "int8", "int8t")},
 ("svla", "f16"): dict(A1=5478, X1=3663, X8=597, A8=800), ("svla", "mixdef"): dict(A1=2389, X1=1638, X8=355, A8=399),
 ("svla", "mixall"): dict(A1=1439, X1=1080, X8=278, A8=286), ("svla", "i8def"): dict(A1=2196, X1=1885, X8=545, A8=488),
 ("svla", "i8fast"): dict(A1=1800, X1=1500, X8=450, A8=399), ("svla", "i8all"): dict(A1=1342, X1=1096, X8=351, A8=274),
 ("dlm", "int8"): dict(A1=6.4, X1=4.7, X4=3.3, X8=3.0, A8=4.0), ("dlm", "f16"): dict(A1=14.1, X1=9.5, X4=4.1, X8=3.1, A8=5.1),
 ("dlm", "mixed"): dict(A1=7.3, X1=4.8, X4=3.5, X8=3.2, A8=5.1),
}
KO = {"svla": "--pool 1 --fuse-rowq --attn 5", "dlm": "--pool 1 --fuse-rowq --attn 1", "da2": "--pool 1 --fuse-rowq --attn 6",
      "clip": "--attn 6", "yolo": "--pool 1 --fuse-rowq", "vint": "--pool 1 --fuse-rowq --attn 1"}
I8ATT = {"svla": 7, "da2": 6, "clip": 6, "vint": 6, "dlm": 1, "yolo": 0}
def variants(m, b):
    if b.startswith("int8") or b.startswith("i8"):
        return ["", KO[m]] + (["--pool 1 --fuse-rowq --attn 7"] if m == "svla" else [])
    v = ["", "--pool 1", "--pool 1 --attn 1"]
    if b.startswith("mix") and I8ATT[m] > 1: v.append(f"--pool 1 --attn {I8ATT[m]}")
    return v
runs = []   # (est_s, line)
def add(kind, tag, b, cfg, fl, it, est_s, binary=""):
    runs.append((est_s, f'./r.sh {kind} {tag} {b} "{CF[cfg]}" "{fl}" {it} {binary}'.rstrip()))
def slug(fl): return fl.replace("--", "").replace(" ", "") or "def"
phase = sys.argv[1]
for (m, b), e in EST.items():
    kind = {"dlm": "dlm10"}.get(m, m)
    reps = 640 if m == "dlm" else 1
    if phase == "p8":
        for cfg in ("8A", "8X") + (("4X",) if m == "dlm" else ()):
            for fl in variants(m, b):
                it = 3
                add(kind, f"L_{m}_{b}_{cfg}_{slug(fl)}", b, cfg, fl, it, e[cfg[1] + cfg[0]] * reps * (it + 1) / 1e3 + 2)
        # parent reference runs (each parent's binary, its own best flags) on 8 cores of both kinds
        par = "k3ir_kernopt" if (b.startswith("int8") or b.startswith("i8")) else "k3ir_fp16"
        pfl = KO[m] if par == "k3ir_kernopt" else ""
        if par == "k3ir_kernopt" and m in ("yolo", "vint"): pfl = ""
        for cfg in ("8A", "8X"):
            add(kind, f"R_{m}_{b}_{cfg}_{par[5:]}", b, cfg, pfl, 3, e[cfg[1] + cfg[0]] * reps * 4 / 1e3 + 2, par)
if phase == "p8":
    # SmolVLA graph-level two-cluster placement (vision on the A100 cluster, prefix + steps on the X100 cluster)
    H = "--cpus 0-7 --backend x100 --cpus2 8-15 --place-graphs vision=1"
    CF["H"] = H
    for b in ("f16", "mixdef", "mixall", "i8def", "i8fast", "i8all"):
        for fl in variants("svla", b):
            add("svla", f"L_svla_{b}_H_{slug(fl)}", b, "H", fl, 3, EST[("svla", b)]["X8"] * 4 / 1e3 + 2)
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
rounds, cur, t = [], [], 0
for est, line in runs:
    if cur and t + est > 150: rounds.append(cur); cur, t = [], 0
    cur.append(line); t += est
if cur: rounds.append(cur)
for i, r in enumerate(rounds):
    open(f"{out}/{phase}_{i:02d}.sh", "w").write("\n".join(r) + "\n")
print(len(runs), "runs in", len(rounds), "rounds")
