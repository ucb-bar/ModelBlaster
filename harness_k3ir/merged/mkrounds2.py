"""Phase 2 rounds: 1-core latency (merged best flags, parents' best flags with parent binaries), student 3/5-step
actions, accuracy output runs at each build's best configuration, byte-comparison runs at the parents' configurations."""
import json, os, sys
sys.path.insert(0, "/scratch2/dima/k3_merged/scripts")
lat = json.load(open("/scratch2/dima/k3_merged/work/lat.json"))
A8, X8, A1, X1, X4 = "--cpus 8-15 --backend a100", "--cpus 0-7 --backend x100", "--cpus 8 --backend a100", "--cpus 0 --backend x100", "--cpus 0-3 --backend x100"
H = "--cpus 0-7 --backend x100 --cpus2 8-15 --place-graphs vision=1"
CF = {"8A": A8, "8X": X8, "1A": A1, "1X": X1, "4X": X4, "H": H}
KO = {"svla": "--pool 1 --fuse-rowq --attn 5", "dlm": "--pool 1 --fuse-rowq --attn 1", "da2": "--pool 1 --fuse-rowq --attn 6",
      "clip": "--attn 6", "yolo": "", "vint": ""}
def unslug(s):
    if s == "def": return ""
    out = []
    for tok in ("pool1", "fuse-rowq", "attn"):
        pass
    s2 = s.replace("pool1", "--pool 1 ").replace("fuse-rowq", "--fuse-rowq ")
    import re
    s2 = re.sub(r"attn(\d)", r"--attn \1 ", s2)
    return " ".join(s2.split())
best = {}
for t, v in lat.items():
    p = t.split("_")
    if p[0] != "L": continue
    m, b, cfg, fl = p[1], p[2], p[3], "_".join(p[4:])
    for k in ((m, b, cfg), (m, b, "*")):
        if k not in best or v[-1] < best[k][0]: best[k] = (v[-1], fl, cfg)
EST1 = {"svla": 5.5, "da2": 4.2, "clip": 4.4, "yolo": 6.0, "vint": 0.2, "dlm": 9}
runs = []
def add(est, kind, tag, b, cfg, fl, it, binary=""):
    runs.append((est, f'./r.sh {kind} {tag} {b} "{CF[cfg]}" "{fl}" {it} {binary}'.rstrip()))
builds = sorted({(k[0], k[1]) for k in best})
for m, b in builds:
    e, fl, cfg = best[(m, b, "*")]
    f = unslug(fl)
    kind = "dlm10" if m == "dlm" else m
    i8 = b.startswith("int8") or b.startswith("i8")
    it = 1
    for c in ("1A", "1X"):
        est = EST1[m] * (2 if m != "dlm" else 1) * (0.5 if i8 or b.startswith("mix") else 1) + 3
        add(est, kind, f"L_{m}_{b}_{c}_{fl}", b, c, f, it)
        par = "k3ir_kernopt" if i8 else "k3ir_fp16"
        pf = KO[m] if i8 else ""
        add(est, kind, f"R_{m}_{b}_{c}_{par[5:]}", b, c, pf, it, par)
    if m == "dlm":   # 3 / 5-step actions on the best config, merged and parent
        for n in (3, 5):
            add(5, f"dlm{n}", f"S_{m}_{b}_{cfg}_{fl}_n{n}", b, cfg, f, 3)
            par = "k3ir_kernopt" if i8 else "k3ir_fp16"
            add(5, f"dlm{n}", f"S_{m}_{b}_{cfg}_{par[5:]}_n{n}", b, cfg, KO[m] if i8 else "", 3, par)
    # accuracy outputs at the best configuration
    if m == "svla":
        add(100, "svlaacc", f"A_{m}_{b}_{cfg}_{fl}", b, cfg, f, 1)
    elif m in ("da2", "yolo", "vint"):
        add(40 if m != "yolo" else 90, m + "acc", f"A_{m}_{b}_{cfg}_{fl}", b, cfg, f, 1)
# SmolVLA byte-comparison runs at the parents' accuracy configurations (flags of the parent)
for b, cfg, fl in (("f16", "8X", ""), ("mixdef", "8X", ""), ("mixall", "8A", ""), ("i8all", "H", KO["svla"])):
    add(100, "svlaacc", f"B_svla_{b}_{cfg}", b, cfg, fl, 1)
# repeat of an outlier
add(10, "svla", "R_svla_i8def_8A_kernopt_rep", "i8def", "8A", KO["svla"], 3, "k3ir_kernopt")
add(10, "svla", "L_svla_i8def_8A_pool1fuse-rowqattn5_rep", "i8def", "8A", KO["svla"], 3)
out = sys.argv[1]
rounds, cur, t = [], [], 0
for est, line in runs:
    if cur and t + est > 150: rounds.append(cur); cur, t = [], 0
    cur.append(line); t += est
if cur: rounds.append(cur)
for i, r in enumerate(rounds): open(f"{out}/q_{i:02d}.sh", "w").write("\n".join(r) + "\n")
print(len(runs), "runs", len(rounds), "rounds")
for k in sorted(best):
    if k[2] == "*": print(k, best[k])
