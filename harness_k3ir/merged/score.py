"""Accuracy of merged-build board outputs (fetched to /scratch2/dima/k3_merged/work/board_out) with the parent studies'
scorers: SmolVLA chunk_summary.py, student idx-8 action error (kernopt acc.py rule), DA-V2 / CLIPSeg img_acc.py,
YOLO yolo_acc16.py, ViNT vint_acc.py.   python score.py KIND PATH [STEPS]"""
import json, subprocess, sys
import numpy as np
PY = "/scratch/dima/claude_mb/env311/bin/python"
S = "/scratch2/dima/k3_fp16/scripts"; P = "/scratch2/dima/mb_k3_ports/work"
k, f = sys.argv[1], sys.argv[2]
def run(cmd): return subprocess.run(cmd, capture_output=True, text=True).stdout
if k == "svla":
    out = run([PY, "/scratch2/dima/k3_merged/modelblaster/harness_k3ir/chunk_summary.py", "/scratch2/dima/smolvla_gate/results/i8/w/obs",
               "/scratch2/dima/smolvla_gate/runs_aws/rb-sg-2/U2/stats.json", f"k3={f}"])
    d = json.loads(out)["k3"]
    print(json.dumps({x: d[x] for x in ("n", "maxerr_first10_median", "maxerr_first10_p95", "maxerr_first10_max", "cos_min")}))
elif k == "dlm":
    st = int(sys.argv[3])
    nm = json.load(open(f"{P}/dlm/norm.json")); sc, off = np.array(nm["a_scale"]), np.array(nm["a_off"])
    ref = np.fromfile(f"{P}/dlm/ref_{st}.bin", np.float32).reshape(-1, 16, 12)
    a = np.fromfile(f, np.float32).reshape(-1, 16, 12)
    e = np.abs((a - off) / sc - (ref - off) / sc); e8 = e[:, 8]
    print(json.dumps({"n": len(a), "idx8_maxerr_median": round(float(np.median(e8.max(1))), 5),
                      "idx8_maxerr_max": round(float(e8.max()), 5), "chunk_maxerr_max": round(float(e.max()), 5)}))
elif k in ("da2", "clip"):
    print(run([PY, f"{S}/img_acc.py", k, f]).strip())
elif k == "vint":
    print(run([PY, f"{S}/vint_acc.py", f]).strip())
elif k == "yolo":
    lst = sys.argv[3]
    print(run([PY, f"{S}/yolo_acc16.py", "--images", lst, "--bin", f"k3={f}", "--json", f + ".acc.json"]).strip()[-600:])
