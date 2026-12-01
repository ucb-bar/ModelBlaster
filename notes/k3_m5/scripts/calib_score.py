"""Score one calibration candidate IR on the A17 YOLO metric (A21 tasks.yolo_score: 500 COCO images, A11 pipeline; the
a21lib walker = bit-exact with the k3ir s8 reference).  python calib_score.py NET POLICY"""
import json, os, sys
os.environ.setdefault("A21_RAW_DIR", "/scratch2/dima/k3_m5/calib/raw")
sys.path.insert(0, "/scratch/dima/vsros_sweep_a21/scripts")
import a21lib as L, tasks as T
net, pol = sys.argv[1], sys.argv[2]
d = f"/scratch2/dima/k3_m5/calib/{net}/{pol}" if pol != "max" else f"/scratch/dima/vsros_sweep_a21/build/k1/{net}/int8"
g, W = L.load_ir(d)
s = T.yolo_score(g, W, net, f"calib_{pol}")
s.pop("raw", None); s.update(net=net, policy=pol, ir=d)
json.dump(s, open(f"/scratch2/dima/k3_m5/calib/score_{net}_{pol}.json", "w"), indent=1)
print(json.dumps(s))
