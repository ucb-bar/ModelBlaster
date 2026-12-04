"""A17 for the K3 static int8 path (k3_m5, Q481): COCO val2017 first 500 (A11 pipeline), every image through the k3ir
host build's reference kernels (kern_s8_ref.c = the bit-exact golden of the board kernels: board --check 0 and
golden SAME), outputs dequantised with the IR's scales, mAP by the A11 coco_eval.py; also counts images where the
k3ir output differs from the A21 walker (a21lib) on the same quantised input.
    python s8_a17.py NET [N_IMAGES]"""
import json, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, "/scratch/dima/vsros_sweep_a21/scripts")
import a21lib as L
NET = sys.argv[1]; NI = int(sys.argv[2]) if len(sys.argv) > 2 else 500
S = {"yolov8_nano_sc": 128, "yolov8_nano": 160, "yolov8_nano_se": 192, "yolov8_nano_sf": 224, "yolov8_nano_sh": 320}[NET]
FP = {"yolov8_nano_sc": 12.52, "yolov8_nano": 16.98, "yolov8_nano_se": 20.92, "yolov8_nano_sf": 24.37, "yolov8_nano_sh": 31.63}[NET]
Y11 = "/scratch2/dima/vsros_sweep/a11_yolo"; PYV = "/scratch2/dima/k3_rt/venv/bin/python"
K3 = "/scratch2/dima/k3_m5/modelblaster/harness_k3ir/build/k3ir_host"; P = f"/scratch2/dima/k3_m5/plans_s8/{NET}/s8"
g, W = L.load_ir(f"/scratch/dima/vsros_sweep_a21/build/k1/{NET}/int8")
X = np.load(f"{Y11}/out/x{S}.npz")["x"][:NI]
tmp = tempfile.mkdtemp(prefix="s8a17_", dir="/scratch2/dima/k3_m5/acc")
Y, ndiff = [], 0
for i in range(len(X)):
    xq = L.quant_input(g, np.asarray(X[i:i + 1], np.float32).reshape(1, *X.shape[-3:]))
    xq.astype(np.int8).tofile(f"{tmp}/in.bin")
    subprocess.run([K3, "run", P + ".plan", P + ".wblob", P + ".cblob", "--in", f"{tmp}/in.bin", "--iters", "1", "--warm", "0",
                    "--out", f"{tmp}/out.bin"], check=True, capture_output=True)
    o = np.fromfile(f"{tmp}/out.bin", np.int8)
    A = {}; off = 0
    for t in g["output"]["tensors"]:
        n = int(np.prod(g["tensors"][t]["shape"])); A[t] = o[off:off + n].reshape(1, -1); off += n
    if i < 16:     # cross-check against the A21 walker on the same quantised input
        ref = L.exec_ops(g, W, g["ops"], {g["input"]["tensor"]: xq}, keep=False)
        ndiff += sum(int(not np.array_equal(ref[t].reshape(-1), A[t].reshape(-1))) for t in g["output"]["tensors"])
    Y.append(np.concatenate([a.reshape(1, -1) for a in L.outputs(g, A)], 1))
Y = np.concatenate(Y).astype(np.float32)
raw = f"{tmp}/raw.npz"; np.savez(raw, y=Y)
r = subprocess.run([PYV, "-I", f"{Y11}/scripts/coco_eval.py", f"{Y11}/data/coco_val2017_500/annotations/instances_val2017.json",
                    f"{Y11}/out/x{S}.npz", str(S), raw], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="8"))
line = [l for l in r.stdout.splitlines() if l.startswith("A11MAP")]
m = json.loads(line[0][7:]) if line else {"err": r.stdout[-500:] + r.stderr[-1500:]}
res = {"net": NET, "images": len(X), "mAP50_95": 100 * m.get("mAP50_95", float("nan")), "mAP50": 100 * m.get("mAP50", float("nan")),
       "fp32": FP, "bar": FP - 1.0, "walker_diff_outputs_first16": ndiff, "path": "k3ir host kern_s8_ref (bit-exact golden of the K3 s8 kernels)"}
res["pass"] = bool(res["mAP50_95"] >= res["bar"])
os.remove(raw); os.remove(f"{tmp}/in.bin"); os.remove(f"{tmp}/out.bin"); os.rmdir(tmp)
json.dump(res, open(f"/scratch2/dima/k3_m5/acc/a17_s8_{NET}.json", "w"), indent=1)
print(json.dumps(res))
