"""prof252.py: QNN 2.52 (onnxruntime-qnn 2.8.0 EP) timing + profiling of one ONNX model, burst.
  python3 prof252.py MODEL.onnx TAG [--prof off|basic|detailed|optrace] [--n N] [--warm W] [--fp16 1] [--json 1]
Writes prof/TAG_<level>.csv (EP profiling CSV) and prints RESULT lines (host wall per inference)."""
import argparse, os, sys, time
import numpy as np
import onnxruntime as ort
import onnxruntime_qnn as oq
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("tag")
ap.add_argument("--prof", default="off"); ap.add_argument("--n", type=int, default=50)
ap.add_argument("--warm", type=int, default=5); ap.add_argument("--fp16", type=int, default=1)
ap.add_argument("--json", type=int, default=0); ap.add_argument("--cpu", type=int, default=3)
ap.add_argument("--qopt", action="append", default=[]); ap.add_argument("--inp", default=None)
ap.add_argument("--ctx", default=None)
a = ap.parse_args()
os.sched_setaffinity(0, {a.cpu})
os.makedirs("prof", exist_ok=True)
ort.register_execution_provider_library("QNNExecutionProvider", oq.get_library_path())
devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
dev = [d for d in devs if "NPU" in str(d.device.type)] or devs
so = ort.SessionOptions(); so.log_severity_level = 3; so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
opts = {"backend_path": oq.get_qnn_htp_path(), "htp_performance_mode": "burst",
        "enable_htp_fp16_precision": "1" if a.fp16 else "0", "htp_graph_finalization_optimization_mode": "3"}
if a.prof != "off":
    opts["profiling_level"] = a.prof; opts["profiling_file_path"] = "prof/%s_%s.csv" % (a.tag, a.prof)
if a.json:
    os.makedirs("json/" + a.tag, exist_ok=True)
    opts["dump_json_qnn_graph"] = "1"; opts["json_qnn_graph_dir"] = "json/" + a.tag
for kv in a.qopt:
    k, v = kv.split("=", 1); opts[k] = v
so.add_provider_for_devices(dev[:1], opts)
model = a.model
if a.ctx:
    if os.path.exists(a.ctx): model = a.ctx
    else:
        so.add_session_config_entry("ep.context_enable", "1"); so.add_session_config_entry("ep.context_file_path", a.ctx)
        so.add_session_config_entry("ep.context_embed_mode", "0")
t0 = time.perf_counter()
s = ort.InferenceSession(model, sess_options=so)
print("RESULT load_ms=%.1f opts=%s" % ((time.perf_counter() - t0) * 1e3, opts), flush=True)
dt = {"tensor(bool)": np.bool_, "tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(uint8)": np.uint8}
raw = np.fromfile(a.inp, dtype=np.uint8) if a.inp else None
feeds, off = {}, 0
for i in s.get_inputs():
    shp = [d if isinstance(d, int) else 1 for d in i.shape]; t = dt[i.type]
    nb = int(np.prod(shp)) * np.dtype(t).itemsize
    if raw is not None and off + nb <= raw.size: feeds[i.name] = raw[off:off + nb].view(t).reshape(shp).copy()
    else: feeds[i.name] = (np.random.RandomState(0).rand(*shp) if t == np.float32 else np.zeros(shp)).astype(t)
    off += nb
b = s.io_binding()
for k, v in feeds.items(): b.bind_ortvalue_input(k, ort.OrtValue.ortvalue_from_numpy(v))
for o in s.get_outputs(): b.bind_output(o.name, "cpu")
for _ in range(a.warm): s.run_with_iobinding(b)
ts = []
for _ in range(a.n):
    t0 = time.perf_counter(); s.run_with_iobinding(b); ts.append((time.perf_counter() - t0) * 1e3)
ts = np.array(ts)
print("RESULT %s prof=%s n=%d median_ms=%.4f p10=%.4f p90=%.4f min=%.4f" % (a.tag, a.prof, a.n, np.median(ts), np.percentile(ts, 10), np.percentile(ts, 90), ts.min()), flush=True)
