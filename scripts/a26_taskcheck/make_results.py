#!/usr/bin/env python3
"""A26: results table (markdown rows) from results/<model>.json (score.py) and work/host_scores.jsonl.
  make_results.py > table.md"""
import json
import os

A26 = "/scratch/dima/vsros_sweep_a26"
ORDER = ["dronet", "dronet_se", "dronet_sb", "dronet_sc", "dronet_sd", "dronet_sf", "dronet_sg", "mlp_control_sa",
         "mlp_control_sb", "mlp_control_sf", "mlp_control", "mlp_control_sd", "yolov8_nano", "yolov8_nano_sc",
         "yolov8_nano_se", "yolov8_nano_sf", "yolov8_nano_sh", "yolov8_nano_se.mixed", "yolov8_nano_sf.mixed",
         "yolov8_nano_sh.mixed", "fastdepth.mixed"]
BUILD = {"dronet": "int8 per-tensor (A8), trained", "dronet_se": "int8 per-tensor (A8), trained",
         "mlp_control": "fp32 (A13a)", "mlp_control_sd": "fp32 (A13a)",
         "yolov8_nano": "int8 per-channel (A24)", "yolov8_nano_sc": "int8 per-channel (A24)",
         "yolov8_nano_se": "int8 per-channel (not in cells, A25)", "yolov8_nano_sf": "int8 per-channel (not in cells, A25)",
         "yolov8_nano_sh": "int8 per-channel (not in cells, A25)",
         "yolov8_nano_se.mixed": "mixed int8/fp16 (A25 cells)", "yolov8_nano_sf.mixed": "mixed int8/fp16 (A25 cells)",
         "yolov8_nano_sh.mixed": "mixed int8/fp16 (A25 cells)", "fastdepth.mixed": "mixed int8/fp16, 224 (A25 cells)"}
for m in ("dronet_sb", "dronet_sc", "dronet_sd", "dronet_sf", "dronet_sg"):
    BUILD[m] = "int8 per-tensor (A8), seeded"
for m in ("mlp_control_sa", "mlp_control_sb", "mlp_control_sf"):
    BUILD[m] = "int8 (A11 real calib), seeded"
SUBSET = {"dronet": "500 IDSIA 011/012", "dronet_se": "500 IDSIA 011/012", "mlp": "8 held + 1,600 (full)",
          "dronet_r": "200 IDSIA (A17 set, full)", "yolo": "50 COCO (every 10th of 500)"}


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, (list, tuple)):
        return " / ".join(fmt(x) for x in v)
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}"
    return str(v)


def sub(m):
    if m.startswith("fastdepth"):
        return "50 NYU val (linspace of 654), F2 chunks"
    if m.startswith("yolo"):
        return SUBSET["yolo"]
    if m.startswith("mlp"):
        return SUBSET["mlp"]
    if m in ("dronet", "dronet_se"):
        return SUBSET[m]
    return SUBSET["dronet_r"]


host = {}
p = f"{A26}/work/host_scores.jsonl"
if os.path.exists(p):
    for l in open(p):
        r = json.loads(l)
        host[r["model"]] = r
print("| build | kind | precision | subset | golden check max_abs_err (test input) | subset max_abs_err | subset mismatches "
      "(frac) | metric | fp32 (subset) | bar | int8 golden (host) | FireSim Gemmini | task | A26 (golden check + task) "
      "| max drift over check inputs (informational, not gating) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for m in ORDER:
    rp = f"{A26}/results/{m}.json"
    h = host.get(m, {})
    if os.path.exists(rp):
        r = json.load(open(rp))
        mm = f"{r['mismatches']} ({r['mismatch_frac']:.2e})"
        prob = f" ({r['n_integrity_problems']} integrity problems)" if r["n_integrity_problems"] else ""
        gc = r["golden_check"]
        print(f"| {m} | gemmini_q31 | {BUILD[m]} | {sub(m)} | {fmt(gc['max_abs_err'])} | {fmt(r['max_abs_err'])} | {mm} | "
              f"{r['metric']} | {fmt(r['fp32'])} | {fmt(r['bar'])} | {fmt(r['host_golden'])} | {fmt(r['firesim'])} | "
              f"{'pass' if r['task_pass'] else 'FAIL'} | **{'PASS' if r['passed'] else 'FAIL'}**{prob} | "
              f"{fmt(r['max_abs_err'])} ({'within' if r['passed_strict'] else 'above'} {r['gate_tol']}) |")
    else:
        print(f"| {m} | gemmini_q31 | {BUILD[m]} | {sub(m)} | pending | pending | pending | {h.get('metric', '-')} | "
              f"{fmt(h.get('fp32'))} | {fmt(h.get('bar'))} | {fmt(h.get('host_golden'))} | pending | pending | "
              f"{'(host ' + ('pass' if h.get('host_pass') else 'FAIL') + ')' if h else '-'} | pending | pending |")
