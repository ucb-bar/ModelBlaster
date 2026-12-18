#!/usr/bin/env python3
"""Port a model to one ModelBlaster backend and write a JSON report (no board needed).

  mb_port.py MODEL --backend {ref,k3_x100,k3_a100,neon_a78,htp,adreno} [--numerics fp16|fp32|w8a8|mixed]
             [--variant default|f16hmx] [--flag K=V ...] [--dim NAME=V ...] [--out DIR] [--no-emulate]
             [--board-job] [--policy JSON]

MODEL: a registered models/NAME, a KernelBench-style .py (class Model, get_inputs) or an .onnx (onnx2torch).

Steps (each recorded in the report, the first failure stops it):
  1. compile   extract_graph.py -> f16_ir.py -> pack_ir.py for the chosen numerics (tools/mbtool/irgen.py)
  2. golden    the fp32 torch output of the sample input (io.npz) vs ModelBlaster's host reference run of the same
               plan (harness_k3ir k3ir_host, kern_ref.c: the numerics model of every backend's exact kinds)
  3. backend   K3 / NEON: the backend's kernels emulated (Spike + IME extension / qemu-aarch64) with --check (exact
               kinds compared byte for byte with the reference C) and the output vs fp32 and vs the reference;
               HTP / Adreno: the board runtimes' preparation on x86 (placement, op tables, arena), no numerics
  4. report    per-op placement and fallbacks, numerics flags, accuracy (rel-L2, cosine, max abs), per-op roofline
               estimates from the repo's measured peaks, memory (plan blobs, HTP arena, host peak RSS), manifest
Board measurement: --board-job writes an arbiter job file next to the report (and prints the submit command); it is
never submitted by this tool. After the job ran: mb_port.py --ingest REPORT_DIR adds the board latency, the board
--check result, the board output vs fp32 / the reference and per-op board times to report.json. Generated files go to --out (default $MB_TOOLING_OUT/port/...), never the repo."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mbtool import backends as B  # noqa: E402
from mbtool import env, frontends, irgen, manifest, metrics, roofline  # noqa: E402
from mbtool import plan as planmod  # noqa: E402

OUT = os.environ.get("MB_TOOLING_OUT", "/tmp/mb_tooling_out")
# numerics tolerance of the reference run vs fp32 (a sanity bar for the report's verdict, not a model acceptance bar)
TOL = {"fp32": 1e-4, "fp16": 1e-2, "w8a8": 5e-2, "mixed": 5e-2}


def host_reference(prefix: str, inp: str, outp: str) -> dict:
    binary, why = env.ensure_build("k3ir_host")
    if binary is None:
        return {"ok": False, "skipped": why}
    P = planmod.load(prefix)
    r = subprocess.run([str(binary), "run", *P.files(), "--in", inp, "--iters", "1", "--warm", "0", "--out", outp],
                       capture_output=True, text=True, env=env.child_env())
    m = re.search(r"vmhwm_kb=(\d+)", r.stdout)
    res = {"ok": r.returncode == 0, "host_peak_rss_kb": int(m.group(1)) if m else None}
    if res["ok"]:
        res["outputs"] = P.read_outputs(outp)
    else:
        res["log_tail"] = (r.stdout + r.stderr)[-1500:]
    return res


def ingest(d: str) -> int:
    """read a finished board job's results (out/board/result) back into report.json"""
    import numpy as np  # noqa: PLC0415
    d = Path(d)
    rep = json.loads((d / "report.json").read_text())
    res = d / "board" / "result"
    P = planmod.load(rep["compile"]["plan"])
    golden = irgen.golden_of(d)
    b = {"result_dir": str(res)}
    for f, key in (("run_check.log", "check"), ("run_time.log", "time"), ("run_prof.log", "prof")):
        p = res / f
        b[key + "_log"] = p.read_text(errors="replace")[-4000:] if p.exists() else None
    t = b.get("time_log") or ""
    m = re.search(r"RESULT wall_ms_median=([\d.]+)(?: p99=([\d.]+))?", t)
    if m:
        rep["latency"]["measured"] = {"wall_ms_median": float(m.group(1)),
                                      "p99_ms": float(m.group(2)) if m.group(2) else None, "source": "board (arbiter job)"}
    m = re.search(r"check_mismatches=(\d+)", b.get("check_log") or "")
    rep["accuracy"]["board_check_mismatches"] = int(m.group(1)) if m else None
    if (res / "out.bin").exists():
        y = np.concatenate([x.ravel() for x in P.read_outputs(str(res / "out.bin"))])
        rep["accuracy"]["board_vs_fp32"] = metrics.compare(y, golden)
        if (d / "ref_out.bin").exists():
            yr = np.concatenate([x.ravel() for x in P.read_outputs(str(d / "ref_out.bin"))])
            rep["accuracy"]["board_vs_reference"] = metrics.compare(y, yr)
    prof = {}
    for m in re.finditer(r"^PROFOP \S+ (\d+) \S+ \S+ ([\d.]+)", b.get("prof_log") or "", re.M):
        prof[int(m.group(1))] = float(m.group(2)) * 1e3
    for m in re.finditer(r"^PROF_OP \S+ (\d+) \S+ impl=\d+ f16=\d+ us=([\d.]+)", b.get("prof_log") or "", re.M):
        prof[int(m.group(1))] = float(m.group(2))
    for o in rep.get("ops", []):
        if o["i"] in prof:
            o["board_us"] = prof[o["i"]]
    rep["board"] = {k: v for k, v in b.items() if not k.endswith("_log")}
    (d / "report.json").write_text(json.dumps(rep, indent=1))
    print(f"ingested {res}: latency {rep['latency'].get('measured')}, check {rep['accuracy'].get('board_check_mismatches')}, "
          f"vs fp32 {rep['accuracy'].get('board_vs_fp32', {}).get('rel_l2')}")
    return 0


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--ingest":
        return ingest(sys.argv[2])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--backend", required=True, choices=list(B.BACKENDS))
    ap.add_argument("--numerics", default="fp16", choices=irgen.VARIANTS)
    ap.add_argument("--variant", default="f16hmx", choices=list(B.HTP_VARIANTS), help="htp flag set")
    ap.add_argument("--flag", action="append", default=[], help="K=V runtime flag (environment) for the backend")
    ap.add_argument("--dim", action="append", default=[], help="ONNX dynamic dimension NAME=V")
    ap.add_argument("--policy", help="int8-mixed policy JSON (w8a8 / mixed; default: the model's or irgen.W8A8_POLICY)")
    ap.add_argument("--out")
    ap.add_argument("--no-emulate", action="store_true", help="skip the Spike / qemu numerics run")
    ap.add_argument("--board-job", action="store_true", help="also write an arbiter job file (not submitted)")
    a = ap.parse_args()

    name = Path(a.model).stem
    out = Path(a.out or Path(OUT) / "port" / f"{name}_{a.backend}_{a.numerics}")
    out.mkdir(parents=True, exist_ok=True)
    flags = dict(kv.split("=", 1) for kv in a.flag)
    if a.backend == "htp":
        flags = dict(B.HTP_VARIANTS[a.variant], **flags)
    rep = {"model": a.model, "backend": a.backend, "numerics": a.numerics, "runtime_flags": flags,
           "numerics_flags": {"variant": a.numerics, "policy": json.loads(a.policy) if a.policy else
                              (irgen.W8A8_POLICY if a.numerics in ("w8a8", "mixed") else None),
                              "htp_variant": a.variant if a.backend == "htp" else None}}
    t0 = time.time()
    bench = frontends.bench_for(a.model, str(out), dict(kv.split("=", 1) for kv in a.dim))
    c = irgen.compile_bench(bench, str(out), a.numerics, policy=json.loads(a.policy) if a.policy else None)
    rep["compile"] = {"ok": c["ok"], "seconds": round(time.time() - t0, 1), "stage": c.get("stage"),
                      "plan": c.get("prefix"), "ir": c.get("ir"), "log": str(out / "compile.log")}
    if not c["ok"]:
        rep["compile"]["error"] = c.get("error")
        return finish(rep, out, {}, [])
    prefix, inp, golden = c["prefix"], c["input"], c["golden"]
    P = planmod.load(prefix)

    # 2. host reference vs fp32
    ref = host_reference(prefix, inp, str(out / "ref_out.bin"))
    acc = {}
    if ref.get("ok"):
        yref = _cat(ref["outputs"])
        acc["reference_vs_fp32"] = metrics.compare(yref, golden)
        acc["reference_vs_fp32"]["tolerance_rel_l2"] = TOL[a.numerics]
        acc["reference_vs_ir_walk"] = metrics.compare(yref, c["walk"])     # C reference vs the python walk of the IR
    else:
        acc["reference_vs_fp32"] = {"error": ref.get("log_tail") or ref.get("skipped")}
        yref = None

    # 3. backend placement (+ numerics where emulated)
    ok, why = B.available(a.backend)
    pl = {}
    if not ok:
        pl = {"ok": False, "skipped": why}
    elif B.BACKENDS[a.backend]["exec"] == "dry" or a.backend == "ref":
        pl = B.placement(a.backend, prefix, flags=flags)
        acc["backend"] = {"note": "no host numerics for this backend: the board run (--board-job) gives them"} \
            if a.backend != "ref" else {"note": "the reference itself"}
    elif a.no_emulate:
        pl = {"ok": False, "skipped": "--no-emulate"}
    else:
        r = B.run(a.backend, prefix, inp, str(out / "backend_out.bin"), check=True, prof=True, flags=flags)
        pl = r
        if r.get("ok"):
            yb = _cat(r["outputs"])
            acc["backend_vs_fp32"] = metrics.compare(yb, golden)
            if yref is not None:
                acc["backend_vs_reference"] = metrics.compare(yb, yref)
            acc["check_mismatches"] = r.get("check_mismatches")
            acc["check_lines"] = r.get("check_lines")
            acc["emulator"] = B.BACKENDS[a.backend]["exec"]
        else:
            acc["backend"] = {"error": r.get("log_tail") or r.get("error")}
    rep["accuracy"] = acc

    # 4. per-op table
    pk = roofline.peaks()
    ops = []
    byop = {o["i"]: o for o in pl.get("ops", [])}
    tot = 0.0
    for o in P.ops:
        cst = planmod.op_cost(P, o)
        po = byop.get(o.i, {})
        mac = po.get("macs") or cst["macs"]
        byt = po.get("bytes") or cst["bytes"]
        place = po.get("place", "unknown")
        est = roofline.estimate_us(a.backend, o.kname, mac, byt, pk) if place in ("kernel",) else None
        tot += est or 0.0
        ops.append({"i": o.i, "name": o.name, "kind": o.kname, "place": place, "impl": po.get("impl"),
                    "macs": mac, "bytes": byt, "est_us": None if est is None else round(est, 3),
                    "emu_us": po.get("emu_us"), "shapes": P.op_shape(o)})
    rep["placement"] = {"ok": pl.get("ok", False), "source": B.BACKENDS[a.backend]["exec"],
                        "summary": B.summarize(pl.get("ops", [])) if pl.get("ok") else None,
                        "skipped": pl.get("skipped"), "error": None if pl.get("ok") else pl.get("log_tail"),
                        "prepare_lines": pl.get("prepare_lines")}
    rep["fallbacks"] = [{"i": x["i"], "name": x["name"], "kind": x["kind"], "macs": x["macs"]} for x in ops
                        if x["place"] == "fallback" and x["kind"] != "view"]
    rep["latency"] = {"basis": "roofline lower bound per NPU/GPU/vector op from measured peaks; CPU-fallback ops and "
                               "dispatch overheads are not included; emu_us (emulator time) is not board time",
                      "peaks": pk.get(a.backend), "kernel_ops_estimate_us": round(tot, 2) if pk.get(a.backend) else None,
                      "measured": None}
    mem = planmod.memory(P)
    if pl.get("arena_bytes"):
        mem["htp_arena_bytes"] = pl["arena_bytes"]
    mem["host_reference_peak_rss_kb"] = ref.get("host_peak_rss_kb")
    rep["memory"] = mem
    files = {"model": a.model if os.path.isfile(a.model) else None, "bench": bench if os.path.isfile(bench) else None,
             "input": inp, "plan": prefix + ".plan", "wblob": prefix + ".wblob", "cblob": prefix + ".cblob",
             "io_npz": str(Path(c["ir"]) / "io.npz")}
    jobs = []
    if a.board_job:
        from mbtool import board  # noqa: PLC0415
        jobs = board.write_job(a.backend, prefix, inp, out, flags, name)
    return finish(rep, out, files, ops, jobs)


def _cat(arrs):
    import numpy as np  # noqa: PLC0415
    return np.concatenate([x.ravel() for x in arrs]) if arrs else np.zeros(0)


def finish(rep, out, files, ops, jobs=()) -> int:
    rep["ops"] = ops
    rep["manifest"] = manifest.build(files, sys.argv, rep.get("runtime_flags"))
    if jobs:
        rep["board_jobs"] = jobs
    acc = rep.get("accuracy", {})
    rv = acc.get("reference_vs_fp32", {})
    verdict = []
    if not rep["compile"]["ok"]:
        verdict.append(f"REFUSED at {rep['compile']['stage']}")
    else:
        if rv.get("rel_l2") is not None:
            verdict.append("reference " + ("ok" if rv["rel_l2"] <= rv["tolerance_rel_l2"] and not rv["nonfinite"] else "OFF")
                           + f" (rel-L2 {rv['rel_l2']:.2e}, cos {rv['cosine']:.6f})")
        if acc.get("check_mismatches") is not None:
            verdict.append(f"--check mismatches {acc['check_mismatches']}")
        if acc.get("backend_vs_reference"):
            bv = acc["backend_vs_reference"]
            verdict.append(f"backend vs reference rel-L2 {bv['rel_l2']:.2e} max_abs {bv['max_abs']:.2e}"
                           + (f" NONFINITE {bv['nonfinite']}" if bv["nonfinite"] else ""))
        s = (rep.get("placement") or {}).get("summary")
        if s:
            verdict.append(f"{s['kernel']} kernel / {s['fused']} fused / {s['fallback']} CPU-fallback ops"
                           + (f" ({', '.join(f'{k} x{n}' for k, n in s['fallback_kinds'].items())})" if s["fallback_kinds"] else ""))
        elif rep.get("placement", {}).get("skipped"):
            verdict.append(f"placement skipped: {rep['placement']['skipped']}")
    rep["verdict"] = "; ".join(verdict)
    p = Path(out) / "report.json"
    p.write_text(json.dumps(rep, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    print(f"{rep['model']} -> {rep['backend']} [{rep['numerics']}]: {rep['verdict']}")
    print(f"report: {p}")
    for j in jobs:
        print(f"board job written (not submitted): {j['file']}\n  submit with: {j['submit']}")
    return 0 if rep["compile"]["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
