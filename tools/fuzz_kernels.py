#!/usr/bin/env python3
"""Shape-fuzz and regression tests of the ModelBlaster kernels, host only (no board).

  fuzz_kernels.py [--seed 1] [--n 3] [--full] [--jobs 6] [--backend B ...] [--only SUBSTR] [--out DIR]

Every case is a small torch model compiled through the real path (tools/mbtool/irgen.py) and checked in layers:
  golden   ModelBlaster's reference run of the plan (k3ir_host, kern_ref.c) vs the fp32 torch output (sanity bar per
           numerics) and vs the IR's python walk (f16_ir.walk: an independent statement of the same numerics)
  backend  each emulated backend (k3_x100 / k3_a100 on Spike + K3 IME extension, neon_a78 on qemu-aarch64) with
           --check (exact kinds byte for byte vs the reference C, on the same inputs) and its output vs the reference
           (rel-L2 bound per numerics; non-finite outputs where the reference is finite fail)
  host     the HTP / Adreno preparation on x86 (tools/dryrun) must succeed; the regression cases assert the op-table
           decisions of past bugs (below)
Families: conv2d (depthwise, 1x1, odd channels, strides), conv1d, linear (GEMM tails, int8 requant epilogues),
sdpa (head dims besides 16 / 64, long and unequal lengths, masks), cat, pad, norm, pool, linear_shared, attn_block.
Regression cases (assessment 2026-12-02 section 3):
  R1 HMX attention default scale for D not in {16, 64} (C684, fixed efa661cd): op table ip[11] = binary16 1/sqrt(D)
  R2 dav4 VTCM arena conv+act chains assumed IC / OC % 32 == 0 (C684, fixed efa661cd): no arena chain at 48 channels
  R3 WPF output handoff nondeterminism (guard 2d76c3ef): fused HMX attention + M > 32 fp16 linear -> handoff off
  R4 int8 lm_head NaN lanes (Qwen, worked around in models/qwen_parser.py): int8 GEMMs sharing one quantized input
     and writing into a concat buffer: finite and equal to the reference on every host path
  R5 decoder-attention NaN (Grounding-DINO, worked around b1554549): masked attention with -60000 / -inf mask
     columns, 900 queries, 8 heads, D 32: finite and equal to the reference on every host path
The HTP / Adreno numerics of R1-R5 need the board: --board-jobs writes arbiter job files for them (not submitted).
Exit status: 0 when every non-quarantined check passes. Results: OUT/fuzz/summary.json and summary.md."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mbtool import backends as B  # noqa: E402
from mbtool import irgen, metrics  # noqa: E402
from mbtool import plan as planmod  # noqa: E402

OUT = os.environ.get("MB_TOOLING_OUT", "/tmp/mb_tooling_out")
SPIKE_MAX_MACS = 30e6        # Spike runs the case twice (kernels + --check reference); keep each run in seconds
QEMU_MAX_MACS = 2e9
TOL_REF_FP32 = {"fp32": 1e-4, "fp16": 1e-2, "w8a8": 0.15, "mixed": 0.15}     # reference vs fp32 (sanity bar)
TOL_REF_WALK = {"fp32": 1e-5, "fp16": 2e-3, "w8a8": 2e-3, "mixed": 2e-3}     # reference C vs the python IR walk
TOL_BACKEND = {"fp32": 1e-4, "fp16": 5e-3, "w8a8": 5e-3, "mixed": 5e-3}      # emulated backend vs reference C
# known, tracked problems: case-id substring -> (check, reason). A quarantined failure is reported, not fatal.
QUARANTINE: dict[str, tuple[str, str]] = {}


def rand_cases(rng: random.Random, n: int) -> list[tuple]:
    C = []
    ch = [1, 3, 5, 8, 16, 24, 33, 48, 64]
    for _ in range(n):
        ic = rng.choice(ch)
        dw = rng.random() < 0.3
        k = rng.choice([1, 3, 3, 5])
        p = {"IC": ic, "OC": ic if dw else rng.choice(ch), "H": rng.randint(5, 36), "W": rng.randint(5, 36), "k": k,
             "s": rng.choice([1, 1, 2]), "p": rng.choice([0, k // 2]), "g": ic if dw else 1,
             "act": rng.choice(["none", "relu", "gelu", "silu"])}
        C.append(("conv2d", p, rng.choice(["fp16", "fp32", "mixed"]) if not dw else "fp16"))
        C.append(("sdpa", {"H": rng.choice([1, 2, 4, 8]), "S": rng.randint(1, 160), "T": rng.randint(1, 160),
                           "D": rng.choice([8, 16, 24, 32, 40, 48, 64, 80, 96, 128])}, "fp16"))
        C.append(("linear", {"M": rng.randint(1, 70), "K": rng.randint(1, 300), "N": rng.randint(1, 300),
                             "act": rng.choice(["none", "relu", "gelu"])}, rng.choice(["fp16", "fp32", "w8a8", "mixed"])))
        C.append(("cat", {"n": rng.randint(2, 9), "C": rng.choice(ch), "H": rng.randint(1, 12), "W": rng.randint(1, 40),
                          "dim": rng.choice([1, 2, 3])}, "fp16"))
        C.append(("conv1d", {"C": rng.choice(ch), "OC": rng.choice(ch), "T": rng.randint(8, 400), "k": 3, "p": 1,
                             "s": rng.choice([1, 2])}, "fp16"))
        C.append(("norm", {"M": rng.randint(1, 40), "K": rng.randint(2, 2000), "kind": rng.choice(["layer_norm", "softmax"])},
                  "fp16"))
        C.append(("pool", {"C": rng.choice(ch), "H": 2 * rng.randint(2, 16), "W": 2 * rng.randint(2, 16),
                           "kind": rng.choice(["max", "up"])}, "fp16"))
    return C


FIXED = [
    # head dims other than 16 / 64, long and unequal lengths
    *[("sdpa", {"H": 4, "S": 64, "T": 64, "D": d}, "fp16") for d in (16, 24, 32, 48, 64, 80, 128)],
    ("sdpa", {"H": 8, "S": 60, "T": 40, "D": 32}, "fp16"),
    ("sdpa", {"H": 2, "S": 1, "T": 300, "D": 64}, "fp16"),
    ("sdpa", {"H": 6, "S": 1500, "T": 1500, "D": 64}, "fp16"),
    # convs: depthwise, 1x1, odd channels, patch embedding, wide conv1d
    ("conv2d", {"IC": 32, "OC": 32, "g": 32, "H": 31, "W": 33}, "fp16"),
    ("conv2d", {"IC": 32, "OC": 32, "g": 32, "H": 32, "W": 32, "s": 2}, "fp16"),
    ("conv2d", {"IC": 48, "OC": 48, "H": 12, "W": 20, "k": 1, "p": 0}, "mixed"),
    ("conv2d", {"IC": 3, "OC": 7, "H": 17, "W": 19}, "fp32"),
    ("conv2d", {"IC": 3, "OC": 32, "H": 64, "W": 64, "k": 4, "s": 4, "p": 0}, "fp16"),
    ("conv1d", {"C": 80, "OC": 384, "T": 3000, "k": 3, "p": 1, "act": "gelu"}, "fp16"),
    # GEMM tails and int8 requant epilogues
    ("linear", {"M": 1, "K": 100, "N": 1001}, "mixed"),
    ("linear", {"M": 33, "K": 97, "N": 81}, "w8a8"),
    ("linear", {"M": 65, "K": 257, "N": 31, "act": "gelu"}, "mixed"),
    ("cat", {"n": 3, "C": 1, "H": 8, "W": 8}, "fp16"),
    ("pad", {"mode": "reflect"}, "fp16"),
    # regressions
    ("conv2d_chain", {"C": 48, "H": 24, "W": 44, "n": 2, "act": "gelu"}, "fp16"),                       # R2
    ("conv2d_chain", {"C": 64, "H": 24, "W": 44, "n": 2, "act": "gelu"}, "fp16"),                       # R2 control
    ("attn_block", {"S": 48, "Dm": 128, "H": 4, "chain": 1}, "fp16"),                                   # R3
    ("linear_shared", {"M": 8, "K": 64, "N": 96, "n": 4, "cat": 0}, "mixed"),                           # R4
    ("linear_shared", {"M": 8, "K": 64, "N": 96, "n": 4, "cat": 1}, "mixed"),                           # R4
    ("linear", {"M": 1, "K": 1536, "N": 4096, "scale": 30.0}, "mixed"),                                 # R4 (head-like)
    ("sdpa", {"H": 8, "S": 900, "T": 900, "D": 32, "mask": "big"}, "fp16"),                             # R5
    ("sdpa", {"H": 8, "S": 64, "T": 64, "D": 32, "mask": "big"}, "fp16"),                               # R5 (Spike size)
    ("sdpa", {"H": 8, "S": 64, "T": 64, "D": 32, "mask": "inf"}, "fp16"),                               # R5
    ("sdpa", {"H": 8, "S": 64, "T": 64, "D": 32, "mask": "rows"}, "fp16"),                              # R5
]


def f16bits(x: float) -> int:
    return struct.unpack("<H", np.float16(x).tobytes())[0]


def host_regressions(case: dict, dry: dict) -> list[dict]:
    """op-table assertions of the fixed HTP bugs, on the f16hmx dry run"""
    res = []
    fam, p = case["family"], dict(irgen.FAMILIES[case["family"]][0], **case["params"])
    ops = dry.get("ops", [])
    for o in ops:
        if o["tab"]["kind"] == 9 and o["place"] == "kernel" and o["impl"].startswith("hmx"):      # MBH_SDPA on HMX
            D = o["tab"]["ip"][2]
            want = f16bits(1.0 / np.sqrt(D))       # explicit scale, or 0 = the kernels' default (right only for 16 / 64)
            got = o["tab"]["ip"][11]
            res.append({"check": "R1 hmx sdpa scale ip[11]", "ok": got == want or (got == 0 and D in (16, 64)),
                        "got": got, "want": want, "D": D})
    if fam == "conv2d_chain":
        arena = [o for o in ops if o["tab"]["kind"] == 16 and (o["tab"]["ip"][19] & 32)]
        bad = [o["i"] for o in arena if o["tab"]["ip"][1] % 32 or o["tab"]["ip"][4] % 32]
        res.append({"check": "R2 dav4 arena only for IC, OC % 32 == 0", "ok": not bad, "got": {"arena_ops": len(arena), "bad": bad}})
        if p["C"] % 32 == 0:
            res.append({"check": "R2 control: arena chain present at C % 32 == 0 (the check has teeth)",
                        "ok": len(arena) > 0, "got": len(arena)})
    if fam == "attn_block" and p.get("chain"):
        att = any(o["impl"].startswith("hmx16_attn") for o in ops if o["place"] == "kernel")
        big = any(o["tab"]["kind"] == 15 and o["tab"]["M"] > 32 for o in ops if o["place"] == "kernel")
        w = dry.get("wpf_word", 0)
        if w:
            res.append({"check": "R3 WPF guard: handoff off with fused HMX attention + M > 32 linear",
                        "ok": (not (att and big)) or bool(w & 0x80000000), "got": hex(w), "att": att, "big": big})
        else:
            res.append({"check": "R3 WPF engaged on the test graph", "ok": False, "got": "wpf off: the case no longer tests the guard"})
    return res


def run_case(t, out_root: str, backends: list[str], board_jobs: bool) -> dict:
    fam, params, var = t
    t0 = time.time()
    r = irgen.compile_case(fam, params, var, out_root)
    row = {"case": irgen.case_id(fam, params), "family": fam, "params": params, "variant": var, "checks": []}
    if not r.get("ok"):
        row["checks"].append({"check": f"compile ({r.get('stage')})", "ok": False, "got": (r.get("error") or "")[-300:]})
        return row
    prefix, inp, golden, walk = r["prefix"], r["input"], r["golden"], r["walk"]
    P = planmod.load(prefix)
    macs = sum(planmod.op_cost(P, o)["macs"] for o in P.ops)
    row["macs"] = macs
    ref = B.run("ref", prefix, inp, os.path.join(r["dir"], "ref_out.bin"), check=False, prof=False)
    if not ref.get("ok"):
        row["checks"].append({"check": "reference run", "ok": False, "got": ref.get("log_tail", "")[-300:]})
        return row
    yref = np.concatenate([x.ravel() for x in ref["outputs"]])
    m = metrics.compare(yref, golden)
    row["checks"].append({"check": "reference vs fp32", "ok": m["rel_l2"] <= TOL_REF_FP32[var] and m["nonfinite"] <= m["ref_nonfinite"],
                          "got": {"rel_l2": m["rel_l2"], "cos": m["cosine"], "nonfinite": m["nonfinite"]}, "tol": TOL_REF_FP32[var]})
    m = metrics.compare(yref, walk)
    row["checks"].append({"check": "reference C vs IR walk", "ok": m["rel_l2"] <= TOL_REF_WALK[var] and m["nonfinite"] == m["ref_nonfinite"],
                          "got": {"rel_l2": m["rel_l2"], "max_abs": m["max_abs"]}, "tol": TOL_REF_WALK[var]})
    for b in backends:
        d = B.BACKENDS[b]
        if d["exec"] == "dry":
            for vname, fl in (B.HTP_VARIANTS.items() if b == "htp" else [("default", {})]):
                dr = B.dry(b, prefix, flags=fl)
                row["checks"].append({"check": f"{b}:{vname} preparation", "ok": bool(dr.get("ok")),
                                      "got": B.summarize(dr["ops"]) if dr.get("ok") else dr.get("log_tail", "")[-300:]})
                if dr.get("ok") and b == "htp" and vname == "f16hmx":
                    row["checks"] += host_regressions(row, dr)
            continue
        lim = SPIKE_MAX_MACS if d["exec"] == "spike" else QEMU_MAX_MACS
        if b == "ref" or macs > lim:
            if b != "ref":
                row.setdefault("skipped", []).append(f"{b}: {macs / 1e6:.0f} MMAC > {lim / 1e6:.0f}")
            continue
        x = B.run(b, prefix, inp, os.path.join(r["dir"], f"{b}_out.bin"), check=True, prof=True, timeout=1800)
        if not x.get("ok"):
            row["checks"].append({"check": f"{b} run", "ok": False, "got": (x.get("log_tail") or x.get("error") or "")[-400:]})
            continue
        y = np.concatenate([v.ravel() for v in x["outputs"]])
        m = metrics.compare(y, yref)
        fb = sorted({o["kind"] for o in x["ops"] if o["place"] == "fallback" and o["kind"] != "view"})
        row["checks"].append({"check": f"{b} --check exact kinds", "ok": x.get("check_mismatches") == 0,
                              "got": x.get("check_mismatches")})
        row["checks"].append({"check": f"{b} vs reference", "ok": m["rel_l2"] <= TOL_BACKEND[var] and m["nonfinite"] <= m["ref_nonfinite"],
                              "got": {"rel_l2": m["rel_l2"], "max_abs": m["max_abs"], "nonfinite": m["nonfinite"],
                                      "fallback_kinds": fb}, "tol": TOL_BACKEND[var]})
    if board_jobs:
        from mbtool import board  # noqa: PLC0415
        row["board_jobs"] = board.write_job("htp", prefix, inp, Path(r["dir"]), B.HTP_VARIANTS["f16hmx"], row["case"])
    for c in row["checks"]:
        for key, (chk, why) in QUARANTINE.items():
            if key in row["case"] and chk in c["check"] and not c["ok"]:
                c["quarantined"] = why
    row["seconds"] = round(time.time() - t0, 1)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=3, help="random cases per family")
    ap.add_argument("--full", action="store_true", help="--n 12")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--backend", action="append", choices=list(B.BACKENDS))
    ap.add_argument("--only", help="run only cases whose id contains this")
    ap.add_argument("--no-random", action="store_true")
    ap.add_argument("--board-jobs", action="store_true", help="write HTP arbiter job files for the regression cases")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out or Path(OUT) / "fuzz")
    out.mkdir(parents=True, exist_ok=True)
    backends = a.backend or ["k3_x100", "k3_a100", "neon_a78", "htp", "adreno"]
    avail = {}
    for b in backends:
        ok, why = B.available(b)
        avail[b] = why if not ok else "ok"
    use = [b for b in backends if avail[b] == "ok"]
    cases = list(FIXED) + ([] if a.no_random else rand_cases(random.Random(a.seed), 12 if a.full else a.n))
    if a.only:
        cases = [c for c in cases if a.only in irgen.case_id(c[0], c[1])]
    with cf.ThreadPoolExecutor(max_workers=min(a.jobs, 8)) as ex:
        futs = [ex.submit(run_case, c, str(out / "cases"), use, a.board_jobs and c in FIXED[-12:]) for c in cases]
        rows = [f.result() for f in futs]
    nfail = sum(1 for r in rows for c in r["checks"] if not c["ok"] and not c.get("quarantined"))
    nq = sum(1 for r in rows for c in r["checks"] if not c["ok"] and c.get("quarantined"))
    nchk = sum(len(r["checks"]) for r in rows)
    summ = {"seed": a.seed, "backends": avail, "cases": len(rows), "checks": nchk, "failed": nfail, "quarantined": nq,
            "rows": rows}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    L = [f"# fuzz_kernels: {len(rows)} cases, {nchk} checks, {nfail} failed, {nq} quarantined", "",
         "backends: " + ", ".join(f"{b} ({v})" for b, v in avail.items()), "", "| case | variant | MMAC | failed checks |", "|---|---|---|---|"]
    for r in rows:
        bad = [f"{c['check']}: {c.get('got')}" + (f" [quarantined: {c['quarantined']}]" if c.get("quarantined") else "")
               for c in r["checks"] if not c["ok"]]
        L.append(f"| {r['case']} | {r['variant']} | {r.get('macs', 0) / 1e6:.1f} | {'; '.join(bad)[:400] or 'ok'} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print(L[0])
    for r in rows:
        for c in r["checks"]:
            if not c["ok"]:
                print(f"  {'QUAR' if c.get('quarantined') else 'FAIL'} {r['case']} [{r['variant']}] {c['check']}: {str(c.get('got'))[:300]}")
    print(f"summary: {out / 'summary.md'}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
