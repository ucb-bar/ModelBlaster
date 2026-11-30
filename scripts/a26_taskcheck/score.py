#!/usr/bin/env python3
"""A26: parse verify-ELF console logs, rebuild every output as host golden + printed diffs, score it.
  score.py <model> <log_c0> [<log_c1> ...] [--tag NAME] [--json OUT]
Each log must hold the VB / V / VN / VE block of its chunk (vfy/<model>/c<k>, in order). A26 verdict = the golden check (the timed run's MODELBLASTER_VERIFY on the build's test input, full tensor, <= 2 LSB
/ 1e-5) AND the task metric on the rebuilt subset outputs AND log integrity; the same bound over every subset input is
reported as passed_strict. Checks per input: the printed
sum of outputs equals the sum of the rebuilt output, no truncation (np == nd). Reports, over the whole subset:
max_abs_err and mismatches vs the host golden (A26 gate: <= 2 LSB for int8, <= 1e-5 for fp32), the task metric of
the fp32 reference, the host golden and the FireSim output on the subset, the bar (A17 margin vs fp32 on the same
subset) and pass/fail."""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a26lib as A  # noqa: E402

TOK = re.compile(r"([0-9a-f]+)(?:([A-IP-X])|Z([^;]*);)")


def parse_log(path, net):
    txt = open(path, errors="replace").read()
    b = txt.find(f"VB {net} ")
    if b < 0:
        raise SystemExit(f"{path}: no 'VB {net}' block")
    e = txt.find(f"VE {net}", b)
    if e < 0:
        raise SystemExit(f"{path}: 'VB {net}' block has no VE (run cut short?)")
    hdr = re.match(rf"VB {net} n=(\d+) in=(\d+) out=(\d+)", txt[b:])
    n, nin, nout = map(int, hdr.groups())
    diffs = {v: [] for v in range(-1, n)}
    vn = {}
    for line in txt[b:e].splitlines():
        line = line.strip()
        if line.startswith("V ") and not line.startswith("VN"):
            _, v, toks = line.split(" ", 2)
            diffs[int(v)].append(toks)
        elif line.startswith("VN "):
            m = re.match(r"VN (-?\d+) \S+ nd=(\d+) np=(\d+) mx=(\S+) sum=(\S+) cyc=(\d+)", line)
            v = int(m.group(1))
            vn[v] = dict(nd=int(m.group(2)), np=int(m.group(3)), mx=float(m.group(4)), sum=float(m.group(5)),
                         cyc=int(m.group(6)))
    if sorted(k for k in vn if k >= 0) != list(range(n)):
        raise SystemExit(f"{path}: VN lines for {len(vn)} of {n} inputs")
    g = None
    if -1 in vn:                      # golden pass (ELFs built after e812a2a1)
        g = (diffs.pop(-1), vn.pop(-1))
    else:
        diffs.pop(-1)
    return n, nin, nout, diffs, vn, g


def elem_err(a, b, dt):
    """max element error in the output's own unit: LSB (int), ulp (float16), absolute (float32)."""
    if dt.kind in "iu":
        return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
    if dt == np.float16:
        def mono(x):
            i = np.asarray(x, np.float16).view(np.int16).astype(np.int64)
            return np.where(i < 0, -(i & 0x7FFF), i)
        return float(np.max(np.abs(mono(a) - mono(b)))) if a.size else 0.0
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0


def rebuild(gold, diffs, vn, is_int):
    out = gold.astype(np.float64).copy()
    bad = []
    for v, chunks in diffs.items():
        idx = -1
        cnt = 0
        for s in chunks:
            pos = 0
            for mt in TOK.finditer(s):
                if mt.start() != pos:
                    bad.append((v, "unparsed text"))
                    break
                pos = mt.end()
                idx += int(mt.group(1), 16)
                if mt.group(2):
                    c = mt.group(2)
                    d = -(ord(c) - ord("A") + 1) if c <= "I" else (ord(c) - ord("P") + 1)
                    out[v, idx] = gold[v, idx] + d
                else:
                    out[v, idx] = float(mt.group(3))
                cnt += 1
        r = vn[v]
        if cnt != r["np"]:
            bad.append((v, f"parsed {cnt} tokens, VN says np={r['np']}"))
        if r["np"] != r["nd"]:
            bad.append((v, f"truncated: printed {r['np']} of {r['nd']} diffs"))
        s = float(out[v].sum())
        if (is_int and s != r["sum"]) or (not is_int and abs(s - r["sum"]) > 1e-6 * max(1.0, abs(s))):
            bad.append((v, f"sum mismatch: rebuilt {s!r} vs printed {r['sum']!r}"))
    return out, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--tag", default="firesim")
    ap.add_argument("--json", default=None)
    ap.add_argument("--chunks", default="", help="interim: score only these chunks (e.g. c0,c3); logs in that order")
    a = ap.parse_args()
    m = a.model
    vd = f"{A.A26}/vfy/{m}"
    info_in = json.load(open(f"{vd}/inputs.json"))
    host = np.load(f"{vd}/host.npz")
    gold = host["gold"]
    is_int = gold.dtype.kind in "iu"
    chunks = info_in["chunks"]
    if a.chunks:                      # partial (interim) scoring of the listed chunks only
        chunks = [c for c in chunks if f"c{chunks.index(c)}" in a.chunks.split(",")]
    if len(a.logs) != len(chunks):
        raise SystemExit(f"{m}: {len(chunks)} chunks, {len(a.logs)} logs")
    outs, problems, cyc, gold_gate, gold_gate_exact, rows = [], [], [], [], [], []
    for ch, lp in zip(chunks, a.logs):
        s, n = ch["first"], ch["n"]
        n2, nin, nout, diffs, vn, gpass = parse_log(lp, A.netof(m))   # the ELF prints the network name
        if gpass is not None:
            tg = np.fromfile(f"{A.gen_dir(m)}/gemmini_q31/test_golden.bin", gold.dtype)[None]
            go, gbad = rebuild(tg, {0: gpass[0]}, {0: gpass[1]}, is_int)
            gold_gate_exact.append(dict(err=elem_err(go.astype(gold.dtype)[0], tg[0], gold.dtype),
                                        mismatches=int(gpass[1]["nd"]), problems=gbad))
        gv = re.search(r"MODELBLASTER_VERIFY \[%s\] === max_abs_err=(\S+) mismatches=(\d+) size=(\d+) golden_len=(\d+)"
                       % re.escape(A.netof(m)), open(lp, errors="replace").read())
        if gv:
            gold_gate.append(dict(max_abs_err=float(gv.group(1)), mismatches=int(gv.group(2)),
                                  full=gv.group(3) == gv.group(4)))
        if n2 != n or nout != gold.shape[1]:
            raise SystemExit(f"{lp}: n={n2} out={nout}, expected n={n} out={gold.shape[1]}")
        o, bad = rebuild(gold[s:s + n], diffs, vn, is_int)
        outs.append(o)
        rows += list(range(s, s + n))
        problems += [(s + v, why) for v, why in bad]
        cyc += [vn[v]["cyc"] for v in range(n)]
    Y = np.concatenate(outs)
    N_all = len(gold)
    gold = gold[rows]
    d = np.abs(Y - gold.astype(np.float64))
    max_abs = (elem_err(Y.astype(gold.dtype), gold, gold.dtype) if gold.dtype == np.float16 else
               float(np.nanmax(d))) if np.isfinite(d).all() else float("inf")
    mism = int((d != 0).sum())
    tol = 1e-5 if m in A.FP32_BUILDS else 2   # 2 LSB (int8) / 2 ulp (float16 outputs)
    gate = max_abs <= tol          # the 2-LSB / 1e-5 bound applied to every subset input (diagnostic)
    g_err = max([g["max_abs_err"] for g in gold_gate], default=float("nan"))
    g_gate = bool(gold_gate) and all(g["full"] for g in gold_gate) and g_err <= tol   # A26 golden check (test input)
    if gold_gate_exact:               # exact per-element golden check from the v = -1 pass (LSB / ulp / abs)
        g_err = max(g["err"] for g in gold_gate_exact)
        g_gate = g_err <= tol and not any(g["problems"] for g in gold_gate_exact)
    X, info = A.subset(m)
    if len(rows) != N_all:            # partial scoring: restrict per-sample info to the scored rows
        info = {k: (np.asarray(v)[rows] if hasattr(v, "__len__") and not isinstance(v, (str, dict))
                    and len(v) == N_all else v) for k, v in info.items()}
    wd = f"{A.A26}/work/coco"
    ref = A.fp32_reference(m, info, wd)
    s_host = A.score(m, A.dequant_outputs(m, gold), info, "host", wd)
    Yc = Y.astype(gold.dtype)
    s_fs = A.score(m, A.dequant_outputs(m, Yc), info, a.tag, wd)
    task_ok = A.passes(m, s_fs, ref)
    res = dict(model=m, kind="gemmini_q31", n=int(len(Y)), partial=(len(rows) != N_all), rows_scored=len(rows), out_elems=int(gold.shape[1]),
               golden_check=dict(max_abs_err=g_err, runs=gold_gate, exact=gold_gate_exact, pass_=g_gate),
               max_abs_err=max_abs, mismatches=mism, mismatch_frac=mism / Y.size, gate_tol=tol, gate_pass=gate,
               max_abs_err_per_input_hist={str(k): int(v) for k, v in zip(*np.unique(d.max(1), return_counts=True))}
               if np.isfinite(d).all() and d.shape[1] <= 1000000 else None,
               metric=s_fs["metric"], fp32=ref["value"], fp32_extra=ref.get("extra"), bar=ref["bar"], rule=ref["rule"],
               host_golden=s_host["value"], host_extra=s_host.get("extra"), firesim=s_fs["value"],
               firesim_extra=s_fs.get("extra"), host_pass=A.passes(m, s_host, ref), task_pass=task_ok,
               integrity_problems=problems[:20], n_integrity_problems=len(problems),
               cycles_per_inference_median=float(np.median(cyc)), logs=a.logs,
               passed=bool(g_gate and task_ok and not problems),
               passed_strict=bool(g_gate and gate and task_ok and not problems))
    print(json.dumps(res, default=float))
    if a.json:
        os.makedirs(os.path.dirname(a.json), exist_ok=True)
        json.dump(res, open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
