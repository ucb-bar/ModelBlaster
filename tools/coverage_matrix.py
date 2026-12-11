#!/usr/bin/env python3
"""Coverage matrix of the ModelBlaster backends, and a static porting check (no board).

  coverage_matrix.py extract [--json OUT.json] [--md OUT.md]
        op kind x storage x constraints x backend from the backends' preparation code (and the curated kernel
        registry of the codegen pipeline). Seconds, no build.
  coverage_matrix.py probe [--out DIR] [--jobs 8] [--quick]
        compile synthetic single-op models (tools/mbtool/irgen.py) through the real path and place them with each
        backend's own preparation code; checks the known-gap expectations; writes probes.json and, with --md, the
        matrix including the probe table.
  coverage_matrix.py query (--plan PREFIX | --model NAME|FILE.py|FILE.onnx | --ops SPEC) [--backend B ...]
        [--numerics fp32|fp16|w8a8|mixed] [--variant default|f16hmx] [--json OUT]
        which ops of this model / plan / op list fall back to the CPU reference on each backend, and which are
        refused before that (no lowering, no runtime kernel). SPEC: "family:k=v,k=v;family:..." with the families
        of irgen (conv2d, conv1d, linear, sdpa, cat, pad, norm, pool, ...).

Backends: ref, k3_x100, k3_a100 (Spike + K3 IME extension), neon_a78 (qemu-aarch64), htp, adreno (x86 dry runs
of the board runtimes' preparation). Emulated runs are functional only; nothing here measures board time."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mbtool import backends as B  # noqa: E402
from mbtool import coverage as C  # noqa: E402
from mbtool import env, frontends, irgen  # noqa: E402

OUT = os.environ.get("MB_TOOLING_OUT", "/tmp/mb_tooling_out")

# (family, params, variants, big): big = too many MACs for a Spike run in a probe (placement from the other runners)
PROBES = [
    # known gaps (assessment 2026-12-02, section 3)
    ("pad", {"mode": "reflect", "C": 4, "H": 12, "W": 12}, ("fp16",), False),
    ("pad", {"mode": "constant", "C": 4, "H": 12, "W": 12}, ("fp16",), False),
    ("conv2d", {"IC": 32, "OC": 32, "g": 32, "H": 32, "W": 32}, ("fp16", "fp32"), False),
    ("conv2d", {"IC": 32, "OC": 32, "g": 32, "H": 32, "W": 32, "s": 2}, ("fp16",), False),
    ("sdpa", {"H": 8, "S": 60, "T": 40, "D": 32}, ("fp16", "fp32"), False),
    ("conv1d", {"C": 80, "OC": 384, "T": 3000, "k": 3, "p": 1, "act": "gelu"}, ("fp16",), True),
    ("conv1d", {"C": 384, "OC": 384, "T": 3000, "k": 3, "s": 2, "p": 1, "act": "gelu"}, ("fp16",), True),
    ("conv1d", {"C": 384, "OC": 384, "T": 750, "k": 3, "p": 1}, ("fp16",), True),
    ("cat", {"n": 3, "C": 1, "H": 8, "W": 8}, ("fp16",), False),
    ("cat", {"n": 3, "C": 384, "H": 1, "W": 1500}, ("fp16",), True),
    ("sdpa", {"H": 6, "S": 1500, "T": 1500, "D": 64}, ("fp16",), True),
    ("sdpa", {"H": 8, "S": 64, "T": 64, "D": 32, "mask": "chain"}, ("fp16",), False),
    # head dims and lengths
    ("sdpa", {"H": 4, "S": 64, "T": 64, "D": 16}, ("fp16",), False),
    ("sdpa", {"H": 4, "S": 64, "T": 64, "D": 48}, ("fp16",), False),
    ("sdpa", {"H": 4, "S": 64, "T": 64, "D": 80}, ("fp16",), False),
    ("sdpa", {"H": 2, "S": 33, "T": 33, "D": 128}, ("fp16",), False),
    # convs
    ("conv2d", {"IC": 3, "OC": 7, "H": 17, "W": 19}, ("fp16", "fp32", "mixed"), False),
    ("conv2d", {"IC": 48, "OC": 48, "H": 12, "W": 20, "k": 1, "p": 0}, ("fp16", "mixed"), False),
    ("conv2d", {"IC": 3, "OC": 32, "H": 64, "W": 64, "k": 4, "s": 4, "p": 0}, ("fp16",), False),
    ("conv2d", {"IC": 16, "OC": 24, "H": 20, "W": 20, "s": 2}, ("fp16", "mixed"), False),
    ("conv2d_chain", {"C": 48, "H": 24, "W": 44, "n": 2, "act": "gelu"}, ("fp16",), False),
    ("conv2d_chain", {"C": 64, "H": 24, "W": 44, "n": 2, "act": "gelu"}, ("fp16",), False),
    # GEMM tails
    ("linear", {"M": 1, "K": 100, "N": 1001}, ("fp16", "w8a8", "mixed"), False),
    ("linear", {"M": 33, "K": 96, "N": 80}, ("fp16", "fp32", "w8a8", "mixed"), False),
    ("linear_shared", {"n": 4, "cat": 0}, ("mixed",), False),
    ("linear_shared", {"n": 4, "cat": 1}, ("mixed",), False),
    ("attn_block", {"S": 48, "Dm": 128, "H": 4}, ("fp16", "mixed"), False),
    # rows / pools
    ("norm", {"kind": "layer_norm", "M": 16, "K": 96}, ("fp16",), False),
    ("norm", {"kind": "softmax", "M": 16, "K": 1500}, ("fp16",), False),
    ("pool", {"kind": "max"}, ("fp16",), False),
    ("pool", {"kind": "up", "k": 2}, ("fp16",), False),
]
QUICK = {0, 2, 4, 5, 8, 11, 15, 21}


def _place_all(prefix: str, big: bool, backends: list[str]) -> dict:
    cells = {}
    for b in backends:
        if b == "ref":
            continue
        if big and B.BACKENDS[b]["exec"] == "spike":
            cells[b] = {"skipped": "too large for a Spike probe"}
            continue
        ok, why = B.available(b)
        if not ok:
            cells[b] = {"skipped": why}
            continue
        if b == "htp":
            for v, fl in B.HTP_VARIANTS.items():
                cells[f"htp:{v}"] = B.placement(b, prefix, flags=fl)
        else:
            cells[b] = B.placement(b, prefix)
    return cells


def _cell_text(r: dict) -> str:
    if r.get("skipped"):
        return "n/a"
    if not r.get("ok"):
        return "error"
    ops = [o for o in r["ops"] if o["kind"] not in ("cast", "view")]
    fb = [o["kind"] for o in ops if o["place"] == "fallback"]
    if not fb:
        imp = sorted({o.get("impl", "") for o in ops if o["place"] == "kernel"})
        return "kernel " + "/".join(i for i in imp if i)[:40]
    return "FALLBACK " + ",".join(sorted(set(fb)))


def run_probes(out: str, jobs: int, quick: bool, backends: list[str]) -> dict:
    root = Path(out) / "probes"
    todo = [(i, f, p, v, big) for i, (f, p, vs, big) in enumerate(PROBES) if not quick or i in QUICK for v in vs]

    def one(t):
        i, f, p, v, big = t
        r = irgen.compile_case(f, p, v, str(root))
        row = {"i": i, "case": irgen.case_id(f, p), "family": f, "params": p, "variant": v}
        if not r.get("ok"):
            row["compile"] = {"stage": r.get("stage"), "error": (r.get("error") or "")[-600:]}
            row["cells"] = {}
            return row
        row["prefix"] = r["prefix"]
        row["placement"] = _place_all(r["prefix"], big, backends)
        return row

    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        rows = list(ex.map(one, todo))
    cols = []
    for r in rows:
        for c in r.get("placement", {}):
            if c not in cols:
                cols.append(c)
    for r in rows:
        if "compile" in r:
            r["cells"] = {c: f"no plan ({r['compile']['stage']})" for c in cols}
        else:
            r["cells"] = {c: _cell_text(v) for c, v in r["placement"].items()}
    res = {"backends": cols, "rows": rows}
    res["expectations"] = expectations(res)
    return res


def _find(res, family, **kw):
    for r in res["rows"]:
        p = dict(irgen.FAMILIES[family][0], **r["params"])
        if r["family"] == family and all(p.get(k) == v for k, v in kw.items() if k != "variant") \
                and r["variant"] == kw.get("variant", r["variant"]):
            return r
    return None


def _fallback_kinds(row, col):
    p = (row or {}).get("placement", {}).get(col, {})
    if not p.get("ok"):
        return None
    return {o["kind"] for o in p["ops"] if o["place"] == "fallback"}


def expectations(res) -> list[dict]:
    """the gaps reported in docs (assessment section 3, tracker C677 / C682-C684) against the probe placement"""
    E = []

    def add(gap, expect, ok, got, info=False):
        E.append({"gap": gap, "expect": expect, "ok": bool(ok), "got": got, "info": info})

    r = _find(res, "pad", mode="reflect", variant="fp16")
    fk = {c: _fallback_kinds(r, c) for c in ("htp:f16hmx", "adreno", "neon_a78")}
    add("reflect padding (Lite-Mono)", "lowers to gather, which every accelerator leaves on the CPU",
        r and all(v and "gather" in v for v in fk.values()), {c: sorted(v or []) for c, v in fk.items()})
    r = _find(res, "conv2d", g=32, s=1, variant="fp16")
    fk = {c: _fallback_kinds(r, c) for c in ("htp:f16hmx", "adreno", "neon_a78", "k3_x100")}
    add("depthwise conv (BiSeNetV2)", "closed on htp (MBH_DWC) and adreno (gconv) by vq-ports; NEON still falls back",
        r and not fk["htp:f16hmx"] and not fk["adreno"] and fk["neon_a78"] and "conv2d_grouped" in fk["neon_a78"],
        {c: sorted(v) if v is not None else None for c, v in fk.items()})
    r = _find(res, "sdpa", S=60, T=40, variant="fp16")
    fk = {c: _fallback_kinds(r, c) for c in ("htp:f16hmx", "adreno", "neon_a78", "k3_x100")}
    add("unequal-length attention (SegFormer-B0)", "htp / adreno kernels (vq-ports Skv); K3 / NEON guarded to the reference",
        r and not fk["htp:f16hmx"] and not fk["adreno"] and "sdpa" in (fk["neon_a78"] or set()),
        {c: sorted(v) if v is not None else None for c, v in fk.items()})
    for T, s in ((3000, 1), (3000, 2)):
        r = None
        for x in res["rows"]:
            if x["family"] == "conv1d" and x["params"].get("T") == T and x["params"].get("s", 1) == s:
                r = x
        fk = _fallback_kinds(r, "htp:f16hmx")
        add(f"Whisper conv1d k3 width {T} stride {s} (C677)", "htp falls back to the CPU (hmx16_conv width limit)",
            fk is not None and bool(fk & {"conv2d", "im2col", "linear"}), sorted(fk) if fk is not None else None)
    r = _find(res, "sdpa", mask="chain", variant="fp16")
    add("4-D q k^T / p v matmul chain on graph inputs", "informational: refused before any backend (no runtime kind for bmm)?",
        bool(r and r.get("compile")), (r or {}).get("compile", {}).get("error", "compiled")[-120:] if r else None, info=True)
    for C in (1, 384):
        r = _find(res, "cat", n=3, C=C, variant="fp16")
        fk = _fallback_kinds(r, "htp:f16hmx")
        add(f"cat3_c1 on htp, C {C} (Whisper, C677)", "reported missing; informational: does a 3-input channel concat fall back?",
            fk is not None and "catn" in fk, sorted(fk) if fk is not None else None, info=True)
    return E


def cmd_query(a) -> int:
    out = Path(a.out or OUT) / "query"
    backends = a.backend or ["k3_x100", "k3_a100", "neon_a78", "htp", "adreno"]
    items = []
    if a.plan:
        items.append(("plan", a.plan, None))
    elif a.ops:
        for spec in a.ops.split(";"):
            fam, _, kv = spec.strip().partition(":")
            p = {}
            for x in filter(None, kv.split(",")):
                k, _, v = x.partition("=")
                p[k] = float(v) if "." in v else int(v) if v.lstrip("-").isdigit() else v
            items.append(("case", fam, p))
    else:
        items.append(("model", a.model, None))
    report = {"backends": backends, "numerics": a.numerics, "items": []}
    flags = dict(kv.split("=", 1) for kv in (a.flag or []))
    for typ, x, p in items:
        it = {"input": x if typ != "case" else f"{x}:{p}"}
        if typ == "plan":
            prefix = x
        else:
            if typ == "case":
                r = irgen.compile_case(x, p, a.numerics, str(out))
            else:
                d = out / Path(x).stem
                dims = dict(kv.split("=", 1) for kv in (a.dim or []))
                if x.endswith(".onnx"):
                    try:
                        it["onnx"] = frontends.onnx_op_types(x)
                    except Exception as e:  # noqa: BLE001
                        it["onnx"] = {"error": str(e)}
                r = irgen.compile_bench(frontends.bench_for(x, str(d), dims), str(d), a.numerics)
            if not r.get("ok"):
                it["refused"] = {"stage": r.get("stage"), "error": (r.get("error") or "")[-1500:]}
                report["items"].append(it)
                continue
            prefix = r["prefix"]
        it["plan"] = prefix
        it["backends"] = {}
        for b in backends:
            ok, why = B.available(b)
            if not ok:
                it["backends"][b] = {"skipped": why}
                continue
            fl = dict(B.HTP_VARIANTS.get(a.variant, {}), **flags) if b == "htp" else flags
            pr = B.placement(b, prefix, flags=fl)
            if not pr.get("ok"):
                it["backends"][b] = {"error": pr.get("log_tail", pr.get("skipped", ""))[-800:]}
                continue
            s = B.summarize(pr["ops"])
            fb = [{"i": o["i"], "kind": o["kind"]} for o in pr["ops"] if o["place"] == "fallback" and o["kind"] != "view"]
            it["backends"][b] = {"summary": s, "fallback_ops": fb[:200], "arena_bytes": pr.get("arena_bytes")}
        report["items"].append(it)
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, default=str))
    for it in report["items"]:
        print(f"== {it['input']}")
        if "onnx" in it:
            print(f"   onnx ops: {it['onnx']}")
        if "refused" in it:
            print(f"   REFUSED at {it['refused']['stage']}: {it['refused']['error'].strip().splitlines()[-1] if it['refused']['error'].strip() else ''}")
            continue
        for b, v in it["backends"].items():
            if "summary" in v:
                s = v["summary"]
                fk = ", ".join(f"{k} x{n}" for k, n in sorted(s["fallback_kinds"].items())) or "none"
                print(f"   {b:9s} kernel {s['kernel']:4d}  fused {s['fused']:3d}  CPU fallback {s['fallback']:4d}: {fk}"
                      + (f"  arena {v['arena_bytes'] / 2**20:.1f} MB" if v.get("arena_bytes") else ""))
            else:
                print(f"   {b:9s} {v}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--json")
    e.add_argument("--md")
    e.add_argument("--probes", help="probes.json to include in the Markdown")
    p = sp.add_parser("probe")
    p.add_argument("--out", default=None)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--backend", action="append")
    p.add_argument("--md")
    p.add_argument("--json")
    q = sp.add_parser("query")
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan")
    g.add_argument("--model")
    g.add_argument("--ops")
    q.add_argument("--backend", action="append", choices=list(B.BACKENDS))
    q.add_argument("--numerics", default="fp16", choices=irgen.VARIANTS)
    q.add_argument("--variant", default="f16hmx", choices=list(B.HTP_VARIANTS), help="htp flag set")
    q.add_argument("--flag", action="append", help="K=V environment flag for the backends")
    q.add_argument("--dim", action="append", help="ONNX dynamic dimension NAME=V")
    q.add_argument("--out")
    q.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "extract":
        cov = C.extract()
        probes = json.loads(Path(a.probes).read_text()) if a.probes else None
        if a.json or a.md:
            C.save(cov, a.json or os.devnull, a.md, probes)
        else:
            print(json.dumps(cov["matrix"], indent=1))
        return 0
    if a.cmd == "probe":
        out = a.out or OUT
        res = run_probes(out, min(a.jobs, 8), a.quick, a.backend or ["k3_x100", "k3_a100", "neon_a78", "htp", "adreno"])
        jp = a.json or str(Path(out) / "probes.json")
        Path(jp).write_text(json.dumps(res, indent=1, default=str))
        if a.md:
            C.save(C.extract(), str(Path(out) / "coverage.json"), a.md, res)
        bad = [e for e in res["expectations"] if not e["ok"] and not e.get("info")]
        for e in res["expectations"]:
            print(f"{('YES' if e['ok'] else 'NO ') if e.get('info') else ('PASS' if e['ok'] else 'FAIL')}  {e['gap']}: {e['got']}")
        print(f"probes: {len(res['rows'])} compiled cases -> {jp}")
        return 1 if bad else 0
    return cmd_query(a)


if __name__ == "__main__":
    sys.exit(main())
