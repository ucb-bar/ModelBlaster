"""Coverage matrix: op kind x dtype x shape constraints x backend.

Static part (no build, no board): read from the backends' preparation code.
  world B (plan interpreter):  per backend, the prepare dispatch (switch on op->kind or the chain of *_ok predicates),
      the statement that decides each kind, the guard conditions (`if (...) return 0`) of the predicate functions it
      calls (attributed to a kind when they sit in an `if (op->kind == K_X ...)` block), the environment flags read
      on the way, and a fingerprint of each predicate body (drift detection).
  world A (codegen pipeline): the curated kernel registry (kernels/<target>/<target>_<op>_<algorithm>.c) and the
      KernelSpec ops of pipeline/reference_kernels.py; ops without a curated kernel fall back to the scalar reference.
Probe part (tools/coverage_matrix.py probe): synthetic single-op models compiled through the real path and placed by
each backend's own preparation code (backends.placement), over shape grids that include the known gaps."""
from __future__ import annotations

import datetime
import json
import re
import subprocess
from pathlib import Path

from . import env
from .csrc import Source, _match, switch_cases

K3 = "harness_k3ir/src"
HX = "harness_hexagon/src"
AO = "harness_adreno/src"

# backend -> sources, entry points (name, storage class it serves, how the dispatch is written)
BACKEND_SPECS = {
    "k3": {"units": ["k3_x100", "k3_a100"], "sources": [f"{K3}/kern_opt.c", f"{K3}/kern_f16.c", f"{K3}/kern_s8.c",
                                                       f"{K3}/kern_attn.c", f"{K3}/kern_dconv.c"],
           "entries": [("k3_opt_prepare", "fp32/int8", "switch"), ("k3_f16_prepare", "fp16", "switch"),
                       ("k3_s8_prepare", "static-int8", "switch")],
           "passes": ["k3_attn_fuse", "k3_rowq_fuse", "k3_layout_plan", "k3_dconv_plan"]},
    "neon_a78": {"units": ["neon_a78"], "sources": [f"{K3}/kern_neon.c"],
                 "entries": [("neon_prepare", "fp32/int8/fp16", "switch")], "passes": ["k3_neon_fuse", "k3_attn_fuse"]},
    "adreno": {"units": ["adreno"], "sources": [f"{AO}/aocl_kern.c", f"{AO}/aocl_cnn.c", f"{AO}/aocl_rt.c"],
               "entries": [("aocl_kern_prepare", "fp32/fp16/int8", "switch")], "passes": ["aocl_cnn_prepare"]},
    "htp": {"units": ["htp"], "sources": [f"{HX}/htp_kern.c", f"{HX}/htp_rt.c", f"{HX}/htp_fuse16.c", f"{HX}/htp_tf.c",
                                          f"{HX}/htp_dav4.c", f"{HX}/htp_q8.c", f"{HX}/htp_fd.c"],
            "entries": [("htp_kern_prepare", "fp16/int8 (+ opt-in variants)", "chain")],
            "passes": ["htp_fuse16", "htp_fuse_tf", "htp_fuse_dav4", "htp_fd_fuse"]},
}
REF_SOURCES = [f"{K3}/kern_ref.c", f"{K3}/kern_s8_ref.c"]


def _git(*a) -> str:
    try:
        return subprocess.run(["git", "-C", str(env.ROOT), *a], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def kind_blocks(src: Source, fn) -> list[tuple[list[str], int, int]]:
    """[(kinds, start, end)] of `if (... op->kind == K_X ...)` blocks / statements inside fn"""
    res = []
    for m in re.finditer(r"\bif\s*\(", fn.body):
        c0 = m.end() - 1
        c1 = _match(fn.body, c0, "(", ")")
        cond = fn.body[c0:c1 + 1]
        ks = re.findall(r"op->kind\s*==\s*K_([A-Z0-9_]+)", cond)
        if not ks:
            continue
        j = c1 + 1
        while j < len(fn.body) and fn.body[j] in " \t\n":
            j += 1
        end = _match(fn.body, j) if j < len(fn.body) and fn.body[j] == "{" else fn.body.find(";", j)
        res.append((ks, m.start(), end))
    return res


def guards_by_kind(src: Source, fn, depth: int = 2) -> dict:
    """{kind or '*': [guard]} for fn and its callees"""
    out = {}
    blocks = kind_blocks(src, fn)
    for g in src.guards(fn, depth=0):
        line = int(g["at"].rsplit(":", 1)[1])
        ks = None
        for kk, a, b in blocks:
            if src.line_of(fn, a) <= line <= src.line_of(fn, b):
                ks = kk
        for k in ks or ["*"]:
            out.setdefault(k, []).append(g)
    if depth > 0:
        for c in src.callees(fn):
            sites = [m.start() for m in re.finditer(r"\b" + c + r"\s*\(", fn.body)]
            owners = set()
            for st in sites:
                ks = [kk for kk, a, b in blocks if a <= st <= b]
                owners.update(ks[-1] if ks else ["*"])
            for k, gs in guards_by_kind(src, src.funcs[c], depth - 1).items():
                for o in owners:
                    tgt = k if o == "*" else (o if k in ("*", o) else None)
                    if tgt:
                        out.setdefault(tgt, []).extend(gs)
    return out


def _status(stmt: str) -> str:
    s = stmt.strip()
    if re.fullmatch(r"return\s+1\s*;.*", s) or re.fullmatch(r"return\s+1\s*;", s):
        return "kernel"
    if re.match(r"return\s+0\s*;", s):
        return "fallback"
    return "conditional"


def extract_backend(name: str, spec: dict) -> dict:
    src = Source([env.ROOT / p for p in spec["sources"]], env.ROOT)
    kinds, preds = {}, {}
    for entry, storage, how in spec["entries"]:
        fn = src.funcs.get(entry)
        if fn is None:
            continue
        if how == "switch":
            for ks, stmt, off in switch_cases(fn):
                st = _status(stmt)
                callees = [c for c in re.findall(r"\b([a-z_][a-z0-9_]*)\s*\(", stmt) if c in src.funcs]
                guards, flags, fps = [], [], {}
                for c in callees:
                    f = src.funcs[c]
                    gbk = guards_by_kind(src, f)
                    fps[c] = f.sha()
                    flags += src.envs(f)
                    for k in ks:
                        guards += gbk.get(k, []) + gbk.get("*", [])
                # inline conditions of the case statement itself
                for k in ks:
                    kinds.setdefault(k, []).append({
                        "entry": entry, "storage": storage, "status": st, "stmt": stmt[:300],
                        "at": f"{fn.file}:{src.line_of(fn, off)}", "guards": _dedup(guards),
                        "flags": sorted(set(flags + re.findall(r'getenv\("([A-Z0-9_]+)"\)', stmt))),
                        "predicates": fps})
        else:   # chain of predicates: if (pred(...)) { ... return 1; }
            for m in re.finditer(r"if\s*\(\s*(?:op->kind\s*==\s*(K_[A-Z0-9_]+)\s*\)\s*return\s+([a-z_0-9]+)\s*\(|([a-z_0-9]+)\s*\()",
                                 fn.body):
                pred = m.group(2) or m.group(3)
                if pred not in src.funcs or pred in preds:
                    continue
                f = src.funcs[pred]
                preds[pred] = f.sha()
                gbk = guards_by_kind(src, f)
                ks = [m.group(1)[2:]] if m.group(1) else [k for k in src.kinds_in(f) if k not in ("NKINDS",)]
                for k in ks:
                    kinds.setdefault(k, []).append({
                        "entry": f"{entry} -> {pred}", "storage": storage, "status": "conditional",
                        "stmt": f"{pred}(...)", "at": f"{f.file}:{f.line}",
                        "guards": _dedup(gbk.get(k, []) + gbk.get("*", [])), "flags": src.envs(f),
                        "predicates": {pred: f.sha()}})
    passes = {}
    for p in spec.get("passes", []):
        f = src.funcs.get(p)
        if f:
            passes[p] = {"at": f"{f.file}:{f.line}", "flags": src.envs(f, depth=1), "sha": f.sha(),
                         "kinds": src.kinds_in(f, depth=1)}
    return {"units": spec["units"], "sources": spec["sources"], "kinds": kinds, "passes": passes}


def _dedup(gs):
    seen, out = set(), []
    for g in gs:
        k = (g["cond"], g["at"])
        if k not in seen:
            seen.add(k)
            out.append(g)
    return out


def reference_kinds() -> dict:
    src = Source([env.ROOT / p for p in REF_SOURCES], env.ROOT)
    out = {}
    for fname in ("ref_run32", "k3_s8_ref", "k3_ref_run", "ref_f16"):
        f = src.funcs.get(fname)
        if not f:
            continue
        for ks, stmt, off in switch_cases(f):
            for k in ks:
                out.setdefault(k, f"{f.file}:{src.line_of(f, off)}")
        for m in re.finditer(r"op->kind\s*==\s*K_([A-Z0-9_]+)\s*\)\s*\{?\s*([a-z_0-9]+)\s*\(", f.body):
            out.setdefault(m.group(1), f"{f.file}:{src.line_of(f, m.start())}")
    return out


def world_a() -> dict:
    """curated kernels per target directory and the KernelSpec op list"""
    kd = env.ROOT / "kernels"
    targets = {}
    for d in sorted(p for p in kd.iterdir() if p.is_dir()):
        ops = {}
        for f in sorted(d.glob("*.c")):
            stem = f.stem
            pre = d.name + "_"
            if not stem.startswith(pre):
                continue
            rest = stem[len(pre):]
            ops.setdefault(rest, []).append(f.name)
        targets[d.name] = {"files": sum(len(v) for v in ops.values()), "stems": sorted(ops)}
    spec_ops = []
    try:
        txt = (env.ROOT / "pipeline" / "reference_kernels.py").read_text()
        spec_ops = sorted(set(re.findall(r'KernelSpec\(\s*op\s*=\s*"([a-z0-9_]+)"', txt)))
        if not spec_ops:
            spec_ops = sorted(set(re.findall(r'^\s+op="([a-z0-9_]+)"', txt, re.M)))
    except OSError:
        pass
    # resolve file stems into (op, algorithm) using the KernelSpec op names (longest match)
    for t, v in targets.items():
        res = {}
        for stem in v["stems"]:
            op = max((o for o in spec_ops if stem == o or stem.startswith(o + "_")), key=len, default=None)
            alg = stem[len(op) + 1:] if op and stem != op else ("" if op else None)
            res.setdefault(op or f"?{stem}", []).append(alg or "direct")
        v["ops"] = res
        del v["stems"]
    return {"spec_ops": spec_ops, "targets": targets,
            "fallback": "no curated file for (target, op) -> scalar reference (scripts/check_kernel_coverage.py gate)"}


def extract() -> dict:
    from .plan import enum_to_kind, kind_names
    kn = kind_names()
    up = enum_to_kind()
    back = {n: extract_backend(n, s) for n, s in BACKEND_SPECS.items()}
    ref = reference_kinds()
    matrix = {}
    for K, k in up.items():
        row = {"reference": "yes" if K in ref else "no"}
        for b, d in back.items():
            v = d["kinds"].get(K, [])
            if not v:
                row[b] = "fallback"
            else:
                sts = {x["status"] for x in v}
                row[b] = "kernel" if sts == {"kernel"} else "fallback" if sts == {"fallback"} else "conditional"
        matrix[k] = row
    return {"generated": {"git": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
                          "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")},
            "kinds": kn, "matrix": matrix,
            "backends": {b: {**d, "kinds": {up.get(K, K.lower()): v for K, v in d["kinds"].items()}} for b, d in back.items()},
            "reference": {up.get(K, K.lower()): at for K, at in ref.items()}, "world_a": world_a()}


def fingerprints(cov: dict) -> dict:
    """predicate body hashes per backend (for drift checks of curated notes against the code)"""
    fp = {}
    for b, d in cov["backends"].items():
        for k, vs in d["kinds"].items():
            for v in vs:
                for p, h in v.get("predicates", {}).items():
                    fp[f"{b}:{p}"] = h
    return fp


def to_markdown(cov: dict, probes: dict | None = None) -> str:
    bs = list(cov["backends"])
    L = ["# ModelBlaster coverage matrix", "",
         f"Generated from `{cov['generated']['git'][:12]}`{' (dirty tree)' if cov['generated']['dirty'] else ''} "
         f"by `tools/coverage_matrix.py`. Do not edit by hand.", "",
         "Static view of the plan-interpreter backends: `kernel` = the backend's prepare takes every op of the kind, "
         "`conditional` = taken when the guards below hold (shape / dtype / flags), `fallback` = always the CPU "
         "reference (`harness_k3ir/src/kern_ref.c`). The authoritative answer for a concrete plan is "
         "`tools/coverage_matrix.py query --plan P` (the backend's own preparation code).", "",
         "| kind | ref | " + " | ".join(bs) + " |", "|---|---|" + "---|" * len(bs)]
    sym = {"kernel": "kernel", "conditional": "cond.", "fallback": "-"}
    for k, row in cov["matrix"].items():
        if k == "view":
            continue
        L.append(f"| {k} | {row['reference']} | " + " | ".join(sym[row[b]] for b in bs) + " |")
    if probes:
        L += ["", "## Probe results (synthetic ops placed by each backend's own preparation code)", "",
              "| case | variant | " + " | ".join(probes["backends"]) + " |", "|---|---|" + "---|" * len(probes["backends"])]
        for r in probes["rows"]:
            L.append(f"| {r['case']} | {r['variant']} | " + " | ".join(r["cells"].get(b, "") for b in probes["backends"]) + " |")
        if probes.get("expectations"):
            L += ["", "### Known-gap expectations", "", "| gap | expectation | result |", "|---|---|---|"]
            for e in probes["expectations"]:
                st = ("yes" if e["ok"] else "no") if e.get("info") else ("PASS" if e["ok"] else "FAIL")
                L.append(f"| {e['gap']} | {e['expect']} | {st}: {e['got']} |")
    L += ["", "## Conditions per backend", ""]
    for b, d in cov["backends"].items():
        L += [f"### {b}", "", f"Sources: {', '.join('`' + s + '`' for s in d['sources'])}. "
              f"Model-level passes: {', '.join('`' + p + '`' for p in d['passes']) or 'none'}.", ""]
        for k, vs in sorted(d["kinds"].items()):
            for v in vs:
                fl = f" flags: {', '.join(v['flags'])}" if v["flags"] else ""
                L.append(f"- **{k}** ({v['storage']}, `{v['entry']}`, {v['at']}): `{v['stmt'][:120]}`{fl}")
                for g in v["guards"][:12]:
                    L.append(f"  - refuses if `{g['cond'][:140]}` ({g['at']})")
                if len(v["guards"]) > 12:
                    L.append(f"  - ... {len(v['guards']) - 12} more (JSON)")
        L.append("")
    wa = cov["world_a"]
    L += ["## Codegen pipeline (world A) curated kernels", "",
          "A (target, op) without a curated file runs the scalar reference of its KernelSpec "
          "(`scripts/check_kernel_coverage.py` gates builds that run mostly reference code).", "",
          "| target | files | ops |", "|---|---|---|"]
    for t, v in wa["targets"].items():
        L.append(f"| {t} | {v['files']} | {', '.join(sorted(v['ops']))} |")
    return "\n".join(L) + "\n"


def save(cov: dict, out_json: str, out_md: str | None = None, probes: dict | None = None):
    if probes:
        cov = dict(cov, probes=probes)
    Path(out_json).write_text(json.dumps(cov, indent=1))
    if out_md:
        Path(out_md).write_text(to_markdown(cov, probes))
