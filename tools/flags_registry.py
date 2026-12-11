#!/usr/bin/env python3
"""Flag contracts: tools/flags/registry.yaml lists every runtime environment variable and -D build switch the code
reads, with its default, numerics effect, backends, since-commit and a one-line description; docs/FLAGS.md is
generated from it.

  flags_registry.py check        every flag found in the tracked sources is in the registry (exit 1 otherwise; also
                                 lists registry entries no longer in the code, and FLAGS.md drift)
  flags_registry.py bootstrap    add missing flags with scanned fields (kind, default, backends, since, doc); curated
                                 fields of existing entries are never touched
  flags_registry.py md [OUT]     write docs/FLAGS.md
  flags_registry.py show NAME    the registry entry and where the code reads it

numerics: byte-identical (outputs unchanged vs the default), changes (opt-in numerics: bounded error, reviewed per
model), instrumentation (logs / traces only), debug (A/B or bisection switch, not for deployment), build (build mode /
platform), compile (affects IR generation in the pipeline), tooling (LLM / benchmark / FireSim infrastructure, no
effect on a compiled model), external (a variable of another tool), unknown (not yet classified: check before relying
on it). kind: env, define (-D), cli (a runtime command-line switch, curated by hand: not scanned)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mbtool import env  # noqa: E402
from mbtool import flags as F  # noqa: E402

REG = env.ROOT / "tools" / "flags" / "registry.yaml"
MD = env.ROOT / "docs" / "FLAGS.md"
NUMERICS = ("byte-identical", "changes", "instrumentation", "debug", "build", "compile", "tooling", "external", "unknown")
EXTERNAL = {"HOME", "USER", "TMPDIR", "PYTHONPATH", "CC", "CXX", "PATH", "OMP_NUM_THREADS", "CUDA_HOME", "NVCC",
            "HF_HOME", "HF_TOKEN", "AWS_REGION", "AWS_BEARER_TOKEN_BEDROCK", "AWS_PROFILE", "SPIKE", "CROSS", "PY",
            "RISCV", "CHIPYARD_ROOT", "GLSLC", "VULKAN_SDK", "LEROBOT_ROOT", "HOST_CC"}


def load() -> dict:
    if not REG.exists():
        return {"flags": {}}
    d = yaml.safe_load(REG.read_text()) or {}
    d.setdefault("flags", {})
    return d


def save(d: dict):
    hdr = ("# ModelBlaster flag registry: one entry per runtime environment variable / -D build switch the code reads.\n"
           "# Edit by hand (default, numerics, backends, owner, doc); `tools/flags_registry.py bootstrap` adds new flags\n"
           "# with scanned fields, `check` (CI) fails when the code reads a flag that is missing here, and\n"
           "# `md` regenerates docs/FLAGS.md. numerics: " + ", ".join(NUMERICS) + ".\n")
    REG.write_text(hdr + yaml.safe_dump(d, sort_keys=True, width=118, allow_unicode=True))


def _backends(files) -> list[str]:
    b = set()
    for f in files:
        if f.startswith("harness_hexagon"):
            b.add("htp")
        elif f.startswith(("harness_adreno", "harness_gpu16")):
            b.add("adreno")
        elif "kern_neon" in f or "neon16" in f:
            b.add("neon_a78")
        elif f.startswith(("harness_k3ir", "interp")):   # the plan interpreter (interp/, formerly harness_k3ir/)
            b.add("k3ir")
        elif f.startswith("kernels/"):
            b.add(f.split("/")[1])
        elif f.startswith(("pipeline", "models", "gpu_eval", "src")):
            b.add("compile")
        else:
            b.add(f.split("/")[0])
    return sorted(b)


def _default_and_doc(name: str, files: dict) -> tuple[str | None, str | None]:
    for f, lines in files.items():
        try:
            src = (env.ROOT / f).read_text(errors="replace").split("\n")
        except OSError:
            continue
        for ln in lines:
            s = src[ln - 1]
            m = (re.search(r'getenv\("' + name + r'"\)\s*\?\s*[^:;]+:\s*([^;)]+)', s)
                 or re.search(r"""os\.environ\.get\(\s*["']""" + name + r"""["']\s*,\s*([^)]+)\)""", s)
                 or re.search(r"""os\.getenv\(\s*["']""" + name + r"""["']\s*,\s*([^)]+)\)""", s))
            doc = re.search(r"(?:/\*|//|#)\s*(.+?)\s*(?:\*/)?$", s)
            dflt = m.group(1).strip().strip("'\"") if m else None
            return dflt, (doc.group(1)[:200] if doc else None)
    return None, None


def bootstrap() -> int:
    d = load()
    scan = F.scan()
    new = [n for n in scan if n not in d["flags"]]
    since = F.first_commits(new) if new else {}
    for n in new:
        v = scan[n]
        dflt, doc = _default_and_doc(n, v["files"])
        d["flags"][n] = {"kind": v["kind"], "default": v["default"] or dflt, "numerics": "external" if n in EXTERNAL else "unknown",
                         "backends": _backends(v["files"]), "since": since.get(n), "owner": None, "doc": doc}
    save(d)
    print(f"registry: {len(d['flags'])} flags ({len(new)} added)")
    return 0


def check() -> int:
    d = load()
    scan = F.scan()
    missing = [n for n in scan if n not in d["flags"]]
    stale = [n for n, e in d["flags"].items() if n not in scan and e.get("kind") != "cli"]
    bad = [n for n, e in d["flags"].items() if e.get("numerics") not in NUMERICS]
    unknown = [n for n, e in d["flags"].items() if e.get("numerics") == "unknown"]
    md_drift = not MD.exists() or MD.read_text() != render(d)
    for n in missing:
        files = ", ".join(f"{f}:{','.join(map(str, ls[:3]))}" for f, ls in list(scan[n]["files"].items())[:3])
        print(f"MISSING {n} ({scan[n]['kind']}) read at {files}: add it to {REG.relative_to(env.ROOT)} "
              "(tools/flags_registry.py bootstrap, then fill default / numerics / doc)")
    for n in bad:
        print(f"INVALID {n}: numerics must be one of {NUMERICS}")
    for n in stale:
        print(f"STALE   {n}: in the registry but no longer read by the code (remove it or mark kind: cli)")
    if md_drift:
        print("DRIFT   docs/FLAGS.md differs from the registry: run tools/flags_registry.py md")
    print(f"flags: {len(scan)} read by the code, {len(d['flags'])} registered, {len(missing)} missing, {len(stale)} stale, "
          f"{len(unknown)} unclassified (numerics: unknown)")
    return 1 if (missing or bad or md_drift) else 0


def render(d: dict) -> str:
    fl = d["flags"]
    L = ["# ModelBlaster flags", "",
         "Generated from `tools/flags/registry.yaml` by `tools/flags_registry.py md`; do not edit by hand. CI "
         "(`tools/flags_registry.py check`) fails when the code reads an environment variable or `-D` switch that is not in "
         "the registry.", "",
         "Numerics: **byte-identical** = outputs unchanged against the default; **changes** = opt-in numerics (bounded "
         "error, reviewed per model, needs a closed-loop check before a deployed model uses it); **instrumentation**, "
         "**debug** (A/B or bisection only), **build**, **compile** (IR generation), **tooling**, **external** (another tool's "
         "variable), **unknown** (not classified yet: check the code before relying on it).", ""]
    counts = {}
    for e in fl.values():
        counts[e.get("numerics")] = counts.get(e.get("numerics"), 0) + 1
    L.append("Totals: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda x: str(x[0]))) + ".")
    groups = {}
    for n, e in fl.items():
        groups.setdefault(n.split("_")[0] if e.get("kind") != "cli" else "CLI", []).append((n, e))
    order = sorted(groups, key=lambda g: (-len(groups[g]), g))
    for g in order:
        L += ["", f"## {g}", "", "| flag | kind | default | numerics | backends | since | description |", "|---|---|---|---|---|---|---|"]
        for n, e in sorted(groups[g]):
            doc = (e.get("doc") or "").replace("|", "\\|")
            dflt = str(e.get("default")) if e.get("default") is not None else ""
            L.append(f"| `{n}` | {e.get('kind')} | {dflt.replace('|', '/')[:40]} | {e.get('numerics')} | "
                     f"{', '.join(e.get('backends') or [])} | {(e.get('since') or '')[:8]} | {doc[:160]} |")
    return "\n".join(L) + "\n"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    c = sys.argv[1]
    if c == "check":
        return check()
    if c == "bootstrap":
        return bootstrap()
    if c == "md":
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else MD
        out.write_text(render(load()))
        print(f"wrote {out}")
        return 0
    if c == "show":
        n = sys.argv[2]
        print(yaml.safe_dump({n: load()["flags"].get(n)}, sort_keys=False))
        print(F.scan().get(n, {}).get("files"))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
