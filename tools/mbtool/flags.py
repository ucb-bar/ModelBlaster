"""Flag inventory: every runtime environment variable and compile-time -D switch the code reads, scanned from the
tracked sources, and the registry (tools/flags/registry.yaml) that gives each one a written contract."""
from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from pathlib import Path

from . import env

SCAN_DIRS = ("pipeline", "harness", "harness_adreno", "harness_gpu16", "harness_hexagon", "harness_k3ir", "interp",
             "harness_linux", "harness_microros", "harness_multi", "harness_shared_input", "harness_xpurt", "kernels",
             "runtime", "scripts", "models", "src", "cores", "validation", "optimize", "gpu_eval", "benchmarks",
             "mb_datasets", "microbench", "tools", "bench")
SKIP = ("third_party/", "notes/", "interp/src/", "/cache/", "bench/level1/", "tools/dryrun/sdkstub/")
MACRO_PREFIX = ("MB_", "MBH_", "K3_", "HTP_", "AOCL_", "XK_", "MODELBLASTER_", "XPURT_", "MBHTP_")
# getenv and the runtimes' wrappers (envi, noenv, tf_noenv, d4_noenv, htp_genv: per-graph NAME_<tag> overrides)
ENV_C = re.compile(r'\b(?:getenv|[a-z_0-9]*env[a-z_0-9]*)\(\s*(?:[A-Za-z_>\-]+\s*,\s*)?"([A-Z][A-Z0-9_]+)"')
ENV_PY = re.compile(r"""os\.(?:environ\.get|getenv|environ\.setdefault|environ\.pop)\(\s*["']([A-Z][A-Z0-9_]+)["']|os\.environ\[\s*["']([A-Z][A-Z0-9_]+)["']\s*\]|["']([A-Z][A-Z0-9_]+)["']\s+in\s+os\.environ""")
ENV_SH = re.compile(r"\$\{([A-Z][A-Z0-9_]*(?:_[A-Z0-9]+)+):[-=]")
COND = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b(.*)$", re.M)
DEFINE = re.compile(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(.*)$", re.M)


def tracked_files() -> list[str]:
    r = subprocess.run(["git", "-C", str(env.ROOT), "ls-files", *SCAN_DIRS], capture_output=True, text=True)
    return [f for f in r.stdout.split() if not any(s in f for s in SKIP)]


def scan() -> dict:
    """{name: {"kind": "env"|"define", "files": {file: [lines]}, "default": str|None}}"""
    found = defaultdict(lambda: {"kind": None, "files": defaultdict(list), "default": None})
    defined_plain = defaultdict(set)      # macro -> files that #define it outside an #ifndef-default block
    for f in tracked_files():
        p = env.ROOT / f
        if p.suffix not in (".c", ".h", ".cc", ".cpp", ".py", ".sh", ".cl") and p.name != "Makefile":
            continue
        try:
            s = p.read_text(errors="replace")
        except OSError:
            continue
        if p.suffix in (".c", ".h", ".cc", ".cpp", ".cl"):
            for m in ENV_C.finditer(s):
                _add(found, m.group(1), "env", f, s, m.start())
            lines = s.split("\n")
            for m in COND.finditer(s):
                for name in re.findall(r"\b([A-Z][A-Z0-9_]+)\b", m.group(1)):
                    if name.startswith(MACRO_PREFIX):
                        _add(found, name, "define", f, s, m.start())
            for m in DEFINE.finditer(s):
                name = m.group(1)
                if not name.startswith(MACRO_PREFIX):
                    continue
                ln = s.count("\n", 0, m.start())
                prev = lines[ln - 1].strip() if ln > 0 else ""
                if re.match(r"#\s*ifndef\s+" + name + r"\b", prev):
                    val = m.group(2).strip()
                    if val:       # `#ifndef X / #define X value`: a tunable with a default
                        found[name]["default"] = found[name]["default"] or re.sub(r"\s*/[*/].*$", "", val)
                    else:          # include guard
                        defined_plain[name].add(f)
                else:
                    defined_plain[name].add(f)
        elif p.suffix == ".py":
            for m in ENV_PY.finditer(s):
                _add(found, m.group(1) or m.group(2) or m.group(3), "env", f, s, m.start())
        else:  # shell / Makefile: -DNAME
            for m in re.finditer(r"-D([A-Z][A-Z0-9_]+)", s):
                if m.group(1).startswith(MACRO_PREFIX):
                    _add(found, m.group(1), "define", f, s, m.start())
    out = {}
    for name, d in found.items():
        if d["kind"] == "define" and name in defined_plain and d["default"] is None:
            # #defined by the sources themselves (constants, guards, internal switches): not a build flag
            continue
        out[name] = {"kind": d["kind"], "files": {k: sorted(set(v)) for k, v in sorted(d["files"].items())},
                     "default": d["default"]}
    return dict(sorted(out.items()))


def _add(found, name, kind, f, s, off):
    d = found[name]
    d["kind"] = d["kind"] or kind
    if kind == "env":
        d["kind"] = "env"
    d["files"][f].append(s.count("\n", 0, off) + 1)


def first_commits(names: list[str]) -> dict:
    """name -> the first commit (oldest) whose diff adds a line containing it (one pass over the history)"""
    want = set(names)
    pat = re.compile(r"\b(" + "|".join(sorted((re.escape(n) for n in want), key=len, reverse=True)) + r")\b") if want else None
    res = {}
    if not pat:
        return res
    p = subprocess.Popen(["git", "-C", str(env.ROOT), "log", "--reverse", "--format=@@C %h %ad", "--date=short", "-p",
                          "--unified=0", "--no-color", "--", *SCAN_DIRS], stdout=subprocess.PIPE, text=True,
                         errors="replace")
    cur = None
    for line in p.stdout:
        if line.startswith("@@C "):
            cur = line[4:].strip()
        elif line.startswith("+") and not line.startswith("+++") and cur:
            for m in pat.finditer(line):
                n = m.group(1)
                if n not in res:
                    res[n] = cur
                    if len(res) == len(want):
                        p.kill()
                        return res
    p.wait()
    return res
