#!/usr/bin/env python3
"""Host test of the A43d per-model args line (mb-interp mm): parsing, copy selection, refusal of bad lines, and no change
without args lines (outputs byte-equal to a run of the same table without the line, where the flag has no host effect).
  python3 tests_mm/test_args_host.py BUILD/mb-interp_host PLAN_PREFIX INPUT.bin WORKDIR"""
import os, subprocess, sys, filecmp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mm_tools as mt  # noqa: E402
BIN, PLAN, INP, W = sys.argv[1:5]
os.makedirs(W, exist_ok=True)
fails = []
E = mt.Entry
tab = f"{W}/t.txt"
mt.write_table(tab, 0.0, 2, 1, 0.0, [("net", "net", 1e6, 1e6)], 1,
               [E(id=0, node="net", inst=0, group=0, job=0, u0=0, u1=1, cpus=[8], start=0.0, dur=1.0, rem=0.0, rel=0.0,
                  dl=1e6, root=True)])
nu = None


def run(extra_line, name, args=()):
    mf = f"{W}/m_{name}.txt"
    open(mf, "w").write(f"model net run 0 0 {PLAN} {INP}\n" + extra_line)
    out = f"{W}/o_{name}"
    return subprocess.run([BIN, "mm", "--models", mf, "--tables", tab, "--out", out, "--dump", out, *args],
                          capture_output=True, text=True, timeout=1800), f"{out}.net.out"


def check(label, ok):
    print(("PASS " if ok else "FAIL ") + label); ok or fails.append(label)


p0, o0 = run("", "plain")
check("plain run", p0.returncode == 0)
p1, o1 = run("args net A --opt-mask -1 --layout 0\n", "args_A")
check("args line parsed (MMARGS)", p1.returncode == 0 and "MMARGS net copies=A n=4" in p1.stdout)
check("args (no host effect) leaves the output byte-equal", filecmp.cmp(o0, o1, False))
p2, _ = run("args net Q --x 1\n", "bad_copies")
check("bad copies refused", p2.returncode == 2 and "bad args copies" in p2.stderr)
p3, _ = run("args nosuch * --x 1\n", "bad_model")
check("unknown model refused", p3.returncode == 2 and "no model nosuch" in p3.stderr)
p4, o4 = run("args net * --layout 0\n", "args_star", ("--layout", "0"))
check("args * with command-line flags: same output", p4.returncode == 0 and filecmp.cmp(o0, o4, False))
print("ARGS_HOST", "OK" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
