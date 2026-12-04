#!/usr/bin/env python3
"""Host test of the A43a dc table / models format (mb-interp mm): MMTABLE 3 IMPL fields, dc model lines, and the walker's
validation (impl 1 only on the A100, only for dc models, every entry of a dc model impl 1); MMTABLE 1 / 2 unchanged.
  python3 tests_mm/test_dc_table_host.py BUILD/mb-interp_host WORKDIR"""
import os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mm_tools as mt  # noqa: E402

BIN, W = sys.argv[1], sys.argv[2]
os.makedirs(W, exist_ok=True)
fails = []


def models(dc):
    mf = f"{W}/models_{int(dc)}.txt"
    open(mf, "w").write("model sa synth 0 0 8 4000\nmodel sb synth 0 0 6 20000\n" + ("dc sb 16\n" if dc else ""))
    return mf


def table(name, dc_nodes, sb_cpus, ver_override=None):
    ents = []
    E = mt.Entry
    a = E(id=0, node="sa", inst=0, group=0, job=0, u0=0, u1=8, cpus=[0], start=0.0, dur=0.5, rem=0.0, rel=0.0, dl=10.0, root=True)
    b = E(id=1, node="sb", inst=0, group=0, job=1, u0=0, u1=6, cpus=sb_cpus, start=0.0, dur=0.5, rem=0.0, rel=0.0, dl=10.0, root=True)
    ents = [a, b]
    p = f"{W}/{name}.txt"
    mt.write_table(p, 20.0, 2, 1, 0.0, [("sa", "sa", 20.0, 20.0), ("sb", "sb", 20.0, 20.0)], 2, ents, dc_nodes=dc_nodes)
    if ver_override:
        t = open(p).read().replace("MMTABLE 3", f"MMTABLE {ver_override}", 1); open(p, "w").write(t)
    return p


def run(mf, tab):
    return subprocess.run([BIN, "mm", "--models", mf, "--tables", tab, "--out", f"{W}/o_{os.path.basename(tab)}"],
                          capture_output=True, text=True, timeout=120)


def expect(label, p, ok, msg=None):
    good = (p.returncode == 0) == ok and (msg is None or msg in p.stderr)
    print(("PASS " if good else "FAIL ") + label, p.returncode, p.stderr.strip()[-120:])
    if not good:
        fails.append(label)


# MMTABLE 1 without dc lines: unchanged behaviour
t1 = table("v1", None, [8, 9]); assert open(t1).readline().strip() == "MMTABLE 1"
expect("v1 table, no dc", run(models(False), t1), True)
# MMTABLE 3: dc model sb on the A100, impl 1
t3 = table("v3", {"sb"}, [8, 9]); assert open(t3).readline().strip() == "MMTABLE 3"
T = mt.read_table(t3); assert [e["impl"] for e in T["ents"]] == [0, 1], T["ents"]
expect("v3 dc model on A100 impl 1", run(models(True), t3), True)
# dc model in a v1 table (impl 0): refused (one implementation per job)
expect("dc model, impl 0 refused", run(models(True), t1), False, "dc model entry without impl 1")
# impl 1 for a model without a dc line: refused
expect("impl 1 without dc line refused", run(models(False), t3), False, "without a dc line")
# impl 1 on the X100: refused (written by hand: write_table asserts)
t3x = f"{W}/v3x.txt"
open(t3x, "w").write(open(t3).read().replace("2 8 9", "2 1 2", 1).replace("l 8 1 1\nl 9 1 1\n", "l 1 1 1\nl 2 1 1\n"))
expect("impl 1 on X100 refused", run(models(True), t3x), False, "impl 1 entry on the X100")
# write_table refuses a dc node on the X100
try:
    table("bad", {"sb"}, [1, 2]); fails.append("write_table accepted X100 dc entry"); print("FAIL write_table assert")
except AssertionError:
    print("PASS write_table refuses X100 dc entry")
print("DC_TABLE_HOST", "OK" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
