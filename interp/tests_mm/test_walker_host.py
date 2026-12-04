#!/usr/bin/env python3
"""Host tests of the multi-model walker (mb-interp mm) with synthetic models: team fork-join correctness, dependency
order, gates, shedding, the watchdog, and random list-scheduled tables (deadlock / lost-wake stress).
  python3 tests_mm/test_walker_host.py BUILD/mb-interp_host WORKDIR"""
import json
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mm_tools as mt  # noqa: E402

BIN = W = None
fails = []


def run(tables, extra=(), timeout=120):
    mf = f"{W}/models.txt"
    open(mf, "w").write("model sa synth 0 0 8 4000\nmodel sb synth 0 0 6 20000\nmodel sc synth 0 0 4 100000\n")
    cmd = [BIN, "mm", "--models", mf, "--tables", ",".join(tables), "--out", f"{W}/out", *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p


def check_trace(table, trace, expect_all=True, tol_ns=0):
    T = mt.read_table(table)
    rows = mt.trace_rows(trace)
    ends = {(int(r["entry"]), int(r["epoch"])): (int(r["start_ns"]), int(r["end_ns"]), int(r["status"])) for r in rows}
    bad = 0
    for e in T["ents"]:
        for ep in range(T["epochs"]):
            if (e["id"], ep) not in ends:
                if expect_all:
                    bad += 1
                continue
            s, _, st = ends[(e["id"], ep)]
            for p, eoff in e["preds"]:
                pe = ep - eoff
                if pe < 0:
                    continue
                if (p, pe) not in ends or ends[(p, pe)][1] > s + tol_ns:
                    bad += 1
    return bad, len(rows)


def synth_table(path, H, epochs, warm, seed, n_jobs=12, shed_dur=None, lanes=None):
    rnd = random.Random(seed)
    nodes = [("na", "sa", H / 4, H / 4), ("nb", "sb", H / 2, H / 2), ("nc", "sc", H, H)]
    groups = {"sa": [(0, 3), (3, 6), (6, 8)], "sb": [(0, 2), (2, 6)], "sc": [(0, 4)]}
    dur = {"sa": 0.3, "sb": 0.8, "sc": 2.0}
    blocks = [[0], [1], [2], [3], [0, 1], [2, 3], [0, 1, 2, 3], [8], [9], [8, 9], [10, 11], [8, 9, 10, 11]]
    free = {c: 0.0 for c in [0, 1, 2, 3, 8, 9, 10, 11]}
    ents, njobs, last = [], 0, {}
    jobs = []
    for name, model, P, D in nodes:
        for inst in range(int(round(H / P))):
            jobs.append((inst * P, name, model, inst, P, D))
    jobs.sort()
    ninst = {n[0]: int(round(H / n[2])) for n in nodes}
    for rel, name, model, inst, P, D in jobs:
        t = rel
        gr = groups[model]
        first = len(ents)
        d = [dur[model] * (u1 - u0) / gr[-1][1] for u0, u1 in gr]
        for g, (u0, u1) in enumerate(gr):
            b = rnd.choice(blocks)
            if lanes and name in lanes:            # S8c: lane entries on one hart, own lane walker (not in free[])
                b = [rnd.choice([0, 1, 2, 3, 8, 9, 10, 11])]
            st = max([t] + ([free[c] for c in b] if not (lanes and name in lanes) else []))
            for c in b:
                if not (lanes and name in lanes):
                    free[c] = st + d[g]
            preds = [(len(ents) - 1, 0)] if g else []
            ents.append(mt.Entry(id=len(ents), node=name, inst=inst, group=g, job=njobs, u0=u0, u1=u1, start=st,
                                 dur=d[g], rem=sum(d[g:]), rel=rel, dl=rel + D, root=(g == 0), cpus=b, preds=preds))
            t = st + d[g]
        last[(name, inst)] = len(ents) - 1
        njobs += 1
    for e in ents:
        if e.group == 0:
            if e.inst > 0:
                e.preds.append((last[(e.node, e.inst - 1)], 0))
            else:
                e.preds.append((last[(e.node, ninst[e.node] - 1)], 1))
    mt.write_table(path, H, epochs, warm, 0.0, nodes, njobs, ents, lanes=lanes)
    return ents


def main():
    global BIN, W
    BIN, W = sys.argv[1], sys.argv[2]
    os.makedirs(W, exist_ok=True)
    # 1. random list-scheduled tables, no shedding: every entry runs, every edge respected, synth results exact
    tabs = []
    for s in range(6):
        p = f"{W}/rand{s}.txt"
        synth_table(p, 40.0, 25, 1, s)
        tabs.append(p)
    r = run(tabs)
    print(r.stdout[-1500:], r.stderr[-800:])
    for i, t in enumerate(tabs):
        bad, n = check_trace(t, f"{W}/out.{i}.csv")
        print(f"rand{i}: records={n} order_violations_or_missing={bad}")
        if bad:
            fails.append(f"rand{i}")
    if "bad_items=0" not in r.stdout or "bad_items=" in r.stdout.replace("bad_items=0", ""):
        fails.append("synth results")
    if r.returncode:
        fails.append(f"rc {r.returncode}")
    # 2. overload + shedding: a 4x shorter hyperperiod than the work needs; with --shed 1 the walk must finish on time
    p = f"{W}/over.txt"
    synth_table(p, 8.0, 40, 1, 7)
    r0 = run([p], ["--shed", "0", "--grace-s", "1"])
    a0 = mt.analyze(f"{W}/out.0.csv", p)
    r1 = run([p], ["--shed", "1", "--grace-s", "1"])
    a1 = mt.analyze(f"{W}/out.0.csv", p)
    print("overload shed=0:", {n: (v["late"], v["dropped"], v["stopped"]) for n, v in a0["nodes"].items()})
    print("overload shed=1:", {n: (v["late"], v["dropped"], v["stopped"]) for n, v in a1["nodes"].items()})
    bad, _ = check_trace(p, f"{W}/out.0.csv", expect_all=False)
    if bad:
        fails.append("shed order")
    if r1.returncode or r0.returncode:
        fails.append("overload rc")
    # 3. (A16a) S8 / S8c priority lanes: node na on its own lane walkers (width 1), random tables; every entry runs,
    # every edge (incl. cross-walker) respected, synth results exact
    tabs = []
    for s in range(6):
        p = f"{W}/lane{s}.txt"
        synth_table(p, 40.0, 25, 1, 100 + s, lanes={"na": 1})
        tabs.append(p)
    r = run(tabs)
    for i, t in enumerate(tabs):
        bad, n = check_trace(t, f"{W}/out.{i}.csv")
        print(f"lane{i}: records={n} order_violations_or_missing={bad}")
        if bad:
            fails.append(f"lane{i}")
    if "bad_items=0" not in r.stdout or "bad_items=" in r.stdout.replace("bad_items=0", "") or r.returncode:
        fails.append(f"lane synth results / rc {r.returncode}")
    print([l for l in r.stdout.splitlines() if "lane=1" in l][:2])
    if not any("lane=1" in l for l in r.stdout.splitlines()):
        fails.append("no lane walker ran")
    # 4. the A16a tables as deployed label hart h's lane list 16 + h (now 32 + h, 16-23 being proxy harts); k3mm
    # still reads them as lane lists
    tabs = []
    for s in range(3):
        p, q = f"{W}/lane{s}.txt", f"{W}/lane16_{s}.txt"
        txt = open(p).read().splitlines()
        txt = [f"l {int(l.split()[1]) - 16} " + " ".join(l.split()[2:]) if l.startswith("l ") and int(l.split()[1]) >= 32
               else l for l in txt]
        open(q, "w").write("\n".join(txt) + "\n")
        tabs.append(q)
    r = run(tabs)
    for i, t in enumerate(tabs):
        bad, n = check_trace(t, f"{W}/out.{i}.csv")
        print(f"lane16_{i}: records={n} order_violations_or_missing={bad}")
        if bad:
            fails.append(f"lane16_{i}")
    if "bad_items=0" not in r.stdout or "bad_items=" in r.stdout.replace("bad_items=0", "") or r.returncode:
        fails.append(f"lane16 synth results / rc {r.returncode}")
    print("FAILS:", fails if fails else "none")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
