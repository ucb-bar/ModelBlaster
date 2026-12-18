#!/usr/bin/env python3
"""Tools of the plan interpreter's multi-model walker (mb-interp mm, core/mb_interp_mm.c): tables, op groups, profiles, XPU-RT export, interference.

  units LOG... --out UNITS.json            parse UNIT / MMMODEL lines of `mb-interp mm --units`
  cuts UNITS.json OPTIME_LOG --groups m=G,... --out GROUPS.json
                                           cost-balanced op groups (safe cuts only) from `--optime` per-unit times
  proftables GROUPS.json --models m,... --kinds X,A --widths 1,2,4,8 --epochs N --warm W --outdir D
                                           one chain table per (model, kind, width): the group profile runs
  profparse GROUPS.json TABLES_DIR TRACE_DIR --out PROFILE.json
                                           median ms per group per (model, kind, width) from the traces
  gen PROFILE.json --nodes node=model,... --out GENROOT [--factors FACTORS.json]
                                           XPU-RT profile tree: chain dispatch graph + results.csv per hw / topology
  spec NODESPEC.json --out SPEC.json [--rate node=hz ...]
                                           group-level XPU-RT spec from a node-level stack spec (same timing)
  table SCHED.json SPEC.json GROUPS.json --nodes node=model,... --out T.txt --epochs E --warm W
                                           a solved XPU-RT schedule -> walker table
  hand SPEC.json GROUPS.json --nodes ... --place node=CPUS,... --out T.txt   hand partition as a walker table
  analyze TRACE.csv TABLE.txt [--stat PREFIX] --json OUT                     per-node metrics of a walker run
Design: /scratch2/dima/k3_mmrt/DESIGN.md.
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import re
import statistics
import sys

KIND_BASE = {"X": 0, "A": 8}
HW = {"X": "ime_k3_x100", "A": "ime_k3_a100"}
WIDTHS = (1, 2, 4, 8)


# ------------------------------------------------------------------------------------------------ tables
class Entry:
    __slots__ = ("id", "node", "inst", "group", "job", "u0", "u1", "start", "dur", "rem", "rel", "dl", "root",
                 "cpus", "preds", "key", "lane")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))
        if self.preds is None:
            self.preds = []


def order_entries(ents):
    """Global order key: virtual start = max(table start, predicted end of same-epoch predecessors), then a
    topological index. Every same-epoch edge goes from a smaller to a strictly larger key."""
    byid = {e.id: e for e in ents}
    indeg = {e.id: 0 for e in ents}
    succ = collections.defaultdict(list)
    for e in ents:
        for p, eoff in e.preds:
            if eoff == 0:
                indeg[e.id] += 1
                succ[p].append(e.id)
    import heapq
    ready = [(byid[i].start, i) for i, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    vstart = {}
    topo = 0
    while ready:
        _, i = heapq.heappop(ready)
        e = byid[i]
        vs = e.start
        for p, eoff in e.preds:
            if eoff == 0:
                vs = max(vs, vstart[p] + byid[p].dur)
        vstart[i] = vs
        e.key = (vs, topo)
        topo += 1
        for s in succ[i]:
            indeg[s] -= 1
            if indeg[s] == 0:
                heapq.heappush(ready, (byid[s].start, s))
    if topo != len(ents):
        raise SystemExit("table has a same-epoch dependency cycle")
    for e in ents:
        for p, eoff in e.preds:
            if eoff == 0 and not byid[p].key < e.key:
                raise SystemExit(f"order key violates edge {p}->{e.id}")


def write_table(path, hyper_ms, epochs, warm, dur_s, nodes, njobs, ents, comment="", lanes=None, dc_nodes=None):
    """nodes: list of (name, model, period_ms, deadline_ms); ents: Entry list with ids 0..M-1.
    lanes: {node: boost} (A16a S8 / S8c): MMTABLE 2, those nodes' entries (width 1, CPU harts 0-15) go to the lane
    list 32 + cpu (k3mm reads the A16a tables' 16 + cpu labels too; 16-23 are the VENTUNO proxy harts).
    dc_nodes: nodes whose model runs its dc copy (A43a): MMTABLE 3, IMPL 1 on every entry of those nodes (A100 only)."""
    order_entries(ents)
    lanes = lanes or {}
    dc_nodes = set(dc_nodes or ())
    for e in ents:
        if e.node in dc_nodes:
            assert min(e.cpus) >= 8, f"dc node {e.node} entry {e.id} on the X100 (A43a: dc models are pinned to the A100)"
    ver = 3 if dc_nodes else (2 if lanes else 1)
    lists = collections.defaultdict(list)
    for e in sorted(ents, key=lambda x: x.key):
        if e.node in lanes:
            assert len(e.cpus) == 1, f"lane entry {e.id} of {e.node} has width {len(e.cpus)} (S8c: single hart)"
            assert e.cpus[0] < 16, f"lane entry {e.id} of {e.node} on proxy hart {e.cpus[0]} (lanes: CPU harts only)"
            lists[32 + e.cpus[0]].append(e.id)
            continue
        for c in e.cpus:
            lists[c].append(e.id)
    nidx = {n[0]: i for i, n in enumerate(nodes)}
    with open(path, "w") as f:
        f.write(f"MMTABLE {ver}\n")
        for line in comment.splitlines():
            f.write(f"# {line}\n")
        f.write(f"hyper_ms {hyper_ms:.6f} epochs {epochs} warm {warm} dur_s {dur_s:.3f}\n")
        f.write(f"nodes {len(nodes)}\n")
        for n in nodes:
            f.write(f"node {n[0]} {n[1]} {n[2]:.6f} {n[3]:.6f}" + (f" {int(lanes.get(n[0], 0))}" if ver >= 2 else "") + "\n")
        f.write(f"jobs {njobs} entries {len(ents)}\n")
        for e in ents:
            preds = " ".join(f"{p} {o}" for p, o in e.preds)
            f.write(f"e {e.id} {nidx[e.node]} {e.inst} {e.group} {e.job} {e.u0} {e.u1} {e.start:.6f} {e.dur:.6f} "
                    f"{e.rem:.6f} {e.rel:.6f} {e.dl:.6f} {int(e.root)} {len(e.cpus)} {' '.join(map(str, e.cpus))} "
                    f"{len(e.preds)} {preds}" + (f" {int(e.node in dc_nodes)}" if ver >= 3 else "") + "\n")
        f.write(f"lists {len(lists)}\n")
        for h in sorted(lists):
            f.write(f"l {h} {len(lists[h])} {' '.join(map(str, lists[h]))}\n")


def read_table(path):
    T = {"nodes": [], "ents": []}
    with open(path) as f:
        toks = []
        for line in f:
            if line.startswith("#"):
                continue
            toks += line.split()
    it = iter(toks)
    nx = lambda: next(it)
    assert nx() == "MMTABLE"
    ver = int(nx())
    assert ver in (1, 2, 3)
    T["version"] = ver
    nx(); T["hyper_ms"] = float(nx()); nx(); T["epochs"] = int(nx()); nx(); T["warm"] = int(nx()); nx()
    T["dur_s"] = float(nx())
    nx(); nn = int(nx())
    for _ in range(nn):
        nx(); T["nodes"].append((nx(), nx(), float(nx()), float(nx())))
        if ver >= 2:
            T.setdefault("lanes", {})[T["nodes"][-1][0]] = int(nx())
    nx(); T["njobs"] = int(nx()); nx(); ne = int(nx())
    for _ in range(ne):
        nx()
        e = dict(id=int(nx()), node=int(nx()), inst=int(nx()), group=int(nx()), job=int(nx()), u0=int(nx()),
                 u1=int(nx()), start=float(nx()), dur=float(nx()), rem=float(nx()), rel=float(nx()), dl=float(nx()),
                 root=int(nx()))
        nc = int(nx())
        e["cpus"] = [int(nx()) for _ in range(nc)]
        npr = int(nx())
        e["preds"] = [(int(nx()), int(nx())) for _ in range(npr)]
        e["impl"] = int(nx()) if ver >= 3 else 0        # A43a: 1 = the model's dc copy
        T["ents"].append(e)
    return T


def cpus_of(kind, width, base_off=0):
    b = KIND_BASE[kind] + base_off
    return list(range(b, b + width))


def chain_entries(node, groups, cpus, job_base=0, eid_base=0, inst=0, durs=None, start=0.0, period=0.0, D=0.0,
                  root_gate=True, prev_last=None):
    """One job of `node` as a chain of group entries on `cpus` (each group: (u0, u1))."""
    out = []
    durs = durs or [1.0] * len(groups)
    t = start
    for g, (u0, u1) in enumerate(groups):
        preds = []
        if g > 0:
            preds.append((eid_base + g - 1, 0))
        elif prev_last is not None:
            preds.append(prev_last)
        out.append(Entry(id=eid_base + g, node=node, inst=inst, group=g, job=job_base, u0=u0, u1=u1, start=t,
                         dur=durs[g], rem=sum(durs[g:]), rel=inst * period, dl=inst * period + D,
                         root=(g == 0 and root_gate), cpus=list(cpus), preds=preds))
        t += durs[g]
    return out


# ------------------------------------------------------------------------------------------------ units / cuts
def parse_units(paths):
    U = {}
    for p in paths:
        for line in open(p):
            w = line.split()
            if not w:
                continue
            if w[0] == "MMMODEL":
                kv = dict(x.split("=") for x in w[2:])
                U.setdefault(w[1], {"units": []})["meta"] = kv
            elif w[0] == "UNIT":
                m = U.setdefault(w[1], {"units": []})
                u = int(w[2])
                rec = {"u": u, "type": w[3], "graph": int(w[4]), "op": int(w[5]), "kind": w[6], "implX": int(w[7]),
                       "implA": int(w[8]), "safe": int(w[9])}
                if u == len(m["units"]):
                    m["units"].append(rec)
                else:  # a later run's dump of the same model: keep the stricter safety
                    m["units"][u]["safe"] = min(m["units"][u]["safe"], rec["safe"])
                    for k in ("implX", "implA"):
                        if rec[k] >= 0:
                            m["units"][u][k] = rec[k]
    return U


def parse_optime(paths):
    T = collections.defaultdict(lambda: collections.defaultdict(dict))
    for p in paths:
        for line in open(p):
            w = line.split()
            if w and w[0] == "OPTIME":
                T[w[1]][w[2]][int(w[3])] = float(w[4])
    return T


def balanced_cuts(cost, safe, G):
    """Cut a unit sequence (cost per unit) into G groups of about equal cost, cutting only before safe units."""
    n = len(cost)
    tot = sum(cost)
    pref = [0.0]
    for c in cost:
        pref.append(pref[-1] + c)
    cuts = []
    for k in range(1, G):
        target = tot * k / G
        lo = cuts[-1] + 1 if cuts else 1
        best = None
        for u in range(lo, n):
            if not safe[u]:
                continue
            d = abs(pref[u] - target)
            if best is None or d < best[0]:
                best = (d, u)
        if best is None:
            break
        cuts.append(best[1])
    b = [0] + cuts + [n]
    return [(b[i], b[i + 1]) for i in range(len(b) - 1)]


# ------------------------------------------------------------------------------------------------ profiles
def profile_tables(groups, models, kinds, widths, epochs, warm, outdir):
    os.makedirs(outdir, exist_ok=True)
    names = []
    for m in models:
        gr = groups[m]["groups"]
        for k in kinds:
            for w in widths:
                ents = chain_entries(m, gr, cpus_of(k, w), root_gate=False)
                ents[0].preds = [(len(gr) - 1, 1)]
                name = f"prof_{m}_{k}{w}"
                write_table(f"{outdir}/{name}.txt", 0.0, epochs, warm, 0.0, [(m, m, 0.0, 0.0)], 1, ents,
                            comment=f"group profile {m} on {k}{w}")
                names.append(name)
    return names


def trace_rows(path):
    return list(csv.DictReader(open(path)))


def group_times(rows, warm, node=None):
    """median ms per group over epochs >= warm (status 0 only), and the median job time (sum per epoch)"""
    per = collections.defaultdict(list)
    job = collections.defaultdict(float)
    for r in rows:
        if node is not None and r["node"] != node:
            continue
        if int(r["epoch"]) < warm or int(r["status"]) != 0:
            continue
        d = (int(r["end_ns"]) - int(r["start_ns"])) / 1e6
        per[int(r["group"])].append(d)
        job[int(r["epoch"])] += d
    G = max(per) + 1 if per else 0
    return [statistics.median(per[g]) for g in range(G)], (statistics.median(job.values()) if job else None), \
        len(job)


def job_spans(rows, warm, node):
    """per epoch: first group start to last group end (ms), completed epochs only"""
    st, en, ng = {}, {}, collections.Counter()
    for r in rows:
        if r["node"] != node or int(r["epoch"]) < warm or int(r["status"]) != 0:
            continue
        ep = int(r["epoch"])
        s, e = int(r["start_ns"]), int(r["end_ns"])
        st[ep] = min(st.get(ep, s), s)
        en[ep] = max(en.get(ep, e), e)
        ng[ep] += 1
    G = max(ng.values()) if ng else 0
    return [(en[ep] - st[ep]) / 1e6 for ep in st if ng[ep] == G]


# ------------------------------------------------------------------------------------------------ XPU-RT export
def write_gen(profile, nodes, out, factors=None):
    """profile[model][kind][width] = [ms per group]; nodes: {node: model}; factors[node][kind][width][g] = factor"""
    for node, model in nodes.items():
        P = profile[model]
        G = len(next(iter(next(iter(P.values())).values())))
        d = f"{out}/vmfb/{node}/spacemit_k3/rvv_k3/{node}.int8"
        os.makedirs(d, exist_ok=True)
        disp = {f"dispatch_{g}": {"id": g, "ordinal": 1, "total": 1,
                                  "dependencies": [f"dispatch_{g - 1}"] if g else []} for g in range(G)}
        json.dump({"dot_file": "", "dispatches": disp}, open(f"{d}/{node}.int8_dispatch_graph.json", "w"), indent=1)
        for kind, byw in P.items():
            hw = HW[kind]
            for w, ms in byw.items():
                w = int(w)
                topo = "topo_" + "_".join(str(i) for i in range(w))
                pd = f"{out}/profile/{hw}/spacemit_k3/{node}/{node}.int8/{node}_spacemit_k3_{hw}_{node}.int8/{topo}"
                os.makedirs(pd, exist_ok=True)
                with open(f"{pd}/results.csv", "w") as f:
                    f.write("dispatch_id,module_name,vmfb_path,mlir_path,mean_time,mean_unit,mean_time_ns,returncode,"
                            "log_path,source,op,shape,cycles,cycles_n,cycles_cv_pct,implementation\n")
                    for g, t in enumerate(ms):
                        fac = 1.0
                        if factors:
                            fac = factors.get(node, {}).get(kind, {}).get(str(w), [1.0] * G)[g]
                        t2 = t * fac
                        f.write(f"{g},{node}$dispatch_{g}_{hw}_k3ir_group,,,{t2:.6f},ms,{t2 * 1e6:.1f},0,,k3,"
                                f"k3ir_group,node={node} group={g},0,3,0,harness_k3ir\n")


def group_spec(nodespec, out, rates=None, hyper=None):
    S = json.load(open(nodespec))
    S["_comment"] = ("k3_mmrt group-level spec: " + S.get("_comment", "") +
                     " Dispatches are op groups (mb-interp mm, k3_mmrt/DESIGN.md); profiles per group, width and kind.")
    for n, v in S["networks"].items():
        v["dispatch_deps_path"] = f"gen/vmfb/{n}/spacemit_k3/rvv_k3/{n}.int8/{n}.int8_dispatch_graph.json"
    if rates:
        for n, hz in rates.items():
            T = 1000.0 / hz
            S["networks"][n]["period"] = T
            S["networks"][n]["window_duration"] = T
            S["_timing"][n]["rate_hz"] = hz
            S["_timing"][n]["deadline_ms"] = T
    H = hyper or S["hyperperiod_ms"]
    S["hyperperiod_ms"] = H
    for n, v in S["networks"].items():
        v["num_instances"] = int(round(H / v["period"]))
    json.dump(S, open(out, "w"), indent=1)
    return S


def split_job(name, known):
    best = None
    for k in known:
        if name.startswith(k) and (name[len(k):].isdigit() or name == k) and (best is None or len(k) > len(best)):
            best = k
    if best is None:
        raise SystemExit(f"job {name}: unknown node")
    return best, int(name[len(best):] or 0)      # an aperiodic network's job has no instance suffix


def hw_cpus(hw):
    out = []
    for m in hw.split("+"):
        k, i = re.match(r"CPU_([PE])#(\d+)", m).groups()
        out.append(int(i) + (0 if k == "P" else 8))
    return sorted(out)


def sched_to_table(sched, spec, groups, nodes, out, epochs, warm, comment="", dc_nodes=None):
    """sched: XPU-RT scheduled JSON (group-level); nodes: {node: model}"""
    S = json.load(open(spec))
    nets = S["networks"]
    H = S["hyperperiod_ms"]
    D = json.load(open(sched))["dispatches"]
    known = list(nets)
    rows = collections.defaultdict(dict)
    for k, v in D.items():
        node, inst = split_job(v["job_name"], known)
        g = int(k.rsplit("_dispatch_", 1)[1])
        rows[(node, inst)][g] = v
    ents = []
    jobs = {}
    last = {}
    eid = 0
    order = sorted(rows, key=lambda x: (known.index(x[0]), x[1]))
    for node, inst in order:
        gs = rows[(node, inst)]
        G = len(gs)
        gr = groups[nodes[node]]["groups"]
        if G != len(gr):
            raise SystemExit(f"{node}{inst}: {G} dispatches in the schedule, {len(gr)} groups")
        T = nets[node]["period"]
        Dl = nets[node]["window_duration"]
        jobs[(node, inst)] = len(jobs)
        durs = [float(gs[g]["duration"]) for g in range(G)]
        first = eid
        for g in range(G):
            v = gs[g]
            preds = [(eid - 1, 0)] if g else []
            ents.append(Entry(id=eid, node=node, inst=inst, group=g, job=jobs[(node, inst)], u0=gr[g][0], u1=gr[g][1],
                              start=float(v["start_time"]), dur=durs[g], rem=sum(durs[g:]), rel=inst * T,
                              dl=inst * T + Dl, root=(g == 0), cpus=hw_cpus(v["hardware_target"]), preds=preds))
            eid += 1
        last[(node, inst)] = eid - 1
    # job k after job k-1 of the same node (one buffer set per node); instance 0 after the last of the previous epoch
    first_of = {}
    for e in ents:
        if e.group == 0:
            first_of[(e.node, e.inst)] = e.id
    for (node, inst), fid in first_of.items():
        n = nets[node]["num_instances"]
        if inst > 0:
            ents[fid].preds.append((last[(node, inst - 1)], 0))
        else:
            ents[fid].preds.append((last[(node, n - 1)], 1))
    nl = [(n, nodes[n], nets[n]["period"], nets[n]["window_duration"]) for n in known]
    write_table(out, H, epochs, warm, 0.0, nl, len(jobs), ents, comment=comment, dc_nodes=dc_nodes)
    return ents


def hand_table(spec, groups, nodes, place, profile, out, epochs, warm, comment=""):
    """hand partition: every job of a node on its fixed CPU set, released at k * period (one chain per node)"""
    S = json.load(open(spec))
    nets = S["networks"]
    H = S["hyperperiod_ms"]
    ents = []
    njobs = 0
    for node in nets:
        cpus = place[node]
        kind = "X" if cpus[0] < 8 else "A"
        gr = groups[nodes[node]]["groups"]
        durs = profile[nodes[node]][kind][str(len(cpus))]
        T = nets[node]["period"]
        n = nets[node]["num_instances"]
        base = len(ents)
        for inst in range(n):
            prev = (base + (inst - 1) * len(gr) + len(gr) - 1, 0) if inst else (base + (n - 1) * len(gr) + len(gr) - 1, 1)
            ents += chain_entries(node, gr, cpus, job_base=njobs, eid_base=len(ents), inst=inst, durs=durs,
                                  start=inst * T, period=T, D=nets[node]["window_duration"], prev_last=prev)
            njobs += 1
    nl = [(n, nodes[n], nets[n]["period"], nets[n]["window_duration"]) for n in nets]
    write_table(out, H, epochs, warm, 0.0, nl, njobs, ents, comment=comment)


# ------------------------------------------------------------------------------------------------ analysis
def read_stat(p):
    out = {}
    for l in open(p):
        w = l.split()
        v = list(map(int, w[1:]))
        out[w[0]] = (sum(v), v[3] + v[4])
    return out


def analyze(trace, table, stat=None):
    T = read_table(table)
    rows = trace_rows(trace)
    H = T["hyper_ms"]
    nodes = T["nodes"]
    warm, E = T["warm"], T["epochs"]
    t0 = int(rows[0]["t0_ns"]) if rows else 0
    ents = T["ents"]
    G = collections.Counter()
    for e in ents:
        G[(e["node"], e["inst"])] += 1
    jobs = {}
    for r in rows:
        e = ents[int(r["entry"])]
        key = (int(r["epoch"]), e["node"], e["inst"])
        j = jobs.setdefault(key, {"st": None, "en": None, "status": set(), "n": 0})
        s, en = int(r["start_ns"]), int(r["end_ns"])
        st = int(r["status"])
        j["status"].add(st)
        j["n"] += 1
        if e["group"] == 0:
            j["st"] = s
        if e["group"] == G[(e["node"], e["inst"])] - 1:
            j["en"] = en
    res = {"table": table, "nodes": {}}
    per = collections.defaultdict(list)
    for (ep, ni, inst), j in jobs.items():
        if ep < warm or ep >= E:
            continue
        name, model, P, Dl = nodes[ni]
        rel = t0 + int((ep * H + inst * P) * 1e6)
        per[name].append((rel, j, Dl))
    vend = []
    for name, L in per.items():
        L.sort(key=lambda x: x[0])
        nj = len(L)
        done = [(rel, j) for rel, j, D in L if j["status"] == {0} and j["en"] is not None]
        dropped = sum(1 for rel, j, D in L if j["status"] & {1, 2})
        stopped = sum(1 for rel, j, D in L if (j["status"] & {3}) and not (j["status"] & {1, 2}))
        Dl = L[0][2]
        resp = [(j["en"] - rel) / 1e6 for rel, j in done]
        late = sum(1 for r in resp if r > Dl)
        r = {"jobs": nj, "completed": len(done), "late": late, "dropped": dropped, "stopped": stopped,
             "miss_pct": round(100.0 * late / nj, 2) if nj else None,
             "miss_or_drop_pct": round(100.0 * (late + dropped + stopped) / nj, 2) if nj else None,
             "drop_pct": round(100.0 * dropped / nj, 2) if nj else None}
        if resp:
            rs = sorted(resp)
            r["resp_ms_p50"] = round(rs[len(rs) // 2], 2)
            r["resp_ms_p99"] = round(rs[min(len(rs) - 1, int(math.ceil(0.99 * len(rs))) - 1)], 2)
            r["resp_ms_max"] = round(rs[-1], 2)
            ex = sorted((j["en"] - j["st"]) / 1e6 for rel, j in done)
            r["exec_ms_p50"] = round(ex[len(ex) // 2], 2)
        if name == "loco" and done:
            lag = [(j["st"] - rel) / 1e6 for rel, j in done]
            r["start_jitter_ms_sd"] = round(statistics.pstdev(lag), 3)
            r["start_jitter_ms_range"] = round(max(lag) - min(lag), 3)
            ends = sorted(j["en"] for rel, j in done)
            if len(ends) > 2:
                r["completion_interval_ms_sd"] = round(statistics.pstdev([(b - a) / 1e6 for a, b in zip(ends, ends[1:])]), 3)
        res["nodes"][name] = r
    # path age at locomotion start: start - start of the newest completed ViPlanner job (warm epochs included as
    # producers, so the first measured jobs have a path)
    vj = sorted((j["en"], j["st"]) for (ep, ni, inst), j in jobs.items()
                if nodes[ni][0] == "viplanner" and j["status"] == {0} and j["en"] is not None and j["st"] is not None)
    if vj and "loco" in per:
        import bisect
        ve = [x[0] for x in vj]
        ages = []
        for rel, j, D in per["loco"]:
            if j["st"] is None or j["status"] != {0}:
                continue
            i = bisect.bisect_left(ve, j["st"]) - 1
            if i >= 0:
                ages.append((j["st"] - vj[i][1]) / 1e6)
        if ages:
            a = sorted(ages)
            res["path_age_ms"] = {"p50": round(a[len(a) // 2], 1), "p99": round(a[int(0.99 * (len(a) - 1))], 1),
                                  "max": round(a[-1], 1)}
    if stat and os.path.exists(stat + ".stat0") and os.path.exists(stat + ".stat1"):
        a, b = read_stat(stat + ".stat0"), read_stat(stat + ".stat1")
        res["cpu_util_pct"] = {c: round(100.0 * (1 - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0])), 1) for c in a}
    return res


# ------------------------------------------------------------------------------------------------ CLI
def kv_list(s, conv=str):
    out = {}
    for x in (s or "").split(","):
        if x:
            k, v = x.split("=")
            out[k] = conv(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("units"); a.add_argument("logs", nargs="+"); a.add_argument("--out", required=True)
    a = sp.add_parser("cuts"); a.add_argument("units"); a.add_argument("optime", nargs="+")
    a.add_argument("--groups", required=True); a.add_argument("--out", required=True)
    a = sp.add_parser("proftables"); a.add_argument("groups"); a.add_argument("--models", required=True)
    a.add_argument("--kinds", default="X,A"); a.add_argument("--widths", default="1,2,4,8")
    a.add_argument("--epochs", type=int, default=6); a.add_argument("--warm", type=int, default=1)
    a.add_argument("--outdir", required=True)
    a = sp.add_parser("profparse"); a.add_argument("groups"); a.add_argument("tables"); a.add_argument("traces")
    a.add_argument("--out", required=True)
    a = sp.add_parser("gen"); a.add_argument("profile"); a.add_argument("--nodes", required=True)
    a.add_argument("--out", required=True); a.add_argument("--factors")
    a = sp.add_parser("spec"); a.add_argument("nodespec"); a.add_argument("--out", required=True)
    a.add_argument("--rate", default=""); a.add_argument("--hyper", type=float)
    a = sp.add_parser("table"); a.add_argument("sched"); a.add_argument("spec"); a.add_argument("groups")
    a.add_argument("--nodes", required=True); a.add_argument("--out", required=True)
    a.add_argument("--epochs", type=int, default=32); a.add_argument("--warm", type=int, default=2)
    a = sp.add_parser("hand"); a.add_argument("spec"); a.add_argument("groups"); a.add_argument("profile")
    a.add_argument("--nodes", required=True); a.add_argument("--place", required=True)
    a.add_argument("--out", required=True); a.add_argument("--epochs", type=int, default=32)
    a.add_argument("--warm", type=int, default=2)
    a = sp.add_parser("analyze"); a.add_argument("trace"); a.add_argument("table"); a.add_argument("--stat")
    a.add_argument("--json")
    A = ap.parse_args()
    if A.cmd == "units":
        json.dump(parse_units(A.logs), open(A.out, "w"))
    elif A.cmd == "cuts":
        U = json.load(open(A.units))
        OT = parse_optime(A.optime)
        out = {}
        for m, G in kv_list(A.groups, int).items():
            units = U[m]["units"]
            n = len(units)
            cost = []
            for u in range(n):
                c = [OT[m][k].get(u) for k in ("X", "A") if OT[m].get(k)]
                c = [x for x in c if x is not None]
                cost.append(statistics.mean(c) if c else 0.0)
            safe = [units[u]["safe"] for u in range(n)]
            gr = balanced_cuts(cost, safe, G) if G > 1 else [(0, n)]
            tot = sum(cost)
            out[m] = {"groups": gr, "cost_us": [round(sum(cost[a:b]), 1) for a, b in gr], "total_us": round(tot, 1)}
            print(m, len(gr), "groups, cost us:", out[m]["cost_us"])
        json.dump(out, open(A.out, "w"), indent=1)
    elif A.cmd == "proftables":
        g = json.load(open(A.groups))
        names = profile_tables(g, A.models.split(","), A.kinds.split(","), [int(x) for x in A.widths.split(",")],
                               A.epochs, A.warm, A.outdir)
        print(",".join(f"{A.outdir}/{n}.txt" for n in names))
    elif A.cmd == "profparse":
        g = json.load(open(A.groups))
        prof = collections.defaultdict(lambda: collections.defaultdict(dict))
        meta = {}
        for tp in sorted(glob.glob(f"{A.tables}/prof_*.txt")):
            name = os.path.basename(tp)[:-4]
            m, kw = re.match(r"prof_(.+)_([XA]\d+)$", name).groups()
            tr = f"{A.traces}/{name}.csv"
            if not os.path.exists(tr):
                continue
            T = read_table(tp)
            ms, job, n = group_times(trace_rows(tr), T["warm"])
            prof[m][kw[0]][kw[1:]] = [round(x, 4) for x in ms]
            meta[name] = {"job_ms": round(job, 3) if job else None, "epochs": n}
        json.dump({"profile": prof, "meta": meta}, open(A.out, "w"), indent=1)
        for k, v in sorted(meta.items()):
            print(k, v)
    elif A.cmd == "gen":
        P = json.load(open(A.profile))["profile"]
        F = json.load(open(A.factors))["factors"] if A.factors else None
        write_gen(P, kv_list(A.nodes), A.out, F)
    elif A.cmd == "spec":
        group_spec(A.nodespec, A.out, kv_list(A.rate, float), A.hyper)
    elif A.cmd == "table":
        sched_to_table(A.sched, A.spec, json.load(open(A.groups)), kv_list(A.nodes), A.out, A.epochs, A.warm,
                       comment=f"from {A.sched}")
    elif A.cmd == "hand":
        place = {k: [int(c) for c in v.split(":")] for k, v in kv_list(A.place).items()}
        hand_table(A.spec, json.load(open(A.groups)), kv_list(A.nodes), place,
                   json.load(open(A.profile))["profile"], A.out, A.epochs, A.warm, comment="hand partition")
    elif A.cmd == "analyze":
        r = analyze(A.trace, A.table, A.stat)
        print(json.dumps(r, indent=1))
        if A.json:
            json.dump(r, open(A.json, "w"), indent=1)


if __name__ == "__main__":
    main()
