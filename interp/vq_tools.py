#!/usr/bin/env python3
"""VENTUNO Q (QCS8275) side of the multi-model walker (mb-interp mm --platform vq): groups, profiles, XPU-RT export, tables.

Harts: 0-3 Cortex-A78C (kind B), 4-7 Cortex-A55 (kind L), 16 / 17 HTP lanes 0 / 1 (kind H, proxy threads), 18 GPU
(kind G). XPU-RT machines: CPU_P#i -> hart i, CPU_E#i -> 4 + i, HTP#i -> 16 + i, GPU#0 -> 18.

  groups MODELS.txt --out GROUPS.json         group = unit range per (model@kind) from the model lines (QNN: one
                                              group per segment / call, the input glue joins group 0; k3ir: one group)
  proftables GROUPS.json --nodes node=model,... --widths B=1,4 --epochs N --warm W --outdir D
                                              one chain table per (node, kind, width), groups back to back
  profparse GROUPS.json TABLES_DIR LOG_PREFIX --out PROFILE.json  (traces LOG_PREFIX.<i>.csv in table order)
  gen PROFILE.json --out GENROOT              XPU-RT profile tree (hw qnn_htp_v75 / qnn_gpu_a623 / ref_a78 / ref_a55)
  spec K3SPEC.json --out SPEC.json [--rate node=hz] [--deadline node=ms] [--hyper H] [--rename old=new]
                                              VENTUNO group-level spec from a K3 node-level stack spec
  table SCHED.json SPEC.json GROUPS.json --nodes node=model,... --out T.txt --epochs E --warm W
  hand SPEC.json GROUPS.json PROFILE.json --nodes ... --place node=HART,... --out T.txt   (one lane per node)
  predict TABLE.txt                           planned response per node (table start + planned durations)
"""
import argparse
import collections
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mm_tools as mt  # noqa: E402

HW = {"B": "ref_a78", "L": "ref_a55", "H": "qnn_htp_v75", "G": "qnn_gpu_a623"}
if os.environ.get("VQ_A9"):     # vsros A9: our own kernels on every kind (neon, htp, aocl), not QNN / reference kernels
    HW = {"B": "neon_a78", "L": "neon_a55", "H": "mb_htp_v75", "G": "mb_aocl_a623"}
MACH = {"B": "cpu_p", "L": "cpu_e", "H": "htp", "G": "gpu"}
BASE = {"B": 0, "L": 4, "H": 16, "G": 18}
TARGET = "qcs8275"


def hart_kind(h):
    return "G" if h == 18 else "H" if h >= 16 else ("L" if h >= 4 else "B")   # HTP lanes 16, 17, 19-23


# A12 (vsros): the solver's CPU cores per kind when proxies take cores away, e.g. VQ_A9_CORES="B=0,1,3;L=4,5,6,7"
CORES = {k: [int(c) for c in v.split(",") if c] for k, v in (x.split("=") for x in os.environ.get("VQ_A9_CORES", "").split(";") if x)}


def machine_hart(m):
    k, i = re.match(r"(CPU_P|CPU_E|HTP|GPU)#(\d+)", m).groups()
    kk = {"CPU_P": "B", "CPU_E": "L"}.get(k)
    if kk in CORES:
        return CORES[kk][int(i)]
    if k == "HTP" and int(i) >= 2:
        return 17 + int(i)          # HTP#2.. -> 19..
    return {"CPU_P": 0, "CPU_E": 4, "HTP": 16, "GPU": 18}[k] + int(i)


# ---------------------------------------------------------------------------------------------- groups
def groups_from_models(path):
    G = {}
    for line in open(path):
        w = line.split()
        if not w or w[0] != "model":
            continue
        name, ty = w[1], w[2]
        if ty == "qrun":
            S = len(w[5].split(","))
            G[name] = [[0, 2]] + [[k + 1, k + 2] for k in range(1, S)]
        elif ty == "qddpm":
            G[name] = [[0, 16]]     # init + 5 x (pre, execute, post): one group per job
        elif ty == "qseq":
            n = len(w[6].split(","))
            G[name] = [[k, k + 1] for k in range(n)]
        elif ty == "ddpm":
            G[name] = [[0, None]]   # whole k3ir job; unit count from --units (filled by the caller)
        else:
            G[name] = [[0, None]]
    return {k: {"groups": v} for k, v in G.items()}


def resolve(groups, model, kind):
    k = f"{model}@{kind}"
    return k if k in groups else (model if model in groups else None)


# ---------------------------------------------------------------------------------------------- profiles
def proftables(groups, nodes, widths, epochs, warm, outdir):
    os.makedirs(outdir, exist_ok=True)
    names = []
    for node, model in nodes.items():
        for kind, ws in widths.items():
            mk = resolve(groups, model, kind)
            if mk is None:
                continue
            gr = groups[mk]["groups"]
            for w in ws:
                cpus = CORES[kind][:w] if kind in CORES else list(range(BASE[kind], BASE[kind] + w))
                ents = mt.chain_entries(node, gr, cpus, root_gate=False)
                ents[0].preds = [(len(gr) - 1, 1)]
                name = f"prof_{node}_{kind}{w}"
                mt.write_table(f"{outdir}/{name}.txt", 0.0, epochs, warm, 0.0, [(node, model, 0.0, 0.0)], 1, ents,
                               comment=f"group profile {node} ({mk}) on {kind}{w}")
                names.append(name)
    return names


def profparse(tables, prefix):
    """tables: ordered table paths (.../prof_NODE_KW.txt) as passed to one walker run; traces PREFIX.<i>.csv"""
    P = collections.defaultdict(lambda: collections.defaultdict(dict))
    for i, path in enumerate(tables):
        m = re.match(r"prof_(.+)_([BLHG])(\d+)\.txt$", os.path.basename(path))
        node, kind, w = m.group(1), m.group(2), int(m.group(3))
        per, job, n = mt.group_times(mt.trace_rows(f"{prefix}.{i}.csv"), mt.read_table(path)["warm"])
        P[node][kind][str(w)] = [round(x, 4) for x in per]
    return P


SENTINEL_MS = 1e6   # XPU-RT profile_loader: "unsupported on this hw/topology"


def write_gen(P, out, widths=(1, 2, 3, 4)):
    """Every (hw, topology) XPU-RT may ask for gets a CSV: the measured group times where the (node, kind, width)
    was profiled, the nearest profiled width of the same kind for CPU kinds (the reference kernels are single
    threaded), and the unsupported sentinel where a kind has no implementation of the node (or an accelerator lane
    is asked for more than one machine)."""
    for node, byk in P.items():
        G = len(next(iter(next(iter(byk.values())).values())))
        d = f"{out}/vmfb/{node}/{TARGET}/xrt/{node}.int8"
        os.makedirs(d, exist_ok=True)
        disp = {f"dispatch_{g}": {"id": g, "ordinal": 1, "total": 1,
                                  "dependencies": [f"dispatch_{g - 1}"] if g else []} for g in range(G)}
        json.dump({"dot_file": "", "dispatches": disp}, open(f"{d}/{node}.int8_dispatch_graph.json", "w"), indent=1)
        for kind, hw in HW.items():
            byw = byk.get(kind, {})
            for w in widths:
                ms = byw.get(str(w))
                if ms is None and byw and kind in "BL" and not os.environ.get("VQ_A9"):   # A9: unmeasured width = unsupported
                    near = min(byw, key=lambda x: abs(int(x) - w))
                    ms = byw[near]
                if ms is None:
                    ms = [SENTINEL_MS] * G
                if len(ms) != G:
                    raise SystemExit(f"{node} {kind}{w}: {len(ms)} groups, expected {G} (same cut on every kind)")
                topo = "topo_" + "_".join(str(i) for i in range(int(w)))
                pd = f"{out}/profile/{hw}/{TARGET}/{node}/{node}.int8/{node}_{TARGET}_{hw}_{node}.int8/{topo}"
                os.makedirs(pd, exist_ok=True)
                with open(f"{pd}/results.csv", "w") as f:
                    f.write("dispatch_id,module_name,vmfb_path,mlir_path,mean_time,mean_unit,mean_time_ns,returncode,"
                            "log_path,source,op,shape,cycles,cycles_n,cycles_cv_pct,implementation\n")
                    for g, t in enumerate(ms):
                        f.write(f"{g},{node}$dispatch_{g}_{hw}_k3ir_group,,,{t:.6f},ms,{t * 1e6:.1f},0,,vq,"
                                f"k3ir_group,node={node} group={g},0,3,0,harness_k3ir\n")


# ---------------------------------------------------------------------------------------------- spec
def vq_spec(k3spec, out, rates=None, deadlines=None, hyper=None, kinds=("cpu_p", "cpu_e", "htp", "gpu"), lanes=1,
            comment=""):
    S = json.load(open(k3spec))
    S["_comment"] = (f"VENTUNO Q (QCS8275) group-level spec derived from the K3 stack ({os.path.basename(k3spec)}): "
                     f"same nodes, edges and timing unless overridden. {comment} Dispatches are walker groups "
                     "(mb-interp mm --platform vq): QNN context segments / calls on the HTP (htp) or GPU (gpu), k3ir "
                     "reference-kernel jobs on the A78 (cpu_p) / A55 (cpu_e).")
    mach = {"cpu_p": 4, "cpu_e": 4, "htp": lanes, "gpu": 1}
    S["hardware"]["machines"] = {k: mach[k] for k in kinds}
    S["hardware"]["profile_hw"] = {MACH[k]: HW[k] for k in HW if MACH[k] in kinds}
    S["hardware"]["profile"] = {"target": TARGET, "topo_tag_override": False, "gen_root": "gen"}
    for n, v in S["networks"].items():
        v["dispatch_deps_path"] = f"gen/vmfb/{n}/{TARGET}/xrt/{n}.int8/{n}.int8_dispatch_graph.json"
    for n, hz in (rates or {}).items():
        T = 1000.0 / hz
        S["networks"][n]["period"] = T
        S["networks"][n]["window_duration"] = T
        S["_timing"][n]["rate_hz"] = hz
        S["_timing"][n]["deadline_ms"] = T
    for n, D in (deadlines or {}).items():
        S["networks"][n]["window_duration"] = D
        S["_timing"][n]["deadline_ms"] = D
    H = hyper or S["hyperperiod_ms"]
    S["hyperperiod_ms"] = H
    for n, v in S["networks"].items():
        v["num_instances"] = int(round(H / v["period"]))
    json.dump(S, open(out, "w"), indent=1)
    return S


# ---------------------------------------------------------------------------------------------- tables
def sched_to_table(sched, spec, groups, nodes, out, epochs, warm, comment=""):
    S = json.load(open(spec))
    nets = S["networks"]
    H = S["hyperperiod_ms"]
    D = json.load(open(sched))["dispatches"]
    known = list(nets)
    rows = collections.defaultdict(dict)
    for k, v in D.items():
        node, inst = mt.split_job(v["job_name"], known)
        g = int(k.rsplit("_dispatch_", 1)[1])
        rows[(node, inst)][g] = v
    ents, jobs, last = [], {}, {}
    eid = 0
    for node, inst in sorted(rows, key=lambda x: (known.index(x[0]), x[1])):
        gs = rows[(node, inst)]
        T = nets[node].get("period") or 0.0          # aperiodic: released at 0, window = the hyperperiod
        Dl = nets[node].get("window_duration") or (T if T else H)
        jobs[(node, inst)] = len(jobs)
        durs = [float(gs[g]["duration"]) for g in range(len(gs))]
        for g in range(len(gs)):
            v = gs[g]
            harts = sorted(machine_hart(m) for m in v["hardware_target"].split("+"))
            mk = resolve(groups, nodes[node], hart_kind(harts[0]))
            gr = groups[mk]["groups"]
            if len(gr) != len(gs):
                raise SystemExit(f"{node}{inst}: {len(gs)} dispatches, {mk} has {len(gr)} groups")
            ents.append(mt.Entry(id=eid, node=node, inst=inst, group=g, job=jobs[(node, inst)], u0=gr[g][0],
                                 u1=gr[g][1], start=float(v["start_time"]), dur=durs[g], rem=sum(durs[g:]),
                                 rel=inst * T, dl=inst * T + Dl, root=(g == 0), cpus=harts,
                                 preds=[(eid - 1, 0)] if g else []))
            eid += 1
        last[(node, inst)] = eid - 1
    for e in ents:
        if e.group == 0:
            n = nets[e.node].get("num_instances") or 1
            e.preds.append((last[(e.node, e.inst - 1)], 0) if e.inst > 0 else (last[(e.node, n - 1)], 1))
    nl = [(n, nodes[n], nets[n].get("period") or 0.0, nets[n].get("window_duration") or nets[n].get("period") or H)
          for n in known]
    mt.write_table(out, H, epochs, warm, 0.0, nl, len(jobs), ents, comment=comment)
    return ents


def hand_table(spec, groups, profile, nodes, place, out, epochs, warm, comment=""):
    """every job of a node on its fixed hart (lane), released at k * period"""
    S = json.load(open(spec))
    nets = S["networks"]
    H = S["hyperperiod_ms"]
    ents, njobs = [], 0
    for node in nets:
        h = place[node]
        kind = hart_kind(h)
        gr = groups[resolve(groups, nodes[node], kind)]["groups"]
        durs = profile[node][kind]["1"]
        T, n = nets[node]["period"], nets[node]["num_instances"]
        base = len(ents)
        for inst in range(n):
            prev = (base + (inst - 1) * len(gr) + len(gr) - 1, 0) if inst else (base + (n - 1) * len(gr) + len(gr) - 1, 1)
            ents += mt.chain_entries(node, gr, [h], job_base=njobs, eid_base=len(ents), inst=inst, durs=durs,
                                     start=inst * T, period=T, D=nets[node]["window_duration"], prev_last=prev)
            njobs += 1
    nl = [(n, nodes[n], nets[n]["period"], nets[n]["window_duration"]) for n in nets]
    mt.write_table(out, H, epochs, warm, 0.0, nl, njobs, ents, comment=comment)


def predict(table):
    """planned per-node response (end of the job's last planned group - release) and planned misses"""
    T = mt.read_table(table)
    by = collections.defaultdict(list)
    G = collections.Counter((e["node"], e["inst"]) for e in T["ents"])
    for e in T["ents"]:
        if e["group"] == G[(e["node"], e["inst"])] - 1:
            by[e["node"]].append(e["start"] + e["dur"] - e["rel"])
    out = {}
    for ni, (name, model, P, Dl) in enumerate(T["nodes"]):
        r = sorted(by[ni])
        if not r:
            continue
        out[name] = {"jobs": len(r), "pred_resp_ms_p50": round(r[len(r) // 2], 2), "pred_resp_ms_max": round(r[-1], 2),
                     "pred_miss": sum(1 for x in r if x > Dl + 1e-6)}
    return out


def kv(s, conv=str):
    return {k: conv(v) for k, v in (x.split("=") for x in (s or "").split(",") if x)}


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("groups"); a.add_argument("models"); a.add_argument("--out", required=True)
    a.add_argument("--units", default="", help="model=nunits for k3ir models")
    a = sp.add_parser("proftables"); a.add_argument("groups"); a.add_argument("--nodes", required=True)
    a.add_argument("--widths", default="H=1,G=1,B=1"); a.add_argument("--epochs", type=int, default=12)
    a.add_argument("--warm", type=int, default=2); a.add_argument("--outdir", required=True)
    a = sp.add_parser("profparse"); a.add_argument("tables"); a.add_argument("prefix"); a.add_argument("--out", required=True)
    a = sp.add_parser("gen"); a.add_argument("profile"); a.add_argument("--out", required=True)
    a = sp.add_parser("spec"); a.add_argument("k3spec"); a.add_argument("--out", required=True)
    a.add_argument("--rate", default=""); a.add_argument("--deadline", default=""); a.add_argument("--hyper", type=float)
    a.add_argument("--kinds", default="cpu_p,cpu_e,htp,gpu"); a.add_argument("--lanes", type=int, default=1)
    a.add_argument("--comment", default="")
    a = sp.add_parser("table"); a.add_argument("sched"); a.add_argument("spec"); a.add_argument("groups")
    a.add_argument("--nodes", required=True); a.add_argument("--out", required=True)
    a.add_argument("--epochs", type=int, default=30); a.add_argument("--warm", type=int, default=2)
    a = sp.add_parser("hand"); a.add_argument("spec"); a.add_argument("groups"); a.add_argument("profile")
    a.add_argument("--nodes", required=True); a.add_argument("--place", required=True); a.add_argument("--out", required=True)
    a.add_argument("--epochs", type=int, default=30); a.add_argument("--warm", type=int, default=2)
    a = sp.add_parser("predict"); a.add_argument("table")
    A = ap.parse_args()
    if A.cmd == "groups":
        G = groups_from_models(A.models)
        for m, n in kv(A.units, int).items():
            G[m]["groups"] = [[0, n]]
        json.dump(G, open(A.out, "w"), indent=1)
    elif A.cmd == "proftables":
        widths = {k: [int(x) for x in v.split("+")] for k, v in kv(A.widths).items()}
        names = proftables(json.load(open(A.groups)), kv(A.nodes), widths, A.epochs, A.warm, A.outdir)
        print(",".join(f"{os.path.basename(A.outdir)}/{n}.txt" for n in names))
    elif A.cmd == "profparse":
        json.dump(profparse(A.tables.split(","), A.prefix), open(A.out, "w"), indent=1)
    elif A.cmd == "gen":
        write_gen(json.load(open(A.profile)), A.out)
    elif A.cmd == "spec":
        vq_spec(A.k3spec, A.out, kv(A.rate, float), kv(A.deadline, float), A.hyper, A.kinds.split(","), A.lanes,
                A.comment)
    elif A.cmd == "table":
        sched_to_table(A.sched, A.spec, json.load(open(A.groups)), kv(A.nodes), A.out, A.epochs, A.warm,
                       comment=f"XPU-RT schedule {os.path.basename(A.sched)}")
    elif A.cmd == "hand":
        hand_table(A.spec, json.load(open(A.groups)), json.load(open(A.profile)), kv(A.nodes), kv(A.place, int),
                   A.out, A.epochs, A.warm, comment="hand partition: one lane per node")
    elif A.cmd == "predict":
        print(json.dumps(predict(A.table), indent=1))


if __name__ == "__main__":
    main()
