"""workload.py: per-network workload and roofline bounds on the HTP v75 (docs/rewrite/ventuno_roofline/PREDECLARE.md
sections 2-4), from the QNN 2.52 graph JSON dumps in $MBB_WORK/json/<net> (board/prof252.py --json 1 with your QNN 2.52 install).
  python3 workload.py [--budget-mb 6] [--groups] [--json out.json]
Prints one summary line per (network, precision) and, with --groups, the per-group bound."""
import argparse, collections, glob, json, math, sys

import os
J = os.environ.get("MBB_JSON", os.path.join(os.environ.get("MBB_WORK", os.path.expanduser("~/ventuno_bench")), "json"))
CLK = 1.4976e9
PEAK = {"fp16": 2.38e12, "int8": 13.63e12, "a16w8": 6.65e12}           # HMX MAC/s, measured (PREDECLARE 3)
HVX_LANE = 2.7 * 64 * CLK                                               # fp16 lane-ops / s (sustained, measured)
DW = {"fp16": 0.13e12, "int8": 0.383e12, "a16w8": 0.383e12 / 2}         # depthwise MAC/s on HVX
DW5_HMX = 0.15e12      # fp16 5x5 depthwise on HMX as QNN runs it (QHAS: dec4 / dec5 145-150 GMAC/s), above the HVX rate
BW = 48e9                                                               # DDR -> VTCM B/s
DISPATCH = 2e-6
COST = {"ElementWiseAdd": 2, "ElementWiseMultiply": 2, "ElementWiseSubtract": 2, "ElementWiseDivide": 2,
        "Relu": 2, "ReluMinMax": 2, "LayerNorm": 8, "Batchnorm": 3, "Softmax": 12, "Gelu": 12, "Sigmoid": 10,
        "Tanh": 10, "ElementWiseNeuron": 10, "Softplus": 10, "ResizeBilinear": 4, "ResizeNearestNeighbor": 4}
HMX_T = {"Conv2d", "TransposeConv2d", "FullyConnected", "MatMul"}
FUSE_ACT = {"Relu", "ReluMinMax"}                                        # folded into the producer's epilogue
NETS = [("clip", "clip", "fp16"), ("da2", "da2", "fp16"), ("dlm", "dlm", "fp16"), ("vipl", "vipl", "w8a8mix"),
        ("yolo", "yolo_q8", "int8"), ("dronet", "dronet", "a16w8"), ("dronet", "dronet", "fp16"),
        ("fastdepth", "fastdepth", "fp16")]


def prod(d):
    return int(math.prod(d)) if d else 1


def load(jdir):
    f = [x for x in glob.glob(J + "/" + jdir + "/*.json") if "tensor_log" not in x][0]
    g = json.load(open(f))["graph"]
    return g["nodes"], g["tensors"]


def topo(N, T):
    prodr = {o: k for k, v in N.items() for o in v["output_names"]}
    deps = {k: {prodr[i] for i in v["input_names"] if i in prodr} for k, v in N.items()}
    order, done = [], set()
    ready = sorted(k for k, d in deps.items() if not d)
    users = collections.defaultdict(set)
    for k, d in deps.items():
        for p in d: users[p].add(k)
    indeg = {k: len(d) for k, d in deps.items()}
    while ready:
        k = ready.pop(0); order.append(k)
        for u in sorted(users[k]):
            indeg[u] -= 1
            if indeg[u] == 0: ready.append(u)
    assert len(order) == len(N), "graph not a DAG"
    return order, prodr


def group_of(net, name, typ):
    n = name.lower()
    if typ == "MatMul": return "attention"
    if typ == "Softmax": return "attention"
    if typ in ("LayerNorm",): return "norm"
    if typ == "DepthWiseConv2d": return "depthwise"
    if typ in ("FullyConnected",): return "linear"
    if typ in ("Conv2d", "TransposeConv2d"): return "conv"
    if typ in COST: return "ewise/act"
    return "glue"


def analyse(net, jdir, prec, budget_mb=6.0):
    N, T = load(jdir)
    order, prodr = topo(N, T)
    cons = collections.defaultdict(list)
    for k in order:
        for i in N[k]["input_names"]: cons[i].append(k)
    # precision per node
    def nprec(k):
        if prec == "w8a8mix": return "a16w8" if k.startswith("/decoder/") else "int8"
        return prec
    def abytes(p): return 2 if p in ("fp16", "a16w8") else 1
    def wbytes(p): return 2 if p == "fp16" else 1
    hmx = collections.Counter(); dwm = collections.Counter(); hvx_lane = 0.0; wB = 0
    grp = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0])   # group -> [t_hmx, t_hvx, weight bytes, macs]
    macs_cls = collections.Counter()
    tens_prec = {}
    t_dw_fold = [0.0]; t_dw_given = [0.0]; layer_t = []
    for k in order:
        v = N[k]; t = v["type"]; p = nprec(k)
        for o in v["output_names"]: tens_prec[o] = p
        ins = [T[i] for i in v["input_names"]]
        outd = T[v["output_names"][0]]["dims"]
        g = group_of(net, k, t)
        # weights
        for i in v["input_names"]:
            if T[i]["type"] == 4:
                nb = prod(T[i]["dims"])
                isbias = len(T[i]["dims"]) == 1 and t in HMX_T | {"DepthWiseConv2d"}
                b = nb * (4 if (isbias and p != "fp16") else wbytes(p))
                wB += b; grp[g][2] += b
        if t in ("Conv2d", "TransposeConv2d", "DepthWiseConv2d"):
            w = T[v["input_names"][1]]["dims"]
            grpn = 1
            sp = v.get("scalar_params", {}).get("group")
            if sp: grpn = list(sp.values())[0]
            cin = ins[0]["dims"][-1]
            if t == "DepthWiseConv2d" or (grpn > 1 and grpn == cin):
                m = prod(outd) * w[0] * w[1]
                rate = max(DW[p], DW5_HMX if (p == "fp16" and w[0] >= 5) else 0)
                src = prodr.get(v["input_names"][0])
                fold = src and N[src]["type"] == "ResizeNearestNeighbor" and w[0] == 5
                mf = m * 9 / 25 if fold else m                 # nearest-x2 + 5x5 = four 3x3 parity kernels on the low-res input
                dwm[p] += m; macs_cls["depthwise"] += m; macs_cls["depthwise_folded"] += mf
                t_dw_fold[0] += mf / DW[p]
                grp["depthwise"][1] += m / rate; grp["depthwise"][3] += m
                t_dw_given[0] += m / rate
                layer_t.append((m / rate, sum(prod(T[i]["dims"]) for i in v["input_names"] if T[i]["type"] == 4) * wbytes(p) / BW))
                continue
            if t == "TransposeConv2d":
                m = prod(ins[0]["dims"]) * prod(w) // cin
            else:
                m = prod(outd) * w[0] * w[1] * w[2]
            hmx[p] += m; macs_cls["hmx"] += m; grp[g][0] += m / PEAK[p]; grp[g][3] += m
            layer_t.append((m / PEAK[p], sum(prod(T[i]["dims"]) for i in v["input_names"] if T[i]["type"] == 4) * wbytes(p) / BW))
        elif t == "FullyConnected":
            wd = T[v["input_names"][1]]["dims"]
            m = prod(ins[0]["dims"]) * wd[0]
            hmx[p] += m; macs_cls["hmx"] += m; grp[g][0] += m / PEAK[p]; grp[g][3] += m
            layer_t.append((m / PEAK[p], prod(wd) * wbytes(p) / BW))
        elif t == "MatMul":
            a = ins[0]["dims"]; tr0 = list(v.get("scalar_params", {}).get("transpose_in0", {0: 0}).values())[0]
            K = a[-2] if tr0 else a[-1]
            m = prod(outd) * K
            hmx[p] += m; macs_cls["hmx"] += m; grp[g][0] += m / PEAK[p]; grp[g][3] += m
            layer_t.append((m / PEAK[p], 0.0))
        elif t in COST:
            src = prodr.get(v["input_names"][0])
            if t in FUSE_ACT and src and N[src]["type"] in HMX_T | {"DepthWiseConv2d"}:
                continue
            lanes = 64 if abytes(p) == 2 else 128
            e = prod(outd) * COST[t] * (64 / lanes)
            hvx_lane += e; grp[g][1] += e / HVX_LANE; macs_cls["hvx_elems"] += prod(outd)
            layer_t.append((e / HVX_LANE, 0.0))
    # liveness (whole tensors), attention scores fused
    fused = set()
    for k in order:
        if N[k]["type"] != "Softmax": continue
        x = N[k]["input_names"][0]
        while x in prodr and N[prodr[x]]["type"] in ("ElementWiseAdd", "ElementWiseMultiply", "MatMul") and len(cons[x]) == 1:
            fused.add(x)
            if N[prodr[x]]["type"] == "MatMul": break
            x = N[prodr[x]]["input_names"][0]
        for o in N[k]["output_names"]:
            if all(N[c]["type"] == "MatMul" for c in cons[o]): fused.add(o)
    pos = {k: i for i, k in enumerate(order)}
    act = {n: t for n, t in T.items() if t["type"] in (0, 1, 3)}
    start, end = {}, {}
    for n, t in act.items():
        start[n] = pos[prodr[n]] if n in prodr else 0
        end[n] = max([pos[c] for c in cons[n]] + [start[n]])
        if t["type"] == 1: end[n] = len(order)
    def tb(n):
        if act[n]["type"] == 0: return prod(act[n]["dims"]) * 4
        return prod(act[n]["dims"]) * abytes(tens_prec.get(n, prec if prec != "w8a8mix" else "int8"))
    peak, peak_at = 0, None
    excess = 0
    budget = budget_mb * 2**20
    tot_act = 0
    for i in range(len(order) + 1):
        live = sum(tb(n) for n in act if n not in fused and start[n] <= i <= end[n])
        if live > peak: peak, peak_at = live, (order[i] if i < len(order) else "end")
        excess = max(excess, live - budget)
    for n in act:
        if n not in fused: tot_act += tb(n)
    largest = max((tb(n), n) for n in act if n not in fused)
    io = sum(tb(n) for n in act if act[n]["type"] in (0, 1))
    t_hmx = sum(m / PEAK[p] for p, m in hmx.items())
    t_dw = t_dw_given[0]
    t_hvx = t_dw + hvx_lane / HVX_LANE
    t_hvx_fold = t_dw_fold[0] + hvx_lane / HVX_LANE
    memB = wB + io + 2 * max(0, excess)
    t_mem = memB / BW
    tm = {"HMX": t_hmx, "HVX": t_hvx, "DMA": t_mem}
    bind = max(tm, key=tm.get)
    resident = wB + peak <= 8 * 2**20                  # weights + live activations fit in VTCM: weights could stay resident
    t_res = max(t_hmx, t_hvx, io / BW) + DISPATCH
    t_fold = max(t_hmx, t_hvx_fold, t_mem) + DISPATCH
    t_layer = sum(max(c, d) for c, d in layer_t) + 2 * max(0, excess) / BW + DISPATCH
    return dict(net=net, prec=prec, macs_hmx=macs_cls["hmx"], macs_dw=macs_cls["depthwise"], hvx_elems=macs_cls["hvx_elems"],
                hvx_lane=hvx_lane, weight_B=wB, io_B=io, act_total_B=tot_act, act_peak_B=peak, act_peak_at=peak_at,
                largest_B=largest[0], largest=largest[1], spill_lb_B=max(0, excess), fits=peak <= budget,
                t_hmx=t_hmx, t_hvx=t_hvx, t_dw=t_dw, t_mem=t_mem, t_rl=max(tm.values()) + DISPATCH, bind=bind,
                t_serial=t_hmx + t_hvx + DISPATCH, resident=resident, t_res=t_res, t_fold=t_fold, t_layer=t_layer,
                macs_dw_folded=macs_cls["depthwise_folded"], groups={k: v for k, v in grp.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--budget-mb", type=float, default=6.0)
    ap.add_argument("--groups", action="store_true"); ap.add_argument("--json")
    a = ap.parse_args()
    res = []
    print("| net | prec | HMX GMAC | dw MMAC | HVX Melem | weights MB | act total MB | act peak MB | fits %.0f MB | spill LB MB | T_HMX us | T_HVX us | T_mem us | T_RL us | bound | T_serial us | T_layer us | weights resident? T_RL us | T_RL folded us |" % a.budget_mb)
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for net, jd, pr in NETS:
        r = analyse(net, jd, pr, a.budget_mb); res.append(r)
        print("| %s | %s | %.3f | %.1f | %.2f | %.2f | %.2f | %.2f | %s | %.2f | %.1f | %.1f | %.1f | %.1f | %s | %.1f | %.1f | %s | %.1f |" % (
            net, pr, r["macs_hmx"] / 1e9, r["macs_dw"] / 1e6, r["hvx_elems"] / 1e6, r["weight_B"] / 1e6, r["act_total_B"] / 1e6,
            r["act_peak_B"] / 2**20, "yes" if r["fits"] else "no", r["spill_lb_B"] / 2**20, r["t_hmx"] * 1e6, r["t_hvx"] * 1e6,
            r["t_mem"] * 1e6, r["t_rl"] * 1e6, r["bind"], r["t_serial"] * 1e6, r["t_layer"] * 1e6,
            ("yes %.1f" % (r["t_res"] * 1e6)) if r["resident"] else "no", r["t_fold"] * 1e6))
        if a.groups:
            for g, (th, tv, wb, m) in sorted(r["groups"].items(), key=lambda x: -max(x[1][0], x[1][1], x[1][2] / BW)):
                print("|   %s | %s | GMAC %.3f | T_HMX %.1f us | T_HVX %.1f us | weights %.2f MB (%.1f us) |" % (r["net"], g, m / 1e9, th * 1e6, tv * 1e6, wb / 1e6, wb / BW * 1e6))
    if a.json: json.dump(res, open(a.json, "w"), indent=1, default=str)
