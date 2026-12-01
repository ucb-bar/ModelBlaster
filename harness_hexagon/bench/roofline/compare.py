"""compare.py: roofline table (PREDECLARE sections 4-5). Inputs: wl6.json (workload.py), QNN QHAS JSON
($MBB_WORK/prof/<net>_ot), our profiling logs ($MBB_LOGS/rfl_<row>.log), paired table
($MBB_WORK/final/paired_table.txt: bench/tab.py output); env MBB_WL (workload.py --json), MBB_TABLE."""
import json, re, collections
import os
P = os.environ.get("MBB_WORK", os.path.expanduser("~/ventuno_bench"))
L = os.environ.get("MBB_LOGS", P + "/logs")
wl = {(r["net"], r["prec"]): r for r in json.load(open(os.environ.get("MBB_WL", P + "/roofline/wl.json")))}
pt = {}
for l in open(os.environ.get("MBB_TABLE", P + "/final/paired_table.txt")):
    t = l.split(); pt[(t[0], t[1])] = float(t[4])
QH = {"clip": "clip", "da2": "da2", "dlm": "dlm", "vipl": "vipl_q8", "yolo": "yolo245", "dronet": "dronet", "fastdepth": "fastdepth"}
T252 = {"clip": "q252o", "da2": "q252o", "dlm": "q252o", "vipl": "q252", "yolo": "q252", "dronet": "q252o", "fastdepth": "q252o"}
ROWS = [("clip", "fp16", "clip", None), ("da2", "fp16", "da2", None), ("dlm", "fp16", "dlm", None),
        ("vipl", "w8a8mix", "vipl", "vipl_spin"), ("yolo", "int8", "yolo", "yolo_spin"),
        ("dronet", "a16w8", "dronet", "dronet_spin"), ("fastdepth", "fp16", "fastdepth", None)]


def qhas(net):
    q = json.load(open("%s/prof/%s_ot/chrometrace_qnn_htp_analysis_summary.json" % (P, QH[net])))["data"]
    o = q["htp_overall_summary"]["data"][0]
    res = o["htp_resources"]["data"]
    hmx = [r["utilization"] for r in res if r["type"] == "HMX"][0]
    hvx = [r["utilization"] for r in res if r["type"] == "HVX"]
    tl = o["timeline_cycles"]
    dw = sum(i["num_dominant_path_cycles"] for i in q["htp_op_instances"]["data"] if i.get("dma_wait"))
    return dict(exec_ms=o["graph_execute_us"] / 1e3, hmx=hmx, hvx=sum(hvx) / len(hvx), dmaw=100 * dw / tl,
                dram_mb=o["total_dram_read"] / 1e6, vtcm_mb=o["peak_vtcm_alloc"] / 2**20)


def ours(row):
    ops = collections.Counter(); tot = 0; lines = open("%s/rfl_%s.log" % (L, row)).read().splitlines()
    st = {}
    for l in lines:
        if l.startswith("PROFOP"):
            t = l.split(); ms = float(t[5]); impl = t[4]; kind = t[3]
            if ms == 0: continue
            tot += ms
            if "hmx" in impl or impl.startswith("q8_conv") or impl in ("q8_fc", "q8_dconv"): ops["hmx"] += ms
            elif impl.startswith("hvx"): ops["hvx"] += ms
            elif impl.startswith("udma"): ops["dma"] += ms
            elif impl == "cnn": ops["cnn"] += ms
            else: ops["other"] += ms
        m = re.match(r"LSTAT5 .*hmx ([\d.]+) epi_join ([\d.]+) wwait ([\d.]+)", l)
        if m: st["hmx_us"] = float(m.group(1)); st["wwait_us"] = float(m.group(3))
        m = re.match(r"LSTAT6 \S+ wpf us: wait ([\d.]+)", l)
        if m: st["wwait_us"] = st.get("wwait_us", 0) + float(m.group(1))
        if l.startswith("Q8STAT per run"):
            d = dict(re.findall(r"(\w+) ([\d.]+)", l.split(":", 1)[1]))
            st["q8"] = {k: float(v) for k, v in d.items()}       # last one = per profiled run
        if l.startswith("Q8STAT_CNN"):
            d = re.findall(r"(\d+) ([\d.]+)", l.split("|")[1]); st["cnn"] = {int(k): float(v) for k, v in d}
    occ = None
    if ops["cnn"]:
        occ = 100 * st["cnn"][13] / 1e3 / tot           # conv-op span (counter 13) / total
    elif tot:
        occ = 100 * ops["hmx"] / tot
    if "q8" in st:
        q = st["q8"]; hmx_issue = q["hmx"]; dmaw = q["dma_in_wait"] + q["weights_wait"] + q["dma_out_wait"]
    else:
        hmx_issue = st.get("hmx_us", 0) / 1e3; dmaw = st.get("wwait_us", 0) / 1e3
    return dict(prof_ms=tot, occ=occ, hvx=100 * ops["hvx"] / tot if tot else 0, hmx_issue_ms=hmx_issue, dmaw_ms=dmaw,
                dmaw_pct=100 * dmaw / tot if tot else 0)


out = []
print("| network | roofline us | bound | QNN 2.52 ms | % of bound | ours ms | % of bound | ours / QNN | ours spin ms | % | spin / QNN |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for net, prec, row, srow in ROWS:
    w = wl[(net, prec)]; q = pt[(net, T252[net])]; o = pt[(net, "ours")]
    s = pt.get((net, "ours_spin")) if srow else None
    rl = w["t_rl"] * 1e3
    print("| %s | %.1f | %s | %.3f | %.0f | %.3f | %.0f | %.2f | %s | %s | %s |" % (
        net, rl * 1e3, w["bind"], q, 100 * rl / q, o, 100 * rl / o, o / q, "%.3f" % s if s else "-",
        "%.0f" % (100 * rl / s) if s else "-", "%.2f" % (s / q) if s else "-"))
print()
print("| network | QNN exec ms | QNN HMX util % | QNN HVX mean % | QNN dma_wait % path | QNN MAC eff % (exec) | ours prof ms | ours HMX-op occ % | ours HMX issue ms | ours HVX-op % | ours DMA wait ms (%) | ours MAC eff % (wall) | spin: occ % / DMA wait ms / MAC eff % |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for net, prec, row, srow in ROWS:
    w = wl[(net, prec)]; qh = qhas(net); u = ours(row); o = pt[(net, "ours")]
    qeff = 100 * w["t_hmx"] * 1e3 / qh["exec_ms"]
    if net == "dronet": qeff = 100 * wl[("dronet", "fp16")]["t_hmx"] * 1e3 / qh["exec_ms"]
    sp = ""
    if srow:
        us = ours(srow); s = pt[(net, "ours_spin")]
        sp = "%.0f / %.3f / %.1f" % (us["occ"], us["dmaw_ms"], 100 * w["t_hmx"] * 1e3 / s)
    print("| %s | %.3f | %.1f | %.1f | %.1f | %.1f | %.3f | %.0f | %.3f | %.0f | %.3f (%.1f) | %.1f | %s |" % (
        net, qh["exec_ms"], qh["hmx"], qh["hvx"], qh["dmaw"], qeff, u["prof_ms"], u["occ"], u["hmx_issue_ms"], u["hvx"],
        u["dmaw_ms"], u["dmaw_pct"], 100 * w["t_hmx"] * 1e3 / o, sp))
