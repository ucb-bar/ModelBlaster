"""qhas_sum.py NET... : per-network summary of a QNN 2.52 optrace QHAS JSON (prof/NET_ot/ under the current dir; made
with board/prof252.py --prof optrace and the QAIRT optrace reader of your own install)."""
import json, sys, collections
def summ(net, top=14):
    q = json.load(open("prof/%s_ot/chrometrace_qnn_htp_analysis_summary.json" % net))["data"]
    o = q["htp_overall_summary"]["data"][0]
    tl = o["timeline_cycles"]; us = o["graph_execute_us"]; mhz = tl / us
    res = o["htp_resources"]["data"]
    hmx = [r for r in res if r["type"] == "HMX"]; hvx = [r for r in res if r["type"] == "HVX"]
    print("=== %s: graph_execute %d us, timeline %d cyc (%.0f MHz), qnn nodes %d -> htp ops %d, peak VTCM %.2f MB, DRAM rd %.2f MB wr %.2f MB (%.1f GB/s avg), VTCM rd+wr %.1f MB"
          % (net, us, tl, mhz, o["qnn_nodes"], o["htp_nodes"], o["peak_vtcm_alloc"] / 2**20, o["total_dram_read"] / 1e6, o["total_dram_write"] / 1e6,
             (o["total_dram_read"] + o["total_dram_write"]) / us / 1e3, o["total_vtcm"] / 1e6))
    print("    HMX util %s %%; HVX threads util %s %%" % ([round(r["utilization"], 1) for r in hmx], [round(r["utilization"], 1) for r in hvx]))
    inst = q["htp_op_instances"]["data"]
    dt = collections.Counter(); dth = collections.Counter(); nh = nv = nd = nf = 0
    for i in inst:
        dt[i.get("dtype")] += i.get("num_dominant_path_cycles", 0)
        if i.get("hmx"): nh += 1; dth[i.get("dtype")] += i.get("num_dominant_path_cycles", 0)
        if i.get("hvx"): nv += 1
        if i.get("dma"): nd += 1
        if i.get("fmt_change"): nf += 1
    print("    instances: hmx %d hvx %d dma %d fmt_change %d; dominant-path us by output dtype: %s" % (nh, nv, nd, nf,
          {k: round(v / mhz) for k, v in dt.most_common()}))
    print("    QNN op types (dominant-path us, %, htp ops):")
    for r in sorted(q["qnn_op_types"]["data"], key=lambda r: -r["num_dominant_path_cycles_htp_0"])[:top]:
        print("      %-22s %8.1f us %5.1f %%  htp_ops %5d  dram_rd %.2f MB" % (r["op"], r["num_dominant_path_cycles_htp_0"] / mhz, r["percent_dominant_path_cycles_htp_0"], r["num_htp_ops"], r["dram_read"] / 1e6))
    print("    HTP op types (dominant-path us, instances):")
    for r in sorted(q["htp_op_types"]["data"], key=lambda r: -r["num_dominant_path_cycles_htp_0"])[:top]:
        print("      %-48s %8.1f us %5.1f %%  n %5d%s" % (r["op"][:48], r["num_dominant_path_cycles_htp_0"] / mhz, r["percent_dominant_path_cycles_htp_0"], r["instances"], "  FMT" if r.get("format_change") else ""))
for n in sys.argv[1:]: summ(n)
