"""unittrace_cmp.py OURS_DIR UPPER_DIR VENDOR_JSON OUT_PREFIX: side-by-side HMX / HVX shares, our htp kernels (unit trace,
Kris's hmx_hvx.py on our traces) vs her QNN optrace of the vendor contexts. OURS_DIR / UPPER_DIR hold hmx_hvx.json of
the strict traces (HMX = the executor's HMX issue spans) and of the --upper traces (HMX row = the executor's HMX + UDMA
wait + scalar time, like QNN's HMX-thread row); OURS_DIR also holds the traces (executor OTHER / DMA rows: tids 1, 2).
Writes OUT_PREFIX.md and OUT_PREFIX.json."""
import json, os, sys

O, U, V, OUT = sys.argv[1:5]
ours, up, ven = (json.load(open(p)) for p in (os.path.join(O, "hmx_hvx.json"), os.path.join(U, "hmx_hvx.json"), V))
NETS = ["yolo", "vipl", "dlm", "da2", "clip"]
LAB = {"dlm": "Diffusion policy (1 step)", "yolo": "YOLOv8n", "vipl": "ViPlanner", "da2": "Depth Anything V2", "clip": "CLIPSeg"}


def extra(m):
    """executor OTHER and DMA-wait ms of our trace (rows ignored by hmx_hvx.py)"""
    ev = json.load(open(os.path.join(O, f"trace_{m}.json")))["traceEvents"]
    rt = json.load(open(os.path.join(O, f"trace_{m}_runtrace.json")))["traceEvents"][0]["args"]
    ghz = (rt["stat_end_cycles"] - rt["stat_start_cycles"]) / ((rt["stat_end_ticks"] - rt["stat_start_ticks"]) / 19.2e6) / 1e9
    X = [e for e in ev if e.get("ph") == "X"]
    oth = sum(e["dur"] for e in X if e["tid"] == 1) / ghz / 1e6
    dma0 = sum(e["dur"] for e in X if e["tid"] == 2 and e["args"]["thread"] == 0) / ghz / 1e6
    return round(oth, 3), round(dma0, 3)


def sh(r, k):
    return 100 * r[k] / r["span_ms"]


rows, J = [], {}
hdr = ("| network | source | span ms | clock GHz | HMX-only % | both % | HVX-only % | idle % | HMX busy % | HVX busy % | HVX threads in use | "
       "executor scalar / DMA-wait ms |")
rows.append(hdr)
rows.append("|" + "---|" * 12)
for m in NETS:
    oth, dma = extra(m)
    for src, r in (("vendor QNN (Kris optrace)", ven[m]), ("ours, strict HMX", ours[m]), ("ours, HMX-thread row (upper)", up[m])):
        rows.append(f"| {LAB[m]} | {src} | {r['span_ms']:.3f} | {r['ghz']:.3f} | {sh(r, 'hmx_only_ms'):.0f} | {sh(r, 'both_ms'):.0f} | "
                    f"{sh(r, 'hvx_only_ms'):.0f} | {sh(r, 'idle_ms'):.0f} | {sh(r, 'hmx_ms'):.0f} | {sh(r, 'hvx_ms'):.0f} | "
                    f"{r['hvx_threads_avg']:.2f} | " + (f"{oth:.3f} / {dma:.3f} |" if src.startswith("ours, strict") else "|"))
    J[m] = {"vendor": ven[m], "ours": ours[m], "ours_upper": up[m], "ours_exec_other_ms": oth, "ours_exec_dma_wait_ms": dma}
open(OUT + ".md", "w").write("\n".join(rows) + "\n")
json.dump(J, open(OUT + ".json", "w"), indent=1)
print("\n".join(rows))
