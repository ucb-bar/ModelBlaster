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

# side-by-side share bars in Kris's plot_hmx_hvx.py style: per network vendor / ours strict / ours upper
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"hmx_only": "#257de0", "both": "#6a4ce2", "hvx_only": "#f47230", "idle": "#c8c8c8"}
NAME = {"hmx_only": "HMX only", "both": "HMX + HVX together", "hvx_only": "HVX only", "idle": "neither (sync / DMA wait / scalar)"}
ORDER = ["dlm", "yolo", "vipl", "da2", "clip"]
SRC = [("vendor", "vendor QNN (Kris, optrace, {g} GHz)"), ("ours", "ours, strict HMX ({g} GHz)"), ("ours_upper", "ours, HMX + data movement ({g} GHz)")]
fig, ax = plt.subplots(figsize=(10, 6.2))
y, ticks, labs = 0, [], []
for m in ORDER:
    for key, lab in SRC:
        r = J[m][key]
        x = 0
        for k in ("hmx_only", "both", "hvx_only", "idle"):
            w = 100 * r[k + "_ms"] / r["span_ms"]
            ax.barh(y, w, left=x, color=C[k], edgecolor="white", linewidth=1.2, height=0.8, label=NAME[k] if y == 0 else None)
            if w >= 7: ax.text(x + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=6.5, color="white" if k != "idle" else INK)
            x += w
        ticks.append(y); labs.append(f"{LAB[m]}: " + lab.format(g=f"{r['ghz']:.2f}") if key == "vendor" else lab.format(g=f"{r['ghz']:.2f}"))
        y += 1
    y += 0.6
ax.set_yticks(ticks); ax.set_yticklabels(labs, fontsize=7, color=INK); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("share of the network's NPU execution time, %", fontsize=8.5, color=INK2)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(INK2); ax.tick_params(colors=INK2, labelsize=8, length=0); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.suptitle("HMX / HVX occupancy: vendor QNN contexts vs our htp kernels (one inference each, VENTUNO Q NPU)", x=0.01, ha="left", fontsize=10.5, color=INK, y=1.03)
fig.legend(loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=4, frameon=False, fontsize=7.5, labelcolor=INK, handlelength=1.1)
fig.savefig(OUT + "_share.png", dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)
