"""parse_csv.py CSV : summary of an ORT QNN EP profiling CSV (board/prof252.py --prof basic|detailed)."""
import sys, csv, collections, statistics as st
f = sys.argv[1]
blocks = []; cur = None
for r in csv.DictReader(open(f)):
    ev = r["Event Identifier"]; v = r["Time"]; u = r["Unit of Measurement"]
    if ev.startswith("RPC (execute)"):
        cur = {"rpc": int(v), "nodes": collections.OrderedDict()}; blocks.append(cur)
    elif cur is None: continue
    elif ev.startswith("QNN accelerator (execute) time"): cur["qacc"] = int(v)
    elif ev.startswith("Accelerator (execute) time (cycles)"): cur["cyc"] = int(v)
    elif ev.startswith("Accelerator (execute) excluding wait"): cur["exwait"] = int(v)
    elif r["Message"] == "NODE" and u == "CYCLES":
        cur["nodes"][ev.replace(" (cycles)", "")] = int(v)
    elif r["Event Level"] == "ROOT" and u in ("US", "CYCLES", "COUNT"):
        cur.setdefault("other", {})[ev] = (int(v), u)
print("blocks", len(blocks))
for b in blocks[:3] + blocks[-2:]:
    print({k: b.get(k) for k in ("rpc", "qacc", "cyc")}, "nodesum", sum(b["nodes"].values()), "nnodes", len(b["nodes"]))
print("other keys", blocks[-1].get("other"))
