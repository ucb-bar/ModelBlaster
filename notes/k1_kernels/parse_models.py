"""parse_models.py (k1_kernels): whole-model runs from an arbiter log of arb/run_model.sh calls.

  python3 parse_models.py LOG [--ops]

Per '##### RUN TAG MODEL BIN CPUS HW' section: golden check (MODELBLASTER_VERIFY max_abs_err), per-iteration wall
(MODELBLASTER_ITER_WALL, rdtime ticks at 24 MHz) -> median of iterations 1.. (iteration 0 = warm-up), and with --ops
the per-op-kind sum of the median per-dispatch time (ITER_PROFILE cycles = rdtime ticks).
"""
import re
import statistics
import sys
from collections import defaultdict

TICK_US = 1 / 24.0
log = sys.argv[1]
show_ops = "--ops" in sys.argv
runs = []
cur = None
mode = None
for line in open(log, errors="replace"):
    line = line.rstrip("\n")
    m = re.match(r"##### RUN (\S+) (\S+) (\S+) (\S+) (\S+)", line)
    if m:
        cur = dict(tag=m.group(1), model=m.group(2), cpus=m.group(4), hw=m.group(5), walls=[], err=None, prof=defaultdict(list), it=None)
        runs.append(cur)
        continue
    if cur is None:
        continue
    m = re.match(r"=== MODELBLASTER_ITER_WALL \[(\d+)\] === (\d+)", line)
    if m:
        cur["walls"].append((int(m.group(1)), int(m.group(2)) * TICK_US))
        continue
    m = re.match(r"=== MODELBLASTER_VERIFY === max_abs_err=(\S+)", line)
    if m:
        cur["err"] = m.group(1)
        continue
    m = re.match(r"=== MODELBLASTER_ITER_PROFILE_BEGIN \[(\d+)\] ===", line)
    if m:
        mode = "prof"; cur["it"] = int(m.group(1)); continue
    if line.startswith("=== MODELBLASTER_ITER_PROFILE_END"):
        mode = None; continue
    if mode == "prof" and not line.startswith("dispatch_id"):
        p = line.split(",")
        if len(p) >= 5 and p[0].isdigit() and cur["it"] and cur["it"] > 0:
            cur["prof"][(int(p[0]), p[2])].append(int(p[-1]) * TICK_US)

print("| tag | model | cpus | max_abs_err | wall median us (iters 1..) | iters |")
print("|---|---|---|---|---|---|")
for r in runs:
    w = [x for i, x in r["walls"] if i > 0] or [x for i, x in r["walls"]]
    med = statistics.median(w) if w else float("nan")
    r["wall"] = med
    print(f"| {r['tag']} | {r['model']} | {r['cpus']} | {r['err']} | {med:.0f} | {len(w)} |")
if show_ops:
    for r in runs:
        agg = defaultdict(float)
        for (d, op), ts in r["prof"].items():
            agg[op] += statistics.median(ts)
        tot = sum(agg.values())
        print(f"\n{r['tag']} {r['model']} cpus {r['cpus']}: sum of per-op medians {tot:.0f} us (wall {r['wall']:.0f})")
        for op, t in sorted(agg.items(), key=lambda x: -x[1]):
            print(f"   {op:24s} {t:9.1f} us {100 * t / tot:5.1f}%")
