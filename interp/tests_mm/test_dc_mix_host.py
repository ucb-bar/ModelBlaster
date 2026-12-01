#!/usr/bin/env python3
"""Host test of mb-interp mm --dc-mix (A43c, flag default off): the third prepared copy and cross-copy hand-offs.

On the host the dc plan is a stub (no IME), so the A100 dc copy computes what the int8 copy computes; this test checks
the walker plumbing, not dc16 numerics: every hand-off between copy 1 (A100 int8) and copy 2 (A100 dc) at every safe
cut of a real CNN plan gives byte-identical outputs to the single-copy run, with --poison 1 (every intermediate buffer
filled with 0xff at job start, so a tensor read before any entry of the job wrote it shows as a wrong output).
It also checks that with the flag off the walker behaves as the A43a build (REF binary): same refusals, same outputs.
  python3 tests_mm/test_dc_mix_host.py BUILD/mb-interp_host REF_BUILD/mb-interp_host PLAN_PREFIX INPUT.bin WORKDIR [MAX_CUTS]"""
import os, re, subprocess, sys, filecmp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mm_tools as mt  # noqa: E402

BIN, REF, PLAN, INP, W = sys.argv[1:6]
MAXC = int(sys.argv[6]) if len(sys.argv) > 6 else 12
os.makedirs(W, exist_ok=True)
fails = []
MF = f"{W}/models.txt"
open(MF, "w").write(f"model net run 0 0 {PLAN} {INP}\ndc net 16\n")
E = mt.Entry


def run(binp, tab, name, extra=()):
    out = f"{W}/o_{name}"
    p = subprocess.run([binp, "mm", "--models", MF, "--tables", tab, "--out", out, "--dump", out, *extra],
                       capture_output=True, text=True, timeout=1800)
    return p, f"{out}.net.out"


def table(name, parts):
    """parts: list of (u0, u1, impl, cpu); a chain of entries of one job (each after the previous)."""
    ents = []
    for k, (u0, u1, impl, cpu) in enumerate(parts):
        ents.append(E(id=k, node="net", inst=0, group=k, job=0, u0=u0, u1=u1, cpus=[cpu], start=0.0, dur=1.0, rem=0.0,
                      rel=0.0, dl=1e6, root=k == 0, preds=[(k - 1, 0)] if k else []))
    p = f"{W}/{name}.txt"
    mt.write_table(p, 0.0, 2, 1, 0.0, [("net", "net", 1e6, 1e6)], 1, ents)
    impls = [pp[2] for pp in parts]
    t = open(p).read().replace("MMTABLE 1", "MMTABLE 3", 1)       # IMPL per entry (write_table only knows all-dc nodes)
    lines = t.splitlines()
    k = 0
    for i, l in enumerate(lines):
        if l.startswith("e "):
            lines[i] = l + f" {impls[k]}"; k += 1
        elif l.startswith("node "):
            lines[i] = l + " 0"
    open(p, "w").write("\n".join(lines) + "\n")
    return p


def check(label, ok):
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        fails.append(label)


# units and safe cuts with the flag on (copy 2 prepared)
p, _ = run(BIN, table("probe", [(0, 1, 1, 8)]), "probe", ("--dc-mix", "1", "--units"))
nu = int(re.search(r"MMMODEL net units=(\d+)", p.stdout).group(1))
safe = [int(m.group(1)) for m in re.finditer(r"UNIT net (\d+) \S+ \S+ \S+ \S+ \S+ \S+ 1", p.stdout) if int(m.group(1)) > 0]
check(f"MMDCMIX reported ({nu} units, {len(safe)} safe cuts)", "MMDCMIX net prepared_Adc=1" in p.stdout)
# reference: the whole job on the dc copy (impl 1), poisoned
ref_tab = table("ref", [(0, nu, 1, 8)])
p, ref_out = run(BIN, ref_tab, "ref", ("--dc-mix", "1", "--poison", "1"))
check("reference run (dc copy, poison)", p.returncode == 0 and os.path.exists(ref_out))
p0, ref0 = run(BIN, table("ref0", [(0, nu, 0, 8)]), "ref0", ("--dc-mix", "1", "--poison", "1"))
check("int8 copy run equals dc copy run on the host (stub plan)", p0.returncode == 0 and filecmp.cmp(ref0, ref_out, False))
# hand-offs at safe cuts, both directions, two harts (cross-hart + cross-copy), poisoned
step = max(1, len(safe) // MAXC)
for c in safe[::step][:MAXC]:
    for a, b in ((0, 1), (1, 0)):
        tab = table(f"cut{c}_{a}{b}", [(0, c, a, 8), (c, nu, b, 9)])
        p, o = run(BIN, tab, f"cut{c}_{a}{b}", ("--dc-mix", "1", "--poison", "1"))
        check(f"cut {c} impl {a}->{b}: byte-equal", p.returncode == 0 and filecmp.cmp(o, ref_out, False))
# three-way split X100 -> A100 int8 -> A100 dc at two safe cuts
if len(safe) >= 2:
    c1, c2 = safe[len(safe) // 3], safe[2 * len(safe) // 3]
    p, o = run(BIN, table("three", [(0, c1, 0, 0), (c1, c2, 0, 8), (c2, nu, 1, 9)]), "three",
               ("--dc-mix", "1", "--poison", "1"))
    check(f"X100 -> A100 int8 -> A100 dc at {c1},{c2}: byte-equal", p.returncode == 0 and filecmp.cmp(o, ref_out, False))
# negative control: a job that skips one unit (a tensor never written) must not match (poison makes it show)
cg = safe[len(safe) // 2]
p, o = run(BIN, table("gap", [(0, cg, 0, 8), (cg + 1, nu, 1, 9)]), "gap", ("--dc-mix", "1", "--poison", "1"))
check(f"negative control: unit {cg} skipped -> output differs", p.returncode == 0 and not filecmp.cmp(o, ref_out, False))
# flag off: a mixed table is refused exactly as by the A43a build; an all-dc table gives the same output
mixed = table("mixed_off", [(0, safe[0], 0, 8), (safe[0], nu, 1, 9)])
pn, _ = run(BIN, mixed, "mixed_off_new")
pr, _ = run(REF, mixed, "mixed_off_ref")
check("flag off: mixed table refused as by A43a", pn.returncode == pr.returncode == 2 and
      "one implementation per job" in pn.stderr and "one implementation per job" in pr.stderr)
alldc = table("alldc_off", [(0, safe[len(safe) // 2], 1, 8), (safe[len(safe) // 2], nu, 1, 9)])
pn, on = run(BIN, alldc, "alldc_off_new")
pr, orf = run(REF, alldc, "alldc_off_ref")
strip = lambda t: [l for l in t.splitlines() if l.startswith(("MMMODEL", "MMDC ", "RESULT mm"))]
check("flag off: same output and model lines as A43a", pn.returncode == pr.returncode == 0 and filecmp.cmp(on, orf, False)
      and [re.sub(r"records_run=\d+.*", "", l) for l in strip(pn.stdout)] == [re.sub(r"records_run=\d+.*", "", l) for l in strip(pr.stdout)])
print("DC_MIX_HOST", "OK" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
