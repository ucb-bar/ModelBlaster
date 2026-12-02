"""mk_tables.py OUTDIR: walker tables for the student on the neon kind (one entry = one 5-step action, all units).
b2b_<model>_<tag>.txt: back-to-back (hyper 0, each epoch after the previous), 60 epochs, 10 warm;
p50_<model>_<tag>.txt: periodic 50 Hz (hyper 20 ms, gated at the start of every period, deadline 20 ms), 500 epochs (10 s), 25 warm."""
import sys
D = "/home/arduino/dima_vq_neon16/up"
models = {"locoh": 931, "locoi": 926}
teams = {"B1": [0], "B1f": [2], "B2": [0, 1], "B4": [0, 1, 2, 3], "L1": [4], "L2": [4, 5], "L4": [4, 5, 6, 7]}
out = sys.argv[1]
def table(path, model, nu, cpus, hyper, epochs, warm, dl, comment):
    with open(path, "w") as f:
        f.write("MMTABLE 1\n# %s\n" % comment)
        f.write(f"hyper_ms {hyper:.6f} epochs {epochs} warm {warm} dur_s 0.000\n")
        f.write(f"nodes 1\nnode {model} {model} {hyper:.6f} {dl:.6f}\n")
        f.write("jobs 1 entries 1\n")
        f.write(f"e 0 0 0 0 0 0 {nu} 0.000000 1.000000 1.000000 0.000000 {dl:.6f} 1 {len(cpus)} {' '.join(map(str, cpus))} 1 0 1\n")
        f.write(f"lists {len(cpus)}\n")
        for c in cpus:
            f.write(f"l {c} 1 0\n")
for m, nu in models.items():
    for t, cp in teams.items():
        table(f"{out}/b2b_{m}_{t}.txt", m, nu, cp, 0.0, 60, 10, 1000.0, f"{m} back-to-back on {t} {cp}")
        table(f"{out}/p50_{m}_{t}.txt", m, nu, cp, 20.0, 500, 25, 20.0, f"{m} at 50 Hz on {t} {cp}")
with open(f"{out}/neon16.models", "w") as f:
    f.write("# vq-neon16: the DiffuseLoco student on the neon kind (run with --neon-h16 1 for the fp16 plan's linears)\n")
    f.write(f"model locoh ddpm 1 0 {D}/dlm/f16/pk {D}/dlm/win_5.bin {D}/dlm/sched_5.bin {D}/dlm/temb.bin\n")
    f.write(f"model locoi ddpm 1 0 {D}/dlm/int8/pk {D}/dlm/win_5.bin {D}/dlm/sched_5.bin {D}/dlm/temb.bin\n")
