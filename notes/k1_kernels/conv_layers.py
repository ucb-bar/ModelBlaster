import csv, sys, glob
root, net = sys.argv[1], sys.argv[2]
def load(cl, topo):
    f = glob.glob(f"{root}/{cl}/spacemit_x60/{net}/{net}.int8/*/{topo}/results.csv")[0]
    return {r['dispatch_id']: r for r in csv.DictReader(open(f))}
c0 = {t: load("rvv_x60_c0", t) for t in ["topo_0","topo_0_1","topo_0_1_2_3"]}
c1w1 = load("rvv_x60_c1","topo_0")
tot = 0; totm = 0
print("id IC IH OC OH K S | MMAC | c0w1 c0w2 c0w4 c1w1 ms | GMAC/s c0w1 | IMEbound1 us | %bound w1 w4")
for d, r in c0["topo_0"].items():
    if r['op'] != 'conv2d_s8_pc': continue
    s = dict(kv.split('=') for kv in r['shape'].split(';'))
    s = {k:int(v) for k,v in s.items()}
    mac = s['OC']*s['OH']*s['OW']*s['IC']*s['KH']*s['KW']
    t1 = float(r['mean_time_ns']); t2 = float(c0["topo_0_1"][d]['mean_time_ns']); t4 = float(c0["topo_0_1_2_3"][d]['mean_time_ns'])
    tc1 = float(c1w1[d]['mean_time_ns'])
    b1 = mac/136.0  # ns at 136 GMAC/s per IME core
    tot += t1; totm += mac
    print(f"{d:>3} {s['IC']:4} {s['IH']:3} {s['OC']:4} {s['OH']:3} {s['KH']}x{s['KW']} {s['SH']} | {mac/1e6:6.2f} | {t1/1e6:6.3f} {t2/1e6:6.3f} {t4/1e6:6.3f} {tc1/1e6:6.3f} | {mac/t1:5.2f} | {b1/1e3:7.1f} | {100*b1/t1:5.1f} {100*b1/4/t4:5.1f}")
print(f"total conv {tot/1e6:.2f} ms, {totm/1e6:.1f} MMAC, {totm/tot:.2f} GMAC/s; IME bound 1 core {totm/136e3/1e3:.2f} ms")
