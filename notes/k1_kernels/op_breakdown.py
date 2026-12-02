import csv, sys, glob, os, collections
root = sys.argv[1]  # .../profile
net = sys.argv[2] if len(sys.argv)>2 else "yolov8_nano"
for cl in ["rvv_x60_c0","rvv_x60_c1"]:
    for f in sorted(glob.glob(f"{root}/{cl}/spacemit_x60/{net}/{net}.int8/*/topo_*/results.csv")):
        rows=list(csv.DictReader(open(f)))
        tot=sum(float(r['mean_time_ns']) for r in rows)
        agg=collections.defaultdict(lambda:[0,0.0])
        for r in rows:
            k=r['op']+" | "+r['implementation'].split('/')[-1]
            agg[k][0]+=1; agg[k][1]+=float(r['mean_time_ns'])
        print(f"== {cl} {os.path.basename(os.path.dirname(f))} total {tot/1e6:.2f} ms, {len(rows)} dispatches")
        for k,(n,t) in sorted(agg.items(), key=lambda x:-x[1][1]):
            print(f"   {t/1e6:8.3f} ms {100*t/tot:5.1f}%  n={n:3d}  {k}")
