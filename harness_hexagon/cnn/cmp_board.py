"""Compare board outputs of a cnn plan with the bit-exact simulator.
  cmp_board.py yolo|dronet QM.pkl X.bin OUT.bin [--dump]   (OUT.bin from htp run --out over the records of X.bin)"""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_eval as S
from cnn_plan import Builder


def main():
    net, qmp, xp, op = sys.argv[1:5]
    dump = "--dump" in sys.argv
    qm = pickle.load(open(qmp, "rb"))
    B = Builder(qm, net, dump=dump)
    B.build()
    Sz = 160 if net == "yolo" else 112
    X = np.fromfile(xp, np.float32).reshape(-1, 3, Sz, Sz)
    y = S.run_all(net, None, qm, X)
    sizes = [B.P.t[t][2] * (4 if B.P.t[t][0] == 0 else 1) for t in B.outputs]
    rec = sum(sizes)
    raw = np.fromfile(op, np.uint8)
    n = raw.size // rec
    print(f"records {n}, record bytes {rec}")
    nout = y.shape[1]
    for r in range(n):
        R = raw[r * rec:(r + 1) * rec]
        fo = R[:nout * 4].view(np.float32)
        d = np.abs(fo - y[r])
        print(f"rec {r}: outputs max|diff| {d.max():.3g} n_diff {(d > 0).sum()} / {nout}  (board range {fo.min():.3g}..{fo.max():.3g})")
        if dump and r == 0:
            qm.run(X[:1])
            V = qm.V
            off = nout * 4
            outs_dump = [t for t in B.outputs if B.P.names[t].startswith("dump:")]
            pl_by = {pl.name: pl for pl in B.planes}
            for t in outs_dump:
                nm = B.P.names[t][5:]
                pl = pl_by[nm]
                nb = pl.npix() * 32
                arr = R[off:off + nb].reshape(pl.rows, pl.Wp, 32)
                off += nb
                # expected interior from the simulator: values mapped to this plane
                exp = None
                for v, cm in B.cmap.items():
                    lanes = [(c, ln) for c, (p, ln) in enumerate(cm) if p is pl]
                    if not lanes or v not in V:
                        continue
                    t_ = V[v][0].numpy()
                    if exp is None:
                        exp = np.full((pl.H, pl.W, 32), -1, np.int64)
                    for c, ln in lanes:
                        exp[:, :, ln] = t_[c]
                    break
                if exp is None:
                    continue
                got = arr[1:pl.H + 1, 1:pl.W + 1, :].astype(np.int64)
                m = exp >= 0
                if "hi" in nm or "#" in nm and any(x.get("mode") == "v16" and x["out"] == nm.split("#")[0] for x in qm.ir):
                    continue
                bad = (got != exp) & m
                print(f"  {nm:40s} H{pl.H} W{pl.W} mismatch {bad.sum()} / {m.sum()}" +
                      (f"  first at {np.argwhere(bad)[0]} got {got[bad][0]} want {exp[bad][0]}" if bad.any() else ""))


if __name__ == "__main__":
    main()
