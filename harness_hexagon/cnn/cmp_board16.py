"""Compare board outputs of a W8A16 DroNet plan with cnn_q16.  cmp_board16.py QM16.pkl X.bin OUT.bin [--dump]"""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cnn_plan16 import B16


def main():
    qmp, xp, op = sys.argv[1:4]
    dump = "--dump" in sys.argv
    qm = pickle.load(open(qmp, "rb"))
    B = B16(qm, dump=dump); B.build()
    X = np.fromfile(xp, np.float32).reshape(-1, 3, 112, 112)
    sizes = [B.P.t[t][2] * (4 if B.P.t[t][0] == 0 else 1) for t in B.outputs]
    rec = sum(sizes)
    raw = np.fromfile(op, np.uint8)
    n = raw.size // rec
    for r in range(n):
        R = raw[r * rec:(r + 1) * rec]
        o = qm.run(X[r:r + 1])
        y = np.array([o["output0"][0, 0], o["output1"][0, 0]], np.float32)
        fo = R[:8].view(np.float32)
        print(f"rec {r}: board {fo} sim {y} diff {np.abs(fo - y).max():.3g}")
        if dump and r == 0:
            V = qm.V
            off, pl_off = 8, {}
            for t in B.outputs[2:]:
                nm = B.P.names[t][5:]
                pl = [p for p in B.planes if p.name == nm][0]
                nb = pl.npix() * 32
                pl_off[nm] = R[off:off + nb].reshape(pl.rows, pl.Wp, 32); off += nb
            for v, prs in B.blk.items():
                if v not in V:
                    continue
                t_ = V[v][0].numpy()
                for i, (lo, hi) in enumerate(prs):
                    a = pl_off[lo.name][1:lo.H + 1, 1:lo.W + 1].astype(np.int64) + 256 * pl_off[hi.name][1:lo.H + 1, 1:lo.W + 1].astype(np.int64)
                    e = t_[32 * i:32 * i + 32].transpose(1, 2, 0)
                    bad = a != e
                    print(f"  {v}#{i:<3d} mismatch {bad.sum()} / {bad.size}" + (f" first {np.argwhere(bad)[0]} got {a[bad][0]} want {e[bad][0]}" if bad.any() else ""))


if __name__ == "__main__":
    main()
