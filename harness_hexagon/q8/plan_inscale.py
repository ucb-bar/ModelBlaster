#!/usr/bin/env python3
"""Rescale the input quantize of one q8 IN op of a packed plan (q8_plan.py format): the IN op computes
q = round(x * fp[0]); a plan built for inputs x / k takes x directly when fp[0] is divided by k.

  plan_inscale.py IN_PREFIX OUT_PREFIX OPNAME K      e.g.  p12 p12k s.in 255
(ViPlanner: the forest_dog export feeds sem in [0, 255], the W8A8 plans were built for sem / 255.)
Writes OUT.plan (patched), OUT.wblob / OUT.cblob (copies), OUT.names.json (+ inscale record)."""
import json, shutil, struct, sys
import numpy as np

NIN, NOUT, NW, NIP, NFP = 8, 4, 6, 40, 4
OPW = 3 + NIN + NOUT + NW + NIP + NFP


def main():
    src, dst, opname, k = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    w = np.fromfile(src + ".plan", np.int64)
    nt, nops, nin, nout = int(w[1]), int(w[2]), int(w[3]), int(w[4])
    meta = json.load(open(src + ".names.json"))
    i = meta["ops"].index(opname)
    base = 7 + 5 * nt + nin + nout + i * OPW
    assert int(w[base]) == 100 and int(w[base + 3 + NIN + NOUT + NW]) == 1, "not a q8 IN op"
    fpi = base + 3 + NIN + NOUT + NW + NIP
    old = struct.unpack("<d", struct.pack("<q", int(w[fpi])))[0]
    new = float(np.float32(old / k))
    w[fpi] = struct.unpack("<q", struct.pack("<d", new))[0]
    w.tofile(dst + ".plan")
    for ext in (".wblob", ".cblob"):
        shutil.copyfile(src + ext, dst + ext)
    meta["inscale"] = {"op": opname, "k": k, "fp_old": old, "fp_new": new, "src": src}
    open(dst + ".names.json", "w").write(json.dumps(meta))
    print(f"{opname}: fp {old!r} -> {new!r}")


if __name__ == "__main__":
    main()
