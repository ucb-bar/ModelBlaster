"""bench plan: LOAD (small image) + BENCH ops; slot k of the cnn counters = op k"""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from cnn_plan import Plan, SUB_LOAD
P = Plan()
x = P.tensor("input", nf32=16)
img = bytes(3 << 20)
P.op("load", SUB_LOAD, [], [], [0, 777, len(img), 0x10000], img)
N = 2000
# (which, threads): copy 1t, pack32 1t, pack0 1t, lut 1t, shuf 1t, pack32 4t, lut 4t, copy 4t
for k, (w, t) in enumerate([(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (1, 4), (3, 4), (0, 4)]):
    P.op(f"bench{k}", 41, [x], [], [0, w, N, t, k], b"\0" * 64)
o = P.tensor("o", nf32=1)
P.write(sys.argv[1], [x], [o], {})
