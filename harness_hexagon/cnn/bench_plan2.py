import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from cnn_plan import Plan, SUB_LOAD
P = Plan()
x = P.tensor("input", nf32=16)
img = bytes(4 << 20)
P.op("load", SUB_LOAD, [], [], [0, 779, len(img), 0x10000], img)
for k, w in enumerate([5, 6, 7, 8, 9]):
    P.op(f"bench{k}", 41, [x], [], [0, w, 1000, 1, k], b"\0" * 64)
o = P.tensor("o", nf32=1)
P.write(sys.argv[1], [x], [o], {})
