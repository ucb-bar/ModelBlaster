import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from cnn_plan import Plan, SUB_LOAD
P = Plan()
x = P.tensor("input", nf32=16)
img = bytes(4 << 20)
P.op("load", SUB_LOAD, [], [], [0, 780, len(img), 0x10000], img)
# slot 8: HMX alone (1000 groups kt8); slot 9: HMX + 3 copy threads (2000 x 16 vectors), slots 12/13 per-role; slot 10: + 3 pack threads
P.op("b0", 41, [x], [], [0, 5, 2000, 1, 0], b"\0" * 64)
P.op("b1", 41, [x], [], [0, 10, 2000, 4, 1], b"\0" * 64)
P.op("b2", 41, [x], [], [0, 11, 2000, 4, 2], b"\0" * 64)
o = P.tensor("o", nf32=1)
P.write(sys.argv[1], [x], [o], {})
