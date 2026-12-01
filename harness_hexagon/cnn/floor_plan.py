"""floor plan: one LOAD op (no work) -> dispatch floor of a cnn plan"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from cnn_plan import Plan, SUB_LOAD
P = Plan()
x = P.tensor("input", nf32=16)
P.op("load", SUB_LOAD, [], [], [0, 778, 4096, 0x10000], bytes(4096))
o = P.tensor("o", nf32=1)
P.write(sys.argv[1], [x], [o], {})
