"""For each dc16 chain of an IR: producer op of the conv's input tensor, its other readers; and for each conv output
(the activation's output when fused) its readers. Shows which edges are dc -> dc (producer-side plane layout)."""
import sys, collections
sys.path.insert(0, "/scratch2/dima/k3_m5/modelblaster/harness_k3ir/tools")
from mbir import load_ir
import dc_walk, f16_ir
ir = load_ir(sys.argv[1]); ops = ir.ops
ch = dc_walk.chains(ir, 16)
prod = {}; readers = collections.defaultdict(list)
for i, o in enumerate(ops):
    for t in o["outputs"]: prod[t] = i
    for t in o["inputs"]: readers[t].append(i)
def kind(i): return f16_ir.base_kind(ops[i]["op"]) if i is not None else "input"
dcin = {}
for li, (im, qo, l) in ch.items():
    x = im["inputs"][0]; p = prod.get(x)
    sh = im["shape"]
    rd = [kind(r) + str(r) for r in readers[x]]
    print(f"conv {li:4d} k{sh['KH']}x{sh['KW']} s{sh['SH']} IC{sh.get('C', '?')} in<-{kind(p)}{p} readers={rd}")
