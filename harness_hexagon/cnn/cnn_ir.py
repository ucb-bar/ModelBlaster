"""ONNX CNN (YOLOv8n, DroNet) -> a small IR of the ops the htp cnn kinds run:
  conv (act silu / relu / none; stride 1 or 2; optional per-input-channel BN+ReLU folded as a threshold, DroNet),
  add, concat, split (channel slice), maxpool, up2 (nearest), gemm head (DroNet).
Every IR value names an ONNX tensor, so calibration ranges come straight from onnx_run.Graph.run."""
import numpy as np
from onnx_run import Graph


def build_ir(path, x0):
    G = Graph(path)
    T = G.run(x0)
    prod = {}
    for i, (op, ins, outs, a) in enumerate(G.nodes):
        prod[outs[0]] = i
    cons = {}
    for i, (op, ins, outs, a) in enumerate(G.nodes):
        for t in ins:
            cons.setdefault(t, []).append(i)
    init = G.init
    ir = []
    alias = {}                      # onnx tensor -> IR value (fused activations)
    done = set()
    shape = lambda t: tuple(T[t].shape)

    def val(t):
        return alias.get(t, t)

    nodes = G.nodes
    for i, (op, ins, outs, a) in enumerate(nodes):
        if i in done:
            continue
        if op in ("Constant", "Shape", "Gather", "Div") or (op in ("Add", "Mul") and ins[0] not in T or
                                                            (op in ("Add", "Mul") and T[outs[0]].dim() <= 1)):
            continue
        if op == "Conv":
            W, b = init[ins[1]], init[ins[2]] if len(ins) > 2 else np.zeros(init[ins[1]].shape[0], np.float32)
            p = a.get("pads", [0, 0, 0, 0])[0]
            s = a.get("strides", [1, 1])[0]
            act, out = None, outs[0]
            c = cons.get(out, [])
            # silu: Sigmoid(x) + Mul(x, sig)
            sig = [j for j in c if nodes[j][0] == "Sigmoid"]
            if len(sig) == 1 and len(c) == 2:
                mul = [j for j in c if nodes[j][0] == "Mul"][0]
                act, out = "silu", nodes[mul][2][0]
                done |= {sig[0], mul}
            elif len(c) == 1 and nodes[c[0]][0] == "Relu":
                act, out = "relu", nodes[c[0]][2][0]
                done.add(c[0])
            src = val(ins[0])
            ir.append(dict(op="conv", src=src, W=W.astype(np.float64), b=b.astype(np.float64), stride=s, pad=p, act=act,
                           out=out, pre=outs[0], k=W.shape[2], shape=shape(outs[0])))
        elif op == "Add":
            ir.append(dict(op="add", a=val(ins[0]), b=val(ins[1]), out=outs[0], shape=shape(outs[0])))
        elif op == "Reshape" and T[ins[0]].dim() == 4 and T[outs[0]].dim() == 3:
            alias[outs[0]] = val(ins[0])           # [1, C, H, W] -> [1, C, H W] head flatten (forest_dog export)
        elif op == "Concat":
            if T[outs[0]].dim() < 4:
                if T[outs[0]].dim() == 3 and outs[0] in G.outputs and a["axis"] in (2, -1):
                    # graph output [1, C, sum H W]: per-level conv outputs, flattened and concatenated along the pixels
                    ir.append(dict(op="flatout", srcs=[val(t) for t in ins], out=outs[0], shape=tuple(T[outs[0]].shape),
                                   graph_out=True))
                continue
            ir.append(dict(op="concat", srcs=[val(t) for t in ins], out=outs[0], shape=shape(outs[0])))
        elif op == "Slice":
            # channel slice: find c0 from the start values
            x = T[ins[0]]
            st = T[ins[1]].tolist()[0]
            n = T[outs[0]].shape[1]
            ir.append(dict(op="split", src=val(ins[0]), c0=int(st), c1=int(st) + n, out=outs[0], shape=shape(outs[0])))
        elif op == "MaxPool":
            pp = a.get("pads", [0, 0, 0, 0])[0]
            ir.append(dict(op="maxpool", src=val(ins[0]), k=a["kernel_shape"][0], s=a.get("strides", [1, 1])[0], p=pp,
                           out=outs[0], shape=shape(outs[0])))
        elif op == "Resize":
            ir.append(dict(op="up2", src=val(ins[0]), out=outs[0], shape=shape(outs[0])))
        elif op == "BatchNormalization":
            # DroNet: BN -> Relu -> Conv: fold as a per-channel threshold into the consumer conv (bnrelu)
            sc, bi, mu, var = (init[ins[k]].astype(np.float64) for k in (1, 2, 3, 4))
            g = sc / np.sqrt(var + a.get("epsilon", 1e-5))
            bb = bi - mu * g
            c = cons[outs[0]]
            assert len(c) == 1 and nodes[c[0]][0] == "Relu"
            done.add(c[0])
            alias[nodes[c[0]][2][0]] = ("bnrelu", val(ins[0]), g, bb)
        elif op in ("Flatten",):
            alias[outs[0]] = val(ins[0])
        elif op == "Relu":                              # relu on the flattened residual (DroNet head)
            alias[outs[0]] = ("relu", val(ins[0]))
        elif op == "Gemm":
            ir.append(dict(op="gemm", src=val(ins[0]), W=init[ins[1]].astype(np.float64), b=init[ins[2]].astype(np.float64),
                           out=outs[0], sigmoid=False))
        elif op == "Sigmoid":
            prev = [d for d in ir if d.get("out") == ins[0]][0]
            prev["sigmoid"] = True
            prev["out_final"] = outs[0]
        elif op == "Mul":
            raise SystemExit(f"unfused Mul {outs[0]}")
        else:
            raise SystemExit(f"IR: op {op} not handled ({outs[0]})")
    # convs whose outputs reach a graph output through a concat: int16 output, dequantised at the output
    for d in ir:
        if d["op"] == "concat" and d["out"] in G.outputs:
            for t in d["srcs"]:
                for c in ir:
                    if c.get("out") == t and c["op"] == "conv":
                        c["v16"] = True
            d["graph_out"] = True
    for d in ir:
        if d["op"] == "flatout":
            for t in d["srcs"]:
                c = [x for x in ir if x.get("out") == t and x["op"] == "conv"]
                assert len(c) == 1, t
                c[0]["v16"] = True
    return G, T, ir


if __name__ == "__main__":
    import sys
    x = np.random.rand(1, 3, int(sys.argv[2]), int(sys.argv[2])).astype(np.float32)
    G, T, ir = build_ir(sys.argv[1], x)
    for d in ir:
        print({k: (v if not isinstance(v, np.ndarray) else v.shape) for k, v in d.items() if k not in ("b",)})
