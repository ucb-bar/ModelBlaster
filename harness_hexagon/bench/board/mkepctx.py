"""mkepctx.py OUT.onnx CTX.bin GRAPH 'in:name:d0,d1,..;...' 'out:...' : EPContext wrapper (embed_mode 0) for a QNN context binary"""
import sys, os, onnx
from onnx import helper, TensorProto
out, ctx, graph, ins, outs = sys.argv[1:6]
def vi(spec):
    r = []
    for s in spec.split(";"):
        n, d = s.split(":"); r.append(helper.make_tensor_value_info(n, TensorProto.FLOAT, [int(x) for x in d.split(",")]))
    return r
I, O = vi(ins), vi(outs)
node = helper.make_node("EPContext", [i.name for i in I], [o.name for o in O], name="qnn_ctx", domain="com.microsoft",
                        embed_mode=0, ep_cache_context=os.path.basename(ctx), main_context=1, source="QNN", partition_name=graph)
g = helper.make_graph([node], "w", I, O)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)])
onnx.save(m, out); print("saved", out)
