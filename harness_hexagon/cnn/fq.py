"""fake-quant float model (activation quantization only, per-channel (s, z) from a QModel) for error attribution"""
import numpy as np, torch
from onnx_run import Graph

def run_fq(G, X, qp_by_onnx, names):
    Tt = {k: torch.from_numpy(np.array(v)) for k, v in G.init.items()}
    Tt[G.inputs[0]] = torch.from_numpy(X)
    for op, ins, outs, a in G.nodes:
        g2 = Graph.__new__(Graph); g2.nodes = [(op, ins, outs, a)]; g2.inputs = [ins[0]]
        g2.init = {i: Tt[i].numpy() for i in ins[1:] if i}
        y = g2.run(Tt[ins[0]].numpy())[outs[0]]
        k = outs[0]
        if k in names and y.is_floating_point() and y.dim() == 4:
            s, z = qp_by_onnx[k]
            s = torch.from_numpy(np.asarray(s)).view(1, -1, 1, 1); z = torch.from_numpy(np.asarray(z)).view(1, -1, 1, 1)
            y = ((torch.clamp(torch.round(y / s) + z, 0, 255) - z) * s).float()
        Tt[k] = y
    return Tt
