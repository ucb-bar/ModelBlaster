"""Minimal ONNX interpreter (torch, fp32) for the CNNs of the htp cnn plans (YOLOv8n, DroNet): runs the graph, returns
every tensor (for calibration ranges and the IR extraction in cnn_ir.py)."""
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.append("/scratch2/dima/vsros_sweep/ventuno/a7/pylib")
import onnx  # noqa: E402
from onnx import numpy_helper as nh  # noqa: E402


class Graph:
    def __init__(self, path):
        m = onnx.load(path)
        self.g = m.graph
        self.init = {i.name: nh.to_array(i) for i in self.g.initializer}
        self.nodes = []
        for nd in self.g.node:
            a = {x.name: onnx.helper.get_attribute_value(x) for x in nd.attribute}
            if nd.op_type == "Constant":
                a["value"] = nh.to_array(a["value"])
            self.nodes.append((nd.op_type, list(nd.input), list(nd.output), a))
        self.inputs = [i.name for i in self.g.input if i.name not in self.init]
        self.outputs = [o.name for o in self.g.output]

    def run(self, x, keep=True):
        """x: np [N, C, H, W] float32 -> dict name -> torch tensor (all tensors when keep)"""
        T = {k: torch.from_numpy(np.asarray(v)) for k, v in self.init.items()}
        T[self.inputs[0]] = torch.from_numpy(np.ascontiguousarray(x, np.float32))
        for op, ins, outs, a in self.nodes:
            X = [T[i] if i else None for i in ins]
            if op == "Constant":
                y = torch.from_numpy(np.asarray(a["value"]))
            elif op == "Conv":
                p = a.get("pads", [0, 0, 0, 0])
                assert p[0] == p[2] and p[1] == p[3]
                y = F.conv2d(X[0], X[1].float(), X[2].float() if len(X) > 2 else None, stride=a.get("strides", [1, 1]),
                             padding=(p[0], p[1]), groups=a.get("group", 1))
            elif op == "Sigmoid":
                y = torch.sigmoid(X[0])
            elif op == "Relu":
                y = torch.relu(X[0])
            elif op == "Mul":
                y = X[0] * X[1]
            elif op == "Add":
                y = X[0] + X[1]
            elif op == "Div":
                y = X[0] // X[1] if not X[0].is_floating_point() else X[0] / X[1]
            elif op == "Shape":
                y = torch.tensor(list(X[0].shape), dtype=torch.int64)
            elif op == "Gather":
                y = torch.index_select(X[0], a.get("axis", 0), X[1].reshape(-1).long()).reshape(X[1].shape) \
                    if X[0].dim() == 1 else None
            elif op == "Slice":
                st, en = X[1].tolist(), X[2].tolist()
                ax = X[3].tolist() if len(X) > 3 and X[3] is not None else list(range(len(st)))
                y = X[0]
                for s, e, d in zip(st, en, ax):
                    y = y.narrow(d, s, min(e, y.shape[d]) - s)
            elif op == "Concat":
                y = torch.cat(X, a["axis"])
            elif op == "MaxPool":
                p = a.get("pads", [0, 0, 0, 0])
                k, s = a["kernel_shape"], a.get("strides", [1, 1])
                y = F.max_pool2d(X[0], k, s, (p[0], p[1]), ceil_mode=bool(a.get("ceil_mode", 0)))
            elif op == "Resize":
                sc = X[2] if len(X) > 2 and X[2] is not None and X[2].numel() else None
                assert a.get("mode", b"nearest") in (b"nearest", "nearest")
                f = int(sc[2].item()) if sc is not None else X[3][2].item() // X[0].shape[2]
                y = X[0].repeat_interleave(f, 2).repeat_interleave(f, 3)
            elif op == "BatchNormalization":
                y = F.batch_norm(X[0], X[3].float(), X[4].float(), X[1].float(), X[2].float(), False, 0.0, a.get("epsilon", 1e-5))
            elif op == "Reshape":
                sh = [int(v) if int(v) != 0 else X[0].shape[i] for i, v in enumerate(X[1].tolist())]
                if sh[0] == 1:
                    sh[0] = X[0].shape[0]                 # exports fix batch 1: keep the run's batch
                y = X[0].reshape(sh)
            elif op == "Flatten":
                y = X[0].reshape(X[0].shape[0], -1)
            elif op == "Gemm":
                assert a.get("transB", 0) == 1
                y = X[0] @ X[1].float().T + X[2].float()
            else:
                raise SystemExit(f"op {op} not handled")
            T[outs[0]] = y
        return T
