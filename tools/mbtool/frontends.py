"""Model front ends for the tools: a model is turned into a KernelBench-style bench file (class Model,
get_inputs), the input pipeline/extract_graph.py --bench-file accepts.

  NAME           a registered models/<NAME>.py: extract_graph.py --model NAME (returned as 'model:NAME')
  path.py        an existing bench file (used as is)
  path.onnx      converted by onnx2torch at extract time (the ONNX file stays where it is); input shapes from the
                 graph (dynamic dimensions -> --dim NAME=V, default 1). onnx / onnx2torch must be importable
                 (MB_EXTRA_PYTHONPATH); converter gaps show up as extraction errors and are reported as such."""
from __future__ import annotations

import os
from pathlib import Path

from . import env

_ONNX = '''import numpy as np
import torch
import torch.fx.proxy as _px
from onnx2torch import convert

# onnx2torch computes some arguments (Slice bounds of a dynamic Pad, ...) as numpy scalars at forward time; FX only
# records Python values. Local to this generated file: the tracer sees the same values as Python ints / floats.
_ca = _px.TracerBase.create_arg


def _create_arg(self, a):
    return _ca(self, a.item() if isinstance(a, np.generic) else a)


_px.TracerBase.create_arg = _create_arg

_PATH = {path!r}
_SHAPES = {shapes!r}


def _py(v):
    """numpy scalars / arrays in converter-built modules and graph arguments -> Python values (FX cannot trace them)"""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return type(v)(_py(x) for x in v)
    if isinstance(v, dict):
        return {{k: _py(x) for k, x in v.items()}}
    return v


def _clean(gm):
    for mod in gm.modules():
        for k, v in list(vars(mod).items()):
            if not k.startswith("_") and not isinstance(v, (torch.Tensor, torch.nn.Module)):
                nv = _py(v)
                if nv is not v:
                    setattr(mod, k, nv)
    if hasattr(gm, "graph"):
        for n in gm.graph.nodes:
            n.args, n.kwargs = _py(n.args), _py(n.kwargs)
        gm.recompile()
    return gm


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = _clean(convert(_PATH))

    def forward(self, {args}):
        return self.m({args})


def get_inputs():
    g = torch.Generator().manual_seed({seed})
    return [torch.randn(*s, generator=g) for s in _SHAPES]


def get_init_inputs():
    return []
'''


def onnx_inputs(path: str, dims: dict | None = None) -> list[tuple[str, list[int]]]:
    import onnx  # noqa: PLC0415
    m = onnx.load(path, load_external_data=False)
    inits = {i.name for i in m.graph.initializer}
    res = []
    for i in m.graph.input:
        if i.name in inits:
            continue
        sh = []
        for d in i.type.tensor_type.shape.dim:
            if d.HasField("dim_value") and d.dim_value > 0:
                sh.append(int(d.dim_value))
            else:
                sh.append(int((dims or {}).get(d.dim_param, 1)))
        res.append((i.name, sh))
    return res


def onnx_op_types(path: str) -> dict:
    import collections  # noqa: PLC0415
    import onnx  # noqa: PLC0415
    m = onnx.load(path, load_external_data=False)
    c = collections.Counter(n.op_type for n in m.graph.node)
    pads = collections.Counter(next((a.s.decode() for a in n.attribute if a.name == "mode"), "constant")
                               for n in m.graph.node if n.op_type == "Pad")
    return {"op_types": dict(c), "pad_modes": dict(pads)}


def bench_for(model: str, out_dir: str, dims: dict | None = None, seed: int = 0) -> str:
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    if model.endswith(".py") and os.path.isfile(model):
        return os.path.abspath(model)
    if model.endswith(".onnx"):
        ins = onnx_inputs(model, dims)
        args = ", ".join(f"x{i}" for i in range(len(ins)))
        src = _ONNX.format(path=os.path.abspath(model), shapes=[s for _, s in ins], args=args, seed=seed)
    else:
        if not (env.ROOT / "models" / f"{model}.py").exists():
            raise SystemExit(f"unknown model {model!r}: not models/{model}.py, a .py bench file or an .onnx")
        return f"model:{model}"          # extract_graph --model NAME (the registered path, unchanged)
    b = o / "bench.py"
    b.write_text(src)
    return str(b)
