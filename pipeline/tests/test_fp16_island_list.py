"""Generic fp16 islands for any network (PREDECLARE A21: mixed int8/fp16 variants of DroNet, YOLOv8 and FastDepth).

  * an island list comes from --fp16-ops (comma list or @file.json) or MB_FP16_ISLANDS, for any model;
  * the island simulators added for YOLOv8 / DroNet (silu_f16, sigmoid_f16, maxpool2d_f16, batchnorm2d_f16)
    reproduce their KernelSpec.reference_impl numerics (fp16 storage, fp32 math, one rounding at the store);
  * a promoted batchnorm2d stores its float scale / bias as float16 (the _f16 kernel reads _Float16), and a
    promoted op with an integer weight and no fp32 stash entry is refused;
  * end to end: a small conv / bn / maxpool / linear / sigmoid net with every op an island extracts, its golden
    runs through the new simulators, and its outputs track the fp32 model.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from modelblaster.pipeline import extract_graph as eg


def test_island_list_forms(tmp_path):
    assert eg._read_fp16_island_list("a, b,,c") == {"a", "b", "c"}
    p = tmp_path / "isl.json"
    p.write_text(json.dumps(["conv1", "act1"]))
    assert eg._read_fp16_island_list(f"@{p}") == {"conv1", "act1"}
    assert eg._read_fp16_island_list(str(p)) == {"conv1", "act1"}
    p.write_text(json.dumps({"fp16_ops": ["head"]}))
    assert eg._read_fp16_island_list(f"@{p}") == {"head"}


def _f(v):
    return np.float32(v)


def _expf(v):
    """expf: the float32 nearest the exponential (inf on overflow)."""
    with np.errstate(over="ignore"):
        return np.float32(np.exp(np.float64(v)))


def test_silu_sigmoid_f16_match_reference():
    x = np.concatenate([np.linspace(-20, 20, 4001), [-60000.0, 60000.0, 0.0]]).astype(np.float16)
    want_silu = np.array([np.float16(_f(v) * _f(_f(1) / _f(_f(1) + _expf(-_f(v))))) for v in x])
    want_sig = np.array([np.float16(_f(1) / _f(_f(1) + _expf(-_f(v)))) for v in x])
    with np.errstate(over="ignore"):
        got_silu = eg._sim_silu_f16(x)
        got_sig = eg._sim_sigmoid_f16(x)
    assert np.array_equal(got_silu.view(np.uint16), want_silu.view(np.uint16))
    assert np.array_equal(got_sig.view(np.uint16), want_sig.view(np.uint16))


@pytest.mark.parametrize("sh", [
    dict(C=3, IH=8, IW=8, KH=3, KW=3, SH=2, SW=2, PH=1, PW=1, DH=1, DW=1),
    dict(C=2, IH=5, IW=5, KH=5, KW=5, SH=1, SW=1, PH=2, PW=2, DH=1, DW=1),
    dict(C=4, IH=7, IW=6, KH=2, KW=2, SH=2, SW=2, PH=0, PW=0, DH=1, DW=1),
])
def test_maxpool2d_f16_matches_reference(sh):
    OH = (sh["IH"] + 2 * sh["PH"] - sh["DH"] * (sh["KH"] - 1) - 1) // sh["SH"] + 1
    OW = (sh["IW"] + 2 * sh["PW"] - sh["DW"] * (sh["KW"] - 1) - 1) // sh["SW"] + 1
    sh = dict(sh, OH=OH, OW=OW)
    x = np.random.default_rng(0).normal(0, 3, (sh["C"], sh["IH"], sh["IW"])).astype(np.float16)
    want = np.full((sh["C"], OH, OW), np.float16(-65504), np.float16)
    for c in range(sh["C"]):
        for oh in range(OH):
            for ow in range(OW):
                for kh in range(sh["KH"]):
                    for kw in range(sh["KW"]):
                        ih = oh * sh["SH"] - sh["PH"] + kh * sh["DH"]
                        iw = ow * sh["SW"] - sh["PW"] + kw * sh["DW"]
                        if 0 <= ih < sh["IH"] and 0 <= iw < sh["IW"]:
                            want[c, oh, ow] = max(want[c, oh, ow], x[c, ih, iw])
    got = eg._sim_maxpool2d_f16(x, sh).reshape(want.shape)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))


def test_batchnorm2d_f16_matches_reference():
    rng = np.random.default_rng(2)
    sh = dict(N=1, C=5, H=3, W=4)
    x = rng.normal(0, 2, (5, 3, 4)).astype(np.float16)
    s = rng.normal(1, 0.3, 5).astype(np.float16)
    b = rng.normal(0, 1, 5).astype(np.float16)
    want = np.array([[[np.float16(_f(s[c]) * _f(x[c, h, w]) + _f(b[c])) for w in range(4)] for h in range(3)]
                     for c in range(5)])
    got = eg._sim_batchnorm2d_f16(x, sh, s, b, relu=False).reshape(want.shape)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))
    got_r = eg._sim_batchnorm2d_f16(x, sh, s, b, relu=True).reshape(want.shape)
    assert np.array_equal(got_r, np.maximum(want, np.float16(0)))


def test_promotion_casts_float_params_and_refuses_unstashed_int_weights():
    ops = [{"name": "bn", "op": "batchnorm2d_s8", "weight": "bn.scale", "bias": "bn.bias", "inputs": ["x"],
            "outputs": ["y"], "shape": dict(N=1, C=2, H=1, W=1),
            "quant": {"scale_in": 0.1, "scale_out": 0.1, "activation_min": -128, "activation_max": 127}}]
    tm = {"x": {"shape": [1, 2, 1, 1], "dtype": "i8", "quant": {"scale": 0.1}},
          "y": {"shape": [1, 2, 1, 1], "dtype": "i8", "quant": {"scale": 0.1}}}
    wb = {"bn.scale": np.array([1.5, 0.25], np.float32), "bn.bias": np.array([0.1, -0.2], np.float32)}
    eg._promote_ops_to_fp16(ops, {"bn"}, tm, wb, {})
    assert ops[0]["op"] == "batchnorm2d_f16"
    assert wb["bn.scale"].dtype == np.float16 and wb["bn.bias"].dtype == np.float16
    ops2 = [{"name": "c", "op": "conv2d_s8", "weight": "c.w", "bias": "c.b", "inputs": ["x"], "outputs": ["y"],
             "quant": {"activation_min": -128, "activation_max": 127}}]
    tm2 = {k: dict(v) for k, v in tm.items()}
    with pytest.raises(RuntimeError, match="no fp32 stash entry"):
        eg._promote_ops_to_fp16(ops2, {"c"}, tm2, {"c.w": np.zeros(4, np.int8), "c.b": np.zeros(2, np.int32)}, {})


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.bn = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(8 * 4 * 4, 2)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.bn(self.pool(self.conv(x))))
        return self.sig(self.fc(torch.flatten(x, 1)))


def test_any_network_all_islands_end_to_end(tmp_path):
    torch.manual_seed(0)
    net = _Net().eval()
    with torch.no_grad():
        net.bn.running_mean.uniform_(-0.2, 0.2)
        net.bn.running_var.uniform_(0.5, 1.5)
    xs = [torch.rand(1, 3, 8, 8) for _ in range(4)]
    base = eg.extract(net, xs[0], name="isl", out_dir=str(tmp_path / "i8"), quant="int8",
                      calibration_samples=xs)
    g8 = json.load(open(tmp_path / "i8" / "graph.json"))
    names = {o["name"] for o in g8["ops"] if o["op"] != "view"}
    eg.extract(net, xs[0], name="isl", out_dir=str(tmp_path / "mx"), quant="int8", calibration_samples=xs,
               fp16_op_names=names)
    g = json.load(open(tmp_path / "mx" / "graph.json"))
    kinds = {o["op"] for o in g["ops"]}
    assert {"maxpool2d_f16", "batchnorm2d_f16", "linear_f16", "sigmoid_f16"} <= kinds | {"conv2d_f16"}
    z = np.load(tmp_path / "mx" / "io.npz")
    with torch.no_grad():
        ref = net(xs[0]).numpy().reshape(-1)
    out = z["output"].astype(np.float32).reshape(-1)
    assert np.all(np.isfinite(out))
    assert np.max(np.abs(out - ref)) < 2e-2
    del base
