"""Mixed int8 + fp16-island FX extraction (PREDECLARE A18, trained FastDepth).

Always run (CPU, seconds), on a small MobileNet/NNConv-like block:
  * the fp16 island simulators reproduce their KernelSpec.reference_impl
    numerics (fp16 storage, fp32 accumulate, one rounding at the store);
  * a promoted conv / depthwise conv with a fused ReLU gets an explicit
    relu_f16 after it (the _f16 conv kernels take no activation);
  * tensor-level: the mixed golden (int8 ops + fp16 islands + casts, from
    extract_graph's own simulator) matches the fp32 model within a bound
    that the same extraction with the ReLU dropped clearly fails;
  * no precision spec -> the IR is identical to an extraction that never
    reaches the promotion code.

Opt-in (MB_FD_A18_TESTS=1; needs the trained checkpoint and the A14 bank,
several minutes per extraction): the same checks on trained FastDepth at
224 with MODELBLASTER_FASTDEPTH_MIXED=1, and MIXED unset compared with a
baseline all-int8 IR built without this change (MB_FD_BASELINE_IR).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
import torch.nn as nn

from modelblaster.pipeline import extract_graph as eg


# ---------------------------------------------------------------------------
# toy network
# ---------------------------------------------------------------------------

class _Block(nn.Module):
    """conv-bn-relu6 / dw-bn-relu6 / pw encoder, then an NNConv-style decoder
    stage (upsample, dw5x5-bn-relu, pw-bn-relu, + skip, 1x1 head)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU6())
        self.dw = nn.Sequential(nn.Conv2d(8, 8, 3, 1, 1, groups=8, bias=False), nn.BatchNorm2d(8), nn.ReLU6())
        self.pw = nn.Conv2d(8, 16, 1)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec = nn.Sequential(nn.Conv2d(16, 16, 5, 1, 2, groups=16, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                                 nn.Conv2d(16, 8, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU())
        self.skip = nn.Conv2d(3, 8, 1)
        self.head = nn.Conv2d(8, 1, 1)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                with torch.no_grad():
                    m.running_mean.uniform_(-0.2, 0.2)
                    m.running_var.uniform_(0.5, 1.5)
                    m.weight.uniform_(0.5, 1.5)
                    m.bias.uniform_(-0.3, 0.3)

    def forward(self, x):
        y = self.pw(self.dw(self.stem(x)))
        y = self.dec(self.up(y)) + self.skip(x)
        return self.head(y)


FP16_OPS = {"dw.0", "up", "dec.0", "dec.3", "add", "head"}


def _calib(n=8):
    g = torch.Generator().manual_seed(1)
    return [torch.rand((1, 3, 16, 16), generator=g) * 2 - 1 for _ in range(n)]


def _extract(tmp_path, tag, fp16_ops, dump=True):
    net = _Block().eval()
    calib = _calib()
    out = str(tmp_path / tag)
    act = str(tmp_path / f"{tag}_act.npz")
    old = os.environ.get("MB_INT8_DUMP_ACTIVATIONS")
    if dump:
        os.environ["MB_INT8_DUMP_ACTIVATIONS"] = act
    try:
        eg.extract(net, calib[0], "toy", out, quant="int8", calibration_samples=calib, fp16_op_names=fp16_ops)
    finally:
        if old is None:
            os.environ.pop("MB_INT8_DUMP_ACTIVATIONS", None)
        else:
            os.environ["MB_INT8_DUMP_ACTIVATIONS"] = old
    g = json.load(open(os.path.join(out, "graph.json")))
    return net, calib, out, g, (np.load(act) if dump else None)


def _fp32_tensors(net, x):
    gm = eg._trace(net, [x])
    eg._fold_conv_bn(gm)
    cap = eg._CaptureTensors(gm)
    with torch.no_grad():
        cap.run(x)
    return {k: v.double().numpy() for k, v in cap.tensors.items()}


def _rel(a, r):
    a = np.asarray(a, np.float64).reshape(-1)
    r = np.asarray(r, np.float64).reshape(-1)
    return float(np.linalg.norm(a - r) / max(np.linalg.norm(r), 1e-30))


def _tensor_rel_l2(g, act, ref):
    """rel-L2 vs fp32 of every IR tensor that has an fp32 counterpart: f16 tensors as stored, i8 tensors
    dequantised at their IR scale."""
    rows = {}
    for t, tm in g["tensors"].items():
        if t not in act.files or t not in ref or act[t].size != ref[t].size:
            continue
        if tm.get("dtype") == "f16":
            d = act[t].astype(np.float64)
        elif tm.get("dtype") == "i8" and tm.get("quant"):
            d = act[t].astype(np.float64) * float(tm["quant"]["scale"])
        else:
            continue
        rows[t] = (tm["dtype"], _rel(d, ref[t]))
    return rows


# ---------------------------------------------------------------------------
# simulators vs reference_impl numerics
# ---------------------------------------------------------------------------

def _ref_conv2d_f16(x, w, b, sh):
    """Literal transcription of CONV2D_F16.reference_impl (scalar loops, float32 acc)."""
    N, IC, IH, IW, OC = 1, sh["IC"], sh["IH"], sh["IW"], sh["OC"]
    KH, KW, SH, SW, PH, PW, DH, DW = (sh[k] for k in ("KH", "KW", "SH", "SW", "PH", "PW", "DH", "DW"))
    OH = (IH + 2 * PH - DH * (KH - 1) - 1) // SH + 1
    OW = (IW + 2 * PW - DW * (KW - 1) - 1) // SW + 1
    x = x.reshape(IC, IH, IW); w = w.reshape(OC, IC, KH, KW)
    out = np.zeros((OC, OH, OW), np.float16)
    for oc in range(OC):
        for oh in range(OH):
            for ow in range(OW):
                acc = np.float32(b[oc])
                for ic in range(IC):
                    for kh in range(KH):
                        ih = oh * SH - PH + kh * DH
                        if ih < 0 or ih >= IH:
                            continue
                        for kw in range(KW):
                            iw = ow * SW - PW + kw * DW
                            if iw < 0 or iw >= IW:
                                continue
                            acc = np.float32(acc + np.float32(np.float32(x[ic, ih, iw]) * np.float32(w[oc, ic, kh, kw])))
                out[oc, oh, ow] = np.float16(acc)
    return out


def _ref_dw_f16(x, w, b, sh):
    """Literal transcription of DEPTHWISE_CONV2D_F16.reference_impl."""
    C, IH, IW, KH, KW, SH, SW, PH, PW = (sh[k] for k in ("OC", "IH", "IW", "KH", "KW", "SH", "SW", "PH", "PW"))
    OH = (IH + 2 * PH - KH) // SH + 1
    OW = (IW + 2 * PW - KW) // SW + 1
    x = x.reshape(C, IH, IW); w = w.reshape(C, KH, KW)
    out = np.zeros((C, OH, OW), np.float16)
    for c in range(C):
        for oh in range(OH):
            for ow in range(OW):
                acc = np.float32(b[c])
                for kh in range(KH):
                    ih = oh * SH - PH + kh
                    if ih < 0 or ih >= IH:
                        continue
                    for kw in range(KW):
                        iw = ow * SW - PW + kw
                        if iw < 0 or iw >= IW:
                            continue
                        acc = np.float32(acc + np.float32(np.float32(x[c, ih, iw]) * np.float32(w[c, kh, kw])))
                out[c, oh, ow] = np.float16(acc)
    return out


@pytest.mark.parametrize("sh", [
    dict(IC=5, IH=7, IW=6, OC=4, KH=3, KW=3, SH=1, SW=1, PH=1, PW=1, DH=1, DW=1),
    dict(IC=3, IH=9, IW=9, OC=2, KH=3, KW=2, SH=2, SW=2, PH=1, PW=0, DH=2, DW=1),
    dict(IC=40, IH=4, IW=4, OC=6, KH=1, KW=1, SH=1, SW=1, PH=0, PW=0, DH=1, DW=1),
])
def test_conv2d_f16_sim_matches_reference_impl(sh):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, (sh["IC"], sh["IH"], sh["IW"])).astype(np.float16)
    w = rng.normal(0, 0.5, (sh["OC"], sh["IC"], sh["KH"], sh["KW"])).astype(np.float16)
    b = rng.normal(0, 1, sh["OC"]).astype(np.float16)
    got = eg._sim_conv2d_f16(x, sh, w, b).reshape(-1)
    want = _ref_conv2d_f16(x, w, b, sh).reshape(-1)
    assert got.dtype == np.float16
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("sh", [
    dict(OC=4, IH=7, IW=6, KH=3, KW=3, SH=1, SW=1, PH=1, PW=1),
    dict(OC=3, IH=8, IW=8, KH=5, KW=5, SH=1, SW=1, PH=2, PW=2),
    dict(OC=2, IH=9, IW=9, KH=3, KW=3, SH=2, SW=2, PH=1, PW=1),
])
def test_depthwise_conv2d_f16_sim_matches_reference_impl(sh):
    rng = np.random.default_rng(1)
    x = rng.normal(0, 2, (sh["OC"], sh["IH"], sh["IW"])).astype(np.float16)
    w = rng.normal(0, 0.5, (sh["OC"], 1, sh["KH"], sh["KW"])).astype(np.float16)
    b = rng.normal(0, 1, sh["OC"]).astype(np.float16)
    got = eg._sim_depthwise_conv2d_f16(x, dict(sh, IC=1), w, b).reshape(-1)
    want = _ref_dw_f16(x, w, b, sh).reshape(-1)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))


def test_elementwise_f16_sims():
    rng = np.random.default_rng(2)
    a = (rng.normal(0, 4, 257)).astype(np.float16)
    b = (rng.normal(0, 4, 257)).astype(np.float16)
    a[:3] = [np.float16(-0.0), np.float16(6.0), np.float16(6.004)]
    s = eg._sim_add_f16(a, b)
    assert np.array_equal(s.view(np.uint16),
                          np.array([np.float16(np.float32(p) + np.float32(q)) for p, q in zip(a, b)]).view(np.uint16))
    r = eg._sim_relu_f16(a)
    assert np.array_equal(r, np.where(a > 0, a, np.float16(0))) and (r >= 0).all()
    r6 = eg._sim_relu6_f16(a)
    assert r6.dtype == np.float16 and float(r6.max()) <= 6.0 and float(r6.min()) >= 0.0
    assert np.array_equal(r6, np.clip(a.astype(np.float32), 0, 6).astype(np.float16))
    up = eg._sim_upsample_nearest_f16(np.arange(12, dtype=np.float16), dict(C=1, IH=3, IW=4, scale=2))
    assert up.shape == (1, 1, 6, 8) and up[0, 0, 5, 7] == 11 and up[0, 0, 0, 1] == 0


def test_relu6_f16_spec_exists_and_emits():
    from modelblaster.pipeline.reference_kernels import KERNEL_SPECS
    assert "relu6_f16" in KERNEL_SPECS and "relu_f16" in KERNEL_SPECS
    assert "6.0f" in KERNEL_SPECS["relu6_f16"].reference_impl


# ---------------------------------------------------------------------------
# promotion + fused activation + tensor-level fidelity
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    return _extract(tmp_path_factory.mktemp("mixed"), "mixed", set(FP16_OPS))


def test_fused_relu_materialized(mixed):
    _, _, _, g, _ = mixed
    ops = g["ops"]
    by_name = {}
    for i, o in enumerate(ops):
        by_name.setdefault(o["name"], i)
    for conv in ("dec.0", "dec.3"):
        i = by_name[conv]
        o = ops[i]
        assert o["op"] in ("depthwise_conv2d_f16", "conv2d_f16")
        assert o["outputs"][0].endswith("__pre_act")
        nxt = ops[i + 1]
        assert nxt["op"] == "relu_f16" and nxt["inputs"] == o["outputs"]
        assert g["tensors"][nxt["outputs"][0]]["dtype"] == "f16"
    # no fused activation -> no relu op (the encoder depthwise is followed by a STANDALONE relu6, int8)
    i = by_name["dw.0"]
    assert ops[i]["op"] == "depthwise_conv2d_f16" and not ops[i]["outputs"][0].endswith("__pre_act")
    assert ops[i + 1]["op"] == "cast_f16_to_i8" and ops[i + 2]["op"] == "relu6_s8"
    assert sum(o["op"] == "relu_f16" for o in ops) == 2
    kinds = {o["op"] for o in ops if o.get("precision") == "fp16"}
    assert kinds <= set(eg._F16_ISLAND_SIM_OPS) | {"cast_i8_to_f16"}


def test_mixed_tensor_fidelity_vs_fp32(mixed, tmp_path, monkeypatch):
    net, calib, _, g, act = mixed
    ref = _fp32_tensors(net, calib[0])
    rows = _tensor_rel_l2(g, act, ref)
    out = g["output"]["tensors"][0]
    assert g["tensors"][out]["dtype"] == "f16"
    f16_rows = {t: r for t, (d, r) in rows.items() if d == "f16"}
    assert {"dec_2", "dec_5", "add", "head"} <= set(f16_rows)
    assert max(r for _, r in rows.values()) < 0.1, rows
    good = rows[out][1]
    assert good < 0.05

    # The same extraction with the fused ReLU silently dropped (the bug the explicit relu_f16 prevents)
    monkeypatch.setattr(eg, "_materialize_fused_activation_f16", lambda op, tm: None)
    _, _, _, g2, act2 = _extract(tmp_path, "dropped", set(FP16_OPS))
    assert not any(o["op"] == "relu_f16" for o in g2["ops"])
    bad = _rel(act2[out].astype(np.float64), ref[out])
    assert bad > 0.25 and bad > 5 * good, (good, bad)


def test_no_spec_ir_unchanged(tmp_path, monkeypatch):
    _, _, a, ga, _ = _extract(tmp_path, "nospec", None, dump=False)
    calls = []
    monkeypatch.setattr(eg, "_promote_ops_to_fp16", lambda *x, **k: calls.append(1))
    _, _, b, gb, _ = _extract(tmp_path, "empty", set(), dump=False)
    assert not calls
    assert open(os.path.join(a, "graph.json"), "rb").read() == open(os.path.join(b, "graph.json"), "rb").read()
    for f in ("weights.npz", "io.npz"):
        za, zb = np.load(os.path.join(a, f)), np.load(os.path.join(b, f))
        assert za.files == zb.files
        for k in za.files:
            assert za[k].dtype == zb[k].dtype and np.array_equal(za[k], zb[k])
    assert not any(o["op"].endswith("_f16") for o in ga["ops"])


# ---------------------------------------------------------------------------
# trained FastDepth at 224 (opt-in)
# ---------------------------------------------------------------------------

_FD_ENV = {
    "MODELBLASTER_FASTDEPTH_CKPT": "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/data/ckpt_epoch12.pt",
    "MODELBLASTER_FASTDEPTH_SKIPS": "1", "MODELBLASTER_FASTDEPTH_WIDTH_MULT": "1.0",
    "MODELBLASTER_FASTDEPTH_DECODER_CH": "512", "MODELBLASTER_FASTDEPTH_INPUT": "224",
    "MB_CALIB_BANK": "/scratch2/dima/vsros_sweep/a14_fd224/inputs/nyu_224.npz",
}
_fd = pytest.mark.skipif(
    os.environ.get("MB_FD_A18_TESTS") != "1"
    or not all(os.path.exists(_FD_ENV[k]) for k in ("MODELBLASTER_FASTDEPTH_CKPT", "MB_CALIB_BANK")),
    reason="opt-in: MB_FD_A18_TESTS=1 with the trained FastDepth checkpoint and the A14 bank")


def _fd_extract(out, mixed_on, dump=None, monkeypatch=None):
    import subprocess
    import sys
    env = dict(os.environ, **_FD_ENV)
    env.pop("MODELBLASTER_FASTDEPTH_MIXED", None)
    if mixed_on:
        env["MODELBLASTER_FASTDEPTH_MIXED"] = "1"
    if dump:
        env["MB_INT8_DUMP_ACTIVATIONS"] = dump
    subprocess.run([sys.executable, "-m", "modelblaster.pipeline.extract_graph", "--model", "fastdepth",
                    "--out-dir", out, "--quant", "int8", "--num-calibration", "32", "--fusion-target", "rvv"],
                   env=env, check=True)
    return json.load(open(os.path.join(out, "graph.json")))


@_fd
def test_fastdepth_no_spec_matches_baseline(tmp_path):
    base = os.environ.get("MB_FD_BASELINE_IR")
    if not base or not os.path.exists(os.path.join(base, "graph.json")):
        pytest.skip("MB_FD_BASELINE_IR (all-int8 IR built without the A18 change) not set")
    out = str(tmp_path / "fd_int8")
    _fd_extract(out, mixed_on=False)
    assert open(os.path.join(out, "graph.json"), "rb").read() == open(os.path.join(base, "graph.json"), "rb").read()
    for f in ("weights.npz", "io.npz"):
        za, zb = np.load(os.path.join(out, f)), np.load(os.path.join(base, f))
        assert za.files == zb.files
        for k in za.files:
            assert za[k].dtype == zb[k].dtype and np.array_equal(za[k], zb[k]), (f, k)


@_fd
def test_fastdepth_mixed_tensor_fidelity(tmp_path, monkeypatch):
    for k, v in _FD_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("MODELBLASTER_FASTDEPTH_MIXED", "1")
    from modelblaster.models import fastdepth as fd
    spec = fd.get_precision_spec()["fp16_ops"]
    assert len(spec) == 37
    out = str(tmp_path / "fd_mixed")
    dump = str(tmp_path / "fd_act.npz")
    g = _fd_extract(out, mixed_on=True, dump=dump)
    relus = [o for o in g["ops"] if o["op"] == "relu_f16"]
    assert sorted(o["name"] for o in relus) == sorted(f"dec{i}.{j}.relu" for i in range(1, 6) for j in (0, 3))
    act = np.load(dump)
    torch.manual_seed(0)
    net = fd.get_model().eval()
    x = torch.from_numpy(np.ascontiguousarray(np.load(_FD_ENV["MB_CALIB_BANK"])["calib"][0]))
    ref = _fp32_tensors(net, x)
    rows = _tensor_rel_l2(g, act, ref)
    out_t = g["output"]["tensors"][0]
    # the decoder ReLU outputs are compared, in fp16
    assert all(rows[f"dec{i}_{j}"][0] == "f16" for i in range(1, 6) for j in (2, 5))
    # Measured on calib[0] (2026-11-29): output rel-L2 0.050; the worst fp16 tensor is dec1_2 at 0.47, which is
    # the int8 encoder's own error carried in (encoder_18_2 is 0.41, and the all-int8 encoder reaches ~0.5 at
    # encoder_17_conv_2). The int8 encoder tensors are the all-int8 build's and are not judged here.
    assert rows[out_t][1] < 0.15, rows[out_t]
    f16 = {t: r for t, (d, r) in rows.items() if d == "f16"}
    assert len(f16) >= 40 and max(f16.values()) < 0.6, {t: r for t, r in f16.items() if r >= 0.6}

    # Same extraction with the decoder's fused ReLUs dropped: output rel-L2 ~141 (measured), so the 0.15 bound
    # separates the two by three orders of magnitude.
    import subprocess
    import sys
    out2, dump2 = str(tmp_path / "fd_drop"), str(tmp_path / "fd_drop_act.npz")
    code = ("import sys; from modelblaster.pipeline import extract_graph as eg; "
            "eg._materialize_fused_activation_f16 = lambda op, tm: None; "
            f"sys.argv = ['x', '--model', 'fastdepth', '--out-dir', {out2!r}, '--quant', 'int8', "
            "'--num-calibration', '32', '--fusion-target', 'rvv']; eg.main()")
    env = dict(os.environ, **_FD_ENV, MODELBLASTER_FASTDEPTH_MIXED="1", MB_INT8_DUMP_ACTIVATIONS=dump2)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    g2 = json.load(open(os.path.join(out2, "graph.json")))
    assert not any(o["op"] == "relu_f16" for o in g2["ops"])
    bad = _rel(np.load(dump2)[out_t].astype(np.float64), ref[out_t])
    assert bad > 1.0, bad
