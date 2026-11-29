"""Tensor-level int8 fidelity against fp32 (pipeline/int8_tensor_fidelity.py).

Regression for the chunk2_c1 scale bug: extract_graph registered each half of a chunk(2, dim=1) with its own
calibrated scale although chunk2_c1 copies the int8 codes unchanged, so every consumer read the half at the wrong
scale. The kernel-vs-golden gates cannot see that (both follow the IR); a comparison with fp32 can.

* test_chunk_halves_* (always run, CPU, seconds): a C2f-like block whose two halves have ranges 8x apart.
* test_network_tensor_fidelity (opt-in): real networks on real calibration banks. Set
  MB_TENSOR_FIDELITY_BANKS to a JSON file {"<model>": {"bank": "<npz with 'calib'>", "env": {...}, "n_eval": N}};
  networks missing from it, or whose weights / bank are absent, are skipped. A case may carry "xfail": "<reason>"
  for a known numerical limitation that is not a lowering bug (strict: it reports when the case starts passing).
  Example (vsros sweep banks):
    {"yolov8_nano": {"bank": ".../a8_recal/inputs/coco_160.npz"},
     "dronet": {"bank": ".../a8_recal/inputs/idsia_112.npz"}}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from modelblaster.pipeline import int8_tensor_fidelity as tf  # noqa: E402


class _C2fLike(nn.Module):
    """conv -> chunk(2, 1) -> conv(half 1) + half 1 -> cat(half 0, half 1, y) -> conv. The first conv's output
    channels are scaled so that half 0 spans ~8x the range of half 1 (as in YOLOv8's first C2f)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.c0 = nn.Conv2d(3, 16, 3, padding=1)
        with torch.no_grad():
            g = torch.ones(16, 1, 1, 1)
            g[:8] = 8.0
            self.c0.weight.mul_(g)
            self.c0.bias.mul_(g.view(-1))
        self.m = nn.Conv2d(8, 8, 3, padding=1)
        self.c1 = nn.Conv2d(24, 8, 1)

    def forward(self, x):
        a, b = self.c0(x).chunk(2, 1)
        y = self.m(b) + b
        return self.c1(torch.cat([a, b, y], 1))


def _calib(n=8, shape=(1, 3, 16, 16)):
    g = torch.Generator().manual_seed(1)
    return [torch.rand(shape, generator=g) for _ in range(n)]


@pytest.fixture(scope="module")
def c2f_result():
    return tf.tensor_fidelity(_C2fLike(), _calib(), n_eval=2, name="c2f_like")


def test_chunk_halves_carry_input_scale(c2f_result):
    assert c2f_result["scale_rule_violations"] == []


def test_chunk_halves_tensor_fidelity(c2f_result):
    rows = {r["tensor"]: r for r in c2f_result["rows"]}
    # both chunk halves and everything downstream were compared
    assert {"getitem", "getitem_1"} <= set(rows)
    bad = {t: round(r["rel_l2"], 3) for t, r in rows.items() if not r["ok"]}
    assert not bad, f"int8 tensors further than rel-L2 {tf.REL_L2_BOUND} from fp32: {bad}"
    # a correctly scaled toy block is far inside the bound (the mis-scaled half read 8x small gives ~0.9)
    assert c2f_result["max_rel_l2"] < 0.1, c2f_result["worst"]


def _network_cases():
    p = os.environ.get("MB_TENSOR_FIDELITY_BANKS")
    if not p:
        return [pytest.param(None, None, marks=pytest.mark.skip(reason="MB_TENSOR_FIDELITY_BANKS not set"))]
    cfg = json.load(open(p))
    return [pytest.param(m, c, id=m, marks=[pytest.mark.xfail(reason=c["xfail"], strict=True)] if c.get("xfail") else [])
            for m, c in cfg.items()]


@pytest.mark.parametrize("model,case", _network_cases())
def test_network_tensor_fidelity(model, case, monkeypatch):
    if not os.path.exists(case["bank"]):
        pytest.skip(f"bank {case['bank']} absent")
    for k, v in case.get("env", {}).items():
        monkeypatch.setenv(k, str(v))
    try:
        net, dt = tf.model_and_dtypes(model)
    except (FileNotFoundError, RuntimeError) as e:  # missing checkpoint / weights
        pytest.skip(f"{model}: {e}")
    res = tf.tensor_fidelity(net, tf.load_bank(case["bank"]), n_eval=int(case.get("n_eval", 2)), name=model,
                             input_dtypes=dt)
    assert res["n_judged"] > 0
    assert res["scale_rule_violations"] == [], res["scale_rule_violations"]
    over = {r["tensor"]: round(r["rel_l2"], 3) for r in res["rows"] if not r["ok"]}
    assert not over, f"{model}: {len(over)} int8 tensors over rel-L2 {tf.REL_L2_BOUND} vs fp32: {over}"
