"""vq-ports / vq-stairs-port: a DiffuseLoco-method student denoiser with a wider observation (e.g. the perceptive stairs student, cond
[1, 8, 232] = 45 proprio + 187-ray scan), built as dlm_student.Denoiser (Do from the ONNX) with the weights of an ONNX
export whose initializer names are the Denoiser's state-dict keys (/scratch2/dima/loco_stairs_teacher/export).
  MB_DLMO_ONNX  the .onnx (default: the DAgger stairs student dg5 ft3, ec0a2ecb); sample inputs are synthetic (x ~ N(0, I),
                temb of t = 1, cond ~ N(0, I) normalised obs). The f16 build only uses one sample (no calibration)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlm_student as DS  # noqa: E402

ONNX = os.environ.get("MB_DLMO_ONNX", "/scratch2/dima/loco_stairs_teacher/export/dlm_stairs_dg5_ft3_ddpm2.onnx")
_M = {}


def get_model():
    if "m" not in _M:
        import onnx
        from onnx import numpy_helper
        W = {t.name: torch.from_numpy(numpy_helper.to_array(t).copy()) for t in onnx.load(ONNX).graph.initializer}
        do = W["cond_obs_emb.weight"].shape[1] + 3
        d = DS.Denoiser(Do=do)
        missing, unexpected = d.load_state_dict({k: v for k, v in W.items() if k in d.state_dict()}, strict=False)
        assert not missing, missing
        _M["m"], _M["do"] = d.eval(), do
    return _M["m"]


def sample(i):
    get_model()
    g = torch.Generator().manual_seed(500 + i)
    return [torch.randn(1, 16, 12, generator=g), DS.temb(1), torch.randn(1, 8, _M["do"], generator=g)]


def get_sample_input():
    return sample(0)


def get_calibration_samples(n):
    return [sample(i) for i in range(n)]
