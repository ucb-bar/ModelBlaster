"""Moonshine Tiny WITHOUT its convolution stem (hw-suite fs-moonshine recipe C: the stem runs as its own fp32 unit,
models/moonshine_stem_w, on Saturn; this int8 graph takes the stem's output, quantised by the driver at this graph's
input scale).  Inputs: stem_out [1, 288, 1, T] (NCHW, time on W), h_0 .. h_{N-1}; outputs: N logits.  Everything
else (window, N, calibration, golden anchor = calibration sample 0) as models/moonshine_tiny."""
import torch
import torch.nn as nn
from modelblaster.models import moonshine_tiny as mt

me, md = mt.me, mt.md


class MoonshineTinyBodyMb(nn.Module):
    def __init__(self, n_steps: int):
        super().__init__()
        self.n_steps = n_steps
        self.enc = me.MoonshineEncoderMb()     # stem weights loaded but unused (not traced)
        self.dec = md.make_unrolled_pro(n_steps)

    def _fwd(self, x, hs):
        h = x.permute(0, 2, 3, 1).reshape(1, me.T, me.D)
        for layer in self.enc.layers:
            h = layer(h)
        return self.dec._body_pro(self.enc.layer_norm(h), hs)


def _make_class(n_steps: int):
    hs = [f"h{p}" for p in range(n_steps)]
    src = ("def _fwd(self, stem_out, " + ", ".join(hs) + "):\n"
           "    return self._fwd(stem_out, [" + ", ".join(hs) + "])\n")
    ns: dict = {}
    exec(src, ns)  # noqa: S102
    return type(f"MoonshineTinyBody{n_steps}Mb", (MoonshineTinyBodyMb,), {"forward": ns["_fwd"]})


_CACHE: dict = {}


def build(n_steps: int = mt.N_STEPS):
    if n_steps not in _CACHE:
        full, emb = mt.build(n_steps)
        m = _make_class(n_steps)(n_steps)
        m.load_state_dict(full.state_dict(), strict=True)
        _CACHE[n_steps] = (m.eval(), emb)
    return _CACHE[n_steps]


@torch.no_grad()
def to_body_inputs(full_inputs):
    """[audio, h...] -> [float stem output, h...]."""
    full, _ = mt.build(len(full_inputs) - 1)
    return [full.enc.stem(full_inputs[0])] + list(full_inputs[1:])


def get_model(seed: int = 0):
    return build()[0]


def get_calibration_samples(n: int):
    return [to_body_inputs(s) for s in mt.get_calibration_samples(n)]


def get_sample_input(seed: int = 1):
    return get_calibration_samples(1)[0]
