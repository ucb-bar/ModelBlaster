"""Moonshine Tiny's DECODER half as its own graph: cross-attention prologue + N-step unrolled greedy decoder
(hw-suite H14f P4-fs, FireSim variant; fs-moonshine recipe split [D] 2026-12-04).

    enc [1, T, 288] (the encoder graph's int8 output, same scale: extract with range_overrides["enc"])
    h_0 .. h_{N-1} [1, 1, 288] (token embeddings, driver-filled)  ->  N logits [1, 1, 32768]

The encoder runs as its own graph (models/moonshine_enc: the iiswc-tutorial q16 plans R / R3 / F3PR via
extract_q16, or stock per-tensor int8), once per command; this graph runs once per command too (teacher-forced
on the driver's tokens), or once per greedy step on a board that feeds tokens back.  Same port, checkpoint and
knobs as models/moonshine_tiny (MOONSHINE_WINDOW_S, MOONSHINE_DEC_STEPS, MOONSHINE_CAL_*).
Calibration: the FLOAT encoder's output on the calibration audio and the float greedy rollout's embeddings.
"""
import torch
import torch.nn as nn

from modelblaster.models import moonshine_tiny as mt

me, md = mt.me, mt.md


class MoonshineTinyDecMb(nn.Module):
    def __init__(self, n_steps: int):
        super().__init__()
        self.n_steps = n_steps
        self.dec = md.make_unrolled_pro(n_steps)

    def _fwd(self, enc, hs):
        return self.dec._body_pro(enc, hs)


def _make_class(n_steps: int):
    hs = [f"h{p}" for p in range(n_steps)]
    src = ("def _fwd(self, enc, " + ", ".join(hs) + "):\n"
           "    return self._fwd(enc, [" + ", ".join(hs) + "])\n")
    ns: dict = {}
    exec(src, ns)  # noqa: S102 - built from n_steps, not from input
    return type(f"MoonshineTinyDec{n_steps}Mb", (MoonshineTinyDecMb,), {"forward": ns["_fwd"]})


_CACHE: dict = {}


def build(n_steps: int = mt.N_STEPS):
    if n_steps not in _CACHE:
        full, emb = mt.build(n_steps)
        m = _make_class(n_steps)(n_steps)
        m.dec.load_state_dict(full.dec.state_dict(), strict=True)
        _CACHE[n_steps] = (m.eval(), emb)
    return _CACHE[n_steps]


@torch.no_grad()
def to_dec_inputs(full_inputs):
    """[audio, h...] -> [float encoder output, h...]."""
    full, _ = mt.build(len(full_inputs) - 1)
    return [full.enc(full_inputs[0])] + list(full_inputs[1:])


def get_model(seed: int = 0):
    return build()[0]


def get_calibration_samples(n: int):
    return [to_dec_inputs(s) for s in mt.get_calibration_samples(n)]


def get_sample_input(seed: int = 1):
    return get_calibration_samples(1)[0]
