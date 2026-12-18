"""Moonshine Tiny ASR, one ModelBlaster graph per command: encoder + cross-attention prologue + an N-step
unrolled greedy decoder (hw-suite H14f P4-fs, FireSim variant).

The port itself (encoder, decoder step, prologue, checkpoint mapping) is the iiswc-tutorial one
(fpga/pynq-z2/modelblaster/moonshine/moonshine_{enc,dec}.py, pinned UsefulSensors/moonshine-tiny 390624ed);
this file only composes it:

    audio [1, 1, 1, SR * MOONSHINE_WINDOW_S]  -> encoder -> enc [1, T, 288]
    enc -> 12 x linear (pk / pv, the cross-attention keys / values, once per utterance)
    h_0 .. h_{N-1} [1, 1, 288] (token embeddings, driver-filled) -> N decoder steps -> N logits [1, 1, 32768]

Greedy decoding is driver work between steps (argmax of step k's logits, embedding row -> h_{k+1}), as on the
PYNQ board.  A FireSim profiling run bakes h_k = the host int8 greedy decode's embeddings (teacher forcing on the
int8 model's own tokens), so step k's argmax on the target equals the host's token iff the logits agree.

Knobs (environment, read at import): MOONSHINE_WINDOW_S (default 2.0 here, not the port's 4.0),
MOONSHINE_DEC_STEPS (default 12), MOONSHINE_CAL_SET / MOONSHINE_CAL_NPY (the port's calibration source).
The golden anchor (get_sample_input) is calibration sample 0, so the IR is a function of the calibration set.
"""
import os
import pathlib
import sys

os.environ.setdefault("MOONSHINE_WINDOW_S", "2.0")
_ROOT = pathlib.Path(os.environ.get("IISWC_ROOT", "/nonexistent"))
sys.path.insert(0, str(_ROOT / "fpga" / "pynq-z2" / "modelblaster" / "moonshine"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import moonshine_dec as md  # noqa: E402
import moonshine_enc as me  # noqa: E402

N_STEPS = int(os.environ.get("MOONSHINE_DEC_STEPS", "12"))
START_ID, EOS_ID = 1, 2          # config.json decoder_start_token_id / eos_token_id @ 390624ed


class MoonshineTinyMb(nn.Module):
    def __init__(self, n_steps: int):
        super().__init__()
        self.n_steps = n_steps
        self.enc = me.MoonshineEncoderMb()
        self.dec = md.make_unrolled_pro(n_steps)

    def _fwd(self, audio, hs):
        return self.dec._body_pro(self.enc(audio), hs)


def _make_class(n_steps: int):
    hs = [f"h{p}" for p in range(n_steps)]
    src = ("def _fwd(self, audio, " + ", ".join(hs) + "):\n"
           "    return self._fwd(audio, [" + ", ".join(hs) + "])\n")
    ns: dict = {}
    exec(src, ns)  # noqa: S102 - built from n_steps, not from input
    return type(f"MoonshineTiny{n_steps}Mb", (MoonshineTinyMb,), {"forward": ns["_fwd"]})


_CACHE: dict = {}


def build(n_steps: int = N_STEPS):
    """(model, embed_tokens [32768, 288]) with the pinned checkpoint loaded."""
    if n_steps in _CACHE:
        return _CACHE[n_steps]
    sd = me._load_safetensors()
    m = _make_class(n_steps)(n_steps)
    missing, unexpected = m.enc.load_state_dict(me.encoder_state_dict(sd), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"encoder state dict mismatch: {missing} {unexpected}")
    md.load_step(m.dec, sd)
    md.load_prologue_into(m.dec.pk, m.dec.pv, sd)
    emb = sd["model.decoder.embed_tokens.weight"].float().clone()
    _CACHE[n_steps] = (m.eval(), emb)
    return _CACHE[n_steps]


@torch.no_grad()
def float_rollout(audio: torch.Tensor, n_steps: int = N_STEPS):
    """Greedy decode with the FLOAT composed model: (inputs [audio, h_0..h_{N-1}], tokens).
    Past EOS the h's are held at the EOS embedding (model_dec_build.float_rollout's rule)."""
    m, emb = build(n_steps)
    hs = [emb[START_ID].view(1, 1, me.D)] + [emb[EOS_ID].view(1, 1, me.D) for _ in range(n_steps - 1)]
    toks = []
    for k in range(n_steps):
        lg = m(audio, *hs)[k]
        t = int(lg.reshape(-1).argmax())
        toks.append(t)
        if t == EOS_ID:
            break
        if k + 1 < n_steps:
            hs[k + 1] = emb[t].view(1, 1, me.D)
    return [audio, *hs], toks


def get_model(seed: int = 0):
    return build()[0]


def get_calibration_samples(n: int):
    return [float_rollout(a)[0] for a in me.calibration_inputs(n)]


def get_sample_input(seed: int = 1):
    return get_calibration_samples(1)[0]
