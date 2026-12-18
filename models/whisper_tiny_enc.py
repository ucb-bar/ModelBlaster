"""Whisper tiny.en's audio encoder (openai/whisper-tiny.en, MIT) as one FX-traceable graph, for extract_graph --quant
fp32 and the fp16 NPU build (f16_ir.py), with a shortened audio context like whisper.cpp's `audio_ctx`.

  mel [1, 80, 2 T] (log-mel, 10 ms hop) -> conv1d 80->384 k3 + GELU -> conv1d 384->384 k3 s2 + GELU -> + positional
  embedding [T] -> 4 pre-LN transformer layers (6 heads, width 384, MLP 1536, exact GELU) -> LayerNorm -> [1, T, 384]

T = MB_WENC_T encoder frames (20 ms each; default 150 = a 3 s window, the full model uses 1500 = 30 s). The re-statement
uses plain ops (conv1d, linear, layer_norm, bmm, softmax, gelu); `check()` measures it against the transformers module.
The log-mel front end and the decoder stay on the CPU (whisper.cpp).
Build (the fp16 NPU recipe): extract_graph --model whisper_tiny_enc --quant fp32, harness_k3ir/f16_ir.py fused, f16,
pack_ir.py; run with `htp run` (HTP_F16HMX=1 HTP_SDPA_HMX=1 HTP_BMM_HMX=1); harness_hexagon/tools/wenc_io.py makes inputs /
references and compares. MB_WENC_CONV=lin states each convolution tap as a linear on a shifted slice (no conv kernel:
hmx16_conv falls back to the CPU for the stem at T >= 750, i.e. input widths >= 1500).
Environment: MB_WENC_T, MB_WENC_CONV, MB_WENC_CLIPS (a directory of 16 kHz WAV clips for sample / calibration inputs; synthetic
speech, runtime/speech/scripts/make_clips.py in XPU-RT), HF_HOME (cache holding openai/whisper-tiny.en).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T_ENC = int(os.environ.get("MB_WENC_T", "150"))
CONV = os.environ.get("MB_WENC_CONV", "conv")      # conv: nn.Conv1d; lin: the two convolutions as shifted-slice concat + linear
CLIPS = os.environ.get("MB_WENC_CLIPS", "")
HF_ID = "openai/whisper-tiny.en"


def _mha(q, k, v, heads):
    S, E = q.shape
    d = E // heads
    qh = q.reshape(S, heads, d).permute(1, 0, 2)
    kh = k.reshape(S, heads, d).permute(1, 2, 0)
    vh = v.reshape(S, heads, d).permute(1, 0, 2)
    p = F.softmax(torch.bmm(qh, kh), dim=-1)
    return torch.bmm(p, vh).permute(1, 0, 2).reshape(S, E)


class Layer(nn.Module):
    def __init__(self, E=384, heads=6, F_=1536):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = nn.Linear(E, E), nn.Linear(E, E, bias=False), nn.Linear(E, E), nn.Linear(E, E)
        self.fc1, self.fc2 = nn.Linear(E, F_), nn.Linear(F_, E)
        self.ln1, self.ln2 = nn.LayerNorm(E), nn.LayerNorm(E)

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.o(_mha(self.q(h), self.k(h), self.v(h), self.heads))       # q carries the 1/sqrt(d) scale
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class Encoder(nn.Module):
    def __init__(self, T=T_ENC, E=384, layers=4, conv=CONV):
        super().__init__()
        self.T, self.conv = T, conv
        self.conv1 = nn.Conv1d(80, E, 3, padding=1)
        self.conv2 = nn.Conv1d(E, E, 3, stride=2, padding=1)
        # conv == "lin": tap k of each convolution as its own linear (bias on tap 0), summed
        self.lin1 = nn.ModuleList([nn.Linear(80, E, bias=(k == 0)) for k in range(3)])
        self.lin2 = nn.ModuleList([nn.Linear(E, E, bias=(k == 0)) for k in range(3)])
        self.layers = nn.ModuleList(Layer(E) for _ in range(layers))
        self.ln_post = nn.LayerNorm(E)
        self.register_buffer("pos", torch.zeros(T, E))
        self.register_buffer("z80", torch.zeros(1, 80))
        self.register_buffer("z384", torch.zeros(1, E))

    def stem_lin(self, mel):
        """the two convolutions without a conv kernel: time-major rows, one linear per tap on a shifted slice, summed"""
        T2 = 2 * self.T
        xp = torch.cat([self.z80, mel[0].permute(1, 0), self.z80], dim=0)                    # [2T + 2, 80]
        h = F.gelu(self.lin1[0](xp[0:T2]) + self.lin1[1](xp[1:T2 + 1]) + self.lin1[2](xp[2:T2 + 2]))     # [2T, 384]
        hp = torch.cat([self.z384, h, self.z384], dim=0)                                     # [2T + 2, 384]
        return F.gelu(self.lin2[0](hp[0:T2:2]) + self.lin2[1](hp[1:T2 + 1:2]) + self.lin2[2](hp[2:T2 + 2:2]))   # [T, 384]

    def forward(self, mel):
        if self.conv == "lin":
            h = self.stem_lin(mel) + self.pos
        else:
            x = F.gelu(self.conv2(F.gelu(self.conv1(mel))))
            h = x[0].permute(1, 0) + self.pos
        for layer in self.layers:
            h = layer(h)
        return self.ln_post(h)[None]


_CACHE = {}


def _hf():
    if "hf" not in _CACHE:
        from transformers import WhisperModel, WhisperFeatureExtractor  # noqa: PLC0415
        _CACHE["hf"] = WhisperModel.from_pretrained(HF_ID).encoder.eval()
        _CACHE["fe"] = WhisperFeatureExtractor.from_pretrained(HF_ID)
    return _CACHE["hf"], _CACHE["fe"]


def build(T: int = T_ENC) -> Encoder:
    e, _ = _hf()
    d = Encoder(T)
    d.conv1.load_state_dict(e.conv1.state_dict())
    d.conv2.load_state_dict(e.conv2.state_dict())
    for lins, cv in ((d.lin1, e.conv1), (d.lin2, e.conv2)):         # tap k: W[:, :, k]
        for k in range(3):
            lins[k].weight.data.copy_(cv.weight.detach()[:, :, k])
        lins[0].bias.data.copy_(cv.bias.detach())
    for L, S in zip(d.layers, e.layers):
        a = S.self_attn
        sc = a.scaling
        L.q.weight.data.copy_(a.q_proj.weight * sc)
        L.q.bias.data.copy_(a.q_proj.bias * sc)
        L.k.weight.data.copy_(a.k_proj.weight)
        L.v.load_state_dict(a.v_proj.state_dict())
        L.o.load_state_dict(a.out_proj.state_dict())
        L.fc1.load_state_dict(S.fc1.state_dict())
        L.fc2.load_state_dict(S.fc2.state_dict())
        L.ln1.load_state_dict(S.self_attn_layer_norm.state_dict())
        L.ln2.load_state_dict(S.final_layer_norm.state_dict())
    d.ln_post.load_state_dict(e.layer_norm.state_dict())
    d.pos.copy_(e.embed_positions.weight[:T])
    return d.eval()


def mel_inputs(n: int, offset: int = 0, T: int = T_ENC) -> list[torch.Tensor]:
    """log-mel [1, 80, 2 T] of n clips (whisper's feature extractor: 30 s padding, then the first 2 T frames)."""
    import wave  # noqa: PLC0415
    _, fe = _hf()
    files = sorted(glob.glob(os.path.join(CLIPS, "cmd_*.wav")))
    if not files:
        raise RuntimeError("whisper_tiny_enc: set MB_WENC_CLIPS to a directory of cmd_*.wav clips")
    out = []
    for k in range(n):
        with wave.open(files[(offset + 7 * k) % len(files)]) as w:
            sr = w.getframerate()
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        f = fe(a, sampling_rate=sr, return_tensors="pt").input_features[:, :, :2 * T]
        out.append(f.contiguous())
    return out


def get_model():
    if "d" not in _CACHE:
        _CACHE["d"] = build()
    return _CACHE["d"]


def get_sample_input():
    return mel_inputs(1, offset=3)[0]


def get_calibration_samples(n: int) -> list:
    return mel_inputs(n, offset=11)


def check() -> dict:
    """the re-statement at T = 1500 vs the transformers encoder on 30 s inputs, and at T_ENC vs the transformers encoder
    run on the same shortened input with its positional table sliced (what whisper.cpp's audio_ctx does)."""
    e, _ = _hf()
    full = build(1500)
    mels = mel_inputs(3, offset=1, T=1500)
    worst, worst_s = 0.0, 0.0
    with torch.no_grad():
        for m in mels:
            worst = max(worst, float((full(m) - e(m).last_hidden_state).abs().max()))
            ms = m[:, :, :2 * T_ENC]
            x = F.gelu(e.conv2(F.gelu(e.conv1(ms)))).permute(0, 2, 1) + e.embed_positions.weight[:T_ENC]
            for L in e.layers:
                o = L(x, attention_mask=None, layer_head_mask=None)
                x = o[0] if isinstance(o, tuple) else o
            ref = e.layer_norm(x)
            worst_s = max(worst_s, float((get_model()(ms) - ref).abs().max()))
    return {"max_abs_full_T1500": worst, f"max_abs_short_T{T_ENC}": worst_s, "conv": CONV}


if __name__ == "__main__":
    print(check())
