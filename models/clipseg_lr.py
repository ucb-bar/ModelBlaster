"""CLIPSeg (CIDAS/clipseg-rd64-refined) with a subset of the forest_dog p3 prompts at a reduced input size, as a
ModelBlaster --model: the light-perception rungs of the forest_dog ViPlanner loop (vq-light-percep). Same network and
per-prompt batch-1 decoder as clipseg_p3.py (UNROLL form); only the input size S (multiple of 16; HF interpolates the
224-trained position embeddings, here baked into a constant at build time) and the prompt list change.

  pixel_values [1, 3, S, S] (CLIP mean / std normalised) -> logits [1, K, S, S]

  MB_CLIP_SIZE     S (default 224)
  MB_CLIP_PROMPTS  p5 = a dirt path, forest floor, a tree, a person, the sky (p3, Kris's);
                   p4 = p5 without "a person"; p3s = p5 without "a person" and "the sky" (default p4)
  MB_CLIP_IMAGES   directory of RGB png/jpg frames (camera crops) for the sample / calibration inputs
"""
import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RID = "CIDAS/clipseg-rd64-refined"
P5 = ["a dirt path", "forest floor", "a tree", "a person", "the sky"]
SETS = {"p5": P5, "p4": [p for p in P5 if p != "a person"],
        "p3s": [p for p in P5 if p not in ("a person", "the sky")]}
S = int(os.environ.get("MB_CLIP_SIZE", 224))
PROMPTS = SETS[os.environ.get("MB_CLIP_PROMPTS", "p4")]
IMAGES = os.environ.get("MB_CLIP_IMAGES", "")
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
_M = {}


class ClipK(nn.Module):
    def __init__(self, m, cond):
        super().__init__()
        self.m = m
        g = S // 16
        emb = m.clip.vision_model.embeddings
        with torch.no_grad():
            # position embeddings interpolated to the g x g grid once (what HF does per call), a constant
            dummy = torch.zeros(1, 1 + g * g, emb.embed_dim)
            pe = emb.interpolate_pos_encoding(dummy, S, S)
        self.register_buffer("pe", pe)
        self.register_buffer("fmul", m.decoder.film_mul(cond))
        self.register_buffer("fadd", m.decoder.film_add(cond))
        self.g = g

    def forward(self, pixel_values):
        vm = self.m.clip.vision_model
        emb = vm.embeddings
        x = emb.patch_embedding(pixel_values.to(emb.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2)
        x = torch.cat([emb.class_embedding.expand(1, 1, -1), x], 1) + self.pe
        x = vm.pre_layrnorm(x)
        hs = [x]
        for layer in vm.encoder.layers:
            x = layer(x, None, None)[0]
            hs.append(x)
        dec = self.m.decoder
        acts = [hs[i + 1] for i in self.m.extract_layers][::-1]
        red = [r(a) for r, a in zip(dec.reduces, acts)]
        outs = []
        for k in range(self.fmul.shape[0]):
            o = None
            for i, layer in enumerate(dec.layers):
                o = red[i] if o is None else red[i] + o
                if i == dec.conditional_layer:
                    o = self.fmul[k] * o + self.fadd[k]
                o = layer(o, attention_mask=None, causal_attention_mask=None)[0]
            o = o[:, 1:, :].permute(0, 2, 1)
            outs.append(dec.transposed_convolution(o.reshape(1, o.shape[1], self.g, self.g)))
        return torch.cat(outs, 1)


def get_model():
    if "w" not in _M:
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        m = CLIPSegForImageSegmentation.from_pretrained(RID).eval()
        p = CLIPSegProcessor.from_pretrained(RID)
        t = p(text=PROMPTS, return_tensors="pt", padding=True)
        with torch.no_grad():
            cond = m.get_conditional_embeddings(batch_size=len(PROMPTS), input_ids=t["input_ids"],
                                                attention_mask=t["attention_mask"])
        _M["w"] = ClipK(m, cond).eval()
    return _M["w"]


def frames(n, offset=0):
    from PIL import Image
    if not IMAGES:
        raise RuntimeError("clipseg_lr: set MB_CLIP_IMAGES")
    fs = sorted(glob.glob(f"{IMAGES}/*.jpg") + glob.glob(f"{IMAGES}/*.png"))
    out = []
    for f in fs[offset:offset + n]:
        a = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0).permute(2, 0, 1)[None]
        x = F.interpolate(a, size=(S, S), mode="bicubic", align_corners=False).clamp(0, 1)
        out.append(((x - MEAN) / STD).contiguous())
    return out


def get_sample_input():
    return frames(1, offset=0)[0]


def get_calibration_samples(n):
    return frames(n, offset=0)
