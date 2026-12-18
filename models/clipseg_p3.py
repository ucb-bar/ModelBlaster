"""CLIPSeg (CIDAS/clipseg-rd64-refined) at 352x352 with the forest_dog prompt set p3 baked in, as a ModelBlaster
--model: the network of Kris's VENTUNO export (/scratch2/kris/vq_loop/export.py, `Clip`): one CLIP ViT-B/16 vision
pass, its three extract-layer activations repeated once per prompt, the FiLM decoder over the five prompts.

  pixel_values [1, 3, 352, 352] (CLIP mean / std normalised) -> logits [1, 5, 352, 352]

Prompts (forest_dog harness vip_perc.PROMPTS["p3"]): a dirt path, forest floor, a tree, a person, the sky. The text
tower runs once at build time (conditional embeddings [5, 512] become a constant). By default the decoder is written per
prompt at batch 1 (the same per-sample arithmetic as the batched export: the reduces run once on the image's
activations, FiLM rows per prompt; the htp kinds take batch-1 convolutions); MB_CLIPSEG_P3_UNROLL=0 keeps the batch-5 form.
MB_CLIPSEG_P3_INPUTS: a directory of <tag>/pixel_values.raw (fp32, the export's calibration inputs); the sample is
cal00, calibration takes cal00.. in order. The eval inputs are never read here.
"""
import os

import numpy as np
import torch
import torch.nn as nn

RID = "CIDAS/clipseg-rd64-refined"
PROMPTS = ["a dirt path", "forest floor", "a tree", "a person", "the sky"]
INPUTS = os.environ.get("MB_CLIPSEG_P3_INPUTS", "/scratch2/kris/vq_loop/models/clip/in")
UNROLL = os.environ.get("MB_CLIPSEG_P3_UNROLL", "1") == "1"   # 0: batch-5 decoder exactly as the export
_M = {}


class Clip5(nn.Module):
    def __init__(self, m, cond):
        super().__init__()
        self.m = m
        self.register_buffer("cond", cond)
        with torch.no_grad():
            self.register_buffer("fmul", m.decoder.film_mul(cond))
            self.register_buffer("fadd", m.decoder.film_add(cond))

    def forward(self, pixel_values):
        vo = self.m.clip.vision_model(pixel_values=pixel_values, output_hidden_states=True)
        K = self.cond.shape[0]
        if not UNROLL:
            acts = [vo.hidden_states[i + 1].repeat_interleave(K, 0) for i in self.m.extract_layers]
            return self.m.decoder(acts, self.cond).logits.view(1, K, 352, 352)
        # the decoder of CLIPSegDecoder.forward per prompt, batch 1 (same per-sample arithmetic): the reduces see the
        # one image's activations (identical rows for every prompt), FiLM uses prompt k's film_mul / film_add rows
        dec = self.m.decoder
        acts = [vo.hidden_states[i + 1] for i in self.m.extract_layers][::-1]
        red = [r(a) for r, a in zip(dec.reduces, acts)]
        outs = []
        for k in range(K):
            o = None
            for i, layer in enumerate(dec.layers):
                o = red[i] if o is None else red[i] + o
                if i == dec.conditional_layer:
                    o = self.fmul[k] * o + self.fadd[k]
                o = layer(o, attention_mask=None, causal_attention_mask=None)[0]
            o = o[:, 1:, :].permute(0, 2, 1)
            outs.append(dec.transposed_convolution(o.reshape(1, o.shape[1], 22, 22)))
        return torch.cat(outs, 1)


def _load():
    if "w" not in _M:
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        m = CLIPSegForImageSegmentation.from_pretrained(RID).eval()
        p = CLIPSegProcessor.from_pretrained(RID)
        t = p(text=PROMPTS, return_tensors="pt", padding=True)
        with torch.no_grad():
            cond = m.get_conditional_embeddings(batch_size=len(PROMPTS), input_ids=t["input_ids"],
                                                attention_mask=t["attention_mask"])
        _M["w"] = Clip5(m, cond).eval()
    return _M["w"]


def get_model():
    return _load()


def frame(tag):
    return torch.from_numpy(np.fromfile(f"{INPUTS}/{tag}/pixel_values.raw", np.float32).reshape(1, 3, 352, 352))


def get_sample_input():
    return frame("cal00")


def get_calibration_samples(n):
    return [frame(f"cal{i:02d}") for i in range(n)]
