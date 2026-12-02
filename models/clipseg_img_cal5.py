"""clipseg_img (one prompt per run, cond [1, 512] an input) calibrated for a K-prompt use: the calibration samples cycle
through the K prompt embeddings, so the int8 grids of the FiLM-conditioned decoder cover every prompt it will be run
with, not only clipseg_img's default prompt. The graph is clipseg_img's.
  MB_CLIPSEG_PROMPTS  '|'-separated prompts (default forest_dog's set p3: a dirt path|forest floor|a tree|a person|
                      the sky)
  MB_CLIPSEG_IMAGES   frames for calibration / samples"""
import os

import torch

from . import clipseg_img as C

PROMPTS = os.environ.get("MB_CLIPSEG_PROMPTS", "a dirt path|forest floor|a tree|a person|the sky").split("|")
_M = {}


def _cond():
    """[K, 512] CLIP text embeddings of the prompts (as clipseg_img computes its one prompt)."""
    if "cond" not in _M:
        d = C._load()
        t = d["p"](text=PROMPTS, padding=True, return_tensors="pt")
        with torch.no_grad():
            _M["cond"] = d["m"].clip.get_text_features(**t)
    return _M["cond"]


def get_model():
    return C.get_model()


def get_sample_input():
    return C.get_sample_input()


def get_calibration_samples(n):
    cond = _cond()
    return [[f, cond[i % cond.shape[0]:i % cond.shape[0] + 1]] for i, f in enumerate(C.frames(n, offset=0))]


def get_int8_mixed_policy():
    return C.get_int8_mixed_policy()
