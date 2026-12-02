"""Depth-Anything-V2-Metric-Outdoor-Small (HF transformers) at 252x448, the forest_dog harness size (Kris's VENTUNO
export, /scratch2/kris/vq_loop/export.py `Dep`): img [1, 3, 252, 448] (ImageNet mean / std normalised) -> predicted
metric depth [1, 252, 448]. Same network as da2_small at another input size.
MB_DA2_FD_INPUTS: a directory of <tag>/img.raw (fp32, the export's calibration inputs); the sample is cal00."""
import os

import numpy as np
import torch

from . import da2_small as D

INPUTS = os.environ.get("MB_DA2_FD_INPUTS", "/scratch2/kris/vq_loop/models/da2/in")


def get_model():
    if "m" not in D._M:
        from transformers import AutoModelForDepthEstimation
        D._M["m"] = D.Wrap(AutoModelForDepthEstimation.from_pretrained(D.REPO).eval()).eval()
    return D._M["m"]


def frame(tag):
    return torch.from_numpy(np.fromfile(f"{INPUTS}/{tag}/img.raw", np.float32).reshape(1, 3, 252, 448))


def get_sample_input():
    return frame("cal00")


def get_calibration_samples(n):
    return [frame(f"cal{i:02d}") for i in range(n)]
