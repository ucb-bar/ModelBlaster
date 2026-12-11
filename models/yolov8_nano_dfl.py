"""YOLOv8n (yolov8_nano.py) with ultralytics' Detect output layout: the three raw per-scale maps flattened and
concatenated over the anchors, then split into the DFL box logits and the class logits, i.e. the tensors ultralytics'
head._inference decodes. Input: images [1, 3, H, W] RGB / 255 (letterboxed, MODELBLASTER_YOLOV8N_INPUT, e.g.
192x320). Outputs: boxes [1, 64, A], scores [1, nc, A] (A = anchors over the 3 scales; 1260 at 192x320). Matches
forest_dog's VENTUNO Q export (XPU-RT sims/forest_dog/board/export.py), so the host decode + NMS is unchanged."""
import torch
import torch.nn as nn

from . import yolov8_nano as Y


class DFL(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, images):
        o = self.m(images)
        x = torch.cat([t.flatten(2) for t in o], 2)
        return x[:, :64], x[:, 64:]


def get_model(seed: int = 0):
    return DFL(Y.get_model(seed)).eval()


def get_sample_input(seed: int = 1):
    return Y.get_sample_input(seed)


def get_calibration_samples(n: int = 16):
    return Y.get_calibration_samples(n)
