"""YOLOv8-l at 320x320 (hw-suite P3 rung yolov8l_320): models/yolov8_wd.py scale 'l', COCO-80 ultralytics weights.
Sets the input size BEFORE importing the backing modules (the nano wrapper reads MODELBLASTER_YOLOV8N_INPUT at call time),
as yolov8_nano_sh.py does for the nano rung."""
import os

os.environ["MODELBLASTER_YOLOV8N_INPUT"] = "320"

from . import yolov8_wd as _w  # noqa: E402


def get_model(seed: int = 0):
    return _w.build("l", seed)


def get_sample_input(seed: int = 1):
    return _w.get_sample_input(seed)


get_calibration_spec = _w.get_calibration_spec
get_calibration_samples = _w.get_calibration_samples

__all__ = ["get_model", "get_sample_input"]
