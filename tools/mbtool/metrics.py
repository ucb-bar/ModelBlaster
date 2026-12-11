"""Accuracy metrics shared by the port report and the fuzz tests (float64, NaN / Inf aware)."""
from __future__ import annotations

import numpy as np


def compare(y, r) -> dict:
    y = np.asarray(y, np.float64).ravel()
    r = np.asarray(r, np.float64).ravel()
    if y.size != r.size:
        return {"ok": False, "error": f"size {y.size} vs {r.size}"}
    nonfinite = int((~np.isfinite(y)).sum())
    rnf = int((~np.isfinite(r)).sum())
    m = np.isfinite(y) & np.isfinite(r)
    d = y[m] - r[m]
    nr = float(np.linalg.norm(r[m]))
    rel = float(np.linalg.norm(d) / nr) if nr > 0 else float(np.linalg.norm(d))
    ny = float(np.linalg.norm(y[m]))
    cos = float(np.dot(y[m], r[m]) / (ny * nr)) if ny > 0 and nr > 0 else (1.0 if ny == nr else 0.0)
    return {"n": int(y.size), "rel_l2": rel, "cosine": cos, "max_abs": float(np.abs(d).max()) if d.size else 0.0,
            "ref_absmax": float(np.abs(r[m]).max()) if m.any() else 0.0, "nonfinite": nonfinite,
            "ref_nonfinite": rnf, "byte_equal": bool(np.array_equal(y, r, equal_nan=True))}
