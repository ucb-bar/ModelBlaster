"""Per-op lower-bound latency estimates from the peaks measured on the boards and recorded in the repo (read from
the files below at run time, so the estimate follows them). Estimates only: max(MACs / peak, bytes / bandwidth),
no launch, sync or fallback costs."""
from __future__ import annotations

import re

from . import env


def peaks() -> dict:
    p = {}
    try:
        t = (env.ROOT / "harness_hexagon/bench/roofline/workload.py").read_text()
        pk = re.search(r'PEAK = \{"fp16": ([\d.e+]+), "int8": ([\d.e+]+)', t)
        bw = re.search(r"^BW = ([\d.e+]+)", t, re.M)
        p["htp"] = {"fp16_macs": float(pk.group(1)), "int8_macs": float(pk.group(2)), "bw": float(bw.group(1)),
                    "source": "harness_hexagon/bench/roofline/workload.py (HMX MAC/s measured, DDR->VTCM B/s)"}
    except (OSError, AttributeError):
        pass
    try:
        t = (env.ROOT / "harness_k3ir/tools/neon16/roofline16.py").read_text()
        pk = re.search(r"else ([\d.]+)\s+# GMAC/s", t)
        bw = re.search(r"else ([\d.]+)\s+# GB/s", t)
        p["neon_a78"] = {"fp16_macs": float(pk.group(1)) * 1e9, "bw": float(bw.group(1)) * 1e9,
                         "source": "harness_k3ir/tools/neon16/roofline16.py (4 A78, fp16 FMLA, streaming read)"}
    except (OSError, AttributeError):
        pass
    try:
        t = (env.ROOT / "harness_adreno/README.md").read_text()
        m = re.search(r"of the (\d+) peak", t)
        p["adreno"] = {"fp16_macs": float(m.group(1)) * 1e9 / 2, "bw": None,
                       "source": "harness_adreno/README.md (A623 GEMM peak, GFLOP/s / 2; no bandwidth recorded)"}
    except (OSError, AttributeError):
        pass
    return p


def estimate_us(backend: str, kind: str, macs: float, byts: float, pk: dict) -> float | None:
    b = pk.get(backend)
    if not b:
        return None
    peak = b.get("int8_macs") if kind.endswith("_s8") and "int8_macs" in b else b.get("fp16_macs")
    t = macs / peak if peak and macs else 0.0
    if b.get("bw"):
        t = max(t, byts / b["bw"])
    return t * 1e6
