"""Scale handling for pad_s8, torch-free so codegen, the golden simulator and
the tests can all share ONE definition.

An int8 ``pad`` node carries two scales, ``scale_in`` and ``scale_out``. The
export extractor records both, and they are NOT equal whenever calibration
saw a different range at the pad's output than at its input (ViNT: 8 of its
10 pads, e.g. pad_2 0.0722 -> 0.0859). A kernel that copies the int8 codes
therefore changes the real value every code stands for, by the ratio
``scale_in / scale_out``, on the whole feature map and not just the border.

The border needs no rescale: it is the int8 code of real zero, and zero is
zero at every scale (symmetric per-tensor quantisation, zero_point = 0).

The ratio is applied integer-only, the way the conv requantise tail does, so
the same arithmetic runs on a core with no FPU. It is ONE rounding of the
exact product, not the two-stage Q0.31 multiply-then-shift of the conv tail,
because a pad has no accumulator to protect and one rounding is the closest
int8 to the real value:

    out = clamp( round_half_away( x * mult / 2**shift ), -128, 127 )

``round_half_away`` is C's ``roundf`` convention (ties away from zero), the
rounding every float-tail int8 op in this tree already uses (add_s8, mul_s8,
cat*_c1_s8, ...). It is NOT numpy.round, which is ties-to-even.

``mult == 0`` is the in-band "scales equal, plain copy" marker (a real ratio
never decomposes to a zero multiplier).
"""

from __future__ import annotations

import numpy as np

#: Bounds on the total right shift. The int64 product x * mult needs
#: |x| * mult < 2**38 (mult < 2**31, |x| <= 128), so any shift in this range
#: is safe; the limits just keep the C ``1LL << (shift - 1)`` well defined.
_MIN_SHIFT = 1
_MAX_SHIFT = 62


def pad_requant_params(scale_in, scale_out) -> tuple[int, int]:
    """(mult, shift) for pad_s8, or (0, 0) when the pad is a pure copy.

    The scales are compared as the float32 values the generated C would see
    (codegen prints them with `_f32`), so two scales that differ only below
    float32 resolution are the same scale and the pad stays a copy.
    """
    if scale_in is None or scale_out is None:
        return 0, 0
    s_in = float(np.float32(scale_in))
    s_out = float(np.float32(scale_out))
    if s_in == s_out:
        return 0, 0
    if not (s_in > 0.0 and s_out > 0.0):
        raise ValueError(f"pad_s8 scales must be positive, got {scale_in!r} -> {scale_out!r}")
    mantissa, exp = np.frexp(s_in / s_out)          # ratio = mantissa * 2**exp
    mult = int(round(float(mantissa) * (1 << 31)))  # Q0.31, in [2**30, 2**31]
    if mult == (1 << 31):
        mult //= 2
        exp += 1
    shift = 31 - int(exp)                           # ratio = mult / 2**shift
    if not (_MIN_SHIFT <= shift <= _MAX_SHIFT):
        raise ValueError(
            f"pad_s8 scale ratio {s_in / s_out!r} is outside the integer "
            f"requantise range (shift {shift})")
    return mult, shift


def requant_codes(x: np.ndarray, mult: int, shift: int) -> np.ndarray:
    """The pad's per-element map, exactly as the C kernel computes it."""
    if mult == 0:
        return np.asarray(x).astype(np.int8)
    p = np.asarray(x).astype(np.int64) * np.int64(mult)
    half = np.int64(1) << np.int64(shift - 1)
    mag = (np.abs(p) + half) >> np.int64(shift)     # ties away from zero
    v = np.where(p < 0, -mag, mag)
    return np.clip(v, -128, 127).astype(np.int8)


def sim_pad_s8(in_arr: np.ndarray, sh: dict, q: dict) -> np.ndarray:
    """Golden for pad_s8: constant spatial pad of an NCHW int8 tensor,
    rescaled from scale_in to scale_out. Returns the flat int8 output."""
    N, C, IH, IW = (int(sh["N"]), int(sh["C"]), int(sh["IH"]), int(sh["IW"]))
    mult, shift = pad_requant_params(q.get("scale_in"), q.get("scale_out"))
    body = requant_codes(np.asarray(in_arr).reshape(N, C, IH, IW), mult, shift)
    out = np.pad(
        body,
        ((0, 0), (0, 0),
         (int(sh["pad_top"]), int(sh["pad_bottom"])),
         (int(sh["pad_left"]), int(sh["pad_right"]))),
        mode="constant",
        constant_values=int(q.get("pad_value", 0)),
    )
    return out.astype(np.int8).reshape(-1)
