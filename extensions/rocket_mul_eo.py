"""Rocket iterative-multiplier early-out linear_q: algorithm linear_q/rocket_mul_eo, pin_only.
Enable with MODELBLASTER_EXTENSIONS=<repo>/extensions/rocket_mul_eo.py and pin with --pin-algorithm linear_q=rocket_mul_eo.
The kernel is kernels/scalar/scalar_linear_q_rocket_mul_eo.c."""
from __future__ import annotations


def register(rk) -> None:
    """Called by ModelBlaster's reference_kernels with that module."""
    # linear_q tuned for Rocket's iterative multiplier (early-out on a small non-negative rs1).
    rk.add_algorithm("linear_q", rk.AlgorithmCandidate(
        name="rocket_mul_eo",
        target_affinity=("scalar",),
        pin_only=True,
        accuracy_class=rk.AccuracyClass.BIT_EXACT,
        description="linear_q with the biased weight as mulw's rs1, so Rocket's multiplier always exits early.",
        reference_impl="",
    ))
