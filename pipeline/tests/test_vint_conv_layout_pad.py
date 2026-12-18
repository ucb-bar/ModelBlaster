"""Two silent wrong-answer bugs found in ViNT's extracted int8 graph.

Both were invisible to every existing check: the generated C compiled, ran
and produced a plausible int8 tensor. A per-op comparison against FP32 on the
host (rel-L2 0.005 -> 0.907 at dispatch 3; pad error steps of -8..-28 dB) is
what found them. These tests pin them with SMALL synthetic graphs, generated
through the real skeleton + kernel generators, compiled with the host cc, and
compared bit-for-bit against an integer numpy oracle.

1. Weight layout. `conv2d_s8_pc` on a gemmini backend has its weights packed
   OIHW -> flat HWIO at codegen (gemmini_im2col_full_C declares that layout),
   but weight emission runs BEFORE kernel selection. When the build then
   falls back to the scalar reference kernel, the reference indexed OIHW and
   read the HWIO blob. It must follow the pack macro the backend compiles
   kernels with, the way conv2d_s8's reference already does.

2. pad_s8 ignored scales. The graph gives output scale != input scale (8 of
   ViNT's 10 pads) and the kernel copied int8 codes, re-scaling the whole
   feature map by scale_in/scale_out. It must requantise, integer-only, ties
   away from zero, and stay a copy when the scales are equal.

The oracle is deliberately NOT the code under test: the conv oracle is a
straight numpy transcription of the documented Q0.31 per-channel arithmetic
on OIHW weights, and the pad oracle is exhaustive float64 round-half-away.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from pipeline import backends as B  # noqa: E402
from pipeline import generate_kernels, generate_skeleton  # noqa: E402
from pipeline.pad_requant import (  # noqa: E402
    pad_requant_params, requant_codes, sim_pad_s8)

# ViNT's real pad scales (graph.json), (scale_in, scale_out). Ratios both
# above and below 1/2 and a few percent either side of 1.
_VINT_PAD_SCALES = [
    (0.07222919013556534, 0.08586319600503275),   # pad_2
    (0.03993255134642593, 0.05064337272343673),   # pad_4
    (0.03823667060671829, 0.04290571738415816),   # pad_6
    (0.034694915681373416, 0.044493243450254905),  # pad_12
    (0.01943281128650575, 0.05649926718764418),   # pad_19  (ratio 0.34)
    (0.011920932709701418, 0.035576384837233174),  # pad_21
    (0.0077354504367497965, 0.029568974427350864),  # pad_23
    (0.004281751752838375, 0.017962834966464305),  # pad_29
]


def _rha(x):
    """Round half away from zero, float64 (C roundf's tie rule)."""
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))


# --------------------------------------------------------------------------
# pad arithmetic, independent of C
# --------------------------------------------------------------------------

class PadRequantArithmetic(unittest.TestCase):

    def test_matches_exhaustive_float64_for_every_code_and_vint_ratio(self):
        codes = np.arange(-128, 128, dtype=np.int64)
        for s_in, s_out in _VINT_PAD_SCALES:
            mult, shift = pad_requant_params(s_in, s_out)
            self.assertNotEqual(mult, 0)
            want = np.clip(_rha(codes * (s_in / s_out)), -128, 127).astype(np.int8)
            got = requant_codes(codes, mult, shift)
            np.testing.assert_array_equal(got, want, err_msg=f"{s_in} -> {s_out}")

    def test_ties_round_away_from_zero_not_to_even(self):
        # ratio exactly 1/2: odd codes sit exactly on a tie.
        mult, shift = pad_requant_params(0.1, 0.2)
        got = requant_codes(np.array([-3, -1, 1, 3, 5], dtype=np.int64), mult, shift)
        self.assertEqual(got.tolist(), [-2, -1, 1, 2, 3])   # np.round would give -2, -0, 0, 2, 2

    def test_equal_scales_are_a_plain_copy(self):
        self.assertEqual(pad_requant_params(0.0207874, 0.0207874), (0, 0))
        # equal as the float32 the generated C sees
        self.assertEqual(pad_requant_params(0.1, float(np.float32(0.1))), (0, 0))

    def test_saturates_instead_of_wrapping(self):
        mult, shift = pad_requant_params(0.2, 0.1)          # ratio 2
        got = requant_codes(np.array([-128, -65, 64, 127], dtype=np.int64), mult, shift)
        self.assertEqual(got.tolist(), [-128, -128, 127, 127])


# --------------------------------------------------------------------------
# generated C, compiled on the host
# --------------------------------------------------------------------------

_BACKENDS = ["scalar", "gemmini_q31"]


def _kernel_defines(backend: str) -> list[str]:
    """The pack macros the real build compiles kernels.c with."""
    return [f for f in B.BACKENDS[backend].resolved_kernel_cflags(str(_ROOT))
            if f.startswith("-DMODELBLASTER_")]


def _tensor(shape, scale):
    return {"shape": list(shape), "dtype": "i8",
            "quant": {"scale": float(scale), "zero_point": 0}}


def _op_pad(name, src, dst, N, C, IH, IW, pads, s_in, s_out, did):
    l, r, t, b = pads
    return {"name": name, "op": "pad_s8", "precision": "int8",
            "inputs": [src], "outputs": [dst],
            "shape": {"N": N, "C": C, "IH": IH, "IW": IW, "pad_left": l,
                      "pad_right": r, "pad_top": t, "pad_bottom": b},
            "quant": {"scale_in": s_in, "scale_out": s_out, "pad_value": 0},
            "dispatch_id": did, "hardware_target": "any",
            "depends_on": [did - 1] if did else []}


def _op_conv(name, src, dst, N, IC, IH, IW, OC, KH, KW, SH, SW, did):
    return {"name": name, "op": "conv2d_s8_pc", "inputs": [src],
            "outputs": [dst], "weight": f"{name}.weights",
            "bias": f"{name}.bias",
            "shape": {"N": N, "IC": IC, "IH": IH, "IW": IW, "OC": OC,
                      "KH": KH, "KW": KW, "SH": SH, "SW": SW, "PH": 0,
                      "PW": 0, "DH": 1, "DW": 1, "groups": 1},
            "quant": {"input_offset": 0, "filter_offset": 0,
                      "output_offset": 0, "activation_min": -128,
                      "activation_max": 127,
                      "output_multiplier_per_oc_key": f"{name}.output_multiplier_per_oc",
                      "output_shift_per_oc_key": f"{name}.output_shift_per_oc"},
            "dispatch_id": did, "hardware_target": "any",
            "depends_on": [did - 1] if did else []}


def _conv_oracle(x, w_oihw, bias, mult, shift, SH, SW):
    """Documented conv2d_s8_pc arithmetic on OIHW weights, in int64."""
    N, IC, IH, IW = x.shape
    OC, _, KH, KW = w_oihw.shape
    OH, OW = (IH - KH) // SH + 1, (IW - KW) // SW + 1
    out = np.zeros((N, OC, OH, OW), dtype=np.int8)
    for n in range(N):
        for oc in range(OC):
            for oh in range(OH):
                for ow in range(OW):
                    win = x[n, :, oh * SH:oh * SH + KH, ow * SW:ow * SW + KW]
                    acc = int(bias[oc]) + int((win.astype(np.int64)
                                               * w_oihw[oc].astype(np.int64)).sum())
                    prod = (acc * int(mult[oc]) + (1 << 30)) >> 31
                    v = (prod + (1 << (int(shift[oc]) - 1))) >> int(shift[oc])
                    out[n, oc, oh, ow] = max(-128, min(127, v))
    return out


class _Built:
    """Generate (skeleton + reference kernels), compile, run, for one graph."""

    def __init__(self, td: Path, graph, weights, x, out_len, backend):
        self.td = td
        (td / "graph.json").write_text(json.dumps(graph))
        np.savez(td / "weights.npz", **weights)
        np.savez(td / "io.npz", input=x, output=np.zeros(out_len, dtype=np.int8))
        gen = td / "gen"
        self._run_main(generate_skeleton.main,
                       ["--ir", td / "graph.json", "--weights", td / "weights.npz",
                        "--io", td / "io.npz", "--out-dir", gen,
                        "--backend", backend, "--platform", "host"])
        self._run_main(generate_kernels.main,
                       ["--ir", td / "graph.json", "--out-dir", gen,
                        "--backend", "reference", "--target", backend,
                        "--quant", "int8", "--io", td / "io.npz",
                        "--repo-root", _ROOT, "--build-dir", td / "vb",
                        "--harness-dir", _ROOT / "harness",
                        "--algorithms", "default"])
        self.picks = json.loads((gen / "kernel_picks.json").read_text())["picks"]
        stub = td / "stub"
        stub.mkdir()
        (stub / "gemmini.h").write_text("")
        (td / "main.c").write_text(
            '#include <stdio.h>\n#include <stdint.h>\n#include "model.h"\n'
            "int main(int c, char **v) {\n"
            f"  static int8_t in[{x.size}]; static int8_t out[{out_len}];\n"
            '  FILE *f = fopen(v[1], "rb"); if (fread(in, 1, sizeof in, f) != sizeof in) return 2; fclose(f);\n'
            "  run_model_probe(in, out, 0);\n"
            '  f = fopen(v[2], "wb"); fwrite(out, 1, sizeof out, f); fclose(f); return 0; }\n')
        defs = _kernel_defines(backend)
        srcs = [str(gen / n) for n in ("model.c", "kernels.c", "weights.c", "buffers.c")]
        subprocess.run(["cc", "-O1", "-w", f"-I{stub}", f"-I{gen}", *defs,
                        "-o", str(td / "probe"), str(td / "main.c"), *srcs, "-lm"],
                       check=True, capture_output=True, text=True)
        x.astype(np.int8).tofile(td / "in.bin")
        subprocess.run([str(td / "probe"), str(td / "in.bin"), str(td / "out.bin")],
                       check=True)
        self.out = np.fromfile(td / "out.bin", dtype=np.int8)

    @staticmethod
    def _run_main(fn, args):
        argv = sys.argv
        sys.argv = ["x", *[str(a) for a in args]]
        try:
            fn()
        finally:
            sys.argv = argv


def _graph(tensors, ops, out):
    return {"name": "probe", "version": 1, "quant": "int8",
            "input": {"tensor": "x", "tensors": ["x"]},
            "output": {"tensors": [out], "tensor": out},
            "tensors": tensors, "ops": ops,
            "dispatches": list(range(len(ops)))}


class GeneratedCMatchesGolden(unittest.TestCase):

    # Deliberately lopsided: OC != IC and KH != KW, strided, so every wrong
    # permutation of the weights reads different elements.
    N, IC, IH, IW, OC, KH, KW, SH, SW = 1, 3, 7, 9, 5, 3, 2, 2, 1

    def _conv_weights(self, rng, name="c0"):
        w = rng.integers(-128, 128, size=(self.OC, self.IC, self.KH, self.KW), dtype=np.int8)
        w[0, 0, 0, 0] = -128
        w[-1, -1, -1, -1] = 127
        bias = rng.integers(-3000, 3000, size=(self.OC,), dtype=np.int32)
        mult = rng.integers(1 << 30, (1 << 31) - 1, size=(self.OC,), dtype=np.int32)
        shift = rng.integers(10, 14, size=(self.OC,), dtype=np.int32)
        return w, bias, mult, shift, {
            f"{name}.weights": w, f"{name}.bias": bias,
            f"{name}.output_multiplier_per_oc": mult,
            f"{name}.output_shift_per_oc": shift}

    def _check(self, backend, graph, weights, x, want):
        with tempfile.TemporaryDirectory() as td:
            built = _Built(Path(td), graph, weights, x, want.size, backend)
            self.assertEqual(built.picks["conv2d_s8_pc"]["source"]
                             if "conv2d_s8_pc" in built.picks else "reference",
                             "reference", "the test is about the REFERENCE kernel")
            np.testing.assert_array_equal(built.out, want.reshape(-1))

    def test_conv_reference_reads_the_blob_the_backend_packed(self):
        rng = np.random.default_rng(1)
        w, bias, mult, shift, weights = self._conv_weights(rng, "c0")
        x = rng.integers(-128, 128, size=(self.N, self.IC, self.IH, self.IW), dtype=np.int8)
        want = _conv_oracle(x, w, bias, mult, shift, self.SH, self.SW)
        OH = (self.IH - self.KH) // self.SH + 1
        OW = (self.IW - self.KW) // self.SW + 1
        g = _graph({"x": _tensor(x.shape, 0.02),
                    "y": _tensor((self.N, self.OC, OH, OW), 0.05)},
                   [_op_conv("c0", "x", "y", self.N, self.IC, self.IH, self.IW,
                             self.OC, self.KH, self.KW, self.SH, self.SW, 0)], "y")
        for backend in _BACKENDS:
            with self.subTest(backend=backend):
                self._check(backend, g, weights, x, want)

    def test_pad_requantises_when_scales_differ_and_copies_when_equal(self):
        rng = np.random.default_rng(2)
        C, IH, IW = 4, 5, 6
        x = rng.integers(-128, 128, size=(1, C, IH, IW), dtype=np.int8)
        x[0, 0, 0, :3] = [-128, 127, 0]
        for (s_in, s_out, pads) in [
                (0.07222919013556534, 0.08586319600503275, (0, 1, 0, 1)),
                (0.01943281128650575, 0.05649926718764418, (1, 2, 1, 2)),   # ratio < 1/2
                (0.09, 0.03, (1, 0, 2, 1)),                                  # ratio 3: saturates
                (0.0207874, 0.0207874, (0, 1, 0, 1))]:                      # equal: copy
            sh = {"N": 1, "C": C, "IH": IH, "IW": IW, "pad_left": pads[0],
                  "pad_right": pads[1], "pad_top": pads[2], "pad_bottom": pads[3]}
            want = sim_pad_s8(x, sh, {"scale_in": s_in, "scale_out": s_out, "pad_value": 0})
            OH, OW = IH + pads[2] + pads[3], IW + pads[0] + pads[1]
            if s_in == s_out:
                np.testing.assert_array_equal(
                    want.reshape(1, C, OH, OW)[:, :, pads[2]:pads[2] + IH, pads[0]:pads[0] + IW], x)
            g = _graph({"x": _tensor(x.shape, s_in), "y": _tensor((1, C, OH, OW), s_out)},
                       [_op_pad("p0", "x", "y", 1, C, IH, IW, pads, s_in, s_out, 0)], "y")
            for backend in _BACKENDS:
                with self.subTest(backend=backend, scales=(s_in, s_out), pads=pads):
                    self._check(backend, g, {}, x, want)

    def test_pad_then_conv_chain(self):
        """The ViNT stem shape of the problem: pad (rescale) feeding a conv."""
        rng = np.random.default_rng(3)
        w, bias, mult, shift, weights = self._conv_weights(rng, "c0")
        IH, IW = self.IH - 1, self.IW - 1
        x = rng.integers(-128, 128, size=(1, self.IC, IH, IW), dtype=np.int8)
        s_in, s_out, pads = 0.07222919013556534, 0.08586319600503275, (0, 1, 0, 1)
        sh = {"N": 1, "C": self.IC, "IH": IH, "IW": IW, "pad_left": 0,
              "pad_right": 1, "pad_top": 0, "pad_bottom": 1}
        padded = sim_pad_s8(x, sh, {"scale_in": s_in, "scale_out": s_out,
                                    "pad_value": 0}).reshape(1, self.IC, self.IH, self.IW)
        want = _conv_oracle(padded, w, bias, mult, shift, self.SH, self.SW)
        OH = (self.IH - self.KH) // self.SH + 1
        OW = (self.IW - self.KW) // self.SW + 1
        g = _graph({"x": _tensor(x.shape, s_in),
                    "p": _tensor((1, self.IC, self.IH, self.IW), s_out),
                    "y": _tensor((1, self.OC, OH, OW), 0.05)},
                   [_op_pad("p0", "x", "p", 1, self.IC, IH, IW, pads, s_in, s_out, 0),
                    _op_conv("c0", "p", "y", 1, self.IC, self.IH, self.IW, self.OC,
                             self.KH, self.KW, self.SH, self.SW, 1)], "y")
        for backend in _BACKENDS:
            with self.subTest(backend=backend):
                self._check(backend, g, weights, x, want)


class CuratedPadKernelAgreesWithReference(unittest.TestCase):
    """kernels/gemmini_q31's pad_s8 is plain C (memset/memcpy), so it can be
    built and checked on the host. A copy-only curated kernel would pass the
    old verify shapes and silently reintroduce bug 2 where it is selected.
    (kernels/rvv_f16's needs RVV intrinsics and is NOT checked here.)"""

    def test_row_memcpy_matches_reference_including_requantise(self):
        import ctypes
        from pipeline import reference_kernels as rk
        src = _ROOT / "kernels" / "gemmini_q31" / "gemmini_q31_pad_s8_row_memcpy.c"
        with tempfile.TemporaryDirectory() as td:
            libs = []
            for tag, text in (("ref", "#include <stdint.h>\n" + rk.PAD_S8.reference_impl),
                              ("cur", src.read_text())):
                c = Path(td) / f"{tag}.c"
                c.write_text(text)
                so = Path(td) / f"{tag}.so"
                subprocess.run(["cc", "-O1", "-fPIC", "-shared", "-o", str(so), str(c)],
                               check=True, capture_output=True, text=True)
                libs.append(ctypes.CDLL(str(so)))
            ref, cur = libs
            I8P = ctypes.POINTER(ctypes.c_int8)
            for fn in (ref.kernel_pad_s8, cur.kernel_pad_s8):
                fn.argtypes = rk.PAD_S8.argtypes_factory()
                fn.restype = None
            rng = np.random.default_rng(5)
            shapes = list(rk.PAD_S8.extra_shapes)
            self.assertTrue(any(s.get("scale_in") != s.get("scale_out") and "scale_in" in s
                                for s in shapes), "extra_shapes must exercise differing scales")
            for sh in shapes:
                mult, shift = pad_requant_params(sh.get("scale_in"), sh.get("scale_out"))
                N, C, IH, IW = sh["N"], sh["C"], sh["IH"], sh["IW"]
                OH = IH + sh["pad_top"] + sh["pad_bottom"]
                OW = IW + sh["pad_left"] + sh["pad_right"]
                x = rng.integers(-128, 128, size=N * C * IH * IW, dtype=np.int8)
                outs = []
                for fn in (ref.kernel_pad_s8, cur.kernel_pad_s8):
                    o = np.full(N * C * OH * OW, 77, dtype=np.int8)
                    fn(x.ctypes.data_as(I8P), o.ctypes.data_as(I8P), N, C, IH, IW,
                       sh["pad_left"], sh["pad_right"], sh["pad_top"], sh["pad_bottom"],
                       sh["pad_value"], mult, shift)
                    outs.append(o)
                np.testing.assert_array_equal(outs[0], outs[1], err_msg=str(sh))
                want = sim_pad_s8(x, {**sh}, {"scale_in": sh.get("scale_in"),
                                              "scale_out": sh.get("scale_out"), "pad_value": 0})
                np.testing.assert_array_equal(outs[1], want, err_msg=str(sh))


class PackingAgreesWithKernelCflags(unittest.TestCase):
    """The pairing that broke: a packed layout is only safe if the kernels are
    compiled with the macro the reference branches on."""

    def test_every_backend_that_packs_pc_hwio_compiles_kernels_with_the_hwio_macro(self):
        packed = 0
        for name in B.BACKENDS:
            layout = generate_skeleton._conv_weight_layout_for_op("conv2d_s8_pc", name)
            if layout == "hwio":
                packed += 1
                self.assertIn("-DMODELBLASTER_GEMMINI_HWIO_WEIGHTS=1",
                              _kernel_defines(name), name)
        self.assertGreater(packed, 0)

    def test_pc_pack_follows_a_declared_kernel_not_a_mentioned_macro(self):
        # "The op's reference mentions a pack macro" must not turn into IHWOC. A backend
        # packs conv2d_s8_pc IHWOC only because an algorithm affined to it declares that
        # layout (rvv_vsmul_vnclip_pc on the rvv family); with no such kernel it stays OIHW.
        from modelblaster.pipeline.reference_kernels import KERNEL_SPECS
        for name in ("rvv", "rvv_x60", "rvv_f16"):
            declared = {a.weight_layout for a in KERNEL_SPECS["conv2d_s8_pc"].algorithms
                        if generate_skeleton._affined(a.target_affinity, name)}
            self.assertEqual(declared, {"ihwoc"}, name)
            self.assertEqual(
                generate_skeleton._conv_weight_layout_for_op("conv2d_s8_pc", name), "ihwoc", name)
        for name in ("scalar", "pext"):
            self.assertIsNone(
                generate_skeleton._conv_weight_layout_for_op("conv2d_s8_pc", name), name)

if __name__ == "__main__":
    unittest.main()
