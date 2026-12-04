"""Byte-exact gate for the A25 rvv_f16 curated kernels, on spike.

Kernels: kernels/rvv_f16/rvv_f16_{silu_f16,relu6_f16,cast_i8_to_f16,cast_f16_to_i8,
upsample_nearest_f16,maxpool2d_f16,relu6_s8}_direct.c,
rvv_f16_add_s8_rvv_f32_rmm.c, kernels/rvv/rvv_conv2d_s8_pc_direct.c (A25 vector
requant drain) and kernels/rvv/rvv_depthwise_conv2d_s8_pc_direct.c.

Two checks, both must be exact:
  1. Against the KernelSpec reference_impl, cross-compiled with -ffp-contract=off
     (so it performs the golden's separately rounded fp32 operations; GCC's
     default contracts e.g. add_s8's a*sa + fb into fmadd.s) and run in the same
     spike process. Pointwise ops see every fp16 input (65536) or every int8
     (pair); the casts and add_s8 run at every scale in the A21 IRs plus random
     scales; upsample / maxpool run the IR shapes plus random shapes. NaN
     results compare as "NaN in both" (counted), every other bit must match.
  2. Against the golden simulator's formulas (pipeline/extract_graph.py), on the
     host, from the outputs the spike run writes.
Run at VLEN=128 (FireSim spike verify default) and VLEN=256 (K1 X60, FireSim
Saturn V256).

Needs a RISC-V Linux GCC >= 14 (RVV fp16 intrinsics) and spike + pk; skipped if
absent. MB_RVV_CROSS (prefix), MB_SPIKE, MB_PK override the defaults.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)

CROSS = os.environ.get(
    "MB_RVV_CROSS",
    "/scratch2/dima/misc_sw/merlin/riscv-tools-spacemit/"
    "spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-")
RT = "/scratch2/dima/chipyard-fsim/.conda-env/riscv-tools"
SPIKE = os.environ.get("MB_SPIKE", f"{RT}/bin/spike")
PK = os.environ.get("MB_PK", f"{RT}/riscv64-unknown-elf/bin/pk")

KERNELS = {   # op -> path under kernels/
    "silu_f16": "rvv_f16/rvv_f16_silu_f16_direct.c",
    "relu6_f16": "rvv_f16/rvv_f16_relu6_f16_direct.c",
    "cast_i8_to_f16": "rvv_f16/rvv_f16_cast_i8_to_f16_direct.c",
    "cast_f16_to_i8": "rvv_f16/rvv_f16_cast_f16_to_i8_direct.c",
    "add_s8": "rvv_f16/rvv_f16_add_s8_rvv_f32_rmm.c",
    "upsample_nearest_f16": "rvv_f16/rvv_f16_upsample_nearest_f16_direct.c",
    "maxpool2d_f16": "rvv_f16/rvv_f16_maxpool2d_f16_direct.c",
    "relu6_s8": "rvv_f16/rvv_f16_relu6_s8_direct.c",
    "conv2d_s8_pc": "rvv/rvv_conv2d_s8_pc_direct.c",
    "depthwise_conv2d_s8_pc": "rvv/rvv_depthwise_conv2d_s8_pc_direct.c",
    # pre-existing rvv_f16 kernels the mixed builds also run (A25 regression
    # gate; conv2d_f16 had its summation order changed to the reference's)
    "conv2d_f16": "rvv_f16/rvv_f16_conv2d_f16_oc_blocked.c",
    "depthwise_conv2d_f16": "rvv_f16/rvv_f16_depthwise_conv2d_f16_oc_vec.c",
    "add_f16": "rvv_f16/rvv_f16_add_f16_direct.c",
    "relu_f16": "rvv_f16/rvv_f16_relu_f16_direct.c",
    "cast_i8_to_f16_rvv": "rvv/rvv_cast_i8_to_f16_direct.c",
    "add_s8_int": "rvv/rvv_add_s8_rvv_int_exact.c",
    "conv2d_s8_pc_ihwoc": "rvv/rvv_conv2d_s8_pc_rvv_vsmul_vnclip_pc.c",
    "depthwise_conv2d_s8": "rvv/rvv_depthwise_conv2d_s8_rvv_ow_lanes_taps.c",
    "conv2d_f16_ow": "rvv_f16/rvv_f16_conv2d_f16_ow_vec.c",
    "depthwise_conv2d_f16_ow": "rvv_f16/rvv_f16_depthwise_conv2d_f16_ow_vec.c",
}
# Ops whose curated file is tested under another name (same signature).
ALIAS = {"cast_i8_to_f16_rvv": "cast_i8_to_f16", "add_s8_int": "add_s8",
         "conv2d_s8_pc_ihwoc": "conv2d_s8_pc",
         "conv2d_f16_ow": "conv2d_f16", "depthwise_conv2d_f16_ow": "depthwise_conv2d_f16"}
# conv2d_f16_ow / depthwise_conv2d_f16_ow are checked inside the conv2d_f16 /
# depthwise_conv2d_f16 RESULT lines (same inputs, same reference), so they have no line of their own.
TESTS = [k for k in KERNELS if k not in ("conv2d_f16_ow", "depthwise_conv2d_f16_ow")]
HAVE_TOOLS = all(os.path.exists(p) for p in (CROSS + "gcc", SPIKE, PK))


def _params_h(p):
    out = ["#pragma once"]
    i2f, f2i, add, ups = (p["cast_i8_to_f16"], p["cast_f16_to_i8_inv"],
                          p["add_s8"], p["upsample"])
    f = lambda x: repr(float(np.float32(x))) + "f"
    out.append(f"#define N_I2F {len(i2f)}")
    out.append("static const float I2F_SCALES[] = {" + ",".join(f(x) for x in i2f) + "};")
    out.append(f"#define N_F2I {len(f2i)}")
    out.append("static const float F2I_INV[] = {" + ",".join(f(x) for x in f2i) + "};")
    out.append(f"#define N_ADD {len(add)}")
    out.append("static const float ADD_P[][5] = {" + ",".join(
        "{" + ",".join(f(x) for x in t) + "}" for t in add) + "};")
    out.append(f"#define N_UPS {len(ups)}")
    out.append("static const int UPS[][5] = {" + ",".join(
        "{" + ",".join(str(int(x)) for x in t) + "}" for t in ups) + "};")
    return "\n".join(out) + "\n"


def _sh(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stdout[-4000:] + r.stderr[-4000:])
    return r.stdout


def build_and_run(work, vlen, kernel_dir=None):
    from modelblaster.pipeline.reference_kernels import KERNEL_SPECS
    kernel_dir = kernel_dir or os.path.join(REPO, "kernels")
    params = json.load(open(os.path.join(HERE, "rvv_f16_a25_params.json")))
    open(os.path.join(work, "params.h"), "w").write(_params_h(params))
    ref = ["#include <stdint.h>", "#include <stddef.h>", "#include <math.h>"]
    for op in KERNELS:
        if op in ALIAS:
            continue
        src = KERNEL_SPECS[op].reference_impl
        ref.append(re.sub(r"\bkernel_" + op + r"\b", "ref_kernel_" + op, src))
    open(os.path.join(work, "ref.c"), "w").write("\n".join(ref))
    cur = ["#include <stdint.h>", "#include <stddef.h>", "#include <math.h>",
           "#include <riscv_vector.h>"]
    for op, fn in KERNELS.items():
        src = open(os.path.join(kernel_dir, fn)).read()
        if op in ALIAS:
            src = re.sub(r"\bkernel_" + ALIAS[op] + r"\b", "kernel_" + op, src)
        cur.append(src)
    open(os.path.join(work, "cur.c"), "w").write("\n".join(cur))
    cc = CROSS + "gcc"
    march_v = f"-march=rv64gcv_zvl{vlen}b_zfh_zvfh"
    _sh([cc, "-O2", "-ffp-contract=off", "-march=rv64gc_zfh", "-mabi=lp64d",
         "-c", "ref.c", "-o", "ref.o"], cwd=work)
    _sh([cc, "-O2", march_v, "-mabi=lp64d", "-Wall", "-Werror", "-c", "cur.c", "-o", "cur.o"], cwd=work)
    _sh([cc, "-O2", "-march=rv64gc_zfh", "-mabi=lp64d", "-I", work, "-c",
         os.path.join(HERE, "rvv_f16_a25_main.c"), "-o", "main.o"], cwd=work)
    _sh([cc, "-static", "main.o", "ref.o", "cur.o", "-o", "t.elf", "-lm"], cwd=work)
    isa = f"rv64gcv_zicntr_zihpm_zba_zbb_zbs_zfh_zvfh_zvl{vlen}b"
    out = _sh([SPIKE, f"--isa={isa}", PK, "t.elf", work], cwd=work)
    res = {}
    for m in re.finditer(r"RESULT (\S+) mismatches=(\d+) total=(\d+) nan_both=(\d+)", out):
        res[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    return res, out


def golden_checks(work):
    """Compare the spike outputs with the golden simulator's formulas."""
    from modelblaster.pipeline import extract_graph as eg
    allb = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    x16 = allb.view(np.float16)
    out = {}

    def cmp16(name, got, want):
        g, w = got.view(np.uint16), want.view(np.uint16)
        isn = lambda b: ((b & 0x7C00) == 0x7C00) & ((b & 0x3FF) != 0)
        bad = (g != w) & ~(isn(g) & isn(w))
        out[name] = (int(bad.sum()), int(g.size), int((isn(g) & isn(w) & (g != w)).sum()))

    with np.errstate(all="ignore"):
        cmp16("golden silu_f16", np.fromfile(os.path.join(work, "silu_f16.bin"), np.float16),
              eg._sim_silu_f16(x16))
        cmp16("golden relu6_f16", np.fromfile(os.path.join(work, "relu6_f16.bin"), np.float16),
              eg._sim_relu6_f16(x16))
        sc = np.fromfile(os.path.join(work, "cast_i8_to_f16_scales.bin"), np.float32)
        got = np.fromfile(os.path.join(work, "cast_i8_to_f16.bin"), np.float16).reshape(len(sc), 256)
        a8 = (np.arange(256) - 128).astype(np.int8)
        want = np.stack([(a8.astype(np.float32) * np.float32(s)).astype(np.float16) for s in sc])
        cmp16("golden cast_i8_to_f16", got, want)
        inv = np.fromfile(os.path.join(work, "cast_f16_to_i8_inv.bin"), np.float32)
        got = np.fromfile(os.path.join(work, "cast_f16_to_i8.bin"), np.int8).reshape(len(inv), 65536)
        fin = np.isfinite(x16)
        bad = 0
        for k, s in enumerate(inv):
            v = eg._round_half_away(x16.astype(np.float32) * np.float32(s))
            w = np.clip(np.nan_to_num(v, nan=127, posinf=127, neginf=-128), -128, 127).astype(np.int8)
            bad += int((got[k][fin] != w[fin]).sum())
        out["golden cast_f16_to_i8 (finite inputs)"] = (bad, int(fin.sum()) * len(inv), 0)
        prm = np.fromfile(os.path.join(work, "add_s8_params.bin"), np.float32).reshape(-1, 5)
        got = np.fromfile(os.path.join(work, "add_s8.bin"), np.int8).reshape(len(prm), 65536)
        ia = (np.arange(65536) & 0xFF).astype(np.uint8).view(np.int8)
        ib = (np.arange(65536) >> 8).astype(np.uint8).view(np.int8)
        bad = ties = 0
        for k, (sa, sb, so, lo, hi) in enumerate(prm):
            f = ((ia.astype(np.float32) * np.float32(sa)) + (ib.astype(np.float32) * np.float32(sb))) / np.float32(so)
            w = np.clip(eg._rha64(f).astype(np.int32), lo, hi).astype(np.int8)
            w_even = np.clip(np.round(f).astype(np.int32), lo, hi).astype(np.int8)
            bad += int((got[k] != w).sum())
            ties += int((w != w_even).sum())
        out["golden add_s8 (C-float golden, roundf)"] = (bad, 65536 * len(prm), 0)
        out["info add_s8 elements where the default np.round golden differs"] = (0, 65536 * len(prm), ties)
    return out


class NoIndexedLoadsInUpsample(unittest.TestCase):
    """A27 / Q384: vluxei16 gave wrong output on the FireSim Saturn tile, so the
    upsample kernel must not use indexed (gather/scatter) accesses."""
    def test_upsample_has_no_indexed_access(self):
        src = open(os.path.join(REPO, "kernels", "rvv_f16",
                                "rvv_f16_upsample_nearest_f16_direct.c")).read()
        code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
        self.assertIsNone(re.search(r"__riscv_v(lux|lox|sux|sox)ei", code))


class AddS8CopiesIdentical(unittest.TestCase):
    def test_rvv_x60_copy_is_the_rvv_f16_file(self):
        a = open(os.path.join(REPO, "kernels", "rvv_f16", "rvv_f16_add_s8_rvv_f32_rmm.c")).read()
        b = open(os.path.join(REPO, "kernels", "rvv_x60", "rvv_x60_add_s8_rvv_f32_rmm.c")).read()
        self.assertEqual(a, b)

    def test_pc_ihwoc_copy_identical(self):
        k = os.path.join(REPO, "kernels")
        self.assertEqual(open(os.path.join(k, "rvv", "rvv_conv2d_s8_pc_rvv_vsmul_vnclip_pc.c")).read(),
                         open(os.path.join(k, "rvv_f16", "rvv_f16_conv2d_s8_pc_rvv_vsmul_vnclip_pc.c")).read())

    def test_int_exact_copies_identical(self):
        k = os.path.join(REPO, "kernels")
        a = open(os.path.join(k, "rvv", "rvv_add_s8_rvv_int_exact.c")).read()
        for p in ("rvv_x60/rvv_x60_add_s8_rvv_int_exact.c", "rvv_f16/rvv_f16_add_s8_rvv_int_exact.c"):
            self.assertEqual(a, open(os.path.join(k, p)).read(), p)


@unittest.skipUnless(HAVE_TOOLS, "RISC-V GCC >= 14 / spike / pk not found")
class RvvF16A25Kernels(unittest.TestCase):

    def _run(self, vlen):
        with tempfile.TemporaryDirectory() as work:
            res, log = build_and_run(work, vlen)
            for t in TESTS:
                self.assertIn(t, res, log[-3000:])
                self.assertEqual(res[t][0], 0, f"VLEN={vlen} {t}: {res[t]}\n{log[-3000:]}")
            g = golden_checks(work)
            for k, v in g.items():
                if not k.startswith("info"):
                    self.assertEqual(v[0], 0, f"VLEN={vlen} {k}: {v}")

    def test_vlen128(self):
        self._run(128)

    def test_vlen256(self):
        self._run(256)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlen", type=int, nargs="+", default=[128, 256])
    ap.add_argument("--work", default=None)
    ap.add_argument("--kernel-dir", default=None)
    a = ap.parse_args()
    for vl in a.vlen:
        work = a.work and os.path.join(a.work, f"vlen{vl}")
        if work:
            os.makedirs(work, exist_ok=True)
        else:
            work = tempfile.mkdtemp()
        res, log = build_and_run(work, vl, a.kernel_dir)
        print(f"== VLEN={vl}  (work {work})")
        for t in TESTS:
            print(f"  ref    {t:24s} mismatches={res.get(t)}")
        for k, v in golden_checks(work).items():
            print(f"  {k:60s} {v}")
