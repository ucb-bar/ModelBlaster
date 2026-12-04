"""Host-only checks of the agent tooling (tools/): coverage extraction, flag registry, the x86 dry runs of the HTP /
Adreno preparation, the host golden check of synthetic ops, and the HTP op-table regressions of fixed bugs.
Needs gcc (and the Khronos OpenCL headers for the Adreno dry run); skips what the host cannot build."""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from mbtool import backends as B  # noqa: E402
from mbtool import coverage, env, irgen, metrics  # noqa: E402
from mbtool import plan as planmod  # noqa: E402

HAVE_GCC = shutil.which("gcc") is not None
HAVE_CL = Path("/usr/include/CL/cl.h").exists()


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("mbtool")


def test_kind_tables_agree():
    """the runtime's kind names (k3ir.c) vs the packers (pack_ir.py + s8_pack.py): same order, same names"""
    import pack_ir  # noqa: PLC0415
    import s8_pack  # noqa: PLC0415
    kn = planmod.kind_names()
    assert kn[:len(pack_ir.KINDS)] == pack_ir.KINDS
    # consolidated: the K1 line's K_Q8 follows the packers' kinds (harness_hexagon/q8 plans address it as plan kind 100,
    # mapped at load), so it is the one runtime kind the packers do not list
    assert kn[:len(s8_pack.KINDS)] == s8_pack.KINDS and kn[len(s8_pack.KINDS):] == ["q8"]
    e2k = planmod.enum_to_kind()
    assert e2k["CONV_T2D"] == "conv_transpose2d" and e2k["SDPA"] == "sdpa"


def test_coverage_extract():
    cov = coverage.extract()
    m = cov["matrix"]
    for b in ("k3", "neon_a78", "adreno", "htp"):
        assert m["conv2d"][b] in ("kernel", "conditional"), b
        assert cov["backends"][b]["kinds"], b
    assert m["conv2d"]["reference"] == "yes"
    assert m["gather"]["htp"] == "fallback"
    htp_sdpa = cov["backends"]["htp"]["kinds"]["sdpa"]
    assert any("HTP_SDPA_VIAKV" in v["flags"] for v in htp_sdpa)
    assert any(g["cond"] for v in htp_sdpa for g in v["guards"])
    assert "rvv_x60" in cov["world_a"]["targets"]
    md = coverage.to_markdown(cov)
    assert "| conv2d |" in md


def test_flag_registry_complete():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "flags_registry.py"), "check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]


def _compile(fam, params, var, work):
    r = irgen.compile_case(fam, params, var, str(work / "cases"))
    assert r["ok"], r.get("error")
    return r


GOLDEN = [("linear", {"M": 33, "K": 97, "N": 81}, "fp32", 1e-4), ("sdpa", {"H": 4, "S": 40, "T": 24, "D": 32}, "fp16", 1e-2),
          ("linear", {"M": 5, "K": 64, "N": 48}, "mixed", 0.15), ("conv2d", {"IC": 16, "OC": 16, "g": 16}, "fp16", 1e-2)]


@pytest.mark.skipif(not HAVE_GCC, reason="gcc needed for the k3ir host build")
@pytest.mark.parametrize("fam,params,var,tol", GOLDEN)
def test_host_golden(fam, params, var, tol, work):
    """ModelBlaster's reference run of a synthetic op vs fp32 torch and vs the IR's python walk"""
    r = _compile(fam, params, var, work)
    x = B.run("ref", r["prefix"], r["input"], r["prefix"] + ".out", check=False, prof=False)
    assert x["ok"], x.get("log_tail")
    y = np.concatenate([v.ravel() for v in x["outputs"]])
    m = metrics.compare(y, r["golden"])
    assert m["rel_l2"] <= tol and m["nonfinite"] == 0, m
    assert metrics.compare(y, r["walk"])["rel_l2"] <= 2e-3


def _htp(r, **extra):
    fl = dict(B.HTP_VARIANTS["f16hmx"], **extra)
    d = B.dry("htp", r["prefix"], flags=fl)
    assert d.get("ok"), d.get("log_tail")
    return d


@pytest.mark.skipif(not HAVE_GCC, reason="gcc needed for tools/dryrun")
@pytest.mark.parametrize("D", [16, 32, 48, 64, 80])
def test_r1_hmx_sdpa_scale(D, work):
    """C684 (efa661cd): HMX attention kernels default to 0.25 unless D is 64: the host must pass 1/sqrt(D)"""
    r = _compile("sdpa", {"H": 4, "S": 64, "T": 64, "D": D}, "fp16", work)
    ops = [o for o in _htp(r)["ops"] if o["tab"]["kind"] == 9 and o["impl"].startswith("hmx")]
    assert ops
    want = struct.unpack("<H", np.float16(1.0 / np.sqrt(D)).tobytes())[0]
    for o in ops:
        got = o["tab"]["ip"][11]
        assert got == want or (got == 0 and D in (16, 64)), (D, got, want)


@pytest.mark.skipif(not HAVE_GCC, reason="gcc needed for tools/dryrun")
def test_r2_dav4_arena_channel_guard(work):
    """C684 (efa661cd): dav4 VTCM arena chains only for 3x3 convs with IC, OC multiples of 32"""
    def arena(C):
        r = _compile("conv2d_chain", {"C": C, "H": 24, "W": 44, "n": 2, "act": "gelu"}, "fp16", work)
        return [o for o in _htp(r)["ops"] if o["tab"]["kind"] == 16 and (o["tab"]["ip"][19] & 32)]
    assert arena(48) == []
    assert len(arena(64)) > 0          # the chain the guard protects still forms at 64 channels


@pytest.mark.skipif(not HAVE_GCC, reason="gcc needed for tools/dryrun")
def test_r3_wpf_handoff_guard(work):
    """2d76c3ef: weight prefetch + output handoff + fused HMX attention + M > 32 fp16 linears -> handoff off"""
    r = _compile("attn_block", {"S": 48, "Dm": 128, "H": 4, "chain": 1}, "fp16", work)
    d = _htp(r)
    assert any(o["impl"].startswith("hmx16_attn") for o in d["ops"])
    assert d["wpf_word"] and d["wpf_word"] & 0x80000000
    forced = _htp(r, HTP_HANDOFF_FORCE="1")
    assert forced["wpf_word"] and not forced["wpf_word"] & 0x80000000


@pytest.mark.skipif(not (HAVE_GCC and HAVE_CL), reason="gcc + OpenCL headers needed for the Adreno dry run")
def test_adreno_dry(work):
    r = _compile("conv2d", {"IC": 32, "OC": 32, "g": 32}, "fp16", work)
    d = B.dry("adreno", r["prefix"])
    assert d.get("ok"), d.get("log_tail")
    assert [o["impl"] for o in d["ops"] if o["kind"] == "conv2d_grouped"] == ["gconv"]
