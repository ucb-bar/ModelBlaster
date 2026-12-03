"""Backends of the plan interpreter (world B) and how each one is exercised without a board.

  name       unit / kernels                    placement source            numerics source (no board)
  ref        CPU reference (kern_ref.c)        all ops                     k3ir host build (x86, native)
  k3_x100    K3 X100 RVV VLEN 256 + IME        k3ir --prof under Spike     Spike + K3 IME extension (functional)
  k3_a100    K3 A100 RVV VLEN 1024 + IME       k3ir --prof under Spike     Spike + K3 IME extension (functional)
  neon_a78   VENTUNO A78C NEON dotprod fp16    k3ir --prof under qemu      qemu-aarch64 user mode (functional)
  htp        VENTUNO Hexagon v75 HMX / HVX     tools/dryrun mb_htp_dry     none (board only, through the arbiter)
  adreno     VENTUNO Adreno 623 OpenCL         tools/dryrun mb_aocl_dry    none (board only, through the arbiter)

Emulated runs are functional: their wall times say nothing about the boards. Placement is the backend's own
preparation code, so it is exact for the given plan and flags (htp / adreno: the host-side decisions of the board
runtime, compiled for x86)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import env, plan as planmod

IMPL = {0: "fallback", 1: "kernel", 2: "fused", 3: "kernel", 4: "kernel", 5: "kernel"}
IMPL_NAME = {0: "ref", 1: "opt", 2: "fused", 3: "attn", 4: "rowq", 5: "f16"}

# named HTP flag sets (the runner scripts' settings): "default" = the exact K3 path, "f16hmx" = dav2.sh's set
HTP_VARIANTS = {"default": {}, "f16hmx": {"HTP_F16HMX": "1", "HTP_SDPA_HMX": "1", "HTP_BMM_HMX": "1"}}

BACKENDS = {
    "ref": {"unit": "cpu", "exec": "native", "bin": "k3ir_host", "arg": None},
    "k3_x100": {"unit": "cpu", "exec": "spike", "bin": "k3ir_spike_ime", "arg": "x100", "vlen": 256},
    "k3_a100": {"unit": "cpu", "exec": "spike", "bin": "k3ir_spike_ime", "arg": "a100", "vlen": 1024},
    "neon_a78": {"unit": "cpu", "exec": "qemu-aarch64", "bin": "k3ir_arm", "arg": "neon"},
    "htp": {"unit": "npu", "exec": "dry", "bin": "mb_htp_dry"},
    "adreno": {"unit": "gpu", "exec": "dry", "bin": "mb_aocl_dry"},
}
NUMERIC_BACKENDS = [b for b, d in BACKENDS.items() if d["exec"] != "dry"]


def available(name: str) -> tuple[bool, str]:
    d = BACKENDS[name]
    if d["exec"] == "spike":
        for p, what in ((env.SPIKE, "spike"), (env.PK, "pk"), (env.SMTIME, "libsmtime.so (spike_ime)")):
            if not os.path.isfile(p):
                return False, f"{what} not found ({p})"
    if d["exec"] == "qemu-aarch64" and not env.have(env.QEMU_AARCH64):
        return False, f"qemu-aarch64 not found ({env.QEMU_AARCH64})"
    b, why = env.ensure_build(d["bin"])
    return (b is not None), (why or "")


def _prefix(name: str, binary: Path) -> list[str]:
    d = BACKENDS[name]
    if d["exec"] == "spike":
        return [env.SPIKE, "--misaligned", f"--extlib={env.SMTIME}", f"--isa={env.SPIKE_ISA}_zvl{d['vlen']}b_xsmtime",
                env.PK, str(binary)]
    if d["exec"] == "qemu-aarch64":
        return [env.QEMU_AARCH64, "-cpu", env.QEMU_A78_CPU, str(binary)]
    return [str(binary)]


def zero_input(P: planmod.Plan, path: str):
    Path(path).write_bytes(b"\0" * P.io_bytes(P.inputs))


def run(name: str, prefix: str, inp: str, out: str, check: bool = True, prof: bool = True, flags: dict | None = None,
        extra: list | None = None, timeout: int = 3600) -> dict:
    """one k3ir-family run (ref / k3_* / neon_a78): outputs, --check result, per-op placement from --prof."""
    d = BACKENDS[name]
    binary, why = env.ensure_build(d["bin"])
    if binary is None:
        return {"ok": False, "skipped": why}
    P = planmod.load(prefix)
    cmd = _prefix(name, binary) + ["run", *P.files(), "--in", inp, "--iters", "1", "--warm", "0", "--out", out]
    if d.get("arg"):
        cmd += ["--backend", d["arg"]]
    if check:
        cmd.append("--check")
    if prof:
        cmd.append("--prof")
    cmd += list(extra or [])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env.child_env(flags))
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout {timeout}s", "cmd": cmd}
    log = r.stdout + r.stderr
    res = {"ok": r.returncode == 0 and "RESULT" in log, "rc": r.returncode, "cmd": cmd}
    m = re.search(r"check_mismatches=(\d+)", log)
    res["check_mismatches"] = int(m.group(1)) if m else None
    res["check_lines"] = [ln for ln in log.splitlines() if ln.startswith("CHECK")][:50]
    ops = []
    for m in re.finditer(r"^PROF_OP \S+ (\d+) (\S+) impl=(\d+) f16=(\d+) us=([\d.]+)", log, re.M):
        i, k, impl = int(m.group(1)), m.group(2), int(m.group(3))
        ops.append({"i": i, "kind": k, "place": IMPL[impl], "impl": IMPL_NAME[impl], "f16": int(m.group(4)),
                    "emu_us": float(m.group(5))})
    res["ops"] = ops
    if not res["ok"]:
        res["log_tail"] = log[-2000:]
    elif os.path.isfile(out):
        res["outputs"] = P.read_outputs(out)
    return res


def dry(name: str, prefix: str, flags: dict | None = None, timeout: int = 1800) -> dict:
    """placement of a plan on htp / adreno from the backend's own preparation code (tools/dryrun)."""
    d = BACKENDS[name]
    binary, why = env.ensure_build(d["bin"])
    if binary is None:
        return {"ok": False, "skipped": why}
    P = planmod.load(prefix)
    with tempfile.TemporaryDirectory() as td:
        jp = os.path.join(td, "o.json")
        r = subprocess.run([str(binary), *P.files(), "--json", jp], capture_output=True, text=True, timeout=timeout,
                           env=env.child_env(flags))
        if r.returncode != 0 or not os.path.isfile(jp):
            return {"ok": False, "rc": r.returncode, "log_tail": (r.stdout + r.stderr)[-2000:]}
        j = json.loads(Path(jp).read_text())
    for o in j["ops"]:
        o["place"] = {"npu": "kernel", "gpu": "kernel", "cpu": "fallback", "fused": "fused"}[o["place"]]
    j["ok"] = True
    j["prepare_lines"] = [ln for ln in r.stdout.splitlines() if "PREPARE" in ln or ln.startswith("HTP_")][:40]
    return j


def placement(name: str, prefix: str, flags: dict | None = None, inp: str | None = None, timeout: int = 3600) -> dict:
    """per-op placement of a plan on any backend: dry run (htp / adreno) or one --prof run (k3ir family; zero input
    unless one is given)."""
    if BACKENDS[name]["exec"] == "dry":
        return dry(name, prefix, flags, timeout)
    if name == "ref":
        P = planmod.load(prefix)
        return {"ok": True, "ops": [{"i": o.i, "kind": o.kname, "place": "fallback", "impl": "ref"} for o in P.ops]}
    with tempfile.TemporaryDirectory() as td:
        if inp is None:
            inp = os.path.join(td, "in.bin")
            zero_input(planmod.load(prefix), inp)
        r = run(name, prefix, inp, os.path.join(td, "out.bin"), check=False, prof=True, flags=flags, timeout=timeout)
    r.pop("outputs", None)
    return r


def summarize(ops: list) -> dict:
    """counts and the fallback kinds of a placement"""
    c = {"kernel": 0, "fallback": 0, "fused": 0}
    fk = {}
    for o in ops:
        c[o["place"]] = c.get(o["place"], 0) + 1
        if o["place"] == "fallback" and o["kind"] != "view":
            fk[o["kind"]] = fk.get(o["kind"], 0) + 1
    c["fallback_kinds"] = fk
    return c
