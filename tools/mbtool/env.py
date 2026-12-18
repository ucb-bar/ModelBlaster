"""Paths and external tools. Every location can be overridden by an environment variable; nothing here is
required for the static parts (coverage extraction, flag scan), and each runner reports itself unavailable when
its tool is missing instead of failing."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # the ModelBlaster checkout
K3IR = ROOT / "harness_k3ir"
DRY = ROOT / "tools" / "dryrun"
PY = os.environ.get("MB_PY", sys.executable)
for _p in (str(ROOT / "src"), str(ROOT / "gpu_eval" / "harness"), str(K3IR)) + tuple(
        filter(None, os.environ.get("MB_EXTRA_PYTHONPATH", "").split(os.pathsep))):
    if _p not in sys.path:
        sys.path.append(_p)

# garden defaults (all overridable)
_GARDEN_CROSS = ("/scratch2/dima/misc_sw/merlin/riscv-tools-spacemit/"
                 "spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-")
_GARDEN_RT = "/scratch2/dima/chipyard-fsim/.conda-env/riscv-tools"
CROSS = os.environ.get("MB_RVV_CROSS", _GARDEN_CROSS)
SPIKE = os.environ.get("MB_SPIKE", f"{_GARDEN_RT}/bin/spike")
PK = os.environ.get("MB_PK", f"{_GARDEN_RT}/riscv64-unknown-elf/bin/pk")
SMTIME = os.environ.get("MB_SMTIME_LIB", "/scratch2/dima/k3_dconv/spike_ime/build/libsmtime.so")   # K3 IME extension for Spike (consolidated: this build implements smt.vfwmadot, which the K3 line's --hime 1 default uses; /scratch/dima/spike_ime does not)
SPIKE_ISA = os.environ.get("MB_SPIKE_ISA", "rv64gcv_zicntr_zicbop_zicboz_zfh_zvfh_zba_zbb_zbs_zicond")
QEMU_AARCH64 = os.environ.get("MB_QEMU_AARCH64", shutil.which("qemu-aarch64") or "/usr/bin/qemu-aarch64")
QEMU_RISCV64 = os.environ.get("MB_QEMU_RISCV64", shutil.which("qemu-riscv64") or "/usr/bin/qemu-riscv64")
# closest qemu 8.2 model of the VENTUNO A78C (Armv8.2-A + dotprod + fp16): functional only, never timing
QEMU_A78_CPU = os.environ.get("MB_QEMU_A78_CPU", "cortex-a76")


def pythonpath() -> str:
    parts = [str(ROOT / "src"), str(ROOT / "gpu_eval" / "harness"), str(K3IR), str(ROOT / "tools")]
    if os.environ.get("MB_EXTRA_PYTHONPATH"):            # e.g. a private dir with onnx / onnx2torch
        parts.append(os.environ["MB_EXTRA_PYTHONPATH"])
    old = os.environ.get("PYTHONPATH")
    return os.pathsep.join(parts + ([old] if old else []))


def child_env(extra: dict | None = None) -> dict:
    e = dict(os.environ)
    e["PYTHONPATH"] = pythonpath()
    e.setdefault("OMP_NUM_THREADS", "2")
    e.setdefault("MKL_NUM_THREADS", "2")
    if extra:
        e.update({k: str(v) for k, v in extra.items()})
    return e


def have(path: str) -> bool:
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


BUILDS = {
    # name: (make dir, target, output, needs)
    "k3ir_host": (K3IR, "host", K3IR / "build" / "k3ir_host", []),
    "k3ir_spike_ime": (K3IR, "spike_ime", K3IR / "build" / "k3ir_spike_ime", ["cross"]),
    "k3ir_arm": (K3IR, "arm", K3IR / "build" / "k3ir_arm", ["arm_cross"]),
    "mb_htp_dry": (DRY, "build/mb_htp_dry", DRY / "build" / "mb_htp_dry", []),
    "mb_aocl_dry": (DRY, "build/mb_aocl_dry", DRY / "build" / "mb_aocl_dry", []),
}


def _needs_ok(needs) -> str | None:
    for n in needs:
        if n == "cross" and not have(CROSS + "gcc"):
            return f"RISC-V cross gcc not found ({CROSS}gcc; set MB_RVV_CROSS)"
        if n == "arm_cross" and not (shutil.which("aarch64-linux-gnu-gcc-10") and shutil.which("clang")):
            return "aarch64-linux-gnu-gcc-10 + clang not found"
    return None


def ensure_build(name: str, quiet: bool = True) -> tuple[Path | None, str | None]:
    """(binary, None) or (None, reason). Runs make (incremental) in the binary's directory."""
    d, target, out, needs = BUILDS[name]
    why = _needs_ok(needs)
    if why:
        return (out, None) if out.exists() else (None, why)
    args = ["make", "-C", str(d), target]
    if name == "k3ir_spike_ime":
        args.append(f"CROSS={CROSS}")
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        return None, f"build of {name} failed: {(r.stderr or r.stdout)[-800:]}"
    return out, None
