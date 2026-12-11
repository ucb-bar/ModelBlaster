"""Reproducibility manifest: source revision, toolchain versions, flags in effect, input / artifact digests."""
from __future__ import annotations

import datetime
import hashlib
import os
import platform
import re
import subprocess
import sys

from . import env

FLAG_PREFIXES = ("HTP_", "AOCL_", "K3_", "K3IR_", "MB_", "MBB_", "MODELBLASTER_", "XPURT_", "OVH_")


def md5(path: str, limit: int | None = None) -> str | None:
    try:
        h = hashlib.md5()
        with open(path, "rb") as f:
            n = 0
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
                n += len(b)
                if limit and n >= limit:
                    break
        return h.hexdigest()
    except OSError:
        return None


def _ver(cmd: list[str]) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        out = (r.stdout or r.stderr).strip().splitlines()
        return out[0][:160] if out else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def git_info() -> dict:
    g = lambda *a: subprocess.run(["git", "-C", str(env.ROOT), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"sha": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_files": [ln[3:] for ln in g("status", "--porcelain", "--untracked-files=no").splitlines()],
            "submodules": g("submodule", "status")}


def toolchains() -> dict:
    t = {"python": sys.version.split()[0], "platform": platform.platform(),
         "host_gcc": _ver(["gcc", "--version"]), "clang": _ver(["clang", "--version"]),
         "riscv_gcc": _ver([env.CROSS + "gcc", "--version"]), "aarch64_gcc": _ver(["aarch64-linux-gnu-gcc-10", "--version"]),
         "spike": env.SPIKE if os.path.isfile(env.SPIKE) else None, "spike_ime_lib": md5(env.SMTIME),
         "qemu_aarch64": _ver([env.QEMU_AARCH64, "--version"]), "qemu_riscv64": _ver([env.QEMU_RISCV64, "--version"]),
         "glibc": " ".join(platform.libc_ver())}
    for m in ("torch", "numpy", "onnx", "onnx2torch"):
        try:
            t[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            t[m] = None
    return t


def flags_in_effect(extra: dict | None = None) -> dict:
    f = {k: v for k, v in os.environ.items() if k.startswith(FLAG_PREFIXES) and not re.search(r"KEY|TOKEN|SECRET", k)}
    f.update(extra or {})
    return dict(sorted(f.items()))


def build(files: dict, argv: list[str], extra_flags: dict | None = None) -> dict:
    return {"created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "argv": argv, "git": git_info(), "toolchains": toolchains(), "flags": flags_in_effect(extra_flags),
            "md5": {k: md5(v) for k, v in files.items() if v and os.path.isfile(v)}}
