"""Board jobs for Sam's arbiter (/scratch2/sam/arbiter/README.md). This module only WRITES job files; submitting is a
separate, explicit step (`arbiter submit BOARD -f JOB -p 2 -t SECS` with ARBITER_AGENT set), and reading the results
back is `mb_port.py --ingest DIR`.

Rules the jobs follow: one run per job, board reached only through $ARBITER_SSH, no board locks taken, absolute paths,
self-contained environment, every staged / output directory world-readable (the runner runs as user sam), the job's
own board directory removed at the end. Board binaries:
  htp       host runtime built on the board from the staged harness_hexagon sources (board_build.sh) + the DSP skel
            built here with the Hexagon SDK (build_dsp.sh; licence: staged outside the repo, never committed)
  neon_a78  static aarch64 k3ir (harness_k3ir `make arm`), run with --backend neon
  adreno    harness_adreno built on the board (make), run as `aocl`
  k3_*      static riscv64 k3ir (harness_k3ir `make k3`), run with --backend x100 / a100 on the K3 board"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

from . import env

ARBITER = "/scratch2/sam/arbiter/bin/arbiter"
BOARD = {"htp": "qcom", "neon_a78": "qcom", "adreno": "qcom", "k3_x100": "k3", "k3_a100": "k3"}
HOME = {"qcom": "/home/arduino/mb_tooling", "k3": "/root/mb_tooling"}
SDK_ENV = os.environ.get("MBHTP_SDK_ENV", "/scratch/dima/ventuno/hexagon/sdk_env.sh")


def _open(p: Path):
    for root, dirs, files in os.walk(p):
        for d in dirs:
            os.chmod(os.path.join(root, d), 0o777)
        for f in files:
            fp = os.path.join(root, f)
            os.chmod(fp, os.stat(fp).st_mode | stat.S_IROTH | stat.S_IRGRP)
    os.chmod(p, 0o777)


def _stage_htp(stage: Path) -> str | None:
    hx = env.ROOT / "harness_hexagon"
    r = subprocess.run(["bash", str(hx / "build_dsp.sh")], capture_output=True, text=True,
                       env=dict(os.environ, MBHTP_SDK_ENV=SDK_ENV))
    if r.returncode != 0:
        return "build_dsp.sh failed: " + (r.stdout + r.stderr)[-600:]
    sdk = subprocess.run(["bash", "-c", f"source {SDK_ENV} && echo $HEXAGON_SDK_ROOT"], capture_output=True,
                         text=True).stdout.strip()
    inc = stage / "sdkinc"
    inc.mkdir(parents=True, exist_ok=True)
    for f in ("ipc/fastrpc/rpcmem/inc/rpcmem.h", "incs/remote.h", "incs/dspqueue.h", "incs/HAP_farf.h",
              "incs/HAP_debug.h", "incs/stddef/AEEStdDef.h", "incs/stddef/AEEStdErr.h"):
        shutil.copy(Path(sdk) / f, inc)
    for f in list((hx / "src").glob("*.c")) + list((hx / "src").glob("*.h")) + [
            hx / "build/gen/mbhtp.h", hx / "build/gen/mbhtp_stub.c", hx / "build/libmbhtp_skel.so",
            hx / "tools/board_build.sh", env.K3IR / "src/kern_ref.c", env.K3IR / "src/kern_s8_ref.c", env.K3IR / "src/k3ir.h", env.K3IR / "src/mb_interp.h"]:
        shutil.copy(f, stage)
    return None


def write_job(backend: str, prefix: str, inp: str, out, flags: dict, name: str, iters: int = 20,
              timeout_s: int = 300) -> list[dict]:
    """stage binaries / sources + plan + input under out/board/, write job.sh; returns [{file, submit, board}]"""
    board = BOARD.get(backend)
    if board is None:
        return []
    out = Path(out)
    stage = out / "board" / "stage"
    res = out / "board" / "result"
    if stage.exists():
        shutil.rmtree(stage)          # our own staging directory under the report dir
    stage.mkdir(parents=True)
    res.mkdir(parents=True, exist_ok=True)
    for ext in (".plan", ".wblob", ".cblob"):
        shutil.copy(prefix + ext, stage / ("pk" + ext))
    shutil.copy(inp, stage / "in.bin")
    tag = f"{name}_{backend}_{int(time.time())}"
    D = f"{HOME[board]}/{tag}"
    envs = " ".join(f"{k}={v}" for k, v in sorted(flags.items()))
    P = "pk.plan pk.wblob pk.cblob --in in.bin"
    if backend == "htp":
        why = _stage_htp(stage)
        if why:
            return [{"error": why}]
        build = "bash board_build.sh > build.log 2>&1 && export ADSP_LIBRARY_PATH=\"$PWD;$ADSP_LIBRARY_PATH\""
        exe = "./htp run"
    elif backend == "adreno":
        ao = stage / "harness_adreno"
        shutil.copytree(env.ROOT / "harness_adreno", ao, ignore=shutil.ignore_patterns("build"))
        (stage / "harness_k3ir" / "src").mkdir(parents=True)
        for f in ("kern_ref.c", "kern_s8_ref.c", "k3ir.h", "mb_interp.h"):
            shutil.copy(env.K3IR / "src" / f, stage / "harness_k3ir" / "src")
        build = "make -C harness_adreno > build.log 2>&1 && export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd"
        exe = "./harness_adreno/build/aocl run"
    else:
        binname = "k3ir_arm" if backend == "neon_a78" else "k3ir_k3"
        target = "arm" if backend == "neon_a78" else "k3"
        args = ["make", "-C", str(env.K3IR), target] + ([f"CROSS={env.CROSS}"] if target == "k3" else [])
        r = subprocess.run(args, capture_output=True, text=True)
        b = env.K3IR / "build" / binname
        if r.returncode != 0 or not b.exists():
            return [{"error": f"make {target} failed: {(r.stdout + r.stderr)[-600:]}"}]
        shutil.copy(b, stage / "k3ir")
        build = "chmod +x k3ir"
        be = {"neon_a78": "neon", "k3_x100": "x100", "k3_a100": "a100"}[backend]
        cpus = {"neon_a78": "--cpus 4-7", "k3_x100": "--cpus 0-7", "k3_a100": "--cpus 8-15"}[backend]
        exe = f"./k3ir run"
        P = P + f" --backend {be} {cpus}"
    env_src = "source /home/arduino/vq/env.sh >/dev/null 2>&1; " if board == "qcom" else ""
    remote = (f"{env_src}cd {D} && {build} || {{ cat build.log; exit 3; }}; "
              f"env {envs} timeout {timeout_s} {exe} {P} --iters 1 --warm 0 --check --out out_check.bin > run_check.log 2>&1; "
              f"env {envs} timeout {timeout_s} {exe} {P} --iters {iters} --warm 3 --out out.bin > run_time.log 2>&1; "
              f"env {envs} timeout {timeout_s} {exe} {P} --iters 5 --warm 1 --prof > run_prof.log 2>&1; "
              f"cat run_check.log run_time.log | grep -E 'RESULT|PREPARE|CHECK op|rror'; true")
    job = out / "board" / "job.sh"
    job.write_text(f"""#!/bin/bash
# mb_port board job ({backend} on {board}); written by tools/mbtool/board.py, submitted separately:
#   ARBITER_AGENT=mb-tooling {ARBITER} submit {board} -f {job} -p 2 -t {timeout_s * 3 + 300}
set -o pipefail
export PATH=/usr/bin:/bin; umask 000
S={stage}; R={res}; D={D}
A=$($ARBITER_SSH "df --output=avail -k {HOME[board].rsplit('/', 1)[0]} | tail -1"); [ "${{A:-0}}" -lt 2097152 ] && {{ echo "BOARD_DISK_LOW $A kB"; exit 98; }}
tar -C $S -chf - . | $ARBITER_SSH "mkdir -p $D && tar -C $D -xf -" || exit 1
$ARBITER_SSH 'bash -s' <<'EOS' > $R/board.log 2>&1
{remote}
EOS
rc=$?
$ARBITER_SSH "cd $D && tar -cf - out.bin out_check.bin run_check.log run_time.log run_prof.log build.log 2>/dev/null" > $R/board_out.tar
$ARBITER_SSH "rm -rf $D"
tar -C $R -xf $R/board_out.tar 2>/dev/null
cat $R/board.log
exit $rc
""")
    job.chmod(0o755)
    _open(out / "board")
    return [{"file": str(job), "board": board, "result_dir": str(res),
             "submit": f"ARBITER_AGENT=mb-tooling {ARBITER} submit {board} -f {job} -p 2 -t {timeout_s * 3 + 300} "
                       f"--title mb-port-{name}"}]
