"""A28: the IHWOC pool paths an rvv composite dispatch runs on Zephyr (FireSim)
are bit-identical to the serial call, at pool widths 1-4.

Covers parallel_conv2d_s8 (per-tensor) and parallel_conv2d_s8_pc (per-channel,
the Q373 kernel) as generate_skeleton emits them for the rvv backend, built
with -DMB_IHWOC_POOL_TEST (the Zephyr variant on a k_spinlock shim,
tests/a28/mb_ihwoc_test_lock.h), and the late-repack counter (a repack the
prepare step did not do must be counted inside the run window, one it did must
not).

  * host, real modelblaster_pool (POSIX threads), IHWOC kernels = the OIHW
    reference kernels behind an IHWOC unpack;
  * host, mock pool running the slices in REVERSE order (a slice that touches
    another slice's channels shows up);
  * spike + pk at VLEN 128 and 256, mock pool, the DEPLOYED curated rvv kernels
    (rvv_vsmul_vnclip, rvv_vsmul_vnclip_pc) -- what FireSim runs.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(REPO))     # .../<parent>/modelblaster
sys.path.insert(0, REPO)

CC = shutil.which("gcc") or shutil.which("cc")
CROSS = os.environ.get(
    "MB_RVV_CROSS",
    "/scratch2/dima/misc_sw/merlin/riscv-tools-spacemit/"
    "spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-")
RT = "/scratch2/dima/chipyard-fsim/.conda-env/riscv-tools"
SPIKE = os.environ.get("MB_SPIKE", f"{RT}/bin/spike")
PK = os.environ.get("MB_PK", f"{RT}/riscv64-unknown-elf/bin/pk")
# Deployed FireSim curated kernels if present, else this checkout's kernels/rvv.
CURATED = os.environ.get("MB_A28_CURATED_RVV",
                         "/scratch2/dima/vsros_sweep/firesim/curated_noresaddrelu/rvv")
if not os.path.isdir(CURATED):
    CURATED = os.path.join(REPO, "kernels", "rvv")
HAVE_SPIKE = all(os.path.exists(p) for p in (CROSS + "gcc", SPIKE, PK))

MOCK_POOL = r"""
#include <stddef.h>
#include <stdint.h>
typedef void *modelblaster_pool_t;
static long mock_calls;
static unsigned mock_late, mock_window;
static size_t modelblaster_pool_get_threads_count(modelblaster_pool_t p) { return (size_t)(uintptr_t)p; }
static void modelblaster_pool_parallelize_1d(modelblaster_pool_t p, void (*fn)(void *, size_t),
                                             void *ctx, size_t n, int flags) {
    (void)p; (void)flags; mock_calls++;
    for (size_t i = n; i-- > 0;) fn(ctx, i);
}
static void modelblaster_pool_note_late_pack(void) { if (mock_window) mock_late++; }
static unsigned modelblaster_pool_late_packs(void) { return mock_late; }
static void modelblaster_pool_set_run_window(int o) { mock_window = (unsigned)o; }
#define MB_TEST_POOL(T) ((modelblaster_pool_t)(uintptr_t)(T))
"""

REAL_POOL = r"""
#include "modelblaster_pool.h"
static modelblaster_pool_t real_pools_[5];
static modelblaster_pool_t mb_test_pool_(int T) {
    if (!real_pools_[T]) real_pools_[T] = modelblaster_pool_create(T);
    if (!real_pools_[T]) { printf("FATAL pool create %d\n", T); exit(3); }
    return real_pools_[T];
}
#define MB_TEST_POOL(T) mb_test_pool_(T)
"""

# IHWOC kernels for the host: unpack (IC,KH,KW,OC) -> OIHW, run the reference.
HOST_IHWOC = r"""
#include <stdlib.h>
static int8_t *mb_unpack_(const int8_t *w, int OC, int IC, int KH, int KW) {
    int8_t *o = malloc((size_t)OC * IC * KH * KW);
    for (int oc = 0; oc < OC; oc++) for (int ic = 0; ic < IC; ic++)
        for (int kh = 0; kh < KH; kh++) for (int kw = 0; kw < KW; kw++)
            o[((oc * IC + ic) * KH + kh) * KW + kw] = w[((ic * KH + kh) * KW + kw) * OC + oc];
    return o;
}
void kernel_conv2d_s8_t(const int8_t *in, const int8_t *w, const int32_t *b, int8_t *out,
    int N, int IC, int IH, int IW, int OC, int KH, int KW, int SH, int SW, int PH, int PW,
    int io, int fo, int oo, int om, int os, int amin, int amax) {
    int8_t *u = mb_unpack_(w, OC, IC, KH, KW);
    kernel_conv2d_s8_ref(in, u, b, out, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                         io, fo, oo, om, os, amin, amax);
    free(u);
}
void kernel_conv2d_s8_pc_t(const int8_t *in, const int8_t *w, const int32_t *b, int8_t *out,
    int N, int IC, int IH, int IW, int OC, int KH, int KW, int SH, int SW, int PH, int PW,
    int io, int fo, int oo, const int32_t *om, const int32_t *os, int amin, int amax) {
    int8_t *u = mb_unpack_(w, OC, IC, KH, KW);
    kernel_conv2d_s8_pc_ref(in, u, b, out, N, IC, IH, IW, OC, KH, KW, SH, SW, PH, PW,
                            io, fo, oo, om, os, amin, amax);
    free(u);
}
"""


def _wrappers(include_pool: str) -> str:
    from modelblaster.pipeline.generate_skeleton import _emit_parallel_wrappers
    w = _emit_parallel_wrappers("t", {"conv2d_s8", "conv2d_s8_pc"}, "rvv")
    assert "mb_ihwoc_shards_t(" in w and "parallel_conv2d_s8_pc_fn" in w
    return w.replace('#include "modelblaster_pool.h"', include_pool)


def _sh(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"{' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout


@unittest.skipUnless(CC, "no host C compiler")
class IhwocPoolHost(unittest.TestCase):

    def _run(self, pool_text: str, real: bool):
        from modelblaster.pipeline.reference_kernels import KERNEL_SPECS
        ref = (re.sub(r"\bkernel_conv2d_s8\b", "kernel_conv2d_s8_ref",
                      KERNEL_SPECS["conv2d_s8"].reference_impl) + "\n" +
               re.sub(r"\bkernel_conv2d_s8_pc\b", "kernel_conv2d_s8_pc_ref",
                      KERNEL_SPECS["conv2d_s8_pc"].reference_impl))
        main = open(os.path.join(HERE, "a28", "ihwoc_pool_main.c")).read()
        head, _, body = main.partition("static unsigned long long rs_")
        src = ("#include <stdint.h>\n#include <stddef.h>\n#include <stdio.h>\n#include <stdlib.h>\n"
               "#define MODELBLASTER_USE_POOL 1\n" + ref + HOST_IHWOC + pool_text +
               _wrappers("") + head + "static unsigned long long rs_" + body)
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "t.c"), "w").write(src)
            inc = ["-I", os.path.join(HERE, "a28"), "-I", os.path.join(REPO, "runtime"),
                   "-I", os.path.join(REPO, "runtime", "modelblaster_pool")]
            objs = [os.path.join(d, "t.o")]
            _sh([CC, "-O1", "-DMB_IHWOC_POOL_TEST", *inc, "-c", "-o", objs[0],
                 os.path.join(d, "t.c")])
            if real:   # the real pool, built as the hosted-POSIX port
                objs.append(os.path.join(d, "pool.o"))
                _sh([CC, "-O1", "-DMB_PLATFORM_POSIX", "-D_GNU_SOURCE", *inc, "-c", "-o", objs[1],
                     os.path.join(REPO, "runtime", "modelblaster_pool", "modelblaster_pool.c")])
                objs.append(os.path.join(d, "place.o"))
                _sh([CC, "-O1", "-DMB_PLATFORM_POSIX", "-D_GNU_SOURCE", *inc, "-c", "-o", objs[2],
                     os.path.join(REPO, "runtime", "mb_placement.c")])
            _sh([CC, "-o", os.path.join(d, "t"), *objs, "-lpthread"])
            r = subprocess.run([os.path.join(d, "t")], capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-2000:])
        self.assertRegex(r.stdout, r"RESULT cases=\d+ mismatches=0 total=\d+ late_ok=1")
        return r.stdout

    def test_real_pool_threads(self):
        print(self._run(REAL_POOL, real=True).strip().splitlines()[-1])

    def test_mock_pool_reverse_order(self):
        print(self._run(MOCK_POOL, real=False).strip().splitlines()[-1])

    def test_non_rvv_backends_keep_no_pool_path(self):
        from modelblaster.pipeline.generate_skeleton import _emit_parallel_wrappers
        for be in ("gemmini_q31", "ime_k3_a100"):
            w = _emit_parallel_wrappers("t", {"conv2d_s8_pc"}, be)
            self.assertNotIn("mb_ihwoc_shards_t(", w, be)


@unittest.skipUnless(HAVE_SPIKE, "RISC-V GCC / spike / pk not found")
class IhwocPoolSpike(unittest.TestCase):

    def _run(self, vlen: int):
        kern = []
        for fn, op in (("rvv_conv2d_s8_rvv_vsmul_vnclip.c", "conv2d_s8"),
                       ("rvv_conv2d_s8_pc_rvv_vsmul_vnclip_pc.c", "conv2d_s8_pc")):
            src = open(os.path.join(CURATED, fn)).read()
            kern.append(re.sub(r"\bkernel_" + op + r"\b", f"kernel_{op}_t", src))
        main = open(os.path.join(HERE, "a28", "ihwoc_pool_main.c")).read()
        decl = ("#include <stdint.h>\n#include <stddef.h>\n#include <stdio.h>\n#include <stdlib.h>\n"
                "#define MODELBLASTER_USE_POOL 1\n"
                "void kernel_conv2d_s8_t(const int8_t*, const int8_t*, const int32_t*, int8_t*, int, int, int, int,"
                " int, int, int, int, int, int, int, int, int, int, int, int, int, int);\n"
                "void kernel_conv2d_s8_pc_t(const int8_t*, const int8_t*, const int32_t*, int8_t*, int, int, int,"
                " int, int, int, int, int, int, int, int, int, int, int, const int32_t*, const int32_t*, int, int);\n")
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "k.c"), "w").write("\n".join(kern))
            open(os.path.join(d, "m.c"), "w").write(decl + MOCK_POOL + _wrappers("") + main)
            cc = CROSS + "gcc"
            mv = f"-march=rv64gcv_zvl{vlen}b"
            _sh([cc, "-O2", mv, "-mabi=lp64d", "-c", "k.c", "-o", "k.o"], cwd=d)
            _sh([cc, "-O2", "-march=rv64gc", "-mabi=lp64d", "-DMB_IHWOC_POOL_TEST",
                 "-I", os.path.join(HERE, "a28"), "-c", "m.c", "-o", "m.o"], cwd=d)
            _sh([cc, "-static", "m.o", "k.o", "-o", "t.elf", "-lpthread"], cwd=d)
            out = _sh([SPIKE, f"--isa=rv64gcv_zicntr_zihpm_zba_zbb_zbs_zvl{vlen}b", PK, "t.elf"], cwd=d)
        self.assertRegex(out, r"RESULT cases=\d+ mismatches=0 total=\d+ late_ok=1", out[-3000:])
        return out

    def test_vlen256(self):   # FireSim Saturn V256D128
        print(self._run(256).strip().splitlines()[-1])

    def test_vlen128(self):
        print(self._run(128).strip().splitlines()[-1])


if __name__ == "__main__":
    unittest.main()
