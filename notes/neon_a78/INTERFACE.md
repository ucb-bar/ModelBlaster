# NEON (Cortex-A78C / A55) kernels: interface for the XPU-RT runtime

Branch `neon-a78` (from k3-kernopt7 a29dd1b7). Files: `harness_k3ir/src/kern_neon.c` (all NEON kernels and graph passes),
`harness_k3ir/src/neon_stub.c` (K3-only flags the shared core references), `make arm` in `harness_k3ir/`.

## Why k3-kernopt7 and not the XPU-RT pin
The XPU-RT pin's CPU path is the generated per-model C walker (harness_xpurt, generate_skeleton.py). The K3 work moved to
the `k3ir` plan interpreter (plan / wblob / cblob from `pack_ir.py`), which carries the int8_mixed and fp16/mixed IRs of
all five workloads, the reference kernels that define the numerics contract (`kern_ref.c`, `--check`), the multi-model
walker (`k3mm.c`, the XPU-RT runtime on the K3) and the K3 plans the comparison needs. The NEON backend is a third
kernel family of that runtime, so the same plans run on the K3 and on the VENTUNO Q.

## The kernel kind
Same shape as the K3 backends (kern_opt.c / kern_f16.c / kern_attn.c); nothing in the dispatch changes:

| entry point (k3ir.h) | role |
|---|---|
| `--backend neon` (`a78`, `a55` aliases) | `k3_backend = BK_NEON` |
| `int k3_opt_prepare(g, op)` / `void k3_opt_run(g, op)` | ops whose float operands are fp32 (impl 1); 0 = reference fallback |
| `int k3_f16_prepare(g, op)` / `void k3_f16_run(g, op)` | ops with binary16 storage (impl 5) |
| `int k3_f16_exact_kind(kind)` | kinds `--check` compares byte for byte |
| `int k3_attn_fuse(g)` / `void k3_attn_run(g, op)` (`--attn 1|3|5`) | fused attention: impl 3 on the chain's last op, impl 2 on the others |
| `int k3_neon_fuse(g)` (always, `--neon-fuse 0` off) | im2col -> quantize_rows_s8 -> int8 GEMM: producers impl 2 + `nfused = 1`, the GEMM's pack phase computes them |

Prepare-time state lives in `op->prep.wpack` (packed weights, per-op activation scratch). Graph passes run in
`prepare_tag` (k3ir.c) after the per-op prepares; k3mm's per-kind graph copies get their own prepared state.

## Threads and placement (the runtime owns them)
Kernels split work only through `k3_parallel(n, grain, fn, ctx)`: the k3ir pool of the calling thread (`--cpus`, pinned
by `mb_place_current_thread`) or, under k3mm, the calling thread's team (`k3_cur_team`). Dynamic dispatch (`--pool 0`, the
default) is the right mode on this SoC: cpu0-1 run at 2.11 GHz and cpu2-3 at 2.36 GHz (static split loses 5-15 %). The
micro-kernel is chosen per thread from the CPU it runs on (MIDR part 0xd05 = Cortex-A55 -> `kern_8x12_a55` / `sk_8x12_a55`;
`--neon-kern 0|1` forces one), so one prepared graph runs on either cluster and a team may span both. Packed layouts do
not depend on the core kind (unlike the K3, where the A100 / X100 tile shapes differ).

Thread safety: one graph instance must not run on two teams at once (per-op scratch); the binary16 LUT cache is mutex
protected. No global mutable state otherwise.

## Numerics contract
- Byte-identical to `kern_ref.c` (verified by `--check`, 0 mismatches on all five models, both clusters): int8 GEMMs
  (sdot, int32 accumulation, the reference fp64 dequantisation, bias add in fp32, one RNE rounding to binary16), fused
  im2col + quantize, quantize_rows_s8 (FCVTAS = roundf), im2col, copies, casts, add / mul / mul_scalar / relu / ewise2 /
  ewise_scalar, rope_half, maxpool, layer_norm (fp64 sums), binary16 unary transcendental ops (65536-entry tables built
  with the reference's libm calls).
- fp32 islands, not bit-exact (as on the K3): softmax and fused attention (vector exp, FMA GEMM tiles), rms_norm,
  silu_mul, bmm / matmul / sdpa / conv / conv_transpose (fp32 FMA GEMM).
- Opt-in numerics: `--attn 3` (int8 attention, 8-bit P), `--epi-f32 1` (fp32 GEMM epilogue).
- Outside the contract: NaN / Inf activation rows in quantize (reference -127 / NaN handling not reproduced).

## Build / run
```
make -C harness_k3ir arm            # garden: aarch64-linux-gnu-gcc-10 (static glibc) + clang 18 for kern_neon.c
k3ir run P.plan P.wblob P.cblob --in X.bin --backend neon --cpus 0-3 [--attn 1] [--check] [--prof]
k3ir ddpm|chunk|bench|mm ...        # as on the K3
```
