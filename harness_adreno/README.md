# harness_adreno: ModelBlaster IR runtime on the Adreno GPU (OpenCL)

`aocl` executes the plans that `harness_k3ir/pack_ir.py` writes (the same `plan` / `wblob` / `cblob` files the K3
runtime runs) on a Qualcomm Adreno GPU through the vendor OpenCL driver (QCS8275 / Adreno 623, kgsl + Qualcomm
OpenCL 3.0, compiler E031). Same IR, same packed plans, same inputs and the same numerics gates as the K3, so the
two are directly comparable.

## Structure (mirrors harness_k3ir)

| piece | file | K3 counterpart |
|---|---|---|
| plan loader, tensors | `src/aocl_rt.c` (`aocl_load`): every `TK_BUF` tensor is its own coarse-grained SVM allocation, aliases are pointer arithmetic, weights / consts uploaded once | `k3ir.c load_graph` |
| kernel table | `src/aocl_kern.c` (`aocl_kern_prepare`): one prepare function per op kind; picks the kernel variant (program defines from the op's tensor dtypes), packs weights, **sets every kernel argument once**, records the NDRanges. Returning 0 leaves the op to the CPU | `k3_opt_prepare` / `k3_f16_prepare` |
| dispatch | `aocl_enqueue_ops(g, i0, i1)`: only `clEnqueueNDRangeKernel` on the recorded kernels (in-order queue, no events unless profiling); optional whole-graph replay through `cl_qcom_recordable_queues` (`AOCL_REC=1`) | `k3x_run_ops` |
| CPU fallback / numerics model | `harness_k3ir/src/kern_ref.c` (`k3_ref_run`) on mapped SVM | same file |
| kernels | `src/kernels.cl`, one program per `//@@` section, built per (section, defines) and cached as device binaries in `~/.cache/aocl` | `kern_opt.c`, `kern_f16.c` |
| CLI | `src/aocl_main.c`: `run`, `feed`, `ddpm`, `chunk` with k3ir's inputs and RESULT lines | `k3ir.c cmd_*` |
| runtime interface | `src/xk_aocl.h` (+ `build/libaocl.a`) | `xk_qnn.h` in the ventuno-xpurt branch |

Numerics: fp16 storage, fp32 math, one round-to-nearest-even per stored binary16 value (ModelBlaster's `_f16`
contract = kern_ref.c); the int8 kinds are bit-exact integer GEMMs with the reference's dequantisation.

## Build and run (on the board)

```
make                                   # build/aocl, build/libaocl.a
OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd \
  build/aocl run  P.plan P.wblob P.cblob --in in.bin --iters 20 [--out out.bin] [--prof]
  build/aocl feed P.plan P.wblob P.cblob --feed step.feed --dump out.dump      # isolation gate input
  build/aocl ddpm ... ; build/aocl chunk ...                                   # as k3ir
```
`tools/sync.sh` copies the sources to the VENTUNO Q and builds there (under `vq_lock.sh`); `tools/r.sh MODEL BUILD
TAG KIND` runs one measurement (`lat`, `acc`, `prof`, `feed`). Environment: `AOCL_PROF=1`, `AOCL_REC=1`,
`AOCL_CPU_KINDS=hex` (force kinds onto the CPU), `AOCL_CONV=i` (im2col-image conv), `AOCL_NOGEMM8`, `AOCL_NOCONVH`,
`AOCL_NOBMM2`, `AOCL_SDPA_NAIVE`, `AOCL_CL_OPTS`, `AOCL_CACHE`, `AOCL_VERBOSE`; pass 2: `AOCL_CONV=h` (convh instead of
im2col8 + convg), `AOCL_I2C_MB` (im2col scratch, default 96), `AOCL_NOBMMI`, `AOCL_SPLITK=1`, `AOCL_NOCOAL=1` (drop
`-qcom-enable-aggressive-coalescing`), `AOCL_SHAPES=1` (PROFSHAPE lines with `--prof`); pass 3: `AOCL_CNN=1` (fused CNN
path, below), `AOCL_CPU_UPS=1` (upsample_nearest back on the CPU), `AOCL_KINFO=1` (per-kernel private memory and
work-group limit at kernel creation), `AOCL_ANYDEV=1` (any OpenCL device type: functional checks on a CPU OpenCL such
as PoCL 7.2, which has cl_khr_fp16 but no image views of buffers, so the CNN path reads buffers there).

## Kernels

| op kinds | kernel | notes |
|---|---|---|
| linear, matmul (constant B) | `gemm8` | W packed into an RGBA-float image holding 8 halves per texel (texel (n/8, k)); A read 8 k at a time; 4 x 8 outputs per work-item, fp32 accumulators, work-group 8 x 16. K > 16384 folds the image. |
| linear with M <= 4 | `gemv` | split-K over a work-group, bandwidth-bound |
| conv2d (N = 1, IC >= 3) | `nchw2nhwc` + `im2col8` + `convg` | pass 2: im2col of the zero-bordered NHWC copy into a shared scratch, then gemm8's 512-B loop with an NCHW epilogue (convh, the implicit GEMM, needs 544-592 B of registers = 2 instead of 3 resident waves: 70-83 vs 134 GFLOP/s; `AOCL_CONV=h`), weights in the gemm8 image layout; `AOCL_CONV=i`: im2col written as an image + gemm8 with roles swapped (output NCHW directly) |
| bmm_strided (k-contiguous A) | `bmm2` | NT (q k^T: 4 x 4 dot products) / NN (p v: 4 x 8) |
| sdpa | `bmm2` / `bmmi` (bpack + bg8, products >= 20 MFLOP) + scaled `softmax` + same | fp32 scores / probabilities in a scratch buffer (the naive one-kernel version: `AOCL_SDPA_NAIVE=1`) |
| quantize_rows_s8 | `quant` | bit-exact: FP_CONTRACT off, correctly rounded division by residual checks (the driver rejects `-cl-fp32-correctly-rounded-divide-sqrt`) |
| linear_dq_s8 / linear3_dq_s8 / linear_dq_add_s8 | `lins8` | `qcom_dot8_acc` (s8 x u8): weights stored as w + 128, corrected by 128 x rowsum(a); dequantisation emulates the reference's double product with error-free fp32 products; weights in an RGBA-uint32 image, 16 k per step, exact int32 sums to a scratch and a separate `dqepi` kernel (an inline epilogue was 2-8x slower) |
| softmax, layer_norm, rms_norm | row kernels | one work-group per row, local-memory reductions |
| elementwise, casts, copies, rope, im2col, maxpool, conv_transpose2d | simple kernels | |
| upsample_nearest | `ups` | pass 3 (was the CPU reference) |
| anything else | CPU reference | `AOCL_PREPARE ... cpu_kinds=` lists them |

Lessons from tuning (tools/gbench.c + tools/gk.cl, all on the A623): see the exhaustion log in the VENTUNO
REPORT.md section 12; the main ones: buffer loads, not ALUs, bound every GEMM variant (the same kernel without loads
reaches 334 GFLOP/s of the 375 peak); 8-halves texels (16-byte image reads) beat 4-halves texels and buffers; any
private array in a kernel (even an epilogue's `float t[8]`) spills and costs up to 1.7x; 8-row tiles, local-memory
A tiles and A as an image were slower.

## Fused CNN path (pass 3, `AOCL_CNN=1`, `src/aocl_cnn.c`, kernels.cl section `cnn`)

For a plan made only of conv2d / silu / add / catn / maxpool2d / upsample_nearest plus the fp32 input cast and the fp32
output casts (YOLOv8n; any other op kind leaves the graph to the per-op path), prepare re-plans the whole graph:
activations move into arenas (one buffer per activation width, 8-channel blocks as 16-byte texels, read through
`cl_khr_image2d_from_buffer` views), conv2d becomes one direct-convolution kernel (`cconv`, no NHWC copy / im2col) with
bias, the following SiLU and a following residual add in its epilogue, catn and chunk views are zero-copy (producers
write at their channel offsets), and casts become import / export kernels. YOLOv8n: 151 ops -> 72 launches. Numerics:
fp16 storage with one rounding per fused chain; `AOCL_CNN_HM` 0 (default, fp32 products and sums) / 1 (half `mad`,
half sums) / 2 (half `mad` in chunks of `AOCL_CNN_HCH` = 4 channel blocks, fp32 sums). Tiles: `AOCL_CNN_TP` (pixels per
work-item, default 2), `AOCL_CNN_OCFAST` (default 1), `AOCL_CNN_LWS` (64), `AOCL_CNN_BUF=1` (buffer reads instead of
the image views).

A623 findings (YOLOv8n sweeps; the slower variants are in commit 8b8cf914): half `mad` in conv-like patterns (varying
operands, 4-16 accumulators; ckc.cl probes) runs at 350-430 GFLOP/s, the fp32 FMA rate (ck.cl a_f16x8's 785 has a
loop-invariant multiplier and addend), so fp16 math saves registers and conversions, not half the ALU time; the kernel is bound by texture fetches (8 weight texels per 8-channel block); TP >= 3, weights in local memory /
buffers / vload16 / sub-group broadcasts, software pipelining, dual accumulators, split K with a local reduction,
channel-outer loops and a full-wave sub-group size were all slower than TP 2 with OC-fast work-items.

## Runtime interface (XPU-RT)

`xk_aocl.h`: `xk_aocl_open`, `xk_aocl_load(plan, wblob, cblob, tag)` (load + prepare), IO by index
(`xk_aocl_set_input` / `xk_aocl_get_output`, sizes from `xk_aocl_io_bytes`), `xk_aocl_exec(g)` (whole graph) and
`xk_aocl_exec_ops(g, i0, i1)` (op range: the walker's `U_OP` unit, so tables preempt at op boundaries), all
blocking like `xk_qnn_exec`. The walker runs them on its GPU proxy hart (hart 18, kind G). `libaocl.a` leaves out
`kern_ref.c` and makes `k3_kind_names` weak, so it links into `k3ir_vq` next to the walker's own copies
(`-lOpenCL`). One OpenCL context / in-order queue per process: one proxy thread issues all GPU units.
