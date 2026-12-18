# Comment archive

Original multi-line comments removed or condensed when comments were cut to at most two lines. Generated mechanically from the pre-edit file copies; each entry names the original line and the code line it preceded. Process later.

58 blocks.

### `examples/dronet/int8/bake_bn_int.py`  (2 blocks)

**original line 2, before `import sys, os, re, json`**

```
"""Dronet-scoped post-generation bake of integer batchnorm params.

TACIT showed the three dronet BN layers spend ~2.2% of the inference in the
one-time per-channel float->fixed setup (soft-float on the misa.F=0 core). Those
scale/bias/scale_in/scale_out are compile-time constants, so this script does the
whole float->fixed decomposition ONCE in Python (bit-identical float32 math to
gemmini_q31_rvv_batchnorm2d_s8_direct.c) and bakes int32 Mc[], int32 Bc[], int8
S[] per BN node, swapping in the zero-float `_iq` kernel.

Scope: patches ONLY the generated dronet files (kernels.c/weights.c/weights.h/
model.c/kernels.h). It does NOT touch the shared ModelBlaster pipeline, so no
other model is affected. Idempotent. Run after generate_skeleton (i.e. after the
normal gen for the hetero build), before `west build`.

Bit-exactness: `direct` computes the SAME Mc/Bc/S at runtime and applies the
SAME acc=x*Mc+Bc; round_half_away(acc>>S). Baking the identical constants leaves
the output byte-identical (validated on FPGA: max_abs_err=0).

Usage: python bake_bn_int.py <generated/hetero dir>
"""
```

**original line 83, before `pat = re.compile(`**

```
        # rewrite this node's dispatch call in model.c:
        # kernel_batchnorm2d_s8_dronet(IN, dronet_<node>_scale_..., dronet_<node>_bias_fused_..., OUT, N,C,H,W, Sin f, Sout f, MIN, MAX)
        #   -> kernel_batchnorm2d_s8_dronet(IN, dronet_<node>_Mc, _Bc, _S, OUT, N,C,H,W, MIN, MAX)
```


### `examples/vint/compare_waypoints.py`  (1 blocks)

**original line 138, before `io = np.load(Path(args.ir_dir) / "io.npz")`**

```
    # ---- (2) int8 representation ceiling ---------------------------------
    # io.npz["output"] is the captured tensor (PyTorch fp32 at linear_24,
    # which is the pre-tail intermediate), passed through our composite
    # kernel's numpy oracle to apply cumsum + normalize. So this is the
    # "perfect int8 forward" upper bound on accuracy.
```


### `examples/vint/inspect_intermediates.py`  (1 blocks)

**original line 124, before `scale = spike_blocks[nm]["scale"]`**

```
        # Reference: PyTorch fp32 values. But the spike returns values
        # at the int8 representation's scale — so we compare apples to
        # apples by also quantize+dequant the fp32 reference at the
        # same scale (the "int8 ceiling" at this tensor).
```


### `extensions/rocket_mul_eo.py`  (1 blocks)

**original line 1, before `from __future__ import annotations`**

```
"""Rocket iterative-multiplier early-out linear_q: algorithm linear_q/rocket_mul_eo, pin_only.
Enable with MODELBLASTER_EXTENSIONS=<repo>/extensions/rocket_mul_eo.py and pin with --pin-algorithm linear_q=rocket_mul_eo.
The kernel is kernels/scalar/scalar_linear_q_rocket_mul_eo.c."""
```


### `harness_conv0_lo/src/main.c`  (1 blocks)

**original line 4, before `#include <stdint.h>`**

```
/*
 * Load-once conv0 validation microbench.
 *
 * Exercises the REAL DroNet grayscale conv0 + fused maxpool1:
 *   conv : N=1, IC=1, 112x112 -> 56x56, OC=32, 3x3 stride-2 pad-1
 *   pool : 3x3 stride-2 pad-0  (overlapping) -> 27x27x32
 *   requant: Q0.31 folded scale, mult=1118622017 shift=7, clamp [-128,127]
 * (params lifted verbatim from generated_gray_fusedpool/hetero_tiled model.c).
 *
 * Three ways, all NHWC in / NHWC pooled out, checked against a scalar golden:
 *   A) tiled_conv_auto with the HW pool tail  == the CURRENT fused conv0 path
 *   E) mb_conv2d_pool_loadonce_s8             == the load-once kernel under test
 * Prints per-path wall cycles + Gemmini EX/LD/ST/ALL3 perf-counter deltas, and
 *   errA  = A vs scalar golden
 *   errE  = E vs scalar golden
 *   errAE = E vs A   (the bit-exact gate: must be 0)
 */
```


### `harness_gemmini_mm_sanity/src/main.c`  (2 blocks)

**original line 1, before `#include <stdint.h>`**

```
/*
 * Minimal standalone gemmini int32-accumulate sanity test for hart1 of the
 * real riskybird v3 KU040 board (RocketKU040DroneDualConfig,
 * Q31Ws32x32AccGemminiConfig, DIM=32). NOT DroNet -- isolates whether the
 * gemmini systolic array's raw int32 MAC accumulate is correct on this
 * silicon at all, independent of any Q0.31 requant/mvout-scale path
 * (variant A's requant is deterministic and was already spike-bit-exact,
 * so a real-board mismatch there means the ACCUMULATOR itself is wrong).
 *
 * Uses tiled_matmul_auto(..., full_C=true, ...) -- the same high-level
 * gemmini entry point modelblaster's linear_s8/conv2d_s8 bit-exact
 * kernels already call (kernels/gemmini_q31/gemmini_q31_linear_s8_
 * gemmini_tiled_matmul.c) -- with full_C=true so gemmini drains the RAW
 * int32 accumulator with NO scale/round/clamp anywhere in the path. That
 * raw int32 C is compared element-by-element against a CPU int32
 * reference of the SAME known int8 A/B, computed with the identical
 * transpose_B=true convention (weight physically [N,K], gemmini reads it
 * as logical [K,N]).
 *
 * Two sizes, one ELF:
 *   (a) single-tile 32x32x32  (== DIM) -- no gemmini-side tiling/
 *       double-buffering at all; a fail here means basic compute/config
 *       is wrong (DIM/sp/acc/dataflow/mvin-scale mismatch vs the real
 *       bitstream).
 *   (b) multi-tile 128x128x128 (4x4x4 tiles of 32) -- forces the tiled_
 *       matmul_auto scratchpad + double-buffering path (the same class
 *       of path spike's "LOOP_WS bounds too large" aborted on post-BN-
 *       bake). A fail here with (a) passing points at tiling/scratchpad
 *       overflow specifically, not basic array compute.
 *
 * Console line format (one per test):
 *   GEMMINI_MM_INT32 size=<M>x<K>x<N> max_abs_err=<n> PASS|FAIL
 * followed by a handful of "  sample[i]: gemmini=<v> cpu=<v>" lines.
 */
```

**original line 97, before `tiled_matmul_auto(`**

```
    /* full_C=true: raw int32 accumulator out, no scale/round/clamp.
     * D=NULL (no bias). transpose_A=false, transpose_B=true (Bt is
     * physically [N,K], gemmini reads it as logical [K,N]) -- same
     * convention as gemmini_q31_linear_s8_gemmini_tiled_matmul.c. */
```


### `models/dronet_arch.py`  (2 blocks)

**original line 1, before `import numpy as np`**

```
"""DroNet model definition (PyTorch).

Vendored from the top-level repo's qnn_models/dronet.py (the original DroNet
with its SMALL flag parameterized), so this
submodule doesn't depend on a specific parent-repo layout to find its own
model architecture. Keep in sync if the upstream copy changes.
"""
```

**original line 46, before `_was_training = self.training`**

```
        # Flatten width FOLLOWS THE INPUT GEOMETRY. It used to be hardcoded
        # (2048 for `small`), which silently pinned DroNet to a 112x112 input:
        # every other resolution built a model whose head could not accept its
        # own trunk output --
        #   RuntimeError: mat1 and mat2 shapes cannot be multiplied
        #                 (1x1152 and 2048x1)
        # Probing the trunk gives the correct width for ANY img_dims and
        # reproduces 2048 exactly at the default, so the trained checkpoint
        # still loads unchanged.
```


### `models/dronet.py`  (5 blocks)

**original line 1, before `from __future__ import annotations`**

```
"""DroNet model wrapper for the modelblaster flow.

Sources the canonical PyTorch class from the vendored dronet_arch.py (see
that module's docstring) and loads the latest trained checkpoint by
default. The trained config is:

    img_dims = (112, 112)   img_channels = 3   small = True
    -> linear_in = 2048 (after the conv/pool stack).

Both 128×128×1 (the original demo) and 112×112×3 (the trained config) yield
linear_in=2048 with small=True; we follow the trained config so the loaded
weights match.

Override the checkpoint path via MODELBLASTER_DRONET_CKPT. For a scaled or
grayscale geometry (see below) the checkpoint is only read when that variable
names one, and it must then match the geometry exactly.

MODELBLASTER_DRONET_CALIB=<file.npy> supplies real int8 PTQ calibration frames
(float32 NCHW, N x C x H x W, matching the geometry): get_sample_input() returns
its first frame and get_calibration_samples(n) evenly spaced frames from it,
which extract_graph uses with --num-calibration n.
"""
```

**original line 40, before `_IMG_CHANNELS = int(os.environ.get("MODELBLASTER_DRONET_CHANNELS", "3"))`**

```
# Trained config: 3-channel input at 112x112.
#
# MODELBLASTER_DRONET_INPUT rescales the input for SCALED VARIANTS used in
# scheduling / performance studies, and MODELBLASTER_DRONET_CHANNELS selects
# the input channel count for GRAYSCALE variants (default 3 = the trained RGB
# config, unchanged). Neither fits the default checkpoint, so such a geometry
# loads a checkpoint only when MODELBLASTER_DRONET_CKPT names one trained for
# it (strictly: every key and shape must match, see _load_matched_checkpoint),
# and is otherwise left at its seeded random init. The golden is generated
# from whichever weights the model holds, so bit-exactness checks either way,
# but a random-init variant's predictions are meaningless: never quote one as
# an accuracy result.
```

**original line 60, before `if not os.path.isfile(ckpt_path):`**

```
    """Load a checkpoint trained for THIS geometry into m, or raise.

    Used for scaled / grayscale variants, which are otherwise left at seeded
    random init. A checkpoint was explicitly asked for, so every key and every
    shape must match: no partial load, and never a silent fall back to random
    weights (the committed grayscale model once shipped random weights that
    way, see the note above).
    """
```

**original line 120, before `non_linear2 = [k for k in missing if not k.startswith("linear2.")]`**

```
        # The trained checkpoint only has the steering head trained; linear2
        # (collision) is at random init in the checkpoint AND in our freshly
        # built model. They might differ — that's fine for steering inference,
        # but warn if other keys are missing.
```

**original line 168, before `import numpy as np  # noqa: PLC0415`**

```
        """`n` evenly spaced MODELBLASTER_DRONET_CALIB frames, each a
        [1, C, H, W] tensor; the first (frame 0) is the io.npz golden anchor.
        Defined only when the variable is set, so without it
        --num-calibration keeps its old single-sample fallback."""
```


### `models/dronet_stack3.py`  (7 blocks)

**original line 1, before `from __future__ import annotations`**

```
"""Temporal (FRAME-STACKED, N=3) DroNet wrapper for the modelblaster flow.

Sources the canonical PyTorch class from the vendored dronet_arch.py (see that
module's docstring) and loads the trained TEMPORAL checkpoint by default. The
temporal DroNet stacks N=3 consecutive HM01B0 (Himax) grayscale frames as N
input channels (conv0 depth 1 -> 3); everything downstream is the SAME
DronetTorch arch, so it stays in the int8-Gemmini envelope with zero new
operators. Trained config:

    img_dims = (112, 112)   img_channels = 3   output_dim = 1   small = True
    -> conv_modules.0 weight [32, 3, 3, 3], linear_in = 2048.

Override the checkpoint path via MODELBLASTER_DRONET_STACK3_CKPT, and the Himax
(PULP-DroNet v3) dataset root (for calibration / the golden anchor) via
MODELBLASTER_DRONET_STACK3_DATA.

The frame-stacking, partition split, grayscale load and normalization below
mirror the temporal trainer (dronet_temporal/train_stack.py) and its faithful
int8 eval (dronet_temporal/eval_stack.py) EXACTLY, so get_calibration_samples
produces tensors byte-identical in preprocessing to what the model was trained
on (deploy / eval path: no random crop or hflip augmentation).
"""
```

**original line 48, before `_DATA_ROOT = os.environ.get("MODELBLASTER_DRONET_STACK3_DATA", "")`**

```
# Himax PULP-DroNet v3 dataset root (the copy the temporal checkpoint was
# trained/evaluated against). There is no default: set
# MODELBLASTER_DRONET_STACK3_DATA to any PULP-DroNet v3 layout
# (directories each containing labels_partitioned.csv + images/).
```

**original line 54, before `_STACKS_CACHE: dict[str, list] = {}`**

```
# Cache the leakage-free stack lists per partition so repeated calls
# (get_sample_input + get_calibration_samples) don't rescan the whole dataset.
# Caching the (paths, label) list does not change the produced tensors.
```

**original line 112, before `if partition in _STACKS_CACHE:`**

```
    """Leakage-free N-frame stacks for one official partition. Mirrors
    train_stack.py / eval_stack.py build(): frames time-ordered by int(filename)
    within an acquisition, stack for target i = [i-(N-1) .. i] (oldest->newest),
    all N frames must share the target's partition, never across acquisition
    boundaries; drop huge-int filenames. Returns [(tuple_of_N_paths, yaw_norm)].
    """
```

**original line 159, before `import numpy as np  # noqa: PLC0415`**

```
    """`n` real stacked TRAIN frames, each a [1, 3, 112, 112] tensor,
    preprocessed identically to the temporal trainer's eval path. Indices are
    evenly spaced (np.linspace) over the train split -- the same selection
    eval_stack.py used, so index 0 (== the golden anchor) is train stack 0."""
```

**original line 174, before `try:`**

```
    """One real stacked TRAIN frame, NCHW [1, 3, 112, 112] in [0, 1].

    Real stacked input makes a meaningful io.npz golden even at
    --num-calibration 1. A synthetic fallback requires explicit
    MODELBLASTER_DRONET_STACK3_ALLOW_SYNTHETIC=1 (with a warning); with --num-calibration > 1
    the golden anchor is get_calibration_samples()[0] anyway."""
```

**original line 193, before `return _train_tensors(n)`**

```
    """`n` real stacked TRAIN frames for int8 PTQ activation calibration,
    preprocessed IDENTICALLY to the temporal trainer's eval path (grayscale,
    112x112 BILINEAR, ToTensor [0,1], N=3 stacked oldest->newest).

    Each sample is a [1, 3, 112, 112] tensor; the first becomes the io.npz
    golden anchor. More samples widen the per-tensor activation ranges so the
    int8 scales reflect the true distribution (not a single frame)."""
```


### `models/gtsrb_arch.py`  (1 blocks)

**original line 1, before `import torch`**

```
"""SignNet model definition (PyTorch) — GTSRB street-sign classifier.

Vendored from the standalone gtsrb_signclf/model.py so this submodule doesn't
depend on a specific parent-repo layout to find its own architecture. Keep in
sync if the upstream copy changes.

Compact standard-conv CNN for GTSRB, envelope-matched to the KU040 Gemmini.
All convs are plain 3x3 (NO depthwise), BN + ReLU, global-avg-pool + FC head.
FX-traceable so modelblaster.pipeline.extract_graph can quantize it faithfully.

SignNetSoftmax is the DEPLOY wrapper: base logits + a softmax head so the int8
flow exercises softmax_s8 (this is the module the standalone eval_int8.py
quantized to reach float 99.0% / int8 98.97%, STOP recall 1.0).
"""
```


### `models/gtsrb.py`  (4 blocks)

**original line 1, before `from __future__ import annotations`**

```
"""SignNet GTSRB street-sign classifier wrapper for the modelblaster flow.

Sources the canonical PyTorch class from the vendored gtsrb_arch.py (see that
module's docstring) and loads the trained GRAYSCALE checkpoint by default. The
deployed graph is SignNetSoftmax(SignNet(...)) — base logits + a softmax head —
so the int8 flow exercises softmax_s8, matching the standalone eval_int8.py
that validated float 99.0% / int8 98.97% (STOP recall 1.0) with the faithful
fold_conv_bn=False extractor.

Deploy config (the io.npz golden anchor + IR shapes):

    in_ch = 1   input_size = 48   n_classes = 43   ->  [1, 1, 48, 48]

Preprocessing MIRRORS the standalone data.py byte-for-byte so float, calib and
deploy paths see identical inputs: Resize((48, 48)), Grayscale(1), ToTensor()
(raw [0, 1], NO mean/std normalization — matches the HM01B0 deploy path of raw
pixels / 255).

Override the checkpoint path via MODELBLASTER_GTSRB_CKPT, and the GTSRB dataset
root (for calibration / the golden anchor) via MODELBLASTER_GTSRB_DATA.
"""
```

**original line 92, before `import numpy as np  # noqa: PLC0415`**

```
    """`n` real GTSRB *train* images, preprocessed like data.py, each as a
    [1, 1, 48, 48] tensor. Indices are evenly spaced (np.linspace) over the
    train split — the same selection eval_int8.py used, so index 0 (== the
    golden anchor) is train image 0."""
```

**original line 106, before `try:`**

```
    """One real GTSRB train frame, NCHW grayscale [1, 1, 48, 48] in [0, 1].

    Real-image input makes a meaningful io.npz golden even at
    --num-calibration 1. Falls back to a deterministic torch.randn only if the
    GTSRB dataset isn't available (with a warning); with --num-calibration > 1
    the golden anchor is get_calibration_samples()[0] anyway."""
```

**original line 123, before `return _train_tensors(n)`**

```
    """`n` real GTSRB train images for int8 PTQ activation calibration,
    preprocessed IDENTICALLY to data.py (grayscale, 48x48, ToTensor [0,1]).

    Each sample is a [1, 1, 48, 48] tensor; the first becomes the io.npz
    golden anchor. More samples widen the per-tensor activation ranges so the
    int8 scales reflect the true distribution (not a single frame)."""
```


### `models/smolvla.py`  (5 blocks)

**original line 1, before `from __future__ import annotations`**

```
"""SmolVLA model wrapper for the modelblaster flow.

Loads ``lerobot/smolvla_base`` through the canonical ``understanding_pi0``
``SmolVLAOneStepNoCacheWrapper`` (one-step action inference, no KV
cache). Two upstream packages are consumed off-tree:

* ``Understanding-PI0`` at ``PI0_ROOT`` / ``UNDERSTANDING_PI0_ROOT``,
  shipping the SmolVLA loader + the no-cache wrapper.
* ``lerobot`` at ``LEROBOT_ROOT`` (default: a sibling checkout at
  ``../lerobot``), shipping the ``SmolVLAPolicy`` class and constant
  names.

Both are pulled in via ``sys.path`` injection rather than as pip
dependencies; the upstream pyproject deps would force diffusers /
accelerate / transformers into every modelblaster venv whether the
caller needs SmolVLA or not. ``HF_HOME`` should point at the same
cache that holds the ``models--lerobot--smolvla_base`` snapshot
(defaults to ``~/.cache/huggingface``); the wrapper does not download
weights itself.

Tracing: SmolVLA can NOT be FX-symbolically-traced — the policy uses
``len()`` on dynamic tensors, list comprehensions over an unknown
number of camera streams, and an HF Transformers model whose internals
are not FX-traceable. The walker that consumes this module must go
through ``pipeline/extract_graph_export.py`` (torch.export), same as
ViNT.

Inputs: ``get_sample_input()`` returns a flat tuple of
``2 * num_cams + 5`` tensors:

    [img_0 … img_{C-1}, mask_0 … mask_{C-1},
     lang_tokens, lang_masks, state, noisy_actions, timestep]

Sized per the published ``smolvla_base`` config: ``num_cams`` is
inferred from the policy's image processor (typically 3 cameras at
256×256), ``prompt_len`` defaults to 8 tokens.

Environment overrides:

* ``MODELBLASTER_SMOLVLA_MODEL_ID``  default ``lerobot/smolvla_base``
* ``MODELBLASTER_SMOLVLA_PROMPT_LEN`` default ``8``
* ``MODELBLASTER_SMOLVLA_IMAGE_HW``   default ``256x256``
* ``MODELBLASTER_SMOLVLA_DEVICE``     default ``cpu`` (export needs CPU)
* ``PI0_ROOT`` / ``UNDERSTANDING_PI0_ROOT`` — Understanding-PI0 repo root
* ``LEROBOT_ROOT`` — lerobot repo root (with src/lerobot inside)
"""
```

**original line 97, before `stubs = (`**

```
    """``lerobot.policies.__init__`` imports
    ``lerobot.policies.groot.*`` whose dataclass surface is currently
    broken (upstream issue). Pre-register empty stub modules so the
    parent ``__init__.py`` succeeds without dragging in the broken
    GR00T tree. Idempotent: only stubs entries that are not already
    real modules."""
```

**original line 136, before `src_layout = lerobot_root / "src"`**

```
    # The lerobot package directory is at <root>/src/lerobot when the
    # repo was checked out with its modern src-layout, or at
    # <root>/lerobot for older layouts.
```

**original line 222, before `_, flat_inputs, _ = _bundle()`**

```
    """Return a flat tuple of ``2 * num_cams + 5`` tensors suitable
    for ``torch.export``. Order matches the wrapper's ``forward``
    contract: image cams, image masks, then lang_tokens / lang_masks /
    state / noisy_actions / timestep."""
```

**original line 231, before `h, w = _image_hw()`**

```
    """Calibration spec for the modelblaster/datasets loader.

    SmolVLA admission is intentionally limited to fp16 (no int8 PTQ)
    in this phase; the spec exists so the extractor still emits the
    declarative metadata that the rest of the pipeline expects. The
    spec describes a single deterministic dummy sample sized per the
    image / prompt env overrides.
    """
```


### `pipeline/lower_lstm_int.py`  (1 blocks)

**original line 2, before `from __future__ import annotations`**

```
"""Lower lstm_s8 to the all-integer cell lstm_q_s8, and re-bake the golden.

  lower_lstm_int.py GRAPH.json WEIGHTS.npz IO.npz [--conv-numerics reference|gemmini]
                    [--seq-inputs SEQ_IN.npz --seq-out SEQ.npz]

lstm_s8's reference cell (kernel_lstm_s8) dequantizes and evaluates the gates, exp and tanh in double. That is
exact against the golden only because both sides use IEEE double, it costs ~350 M cycles per FusedSensorNet tick
on a soft-float core, and no fixed-function datapath can reproduce it. This pass replaces it with the integer
cell of pipeline/lstm_q.py (same int8 weights, biases and h/c state buffers):

  * every lstm_s8 op becomes lstm_q_s8 with quant {Mx, Mh, S} added (the float scales stay in the record);
  * IO.npz's `output` is recomputed from its input with the new numerics (the old one is kept as
    `output_lstm_s8_reference`), so the harness's baked golden is the golden of what the image runs;
  * with --seq-inputs (int8 packed inputs [T, packed_bytes]), SEQ.npz gets the same inputs and the golden output
    of every tick, run from reset with the state carried (the multi-tick check of a stateful model).

The rest of the graph is simulated with the numerics of ModelBlaster's C kernels:
  conv2d_s8   reference: two-stage Q0.31 requantize (scalar reference, Gemmini im2col_full_C); or
              gemmini:   Gemmini tiled_conv ACC_SCALE fold, sat8(((acc+1)*round(M/2^s) + 2^30) >> 31)
  linear_s8   two-stage (every kernel); cat/BN/leaky_relu in float32 with roundf (half away from zero), as the
  C reference kernels do; maxpool, avgpool (round half away, C integer division), view.
"""
```


### `pipeline/lower_lstm_seg.py`  (1 blocks)

**original line 232, before `import torch`**

```
    """--mode digits: the state's gate term folded into the LSTM's own int8 W_ih (no new op, no per-tick bias).

    Each state feature k is quantized by the host with its own scale s_k (max |x_k| over the calibration samples /
    127, or the pct percentile) to an int8 code q_k. Its exact contribution to A_x, in A_x's unit p = s_in * s_w, is
    G[j,k] * q_k with G = rha(W_ih[j,k] * s_k / p), an integer that may exceed int8; it is split into n_k digits
    g_1..g_n (|g| <= 127, same sign, sum = G) and the host feeds q_k n_k times. The graph input becomes `<input>_rep`
    (sum n_k bytes) and joins the concat as an identity input (its declared scale is the concat's output scale), so
    the LSTM input is [other inputs | q copies] and W_ih = [W_other (int8 at s_w) | digit columns]. Everything stays
    lstm_s8 / lstm_q_s8: any backend, and any engine that runs a concat plus an int8 matvec, runs it unchanged.
    The host encoding (feature, scale per byte) is recorded in the input tensor's `host_encode`."""
```


### `pipeline/lstm_q.py`  (1 blocks)

**original line 1, before `from __future__ import annotations`**

```
"""Integer LSTM cell (`lstm_q_s8`): build-time constants, tables, numpy model, C text.

The op is `lstm_s8` with its float cell replaced by integer arithmetic (pipeline/lower_lstm_int.py rewrites
lstm_s8 -> lstm_q_s8). Same int8 weights, int32 biases and int8 h/c state buffers; only the cell differs:

  A_x[j] = b_ih[j] + b_hh[j] + sum_k W_ih[j,k] x[k]      A_h[j] = sum_k W_hh[j,k] h_prev[k]     (int32, exact)
  G[j]   = clamp((A_x*Mx + A_h*Mh + 2^(S-1)) >> S, -2^19, 2^19-1)                             (Q.16, int64 products)
  i,f,o  = lut(SIG, G);  g = lut(TANH, G)                                                      (Q0.15)
  Cn     = ((f * c_prev*256 + 2^14) >> 15) + ((i*g*127 + 2^24) >> 25)                         (units (8/127)/256)
  c_new  = sat8((Cn + 128) >> 8)
  h_new  = sat8((o * lut(TANH, clamp((Cn*KC + 2^15) >> 16)) * 127 + 2^29) >> 30)
  lut(T, G): u = G + 2^19; k = u >> 11; r = u & 2047; T[k] + (((T[k+1]-T[k])*r + 1024) >> 11)
  T: 513 entries, x_k = (k-256)/32; SIG = min(32767, rha(2^15 sigma(x))), TANH = clamp(rha(2^15 tanh(x)), +-32767)

Requires scale_h = 1/127 and scale_c = 8/127 (what extract_graph emits). The bias scale is scale_in*scale_w_ih by
construction, so the bias adds into A_x. Constants: Mx = rha(scale_in*scale_w_ih*2^(16+S)), Mh likewise with
scale_h*scale_w_hh, S the largest shift keeping both <= 2^23-1.
"""
```


### `pipeline/tests/test_vint_conv_layout_pad.py`  (5 blocks)

**original line 1, before `from __future__ import annotations`**

```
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
```

**original line 67, before `class PadRequantArithmetic(unittest.TestCase):`**

```
# --------------------------------------------------------------------------
# pad arithmetic, independent of C
# --------------------------------------------------------------------------
```

**original line 99, before `_BACKENDS = ["scalar", "gemmini_q31"]`**

```
# --------------------------------------------------------------------------
# generated C, compiled on the host
# --------------------------------------------------------------------------
```

**original line 312, before `def test_row_memcpy_matches_reference_including_requantise(self):`**

```
    """kernels/gemmini_q31's pad_s8 is plain C (memset/memcpy), so it can be
    built and checked on the host. A copy-only curated kernel would pass the
    old verify shapes and silently reintroduce bug 2 where it is selected.
    (kernels/rvv_f16's needs RVV intrinsics and is NOT checked here.)"""
```

**original line 374, before `from modelblaster.pipeline.reference_kernels import KERNEL_SPECS`**

```
        # "The op's reference mentions a pack macro" must not turn into IHWOC. A backend
        # packs conv2d_s8_pc IHWOC only because an algorithm affined to it declares that
        # layout (rvv_vsmul_vnclip_pc on the rvv family); with no such kernel it stays OIHW.
```


### `scripts/dronet_temporal/eval_stack_sweep.py`  (1 blocks)

**original line 2, before `import os, sys, json, csv, glob, time`**

```
"""Progressive per-op fp16 characterization for the N-channel stacked DroNet
(adapts fp16_char.py). Locates where the int8 loss lives and whether a fuller
fp16 promotion (deployable: convs int8, rest fp16) recovers float accuracy.
Faithful: non-promoted ops = int8 golden; hybrid(empty) verified bit-exact.
Runs on the FULL leakage-free valid set (natural distribution)."""
```


### `scripts/dronet_temporal/fp16_char.py`  (1 blocks)

**original line 2, before `import os, sys, json, csv, glob, time`**

```
"""Per-op fp16 characterization for DroNet int8->hybrid.
Which ops, run in fp16 (compute+accumulate, full-precision weights), recover the
most of the float steering EVA? Measures a progressive promotion sweep + isolates.
DATASET=simforest|himax. Faithful: non-promoted ops use the int8 golden; hybrid
with no promotions is verified bit-exact vs int8_sim."""
```


### `scripts/dronet_temporal/hybrid_sim.py`  (1 blocks)

**original line 1, before `import numpy as np`**

```
"""Hybrid int8/fp16 DroNet simulator for per-op precision characterization.

Runs the extract_int8 graph, but any op whose name is in `fp16_set` executes in
fp16 (fp16-rounded operands, fp32 accumulate for GEMM/conv -- matches the
kernel_*_f16 'fp16 storage, fp32 accumulate' contract) using the ORIGINAL FLOAT
weights, while every other op runs the bit-exact int8 golden (reusing
int8_sim's primitives). int8<->fp16 boundaries auto-cast via per-tensor scales.

For fused conv2d_batchnorm2d_s8, the conv and bn halves are promoted
independently (bn sub-op name in fp16_set -> conv stays int8 on the array, bn
runs fp16 on the vector unit -- the real deployable split). BN ops here also
fold a following ReLU (quant.activation_min==0), replicated in fp16.
"""
```


### `scripts/dronet_temporal/int8_sim.py`  (6 blocks)

**original line 1, before `import numpy as np`**

```
"""Faithful int8 forward: verbatim reuse of modelblaster extract_int8's golden
simulator loop. Same _sim_* primitives, same requantize, same scheme as the deploy.
Returns the `activations` dict so the caller can read any output tensor (e.g. steer)."""
```

**original line 92, before `sh = op["shape"]`**

```
            # Fused conv2d + SiLU (extended fusion, gated by --enable-fusion
            # in extract_int8). Same accumulate + requantize as conv2d_s8,
            # but the intermediate is clamped to the PLAIN int8 range
            # (bias/activation_min/max only bound the final SiLU output,
            # per CONV2D_SILU_S8's semantics in reference_kernels.py) —
            # mirrors kernel_conv2d_silu_s8's reference impl exactly,
            # including reusing the intermediate as the SiLU LUT index.
```

**original line 116, before `sh = op["shape"]`**

```
            # Fused conv2d + maxpool2d (extended fusion, gated by
            # --enable-fusion). Same accumulate + requantize + clamp as
            # conv2d_s8 (activation_min/max bound the PRE-pool
            # intermediate exactly as a standalone conv2d_s8 would), then
            # the SAME sliding-window max as the standalone maxpool2d_s8
            # branch below, parameterized by this op's pool_* shape keys.
            # No second requantize — pool is scale-preserving.
```

**original line 296, before `w_ih = weights_blob[op["weight"]].astype(np.float64) * float(q["scale_w_ih"])`**

```
            # float64 throughout, matching the kernel's double: the op is
            # evaluated in floating point, so golden and device agree only if
            # both land well inside half an int8 LSB. float32 on both sides
            # still disagreed by up to 2 LSB.
```

**original line 426, before `sh = op["shape"]`**

```
            # Mirrors kernel_lstm_f16: fp16 storage AND fp16 gate-GEMM
            # accumulate (each product rounded to fp16, then added in fp16),
            # with the sigmoid/tanh/cell update in float32. The fp16 accumulate
            # is modelled step by step rather than as one matmul, because the
            # rounding is what the device does.
```

**original line 472, before `return activations`**

```
    # Concatenate outputs in IR order (matching multi-output goldens
    # elsewhere). The surface dtype follows the IR: an fp16-promoted tail
    # writes f16 outputs, everything else int8.
```


### `scripts/dronet_temporal/train_himax.py`  (1 blocks)

**original line 2, before `import os, sys, time, csv, glob, argparse`**

```
"""Train DroNet steering head on the REAL HM01B0 PULP-DroNet v3 dataset.
Domain-matched: same Himax HM01B0 monochrome sensor as riskybird. Continuous yaw-rate.
Grayscale 112x112 (deploy input). Official partition split. Steering head only.
label_yaw_rate is raw deg/s (+-90) -> normalize /90 to [-1,+1] (+CCW=turn left, our convention).
BALANCE=1 -> WeightedRandomSampler by |yaw| bins to counter the ~83% straight-flight zeros."""
```


### `scripts/dronet_temporal/train_stack.py`  (1 blocks)

**original line 2, before `import os, sys, time, csv, glob, argparse`**

```
"""Train a FRAME-STACKED (temporal) DroNet steering head on the real HM01B0
PULP-DroNet v3 dataset. N consecutive grayscale frames -> N input channels;
only conv0 input depth changes, downstream identical -> stays in int8-Gemmini
envelope with zero new operators.

Adapted from himax/train_himax.py. Correctness rules:
  - frames time-ordered by int(filename) within an acquisition
  - stack for target i = [i-(N-1) .. i] (channel order oldest->newest), label=target yaw
  - NEVER stack across acquisition boundaries
  - no temporal leakage: all N frames must share the target's partition
  - hflip flips all N channels together and negates the label
  - drop anomalous huge-int filenames (>1e12; the ~31 tii uint64-overflow frames)
"""
```


### `scripts/dronet_temporal/verify_ordering.py`  (1 blocks)

**original line 2, before `import os, csv, glob, numpy as np`**

```
"""Verify frame ordering / contiguity within each acquisition of the PULP-DroNet v3
HM01B0 dataset. Reports: are frames sequential by int(filename)? What is the
inter-frame spacing distribution? Are there partition changes within acquisitions?
"""
```


### `scripts/make_lstm_q_kernels.py`  (1 blocks)

**original line 2, before `import argparse`**

```
"""Write the curated lstm_q_s8 kernels from pipeline/lstm_q.py (tables + shared integer post stage).

  python scripts/make_lstm_q_kernels.py [--check]

Every lstm_q_s8 kernel embeds the same 513-entry tables and the same post stage (lstm_q.C_POST); only the two
matvecs differ. Generating the files keeps them identical to the reference_impl by construction; --check exits
non-zero if a file on disk differs from what would be generated.
"""
```


### `scripts/smolvla_int8/make_calib.py`  (1 blocks)

**original line 1, before `import argparse, glob, os, random, torch, numpy as np`**

```
"""A broader int8 calibration set (observations without reference actions) for SmolVLA: the 8 original
calibration observations' frames at other brightnesses, plus HM01B0 frames from the PULP-DroNet v3 set
that are NOT in the held-out set (make_heldout.py samples with seed 11; this samples others).
   python make_calib.py OUT_DIR HELDOUT_DIR [--n-himax 16]"""
```


### `scripts/smolvla_int8/make_heldout.py`  (1 blocks)

**original line 1, before `import argparse, glob, os, random, sys, torch, numpy as np`**

```
"""A large held-out SmolVLA observation set (pixels / lang / state / noise + lerobot reference actions)
for the int8 numerics validation. Prompts are kept only if they tokenize to exactly L tokens (the IRs
are extracted for one prompt length). Images: the riskybird frames NOT used for calibration, light
augmentations of them, real HM01B0 frames from the PULP-DroNet v3 set (grayscale, other drones),
and synthetic scenes.
   python make_heldout.py OUT_DIR [--frames DIR] [--himax DIR] [--n-himax 120] [--L 14]"""
```


### `scripts/smolvla_int8/validate.py`  (1 blocks)

**original line 1, before `import argparse, copy, fnmatch, glob, json, math, os, sys, time`**

```
"""int8 SmolVLA numerics validation on the CPU reference walk (int8 kinds bit-exact with the reference C,
fp32 ops as walk_torch): action-space metrics over a held-out set, per-layer error attribution,
accumulator / saturation headroom. Run where the fp32 IRs and calibration samples live.

  python validate.py metrics  OUT.jsonl COMBOS_JSON [--save DIR]      per-observation action metrics
  python validate.py local    OUT.json  POLICY_JSON  [--n 16]          per-linear local error + headroom
  python validate.py groups   OUT.jsonl POLICY_JSON  GROUPS_JSON [--obs-from metrics.jsonl --worst 12]
  python validate.py irs      OUT.jsonl IR_ROOT TAG [--save DIR]      extracted IRs (ROOT/{vision,prefix,step}) as they are
COMBOS: [[tag, {part: policy | null (fp32)}], ...]   (a part missing from a combo: its policy is "linear")
GROUPS: [[tag, {part: [fnmatch patterns kept fp32 on top of the policy]}], ...]
Common: --root (fp32 IRs: ROOT/{vision,prefix,step}; or MB_SMOLVLA_IR_ROOT), --cal (dir with cal_{part}.pt and the
default observation sets obs/, obs14/, heldout/; or MB_SMOLVLA_CAL), --obs (glob, repeatable)."""
```


### `scripts/smolvla_op_inventory.py`  (1 blocks)

**original line 2, before `from __future__ import annotations`**

```
"""Inventory SmolVLA's operator composition and ModelBlaster's coverage of it.

The plan's SmolVLA milestone is deliberately staged: export and inventory first,
identify the dominant ops, and only then decide what lowering to add. Full int8
SmolVLA is a separate milestone and must not block anything.

This produces the inventory. It reads the torch.export graph directly rather
than ModelBlaster's IR, because the point is to see *everything the model
contains*, including what the lowering path currently drops -- a walker that
emits 2 ops for a 450M model is reporting its own coverage, not the model.

Output: counts per aten op, which map to an existing ModelBlaster kernel, and
which do not, ordered so the biggest gaps come first.
"""
```


### `tests/test_dronet_checkpoint.py`  (1 blocks)

**original line 1, before `from __future__ import annotations`**

```
"""DroNet checkpoint selection for scaled / grayscale geometries.

A non-default geometry (MODELBLASTER_DRONET_CHANNELS != 3 or
MODELBLASTER_DRONET_INPUT != 112) cannot use the default 3x112x112
checkpoint. It must:

- stay at its seeded random init when MODELBLASTER_DRONET_CKPT is unset, so
  images built without a checkpoint keep their exact weights;
- load a checkpoint named by MODELBLASTER_DRONET_CKPT strictly when every key
  and shape matches;
- refuse a checkpoint for another geometry with an error that names the
  mismatch, never fall back to random weights.

models/dronet.py reads the environment at import, so each case runs in a
fresh interpreter.
"""
```
