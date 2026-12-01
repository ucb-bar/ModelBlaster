# k1_kernels exhaustion log (ModelBlaster kernels vs the SpaceMIT vendor runtime on the SpacemiT K1; every lever: tried, effect, kept, why stopped)

Start: ModelBlaster k1-pc-schedule-shards 649e14dc (= the Fig 5.10 k1a27b line 2e6bc327 + the conv2d_s8_pc shard fix),
branch k1-kernel-gap. IR / weights / goldens: the k1a27 generation (/scratch/dima/vsros_k1_bulk/w1_gen_k1c_a27x, the
XPU-RT profiles' source). Board runs through Sam's arbiter (agent k1-kernels, background priority, one job at a time),
board dir /root/dima_k1_kernels, run folder /scratch2/dima/k1_kernels (logs in results/). Off-board byte checks: Spike
(rv64gcv zvl256b) with the k3_dconv smtime extension, whose X100 (VLEN 256) vmadot / vmadot1-2 model has the K1 shape.
"Byte-identical" = the candidate's output equals the current kernel's byte for byte on the same random inputs, weights,
biases and per-channel (multiplier, shift) for every profiled shape plus edge shapes (kbench_*), and the whole model's
output equals the golden (k1_runner max_abs_err 0).

| # | lever | what was tried | measured effect | kept | why stopped / evidence |
|---|---|---|---|---|---|
| 1 | where the time goes (off-board) | k1a27 per-op profiles (gen_k1c_a27x, w1/w2/w4 on both clusters) | yolov8_nano w1 c0 90.9 ms: conv2d_s8_pc 86.2 ms (94.8 %, 3.2 GMAC/s), silu 2.18, maxpool 1.17, upsample 0.45, cats 0.76, add 0.18; w4 c0 46.0 ms: conv 41.3 (OC-split shards: OC 16/32 layers do not speed up), non-conv 4.7 ms identical at every width (single-threaded ops) | - | unlike the K3 (C609: silu / catn / copies were 40 %+), the K1 gap is the conv kernel: 86 ms of convs against a 2.0 ms IME compute bound |
| 2 | K1 IME capabilities (probe_k1) | SIGILL test + single-hot / random semantics on harts 0 and 4 | cluster 0: vmadot, vmadotu/su/us, vmadot1, vmadot2 implemented, row-slide semantics exact (0 / 3200); vmadot3 as "odd vs1" executes with other semantics; vfwmadot SIGILL (no fp16 IME on the K1); Zvfh present on both clusters; cluster 1: every IME form SIGILL. Throughput 0.64 ns / vmadot with 8 accumulators (200 GMAC/s per hart), 0.95 ns with 4, 1.88 ns with 2 (latency ~3.8 ns). Misaligned e32 vector loads / stores fault (SIGBUS); aligned 4-element vsse32 5.9 ns | - | odd-vs1 pairs: vmadot1 with vs1 = v3 gives wrong results (3200 / 3200); a second probe that also issued vmadot2 with odd vs1 hung until cancelled (arbiter 490738; board fine afterwards) -- only even pairs are used |
| 3 | IME inner loop (imebench2) | one 8-deep slab of a 16-pixel x 8-channel tile (8 vmadot) with operands from L1 | 6 x vle8 m1 1.56 ns / vmadot (82 GMAC/s); 6 x vl1re8 1.55; vl2re8 + vl4re8 1.75; double-buffered 1.86; vle8 m2 + m4 1.77; sliding 3x3 (8 px x 16 ch, vmadot / 1 / 2, 16 registers per 24 vmadot) 1.54 | - | fits time ~ 0.64 ns x vmadots + ~1.3 ns x registers loaded (loads and vmadots barely overlap); multi-register loads and sliding do not beat it, so the loop ceiling is ~83 GMAC/s per hart |
| 4 | silu_s8 (rvv_x60 copy) | per-thread 128-slot LUT memo keyed by (scale_in, scale_out, min, max) instead of one slot | 57-call cycle 2.03 -> 0.59 ms (both clusters); now the vrgather lookup itself (0.68 ns / element, the fastest of vrgather / vluxei8 / scalar on the X60) | yes (default) | byte-identical (kbench_nc, same table expression) |
| 5 | maxpool2d_s8 (SPPF) | separable flat-stream column then row max, masked unit-stride loads | 128x5x5 k5: 405 -> 33 us; 128x10x10: 1754 -> 133 us | yes (default) | byte-identical; stride-2 / non-same pools keep the rvv code |
| 6 | upsample_nearest_s8 | scale 2: zext * 257 doubles each row | 256x5x5: 155 -> 28 us; 128x10x10: 272 -> 27 us | yes (default) | byte-identical |
| 7 | cat2/3/4_c1_s8 | one flat block per input with each kernel's own chain (cat2: saturating narrows then int8 clamp; cat3/4: int32 clamp then truncating narrows); copy when ratio is 1 and the range full | yolov8 cats 512 -> 167 us | yes (default) | byte-identical; the per-element fp chain is what is left |
| 8 | conv2d_s8_pc, RVV (rvv_x60 copy) | pixel-vectorised over a flat grid of zero-padded int16 phase planes, 6 channels per input vector | sum of the 63 convs at one hart: c0 81.1 -> 59.8 ms (1.35x), c1 90.7 -> 59.9 (1.51x); 1x1 2.0-2.9x, 3x3 40x40 2.3x, 20x20 / 10x10 1.2x, 5x5 0.77-0.85x, stride 2 0.87-1.4x | yes (default, with a shape rule: rvv code where it was faster) | the X60 issues one vwmacc.vx e16->e32 m4 (32 MAC) per ~8 cycles: ~6-7 GMAC/s per hart is the RVV int ceiling, reached on the 1x1 layers |
| 9 | conv2d_s8_pc, IME, first version (ime_x60, opt-in) | implicit GEMM over NHWC8 row/column phase planes, flat grid, 16x8 tiles, cached packed weights, per-lane requant, staging + compaction | sum 81.1 -> 15.2 ms (5.34x) at hart 0; 3x3 s1 27-30 GMAC/s, 1x1 9-13, stride 2 14-17, stem 3.8 | superseded by #10-#12 | byte-identical (board, 73 shapes) |
| 10 | RVV MAC ceiling (rvvmac) | vwmacc.vx e16->e32 m4, vfwmacc.vf f16->f32 m4, vfmacc.vf f32 m4, vwmacc e8->e16, 6 accumulators, registers only; the conv tap loop shape (vle16 + 6 x (scalar load + MAC)) | 2.51 ns per 32-MAC instruction for all of int16->32, fp16->32, fp32 (12.7 GMAC/s per hart, both clusters); e8->e16 1.26 ns (overflows after 2 products); tap loop int 3.25 ns (9.8 GMAC/s), fp16 (flh + vfwmacc) 7.0 ns | - | an exact fp32-accumulated int8 conv gains nothing; the RVV conv (#8) runs at 5-7 of the 9.8 GMAC/s tap-loop ceiling |
| 11 | IME stems | im2col mode for IC < 8: K = 27 tap-major in 4 slabs (was 9 slabs of 8 channels), no padded columns | with #12: sum 15.2 -> 14.9 ms (stem 727 -> 656 us) | yes | byte-identical (Spike + board) |
| 12 | IME direct output | tiles store straight into the NCHW output when the flat grid has no padded columns and whole tiles | in #11 | yes | |
| 13 | IME epilogue batching | 8 tiles per asm call, requant vectors loaded once per batch | 14.9 -> 14.2 ms | yes | |
| 14 | IME loop order | (a) q tiles outer, 8-OC blocks inner; (b) 128-pixel q blocks outer, OC blocks inside, 8-tile batches | (a) 16.5 ms (worse: all weights re-read per 16 pixels); (b) 14.24 -> 13.93 ms (QB 256: 14.18, 512: 14.37) | (b) QB 128 | L2 bandwidth was not the main loss (phase split #15) |
| 15 | IME phase split (rdtime counters, bench-only build) | pack / tiles + epilogue / compaction per layer | before #16: pack 3.49 ms (24 %), main 10.1 (73 %), compaction 0.45; main per vmadot 2.6-3.4 ns on 3x3, 5-11 on 1x1 (per-tile costs), 13 on the stem | - | |
| 16 | NHWC8 interleave (packbench) | vsseg8e8 vs a widening zip tree (u8 -> u16 -> u32 -> u64 by vwaddu + vwmaccu with SEW-wide multipliers 255 / 65535 / 2^32-1, one vse64) | 227 vs 59 ns per 256 bytes (3.9x); in the kernel pack 3.49 -> 1.39 ms, yolov8 convs 13.9 -> 11.9 ms; flat whole-plane packing for unpadded convs | yes | byte-identical; vsseg8e8 costs ~0.9 ns per byte on the X60 |
| 17 | IME tile asm (tilebench) | 6 x vl1re8 per slab with the next B offset read one slab ahead vs vl4re8 + vl2re8 with the offset read before its load | 1.89 -> 1.67 ns / vmadot (72 slabs), 3.03 -> 2.64 (8 slabs) | yes | |
| 18 | IME multi-hart scaling (imescale) | 1 / 2 / 4 threads on harts 0..N-1 running vmadot, the IME tile loop and RVV vwmacc | vmadot 0.640 / 0.639 / 0.637 ns per hart; tile loop 1.55 / 1.55 / 1.53-1.65; vwmacc 2.56 / 2.53 / 2.51 | - | each cluster-0 hart has its own IME: no shared-unit limit |
| 19 | IME epilogue transpose | (E1) one vrgatherei16 + one strided segment store vssseg2e64 (4 rows x 16 bytes) instead of vse8 + vlseg4e32 + 4 vse32; (E2) no vsll for groups without negative shifts, no vsadd at offset 0 | 141 -> 128 (E1) -> 104 ns per tile (E1 + E2) | yes | byte-identical (Spike: 113 shapes incl. negative shifts, offset 3, OC 4 / 7 / 12 / 20 / 36) |
| 20 | weight cache | open-addressed, lock-free lookups (was a linked list walked under a mutex: 63 x w entries) | (in-model) | yes | |

## Whole-model results (final kernels, k1_runner, median of iterations 1..; ms per inference)

Every run's output equals the golden byte for byte (in-binary max_abs_err 0, atol 0): 54 runs over 6 networks. The
numerics are unchanged, so the A17 accuracy of every network is the deployed build's. Vendor = SpaceMIT EP (ORT
1.24.2+spacemit.a1), 4 EP workers on harts 0-3 (a7_riscv/results/a17_k1_vendor.csv). Widths are the ModelBlaster
pool harness with MB_SHARD_FACTOR (OC shards), not XPU-RT gangs. Logs: /scratch2/dima/k1_kernels/results/final_*.out.

| network | width / cluster | before (649e14dc rvv_x60) | after, default rvv_x60 | after, IME (ime_x60, opt-in) | vendor (EP, 4 workers harts 0-3) |
|---|---|---|---|---|---|
| yolov8_nano | w1 c0 | 91.32 | 63.58 | 16.24 | EP int8 10.32 (passes A17) |
| yolov8_nano | w2 c0 | - | - | 13.85 |  |
| yolov8_nano | w4 c0 | 45.62 | 26.85 | 12.93 |  |
| yolov8_nano | w1 c1 | 99.05 | 65.21 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
| yolov8_nano_sc | w1 c0 | 57.35 | 41.17 | 10.47 | EP int8 7.93 (passes) |
| yolov8_nano_sc | w2 c0 | - | - | 10.19 |  |
| yolov8_nano_sc | w4 c0 | 32.75 | 19.86 | 10.34 |  |
| yolov8_nano_sc | w1 c1 | 63.32 | 42.37 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
| yolov8_nano_se | w1 c0 | 109.44 | 105.96 | 31.95 | EP fp16 38.16 (int8 12.33 fails A17) |
| yolov8_nano_se | w2 c0 | - | - | 25.04 |  |
| yolov8_nano_se | w4 c0 | 52.57 | 48.03 | 20.87 |  |
| yolov8_nano_se | w1 c1 | 120.72 | 117.06 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
| yolov8_nano_sf | w1 c0 | 169.46 | 165.16 | 104.22 | EP fp16 51.09 (int8 15.32 fails) |
| yolov8_nano_sf | w2 c0 | - | - | 72.67 |  |
| yolov8_nano_sf | w4 c0 | 79.41 | 76.14 | 50.44 |  |
| yolov8_nano_sf | w1 c1 | 189.46 | 184.46 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
| yolov8_nano_sh | w1 c0 | 312.53 | 304.89 | 180.03 | EP fp16 94.56 (int8 27.34, A17 n/a) |
| yolov8_nano_sh | w2 c0 | - | - | 131.11 |  |
| yolov8_nano_sh | w4 c0 | 154.07 | 145.89 | 93.08 |  |
| yolov8_nano_sh | w1 c1 | 356.54 | 338.84 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
| dronet | w1 c0 | 4.26 | 4.22 | 1.72 | EP fp16 2.44 (int8 1.49 fails A17) |
| dronet | w2 c0 | - | - | 1.77 |  |
| dronet | w4 c0 | 2.69 | 2.61 | 1.72 |  |
| dronet | w1 c1 | 4.72 | 4.64 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |

yolov8_nano_se/_sf/_sh are mixed int8 + fp16 builds (k1a26): with the IME on their int8 convs, the fp16 convs (RVV
conv2d_f16) are what is left (_sh at one hart: conv2d_f16 127 ms of 180).

## What is left (not exhausted)

- IME conv at one hart runs at 11.9 % of the 200 GMAC/s IME compute bound (23.8 GMAC/s, hot cache; 28.6 % of the
  ~83 GMAC/s load-bound loop ceiling). Measured split (yolov8_nano, before #19): packing 1.4 ms, tile asm 4.4 ms at the
  isolated loop rate + ~3.3 ms more in situ (operand misses in the real plane layout; not resolved: q blocking #14 did
  not remove it), epilogue ~1 ms, compaction 0.45 ms; 1.23x extra MACs from padded flat-grid columns, channel padding
  and tile rounding. In-model (cold weights, ~3.4 MB packed) the convs take 14.3 ms vs 11.5 ms in the bench.
- Untried: sliding vmadot1 / vmadot2 tiles with pixels as the A operand (imebench2 showed no gain at the loop level),
  register tiles with 12 accumulator pairs (16 px x 12 ch; ~10 % fewer loaded registers per vmadot), software
  prefetch of the next slab rows, requantising inside the asm (no accumulator spill / reload), fusing silu into the
  conv epilogue (graph change), packing once per gang instead of once per shard.
- Multi-hart: the sharded pool entry splits OC, so each shard repacks the whole input and the stem / OC-16 layers do
  not shrink; an output-row (M) split entry for the IME kernel (pool wrapper + row-range kernel entry, codegen
  change, XPU-RT contract change) would avoid both. Not built.
- RVV (cluster 1): the pixel path reaches 5-7 GMAC/s of the 9.8 GMAC/s tap-loop ceiling (12.7 GMAC/s instruction
  bound); 3x3 at 5x5 and most stride-2 layers stay on the rvv code.
- fp16 islands (yolov8_nano_se/_sf/_sh, FastDepth): conv2d_f16 is now the larger rungs' main cost (_sh w1 127 of
  180 ms with the IME). FastDepth (k1a26 build): 525 ms at one hart vs vendor EP fp16 102 ms; conv2d_f16 299 ms (1x1 layers at
  1.5-6 GMAC/s against the 12.7 GMAC/s vfwmacc bound) and depthwise_conv2d_f16 107 ms. No fp16 IME on the K1 (vfwmadot
  SIGILL). Not worked on in this round.
- MLPs: not a gap (mlp_control 0.058 ms at one hart vs vendor EP fp32 0.18 ms).
