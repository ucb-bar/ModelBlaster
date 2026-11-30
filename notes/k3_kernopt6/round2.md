# Pass 6 round 2 (weight staging, direct conv, X100 GEMM; ModelBlaster k3-kernopt6 990dc87c, board binary k3ir_r6 = s14)

Defaults byte-identical to k3ir_r2 on all six models (cmp4.sh R1r2 vs R2s14), --check 0 (R2k). New flags all off by
default: --t2-ovl, --t2-dma (probe), --dconv (opt-in numerics).

## AI DMA for prepacked weights (lever added by Dima)
| measurement | result | log |
|---|---|---|
| aggregate DDR -> TCM, 1 / 2 / 4 / 7 requests of 64 KB | 1.76 / 2.37 / 2.40 / 2.69 GB/s | dmm1 |
| same, 192 KB | 2.74 / 2.72 / 3.10 / 3.22 GB/s | dmm1 |
| same, 384 KB | 2.96 / 3.33 / 3.19 / 3.23 GB/s | dmm1 |
| DDR -> DDR, 512 KB, 1 / 2 / 4 / 7 requests | 1.46 / 2.99 / 3.02 / 3.04 GB/s | dmm2 |
| 3 processes x 2 requests of 192 KB | 1.19 GB/s each, 3.56 total | dmm2 |
| hwchar d1 arguments rerun with the identical copy code | 256K x1 tcm1 2.76 (d1: 6.60), x4 buf 2.83 (9.97), x4 tcm0 3.00 (8.37), x7 tcm0 3.14 (d1 x8: 11.49) | dmr2 |
| SmolVLA chunk alone / with a DMA stream beside it | 125.8 / 130.8 ms; DMA 2.4 GB/s | dmc1 |
| student 5 steps alone / with a DMA stream (2.9k IRQs/s on CPUs 0-4) | 8.23 / 8.22 ms median | dms1 |
| SmolVLA chunk, --t2-dma 0 / 15 / 30 / 50 % | 127.2 / 148.3 / 187.4 / 228.7 ms; outputs identical | s11 |
| weight-load time per n-block (SmolVLA step 720 x 4096, 23 KB n-blocks) | core m8 copy ~9.2 us (8 cores, ~20 GB/s cluster); DMA share ~0.4 GB/s per worker (~57 us) | derived from s10 / s11 / dmm1 |

Reading: on the board as it is now, the AI DMA engine delivers ~3 GB/s in total, no more with more requests, and staging
any share of the prepacked weights through it makes SmolVLA slower. The same code measured 11.5 GB/s at boot (hwchar
d1); since d1 the engine is 2.4-3.7x slower and controller hdma0 has not completed a request (IRQ count frozen at
122; d1 submitted 8 requests at once, the driver's all-busy hazard). If the boot-state rate returns after a reboot, the
estimate for SmolVLA steps is GEMMs 8.3 -> ~5 ms per step (DMA ~10 GB/s alongside the cores' copies toward the 20-27
GB/s DRAM ceiling): not measured, needs a reboot (approval). Stack-A co-run tail with DMA staging: not run (the stack-A
A100 model, ViPlanner, has no order-2 GEMMs that the DMA path covers; the DMA path is slower everywhere it applies).
Completion by polling works; the controller IRQs still fire on X100 CPUs 1-7 (and the kick on CPU 0); steering them
needs an IRQ-affinity change (system change, not made).

## Direct conv (--dconv, opt-in)
ViPlanner 8 A100: 55.0 -> 49.4 ms (dc3); IC 64 3x3 convs 1.96 -> 1.26 ms each. Accuracy over 24 records vs the fp16
build: waypoint error mean 2.15 cm (default int8 2.06, --epi-mode 5 2.14), p95 4.05 (4.24, 4.20), max 5.8 (5.1, 5.6);
vs the default build mean 0.82 cm, max 2.2 cm.

## X100 GEMM (item 4)
C1 (485 x 768 x 3072): 1 X100 12.23 ms (93.5 MAC/ns; no epilogue 9.05 -> K loop 126), 4 X100 3.46 ms (82.6 per core; no
epilogue 2.72 -> K loop 105); pack negligible. Product of measured factors 147 x 0.86 x 0.83 x 0.79 = 83: explained.
C2 (485 x 3072 x 768): 1 X100 99 MAC/ns, 4 X100 57 per core, 4.87-5.26 ms under every order / blocking: the cluster's
shared operand path.

## AI DMA rerun after the K3 reboot (2026-11-28 09:23 PST; binary k3ir_s15 = ModelBlaster dccde1d9)
k3ir_s15 = k3ir_r6 + timing in the --t2-dma path only: submit time per request, and for requests the worker had to wait
for, submit -> completion latency; the worker's own m8 copies of the same units are timed too. The default path is unchanged
(SmolVLA default output byte-identical to s3sv).

| measurement | stuck engine (dmr2 / s11) | after reboot | log |
|---|---|---|---|
| d1 args: 256K x1 tcm1 / x4 buf / x4 tcm0 / x7 tcm0, GB/s | 2.76 / 2.83 / 3.00 / 3.14 | 6.97 / 10.22 / 8.89 / 12.29 (rep 2: 6.69 / 6.36 / 9.56 / 10.67) | dmr3 |
| SmolVLA chunk, --t2-dma 0 / 15 / 30 / 50 % | 127.2 / 148.3 / 187.4 / 228.7 ms | 123.0 / 136.3 / 148.4 / 151.1 ms (final default 122.7) | s15sv |
| DMA wait over 4 chunks, 15 / 30 / 50 % | 0.50 / 1.61 / 2.92 s | 0.17 / 0.50 / 0.71 s | s15sv |
| bytes per request, 15 / 30 / 50 % | 40 / 61 / 108 KB | same | s15sv |
| DMA per request (waited-for requests), 15 / 30 / 50 % | ~0.4 GB/s (derived) | 0.29 / 0.48 / 0.94 GB/s (3856 / 10739 / 11131 of 6776 / 12040 / 12040 requests waited for) | s15sv |
| worker's core m8 copy, same runs | ~2.5 GB/s (derived) | 5.8 / 4.5 / 4.6 GB/s | s15sv |
| CLIPSeg 8 A100, 0 / 15 / 30 / 50 % | - | 75.8 / 75.95 / 76.2 / 76.0 ms; 20 / 106 / 372 of 1848 requests waited for; core copies 16 GB/s | s15cl |
| ViPlanner 8 A100, 0 / 30 % | - | 54.8 / 55.1 ms (126 requests, 2.1 MB) | s15cl |
| outputs vs default | identical | identical (all runs, cmp) | s15sv, s15cl |

Reading: the reboot cleared the stuck controller (hdma0 counting again; d1-level rates), and the staging penalty on SmolVLA
went from +17 / +47 / +80 % to +11 / +20 / +23 %, but it is still a penalty at every fraction. Each worker's request is
40-110 KB, and its submit -> completion latency (~100-140 us; kick -> driver -> engine -> status) is 5-15x what the worker
needs to copy the same bytes itself (4.5-5.8 GB/s per worker in situ). The engine's 7-12 GB/s needs 256 KB requests from
several submitters at once; the per-unit n-block share is too small for that. On CLIPSeg the DMA mostly finishes in the
shadow of the core-copied blocks, so it is neutral (core copies there run at 16 GB/s from cache). IRQ counts rose on
hdma0-6 throughout; hdma7 is never used with <= 7 requests. No reboot by this agent.
