# K3 back end (SpacemiT K3: X100 cores, VLEN 256; A100 AI cores, VLEN 1024 + IME)

One back end with both core kinds: every kernel selects its X100 or A100 path at prepare time from `mbpi_backend`
(`BK_X100` / `BK_A100`), and the weights are packed for the preparing kind's vlenb.

- `kern_opt.c`: int8 / fp32 linear, conv, row ops (RVV; IME vmadot on the A100), TCM / AI DMA placement
- `kern_attn.c`: fused attention (fp32 and int8 IME)
- `kern_f16.c` (+ `kern_dconv.c`, included by it): fp16 / mixed int8 + fp16 kernels, direct NHWC convs (--dc 8 / 16)
- `kern_s8.c`: static per-tensor integer int8 CNN path (k3_m5)

The build flags of the K3 target are in ../../Makefile (`k3`, `spike`, `spike_ime`). The `k3_` prefix of this back
end's knobs names the target, not the interpreter.
