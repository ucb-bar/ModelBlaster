# HTP back end (hook)

The Hexagon v75 NPU kernels (harness_hexagon: htp_rt / htp_kern / htp_fuse16, host side + DSP skel) run as an
accelerator kind of the walker (proxy harts, `hrun` model lines). They move here, with the Adreno OpenCL kind
(harness_adreno, `grun`) as backends/aocl, when the VENTUNO line is rebased onto the plan-interpreter layout.
