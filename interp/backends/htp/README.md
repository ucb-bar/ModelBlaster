# HTP back end (VENTUNO Q: Hexagon v75 NPU, and the QNN GPU backend)

- `xk_qnn.c` / `xk_qnn.h`: QNN context graphs as walker units (`qrun` / `qddpm` / `qseq` model lines; QAIRT dlopen'ed
  at run time, `-DXK_QNN`), on the HTP (`htp`) or the Adreno GPU (`gpu`) QNN backend; `xk_probe.c` is the QNN probe CLI.
- ModelBlaster's own NPU kernels (`hrun` model lines, `-DXK_HTP`) live in ../../../harness_hexagon (host side
  htp_rt / htp_kern / htp_fuse16 + the DSP skel) and the Adreno OpenCL kernels (`grun`, `-DXK_AOCL`) in
  ../../../harness_adreno; the `ventuno_a9` target compiles them from a staged copy (HX / AO).
