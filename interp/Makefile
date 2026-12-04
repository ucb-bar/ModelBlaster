# ModelBlaster plan interpreter (mb-interp): runs packed ModelBlaster IR plans (pack_ir.py) at run time.
#   make host                       x86 build, reference back end (numerics model of the C kernels)  -> build/mb-interp_host
#   make k3 CROSS=<prefix>          riscv64 static build for the K3 (K3 back end: IME + RVV)          -> build/mb-interp_k3
#   make spike CROSS=<prefix>       riscv64 static, reference + RVV kernels only (no IME), for Spike  -> build/mb-interp_spike
#   make spike_ime CROSS=<prefix>   riscv64 static, IME + RVV kernels, for Spike + the K3 IME ext.    -> build/mb-interp_spike_ime
# Layout: core/ (interpreter, legacy mm walker, rowinv), backends/<target>/ (ref, k3; neon and htp are hooks),
# compat/ (deprecated k3ir.h). Deprecated for one release: every build/mb-interp_<t> also gets the old name
# build/k3ir_<t> (symlink), and ../harness_k3ir is a symlink to this directory.
MBROOT  := $(abspath ..)
RT      := $(MBROOT)/runtime
COMMON  := -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function -I core -I backends/ref -I backends/k3 -I $(RT)
CORE    := core/mb_interp.c core/mb_interp_mm.c core/rowinv.c
REF     := backends/ref/kern_ref.c backends/ref/kern_s8_ref.c
Q8      := backends/k3/kern_q8.c       # (k1-vipl) K_Q8 static W8A8 kinds: reference + K1 IME + NEON; in every build
K3BE    := backends/k3/kern_opt.c backends/k3/kern_attn.c backends/k3/kern_f16.c backends/k3/kern_hime.c backends/k3/kern_dconv.c backends/k3/kern_s8.c
HDR     := core/mb_interp.h
# CROSS: prefix of a riscv64 glibc toolchain with static libs (SpacemiT toolchain v1.1.2 used for the K3)
CROSS   ?= riscv64-unknown-linux-gnu-
alias    = @ln -sf mb-interp_$(1) build/k3ir_$(1)

host: build/mb-interp_host
	$(call alias,host)
build/mb-interp_host: $(CORE) $(REF) $(Q8) backends/ref/kern_stub.c $(HDR)
	mkdir -p build && gcc $(COMMON) -o $@ $(CORE) $(REF) $(Q8) backends/ref/kern_stub.c -lm -lpthread

# fp16 storage (kern_f16.c, the reference wrapper's _Float16 conversions in kern_ref.c, kern_attn.c's in-place binary16
# operands): Zfh + Zvfh, which both K3 core kinds implement; the int8 / fp32 sources keep their -march
F16MARCH := rv64gcv_zfh_zvfh_zicbop_zicboz
k3: build/mb-interp_k3
	$(call alias,k3)
build/mb-interp_k3: $(CORE) $(REF) $(Q8) $(K3BE) $(HDR) $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_k3 && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -c backends/$$f.c -o build/o_k3/$$(basename $$f).o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DMODELBLASTER_PLATFORM_LINUX \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -o $@ $(CORE) backends/ref/kern_s8_ref.c $(Q8) backends/k3/kern_s8.c backends/k3/kern_opt.c \
	  $(RT)/mb_placement.c build/o_k3/*.o -lm -lpthread

# Spike + pk with the IME kernels (the spike_ime extension library, ISA ..._zvl1024b_xsmtime / _zvl256b_xsmtime):
# single thread, no TCM / AI DMA / placement (K3_SPIKE)
spike_ime: build/mb-interp_spike_ime
	$(call alias,spike_ime)
build/mb-interp_spike_ime: $(CORE) $(REF) $(Q8) $(K3BE) $(HDR) $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_spike_ime && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_SPIKE -c backends/$$f.c -o build/o_spike_ime/$$(basename $$f).o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_SPIKE \
	  -o $@ $(CORE) backends/ref/kern_s8_ref.c $(Q8) backends/k3/kern_s8.c backends/k3/kern_opt.c build/o_spike_ime/*.o -lm -lpthread

spike: build/mb-interp_spike
	$(call alias,spike)
build/mb-interp_spike: $(CORE) $(REF) $(Q8) backends/k3/kern_opt.c backends/k3/kern_attn.c backends/k3/kern_f16.c backends/k3/kern_hime.c $(HDR) $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_spike && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_NO_IME -c backends/$$f.c -o build/o_spike/$$(basename $$f).o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_NO_IME \
	  -o $@ $(CORE) backends/ref/kern_s8_ref.c $(Q8) backends/k3/kern_opt.c build/o_spike/*.o -lm -lpthread

.PHONY: host k3 spike spike_ime
# suite-ports (hw-suite H9 K3 walker): `make k3su CROSS=.. SU=<units dir>` -> build/mb-interp_k3su = the k3 build + MM_SU
# (libsuite_units model type `su`: su units, Sam's emap / both gmpc builds, whisper.cpp speech; OpenMP regions on the
# walker team through su_gomp.c, no libgomp), static C++ link for whisper.cpp / ggml.
SU ?= /scratch2/dima/suite_ports/units
SUSPEECH ?= /scratch2/dima/k3_lang/build/speech_rvv
SULIBS = $(SU)/build/k3/libsu_k3_shim.a $(SUSPEECH)/libxs_speech.a $(SUSPEECH)/whisper/src/libwhisper.a \
  $(SUSPEECH)/whisper/ggml/src/libggml.a $(SUSPEECH)/whisper/ggml/src/libggml-cpu.a $(SUSPEECH)/whisper/ggml/src/libggml-base.a
k3su: build/mb-interp_k3su
build/mb-interp_k3su: $(CORE) $(REF) $(Q8) $(K3BE) $(HDR) $(RT)/mb_hwdesc.h $(RT)/mb_blis.h $(SU)/build/k3/libsu_k3_shim.a
	mkdir -p build/o_k3su && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -c backends/$$f.c -o build/o_k3su/$$(basename $$f).o || exit 1; done
	for f in $(CORE) backends/ref/kern_s8_ref.c $(Q8) backends/k3/kern_s8.c backends/k3/kern_opt.c $(RT)/mb_placement.c; do \
	  $(CROSS)gcc $(COMMON) -I $(SU)/include -march=rv64gcv_zicbop_zicboz -mabi=lp64d -DMODELBLASTER_PLATFORM_LINUX \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -DMM_SU -c $$f -o build/o_k3su/$$(basename $$f .c).mo || exit 1; done
	$(CROSS)g++ -static -o $@ build/o_k3su/*.mo build/o_k3su/*.o $(SULIBS) -lm -lpthread
.PHONY: k3su


# ---------------------------------------------------------------------------------------------------------------------
# consolidated (MERGE_LOG K3-MAKE): the K1 / VENTUNO line's targets (harness_k3ir/Makefile there), on this layout.
# Binaries build/mb-interp_<t>, plus the old names build/k3ir_<t> (deprecated) that the K1 / VENTUNO scripts call.

# k1-envelope (2026-12-02): SpacemiT K1 builds. `make k3` runs unchanged on the K1's X60 harts with --backend x100
# (VLEN 256 RVV + the int8 IME; --hime defaults to 0 on the K1, k3_is_k1); the K1 IME units answer only on cluster 0
# (harts 0-3: an IME plan on harts 4-7 dies), so `make k1noime` is the same runtime without the IME kernels (RVV /
# reference int8), threaded, for cluster 1.
k1noime: build/mb-interp_k1noime
	$(call alias,k1noime)
build/mb-interp_k1noime: $(CORE) $(REF) $(Q8) backends/k3/kern_opt.c backends/k3/kern_attn.c backends/k3/kern_f16.c backends/k3/kern_hime.c $(HDR) $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_k1n && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_NO_IME -c backends/$$f.c -o build/o_k1n/$$(basename $$f).o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DMODELBLASTER_PLATFORM_LINUX -DK3_NO_IME \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -o $@ $(CORE) backends/ref/kern_s8_ref.c $(Q8) backends/k3/kern_opt.c $(RT)/mb_placement.c \
	  build/o_k1n/*.o -lm -lpthread

# VENTUNO Q (QCS8275, aarch64 Linux), built natively on the board: NEON kernels on the A78 / A55 cores
# (backends/neon, `--backend neon`) + QNN context graphs as a kernel kind (backends/vq/xk_qnn.c, QAIRT dlopen'ed at run
# time; QNN_INC = the QAIRT include/QNN directory). backends/vq comes first on the include path (its xk_ort.h is the
# VENTUNO ONNX Runtime C-API unit).
VQINC   := -I backends/vq -I backends/neon
QNN_INC ?= /home/arduino/vq/qairt-2.45/include/QNN
VQFLAGS := -march=armv8.2-a+dotprod+fp16 -DMODELBLASTER_PLATFORM_LINUX -DXK_QNN -I$(QNN_INC)
VQSRCS  := $(CORE) $(REF) $(Q8)
ventuno: build/mb-interp_vq build/xk_probe
	$(call alias,vq)
# VQNEONCC compiles kern_neon.c (board gcc 13).
VQNEONCC ?= gcc
# ORT_INC / ORT_LIB (vsros A10): ONNX Runtime C API headers and the library (board venv wheel, SONAME libonnxruntime.so.1).
ORT_INC ?= /home/arduino/vq/vsros/a7/rt/inc_ort
ORT_LIB ?= /home/arduino/vq/vsros/a7/rt/lib
# the ORT unit is built in only when the ORT headers are present (ORT=0 forces it off; without it `model ... ort` exits)
ORT ?= $(if $(wildcard $(ORT_INC)/onnxruntime_c_api.h),1,0)
ifeq ($(ORT),1)
VQORT := -DXK_ORT -I$(ORT_INC) backends/vq/xk_ort.c -L$(ORT_LIB) -l:libonnxruntime.so.1 -Wl,-rpath,$(ORT_LIB)
endif
build/mb-interp_vq: $(VQSRCS) backends/neon/kern_neon.c backends/neon/neon_stub.c backends/vq/xk_qnn.c backends/vq/xk_qnn.h backends/vq/xk_ort.c backends/vq/xk_ort.h $(HDR)
	mkdir -p build/o_vq && $(VQNEONCC) $(VQINC) $(COMMON) $(VQFLAGS) -mcpu=cortex-a78 -c backends/neon/kern_neon.c -o build/o_vq/kern_neon.o
	gcc $(VQINC) $(COMMON) $(VQFLAGS) -o $@ $(VQSRCS) backends/neon/neon_stub.c backends/vq/xk_qnn.c $(RT)/mb_placement.c build/o_vq/kern_neon.o \
	  $(VQORT) -lm -lpthread -ldl
build/xk_probe: backends/vq/xk_probe.c backends/vq/xk_qnn.c backends/vq/xk_qnn.h
	mkdir -p build && gcc -O2 -Wall $(VQINC) $(VQFLAGS) -o $@ backends/vq/xk_probe.c backends/vq/xk_qnn.c -lm -lpthread -ldl

# A9 (vsros sweep): the VENTUNO walker with our own accelerator kinds: NEON CPU kinds B / L (kern_neon.c), htp on the
# v75 NPU (harness_hexagon host side; DSP skel built on garden, SDK) and aocl on the Adreno 623 (harness_adreno). Built
# natively on the board from a staged tree: HX = harness_hexagon staging dir (htp sources, qaic stub, SDK headers),
# AO = harness_adreno dir (build/libaocl.a). QNN contexts (xk_qnn.c, dlopen'ed QAIRT) only for the vendor-kernel units
# Dima allows (Q277: ViPlanner QAIRT W8A8 on the HTP lane). The htp sources use the old k3ir names: they compile
# against compat/k3ir.h (old names as macros), and their own kind-name table is renamed htp_k3_kind_names.
HX ?= ../htp
# A20: the q8 (static W8A8 ViPlanner) htp tree adds htp_q8.c; trees staged from harness_hexagon after the ventuno-htp
# merge also carry htp_tf.c, htp_dav4.c and htp_fd.c, which htp_rt.c / htp_fuse16.c call (each compiled when present)
HXX := $(foreach f,htp_q8 htp_tf htp_dav4 htp_fd,$(if $(wildcard $(HX)/$(f).c),$(f),))
AO ?= ../aocl/harness_adreno
ventuno_a9: build/mb-interp_vqa9
	$(call alias,vqa9)
build/mb-interp_vqa9: $(VQSRCS) backends/neon/kern_neon.c backends/neon/neon_stub.c $(HDR)
	mkdir -p build/o_a9 && gcc $(VQINC) $(COMMON) -march=armv8.2-a+dotprod+fp16 -mcpu=cortex-a78 -DMODELBLASTER_PLATFORM_LINUX -c backends/neon/kern_neon.c -o build/o_a9/kern_neon.o
	for f in htp_rt htp_kern htp_fuse16 mbhtp_stub $(HXX); do gcc $(COMMON) -Dmbpi_kind_names=htp_k3_kind_names -I compat -I$(HX)/sdkinc -I$(HX) -c $(HX)/$$f.c -o build/o_a9/$$f.o || exit 1; done
	gcc $(VQINC) $(COMMON) -march=armv8.2-a+dotprod+fp16 -DMODELBLASTER_PLATFORM_LINUX -DXK_HTP -DXK_AOCL -DXK_QNN -I$(QNN_INC) -I compat -I$(HX)/sdkinc -I$(HX) -I$(AO)/src \
	  -o $@ $(VQSRCS) backends/neon/neon_stub.c backends/vq/xk_qnn.c $(RT)/mb_placement.c build/o_a9/*.o $(AO)/build/libaocl.a \
	  -L/home/arduino/vq/syslink -lcdsprpc -lOpenCL -lm -lpthread -ldl

# AArch64 NEON build for the Arduino VENTUNO Q (QCS8275: 4 Cortex-A78C + 4 Cortex-A55, Armv8.2-A + dotprod + fp16,
# no i8mm / bf16 / SVE): reference kernels + kern_neon.c, static. ACROSS = aarch64 glibc cross prefix (garden:
# aarch64-linux-gnu-, gcc 10 with libc.a). NEONCC compiles kern_neon.c (default clang 18 --target aarch64).
ACROSS  ?= aarch64-linux-gnu-
ACC     ?= $(ACROSS)gcc-10
NEONCC  ?= clang --target=aarch64-linux-gnu
AMARCH  := -march=armv8.2-a+dotprod+fp16
arm: build/mb-interp_arm
	$(call alias,arm)
build/mb-interp_arm: $(VQSRCS) backends/neon/kern_neon.c backends/neon/neon_stub.c $(HDR) $(RT)/mb_placement.c
	mkdir -p build/o_arm && $(NEONCC) $(VQINC) $(COMMON) $(AMARCH) -mcpu=cortex-a78 -c backends/neon/kern_neon.c -o build/o_arm/kern_neon.o
	$(ACC) $(VQINC) $(COMMON) $(AMARCH) -static -DMODELBLASTER_PLATFORM_LINUX -o $@ $(VQSRCS) backends/neon/neon_stub.c $(RT)/mb_placement.c \
	  build/o_arm/kern_neon.o -lm -lpthread
.PHONY: k1noime ventuno ventuno_a9 arm

# consolidated (MERGE_LOG O1): k3-ort (PREDECLARE A30, K3): the k3 build plus the U_ORT unit over the vendor ONNX
# Runtime / SpaceMIT EP (backends/k3/xk_ort.cpp, -DXK_ORT_EP), dynamically linked with g++, as a30_k3
# scripts/build_k3ir_ort.sh (ORT 1.24.2+spacemit.a1 / EP 2.0.7; ORTEP = include/ + lib/ of that runtime).
ORTEP ?= /scratch2/dima/vsros_sweep/a7_riscv/k1_rt
k3ort: build/mb-interp_k3ort
	$(call alias,k3ort)
build/mb-interp_k3ort: $(CORE) $(REF) $(Q8) $(K3BE) $(HDR) backends/k3/xk_ort.cpp backends/k3/xk_ort.h $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_k3ort && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -c backends/$$f.c -o build/o_k3ort/$$(basename $$f).o || exit 1; done
	for f in $(CORE) backends/ref/kern_s8_ref.c $(Q8) backends/k3/kern_s8.c backends/k3/kern_opt.c $(RT)/mb_placement.c; do \
	  $(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -DMODELBLASTER_PLATFORM_LINUX -DMODELBLASTER_AI_CPUS=\"8-15\" \
	  -DXK_ORT_EP -c $$f -o build/o_k3ort/$$(basename $$f .c).mo || exit 1; done
	$(CROSS)g++ -O2 -std=c++17 -march=rv64gcv_zicbop_zicboz -mabi=lp64d -I backends/k3 -I $(ORTEP)/include -c backends/k3/xk_ort.cpp -o build/o_k3ort/xk_ort.mo
	$(CROSS)g++ -o $@ build/o_k3ort/*.mo build/o_k3ort/*.o -L$(ORTEP)/lib -lonnxruntime -lspacemit_ep -lm -lpthread
.PHONY: k3ort
