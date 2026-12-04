# K3 IR runtime.
#   make host                       x86 build, reference kernels (numerics model of the C kernels)
#   make k3 CROSS=<prefix>          riscv64 static build for the K3 (IME + RVV kernels)
#   make spike CROSS=<prefix>       riscv64 static build, reference + RVV kernels only (no IME), for Spike
#   make spike_ime CROSS=<prefix>   riscv64 static build, IME + RVV kernels, for Spike + the K3 IME extension
MBROOT  := $(abspath ..)
RT      := $(MBROOT)/runtime
COMMON  := -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function -I src -I $(RT)
SRCS    := src/k3ir.c src/kern_ref.c src/k3mm.c src/rowinv.c src/kern_s8_ref.c src/kern_q8.c
# CROSS: prefix of a riscv64 glibc toolchain with static libs (SpacemiT toolchain v1.1.2 used for the K3)
CROSS   ?= riscv64-unknown-linux-gnu-

host: build/k3ir_host
build/k3ir_host: $(SRCS) src/kern_stub.c src/k3ir.h
	mkdir -p build && gcc $(COMMON) -o $@ $(SRCS) src/kern_stub.c -lm -lpthread

# fp16 storage (kern_f16.c, the reference wrapper's _Float16 conversions in kern_ref.c, kern_attn.c's in-place binary16
# operands): Zfh + Zvfh, which both
# K3 core kinds implement; the int8 / fp32 sources keep their -march
F16MARCH := rv64gcv_zfh_zvfh_zicbop_zicboz
k3: build/k3ir_k3
build/k3ir_k3: $(SRCS) src/kern_opt.c src/kern_attn.c src/kern_f16.c src/kern_dconv.c src/kern_s8.c src/kern_s8_ref.c src/k3ir.h $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_k3 && for f in kern_ref kern_f16 kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -c src/$$f.c -o build/o_k3/$$f.o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DMODELBLASTER_PLATFORM_LINUX \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -o $@ src/k3ir.c src/k3mm.c src/rowinv.c src/kern_s8_ref.c src/kern_q8.c src/kern_s8.c src/kern_opt.c $(RT)/mb_placement.c build/o_k3/*.o -lm -lpthread

# k1-envelope (2026-12-02): SpacemiT K1 builds. `make k3` runs unchanged on the K1's X60 harts with --backend x100
# (VLEN 256 RVV + the int8 IME); the K1 IME units answer only on cluster 0 (harts 0-3: an IME plan on harts 4-7 dies),
# so `make k1noime` is the same runtime without the IME kernels (RVV / reference int8), threaded, for cluster 1.
k1noime: build/k3ir_k1noime
build/k3ir_k1noime: $(SRCS) src/kern_opt.c src/kern_attn.c src/kern_f16.c src/k3ir.h $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_k1n && for f in kern_ref kern_f16 kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_NO_IME -c src/$$f.c -o build/o_k1n/$$f.o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DMODELBLASTER_PLATFORM_LINUX -DK3_NO_IME \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -o $@ src/k3ir.c src/k3mm.c src/rowinv.c src/kern_s8_ref.c src/kern_q8.c src/kern_opt.c $(RT)/mb_placement.c \
	  build/o_k1n/*.o -lm -lpthread

# VENTUNO Q (QCS8275, aarch64 Linux), built natively on the board: reference kernels on the A78 / A55 cores (the
# NEON / OpenCL / HVX ModelBlaster backends plug in as further kinds) + QNN context graphs as a kernel kind
# (xk_qnn.c, QAIRT dlopen'ed at run time; QNN_INC = the QAIRT include/QNN directory).
QNN_INC ?= /home/arduino/vq/qairt-2.45/include/QNN
VQFLAGS := -march=armv8.2-a+dotprod+fp16 -DMODELBLASTER_PLATFORM_LINUX -DXK_QNN -I$(QNN_INC)
ventuno: build/k3ir_vq build/xk_probe
# CPU kinds use the neon-a78 kernels (kern_neon.c, `--backend neon`); VQNEONCC compiles kern_neon.c (board gcc 13).
VQNEONCC ?= gcc
# ORT_INC / ORT_LIB (vsros A10): ONNX Runtime C API headers and the library (board venv wheel, SONAME libonnxruntime.so.1).
ORT_INC ?= /home/arduino/vq/vsros/a7/rt/inc_ort
ORT_LIB ?= /home/arduino/vq/vsros/a7/rt/lib
# the ORT unit is built in only when the ORT headers are present (ORT=0 forces it off; without it `model ... ort` exits)
ORT ?= $(if $(wildcard $(ORT_INC)/onnxruntime_c_api.h),1,0)
ifeq ($(ORT),1)
VQORT := -DXK_ORT -I$(ORT_INC) src/xk_ort.c -L$(ORT_LIB) -l:libonnxruntime.so.1 -Wl,-rpath,$(ORT_LIB)
endif
build/k3ir_vq: $(SRCS) src/kern_neon.c src/neon_stub.c src/xk_qnn.c src/xk_qnn.h src/xk_ort.c src/xk_ort.h src/k3ir.h
	mkdir -p build/o_vq && $(VQNEONCC) $(COMMON) $(VQFLAGS) -mcpu=cortex-a78 -c src/kern_neon.c -o build/o_vq/kern_neon.o
	gcc $(COMMON) $(VQFLAGS) -o $@ $(SRCS) src/neon_stub.c src/xk_qnn.c $(RT)/mb_placement.c build/o_vq/kern_neon.o \
	  $(VQORT) -lm -lpthread -ldl
build/xk_probe: src/xk_probe.c src/xk_qnn.c src/xk_qnn.h
	mkdir -p build && gcc -O2 -Wall $(VQFLAGS) -o $@ src/xk_probe.c src/xk_qnn.c -lm -lpthread -ldl

# A9 (vsros sweep): the VENTUNO walker with our own accelerator kinds: NEON CPU kinds B / L (kern_neon.c), htp on the
# v75 NPU (harness_hexagon host side; DSP skel built on garden, SDK) and aocl on the Adreno 623 (harness_adreno). Built
# natively on the board from a staged tree: HX = harness_hexagon staging dir (htp sources, qaic stub, SDK headers),
# AO = harness_adreno dir (build/libaocl.a). QNN contexts (xk_qnn.c, dlopen'ed QAIRT) only for the vendor-kernel units
# Dima allows (Q277: ViPlanner QAIRT W8A8 on the HTP lane).
HX ?= ../htp
# A20: the q8 (static W8A8 ViPlanner) htp tree adds htp_q8.c; trees staged from harness_hexagon after the ventuno-htp
# merge also carry htp_tf.c, htp_dav4.c and htp_fd.c, which htp_rt.c / htp_fuse16.c call (each compiled when present)
HXX := $(foreach f,htp_q8 htp_tf htp_dav4 htp_fd,$(if $(wildcard $(HX)/$(f).c),$(f),))
AO ?= ../aocl/harness_adreno
ventuno_a9: build/k3ir_vqa9
build/k3ir_vqa9: $(SRCS) src/kern_neon.c src/neon_stub.c src/k3ir.h
	mkdir -p build/o_a9 && gcc $(COMMON) -march=armv8.2-a+dotprod+fp16 -mcpu=cortex-a78 -DMODELBLASTER_PLATFORM_LINUX -c src/kern_neon.c -o build/o_a9/kern_neon.o
	for f in htp_rt htp_kern htp_fuse16 mbhtp_stub $(HXX); do gcc $(COMMON) -Dk3_kind_names=htp_k3_kind_names -I$(HX)/sdkinc -I$(HX) -I src -c $(HX)/$$f.c -o build/o_a9/$$f.o || exit 1; done
	gcc $(COMMON) -march=armv8.2-a+dotprod+fp16 -DMODELBLASTER_PLATFORM_LINUX -DXK_HTP -DXK_AOCL -DXK_QNN -I$(QNN_INC) -I$(HX)/sdkinc -I$(HX) -I$(AO)/src \
	  -o $@ $(SRCS) src/neon_stub.c src/xk_qnn.c $(RT)/mb_placement.c build/o_a9/*.o $(AO)/build/libaocl.a \
	  -L/home/arduino/vq/syslink -lcdsprpc -lOpenCL -lm -lpthread -ldl

# Spike + pk with the IME kernels: the k3 kernel set (vmadot, smt.vpack) for Spike loaded with the K3 IME
# extension library (spike_ime repo, libsmtime.so; ISA string ..._zvl1024b_xsmtime / _zvl256b_xsmtime), so the
# IME kernels' --check runs without the board. K3_SPIKE: single thread, no TCM / AI DMA / placement.
spike_ime: build/k3ir_spike_ime
build/k3ir_spike_ime: $(SRCS) src/kern_opt.c src/kern_attn.c src/kern_f16.c src/kern_dconv.c src/kern_s8.c src/kern_s8_ref.c src/k3ir.h $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_spike_ime && for f in kern_ref kern_f16 kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_SPIKE -c src/$$f.c -o build/o_spike_ime/$$f.o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_SPIKE \
	  -o $@ src/k3ir.c src/k3mm.c src/rowinv.c src/kern_s8_ref.c src/kern_q8.c src/kern_s8.c src/kern_opt.c build/o_spike_ime/*.o -lm -lpthread

spike: build/k3ir_spike
build/k3ir_spike: $(SRCS) src/kern_opt.c src/kern_attn.c src/kern_f16.c src/k3ir.h $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_spike && for f in kern_ref kern_f16 kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_NO_IME -c src/$$f.c -o build/o_spike/$$f.o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_NO_IME \
	  -o $@ src/k3ir.c src/k3mm.c src/rowinv.c src/kern_s8_ref.c src/kern_q8.c src/kern_opt.c build/o_spike/*.o -lm -lpthread

# AArch64 NEON build for the Arduino VENTUNO Q (QCS8275: 4 Cortex-A78C + 4 Cortex-A55, Armv8.2-A + dotprod + fp16,
# no i8mm / bf16 / SVE): reference kernels + kern_neon.c, static. ACROSS = aarch64 glibc cross prefix (garden:
# aarch64-linux-gnu-, gcc 10 with libc.a). NEONCC compiles kern_neon.c (default clang 18 --target aarch64).
ACROSS  ?= aarch64-linux-gnu-
ACC     ?= $(ACROSS)gcc-10
NEONCC  ?= clang --target=aarch64-linux-gnu
AMARCH  := -march=armv8.2-a+dotprod+fp16
arm: build/k3ir_arm
build/k3ir_arm: $(SRCS) src/kern_neon.c src/neon_stub.c src/k3ir.h $(RT)/mb_placement.c
	mkdir -p build/o_arm && $(NEONCC) $(COMMON) $(AMARCH) -mcpu=cortex-a78 -c src/kern_neon.c -o build/o_arm/kern_neon.o
	$(ACC) $(COMMON) $(AMARCH) -static -DMODELBLASTER_PLATFORM_LINUX -o $@ $(SRCS) src/neon_stub.c $(RT)/mb_placement.c \
	  build/o_arm/kern_neon.o -lm -lpthread
