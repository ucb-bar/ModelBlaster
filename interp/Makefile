# ModelBlaster plan interpreter (mb-interp): runs packed ModelBlaster IR plans (pack_ir.py) at run time.
#   make host                       x86 build, reference back end (numerics model of the C kernels)  -> build/mb-interp_host
#   make k3 CROSS=<prefix>          riscv64 static build for the K3 (K3 back end: IME + RVV)          -> build/mb-interp_k3
#   make spike CROSS=<prefix>       riscv64 static, reference + RVV kernels only (no IME), for Spike  -> build/mb-interp_spike
#   make spike_ime CROSS=<prefix>   riscv64 static, IME + RVV kernels, for Spike + the K3 IME ext.    -> build/mb-interp_spike_ime
#   make arm                        aarch64 static (VENTUNO Q CPU kinds, NEON back end)              -> build/mb-interp_arm
#   make ventuno                    VENTUNO Q board-native: NEON + QNN contexts (+ ORT)               -> build/mb-interp_vq
#   make ventuno_a9 HX=.. AO=..     VENTUNO Q board-native: + own-kernel htp and aocl kinds           -> build/mb-interp_vqa9
# Layout: core/ (interpreter, legacy interpreter walker, rowinv), backends/<target>/ (ref, k3, neon, htp, ort),
# compat/ (deprecated k3ir.h). Deprecated for one release: every build/mb-interp_<t> also gets the old name
# build/k3ir_<t> (symlink), and ../harness_k3ir is a symlink to this directory.
MBROOT  := $(abspath ..)
RT      := $(MBROOT)/runtime
COMMON  := -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function -I core -I backends/ref -I backends/k3 \
           -I backends/neon -I backends/htp -I backends/ort -I $(RT)
CORE    := core/mb_interp.c core/mb_interp_mm.c core/rowinv.c
REF     := backends/ref/kern_ref.c backends/ref/kern_s8_ref.c
K3BE    := backends/k3/kern_opt.c backends/k3/kern_attn.c backends/k3/kern_f16.c backends/k3/kern_dconv.c backends/k3/kern_s8.c
NEON    := backends/neon/kern_neon.c backends/neon/neon_stub.c
HDR     := core/mb_interp.h
# CROSS: prefix of a riscv64 glibc toolchain with static libs (SpacemiT toolchain v1.1.2 used for the K3)
CROSS   ?= riscv64-unknown-linux-gnu-
alias    = @ln -sf mb-interp_$(1) build/k3ir_$(1)

host: build/mb-interp_host
	$(call alias,host)
build/mb-interp_host: $(CORE) $(REF) backends/ref/kern_stub.c $(HDR)
	mkdir -p build && gcc $(COMMON) -o $@ $(CORE) $(REF) backends/ref/kern_stub.c -lm -lpthread

# fp16 storage (kern_f16.c, the reference wrapper's _Float16 conversions in kern_ref.c, kern_attn.c's in-place binary16
# operands): Zfh + Zvfh, which both K3 core kinds implement; the int8 / fp32 sources keep their -march
F16MARCH := rv64gcv_zfh_zvfh_zicbop_zicboz
k3: build/mb-interp_k3
	$(call alias,k3)
build/mb-interp_k3: $(CORE) $(REF) $(K3BE) $(HDR) $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_k3 && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -c backends/$$f.c -o build/o_k3/$$(basename $$f).o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DMODELBLASTER_PLATFORM_LINUX \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -o $@ $(CORE) backends/ref/kern_s8_ref.c backends/k3/kern_s8.c backends/k3/kern_opt.c \
	  $(RT)/mb_placement.c build/o_k3/*.o -lm -lpthread

# Spike + pk with the IME kernels (the spike_ime extension library, ISA ..._zvl1024b_xsmtime / _zvl256b_xsmtime):
# single thread, no TCM / AI DMA / placement (K3_SPIKE)
spike_ime: build/mb-interp_spike_ime
	$(call alias,spike_ime)
build/mb-interp_spike_ime: $(CORE) $(REF) $(K3BE) $(HDR) $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_spike_ime && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_SPIKE -c backends/$$f.c -o build/o_spike_ime/$$(basename $$f).o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_SPIKE \
	  -o $@ $(CORE) backends/ref/kern_s8_ref.c backends/k3/kern_s8.c backends/k3/kern_opt.c build/o_spike_ime/*.o -lm -lpthread

spike: build/mb-interp_spike
	$(call alias,spike)
build/mb-interp_spike: $(CORE) $(REF) backends/k3/kern_opt.c backends/k3/kern_attn.c backends/k3/kern_f16.c $(HDR) $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_spike && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_NO_IME -c backends/$$f.c -o build/o_spike/$$(basename $$f).o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_NO_IME \
	  -o $@ $(CORE) backends/ref/kern_s8_ref.c backends/k3/kern_opt.c build/o_spike/*.o -lm -lpthread

# AArch64 NEON build for the Arduino VENTUNO Q (QCS8275: 4 Cortex-A78C + 4 Cortex-A55, Armv8.2-A + dotprod + fp16,
# no i8mm / bf16 / SVE): reference kernels + the NEON back end, static. ACROSS = aarch64 glibc cross prefix (garden:
# aarch64-linux-gnu-, gcc 10 with libc.a). NEONCC compiles kern_neon.c (default clang 18 --target aarch64).
ACROSS  ?= aarch64-linux-gnu-
ACC     ?= $(ACROSS)gcc-10
NEONCC  ?= clang --target=aarch64-linux-gnu
AMARCH  := -march=armv8.2-a+dotprod+fp16
arm: build/mb-interp_arm
	$(call alias,arm)
build/mb-interp_arm: $(CORE) $(REF) $(NEON) $(HDR) $(RT)/mb_placement.c
	mkdir -p build/o_arm && $(NEONCC) $(COMMON) $(AMARCH) -mcpu=cortex-a78 -c backends/neon/kern_neon.c -o build/o_arm/kern_neon.o
	$(ACC) $(COMMON) $(AMARCH) -static -DMODELBLASTER_PLATFORM_LINUX -o $@ $(CORE) $(REF) backends/neon/neon_stub.c \
	  $(RT)/mb_placement.c build/o_arm/kern_neon.o -lm -lpthread

# VENTUNO Q (QCS8275, aarch64 Linux), built natively on the board: the NEON back end on the A78 / A55 cores + QNN
# context graphs as a kernel kind (xk_qnn.c, QAIRT dlopen'ed at run time; QNN_INC = the QAIRT include/QNN directory).
QNN_INC ?= /home/arduino/vq/qairt-2.45/include/QNN
VQFLAGS := -march=armv8.2-a+dotprod+fp16 -DMODELBLASTER_PLATFORM_LINUX -DXK_QNN -I$(QNN_INC)
# VQNEONCC compiles kern_neon.c (board gcc 13)
VQNEONCC ?= gcc
# ORT_INC / ORT_LIB (vsros A10): ONNX Runtime C API headers and the library (board venv wheel, SONAME libonnxruntime.so.1).
ORT_INC ?= /home/arduino/vq/vsros/a7/rt/inc_ort
ORT_LIB ?= /home/arduino/vq/vsros/a7/rt/lib
# the ORT unit is built in only when the ORT headers are present (ORT=0 forces it off; without it `model ... ort` exits)
ORT ?= $(if $(wildcard $(ORT_INC)/onnxruntime_c_api.h),1,0)
ifeq ($(ORT),1)
VQORT := -DXK_ORT -I$(ORT_INC) backends/ort/xk_ort.c -L$(ORT_LIB) -l:libonnxruntime.so.1 -Wl,-rpath,$(ORT_LIB)
endif
ventuno: build/mb-interp_vq build/xk_probe
	$(call alias,vq)
build/mb-interp_vq: $(CORE) $(REF) $(NEON) backends/htp/xk_qnn.c backends/htp/xk_qnn.h $(HDR)
	mkdir -p build/o_vq && $(VQNEONCC) $(COMMON) $(VQFLAGS) -mcpu=cortex-a78 -c backends/neon/kern_neon.c -o build/o_vq/kern_neon.o
	gcc $(COMMON) $(VQFLAGS) -o $@ $(CORE) $(REF) backends/neon/neon_stub.c backends/htp/xk_qnn.c $(RT)/mb_placement.c \
	  build/o_vq/kern_neon.o $(VQORT) -lm -lpthread -ldl
build/xk_probe: backends/htp/xk_probe.c backends/htp/xk_qnn.c backends/htp/xk_qnn.h
	mkdir -p build && gcc -O2 -Wall $(VQFLAGS) -I backends/htp -o $@ backends/htp/xk_probe.c backends/htp/xk_qnn.c -lm -lpthread -ldl

# A9 (vsros sweep): the VENTUNO walker with our own accelerator kinds: NEON CPU kinds B / L, htp on the v75 NPU
# (harness_hexagon host side; DSP skel built on garden, SDK) and aocl on the Adreno 623 (harness_adreno). Built natively
# on the board from a staged tree: HX = harness_hexagon staging dir (htp sources, qaic stub, SDK headers), AO =
# harness_adreno dir (build/libaocl.a). QNN contexts only for the vendor-kernel units Dima allows (Q277). The staged
# harness sources use the old interpreter names through compat/k3ir.h; their kind-name table is renamed by -D.
HX ?= ../htp
# A20: the q8 (static W8A8 ViPlanner) htp tree adds htp_q8.c; trees staged from harness_hexagon after the ventuno-htp
# merge also carry htp_tf.c, htp_dav4.c and htp_fd.c, which htp_rt.c / htp_fuse16.c call (each compiled when present)
HXX := $(foreach f,htp_q8 htp_tf htp_dav4 htp_fd,$(if $(wildcard $(HX)/$(f).c),$(f),))
AO ?= ../aocl/harness_adreno
ventuno_a9: build/mb-interp_vqa9
	$(call alias,vqa9)
build/mb-interp_vqa9: $(CORE) $(REF) $(NEON) $(HDR)
	mkdir -p build/o_a9 && gcc $(COMMON) -march=armv8.2-a+dotprod+fp16 -mcpu=cortex-a78 -DMODELBLASTER_PLATFORM_LINUX -c backends/neon/kern_neon.c -o build/o_a9/kern_neon.o
	for f in htp_rt htp_kern htp_fuse16 mbhtp_stub $(HXX); do gcc $(COMMON) -Dk3_kind_names=htp_k3_kind_names \
	  -Dmbpi_kind_names=htp_k3_kind_names -I$(HX)/sdkinc -I$(HX) -I compat -c $(HX)/$$f.c -o build/o_a9/$$f.o || exit 1; done
	gcc $(COMMON) -march=armv8.2-a+dotprod+fp16 -DMODELBLASTER_PLATFORM_LINUX -DXK_HTP -DXK_AOCL -DXK_QNN -I$(QNN_INC) -I$(HX)/sdkinc -I$(HX) \
	  -I$(AO)/src -I compat -o $@ $(CORE) $(REF) backends/neon/neon_stub.c backends/htp/xk_qnn.c $(RT)/mb_placement.c build/o_a9/*.o \
	  $(AO)/build/libaocl.a -L/home/arduino/vq/syslink -lcdsprpc -lOpenCL -lm -lpthread -ldl

.PHONY: host k3 spike spike_ime arm ventuno ventuno_a9
