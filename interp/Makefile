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
K3BE    := backends/k3/kern_opt.c backends/k3/kern_attn.c backends/k3/kern_f16.c backends/k3/kern_hime.c backends/k3/kern_dconv.c backends/k3/kern_s8.c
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
build/mb-interp_spike: $(CORE) $(REF) backends/k3/kern_opt.c backends/k3/kern_attn.c backends/k3/kern_f16.c backends/k3/kern_hime.c $(HDR) $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_spike && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_NO_IME -c backends/$$f.c -o build/o_spike/$$(basename $$f).o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_NO_IME \
	  -o $@ $(CORE) backends/ref/kern_s8_ref.c backends/k3/kern_opt.c build/o_spike/*.o -lm -lpthread

.PHONY: host k3 spike spike_ime
# suite-ports (hw-suite H9 K3 walker): `make k3su CROSS=.. SU=<units dir>` -> build/mb-interp_k3su = the k3 build + MM_SU
# (libsuite_units model type `su`: su units, Sam's emap / both gmpc builds, whisper.cpp speech; OpenMP regions on the
# walker team through su_gomp.c, no libgomp), static C++ link for whisper.cpp / ggml.
SU ?= /scratch2/dima/suite_ports/units
SUSPEECH ?= /scratch2/dima/k3_lang/build/speech_rvv
SULIBS = $(SU)/build/k3/libsu_k3_shim.a $(SUSPEECH)/libxs_speech.a $(SUSPEECH)/whisper/src/libwhisper.a \
  $(SUSPEECH)/whisper/ggml/src/libggml.a $(SUSPEECH)/whisper/ggml/src/libggml-cpu.a $(SUSPEECH)/whisper/ggml/src/libggml-base.a
k3su: build/mb-interp_k3su
build/mb-interp_k3su: $(CORE) $(REF) $(K3BE) $(HDR) $(RT)/mb_hwdesc.h $(RT)/mb_blis.h $(SU)/build/k3/libsu_k3_shim.a
	mkdir -p build/o_k3su && for f in ref/kern_ref k3/kern_f16 k3/kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -c backends/$$f.c -o build/o_k3su/$$(basename $$f).o || exit 1; done
	for f in $(CORE) backends/ref/kern_s8_ref.c backends/k3/kern_s8.c backends/k3/kern_opt.c $(RT)/mb_placement.c; do \
	  $(CROSS)gcc $(COMMON) -I $(SU)/include -march=rv64gcv_zicbop_zicboz -mabi=lp64d -DMODELBLASTER_PLATFORM_LINUX \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -DMM_SU -c $$f -o build/o_k3su/$$(basename $$f .c).mo || exit 1; done
	$(CROSS)g++ -static -o $@ build/o_k3su/*.mo build/o_k3su/*.o $(SULIBS) -lm -lpthread
.PHONY: k3su

