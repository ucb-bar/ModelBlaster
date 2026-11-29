# K3 IR runtime.
#   make host                       x86 build, reference kernels (numerics model of the C kernels)
#   make k3 CROSS=<prefix>          riscv64 static build for the K3 (IME + RVV kernels)
#   make spike CROSS=<prefix>       riscv64 static build, reference + RVV kernels only (no IME), for Spike
MBROOT  := $(abspath ..)
RT      := $(MBROOT)/runtime
COMMON  := -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function -I src -I $(RT)
SRCS    := src/k3ir.c src/kern_ref.c src/k3mm.c src/rowinv.c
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
build/k3ir_k3: $(SRCS) src/kern_opt.c src/kern_attn.c src/kern_f16.c src/k3ir.h $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_k3 && for f in kern_ref kern_f16 kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -c src/$$f.c -o build/o_k3/$$f.o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DMODELBLASTER_PLATFORM_LINUX \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -o $@ src/k3ir.c src/k3mm.c src/rowinv.c src/kern_opt.c $(RT)/mb_placement.c build/o_k3/*.o -lm -lpthread

spike: build/k3ir_spike
build/k3ir_spike: $(SRCS) src/kern_opt.c src/kern_attn.c src/kern_f16.c src/k3ir.h $(RT)/mb_hwdesc.h $(RT)/mb_blis.h
	mkdir -p build/o_spike && for f in kern_ref kern_f16 kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_NO_IME -c src/$$f.c -o build/o_spike/$$f.o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_NO_IME \
	  -o $@ src/k3ir.c src/k3mm.c src/rowinv.c src/kern_opt.c build/o_spike/*.o -lm -lpthread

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
