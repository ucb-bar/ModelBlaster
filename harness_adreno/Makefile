# aocl: Adreno OpenCL backend of the ModelBlaster IR runtime. Built on the board (Ubuntu arm64, gcc, the vendor
# libOpenCL through the ICD loader):   make  -> build/aocl (CLI), build/libaocl.a (backend for the XPU-RT walker)
# the plan interpreter (../interp): its reference kernels and its header; aocl's sources use the old names through
# compat/k3ir.h
MBI     := ../interp
K3INC   := -I $(MBI)/core -I $(MBI)/compat
LIBSRCS := src/aocl_rt.c src/aocl_kern.c src/xk_aocl.c
SRCS    := $(LIBSRCS) $(MBI)/backends/ref/kern_ref.c src/aocl_main.c
CFLAGS  ?= -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function
all: build/aocl build/libaocl.a
build/kernels_cl.h: src/kernels.cl
	mkdir -p build && { echo 'static const char aocl_cl_src[] ='; \
	  awk '{ gsub(/\\/, "\\\\"); gsub(/"/, "\\\""); print "\"" $$0 "\\n\"" }' $<; echo ';'; } > $@
build/aocl: $(SRCS) src/aocl.h src/xk_aocl.h $(MBI)/core/mb_interp.h build/kernels_cl.h
	$(CC) $(CFLAGS) -I src -I build $(K3INC) -o $@ $(SRCS) -lOpenCL -lm
# the backend as a static library for the XPU-RT walker (which links its own kern_ref.c / k3_kind_names; -lOpenCL)
build/libaocl.a: $(LIBSRCS) src/aocl.h src/xk_aocl.h build/kernels_cl.h
	mkdir -p build/o && for f in $(LIBSRCS); do $(CC) $(CFLAGS) -I src -I build $(K3INC) -c $$f -o build/o/$$(basename $$f .c).o || exit 1; done
	ar rcs $@ build/o/*.o
build/gbench: tools/gbench.c
	mkdir -p build && $(CC) -O2 -o $@ $< -lOpenCL -lm
build/ub2: tools/ub2.c
	mkdir -p build && $(CC) -O2 -o $@ $< -lOpenCL -lm
build/dqtest: tools/dqtest.c
	mkdir -p build && $(CC) -O2 -ffp-contract=off -o $@ $< -lOpenCL -lm
build/cbench: tools/cbench.c
	mkdir -p build && $(CC) -O2 -o $@ $< -lOpenCL -lm
clean:
	rm -rf build
