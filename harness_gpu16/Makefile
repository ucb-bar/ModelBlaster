# harness_gpu16: own fp16 OpenCL kernels for the Adreno 623 (VENTUNO Q). Built on the board (gcc + vendor libOpenCL).
#   make -> build/dlm16 (CLI, multi-kernel student), build/libdlm16.a (for the XPU-RT walker), build/lbench (microbenchmarks)
#   make build/dlm16p -> the persistent two-work-group variant (dlm16.cl; not robust, kept for the record)
CFLAGS ?= -O2 -Wall -Wno-unused-function
all: build/dlm16 build/libdlm16.a build/lbench
build/%_cl.h: src/%.cl
	mkdir -p build && { echo 'static const char $*_cl_src[] ='; \
	  awk '{ gsub(/\\/, "\\\\"); gsub(/"/, "\\\""); print "\"" $$0 "\\n\"" }' $<; echo ';'; } > $@
build/dlm16: src/dlm16.c src/dlm16_rt.c src/dlm16.h build/dlm16m_cl.h build/dlm16_cl.h
	$(CC) $(CFLAGS) -I src -I build -o $@ src/dlm16.c src/dlm16_rt.c -lOpenCL -lm
build/dlm16p: src/dlm16.c src/dlm16p_rt.c src/dlm16.h build/dlm16_cl.h
	$(CC) $(CFLAGS) -I src -I build -o $@ src/dlm16.c src/dlm16p_rt.c -lOpenCL -lm
build/libdlm16.a: src/dlm16_rt.c src/dlm16.h build/dlm16m_cl.h build/dlm16_cl.h
	mkdir -p build/o && $(CC) $(CFLAGS) -I src -I build -c src/dlm16_rt.c -o build/o/dlm16_rt.o && ar rcs $@ build/o/dlm16_rt.o
build/lbench: tools/lbench.c
	mkdir -p build && $(CC) -O2 -o $@ $< -lOpenCL -lm
clean:
	rm -rf build
