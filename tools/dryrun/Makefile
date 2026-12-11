# tools/dryrun: x86 builds of the backends' host-side preparation (placement, fusion, op tables, arena sizes)
# against stub device libraries, so a plan's placement is known without a board or a vendor SDK.
#   make                 build/mb_htp_dry (harness_hexagon/src host runtime) + build/mb_aocl_dry (harness_adreno)
# Only host C is compiled: the DSP skel and the OpenCL kernels are never built here.
MB      := $(abspath ../..)
HX      := $(MB)/harness_hexagon/src
K3      := $(MB)/harness_k3ir/src
# consolidated (MERGE_LOG K3-CONSUMERS): K3 = the deprecated interp/src shim (old names); kern_q8.c added since kern_ref.c
# calls the K1 line's q8 reference (k3_q8_ref).
AO      := $(MB)/harness_adreno/src
CFLAGS  := -O1 -g -ffp-contract=off -fno-strict-aliasing -w
# htp_rt.c reads the aarch64 counter / issues barriers in its run-time paths (never reached by htp_prepare): the build
# compiles a copy with those inline-asm statements replaced (counter reads -> 0, dmb -> __sync_synchronize) and
# refuses to build if any other inline asm is left.
HTPSRC  := build/htp_rt_x86.c $(addprefix $(HX)/,htp_kern.c htp_fuse16.c htp_tf.c htp_dav4.c htp_q8.c htp_fd.c htp_hexp.c \
           htp_multi.c htp_cut.c htp_reuse.c htp_hoist.c) $(K3)/kern_ref.c $(K3)/kern_s8_ref.c $(K3)/kern_q8.c

AOSRC   := $(addprefix $(AO)/,aocl_rt.c aocl_kern.c aocl_cnn.c) $(K3)/kern_ref.c $(K3)/kern_s8_ref.c $(K3)/kern_q8.c

all: build/mb_htp_dry build/mb_aocl_dry

build/htp_rt_x86.c: $(HX)/htp_rt.c
	mkdir -p build && sed -e 's/__asm__ volatile("mrs %0, cntvct_el0" : "=r"(\([a-z0-9]*\)))/\1 = 0/g' \
	  -e 's/__asm__ volatile("dmb sy" ::: "memory")/__sync_synchronize()/g' $< > $@.tmp
	! grep -n '__asm__' $@.tmp
	echo '#line 1 "$<"' | cat - $@.tmp > $@ && rm -f $@.tmp

build/mb_htp_dry: htp_dry.c htp_stub.c $(HTPSRC) $(wildcard $(HX)/*.h) $(wildcard sdkstub/*.h)
	mkdir -p build && gcc $(CFLAGS) -Isdkstub -I$(HX) -I$(K3) -o $@ htp_dry.c htp_stub.c $(HTPSRC) -lm -lpthread

build/kernels_cl.h: $(AO)/kernels.cl
	mkdir -p build && { echo 'static const char aocl_cl_src[] ='; \
	  awk '{ gsub(/\\/, "\\\\"); gsub(/"/, "\\\""); print "\"" $$0 "\\n\"" }' $<; echo ';'; } > $@

build/mb_aocl_dry: aocl_dry.c cl_stub.c $(AOSRC) $(wildcard $(AO)/*.h) build/kernels_cl.h
	gcc $(CFLAGS) -Ibuild -I$(AO) -I$(K3) -o $@ aocl_dry.c cl_stub.c $(AOSRC) -lm -lpthread

clean:
	rm -rf build
.PHONY: all clean
