#!/bin/bash
# clcheck.sh FILE.cl [extra -D...]: OpenCL C 3.0 syntax / type check on garden (clang-18), with the weight file's defines.
W=${G16_W:-/scratch2/dima/vq_gpu_kern/up/dlm16/dlm16.w}
DEFS=$(python3 -c "
import struct;f=open('$W','rb');f.read(8);h=struct.unpack('<4I',f.read(16));print(f.read(h[3]).decode())")
F=$1; shift
clang -x cl -cl-std=CL3.0 -Xclang -finclude-default-header \
  -Xclang -cl-ext=+cl_khr_fp16,+__opencl_c_generic_address_space,+__opencl_c_atomic_order_acq_rel,+__opencl_c_atomic_scope_device,+__opencl_c_images,+__opencl_c_read_write_images,+__opencl_c_program_scope_global_variables,+__opencl_c_atomic_order_seq_cst,+__opencl_c_atomic_scope_all_devices,+__opencl_c_fp64 \
  -fsyntax-only -Wall -Wno-unused-variable $DEFS "$@" $F
