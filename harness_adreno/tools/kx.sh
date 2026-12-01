#!/bin/bash
# kx.sh SECTION [OUT]: kernels.cl's common prelude + one section as a standalone .cl (for gbench / ub2)
cd "$(dirname "$0")/.."; o=${2:-build/k_$1.cl}; mkdir -p build
awk -v s="$1" '/^\/\/@@ /{on=($2=="common"||$2==s)} on' src/kernels.cl > $o; echo $o
