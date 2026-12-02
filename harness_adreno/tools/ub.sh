#!/bin/bash
# ub.sh: a batch of ub2 runs on the board (lines "[ENV=.. ...] FILE.cl KERNEL GX GY LX LY OPS [opts]" on stdin)
cd /home/arduino/vq/aocl/harness_adreno; export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd
make -s build/ub2 >/dev/null
while read -r l; do [ -z "$l" ] && continue; case $l in \#*) echo "$l"; continue;; esac
  env $(echo "$l" | grep -oE '^([A-Z_]+=[^ ]+ )+') timeout 60 ./build/ub2 $(echo "$l" | sed -E 's/^([A-Z_]+=[^ ]+ )+//') 2>&1 | grep -E "^UB|FAIL|err|rror" | head -8; done
