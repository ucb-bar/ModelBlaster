#!/bin/bash
# gb.sh: a batch of gbench runs on the board (lines of "FILE KERNEL MODE M N K TM TN LX LY [DEFINES]" on stdin)
cd /home/arduino/vq/aocl/harness_adreno; export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd
make -s build/gbench >/dev/null
while read -r l; do [ -z "$l" ] && continue; timeout 60 ./build/gbench $l 2>&1 | grep -E "^GB|FAIL|err|rror" | head -5; done
