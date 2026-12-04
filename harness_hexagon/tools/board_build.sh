#!/bin/bash
# board: build the htp host binary (gcc, libcdsprpc from the stock qcom-fastrpc1 via vq/syslink)
cd "$(dirname "$0")"
gcc -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function -Isdkinc -I. -o htp \
  htp_main.c htp_rt.c htp_kern.c htp_fuse16.c htp_tf.c htp_dav4.c htp_q8.c htp_fd.c htp_hexp.c htp_multi.c htp_cut.c htp_reuse.c htp_hoist.c htp_llm.c kern_ref.c kern_s8_ref.c mbhtp_stub.c -L${VQ_CDSPRPC_DIR:-/home/arduino/vq/syslink} -lcdsprpc -lm -ldl -lpthread 2>&1 | grep -v '^$'
ls -la htp | cut -c1-80
