#!/bin/bash
# board: build the ovh probe (htp runtime + xk_qnn) in its own dir; QAIRT headers from the board runtime
cd "$(dirname "$0")"
gcc -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function -Isdkinc -I. -I${QNN_INC:-/home/arduino/vq/qairt-2.45/include/QNN} -o ovh \
  ovh_main.c htp_rt.c htp_kern.c htp_fuse16.c htp_tf.c htp_dav4.c htp_q8.c htp_fd.c htp_hexp.c kern_ref.c kern_s8_ref.c mbhtp_stub.c xk_qnn.c -L${VQ_CDSPRPC_DIR:-/home/arduino/vq/syslink} -lcdsprpc -lm -ldl -lpthread 2>&1 | grep -v '^$'
ls -la ovh | cut -c1-80
