#!/bin/bash
# Build the DSP skel libmbhtp_skel.so with the Hexagon SDK 6.4.0.2 (local only, Qualcomm license: never commit the
# SDK, the generated stub/skel or the built .so). SDK paths: $MBHTP_SDK_ENV (default: the VENTUNO sdk_env.sh).
set -e
cd "$(dirname "$0")"
source "${MBHTP_SDK_ENV:-/scratch/dima/ventuno/hexagon/sdk_env.sh}"
mkdir -p build/gen build/dsp
$QAIC -mdll -o build/gen -I$HEXAGON_SDK_ROOT/incs -I$HEXAGON_SDK_ROOT/incs/stddef src/mbhtp.idl
CF="-mv75 -mhvx -mhvx-length=128B -mhmx -mhvx-ieee-fp -O2 -fpic -G0 -Wall -Wno-unused-function $HEX_INC -Ibuild/gen ${MBHTP_DSP_CFLAGS:-}"
OBJ=""
for f in build/gen/mbhtp_skel.c dsp/*.c; do
  # the opt-in unit trace recorder (dsp/mbhtp_ut.c) links only into -DMBH_UNITTRACE builds (default skel unchanged)
  case "$f:${MBHTP_DSP_CFLAGS:-}" in dsp/mbhtp_ut.c:*MBH_UNITTRACE*) ;; dsp/mbhtp_ut.c:*) continue ;; esac
  case "$f:${MBHTP_DSP_CFLAGS:-}" in dsp/mbhtp_corner.c:*MBH_FIXED_CORNERS*) ;; dsp/mbhtp_corner.c:*) continue ;; esac
  o=build/dsp/$(basename ${f%.c}).o; $HEXCC $CF -c $f -o $o; OBJ="$OBJ $o"
done
$HEXCC $HEX_SOFLAGS -o build/libmbhtp_skel.so -Wl,-soname=libmbhtp_skel.so $OBJ -lc
echo built build/libmbhtp_skel.so
