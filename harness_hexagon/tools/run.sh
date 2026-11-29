#!/bin/bash
# board side (under scripts/vq_lock.sh): run the htp binary with the skel on the DSP library path
cd /home/arduino/vq/hexagon/mbhtp
export ADSP_LIBRARY_PATH="/home/arduino/vq/hexagon/mbhtp;$ADSP_LIBRARY_PATH"
exec ./htp "$@"
