#!/bin/bash
# board side (under scripts/vq_lock.sh): run the htp binary with the skel on the DSP library path
cd "$(dirname "$0")"
export ADSP_LIBRARY_PATH="$PWD;$ADSP_LIBRARY_PATH"
exec ./htp "$@"
