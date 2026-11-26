#!/bin/bash
./mrun.sh da2 A6 $1 "--attn 6"; grep ATTN_PHASES out/A6.prof.txt
./mrun.sh da2 A6p $1 "--attn 6 --pool 1 --fuse-rowq"
./mrun.sh clipseg A6 $1 "--attn 6"
./mrun.sh clipseg A6p $1 "--attn 6 --pool 1 --fuse-rowq"
