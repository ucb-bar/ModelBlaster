#!/bin/bash
# space.sh [RM_LIST]: report board free space and this round's footprint; with RM_LIST, delete ONLY those paths
# inside /root/dima_k3_m5 (files this round created)
cd /root/dima_k3_m5 || exit 2
df -Pm / | tail -1; du -sm . bin out plans_s8 2>/dev/null
for f in "$@"; do case "$f" in /*|*..*) echo "skip $f";; *) [ -e "$f" ] && rm -rf -- "$f" && echo "removed $f";; esac; done
df -Pm / | tail -1
