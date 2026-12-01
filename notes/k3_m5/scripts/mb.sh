#!/bin/bash
# mb.sh BIN "ARGSETS" : run a microbenchmark binary once per ';'-separated argument set
cd /root/dima_k3_m5; B=$1; IFS=';' read -ra AS <<< "$2"
echo "MB bin=$B md5=$(md5sum bin/$B | cut -c1-8) load=$(cut -d' ' -f1 /proc/loadavg)"
for a in "${AS[@]}"; do timeout 120 ./bin/$B $a > out/mb_$$.txt 2>&1; echo "rc=$?"; tail -40 out/mb_$$.txt; done
echo MB_DONE
