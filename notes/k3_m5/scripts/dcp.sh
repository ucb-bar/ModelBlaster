#!/bin/bash
# dcp.sh LOG NET W : per-conv DCPROF table with MMAC and MAC/ns (conv phase)
grep "^D $2 $3 " $1 | grep DCPROF | sed 's/.*DCPROF //' | awk '{split($11,o,"x"); split($7,k,"x"); mac=o[1]*o[2]*$13*$6*k[1]*k[2]/1e6; ti+=$15; tc+=$17; printf "op%-4s ic%-4s %s s%s %-8s n%-4s in %6.1f conv %6.1f  MMAC %6.2f  MAC/ns %5.0f\n",$2,$6,$7,$9,$11,$13,$15,$17,mac,mac*1e3/$17} END {print "TOTAL in", ti, "conv", tc}'
