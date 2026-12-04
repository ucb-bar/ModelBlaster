#!/bin/bash
# mmt.sh BIN TAG : walker dc=16 tests. 1) --units (cut safety, dc labels); 2) per net: dc16 model on the A8 / A1 group
# tables, dumps compared with `run --dc 16` at the same width; default model on X8 / A8 vs `run` (no dc); 3) a dc model
# on an X table must be refused.
cd /root/dima_k3_m5; B=$1; T=$2; O=out/$T; [ -e $O ] && { echo "REFUSE $O exists"; exit 3; }; mkdir -p $O
echo "MMT bin=$B md5=$(md5sum bin/$B | cut -c1-8)"
./bin/$B mm --models models_t1.txt --tables tabs/prof_yolov8_nano_dc16_A1.txt --out $O/u --units --kinds XA > $O/units.log 2>&1; echo "units rc=$?"
grep -E "^MMMODEL" $O/units.log
for n in yolov8_nano yolov8_nano_sh; do p=plans/$n/mixed_nhwc
  for w in A1 A8; do c=$([ $w = A1 ] && echo 8 || echo 8-15)
    ./bin/$B mm --models models_t1.txt --tables tabs/prof_${n}_dc16_$w.txt --out $O/mm_${n}_dc16_$w --dump $O/d_${n}_dc16_$w > $O/mm_${n}_dc16_$w.log 2>&1; echo "mm $n dc16 $w rc=$? $(grep -cE '^RESULT' $O/mm_${n}_dc16_$w.log) $(grep -E 'MMMODEL '${n}_dc16' ' $O/mm_${n}_dc16_$w.log)"
    ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin --cpus $c --backend a100 --pool 1 --iters 1 --warm 0 --dc 16 --out $O/r_${n}_dc16_$w.bin > /dev/null 2>&1
    cmp -s $O/d_${n}_dc16_$w.${n}_dc16.out $O/r_${n}_dc16_$w.bin && echo "MMCMP $n dc16 $w SAME" || echo "MMCMP $n dc16 $w DIFF"
  done
  for w in X8 A8; do c=$([ $w = X8 ] && echo "0-7 --backend x100" || echo "8-15 --backend a100")
    ./bin/$B mm --models models_t1.txt --tables tabs/prof_${n}_$w.txt --out $O/mm_${n}_$w --dump $O/d_${n}_$w > $O/mm_${n}_$w.log 2>&1; echo "mm $n default $w rc=$?"
    ./bin/$B run $p.plan $p.wblob $p.cblob --in $p.in.bin --cpus $c --pool 1 --iters 1 --warm 0 --out $O/r_${n}_$w.bin > /dev/null 2>&1
    cmp -s $O/d_${n}_$w.$n.out $O/r_${n}_$w.bin && echo "MMCMP $n default $w SAME" || echo "MMCMP $n default $w DIFF"
  done
done
./bin/$B mm --models models_t1.txt --tables tabs/bad_dc_X8.txt --out $O/bad > $O/bad.log 2>&1; echo "bad rc=$? $(head -c 200 $O/bad.log)"
grep -h "^RESULT\|^MMSTAT" $O/mm_*dc16_A8.log | head -4
echo MMT_DONE
