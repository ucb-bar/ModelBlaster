#!/bin/bash
# gm5.sh TAG SPEC... : k3ir_m5 default-path gates (as the A37 gm4.sh): SPEC = NET:CHECKKINDS:WIDTHS
#  1. --check on k3ir_m5 at X 0-7 / A 8-15 (CHECKKINDS)   2. byte identity k3ir_m5 vs k3ir_m4 (A37 build, md5 539a71f9) at
#  every listed plan width (same input, iters 1, cmp on the board). Runs in /root/dima_k3_vsros_a9 (read-only use of its
#  plans and inputs); dumps go to /root/dima_k3_m5/out/TAG and are removed after the comparison (this round's files).
D=/root/dima_k3_m5; T=$1; shift; O=$D/out/$T
[ -e $O ] && { echo "REFUSE $O exists"; exit 3; }
mkdir -p $O; cd /root/dima_k3_vsros_a9 || exit 2
M5=$D/bin/k3ir_m5; M4=/root/dima_k3_vsros_a9/k3ir_m4; md5sum $M5 $M4
cmd() {
  case $1 in
    mlp_control|mlp_control_sd) p=plans/$1/fp32; echo "run $p.plan $p.wblob $p.cblob --in $p.in.bin";;
    loco) echo "ddpm dlm/int8/pk.plan dlm/int8/pk.wblob dlm/int8/pk.cblob --win dlm/win_5.bin --sched dlm/sched_5.bin --temb dlm/temb.bin --fuse-rowq --attn 1";;
    vipl) echo "run vipl/mixed_nhwc/pk.plan vipl/mixed_nhwc/pk.wblob vipl/mixed_nhwc/pk.cblob --in vipl/in1.bin";;
    da2) echo "run da2/mixnhwc2/pk.plan da2/mixnhwc2/pk.wblob da2/mixnhwc2/pk.cblob --in da2/in1.bin --attn 6";;
    *) p=plans/$1/mixed_nhwc; echo "run $p.plan $p.wblob $p.cblob --in $p.in.bin";;
  esac; }
place() { k=${1:0:1}; w=${1:1}; if [ $k = X ]; then echo "--cpus 0-$((w-1)) --backend x100"; else echo "--cpus 8-$((7+w)) --backend a100"; fi; }
for s in "$@"; do IFS=: read n ck ws <<< "$s"; C=$(cmd $n)
  for k in $(echo $ck | grep -o .); do
    timeout 400 $M5 $C $(place ${k}8) --pool 1 --iters 1 --warm 0 --check > $O/chk.log 2>&1
    echo "CHK $n ${k}8 rc=$? $(grep -hE '^RESULT|MISMATCH' $O/chk.log | head -2 | tr '\n' ' ')"
  done
  for w in ${ws//,/ }; do
    timeout 300 $M4 $C $(place $w) --pool 1 --iters 1 --warm 0 --out $O/a.bin > /dev/null 2>&1 || echo "RUNFAIL $n $w m4"
    timeout 300 $M5 $C $(place $w) --pool 1 --iters 1 --warm 0 --out $O/b.bin > /dev/null 2>&1 || echo "RUNFAIL $n $w m5"
    cmp -s $O/a.bin $O/b.bin && echo "ID $n $w SAME" || echo "ID $n $w DIFF"
    rm -f $O/a.bin $O/b.bin
  done
done
rm -f $O/chk.log; rmdir $O
echo GM5_DONE $T
