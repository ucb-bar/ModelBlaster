#!/bin/bash
# garden: acc.sh MODEL TAG -- fetch the board output out/TAG.bin (htp run --out / ddpm --out / chunk --out) and score
# it with the K3 metric scripts (the same scorers as aocl/acc.sh: vipl waypoint error, clip IoU, da2 abs-rel, dlm
# idx8 error, svla open-loop action error).
m=$1; T=$2; O=/scratch/dima/ventuno/hexagon/mbhtp_out; mkdir -p $O
SSHO="-o BatchMode=yes -p 22624 -i $HOME/.ssh/ventuno_q"
rsync -a -e "ssh $SSHO" arduino@127.0.0.1:${MBHTP_BOARD_DIR:-/home/arduino/vq/hexagon/mbhtp}/out/$T.bin $O/ || exit 1
PY=/scratch/dima/claude_mb/env311/bin/python
case $m in
 vipl) MB=/scratch2/dima/k3_stacks/modelblaster $PY /scratch2/dima/k3_stacks/scripts/vipl_acc.py outs $O/$T.bin ;;
 clip) $PY /scratch2/dima/k3_fp16/scripts/img_acc.py clip $O/$T.bin ;;
 da2)  $PY /scratch2/dima/k3_fp16/scripts/img_acc.py da2 $O/$T.bin ;;
 dlm)  $PY /scratch2/dima/mb_k3_ports/work/dlm/err.py /scratch2/dima/mb_k3_ports/work/dlm 5 $O/$T.bin ;;
 svla) A=$O/acts_$T; mkdir -p $A; cp $O/$T.bin $A/acts_L6.bin; cp /scratch2/dima/k3_fp16/work/board/svla/obs_L6.json $A/
       ln -sfn /scratch2/dima/smolvla_gate/results/i8/w/obs/L6 $O/svla_obs/L6 2>/dev/null || { mkdir -p $O/svla_obs; ln -sfn /scratch2/dima/smolvla_gate/results/i8/w/obs/L6 $O/svla_obs/L6; }
       cd "$(dirname "$0")/../../harness_k3ir" && $PY chunk_summary.py $O/svla_obs /scratch2/dima/smolvla_gate/runs_aws/rb-sg-2/U2/stats.json htp=$A ;;
esac
