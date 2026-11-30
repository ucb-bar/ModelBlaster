#!/bin/bash
# board (inside one board job): paired.sh NET ROUND [ARM] : one round of the paired session for NET, arm order rotated by
# ROUND; with ARM, only that arm (the final session runs one arm per job: bench/final_pair.sh). Prints "ARM net arm"
# before the arm's RESULT lines. Ours = the build in $VQ_STUDY/$BD; QNN arms = board/qref.sh.
# Env from bench/run_b.sh: VQ_STUDY, BD, VQ_MODELS, FD_IN, QNN252_LIB, QNN245_LIB, QNN_CTX.
D=$VQ_STUDY/${BD:-mbhtp}; B=$VQ_STUDY/board; Q=$B/qref.sh
net=$1; r=$2; only=$3
arm() {
  echo "ARM $net $1"
  case $1 in
    q252o|q252|q245) bash $Q $net $1 ;;
    # ours = the defaults of the build (wake dispatch, student fast paths + mailbox-only on whole-graph ranges);
    # ViPlanner: the q8 option words of the round-5 build (REPRODUCE.md 4)
    ours) case $net in
        clip) bash $D/clip.sh lat ;; da2) bash $D/dav2.sh lat ;; dlm) bash $D/student.sh lat ;;
        vipl) HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 bash $D/bench_q8.sh lat $D/plans/p12 ;;
        yolo|dronet|fastdepth) bash $B/cnnlat.sh $net ;; esac ;;
    ours_spin) case $net in
        vipl) HTP_Q8X=0x40805f3 HTP_Q8V=4024574959 bash $D/bench_q8.sh latspin $D/plans/p12 ;;
        *) HTP_SPIN=1 HTP_EXECSPIN=1 HTP_MBOX=1 HTP_FASTTS=1 bash $B/cnnlat.sh $net ;; esac ;;
    ours_noxs) HTP_WAKE=0 HTP_XSPIN=0 HTP_EWAKE_US=-1 arm ours ;;
    ours_oldd) HTP_WAKE=0 arm ours ;;                       # old default dispatch (no wake scheme)
    ours_stu0) HTP_STU=0 HTP_MBONLY=0 arm ours ;;           # student fast paths / mailbox-only off
    ours_att1p) case $net in da2) HTP_TF_ATT1P=1 HTP_TF_NOKC=1 bash $D/dav2.sh lat ;; clip) HTP_TF_ATT1P=1 bash $D/clip.sh lat ;; esac ;;
    ours_nokc) case $net in da2) HTP_TF_RCSWAP=1 HTP_TF_NOKC=1 bash $D/dav2.sh lat ;; clip) HTP_TF_NOKC=1 bash $D/clip.sh lat ;; esac ;;
  esac 2>&1 | grep -E "^RESULT (wall|ddpm|qnn_c1_s0 wall)|^RESULT_POWER"
}
case $net in
  clip) A="ours q252o q245 ours_oldd" ;; da2) A="ours q252o q245 ours_oldd" ;; dlm) A="ours ours_stu0 q252o q245 ours_oldd" ;;
  vipl) A="ours ours_spin ours_oldd q252 q245" ;; yolo) A="ours ours_spin ours_oldd q252 q245" ;;
  dronet) A="ours ours_spin ours_oldd q252o q252 q245" ;; fastdepth) A="ours ours_oldd q252o q252 q245" ;;
esac
if [ -n "$only" ]; then arm $only; exit; fi
arr=($A); n=${#arr[@]}
for i in $(seq 0 $((n-1))); do arm ${arr[$(( (i + r) % n ))]}; done
