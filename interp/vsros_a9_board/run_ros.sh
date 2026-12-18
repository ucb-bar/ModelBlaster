#!/bin/bash
# run_ros.sh ARM CELL NAME : ROS 2 arms, one ros2_synth process per network (rclcpp node + SingleThreadedExecutor),
# common origin T0 = CLOCK_MONOTONIC now + LEAD s, SCHED_OTHER, Fast DDS (rmw_fastrtps_cpp), localhost only.
#   ARM def   (A5 default): no affinity, no --cpus (k3ir default: one unplaced worker), no AI-thread registration,
#             x100 kernels (cfg CPUS / BACKEND columns ignored)
#   ARM tuned_blk (A19): as tuned, ros/ros2_synth_blk (libk3ir_blk.a) with --pool-block 1 (blocking pool waits)
#   ARM tuned (A6): k3ir --cpus <team> --backend <kind> (one worker per team core; A100 teams register via
#             set_ai_thread), no process affinity
#   ARM@SUF (A35): any arm above with ros/ros2_synth_SUF (built against libk3ir_SUF.a) in place of ros2_synth / ros2_synth_blk
# cfg/CELL.ARM line: NODE PERIOD_MS N_INST DEADLINE_MS CPUS BACKEND -- k3ir args
ARM=${1%@*}; RSUF=; [ "$ARM" != "$1" ] && RSUF=${1#*@}; C=$2; N=$3; LEAD=${LEAD:-10}
[ -n "$N" ] || exit 2
cd /root/dima_k3_vsros_a9 || exit 2
O=out/$N
# never delete on the board: a run directory that exists already is refused (every run gets a new name)
if [ -e "$O" ]; then echo "$N REFUSED: $O exists (choose a new run name; nothing is deleted)"; exit 3; fi
mkdir -p $O
R=/root/dima_k3_ros2/ros/root; H=$R/opt/ros/humble
export LD_LIBRARY_PATH=$H/lib:$H/lib/riscv64-linux-gnu:$R/usr/lib/riscv64-linux-gnu
export AMENT_PREFIX_PATH=$H ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=94 ROS_LOG_DIR=$O/roslog RCUTILS_LOGGING_USE_STDOUT=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
timeout 30 bash $H/bin/fastdds shm clean > $O/shmclean 2>&1
T0=$(( $(python3 -c 'import time; print(time.clock_gettime_ns(time.CLOCK_MONOTONIC))') + LEAD * 1000000000 ))
echo $T0 > $O/t0
grep '^cpu[0-9]' /proc/stat > $O/stat0
pids=""
while read -r node per ni dl cpus be dd rest; do
  [ -z "$node" ] || [ "${node:0:1}" = "#" ] && continue
  if [ "$ARM" = def ]; then place="--backend x100"; else place="--cpus $cpus --backend $be"; fi
  RB=ros/ros2_synth; [ "$ARM" = tuned_blk ] && { RB=ros/ros2_synth_blk; place="$place --pool-block 1 --pool-spin-us 200"; }
  [ -n "$RSUF" ] && RB=ros/ros2_synth_$RSUF
  kp=$per; [ "$per" = 0 ] && kp=1000
  timeout -s KILL 120 $RB --node $node --period-ms $per --n-inst $ni --deadline-ms $dl --t0-ns $T0 \
    --trace $O/$node.csv -- $rest $place --warm 2 --period-ms $kp \
    --out $O/$node.out > $O/$node.log 2>&1 &
  pids="$pids $!"
done < cfg/$C.${ARM%_blk}
rc=0; for p in $pids; do wait $p || rc=1; done
grep '^cpu[0-9]' /proc/stat > $O/stat1
echo "$N rc=$rc"
grep -h -E "^RESULT|^OBSERVED|rror|signal|Killed|placement" $O/*.log | head -20
exit $rc
