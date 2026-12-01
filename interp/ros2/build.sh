#!/bin/bash
# build.sh (on the board, under the k3 lock): compile ros2_synth.cpp natively (g++ 15.2) against the private Humble
# prefix (read-only use of /root/dima_k3_ros2/ros/root) and link libk3ir.a (cross-built k3ir objects). niced, core 7.
set -eo pipefail
cd /root/dima_k3_vsros_synth/ros
[ -e ros2_synth_c1 ] || cp -p ros2_synth ros2_synth_c1   # the binary of the c1 runs (md5 b271f715...)
X=/root/dima_k3_ros2/ros/root; H=$X/opt/ros/humble
INC="-I$X/usr/include"; for d in $H/include/*/; do [ -d $d$(basename $d) ] && INC="$INC -I$d"; done
timeout 270 nice -n 19 taskset -c 7 g++ -O2 -std=c++17 -fno-pie -c ros2_synth.cpp -o ros2_synth.o $INC
timeout 120 nice -n 19 taskset -c 7 g++ -fno-pie -no-pie ros2_synth.o ../libk3ir.a -o ros2_synth -L$H/lib -L$X/usr/lib/riscv64-linux-gnu \
  -Wl,-rpath-link,$H/lib -Wl,-rpath-link,$H/lib/riscv64-linux-gnu -Wl,-rpath-link,$X/usr/lib/riscv64-linux-gnu \
  -lrclcpp -lrcl -lrcutils -lrcpputils -lrmw -lrmw_implementation -lrosidl_runtime_c -lrosidl_typesupport_cpp \
  -llibstatistics_collector -ltracetools -lrcl_yaml_param_parser -lstatistics_msgs__rosidl_typesupport_cpp \
  -lrcl_interfaces__rosidl_typesupport_cpp -lbuiltin_interfaces__rosidl_typesupport_cpp \
  -lrosgraph_msgs__rosidl_typesupport_cpp -lpthread -lm
md5sum ros2_synth.cpp ros2_synth.o ros2_synth ../libk3ir.a
