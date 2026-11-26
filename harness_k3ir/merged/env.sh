# source me: K3 merged-build work environment
export HF_HOME=/scratch/dima/claude_mb/hf HF_HUB_OFFLINE=1
export MB=/scratch2/dima/k3_merged/modelblaster
export PYTHONPATH=$MB/src:$MB/gpu_eval/harness:$MB/harness_k3ir
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PY=/scratch/dima/claude_mb/env311/bin/python
export R=$MB/harness_k3ir
export W=/scratch2/dima/k3_merged/work
export F=/scratch2/dima/k3_fp16/work
export P=/scratch2/dima/mb_k3_ports/work
export CROSS=/scratch2/dima/misc_sw/XPU-RT/merlin/build_tools/riscv-tools-spacemit/spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-
export K3=root@10.0.3.2
export SPIKE=/scratch2/dima/chipyard-fsim/.conda-env/riscv-tools/bin/spike
export PK=/scratch2/dima/chipyard-fsim/.conda-env/riscv-tools/riscv64-unknown-elf/bin/pk
export SPIKE_ISA=rv64gcv_zicntr_zicbop_zicboz_zfh_zvfh_zba_zbb_zbs_zicond
