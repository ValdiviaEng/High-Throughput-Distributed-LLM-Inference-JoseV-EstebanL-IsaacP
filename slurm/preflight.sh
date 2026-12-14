#!/bin/bash -l
set -u
echo "UTC: $(date -u +%FT%TZ)"
echo "Host: $(hostname)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none}"
echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "CPU affinity:"
grep Cpus_allowed_list /proc/self/status
lscpu
getconf GNU_LIBC_VERSION
df -h /dev/shm "$HOME"
echo "Modules:"
type module
module -t list 2>&1
echo "Available vLLM and Python modules:"
module spider vllm 2>&1 || true
module spider Python 2>&1 || true
echo "Python: $(command -v python3)"
python3 --version
nvidia-smi
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi --query-gpu=index,uuid,name,memory.total,pci.bus_id,driver_version --format=csv
