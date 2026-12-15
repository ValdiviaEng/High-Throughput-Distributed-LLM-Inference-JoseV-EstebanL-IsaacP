#!/bin/bash -l
set -euo pipefail

: "${BENCH_VENV:?set BENCH_VENV}"
: "${MODEL_DIR:?set MODEL_DIR}"
: "${RUN_PARENT:?set RUN_PARENT}"
: "${MANIFEST:?set MANIFEST}"
: "${WARMUP_MANIFEST:?set WARMUP_MANIFEST}"
: "${CONCURRENCY:?set CONCURRENCY}"
: "${REQUESTS:?set REQUESTS}"
: "${REPEAT:?set REPEAT}"
: "${SCOPE:?set SCOPE}"
: "${SLURM_JOB_ID:?submit with sbatch}"

export BENCH_VENV MODEL_DIR RUN_PARENT MANIFEST WARMUP_MANIFEST CONCURRENCY REQUESTS REPEAT SCOPE
srun --kill-on-bad-exit=1 --nodes=1 --ntasks=1 --gpus-per-task=2 \
  bash -l slurm/serve-replicas.sh
