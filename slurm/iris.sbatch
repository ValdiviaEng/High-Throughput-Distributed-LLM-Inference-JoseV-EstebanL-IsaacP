#!/bin/bash -l
set -euo pipefail

: "${BENCH_VENV:?set BENCH_VENV to the verified Python environment}"
: "${MODEL_DIR:?set MODEL_DIR to the verified local model snapshot}"
: "${RUN_PARENT:?set RUN_PARENT to an existing output parent}"
: "${MANIFEST:?set MANIFEST to the measured manifest}"
: "${WARMUP_MANIFEST:?set WARMUP_MANIFEST to a disjoint manifest}"
: "${TP:?set TP to the number of GPUs}"
: "${CONCURRENCY:?set CONCURRENCY}"
: "${REQUESTS:?set REQUESTS}"
: "${REPEAT:?set REPEAT}"
: "${SCOPE:?set SCOPE to smoke, pilot or final}"
: "${SLURM_JOB_ID:?submit this file with sbatch}"

export BENCH_VENV MODEL_DIR RUN_PARENT MANIFEST WARMUP_MANIFEST TP CONCURRENCY REQUESTS REPEAT SCOPE
srun --kill-on-bad-exit=1 --nodes=1 --ntasks=1 --gpus-per-task="$TP" \
    bash -l slurm/serve-cell.sh
