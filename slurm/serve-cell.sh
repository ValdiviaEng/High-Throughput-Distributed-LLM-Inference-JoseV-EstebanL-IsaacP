#!/bin/bash -l
set -euo pipefail
module load lang/Python/3.11.5-GCCcore-13.2.0
source "$BENCH_VENV/bin/activate"
export VLLM_USE_V1=0 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TZ=UTC

run="$RUN_PARENT/job-${SLURM_JOB_ID}-tp${TP}-c${CONCURRENCY}-r${REPEAT}"
mkdir "$run"
cp "${BENCH_CONFIG:-configs/experiment.toml}" "$run/config.toml"
options=$(python - "$MODEL_DIR" "$run/config.toml" <<'PY'
import sys
from llm_bench.__main__ import load_config
from llm_bench.launch_config import launch_options
cfg = load_config(sys.argv[2])
timeouts = [cfg["telemetry"][k] for k in ("startup_timeout_seconds", "drain_timeout_seconds")]
if any(type(value) is not int or value < 1 for value in timeouts):
    raise ValueError("startup and drain timeouts must be positive integer seconds")
print(*launch_options(cfg["model"], sys.argv[1]), *timeouts)
PY
)
read -r max_batched_tokens prefix_flag max_seqs startup_timeout drain_timeout <<< "$options"
{
    date -u
    hostname
    module -t list 2>&1
    python --version
    python -m pip freeze
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    grep Cpus_allowed_list /proc/self/status
    nvidia-smi -L
    nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader
    nvidia-smi topo -m
} > "$run/environment.txt" 2>&1

port=$((20000 + SLURM_JOB_ID % 20000))
python - "$port" <<'PY'
import socket
import sys
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
PY

# These arguments must match configs/experiment.toml; verify with the installed runtime.
setsid vllm serve "$MODEL_DIR" --served-model-name bench-model --host 127.0.0.1 \
    --port "$port" --tensor-parallel-size "$TP" --distributed-executor-backend mp \
    --dtype half --kv-cache-dtype auto --max-model-len 2048 \
    --gpu-memory-utilization 0.85 --max-num-seqs "$max_seqs" --max-num-batched-tokens "$max_batched_tokens" \
    "$prefix_flag" > "$run/server.log" 2>&1 &
server=$!

server_running() {
    kill -0 -- "-$server" 2>/dev/null || kill -0 "$server" 2>/dev/null
}

cleanup() {
    local status=$? deadline=$((SECONDS + drain_timeout)) forced=no remaining=no
    trap - EXIT
    kill -TERM "$server" 2>/dev/null || true
    while server_running && (( SECONDS < deadline )); do sleep 0.2; done
    if server_running; then
        forced=yes
        kill -KILL -- "-$server" 2>/dev/null || kill -KILL "$server" 2>/dev/null || true
        deadline=$((SECONDS + 5))
        while server_running && (( SECONDS < deadline )); do sleep 0.2; done
    fi
    if server_running; then
        remaining=yes
    else
        wait "$server" 2>/dev/null || true
    fi
    printf 'server_pid=%s\nforced=%s\nremaining=%s\n' "$server" "$forced" "$remaining" \
        > "$run/teardown.txt" || status=1
    ps -eo pid,ppid,pgid,stat > "$run/post-cleanup-processes.txt" || status=1
    timeout 5 nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader \
        > "$run/post-cleanup-gpu-processes.csv" || status=1
    if [[ -s "$run/gpu-processes.csv" ]] && ! awk -F, '
        FNR == NR { gsub(/[[:space:]]/, "", $1); before[$1] = 1; next }
        { gsub(/[[:space:]]/, "", $1); if ($1 in before) exit 1 }
    ' "$run/gpu-processes.csv" "$run/post-cleanup-gpu-processes.csv"; then
        echo "A recorded GPU worker survived teardown" >&2
        status=1
    fi
    if [[ "$forced" == yes || "$remaining" == yes ]]; then
        echo "Server did not shut down normally; inspect $run/teardown.txt" >&2
        status=1
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cat /proc/self/cgroup > "$run/launcher-cgroup.txt"
cat "/proc/$server/cgroup" > "$run/server-cgroup.txt"

ready=0
deadline=$((SECONDS + startup_timeout))
while (( SECONDS < deadline )); do
    kill -0 "$server" 2>/dev/null || { echo "Server exited; inspect $run/server.log" >&2; exit 1; }
    if curl --silent --fail --max-time 1 "http://127.0.0.1:$port/health" >/dev/null; then
        ready=1
        break
    fi
    sleep 1
done
(( ready == 1 )) || { echo "Server readiness timed out" >&2; exit 1; }
# Retain process/UUID and PCI evidence; TP rank placement still needs NCCL logs.
nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader > "$run/gpu-processes.csv"
ps -eo pid,ppid,args > "$run/processes.txt"
python -m llm_bench run --config "$run/config.toml" --manifest "$MANIFEST" \
    --warmup-manifest "$WARMUP_MANIFEST" --url "http://127.0.0.1:$port" \
    --output "$run/cell" --tp "$TP" --concurrency "$CONCURRENCY" \
    --count "$REQUESTS" --repeat "$REPEAT" --scope "$SCOPE"
