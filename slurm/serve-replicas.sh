#!/bin/bash -l
# Experimental two-replica launcher. GPU scope, cleanup and telemetry require a real smoke.
set -euo pipefail
module load lang/Python/3.11.5-GCCcore-13.2.0
source "$BENCH_VENV/bin/activate"
export VLLM_USE_V1=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TZ=UTC

options=$(python - "$MODEL_DIR" <<'PY'
import os
import sys
import tomllib
from llm_bench.launch_config import launch_options
with open("configs/experiment.toml", "rb") as f:
    config = tomllib.load(f)
m = config["model"]
m["path"] = os.environ.get("MODEL_DIR") or m["path"]
drain_timeout = config["telemetry"]["drain_timeout_seconds"]
if type(drain_timeout) is not int or drain_timeout < 1:
    raise ValueError("drain timeout must be a positive integer")
print(*launch_options(m, sys.argv[1]), drain_timeout)
PY
)
read -r max_batched_tokens prefix_flag max_seqs drain_timeout <<< "$options"

run="$RUN_PARENT/job-${SLURM_JOB_ID}-replicas2-c${CONCURRENCY}-r${REPEAT}"
mkdir "$run"
cp configs/experiment.toml "$run/config.toml"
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

gpu_mapping=$(python - <<'PY'
import os
import subprocess
from llm_bench.replica_devices import allocated_devices
inventory = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
for device_id, uuid in allocated_devices(os.environ.get("CUDA_VISIBLE_DEVICES"), inventory):
    print(device_id, uuid)
PY
)
mapfile -t devices <<< "$gpu_mapping"
read -r device0 uuid0 <<< "${devices[0]}"
read -r device1 uuid1 <<< "${devices[1]}"
gpu_ids=("$device0" "$device1")
gpu_uuids=("$uuid0" "$uuid1")
port0=$((20000 + 2 * (SLURM_JOB_ID % 19000)))
port1=$((port0 + 1))
python - "$port0" "$port1" <<'PY'
import socket
import sys
sockets = []
try:
    for port in sys.argv[1:]:
        sock = socket.socket()
        sock.bind(("127.0.0.1", int(port)))
        sockets.append(sock)
finally:
    for sock in sockets:
        sock.close()
PY

servers=()
replica_running() {
  kill -0 -- "-$1" 2>/dev/null || kill -0 "$1" 2>/dev/null
}

cleanup() {
  local status=$? server deadline forced=no remaining=0
  trap - EXIT
  deadline=$((SECONDS + drain_timeout))
  for server in "${servers[@]}"; do
    kill -TERM "$server" 2>/dev/null || kill -TERM -- "-$server" 2>/dev/null || true
  done
  for server in "${servers[@]}"; do
    while replica_running "$server" && (( SECONDS < deadline )); do sleep 0.2; done
    if replica_running "$server"; then
      forced=yes
      kill -KILL -- "-$server" 2>/dev/null || kill -KILL "$server" 2>/dev/null || true
    fi
  done
  deadline=$((SECONDS + 5))
  {
    for server in "${servers[@]}"; do
      while replica_running "$server" && (( SECONDS < deadline )); do sleep 0.2; done
      if replica_running "$server"; then
        printf 'process_group_%s=present\n' "$server"
        remaining=1
      else
        wait "$server" 2>/dev/null || true
        printf 'process_group_%s=absent\n' "$server"
      fi
    done
  } > "$run/post-cleanup-groups.txt" || status=1
  ps -eo pid,ppid,pgid,args > "$run/post-cleanup-processes.txt" || remaining=1
  timeout 5 nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader \
    > "$run/post-cleanup-gpu-processes.csv" || remaining=1
  if (( remaining )); then
    echo "Cleanup evidence incomplete or a server process group remains" >&2
    status=1
  fi
  if [[ "$forced" == yes ]]; then
    echo "A replica did not shut down normally" >&2
    status=1
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cat /proc/self/cgroup > "$run/launcher-cgroup.txt"
for index in 0 1; do
  port=$port0
  (( index == 1 )) && port=$port1
  setsid env CUDA_VISIBLE_DEVICES="${gpu_ids[$index]}" vllm serve "$MODEL_DIR" \
    --served-model-name bench-model --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size 1 --distributed-executor-backend mp --dtype half \
    --kv-cache-dtype auto --max-model-len 2048 --gpu-memory-utilization 0.85 \
    --max-num-seqs "$max_seqs" --max-num-batched-tokens "$max_batched_tokens" "$prefix_flag" \
    > "$run/replica-$index-server.log" 2>&1 &
  server=$!
  servers+=("$server")
  printf '%s,%s,%s,%s,%s\n' "$index" "$server" "${gpu_uuids[$index]}" "$port" "${gpu_ids[$index]}" >> "$run/replica-launches.csv"
  cat "/proc/$server/cgroup" > "$run/replica-$index-cgroup.txt"
done

ready0=0
ready1=0
for ((i=0; i<600; i++)); do
  for server in "${servers[@]}"; do
    kill -0 "$server" 2>/dev/null || { echo "A server exited; inspect replica logs" >&2; exit 1; }
  done
  curl --silent --fail --max-time 1 "http://127.0.0.1:$port0/health" >/dev/null && ready0=1
  curl --silent --fail --max-time 1 "http://127.0.0.1:$port1/health" >/dev/null && ready1=1
  (( ready0 == 1 && ready1 == 1 )) && break
  sleep 1
done
(( ready0 == 1 && ready1 == 1 )) || { echo "Replica readiness timed out" >&2; exit 1; }
nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader > "$run/gpu-processes.csv"
ps -eo pid,ppid,args > "$run/processes.txt"
python -m llm_bench run-replicas --config configs/experiment.toml --manifest "$MANIFEST" \
  --warmup-manifest "$WARMUP_MANIFEST" --urls "http://127.0.0.1:$port0" "http://127.0.0.1:$port1" \
  --output "$run/cell" --concurrency "$CONCURRENCY" --count "$REQUESTS" --repeat "$REPEAT" --scope "$SCOPE"
