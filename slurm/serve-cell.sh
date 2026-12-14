#!/bin/bash -l
set -euo pipefail
module load lang/Python/3.11.5-GCCcore-13.2.0
source "$BENCH_VENV/bin/activate"
export VLLM_USE_V1=0 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TZ=UTC

python - "$MODEL_DIR" <<'PY'
import pathlib
import os
import sys
import tomllib
with open("configs/experiment.toml", "rb") as f:
    m = tomllib.load(f)["model"]
configured = os.environ.get("MODEL_DIR") or m["path"]
assert pathlib.Path(configured).resolve() == pathlib.Path(sys.argv[1]).resolve(), "model path mismatch"
expected = {"alias": "bench-model", "max_model_len": 2048, "dtype": "half",
            "gpu_memory_utilization": 0.85, "max_num_seqs": 64, "max_num_batched_tokens": 4096}
assert all(m[k] == v for k, v in expected.items()), "launcher flags differ from config"
PY

run="$RUN_PARENT/job-${SLURM_JOB_ID}-tp${TP}-c${CONCURRENCY}-r${REPEAT}"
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
    --gpu-memory-utilization 0.85 --max-num-seqs 64 --max-num-batched-tokens 4096 \
    --no-enable-prefix-caching > "$run/server.log" 2>&1 &
server=$!
cat /proc/self/cgroup > "$run/launcher-cgroup.txt"
cat "/proc/$server/cgroup" > "$run/server-cgroup.txt"
cleanup() {
    kill -TERM -- "-$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ready=0
for ((i=0; i<600; i++)); do
    kill -0 "$server" 2>/dev/null || { echo "Server exited; inspect $run/server.log" >&2; exit 1; }
    if curl --silent --fail --max-time 1 "http://127.0.0.1:$port/health" >/dev/null; then
        ready=1
        break
    fi
    sleep 1
done
(( ready == 1 )) || { echo "Server readiness timed out" >&2; exit 1; }
python -m llm_bench run --config configs/experiment.toml --manifest "$MANIFEST" \
    --warmup-manifest "$WARMUP_MANIFEST" --url "http://127.0.0.1:$port" \
    --output "$run/cell" --tp "$TP" --concurrency "$CONCURRENCY" \
    --count "$REQUESTS" --repeat "$REPEAT" --scope "$SCOPE"
