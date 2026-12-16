#!/bin/bash
# Prepare the isolated RTX 5070 Ti fallback; do not install into the serving or analysis env.
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
env_dir="$root/.venv-followup"
if [[ ! -x "$env_dir/bin/python" ]]; then
    python3 -m venv "$env_dir"
fi
"$env_dir/bin/python" -m pip install --quiet 'vllm==0.10.2' 'transformers==4.55.4' 'huggingface-hub<1' 'aiohttp>=3.9,<4'
"$env_dir/bin/python" -m pip check
"$env_dir/bin/python" - <<'PY'
import importlib.metadata
import torch

print("vLLM", importlib.metadata.version("vllm"))
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
print("FP16 CUDA check:", torch.ones(8, device="cuda", dtype=torch.float16).sum().item())
PY
