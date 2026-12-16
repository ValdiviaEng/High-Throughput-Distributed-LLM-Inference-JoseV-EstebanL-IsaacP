#!/usr/bin/env python3
"""Short one-GPU follow-up. Keep RTX results separate from the Iris V100 study."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "High-Throughput-Distributed-LLM-Inference-JoseV-EstebanL-IsaacP"
REVISION = "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"
MANIFESTS = HERE / "final-manifests-20261215"
PROFILES = {"base": (64, 4096), "larger": (80, 8192), "inline": (64, 4096)}


def wait_ready(server, url):
    deadline = time.monotonic() + 120
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/health", timeout=1) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.5)
    raise RuntimeError(f"server did not become ready (exit={server.poll()})")


def stop(server):
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
            raise RuntimeError("server required forced shutdown")


def sample_independently(url, output, done):
    with output.open("w") as stream:
        while not done.is_set():
            row = {"request_start_ns": time.monotonic_ns()}
            try:
                with urllib.request.urlopen(url + "/metrics", timeout=3) as response:
                    gauges = (
                        line.split() for line in response.read().decode().splitlines()
                        if line.startswith(("vllm:gpu_cache_usage_perc{", "vllm:num_requests_running{"))
                    )
                    row["metrics"] = {name: float(value) for name, value in gauges}
            except OSError as error:
                row["error"] = str(error)
            row["monotonic_ns"] = time.monotonic_ns()
            print(json.dumps(row), file=stream, flush=True)
            done.wait(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--requests", type=int, default=1024)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--independent-scrape", action="store_true")
    args = parser.parse_args()
    concurrency, batch = PROFILES[args.profile]
    model = HERE / "local-models" / REVISION
    if not (model / "model.safetensors").is_file():
        parser.error("pinned model snapshot is missing")

    tag = f"{args.profile}-c{concurrency}-n{args.requests}-r{args.repeat}"
    if args.attempt != 1:
        tag += f"-a{args.attempt}"
    if args.independent_scrape:
        tag += "-paired"
    run = HERE / "followup-rtx-20261216" / tag
    run.mkdir(parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, MODEL_DIR=str(model), PYTHONPATH=str(REPO), VLLM_USE_V1="0",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", TZ="UTC")
    env.pop("PROMETHEUS_MULTIPROC_DIR", None)
    command = [
        str(Path(sys.executable).parent / "vllm"), "serve", str(model), "--host", "127.0.0.1",
        "--port", str(port), "--served-model-name", "bench-model", "--tensor-parallel-size", "1",
        "--distributed-executor-backend", "mp", "--dtype", "half", "--max-model-len", "2048",
        "--gpu-memory-utilization", "0.85", "--max-num-seqs", str(concurrency),
        "--max-num-batched-tokens", str(batch), "--no-enable-prefix-caching",
    ]
    if args.profile == "inline":
        command.append("--disable-frontend-multiprocessing")
    (run / "server-command.txt").write_text(" ".join(command) + "\n")
    with (run / "environment.txt").open("w") as stream:
        subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
                       stdout=stream, check=True)
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
    # vLLM V0 appends a UUID to TMPDIR for its Unix-domain IPC sockets.
    with tempfile.TemporaryDirectory(prefix="llm-", dir="/tmp") as tmp, (run / "server.log").open("w") as log:
        env["TMPDIR"] = tmp
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        done = threading.Event()
        sampler = None
        try:
            wait_ready(server, url)
            if args.independent_scrape:
                sampler = threading.Thread(target=sample_independently, args=(
                    url, run / "independent-telemetry.jsonl", done,
                ))
                sampler.start()
            subprocess.run([
                sys.executable, "-m", "llm_bench", "run", "--config", str(REPO / "configs/final-benchmark.toml"),
                "--url", url, "--manifest", str(MANIFESTS / f"manifest-{args.repeat}.json"),
                "--warmup-manifest", str(MANIFESTS / f"warmup-{args.repeat}.json"), "--output", str(run / "cell"),
                "--tp", "1", "--concurrency", str(concurrency), "--count", str(args.requests),
                "--repeat", str(args.repeat), "--scope", "pilot",
            ], cwd=REPO, env=env, check=True, timeout=160)
        finally:
            done.set()
            if sampler is not None:
                sampler.join()
            stop(server)
    print(run)


if __name__ == "__main__":
    main()
