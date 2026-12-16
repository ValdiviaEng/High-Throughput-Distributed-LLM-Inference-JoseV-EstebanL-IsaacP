# Short throughput and telemetry follow-up — 16 December 2026

The four-GPU result remains the 5,170 output tokens/s measured on Iris V100s. No follow-up Iris benchmark was started. Slurm's test-only estimates put the eligible V100 jobs on 19 December. A two-L40S allocation ran `nvidia-smi -L` (job `6540879`); subsequent requests for four and two minutes (`6540884`, `6540886`) timed out before allocation. A hardware inventory check is not a benchmark.

## What ran

One RTX 5070 Ti (16 GB, WSL2), vLLM 0.10.2 V0, PyTorch 2.8.0+cu128, Flash Attention, FP16 Pythia 1.4B (`fedc38a16eea3bd36a96b906d78d11d2ce18ed79`). The workload reuses the first 1,024 requests and the disjoint 16-request warmup from repeat 1 of the Iris matched cohort (512 input and 128 output tokens per request). The two throughput points are single observations, each roughly 48 seconds.

| RTX TP=1 setting | C | Batched-token limit | Output tokens/s | TTFT p95 (ms) | ITL p50 (ms) |
|---|---:|---:|---:|---:|---:|
| Baseline | 64 | 4,096 | 2,703 | 989 | 15.8 |
| Larger setting | 80 | 8,192 | 2,735 | 1,251 | 19.2 |

Increasing concurrency and the token limit together gained 1.2% throughput at 26% higher TTFT p95. This two-point check neither optimizes TP=1 on the RTX nor establishes a V100 result. The staged L40S settings never ran.

## Why the HTTP gauge could read zero

The vLLM gauge was read two ways **in the same C=64 RTX run**. Each reading below started and finished inside the measured interval. The old client used one bounded connection pool for the 64 streaming requests and `/metrics`. When streams filled the pool, a scrape could wait for a completion and sample a quieter moment. An independent connection read the same endpoint without that wait.

| Path | Requests in benchmark | Nonzero KV readings / readings | Median scrape time |
|---|---:|---:|---:|
| Shared pool, paired run | 1,024 | 0/16 | 2.54 s |
| Independent connection, same run | 1,024 | 90/97 | 3.48 ms |
| Dedicated pool, patched client verification | 512 | 44/49 | 3.30 ms |

The result demonstrates sampling bias with the old client. It supports the explanation for the Iris discrepancy, where the archived client used the same pool structure, but the paired test was not rerun on Iris. The Iris KV tables remain based on validated engine logs. The WSL wall/monotonic offset changed by 0.52–1.06 seconds during these runs, so local HTTP observations are aligned using the client monotonic clock and no UTC-aligned RTX engine-log KV average is reported.

The runners now reserve separate HTTP pools for telemetry. A mock HTTP regression check requires a scrape to arrive while the full set of client streams is still open. The 512-request check also validated every completed stream and the engine ITL histogram. A first local launch failed before readiness because the vLLM Unix IPC socket path exceeded the OS limit; the runner uses a short temporary directory for the completed runs.

## Reproduce the analysis

From the repository root, extract both archives into fresh directories and use the shared repeat-1 manifest:

```bash
scratch=$(mktemp -d)
mkdir "$scratch/manifests" "$scratch/rtx"
tar -xJf evidence/final-benchmark/matched-cohort/matched-cohort-manifests.tar.xz -C "$scratch/manifests"
tar -xJf evidence/rtx-followup/rtx-followup-runs.tar.xz -C "$scratch/rtx"
python3 tools/verify_followup.py "$scratch/rtx" "$scratch/manifests/manifest-1.json" --plot-data
python3 tools/export_phase_data.py
```

`verify_followup.py` verifies manifest identity, request timing and token counts, concurrency, and ITL histogram deltas. It re-derives the throughput and latency entries and exports both scrape series. `export_phase_data.py` uses the existing Iris request histogram sums and counts. The raw RTX files are hash-listed with the workstation hostname and local absolute paths redacted. The archived local runner uses the tested model and launch settings; the first three successful runs used the client from `eb50cf6`, and the 512-request run used the separate-pool client.
