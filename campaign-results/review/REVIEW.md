# Campaign review — Iris, 2026-12-14 (reviewed 2026-12-15)

**Status:** all 27 runs pass the documented automated and cross-run checks and have `accepted.json` records. This review used AI assistance (Claude); formal team sign-off is unrecorded. The archive is historical. The final report uses the placement-instrumented campaigns under [`evidence/`](../../evidence/README.md).

## What was checked and how

| Step | Tool / evidence | Result |
|---|---|---|
| Archive integrity | `sha256sum -c raw-files.sha256` after extraction | all files OK |
| Slurm accounting | `slurm-accounting.txt` | 27 jobs × (job, batch, extern, step 0) all `COMPLETED 0:0` on `iris-183` |
| Workload identity | [`audit_runs.py`](audit_runs.py) recomputes manifest, selected and prefix hashes from `manifest-<repeat>.json` | all match; seeds 43/44/45 measured, 10043/10044/10045 warmup; warmup disjoint from **all** measured prompts |
| Config identity | run `config.toml` == repo `configs/experiment.toml`; `config_hash` recomputes once `model.path` is set to the logged `MODEL_DIR` (as `load_config` does) | all match |
| Engine config | server log | vLLM 0.10.2 **V0**, FP16, TP size as expected, prefix caching off, chunked prefill off, CUDA graphs on, custom all-reduce enabled, `mp` executor |
| Requests | `llm_bench analyse` | 256/256 or 512/512 OK, unique IDs, 512 prompt + 128 output tokens each, all inside the timed window |
| ITL count | engine histogram total == 127 × requests | validated in all runs |
| KV capacity | `status.kv_capacity` == log `# cuda blocks` × 16 | TP=1: 3,584 blocks = **57,344 tokens**; TP=2: 7,929 blocks = **126,864 tokens** (2.21×) |
| KV snapshots | in-window engine-log lines | ≥4 in every run (4–5 at C=16, 39 at TP=1 C=1) |
| Environment | `pip freeze` hash across runs | one variant (`495908cc4b86f43a`) for all 27 |
| Hardware | `environment.txt` (`nvidia-smi -L`, `nvidia-smi topo -m`, `Cpus_allowed_list`) | see below |
| GPU scope | UUIDs sampled in `gpu.jsonl` == UUIDs listed for the step | match in all runs |
| CPU scope | `server-cgroup.txt` == `launcher-cgroup.txt` == `job_<id>/step_0/task_0` | match in all runs |
| Clean start | vLLM "free memory on startup" | 15.46/15.77 GiB on every rank of every run → no leaked GPU memory between serialized jobs |
| Teardown | server log | one traceback per run (`KeyboardInterrupt: MQLLMEngine terminated` or Ray atexit hook), always **after** "Shutting down FastAPI HTTP server", which is logged after the timed window; NCCL `destroy_process_group` and leaked-semaphore warnings only at exit; no `ERROR` lines |
| Hand check | raw `requests.jsonl` for 3 pairs (C=16 strong, C=1 strong, weak r1) | elapsed, tokens, tok/s and TTFT p50 agree with pipeline to ≥4 significant digits |

Reproduce: extract the archive into an empty directory, then

```bash
python campaign-results/review/audit_runs.py EXTRACTED campaign-results/slurm-accounting.txt > audit-extra.json
for f in campaign-results/review/accepted/*.json; do cp "$f" "EXTRACTED/$(basename "$f" .json)/cell/accepted.json"; done
cd EXTRACT_PARENT && python -m llm_bench analyse --results extracted --output analysis   # needs .[analysis]
```

Outputs are saved in [`../analysis/`](../analysis/) (paths in `audit.json` are relative to the extraction parent) and [`audit-extra.json`](audit-extra.json).

## Hardware and execution facts (verified from run evidence)

- **Node:** `iris-183`, all 27 runs.
- **GPU:** **Tesla V100-SXM2-16GB** (15.77 GiB visible to vLLM). The earlier draft's "V100-SXM2-32GB" came from preflight job 6501330 on a different node and is **wrong for the campaign**.
- **GPU UUIDs:** GPU 0 = `GPU-6963b60b-…`, used by every TP=1 run; GPU 1 = `GPU-22886cda-…`, added for TP=2.
- **Interconnect:** `nvidia-smi topo -m` shows **NV2** (two bonded NVLinks) between GPU0 and GPU1. Both GPUs are on NUMA node 0, and both NICs (`mlx5_0`, `mlx5_1`) are `NODE`-attached.
- **CPUs:** TP=1 had 7 CPUs (`Cpus_allowed_list` 0-5,7); TP=2 had 14 (0-13). The topology's GPU CPU affinity shows only the even CPUs 0,2,…,10 on NUMA 0, so part of the allocation is on the other socket.
- **Processes:**
  - One Slurm task (`srun --ntasks=1 --gpus-per-task=TP`) runs the launcher script. It starts `vllm serve` (API server and engine) and the Python closed-loop client, all on loopback.
  - TP=2 adds one `VllmWorkerProcess` (TP rank 1). The ranks set up Gloo and NCCL 2.27.3 groups, and vLLM's custom all-reduce trusts the driver's peer-to-peer report.
  - `OMP_NUM_THREADS=1`.
- **Memory per rank:**
  - TP=1: 2.64 GiB of weights and 10.50 GiB of KV cache.
  - TP=2: 1.32 GiB of weights per rank (exactly half) and about 11.6–11.7 GiB of KV cache per rank.
  - `gpu_memory_utilization=0.85`, so about 14 GB per device is pre-allocated whatever the load.

## TP=2 rank placement — resolution

The logs never record which TP rank ran on which GPU UUID. Instead, each TP=2 run was accepted on this criterion, which every run meets:

1. Exactly the two allocated GPUs are visible: the Slurm devices cgroup and `CUDA_VISIBLE_DEVICES=0,1`, with two GPUs listed.
2. Both UUIDs are sampled throughout the run, each holding model-sized memory (about 14.1–14.2 GB).
3. TP ranks 0 and 1 are logged, plus one worker process, and each rank reports a half-size (1.32 GiB) weight shard and its own KV pool.
4. The two GPUs are identical and joined by a symmetric NV2 link, so swapping the ranks cannot change the measurements.

"Rank 0 on GPU 0" fits the data, since GPU 0 consistently shows about 37 MiB more memory and 2–5 points more utilization, but it is not proven. State this as a limitation; do not claim the exact mapping.

## Measured results (median over 3 repeats; all from accepted runs)

| TP | C | N | Elapsed s (min–max) | Output tok/s | Req/s | TTFT p50 / p95 ms | Client ITL p50 / p95 / p99 ms | KV mean / peak % (snapshots) | GPU util % | GPU mem MiB/dev | CPU % alloc (≈cores) | Cgroup mem peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 256 | 195.6 (195.6–195.7) | 168 | 1.31 | 29.0 / 29.8 | 5.78 / 5.92 / 6.20 | 1.0 / 1.1 (39–39) | 88 | 14026 | 15.8 (≈1.10) | 7.9 |
| 1 | 4 | 256 | 57.8 (57.7–57.8) | 567 | 4.43 | 76.7 / 88.6 | 6.38 / 6.75 / 7.25 | 4.0 / 4.5 (11–12) | 88 | 14136 | 16.3 (≈1.14) | 7.9 |
| 1 | 8 | 256 | 34.8 (34.6–35.0) | 943 | 7.37 | 163.2 / 165.5 | 7.23 / 7.58 / 8.22 | 7.9 / 8.7 (7–7) | 85 | 14354 | 16.4 (≈1.15) | 7.9 |
| 1 | 16 | 256 | 23.4 (23.2–23.6) | 1401 | 10.94 | 248.3 / 325.8 | 8.93 / 9.34 / 12.21 | 16.1 / 17.4 (4–5) | 86 | 14253 | 16.6 (≈1.16) | 7.9 |
| 2 | 1 | 256 | 172.7 (172.5–174.7) | 190 | 1.48 | 27.8 / 29.4 | 5.09 / 5.35 / 6.00 | 0.5 / 0.5 (34–35) | 74 | 14035 | 15.2 (≈2.13) | 15.3 |
| 2 | 4 | 256 | 51.6 (51.2–51.6) | 636 | 4.97 | 65.4 / 70.0 | 5.78 / 6.07 / 6.72 | 1.8 / 2.0 (10–11) | 76 | 14088 | 15.4 (≈2.16) | 15.3 |
| 2 | 8 | 256 | 29.7 (29.5–30.1) | 1102 | 8.61 | 117.1 / 124.6 | 6.33 / 6.65 / 7.57 | 3.6 / 3.9 (6–6) | 75 | 14226 | 15.5 (≈2.17) | 15.3 |
| 2 | 8 | 512 | 59.3 (59.1–59.7) | 1105 | 8.63 | 119.2 / 123.9 | 6.30 / 6.64 / 7.53 | 3.6 / 4.0 (12–12) | 75 | 14227 | 15.5 (≈2.18) | 15.3 |
| 2 | 16 | 256 | 19.2 (19.1–19.5) | 1708 | 13.35 | 196.1 / 236.5 | 7.36 / 7.80 / 10.56 | 7.2 / 7.7 (4–4) | 69 | 14177 | 15.7 (≈2.20) | 15.3 |

- **Client ITL:** inter-token gaps measured at the client; every streamed event carried exactly one token, so each gap is one token interval. The percentile is taken over all gaps in the run, then the median over repeats.
- **GPU utilization and memory:** averaged per device, as reported by `nvidia-smi`.
- **CPU:** the cgroup's CPU time divided by the allocated CPUs.

### Strong scaling: TP=1 → TP=2, same 256 prompts per repeat (12 pairs)

| C | Speedup r1 / r2 / r3 | Efficiency |
|---|---|---|
| 1 | 1.132 / 1.120 / 1.134 | 56–57% |
| 4 | 1.118 / 1.120 / 1.128 | 56% |
| 8 | 1.149 / 1.187 / 1.169 | 57–59% |
| 16 | 1.212 / 1.212 / 1.227 | 61% |

### Weak serving scaling: TP=1, C=4, N=256 → TP=2, C=8, N=512 (3 pairs)

- **Weak efficiency** `T1/T2`: 0.973, 0.968 and 0.978 across the three repeats.
- **Throughput ratio:** 1.946, 1.937 and 1.956 (1,105 vs 567 tok/s).
- **Cost:** TTFT p50 rises from 77 to 119 ms, because twice as many prompts are admitted per wave.

## Findings to carry into the report (evidence-backed)

1. **TP=2 gives little speedup for this model.** Strong efficiency is about 56–61%; the speedup is only 1.12–1.22×. Pythia-1.4B fits on one V100 with about 10 GB to spare, so TP=2 mostly adds all-reduce work: in vLLM's GPT-NeoX implementation, two row-parallel all-reduces per layer for 24 layers, on every decode step. The gain grows with concurrency, because bigger batches make each step's matrix work larger relative to its fixed communication and launch overhead.
2. **TP=2 pays off for throughput at fixed latency.** Weak scaling is about 97% efficient, giving roughly 2× tokens/s, and the KV pool grows to 2.21× because each GPU holds half the weights. Within this tested range, a second GPU is better used to raise concurrency than to cut a fixed job's time.
3. **The decode step gets cheaper with TP=2 but not twice as cheap.** Client ITL p50 at C=1 drops from 5.78 to 5.09 ms (−12%); at C=16 it drops from 8.93 to 7.36 ms (−18%).
4. **TTFT is dominated by prefill batching.** TTFT grows about linearly with C, because in a closed loop with equal-length requests all C prompts are admitted in waves. TP=2 cuts TTFT by 28% at C=8 (163 → 117 ms) and 21% at C=16 (248 → 196 ms), but barely at C=1 (29.0 → 27.8 ms).
5. **The KV cache is never a bottleneck.** Peak occupancy is 17.4% at TP=1, C=16; there were no swapped or pending requests in any in-window snapshot. Occupancy tracks expected use: about 16 × 576 average tokens ≈ 9.2k tokens, which is 16% of 57k or 7% of 127k.
6. **GPU utilization falls with TP=2:** from about 86–88% to about 69–76%. Utilization is the share of time a kernel was running, not FLOP efficiency; the drop is consistent with more time spent synchronizing.
7. **The host side is lightly loaded:** about 1.1 cores busy for TP=1 and about 2.2 for TP=2, roughly one core per Python process (API/engine and worker), out of 7 or 14 allocated. Cgroup memory (7.9 or 15.3 GiB) includes page cache. The idle cores point to per-process CPU overhead, the single-threaded Python scheduler, as a possible bottleneck at small batch sizes. This has not been profiled.
8. **The runs are very repeatable:** across the 3 repeats, elapsed time varies by at most 2.2% (max−min over median), and by ≤0.1% at TP=1 C=1 and C=4. All 27 runs were on one node.

## Limitations to state

- **Engine ITL is uninformative here.** The engine histogram's first bucket is 10 ms, and it holds at least 99% of intervals, so engine p50 and p95 are both "≤ 10 ms". The analysis plots `itl-p50-upper.svg` and `itl-p95-upper.svg` are flat at 10 and should not be shown as results; use the client ITL instead (plots still to be generated).
- **KV comes from engine log snapshots:** nominally every 5 s, rounded to 0.1%, with only 4–5 samples at C=16. A closeout recheck found nonzero HTTP KV readings in 6 of these 27 runs (2,101 of 3,042 observations); the other runs' HTTP readings were all zero. In jobs 6533352 and 6533357 (both C=4), one in-window log snapshot shows `Running: 0`, KV 0.0%, even though four requests were in flight at the client. The zero log sample lowers each run's sampled mean.
- **GPU memory in the plots is the vLLM pre-allocation,** not the live working set.
- **Exact TP rank → UUID mapping is not logged** (see the placement section above).
- **Scope:** one node, one model, TP ∈ {1, 2}, one fixed 512/128 shape, synthetic token IDs, closed loop. TP=4, multi-node runs, mixed lengths and an open-loop (Poisson) load were not run.
- **The analysis code differs from the campaign release:** it was modified after staging to add plots. These results were produced at repository commit `36aef56` plus this review.

## Still to do before the write-up

- **Team sign-off** on this review and the acceptance criterion; the `reviewer` field says sign-off is pending.
- **Plot fixes:**
  - Make a client-ITL-versus-concurrency plot to replace the flat histogram plots.
  - Use integer ticks on the GPU axis in the scaling plots (it currently shows 1.0, 1.2, … 2.0).
  - Optionally plot TTFT p95, and show KV with its capacity.
- **Architecture diagram** (`report/architecture.svg`): update it with V100-16GB, NV2, the CPU counts, the worker process, and NCCL all-reduce plus the shared-memory broadcast queue.
- **README and `requirements.md`:** update the handoff text. The README still says TP=2 placement is unresolved.
