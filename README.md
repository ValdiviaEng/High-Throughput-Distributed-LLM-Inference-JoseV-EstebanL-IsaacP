# High-throughput distributed LLM inference

One vLLM model replica is served across 1, 2 or 4 tensor-parallel (TP) GPUs of a single Iris node. A closed-loop streaming client drives it and records throughput, time to first token (TTFT), inter-token latency (ITL), KV-cache occupancy and CPU/GPU resource use. The objective is the highest verified output-token throughput from one model using all four GPUs, plus strong and weak scaling.

> **Status, 2026-12-16:** benchmark executed and reviewed. The team submitted the previous version (commit `25c42d8`). This revision retains the Iris results and adds a request-phase analysis and a [short RTX follow-up](evidence/rtx-followup/README.md). [CHANGES.md](CHANGES.md) lists the corrections. The [report](report/report.pdf) (5 pages) and [slides](presentation/slides.pdf) (19 slides plus 1 backup) are built by `tools/build-docs.sh`, which also exports the [speaker notes](presentation/notes.md) to pdfpc and [PowerPoint](presentation/slides.pptx). See [requirements.md](requirements.md).

## Results

Pythia 1.4B, FP16, 512 input and 128 output tokens, one pinned node (`iris-184`, 4 × V100-SXM2-16GB, every GPU pair `NV2`), runs serialized, three repeats. Medians; minimum–maximum in [evidence/final-benchmark/results-tables.md](evidence/final-benchmark/results-tables.md).

| Study | Metric | TP=1 | TP=2 | TP=4 |
|---|---|---:|---:|---:|
| Strong, C=64, N=2,048 | Output tokens/s | 2,040 | 2,822 | 3,952 |
| | Requests/s | 15.9 | 22.0 | 30.9 |
| | Speedup / efficiency | 1 | 1.38× / 69.2% | 1.94× / 48.4% |
| | TTFT p95 (ms) | 1,254 | 878 | 547 |
| | ITL p50 (ms) | 21.1 | 15.3 | 11.4 |
| Weak, C=4P, N=256P | Elapsed-time efficiency | 100% | 98.2% | 97.5% |
| | Output tokens/s | 560 | 1,105 | 2,216 |

**Peak throughput, TP=4:** 5,170 output tokens/s, 40.4 requests/s (5,159–5,183 tokens/s over three repeats) with `max_num_seqs=384`, `max_num_batched_tokens=8192`, C=384, N=2,048; steady-state 5,544 tokens/s; TTFT p95 2,796 ms. `max_num_seqs=256` with 16,384 batched tokens reached 5,142 tokens/s at TTFT p95 1,759 ms. This peak uses larger scheduler limits than the matched cohort and is not a speedup over TP=1; TP=1 and TP=2 were not searched at larger limits (the TP=1 KV pool holds about 89 sequences of 640 tokens).

**Plateau:** with the 8,192-token limit fixed, raising C from 256 to 384 added 0.9% throughput. Mean engine queue time rose from 0.74 to 1.15 s and decode time from 5.24 to 7.38 s (medians of run means). Prefill stayed near 0.13 s. This locates the extra request time; it does not separate kernel, communication and host costs.

## What was built

- **Workload.** Seeded manifests of fixed token IDs with a disjoint 16-request warmup per repeat. Strong scaling reuses identical prompts across TP; weak scaling uses prefixes of the same manifest.
- **Client.** Asynchronous, closed-loop, streaming; at most C requests in flight; per-request token events and terminal state.
- **Server launch.** One Slurm task per cell starts `vllm serve` (V0, multiprocessing executor), waits for readiness within the configured timeout, runs the client, then shuts down within the configured drain timeout and records `teardown.txt` plus post-cleanup process and GPU-process snapshots. A surviving GPU worker fails the job.
- **Telemetry.** Engine ITL histogram deltas, engine-log KV snapshots (UTC-aligned), GPU samples by UUID, task-cgroup CPU/memory samples, NCCL rank/PID/PCI/UUID placement for TP>1.
- **Analysis.** Audit of each cell, matched strong/weak pairs (`analyse --same-node` refuses cross-node or mismatched-warmup pairs), steady-state throughput (window with the closed loop full), per-GPU throughput, SVG figures.
- **Review.** Per-cell acceptance gates plus an independent recomputation from raw records ([evidence/README.md](evidence/README.md)).

## Repository map

| Path | Purpose |
|---|---|
| `configs/experiment.toml` | Original TP=1/2 baseline settings. |
| `configs/final-benchmark.toml` | Matched TP=1/2/4 cohort: strong C=64, weak C=4P, three repeats. |
| `configs/peak-*.toml` | TP=4 peak search; each differs only in `max_num_seqs` (= C) and `max_num_batched_tokens`. |
| `llm_bench/` | Manifests, client, campaign runner, telemetry, analysis, placement verifier. Includes an experimental two-replica runner (not validated; see Limitations). |
| `slurm/` | Iris launchers. `serve-cell.sh` is the single-server lifecycle used for all reported runs. |
| `tests/` | Unit and mock-server integration tests (43), no GPU needed. |
| `tools/verify_evidence.py`, `tools/client_itl.py` | Independent recomputation of headline numbers from raw run data; client-side ITL per run. |
| `evidence/` | Reviewed, hash-listed run data and analyses; [layout and verification](evidence/README.md). |
| `report/`, `presentation/` | Report (`report.tex`, `sections/`) and beamer slides (`slides.tex`) with built PDFs. Standard article style and the default beamer theme. Figure colours and styles are in `report/common/style.tex`. TikZ diagrams and pgfplots figures in `report/figures/*.tex` read `report/data/*.csv`. |
| `tools/build-docs.sh`, `tools/export_plot_data.py` | Builds both PDFs with latexmk. `--data` first exports the plot data from the committed evidence (standard library only). |
| `campaign-results/` | The original 27-cell TP=1/2 archive and the team's review of it (`review/REVIEW.md`: all 27 accepted; the TP=2 rank-to-UUID mapping was not logged, so those cells rest on a documented criterion). The placement-instrumented replacement in `evidence/` records the mapping. |
| `requirements-serving.lock` | Observed Iris package freeze: evidence, not a portable install guarantee. |
| [requirements.md](requirements.md) | Requirement checklist and status. |

## Local setup and tests

Python 3.11 or newer, from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[workload,analysis]'
python -m unittest discover -s tests -q
python -m llm_bench plan --config configs/final-benchmark.toml   # 18 cells; experiment.toml plans 27
```

To rebuild the report and slides: `tools/build-docs.sh`. It needs a TeX Live or TinyTeX installation with `latexmk`, `beamer`, `pgfplots`, `wrapfig`, `makecell`, `enumitem` and `babel-english`, plus `poppler-utils`; `slides.pptx` also needs `python-pptx`.

These tests need no GPU and do not validate a cluster deployment. The serving environment must be created and checked on the target node: vLLM 0.10.2, PyTorch 2.8.0+cu128, Transformers 4.55.4, Python 3.11.5 (`lang/Python/3.11.5-GCCcore-13.2.0`). Transformers 5.27.0 failed with this vLLM on Iris.

## Run the final benchmark on Iris

Use an allocated compute node for tokenization and serving, a verified virtual environment and `MODEL_DIR` pointing at the pinned snapshot `EleutherAI/pythia-1.4b` revision `fedc38a16eea3bd36a96b906d78d11d2ce18ed79`. Check the current account, partition and reservation first. Stage the repository as an immutable release and do not change it during a campaign.

```bash
export BENCH_VENV=/path/to/venv MODEL_DIR=/path/to/snapshots/fedc38a16eea3bd36a96b906d78d11d2ce18ed79
export RUN_PARENT=/path/to/new/campaign && mkdir "$RUN_PARENT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for r in 1 2 3; do
  python -m llm_bench manifest --config configs/final-benchmark.toml \
    --output "$RUN_PARENT/manifest-$r.json" --count 2048 --seed $((42 + r))
  python -m llm_bench manifest --config configs/final-benchmark.toml \
    --output "$RUN_PARENT/warmup-$r.json" --count 16 --seed $((10042 + r))
done
```

One cell (TP=4, C=64, repeat 1) from the submission shell, 7 CPUs per GPU:

```bash
export BENCH_CONFIG=configs/final-benchmark.toml TP=4 CONCURRENCY=64 REQUESTS=2048 REPEAT=1 SCOPE=final
export MANIFEST="$RUN_PARENT/manifest-1.json" WARMUP_MANIFEST="$RUN_PARENT/warmup-1.json"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT        # required for rank-placement evidence
sbatch --reservation=YOUR_RESERVATION --partition=gpu --account=YOUR_ACCOUNT --qos=normal \
  --nodes=1 --ntasks=1 --cpus-per-task=28 --gpus-per-node=4 --time=00:12:00 \
  --chdir=/path/to/immutable/release --output="$RUN_PARENT/slurm-%j.log" slurm/iris.sbatch
```

`python -m llm_bench plan --config configs/final-benchmark.toml` lists every cell (weak cells: TP=1 C=4 N=256, TP=2 C=8 N=512, TP=4 C=16 N=1024). For a peak-search cell set `BENCH_CONFIG=configs/peak-s384-b8192.toml`, `CONCURRENCY=384`, `REQUESTS=2048`. The campaign ran each cell as a separate job, serialized with `afterok` dependencies on one pinned node, in an order randomized within repeat blocks (seed 20261215). `SCOPE=final` is for predeclared campaigns; smoke and pilot runs are excluded from analysis.

Analyze reviewed runs (new output directory; `--same-node` for a matched cohort):

```bash
python -m llm_bench verify-placement /path/to/run          # TP>1 rank/PID/PCI/UUID evidence
python -m llm_bench analyse --same-node --results /path/to/reviewed --output /path/to/new-analysis
```

Inspect `audit.json` before using `accepted.csv`, `strong-pairs.json`, `weak-pairs.json` or the figures. Runs enter the analysis only through the acceptance review in [evidence/README.md](evidence/README.md).

## Metric interpretation

- **Throughput** is output tokens divided by the client's window from the first request sent to the last terminal event; startup and warmup are excluded. **Steady-state throughput** covers the window from when the first C streams have all produced a token until the last request is sent, so ramp-up and drain are excluded; chunk timing makes it approximate to one stream chunk.
- **TTFT** is client-observed, send to first streamed token event. Stream chunks can hold several tokens.
- **ITL** is the client-observed gap between consecutive streamed events of one request, pooled per run (`python tools/client_itl.py RUNS_DIR`). It is a per-token interval only when every event carries one token (true in all accepted final runs); it includes API-server and client-loop delay. The engine histogram gives only bucket **upper bounds** (first bucket 10 ms) and its count must equal `N × (output_tokens − 1)`; it is kept as a cross-check.
- **KV** in the Iris study uses fully in-window engine-log snapshots, nominally every five seconds, rounded to 0.1%; it is not time-weighted or total VRAM. The HTTP gauge read zero in all 18 matched runs. A [paired RTX check](evidence/rtx-followup/README.md) reproduced the bias: the shared load pool gave 16 zeros, while a separate connection saw nonzero KV use in 90 of 97 scrapes. The client now uses a separate pool for metrics.
- **CPU and memory** are task-cgroup samples; **GPU utilization and memory** are per-UUID samples.
- **Strong speedup** is `T(TP=1) / T(TP=P)` for identical work; efficiency is speedup / P. **Weak serving efficiency** is `T1 / TP` with concurrency and request count both scaled by P; it is a different comparison from strong scaling.

## Limitations

- One node type (V100-SXM2-16GB), one 1.4B model, fixed-length synthetic prompts, a closed-loop client on the same node; cells last about one to two minutes with three repeats.
- The matched cohort used one scheduler setting (`max_num_seqs=64`, 4,096 batched tokens). The peak search was run for TP=4 only.
- Request-phase timings locate the latency increase at the plateau. No device trace isolated communication, kernel or host costs. On a separate RTX 5070 Ti, two short TP=1 runs found +1.2% throughput and +26% TTFT p95 when both concurrency and the batch-token limit increased. The RTX points are excluded from Iris scaling comparisons.
- KV values are sparse log snapshots. Client ITL includes API-server and client-loop delay; the engine histogram is too coarse at low load.
- The launcher derives its port from the Slurm job ID with no fallback. One attempt failed on a port clash before starting the server and was repeated (see evidence).
- The two-replica implementation (`slurm/serve-replicas.sh`, `llm_bench/replica_*.py`) passed a routing smoke but failed a later cleanup gate. The updated launcher waits for process-group shutdown and passes a local regression check. It still needs an Iris smoke before a measured replica comparison. Batching beyond the peak search and prefix caching were not evaluated.

## References

- Kwon et al., [PagedAttention](https://arxiv.org/abs/2309.06180).
- [Pythia 1.4B model card](https://huggingface.co/EleutherAI/pythia-1.4b).
- [vLLM distributed inference](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/) and [v0.10.2 metrics implementation](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/engine/metrics.py).
- [ULHPC GPU jobs](https://hpc-docs.uni.lu/jobs/gpu/) and [Iris hardware](https://hpc-docs.uni.lu/systems/iris/compute/).
