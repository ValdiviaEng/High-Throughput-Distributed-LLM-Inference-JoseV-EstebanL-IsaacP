# High-throughput distributed LLM inference

This project benchmarks a single vLLM model replica served across tensor-parallel (TP) GPU ranks. A closed-loop streaming client varies request concurrency and records throughput, time to first token (TTFT), inter-token latency (ITL), KV-cache occupancy, and CPU/GPU resource use.

> **Handoff status, 2026-12-14:** the implementation and a 27-cell Iris campaign have run, but the project is **not ready for submission**. All jobs and recorded Slurm steps completed `0:0`; that does not validate their measurements. TP=2 rank-to-GPU placement and per-run review remain unresolved. The report and slides are incomplete drafts, and no final scaling conclusions have been approved. See [requirements.md](requirements.md) and [Next steps](#next-steps).

## What was done and why

1. **Selected a controlled baseline.** One Iris GPU node runs one vLLM 0.10.2 V0 server with `EleutherAI/pythia-1.4b`, revision `fedc38a16eea3bd36a96b906d78d11d2ce18ed79`, in FP16. TP=1 and TP=2 share the same model and synthetic workloads so elapsed time and resource costs can be compared.
2. **Built the benchmark.** The client issues asynchronous, closed-loop streaming requests; each completed request releases a slot. Seeded manifests hold fixed token IDs and hashes, with a disjoint warmup workload. A single Slurm task starts the server, waits for readiness, runs the client, captures evidence and requests shutdown.
3. **Added measurements.** The client records request timing and token events. The engine provides ITL histogram deltas and cache capacity; GPU and Slurm-cgroup samplers record device and CPU/memory usage. Raw artifacts are retained for independent review.
4. **Verified the environment and smokes.** Iris tests established V100 FP16 serving with PyTorch 2.8.0+cu128 and Transformers 4.55.4. The first server attempt failed with Transformers 5.27.0; the isolated environment was corrected and `pip check` passed. TP=1 and TP=2 streaming smokes succeeded. The local suite last passed 19 tests; it does not replace GPU validation.
5. **Investigated KV telemetry.** In pilots, the HTTP KV and running-request gauges remained zero while the engine log reported nonzero values. The root cause is unknown. A UTC-aligned engine-log workaround was tested in pilots and used for the campaign; its coarse samples and limitations must be reported.
6. **Ran the frozen campaign.** Three repeat-specific measured manifests of 512 prompts and three disjoint 16-request warmup manifests were generated. Twenty-seven jobs were serialized with `afterok` dependencies. All jobs and their recorded steps completed `0:0` on `iris-183`. A completed job is not an accepted measurement.

### Campaign design

| Comparison | TP | Concurrency | Measured requests | Repeats |
|---|---:|---:|---:|---:|
| Strong scaling | 1 and 2 | 1, 4, 8, 16 | 256 per cell | 3 |
| Weak serving scaling | 1 | 4 | 256 | 3; reuses strong baseline |
| Weak serving scaling | 2 | 8 | 512 | 3 |

Every request has 512 input and 128 output tokens. Strong pairs use the same first 256 prompts in a repeat; weak pairs use that prefix and the full 512-prompt manifest. The request counts were increased after a high-concurrency pilot produced only two KV-log snapshots. Runs were randomized within repeat blocks and serialized to reduce interference; TP=4 was not run.

## Repository map

| Path | Purpose |
|---|---|
| `configs/experiment.toml` | Model, workload, concurrency and telemetry settings. |
| `llm_bench/` | Manifest generator, streaming client, campaign runner, samplers and analysis. |
| `slurm/` | Iris preflight, batch launcher and one-cell server lifecycle. |
| `tests/` | Unit and local mock-server integration tests. |
| `requirements-serving.lock` | Observed Iris package freeze, **not** a portable installation guarantee. |
| `campaign-results/` | Campaign evidence and accounting; raw measurements require review. |
| `report/`, `presentation/` | Incomplete report, architecture and presentation drafts; not submission-ready. |
| [requirements.md](requirements.md) | Requirement checklist, status and remaining evidence. |

Agent-specific working notes and submission helpers are deliberately kept outside this repository. Do not rely on those notes for a fresh clone.

## Local setup and tests

Use Python 3.11 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[workload,analysis]'
python -m unittest discover -s tests -v
python -m llm_bench plan --config configs/experiment.toml
```

`plan` prints the 27 planned cells; it does not submit jobs. Use `python -m llm_bench --help` and `python -m llm_bench COMMAND --help` for the available arguments. These local tests do not require a GPU and do not prove a cluster deployment.

The serving environment must be separately created and tested on the target compute node. The observed `requirements-serving.lock` is a `pip freeze`, including machine-dependent packages: use it as evidence, not as a promise that `pip install -r` works on a different system. Verify drivers, CUDA, packages, `pip check`, model access and real TP=1/2 streaming smokes before measuring. Package discovery in `pyproject.toml` was corrected after the frozen campaign so this installation works; the campaign used the earlier staged file.

## Reproduce a cell on Iris

The scripts are Iris-specific and load `lang/Python/3.11.5-GCCcore-13.2.0`. Confirm the current account, partition, reservation, policy, GPU model and software compatibility before submitting; the previous reservation must not be assumed active. Run serving and tokenizer generation on an allocated compute node, not on the login node. `MODEL_DIR` must resolve to the pinned 40-character snapshot in a `snapshots/` directory, available locally on the node.

Prepare a fresh output directory and set paths in a compute allocation:

```bash
export BENCH_VENV=/path/to/verified/venv
export MODEL_DIR=/path/to/models--EleutherAI--pythia-1.4b/snapshots/fedc38a16eea3bd36a96b906d78d11d2ce18ed79
export RUN_PARENT=/path/to/new/campaign
mkdir -p "$RUN_PARENT"
export MANIFEST="$RUN_PARENT/manifest-1.json"
export WARMUP_MANIFEST="$RUN_PARENT/warmup-1.json"
source "$BENCH_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m llm_bench manifest --config configs/experiment.toml \
  --output "$MANIFEST" --count 512 --seed 43
python -m llm_bench manifest --config configs/experiment.toml \
  --output "$WARMUP_MANIFEST" --count 16 --seed 10043
```

Manifests are created without overwriting existing files. The runner checks that warmup and measured prompt hashes are disjoint and uses **all rows of the supplied warmup manifest**. Although the configuration currently contains `warmup_requests = 4`, the completed campaign used a 16-row warmup manifest; that setting does not select four rows in the current runner. Preserve the manifest hashes and use the same manifest and repeat for matched comparisons.

From the submission shell, export the same absolute paths and select a pilot cell. Adjust resources and remove the reservation option if the site requires another authorized allocation:

```bash
export TP=2 CONCURRENCY=4 REQUESTS=256 REPEAT=1 SCOPE=pilot
sbatch --reservation=YOUR_RESERVATION --partition=gpu --account=YOUR_ACCOUNT \
  --qos=normal --nodes=1 --ntasks=1 --cpus-per-task=14 --gpus-per-node=2 \
  --time=00:20:00 --chdir=/path/to/immutable/release \
  --output="$RUN_PARENT/slurm-%j.log" slurm/iris.sbatch
```

The release is a staged copy of this project; inspect the scripts and keep the code immutable during a campaign. TP=1 used seven CPUs and one GPU; TP=2 used 14 CPUs and two GPUs. The launcher writes `job-<id>-tp<TP>-c<C>-r<R>/` and refuses to reuse that job directory. `SCOPE=pilot` is excluded from final analysis. `SCOPE=final` is appropriate only for a predeclared, verified campaign. The lower-level `run` command expects an already-running loopback server and a new output directory.

## Inspect and validate the campaign

The archived evidence in `campaign-results/` includes the six manifests, job directories and scheduler logs. See its `README.md` for extraction and checksums. The original run directory was `$HOME/ml-hpc-llm-final.p0mu8mll` **on Iris**; it is not automatically accessible to another account. The frozen serving release was `$HOME/ml-hpc-llm-release.mJL7K0L8`. The local analysis code was modified after staging to add plots, so record the actual analysis revision separately.

For each cell:

1. Check job **and step** accounting and the source, model and manifest hashes. Verify the copied evidence against the recorded checksums.
2. Check request identities, prompt/output token counts and timing boundaries, ITL histogram count, KV capacity, and at least two unambiguous in-window engine-log KV snapshots.
3. Compare allocated GPU UUIDs to sampled UUIDs, verify cgroup scope, CPU affinity, rank placement and hardware/topology. Logs list TP ranks and devices, but **do not yet establish their exact rank-to-UUID mapping**. Resolve this from recorded evidence or explicitly document the limitation and a defensible acceptance criterion; do not invent placement.
4. Review startup, teardown, resource sampling and any failure. Preserve exclusions and their reasons. NCCL/Ray shutdown warnings occurred in prior runs; persistent leakage has not been demonstrated.
5. Only after an explicit review, place an `accepted.json` in an extracted run's `cell/` directory. It must contain matching `manifest_hash` and `config_hash`, a reviewer and hardware fingerprint, and `true` for the verified checks `rank_placement_verified`, `kv_capacity_verified`, `itl_semantics_verified`, `gpu_scope_verified`, and `cpu_scope_verified`. Include evidence and limitations. Do not assert a check that has not been established.

The analysis command requires a **new** output directory and selects reviewed records:

```bash
python -m llm_bench analyse --results /path/to/extracted/campaign \
  --output /path/to/new/analysis-output
```

Inspect `audit.json` before using `accepted.csv`, `strong-pairs.json`, `weak-pairs.json` or SVG figures. The raw archive does not itself establish acceptance. Recalculate a matched pair by hand, check hardware and workload matching, and report missing or excluded runs.

### Metric interpretation

- TTFT is a client-observed duration from send to the first streamed token event. TCP/stream chunks can contain multiple tokens; event gaps are not necessarily individual token intervals.
- ITL p50/p95 are conservative **engine histogram bucket upper bounds**, not exact percentiles. Histogram interval counts must match completed output-token intervals.
- KV is the mean or sampled peak of fully in-window, UTC engine-log snapshots at a nominal five-second cadence and 0.1% rounding. It is not a time-weighted average or total VRAM. Report the sample count and pool capacity alongside it; the zero HTTP gauge is diagnostic only.
- CPU utilization and memory are cgroup-scoped samples; GPU utilization and memory are device-scoped samples. Report scope, sample coverage, allocated CPUs and GPU UUIDs.
- Strong speedup is `T(TP=1) / T(TP=P)` for matched work; efficiency is speedup divided by `P`. Weak serving scaling also increases concurrency and request count; report elapsed time, throughput per GPU and latency without claiming it is the same workload as strong scaling.

## Next steps

1. Review all 27 runs and their transfer integrity, step accounting, workload identities, metrics, cgroups, devices, topology and teardown. Resolve the TP=2 placement-review issue or document an evidence-supported limitation. Keep every failure or exclusion.
2. Produce matched strong/weak results for each repeat, verify numbers against raw data, and generate throughput, elapsed, TTFT, ITL, KV, CPU/GPU utilization and memory plots. Report variability and do not mix the 512-request weak cells with 256-request strong cells.
3. Complete the report and presentation with the five required sections, measured architecture and supported conclusions. Render and visually inspect final PDFs. Current drafts and any preliminary single-repeat comparison are not final results.
4. Update this README and [requirements.md](requirements.md), confirm the report submission channel and exact cutoff, registration status, presentation slot and time zone with the team/instructor, and rehearse. The brief says report before December 16 and presentation December 16, 13:00–17:15; exact details remain unconfirmed.

## Replace this handoff README when the project is complete

1. Complete every applicable requirement in [requirements.md](requirements.md), attach evidence or a justified exception, and review it with the team.
2. Replace the opening handoff warning and **What was done**, **Inspect**, and **Next steps** status text with a concise final overview, actual validated setup, reproducible commands, final result links and current known limitations. Remove obsolete pending wording only after the work is actually done.
3. Keep the installation, workload, execution and analysis instructions accurate for a fresh clone; distinguish the frozen campaign release from later code. Link the final report, slides, architecture, raw evidence and analysis. Preserve relevant measurement caveats and failed-run exclusions.
4. Update the requirements checklist with verified evidence and replace draft deliverables with reviewed final artifacts. Test links and commands on a clean checkout before publishing the replacement.

## References

- Kwon et al., [PagedAttention](https://arxiv.org/abs/2309.06180).
- [Pythia 1.4B model card](https://huggingface.co/EleutherAI/pythia-1.4b).
- [vLLM distributed inference](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/) and [v0.10.2 metrics implementation](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/engine/metrics.py).
- [ULHPC GPU jobs](https://hpc-docs.uni.lu/jobs/gpu/) and [Iris hardware](https://hpc-docs.uni.lu/systems/iris/compute/).
