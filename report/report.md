# High-throughput distributed LLM inference

**Working report — team review and final PDF inspection pending.** All results are from reviewed runs (see `evidence/`). Values are medians of three repeats; ranges are minimum–maximum.

## 1. Project Overview

An online LLM service keeps many streaming requests in flight. A model that fits on one GPU can still be sharded across several. We ask how much output-token throughput one vLLM model replica reaches when it is tensor-parallel (TP) across all four GPUs of an Iris node, how that scales with the GPU count, and what it costs in latency and resources.

The model is EleutherAI Pythia 1.4B, revision `fedc38a16eea3bd36a96b906d78d11d2ce18ed79`, in FP16. Prompts are synthetic: 512 token IDs in, 128 tokens generated. A closed-loop client keeps at most C requests streaming. Tensor parallelism splits each layer across GPU ranks and combines partial results with all-reduce. Extra GPUs can reduce per-step compute and enlarge the KV-cache pool, but add communication and synchronization [1, 2]. We measure the outcome.

Three experiments: (1) a concurrency sweep at TP=1/2; (2) matched strong and weak scaling at TP=1/2/4 on one node; (3) a TP=4 search over scheduler limits for peak throughput.

## 2. System Design

![One model, tensor-parallel across the GPUs of one Iris node](architecture.svg)

Each measurement is one Slurm job: one node, one launcher task, seven CPUs and one GPU per TP rank. The node is `iris-184` with four Tesla V100-SXM2-16GB GPUs; every GPU pair is `NV2`. The final cohorts ran serially on this node, so TP=1/2/4 share hardware. A loopback client sends HTTP requests to one vLLM server, which dispatches to the TP rank processes. NCCL logs, process IDs, PCI buses and GPU UUIDs verified rank placement for every TP>1 run. TP=2 and TP=4 are one sharded replica, not independent replicas. Client, server and samplers share one Slurm task cgroup.

## 3. Implementation Details

**Software.** vLLM 0.10.2 (V0, multiprocessing executor), PyTorch 2.8.0+cu128, Transformers 4.55.4, Python 3.11.5. Server flags: FP16, `max_model_len=2048`, `gpu_memory_utilization=0.85`, prefix caching off; `max_num_seqs=64` and `max_num_batched_tokens=4096` unless stated.

**Workload.** For each repeat a pinned tokenizer produced 2,048 deterministic measured prompts and 16 disjoint warmup prompts. Strong scaling: TP=1/2/4 at C=64, N=2,048, identical prompts. Weak serving scaling: concurrency and request count scale with P (TP=1: C=4, N=256; TP=2: C=8, N=512; TP=4: C=16, N=1,024, prefixes of the same manifest). Cells run serially, in an order randomized within repeat blocks. The peak search sets C equal to `max_num_seqs` so the server batch stays full.

**Metrics.** Throughput is output tokens over the window from the first request sent to the last terminal event; startup and warmup are excluded. Steady-state throughput covers the window in which the closed loop is full. TTFT is client-observed. ITL is the client-observed gap between consecutive streamed events of one request, pooled per run; every event carried exactly one token and fewer than 2% of gaps were under 0.2 ms, so gaps are per-token intervals. Engine-histogram bucket upper bounds serve as a cross-check. KV occupancy is the mean of UTC-aligned engine-log snapshots, nominally every five seconds, rounded to 0.1%. GPU samples are per UUID; CPU and memory samples are per task cgroup. Strong speedup is `T(1)/T(P)` and efficiency is speedup/P. Weak efficiency is `T(1)/T(P)` with proportional load.

**Review.** The launcher enforces startup and drain timeouts and records teardown and post-shutdown GPU-process evidence. Each cell was accepted only after checks of job and step accounting, checksummed transfer, request identities and token counts, timing, the concurrency bound, ITL counts, KV samples, GPU and cgroup scope, placement, absence of preemption, teardown and frozen-release configuration. An independent script recomputed every headline number from raw records; all 32 final-benchmark runs pass. The two staged releases are byte-identical to the committed source.

## 4. Performance Evaluation

### 4.1 Concurrency sweep, TP=1/2

36 cells (C=1–64, N=1,024, `iris-183`). Throughput rises with C, but flattens at TP=1 (+11% from C=32 to C=64) while TTFT p95 doubles and the median inter-token gap grows from 5.8 to 21.1 ms. The TP=2 speedup grows with C.

| C | TP=1 tokens/s | TP=2 tokens/s | Speedup (efficiency) | TTFT p95 TP=1 / TP=2 (ms) | ITL p50 TP=1 / TP=2 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 167 | 189 | 1.145 (57.3%) | 30 / 31 | 5.78 / 5.08 |
| 4 | 567 | 629 | 1.117 (55.9%) | 88 / 72 | 6.40 / 5.84 |
| 8 | 945 | 1,093 | 1.168 (58.4%) | 167 / 124 | 7.20 / 6.38 |
| 16 | 1,393 | 1,708 | 1.225 (61.2%) | 327 / 236 | 8.90 / 7.43 |
| 32 | 1,831 | 2,338 | 1.281 (64.1%) | 651 / 454 | 12.25 / 9.92 |
| 64 | 2,025 | 2,822 | 1.394 (69.7%) | 1,299 / 905 | 21.12 / 15.18 |

![Throughput versus concurrency](figures/sweep/throughput.svg)
![TTFT p95 versus concurrency](figures/sweep/ttft-p95.svg)

### 4.2 Strong scaling on four GPUs

Matched same-node cohort, C=64, N=2,048, three repeats. Four GPUs give 1.94× the TP=1 throughput, 48.4% efficiency. The median inter-token gap falls 1.85× from TP=1 to TP=4.

| TP | Output tokens/s | Steady tokens/s | Tokens/s per GPU | Elapsed (s) | TTFT p95 (ms) | ITL p50 / p95 / p99 (ms) | Speedup | Efficiency (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,040 (2,039–2,042) | 2,060 | 2,040 | 128.5 | 1,254 (1,252–1,263) | 21.1 / 22.1 / 39.9 | 1 | 100 |
| 2 | 2,822 (2,808–2,829) | 2,855 | 1,411 | 92.9 | 878 (876–879) | 15.3 / 16.1 / 33.5 | 1.383 (1.375–1.388) | 69.2 |
| 4 | 3,952 (3,942–3,955) | 3,985 | 988 | 66.3 | 547 (543–555) | 11.4 / 12.2 / 29.8 | 1.937 (1.931–1.940) | 48.4 |

![Strong scaling throughput and TTFT](figures/final/final-throughput.svg)
![Speedup and weak efficiency](figures/final/final-scaling.svg)

An earlier TP=4 cohort (C=64, N=1,024) ran on `iris-184` while its TP=1/2 controls ran on `iris-183`; it gave 1.96× (1.95–1.99×), consistent with the same-node result.

### 4.3 Weak serving scaling

Concurrency and request count scale with P, so each GPU sees four concurrent requests. Elapsed time stays near constant.

| TP | C / N | Output tokens/s | Elapsed (s) | TTFT p95 (ms) | ITL p50 (ms) | Efficiency (%) | Throughput ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 / 256 | 560 | 58.5 | 88 | 6.50 | 100 | 1 |
| 2 | 8 / 512 | 1,105 | 59.3 | 123 | 6.34 | 98.2 (97.5–98.7) | 1.964 |
| 4 | 16 / 1,024 | 2,216 | 59.2 | 150 | 5.99 | 97.5 (97.1–99.2) | 3.899 |

### 4.4 Peak throughput at TP=4

The search varied `max_num_seqs` (= C) and `max_num_batched_tokens` on four GPUs. Rows with one run come from the search stage; the three best settings were then repeated three times each.

| max_num_seqs = C | Batched tokens | Runs | Output tokens/s | Steady tokens/s | TTFT p95 (ms) | ITL p50 / p95 / p99 (ms) | GPU util (%) | KV logged (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4,096 | 1 | 3,915 | 3,946 | 559 | 11.5 / 12.4 / 29.7 | 63.6 | 12.1 |
| 128 | 4,096 | 1 | 4,538 | 4,619 | 1,065 | 18.7 / 20.1 / 90.8 | 63.1 | 22.4 |
| 256 | 4,096 | 1 | 4,936 | 5,188 | 2,070 | 32.2 / 50.8 / 461.8 | 54.8 | 50.0 |
| 256 | 8,192 | 3 | 5,122 (5,082–5,153) | 5,332 | 1,831 | 32.2 / 50.4 / 400.3 | 57.7 | 47.9 |
| 256 | 16,384 | 3 | 5,142 (5,130–5,177) | 5,394 | 1,759 | 32.3 / 51.3 / 458.1 | 54.6 | 50.2 |
| 384 | 8,192 | 3 | **5,170 (5,159–5,183)** | 5,544 | 2,796 | 46.1 / 78.0 / 471.5 | 57.9 | 65.3 |

![TP=4 peak-throughput search](figures/final/peak-search.svg)

The highest measured throughput is 5,170 output tokens/s (steady-state 5,544) at 384 sequences. That is 1.31× the TP=4 C=64 value and costs 5.1× the TTFT p95. Beyond 256 sequences, throughput changes by at most 1%: all three 384-sequence runs exceed all three 256/8,192 runs, while the ranges of 256/16,384 and 384 overlap. The 256/16,384 setting gives 99.5% of the peak at 63% of its TTFT p95. No preemption occurred in any accepted run. Client gaps can exceed the engine histogram's 50 ms bound for these settings because they include API-server and client-loop delays; at 256 and 384 sequences the p99 gap is 0.4–0.5 s, against 30 ms at 64.

### 4.5 Resource use

Strong cells (C=64), 13–25 in-window KV snapshots per run. The KV pool is the engine-reported capacity in tokens, sharded across ranks; it grows with TP, so occupancy fractions are not comparable across TP. GPU memory reflects the pre-allocated pool (`gpu_memory_utilization=0.85`) and is nearly equal at all TP.

| TP | GPU util, mean (%) | GPU memory per device (MiB) | CPU (% of allocated) | Task memory peak (MiB) | KV pool (tokens) | KV logged (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84.4 | 14,254 | 16.8 | 8,236 | 57,344 | 58.0 |
| 2 | 73.3 | 14,177 | 15.9 | 15,755 | 126,864 | 25.3 |
| 4 | 62.1 | 14,231 | 15.3 | 30,612 | 261,248 | 12.8 |

![Resource use at C=64](figures/final/final-resources.svg)

## 5. Discussion

**Scaling.** Four GPUs reduce elapsed time for fixed work by 1.94× at C=64, and the median inter-token gap falls from 21.1 to 11.4 ms, but efficiency falls from 69% (TP=2) to 48% (TP=4) and mean GPU utilization from 84% to 62%. Weak serving scaling is near-ideal (97.5% at TP=4): when each GPU carries four requests, elapsed time does not grow. At that load a GPU delivers 554 tokens/s versus 2,040 for TP=1 at C=64, so weak efficiency does not mean the GPUs are efficiently used. A TP=1 server at C=64 is already well batched, which limits what extra GPUs can add at that load.

**Peak throughput.** Raising the batch limit from 64 to 256–384 gave the largest gain (+31%) and the latency cost grew faster than throughput: TTFT p95 rose from 547 ms to 1.8–2.8 s and the median inter-token gap from 11.4 to 32–46 ms, with p99 gaps of 0.4–0.5 s (30 ms at C=64); we did not test whether prefill batches interrupting decode explain those tails. Above 256 sequences throughput is flat to within 1% while mean GPU utilization stays at 55–58% and logged KV use is 48–65% of the pool, so neither KV capacity nor GPU saturation explains the plateau. The data do not identify the limit (communication, kernel launch, host scheduling or the client); we make no claim. The peak is a TP=4 result with larger scheduler limits than the matched cohort. It is not a speedup over TP=1 or TP=2, which were not searched at larger limits (the TP=1 pool holds about 89 sequences of 640 tokens).

**Limitations.** One node type, one 1.4B model, fixed-length synthetic prompts, a closed-loop client on the same node and one- to two-minute cells with three repeats. The HTTP KV gauge stayed at zero while engine logs showed nonzero values; the cause is unresolved, so KV values are sparse engine-log snapshots (five-second cadence, 0.1% rounding). Client ITL includes API-server and client-loop delay, while the engine histogram is too coarse at low load (first bucket 10 ms). One attempt failed on a launcher port clash before starting the server and was repeated; its cause was not established. Four independent TP=1 replicas, which might exceed one TP=4 server for a model this small, were not evaluated; the replica code is experimental and failed a cleanup check once.

## References

1. Kwon et al., “Efficient Memory Management for Large Language Model Serving with PagedAttention,” https://arxiv.org/abs/2309.06180.
2. EleutherAI, Pythia model card, https://huggingface.co/EleutherAI/pythia-1.4b.
3. vLLM 0.10.2 metrics implementation, https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/engine/metrics.py.
