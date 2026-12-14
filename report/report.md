# High-throughput distributed LLM inference

**Draft — incomplete, not for submission.** No inference benchmark has been accepted. All performance figures and conclusions remain pending.

## 1. Project Overview

This project studies the throughput–latency trade-off of serving a decoder-only language model over multiple GPUs. The candidate input is a seeded synthetic set of fixed-length token-ID prompts; the candidate model is Pythia 1.4B, revision `fedc38a16eea3bd36a96b906d78d11d2ce18ed79`. We plan to vary client concurrency and compare one model replica using one and two tensor-parallel GPUs.

Autoregressive generation computes the next token from the prompt and previous tokens while keeping weights fixed (`LLM_B.pdf`, physical pp. 41–43). The GPUs partition parts of the model computation and communicate partial results. The extra memory capacity may allow larger serving workloads, but communication and synchronization can offset speedups.

## 2. System Design

The [architecture diagram](architecture.svg) shows the tested one-node arrangement: a loopback streaming client sends requests to a single vLLM scheduler; two tensor-parallel workers share the model over two GPUs. Job 6533031 used a single Slurm launcher task with 14 CPUs and two GPUs; its server log identified TP ranks 0 and 1. Exact GPU UUIDs, CPU affinity and interconnect must be taken from each measured run. TP is not independent replicated serving.

## 3. Implementation Details

The prototype has an asynchronous streaming client, deterministic token-ID manifests and sampled engine/device telemetry. A candidate Slurm launcher starts one server in a one-node allocation. Final runtime flags and the launcher are not yet validated on a working service.

## 4. Performance Evaluation

**[RESULT PENDING: complete the TP=1 and TP=2 streaming smoke, matched repeated campaign and validated analysis.]** Report input/output lengths, concurrency, model and software revisions, GPU model, topology, CPU allocation, number of attempts/completions, and timing boundaries.

Required plots: p50/p95 TTFT and ITL by concurrency, KV occupancy and per-GPU memory/utilization, throughput and elapsed time, strong-scaling speedup/efficiency, and weak-scaling time/efficiency. Add CPU memory and compute utilization with the verified collection scope.

For identical completed work, strong speedup is `T1 / TP`; efficiency is speedup divided by the number of GPUs. For weak serving scaling, scale the request count and concurrency with the number of GPUs and report normalized elapsed time, throughput per GPU and latency.

**Observed preflight and smoke only:** Iris job 6501330 reported a Tesla V100-SXM2-32GB, vLLM 0.10.2, Torch 2.8.0+cu128 and an FP16 tensor sum of 8.0. The first serving smoke, job 6501344, failed with Transformers 5.27.0; after pinning Transformers 4.55.4 and resolving its dependencies, one-GPU smoke 6501405 served four tokens. These are not performance evidence.

## 5. Discussion

**[RESULT PENDING: link any bottleneck claims to accepted measurements.]** Candidate factors to investigate include request queueing, KV capacity, GPU communication, host-side load generation and memory bandwidth. Explain the scope of each metric and avoid inferring live KV occupancy from device-wide memory.

## References

1. Kwon et al., “Efficient Memory Management for Large Language Model Serving with PagedAttention,” https://arxiv.org/abs/2309.06180.
2. EleutherAI, Pythia model card, https://huggingface.co/EleutherAI/pythia-1.4b.
3. Course material `LLM_B.pdf`, physical pp. 34–39 and 41–43; `7__Scaling_Deep_Learning.pdf`, physical pp. 3–5 and 7–10.
