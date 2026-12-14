# High-throughput distributed LLM inference

**DRAFT — no benchmark results yet.**

---

## 1. Project Overview

- Question: how do throughput, latency and cache occupancy change with concurrency and tensor parallelism?
- Input: reproducible fixed-length synthetic token IDs; Pythia 1.4B candidate.
- HPC relevance: GPUs share a model's computation and cache capacity, with communication overhead.

---

## 2. System Design

- One Slurm GPU node; one streaming server and one client.
- One model replica; rank-to-GPU placement and links **to verify**.
- Add the mandatory architecture diagram after the TP=2 smoke.

---

## 3. Implementation Details

- vLLM candidate, FP16, token-ID streaming and closed-loop request concurrency.
- Warm up separately; record failures, counters and raw telemetry.
- Show the verified Slurm launcher and actual configuration.

---

## 4. Performance Evaluation

- **Pending:** accepted TP=1/2 repeated runs and matched workloads.
- Add throughput, TTFT/ITL, cache and CPU/GPU utilization versus concurrency.
- Add strong/weak scaling, speedup and efficiency, with hardware and workload captions.

---

## 5. Discussion

- **Pending:** measured bottlenecks, limitations and supported conclusions.
- Potential factors: KV capacity, CPU load generation, GPU communication and scheduling.
- Future work: longer contexts, prefix caching, additional GPUs or nodes.
