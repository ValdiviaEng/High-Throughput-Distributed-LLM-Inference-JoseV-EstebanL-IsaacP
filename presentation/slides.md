# High-throughput distributed LLM inference

**Working presentation — team review and final PDF inspection pending.**

---

## 1. Project Overview — question

- How much output-token throughput can one vLLM model reach using all four GPUs of an Iris node?
- How does it scale with GPU count, and what does it cost in latency and resources?
- Pythia 1.4B, FP16; synthetic prompts: 512 tokens in, 128 tokens out.

---

## 1. Project Overview — parallel inference

- Autoregressive decode depends on the preceding tokens; continuous batching shares each step across requests.
- Tensor parallelism shards every layer across GPUs and all-reduces partial results.
- More GPUs can cut compute and enlarge the KV pool, but add communication.
- Three experiments: concurrency sweep, matched TP=1/2/4 scaling, TP=4 peak search.

---

## 2. System Design — architecture

![One model across the GPUs of one node](../report/architecture.svg)

- One Slurm job per measurement: one node, 7 CPUs and 1 GPU per TP rank.
- `iris-184`: 4 × V100-SXM2-16GB, all pairs NV2; TP=1/2/4 on the same node.

---

## 2. System Design — placement and isolation

- Loopback client, one vLLM server, TP rank processes; one task cgroup.
- Rank, PID, PCI bus and GPU UUID verified in every TP>1 run.
- Runs serialized, randomized within repeat blocks; TP=2/4 is one sharded replica.

---

## 3. Implementation Details — software

- vLLM 0.10.2 V0; PyTorch 2.8.0+cu128; Transformers 4.55.4; Python 3.11.5.
- FP16; `max_num_seqs=64`, `max_num_batched_tokens=4096` unless stated; prefix caching off.
- Launcher with startup and drain timeouts, teardown evidence and GPU-process check.

---

## 3. Implementation Details — workload

- Closed-loop client: at most C streaming requests in flight.
- Strong: TP=1/2/4, C=64, N=2,048, identical prompts. Weak: C=4P, N=256P.
- Peak search: C = `max_num_seqs` from 64 to 384; best settings repeated three times.
- 16 disjoint warmup requests; three repeats per cell.

---

## 3. Implementation Details — measurement and review

- Client timing, TTFT and per-token ITL gaps; engine ITL histogram and UTC engine-log KV snapshots.
- GPU samples by UUID; task-cgroup CPU and memory.
- Per-run acceptance gates, then independent recomputation from raw data: 32 of 32 pass.
- Staged releases are byte-identical to the committed source.

---

## 4. Performance Evaluation — concurrency sweep (TP=1/2)

![Throughput versus concurrency](../report/figures/sweep/throughput.svg)

- C=1 → 64: TP=1 167 → 2,025 tokens/s; TP=2 189 → 2,822 tokens/s.
- TP=1 gains only 11% from C=32 to C=64.

---

## 4. Performance Evaluation — latency

![TTFT p95](../report/figures/sweep/ttft-p95.svg)

- TTFT p95 rises with concurrency: TP=1 30 → 1,299 ms, TP=2 31 → 905 ms.
- Client-observed ITL p50, C=1 → 64: TP=1 5.8 → 21.1 ms; TP=2 5.1 → 15.2 ms (one token per event).

---

## 4. Performance Evaluation — strong scaling on four GPUs

![Strong scaling](../report/figures/final/final-throughput.svg)

- C=64, N=2,048, same node: 2,040 / 2,822 / 3,952 tokens/s at TP=1 / 2 / 4.
- TTFT p95 1,254 / 878 / 547 ms; ITL p50 21.1 / 15.3 / 11.4 ms.

---

## 4. Performance Evaluation — speedup and weak scaling

![Speedup and weak efficiency](../report/figures/final/final-scaling.svg)

- Speedup 1.38× (TP=2) and 1.94× (TP=4); efficiency 69% and 48%.
- Weak serving efficiency 98.2% and 97.5%: elapsed time stays near 59 s.

---

## 4. Performance Evaluation — peak throughput (TP=4)

![Peak search](../report/figures/final/peak-search.svg)

- Peak 5,170 tokens/s (5,159–5,183) at 384 sequences, 8,192 batched tokens; TTFT p95 2,796 ms.
- 256 sequences, 16,384 batched tokens: 5,142 tokens/s at TTFT p95 1,759 ms.
- Plateau above 256 sequences: at most +1%. ITL p50 11 → 32–46 ms; p99 gaps 0.4–0.5 s.

---

## 4. Performance Evaluation — resource use

![Resources at C=64](../report/figures/final/final-resources.svg)

- Mean GPU utilization 84% / 73% / 62% at TP=1 / 2 / 4; CPU about 15–17% of allocated.
- KV pools 57,344 / 126,864 / 261,248 tokens; occupancy not comparable across TP.

---

## 5. Discussion — what the results show

- Four GPUs give 1.94× at fixed load, with falling efficiency and GPU utilization.
- Weak scaling is near-ideal, but at four requests per GPU the GPUs are lightly loaded.
- A larger batch gave +31% at TP=4 and cost 5× TTFT p95; it is not a speedup over TP=1.
- The measurements do not identify the cause of the scaling gap or the plateau.

---

## 5. Discussion — limitations and questions

- One node type, one 1.4B model, fixed-length synthetic prompts, closed-loop same-node client.
- KV values are sparse log snapshots; the HTTP KV gauge read zero, cause unresolved.
- Client ITL includes API-server and client-loop delay; engine histogram is too coarse at low load.
- Not evaluated: TP=1/2 at larger limits, independent replicas, prefix caching.
- Questions?
