# Speaker notes

One section for each page of `slides.pdf`, in page order. The heading is
`## <page> <slide title>`. `tools/build-notes.py` checks the titles against the
PDF and writes `slides.pdfpc` (pdfpc and Podium) and `slides.pptx` (PowerPoint).

Talk: 20 minutes, three speakers. Speaker 1: pages 1-6, Speaker 2: pages 7-12,
Speaker 3: pages 13-19. Page 20 is a backup for questions. The times are targets.

## 1 High-Throughput Distributed LLM Inference
[Speaker 1 · 0:00-0:30]
- Good afternoon. We are [names].
- Our project: one vLLM server for an LLM, split across the four GPUs of one Iris node with tensor parallelism.
- We measure what the extra GPUs give, and what they cost.

## 2 The question
[Speaker 1 · 0:30-1:30]
- Pythia 1.4B fits on one 16 GB V100. So splitting it across GPUs is a choice, not a necessity.
- The question: what do four GPUs give this model, and at what cost?
- Four goals: throughput and latency at TP = 1, 2 and 4; strong and weak scaling; the highest throughput at TP = 4; every number recomputed from raw records.
- Three metrics: throughput in output tokens per second; TTFT, the time to the first token; ITL, the gap between two tokens of one request.

## 3 Input and load
[Speaker 1 · 1:30-2:45]
- The model is Pythia 1.4B in FP16, 24 layers, at a pinned revision.
- No dataset: each request is 512 synthetic token IDs in and exactly 128 tokens out.
- Fixed lengths remove length variance. Each TP size gets the same requests in the same order.
- The client is closed loop: at most C requests in flight. When a request finishes, the next one starts.
- In the figure: the time to the first token is TTFT, and the gaps between the next tokens are the ITL.

## 4 Why this is an HPC problem
[Speaker 1 · 2:45-4:00]
- Tensor parallelism splits every layer across the GPUs.
- Each Pythia layer ends in two all-reduces: one after attention, one after the MLP. That is 48 all-reduces for each step.
- The count stays at 48 for every TP size, but the arithmetic on each GPU gets smaller. So communication becomes a larger part of each step.
- The split also frees memory: weights fall from 2.64 to 0.66 GiB per GPU, and the KV pool grows from 57 thousand to 261 thousand tokens.

## 5 Architecture
[Speaker 1 · 4:00-5:30]
- One measured cell is one Slurm job: one node, one task, P GPUs, seven CPU cores for each GPU.
- The client, the API server and the engine run in the same task.
- The engine holds the scheduler, the KV block table and rank 0. The other ranks are worker processes, one for each GPU.
- Parallelism is at three levels: many HTTP streams on the host, one batch of sequences on each GPU, and one tensor split across the GPUs, joined by all-reduce over NVLink.

## 6 Execution model: one engine step
[Speaker 1 · 5:30-6:45]
- The engine works in steps. One step: schedule, broadcast, forward pass, sample, stream.
- The scheduler picks up to 64 sequences and 4,096 tokens. New prefills join running decodes.
- Rank 0 sends the step plan to the workers. All ranks run the 24 layers on their shard, with 48 all-reduces.
- Small all-reduces use the vLLM custom kernel; large ones use an NCCL ring over NVLink.
- The step is synchronous: the slowest rank sets the step time.
- Hand over: [Speaker 2] shows how we launch and check each run.

## 7 Launch: one cell is one Slurm job
[Speaker 2 · 6:45-7:45]
- Each cell is one sbatch job. For TP = 4: one node, one task, 28 CPUs, four GPUs.
- Inside, vllm serve starts one replica with the TP size. The ranks are local processes joined by NCCL.
- The client starts C async workers. Each worker takes the next request from a shared queue, so at most C requests are in flight.
- A campaign chains the jobs with afterok on one pinned node. The full code is on the backup slide.

## 8 Life of one cell
[Speaker 2 · 7:45-8:45]
- A cell goes through these stages: allocate, start, serve, warm up, measure, tear down, accept.
- The timed window is from the first request sent to the last token received. Start-up, model load and warm-up are not in it.
- A run counts only if it passes the acceptance checks: Slurm accounting, checksums, token counts, the concurrency limit, one rank on each GPU, no preemption, and a clean teardown.
- A separate script recomputes each headline number from the raw records.

## 9 Software and settings
[Speaker 2 · 8:45-9:30]
- vLLM 0.10.2 with the V0 engine and the multiprocessing executor, PyTorch 2.8, NCCL 2.27.3.
- Default scheduler limits: 64 sequences and 4,096 batched tokens. We change them only in the peak search.
- CUDA graphs and the custom all-reduce are on. Prefix caching is off, so repeated prefixes do not make the numbers better.
- Prompts go in as token IDs, so the server does no tokenization.

## 10 Experimental setup
[Speaker 2 · 9:30-10:15]
- Four experiments: a concurrency sweep at TP = 1 and 2, strong scaling, weak scaling, and a peak search at TP = 4.
- The node has four V100-SXM2 GPUs. Every GPU pair has two NVLinks.
- Strong and weak cells ran on the same node, iris-184, in random order in each repeat.
- Each value is a median of three repeats. The bars show minimum to maximum.

## 11 Concurrency sweep, TP = 1 and 2
[Speaker 2 · 10:15-11:30]
- Left: throughput increases with load, but at TP = 1 it starts to flatten. From C = 32 to 64 it increases by only 11%.
- Middle: the cost is latency. The TTFT p95 doubles from C = 32 to 64.
- Right: the median ITL also increases with load.
- TP = 2 helps more as the load increases: 1.15 times at C = 1, 1.39 times at C = 64.

## 12 Strong and weak scaling
[Speaker 2 · 11:30-13:00]
- Strong scaling, same 2,048 requests at C = 64: four GPUs are 1.94 times faster than one. That is 48% efficiency.
- Throughput goes from 2,040 to 3,952 tokens per second.
- Latency also improves: TTFT p95 falls from 1,254 to 547 ms, 2.3 times lower.
- Weak scaling, four requests for each GPU: elapsed time stays at about 59 seconds, 97.5% efficiency.
- Hand over: [Speaker 3] shows the peak, the resources and what we learned.

## 13 Peak throughput at TP = 4
[Speaker 3 · 13:00-14:15]
- At TP = 4 we raised the scheduler limits: more sequences, and more batched tokens for each step.
- The best setting, 384 sequences and 8,192 tokens, gives 5,170 tokens per second.
- That is 1.31 times the C = 64 value, but the TTFT p95 is 5.1 times higher, about 2.8 seconds.
- Above 256 sequences, throughput changes by 1% or less. 256 sequences with 16,384 tokens give 99.4% of the peak at 63% of its TTFT.
- These limits were not searched for TP = 1 and 2, so the peak is not a speedup over them.

## 14 Resource use at C = 64
[Speaker 3 · 14:15-15:00]
- GPU utilization falls from 84% to 62% as TP increases. This is the nvidia-smi value: the time with a kernel active.
- KV use falls because the pool grows with TP. KV use grows with load: at TP = 1, from 1% at C = 1 to 57% at C = 64.
- Host CPU use stays at 15 to 17% of the allocation.
- GPU memory is 13.7 to 13.9 GiB on each GPU, because vLLM reserves 85% at start-up.

## 15 Bottlenecks
[Speaker 3 · 15:00-16:15]
- Communication: each step has 48 all-reduces for every TP size. Four GPUs cut the median ITL by only 1.85 times. This matches a fixed cost in each step: collectives, kernel launches and host scheduling. We did not profile, so we do not separate these causes.
- Memory: it does not explain the strong speedup. At C = 64, TP = 1 uses only 58% of its KV pool. Memory matters only for large batches: one GPU holds about 89 sequences.
- Host and I/O: client and server share one cgroup. Above 256 sequences, the p99 token gap is 0.4 to 0.5 seconds. Our data do not show the cause of the plateau.

## 16 Replicas or one TP server?
[Speaker 3 · 16:15-17:30]
- The model fits one GPU, so the obvious alternative is four independent copies.
- We did not measure replicas. This is an estimate from the sweep, with perfect load balancing and no router cost.
- Four TP = 1 replicas at C = 16 each: about 5,570 tokens per second, TTFT p95 327 ms. One TP = 4 server at C = 64: 3,952 tokens per second and 547 ms.
- The estimate is even above our tuned peak of 5,170.
- So for this model: TP helps a lightly loaded service. Under heavy load, replicas give more throughput and lower latency.

## 17 Lessons learned
[Speaker 3 · 17:30-18:30]
- Weak efficiency can hide idle GPUs: 97.5% weak efficiency, but only 554 tokens per second for each GPU, against 2,040 for one GPU.
- Scheduler limits are a second lever: on the same four GPUs, a larger batch limit gave 31% more.
- Use more than one metric source: the HTTP KV gauge showed zero, the engine log showed the true values.
- Compare on one node: matched cells in random order remove node-to-node variance.

## 18 Limitations and extensions
[Speaker 3 · 18:30-19:15]
- Limitations: one node type, one small model, synthetic fixed-length prompts, the client on the same node, and no peak search at TP = 1 and 2.
- Next steps: measure the replicas; use one all-reduce per layer, because Pythia's attention and MLP read the same input, so 24 instead of 48; a model that needs TP, such as Pythia 6.9B or 12B; Nsight traces; open-loop arrivals.

## 19 Summary
[Speaker 3 · 19:15-20:00]
- Four GPUs give 1.94 times the throughput and 2.3 times lower TTFT at 64 requests.
- Weak efficiency is 97.5%, and tuned limits reach 5,170 tokens per second.
- For a model that fits one GPU, TP lowers latency at light load. Under heavy load, replicas are the better use of the GPUs.
- Thank you. We are happy to take questions.

## 20 Backup: launch and client code
[Backup · only for questions]
- The full launch chain: sbatch, then srun with one task that owns all TP GPUs, then vllm serve, then the benchmark client.
- The client: C async workers share one queue in manifest order. Each request is one streamed response, and each token is timed.
- Possible questions:
- Why not data parallelism? The replica estimate on page 16 says it is better under heavy load. Our replica code exists, but we did not measure it.
- Why do the weak efficiencies differ from the ratio of the medians? They are medians of per-repeat ratios. The difference is at most 1.5 points.
- Why a 1.4B model? It fits one V100, so we can compare TP against one GPU. A model that needs TP is the next step.
