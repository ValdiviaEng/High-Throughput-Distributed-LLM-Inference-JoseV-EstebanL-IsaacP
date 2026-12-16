# Speaker notes

One section for each page of `slides.pdf`, in page order. The heading is
`## <page> <slide title>`. `tools/build-notes.py` checks the titles against the
PDF and writes `slides.pdfpc` (pdfpc and Podium) and `slides.pptx` (PowerPoint).

Talk: 20 minutes, three speakers. Speaker 1: pages 1-6, Speaker 2: pages 7-12,
Speaker 3: pages 13-19. Page 20 is a backup for questions. The times are targets:
Overview 2:30, System Design 3:00, Implementation Details 3:00, Performance
Evaluation 8:30, Discussion 3:00.

## 1 High-Throughput Distributed LLM Inference
[Speaker 1 · 0:00-0:20]
- Good afternoon. We are José, Esteban and Isaac.
- Our project: one vLLM server for an LLM, split across the four GPUs of one Iris node with tensor parallelism.
- We measure what the extra GPUs give, and what they cost.

## 2 The question
[Speaker 1 · 0:20-1:00]
- Pythia 1.4B fits on one 16 GB V100. So splitting it across GPUs is a choice, not a necessity.
- The question: what do four GPUs give this model, and at what cost?
- Three metrics: throughput in output tokens per second; TTFT, the time to the first token; ITL, the gap between two tokens of one request.

## 3 Input and load
[Speaker 1 · 1:00-1:45]
- The model is Pythia 1.4B in FP16, 24 layers, at a pinned revision.
- No dataset: each request is 512 synthetic token IDs in and exactly 128 tokens out. Each TP size gets the same requests in the same order.
- The client is closed loop: at most C requests in flight. When a request finishes, the next one starts.

## 4 Why this is an HPC problem
[Speaker 1 · 1:45-2:30]
- Tensor parallelism splits every layer across the GPUs.
- Each Pythia layer ends in two all-reduces: one after attention, one after the MLP. That is 48 all-reduces for each step, plus one in the input embedding and one gather of the output logits.
- The count is the same at TP = 2 and 4 (TP = 1 has none), but the arithmetic on each GPU gets smaller. So communication becomes a larger part of each step.
- The split also frees memory: weights fall from 2.64 to 0.66 GiB per GPU, and the KV pool grows from 57 thousand to 261 thousand tokens.

## 5 Architecture
[Speaker 1 · 2:30-4:00]
- One measured cell is one Slurm job: one node, one task, P GPUs, seven CPU cores for each GPU.
- The client, the API server and the engine run in the same task.
- The engine holds the scheduler, the KV block table and rank 0. The other ranks are worker processes, one for each GPU.
- Parallelism is at three levels: many HTTP streams on the host, one batch of sequences on each GPU, and one tensor split across the GPUs, joined by all-reduce over NVLink.

## 6 Execution model: one engine step
[Speaker 1 · 4:00-5:30]
- The engine works in steps. One step: schedule, broadcast, forward pass, sample, stream.
- The scheduler picks up to 64 sequences and 4,096 tokens. New prefills join running decodes.
- Rank 0 sends the step plan to the workers. All ranks run the 24 layers on their shard, with 48 layer all-reduces.
- Small all-reduces use the vLLM custom kernel; large ones use an NCCL ring over NVLink.
- The step is synchronous: the slowest rank sets the step time.
- Hand over to the next speaker: how we launch and check each run.

## 7 Launch: one cell is one Slurm job
[Speaker 2 · 5:30-6:30]
- Each cell is one sbatch job. For TP = 4: one node, one task, 28 CPUs, four GPUs.
- Inside, vllm serve starts one replica with the TP size. The ranks are local processes joined by NCCL.
- The client starts C async workers. Each worker takes the next request from a shared queue, so at most C requests are in flight.
- A campaign chains the jobs with afterok on one pinned node. The full code is on the backup slide.

## 8 Life of one cell
[Speaker 2 · 6:30-7:30]
- A cell goes through these stages: allocate, start, serve, warm up, measure, tear down, accept.
- The timed window is from the first request sent to the last token received. Start-up, model load and warm-up are not in it.
- A run counts only if it passes the acceptance checks: Slurm accounting, checksums, token counts, the concurrency limit, one rank on each GPU, no preemption, and a clean teardown.
- A separate script recomputes each headline number from the raw records.

## 9 Software and settings
[Speaker 2 · 7:30-8:30]
- vLLM 0.10.2 with the V0 engine and the multiprocessing executor, PyTorch 2.8, NCCL 2.27.3.
- Default scheduler limits: 64 sequences and 4,096 batched tokens. We change them only in the peak search.
- CUDA graphs and the custom all-reduce are on. Prefix caching is off, so repeated prefixes do not make the numbers better.
- Prompts go in as token IDs, so the server does no tokenization.

## 10 Experimental setup
[Speaker 2 · 8:30-9:30]
- Four experiments: a concurrency sweep at TP = 1 and 2, strong scaling, weak scaling, and a peak search at TP = 4.
- The node has four V100-SXM2 GPUs. Every GPU pair has two NVLinks.
- Strong and weak cells ran on the same node, iris-184, in random order in each repeat.
- Each value is a median of three repeats. The bars show minimum to maximum.
- Peak search: 14 runs passed. The plot shows 12, because two settings were repeated three times.

## 11 Concurrency sweep, TP = 1 and 2
[Speaker 2 · 9:30-11:15]
- Left: throughput increases with load, but at TP = 1 it starts to flatten. From C = 32 to 64 it increases by only 11%.
- Middle: the cost is latency. The TTFT p95 doubles from C = 32 to 64.
- Right: the median ITL also increases with load.
- TP = 2 helps more as the load increases: 1.15 times at C = 1, 1.39 times at C = 64.

## 12 Strong and weak scaling
[Speaker 2 · 11:15-13:30]
- Strong scaling, same 2,048 requests at C = 64: four GPUs are 1.94 times faster than one. That is 48% efficiency.
- Throughput goes from 2,040 to 3,952 tokens per second, or from 15.9 to 30.9 requests per second.
- Latency also improves: TTFT p95 falls from 1,254 to 547 ms, 2.3 times lower.
- Weak scaling, four requests for each GPU: elapsed time stays at about 59 seconds, 97.5% efficiency.
- Hand over to the next speaker: the peak, the resources and what we learned.

## 13 Peak throughput at TP = 4
[Speaker 3 · 13:30-15:15]
- At TP = 4 we raised the scheduler limits: more sequences, and more batched tokens for each step.
- The best setting, 384 sequences and 8,192 tokens, gives 5,170 tokens per second, or 40.4 requests per second.
- That is 1.31 times the C = 64 value, but the TTFT p95 is 5.1 times higher, about 2.8 seconds.
- Above 256 sequences, throughput changes by 1% or less. 256 sequences with 16,384 tokens give 99.4% of the peak at 63% of its TTFT.
- These limits were not searched for TP = 1 and 2, so the peak is not a speedup over them.

## 14 Resource use at C = 64
[Speaker 3 · 15:15-17:00]
- GPU utilization falls from 84% to 62% as TP increases. This is the nvidia-smi value: the time with a kernel active.
- KV use falls because the pool grows with TP. KV use grows with load: at TP = 1, from 1% at C = 1 to 57% at C = 64.
- Host CPU use stays at 15 to 17% of the allocation. Host memory is about 7.5 to 8 GiB for each TP rank.
- GPU memory is 13.7 to 14.2 GiB on each GPU, because vLLM reserves 85% at start-up.

## 15 Where latency grows at the throughput plateau
[Speaker 3 · 17:00-17:45]
- Each bar separates engine time per request: arrival to first schedule, first schedule to first token, and first token to completion. The segments show medians of three run means.
- Follow the two 8k-token bars. At 384 instead of 256 clients, throughput improves only 0.9%, yet mean queue time rises from 0.74 to 1.15 seconds and mean decode time from 5.24 to 7.38 seconds. Prefill stays near 0.13 seconds.
- No KV preemptions were logged. Decode is wall-clock time, which includes interleaved work for other requests; this does not apportion communication, kernels or host overhead.

## 16 Replicas or one TP server? An estimate
[Speaker 3 · 17:45-18:45]
- The model fits one GPU, so the obvious alternative is four independent copies. We did not measure them: this is an estimate from the sweep, with perfect load balancing and no router cost.
- Four TP = 1 replicas at C = 16 each: about 5,570 tokens per second, TTFT p95 327 ms. One TP = 4 server at C = 64: 3,952 tokens per second and 547 ms.
- At light load, TP only shortens the gap between tokens, 6.0 against 6.5 ms, and the first token comes later, 150 against 88 ms. Under heavy load, replicas would give more throughput and lower latency.

## 17 The shared HTTP pool hid KV activity
[Speaker 3 · 18:45-19:15]
- Both samplers read the same server in one RTX run. The old sampler competed for the client's 64 HTTP connections and returned sixteen zeros. A separate connection saw nonzero KV use in 90 of 97 scrapes.
- The client now gives metrics their own pool. This explains the bias reproduced on the RTX; the historical Iris measurements still come from engine logs.

## 18 Short throughput check on one RTX 5070 Ti
[Speaker 3 · 19:15-19:40]
- Two short runs on a different single GPU, with the same model and request manifest. Going from 64 to 80 clients while doubling the token limit gave about 1% more throughput and 26% higher TTFT p95.
- This is a local check, outside the V100 curves. No new Iris GPU slot was available for tuned TP = 1 or 2 or a matched replica comparison.

## 19 Summary
[Speaker 3 · 19:40-20:00]
- Four GPUs give 1.94 times the throughput and 2.3 times lower TTFT at 64 requests. Tuned limits reach 5,170 tokens per second.
- At 256 sequences and 16,384 batched tokens, we get 99.4% of peak throughput with 63% of the peak configuration's p95 time to first token.
- Thank you. We are happy to take questions.

## 20 Backup: launch and client code
[Backup · only for questions]
- The full launch chain: sbatch, then srun with one task that owns all TP GPUs, then vllm serve, then the benchmark client.
- The client: C async workers share one queue in manifest order. Each request is one streamed response, and each token is timed.
- Possible questions and answers:
- Q: Is your ITL the true time between tokens? A: Yes. In every accepted run, each streamed event carried exactly one token, and fewer than 2% of the gaps were under 0.2 ms. The gap measured at the client also includes API-server and client delay. The engine histogram is only a cross-check: its first bucket is 10 ms.
- Q: What does "KV use" mean, and why is GPU memory flat? A: vLLM reserves 85% of each GPU at start-up, so GPU memory is always 13.7 to 14.2 GiB. KV use is the part of that reserved pool that holds tokens. We read it from the engine log every 5 seconds. The pool is 57,344, 126,864 and 261,248 tokens at TP = 1, 2 and 4.
- Q: Why is the speedup only 1.94 on four GPUs? A: TP splits the model arithmetic and adds 48 layer all-reduces, one embedding all-reduce and one logits gather per step. GPU busy time fell from 84% to 62%. We did not profile the time spent in communication, GPU kernels or host scheduling, so we cannot attribute the gap to one cause.
- Q: Why not data parallelism? A: We did not measure it. Our estimate from the one-GPU runs: four replicas at 16 requests each give about 5,570 tokens/s, TTFT p95 327 ms, against 3,952 tokens/s and 547 ms for one TP = 4 server at 64 requests. At light load, TP gives a shorter gap between tokens but a later first token. Our replica code exists, but it is experimental.
- Q: Why is weak efficiency so high? A: Each GPU gets only four requests. Elapsed time stays at 59 seconds, but each GPU makes only 554 tokens/s, against 2,040 for one fully loaded GPU.
- Q: Why do the weak efficiencies differ from the ratio of the medians? A: They are medians of per-repeat ratios. The difference is at most 1.5 points.
- Q: How many requests per second? A: Each request has 128 output tokens. At 64 requests in flight: 15.9, 22.0 and 30.9 requests/s at TP = 1, 2 and 4. At the peak: 40.4 requests/s.
- Q: Did any run fail? A: All 32 final cells passed and completed 52,480 requests. No request failed. One more job stopped after 2 seconds, before its server started, because its network port was in use. We ran that setting again. The evidence folder keeps every attempt.
- Q: How much host memory and CPU? A: The whole task peaks at 8.0, 15.4 and 29.9 GiB at TP = 1, 2 and 4, page cache included: about 7.5 to 8 GiB for each TP rank. CPU use is 15 to 17% of the allocated cores.
- Q: Why did the HTTP KV gauge sometimes show zero? A: The old sampler shared the bounded load connection pool. In the paired RTX run it returned 16 zeros, while a separate connection saw nonzero values in 90 of 97 scrapes. This demonstrates sampling bias on the RTX; all Iris KV values in the report still come from engine logs.
- Q: Which communication library? A: NCCL 2.27.3. Its logs show ring channels between the four GPUs over NVLink peer-to-peer. vLLM's custom all-reduce kernel is active at TP = 2 and 4.
- Q: Why did TP = 1 not run the peak settings? A: Its KV pool holds about 89 sequences of 640 tokens. 256 to 384 sequences do not fit. So the 5,170 tokens/s peak is not a speedup over TP = 1.
- Q: Why a 1.4B model with fixed-length synthetic prompts? A: It fits one V100, so we can compare TP against one GPU, and each TP size gets the same work with no length variance. A model that needs TP and real prompt lengths are the next steps.
