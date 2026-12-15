# Project requirements and progress

Status snapshot: 2026-12-15 (run review completed; report and slides not yet written). `[x]` means completed with the stated evidence; `[ ]` means incomplete or awaiting verification. A successful Slurm job is not by itself a validated measurement. The assignment requirements below are distinguished from the team's chosen methodology.

## Assignment requirements

- [ ] **Deploy distributed inference with vLLM or SGLang across tensor-parallel GPUs.** vLLM TP=1/2 smokes succeeded; final TP=2 ranks and allocated GPU UUIDs were observed separately, but exact mapping and final placement review remain unresolved.
- [ ] **Measure TTFT, ITL and KV-cache utilization under varying concurrency.** Instrumentation and campaign data exist; validate each run and document histogram and log-snapshot limitations.
- [ ] **Evaluate strong and weak scaling, speedup and efficiency.** The planned paired 27-cell matrix completed; matched data, exclusions and computed comparisons remain to be reviewed.
- [ ] **Report elapsed time, throughput and CPU/GPU compute and memory utilization.** Raw evidence was recorded; validate scope, sample coverage and final plots.
- [ ] **Describe hardware, process/thread configuration, software and inputs.** Evidence exists in run artifacts; verify it and include it in final deliverables.
- [ ] **Provide an architecture diagram.** `report/architecture.svg` is a draft; annotate verified placement, processes and communication before submission.
- [ ] **Report: Project Overview (one page).** Draft exists; finalize problem, inputs and HPC relevance.
- [ ] **Report: System Design (maximum one page).** Draft exists; finalize architecture and measured execution model.
- [ ] **Report: Implementation Details (maximum one page).** Draft exists; document the actual validated implementation.
- [ ] **Report: Performance Evaluation.** Add reviewed results, methodology, plots and uncertainty.
- [ ] **Report: Discussion (maximum one page).** Add evidence-supported bottlenecks, limitations and conclusions.
- [ ] **Presentation with the same five sections.** Draft exists; finalize figures, architecture and approximately 20-minute team presentation plus questions.
- [ ] **Submit report before December 16 and present December 16, 13:00–17:15.** Confirm exact cutoff, channel, slot and time zone with the instructor/team. Registration acceptance remains unconfirmed.

## Team methodology and execution

- [x] Pin Pythia 1.4B revision `fedc38a16eea3bd36a96b906d78d11d2ce18ed79`, vLLM 0.10.2 V0 and FP16 for the campaign.
- [x] Validate Iris runtime and TP=1/2 streaming smokes after the Transformers 4.55.4 compatibility fix.
- [x] Generate three 512-request measured manifests and three disjoint 16-request warmup manifests, with 512/128 input/output token lengths.
- [x] Submit the 27-cell matrix, randomized within repeat blocks and serialized with dependencies.
- [x] Observe `COMPLETED 0:0` for all 27 Slurm jobs and their recorded steps on 2026-12-14.
- [x] Pass 19 local unit and mock-server integration tests. These do not replace GPU or result validation.
- [x] Validate file transfer hashes, all request counts and identities, token counts, timing windows, ITL intervals, KV capacity and log samples for every run. All 27 pass; see [campaign-results/review/REVIEW.md](campaign-results/review/REVIEW.md) (2026-12-15, team sign-off pending).
- [x] Validate GPU UUID and cgroup scope, rank placement, hardware matching and startup/shutdown; record exclusions. All 27 accepted, no exclusions. TP=2 is accepted under a documented criterion: only the 2 allocated GPUs are visible, both hold half-size shards, and the GPUs are identical V100-16GB on a symmetric NV2 link. The exact rank-to-UUID mapping remains an unlogged limitation.
- [ ] Review the zero-valued HTTP KV gauge discrepancy and report the engine-log workaround's five-second nominal cadence and 0.1% rounding. Limitation documented in the review; root cause still unknown; must appear in the report.
- [x] Generate and independently check accepted results and matched plots; publish their provenance alongside raw evidence. Outputs are in `campaign-results/analysis/` (12 strong and 3 weak pairs); 3 pairs were hand-checked against raw requests. The engine-ITL plots are uninformative (10 ms bucket); a client-ITL plot is still needed.
- [ ] Finish standalone reproduction instructions, final deliverables and a clean-clone verification.

## Completion handoff

- [ ] Replace the temporary handoff sections of [README.md](README.md) using its completion instructions, while retaining validated usage and measurement limitations.
- [ ] Link final report, slides, figures and reviewed results; verify links and visually inspect PDFs.
- [ ] Confirm submission requirements and obtain the team's approval before submission.
