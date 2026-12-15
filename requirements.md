# Project requirements and progress

Status snapshot: 2026-12-15. `[x]` means completed with the stated evidence; `[ ]` means incomplete or awaiting verification. A successful Slurm job is not by itself a validated measurement. Assignment requirements are listed separately from the team's methodology. Evidence is under [evidence/](evidence/README.md).

## Assignment requirements

- [x] **Deploy distributed inference with vLLM across tensor-parallel GPUs, one model on all four GPUs of a node.** TP=1/2/4 on `iris-184`; rank/PID/PCI/UUID placement verified for every TP>1 run (`evidence/final-benchmark/`).
- [x] **Measure TTFT, ITL and KV-cache utilization under varying concurrency.** Concurrency sweep C=1–64 (TP=1/2, 36 cells) and the TP=4 scheduler search C=64–384; limitations (ITL bucket bounds, five-second KV log snapshots) are stated in the report.
- [x] **Evaluate strong and weak scaling, speedup and efficiency.** Same-node matched cohort: 6 strong and 6 weak pairs, recomputed independently. Strong C=64: 1.38× (TP=2), 1.94× (TP=4). Weak: 98.2% and 97.5%.
- [x] **Report elapsed time, throughput, CPU and GPU compute and memory utilization.** Tables and figures in the report and `evidence/final-benchmark/results-tables.md`.
- [x] **Describe hardware, process/thread configuration, software and inputs.** Report sections 2 and 3; per-run `environment.txt` and `config.toml` in the archives.
- [x] **Provide an architecture diagram.** `report/figures/architecture.tex` (TikZ), drawn for the four-GPU node, with a TP layer diagram in `report/figures/tp-layer.tex`.
- [ ] **Report with the five sections** (Project Overview, System Design, Implementation Details, Performance Evaluation, Discussion). `report/report.tex` → `report/report.pdf` (LaTeX, 5 A4 pages, built by `tools/build-docs.sh`). Includes the Slurm launch and client excerpts and an experimental-setup table, and each capped section is within its page. Numbers checked against `report/data/*.csv`, visually inspected 2026-12-15. **Team approval remains.**
- [ ] **Presentation with the same five sections.** `presentation/slides.tex` → `presentation/slides.pdf` (default beamer theme, 19 slides plus a backup code slide, 16:9, TikZ diagrams). Slide text follows the structural rules of ASD-STE100: the structure check passes, but the vocabulary was not checked against the official dictionary. Visually inspected 2026-12-15. **Rehearsal of the roughly 20-minute talk and team approval remain.**
- [ ] **Submit the report before December 16 and present December 16, 13:00–17:15.** Exact cutoff, channel, slot and time zone, and registration acceptance, are unconfirmed.

## Team methodology and execution

- [x] Pin Pythia 1.4B revision `fedc38a16eea3bd36a96b906d78d11d2ce18ed79`, vLLM 0.10.2 V0 and FP16.
- [x] Validate Iris runtime and TP=1/2/4 streaming smokes.
- [x] Original 27-cell TP=1/2 campaign reviewed by a teammate ([campaign-results/review/REVIEW.md](campaign-results/review/REVIEW.md), 2026-12-15): all 27 accepted; the TP=2 cells under a documented criterion because the rank-to-UUID mapping was not logged. Team sign-off of that review is pending. The placement-instrumented replacement (`evidence/baseline-replacement-tp1-tp2/`) records the mapping directly.
- [x] Frozen releases: both staged releases are byte-identical to commit `c9c7eed`.
- [x] Matched cohort: 18 cells, three repeats, randomized within repeat blocks, serialized with dependencies, one pinned node. All accepted.
- [x] TP=4 peak search: 4 single-run cells, one follow-up probe, three-repeat confirmations of the three best settings (9 cells). All accepted. One attempt (job 6537676) failed on a port clash before starting a server and was repeated.
- [x] Per-run acceptance gates and independent recomputation from raw data; all 32 final-benchmark runs pass from the packaged repository copy (`tools/verify_evidence.py`).
- [x] Bounded launcher startup and teardown with recorded evidence; none of the 32 accepted final-benchmark runs needed a forced shutdown. Earlier TP=1/2 runs used the older launcher without this record.
- [x] Package the reviewed evidence (baseline, Phase 1 sweep, TP=4 N=1,024, final cohorts) with hashes: `python3 evidence/verify-package.py`.
- [x] 43 local unit and mock-server tests pass. They do not replace GPU or result validation.
- [x] Fresh-clone check on the development machine: install, 43 tests, evidence hash verification, independent re-derivation and `analyse --same-node` reproduce the 18-cell cohort (6 strong and 6 weak pairs).
- [x] Client-side ITL (per-token gaps at the client) for the Phase 1 sweep, the matched cohort and the peak search (`evidence/final-benchmark/client-itl/`). The engine histogram's 10 ms first bucket makes engine ITL percentiles uninformative at low load (see the campaign review).
- [ ] Explain the zero-valued HTTP KV gauge. Unresolved; the engine-log workaround is reported with its limits.
- [ ] Identify the cause of sub-linear scaling and of the throughput plateau (no profiling done).
- [ ] Peak search for TP=1/2 at larger scheduler limits (not run).
- [ ] Two-replica layout comparison: experimental code only; its cleanup gate has not passed. Not reported.
- [ ] Repeat the fresh-clone check on another machine.

## Completion handoff

- [x] README replaced with the final overview, commands, results and limitations.
- [ ] Visually inspect the exported report and slide PDFs and obtain team approval. The PDFs were inspected on 2026-12-15 and the superseded draft and working PDFs removed; team approval remains.
- [ ] Confirm submission requirements with the instructor.
