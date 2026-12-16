# Project requirements and progress

Status snapshot: 2026-12-16. `[x]` means completed with the stated evidence; `[ ]` means awaiting verification or execution. Evidence is under [evidence/](evidence/README.md).

## Assignment requirements

- [x] **Deploy distributed inference with vLLM across tensor-parallel GPUs, one model on all four GPUs of a node.** TP=1/2/4 on `iris-184`; rank/PID/PCI/UUID placement verified for every TP>1 run (`evidence/final-benchmark/`).
- [x] **Measure TTFT, ITL and KV-cache utilization under varying concurrency.** Concurrency sweep C=1–64 (TP=1/2, 36 cells) and the TP=4 scheduler search C=64–384; ITL is measured at the client (one token per streamed event), with the engine histogram as a cross-check; KV use comes from engine-log snapshots every five seconds. Limitations are stated in the report.
- [x] **Evaluate strong and weak scaling, speedup and efficiency.** Same-node matched cohort: 6 strong and 6 weak pairs, recomputed independently. Strong C=64: 1.38× (TP=2), 1.94× (TP=4). Weak: 98.2% and 97.5%.
- [x] **Report elapsed time, throughput, CPU and GPU compute and memory utilization.** Tables and figures in the report and `evidence/final-benchmark/results-tables.md`, including requests/s and host memory (added 2026-12-16).
- [x] **Describe hardware, process/thread configuration, software and inputs.** Report sections 2 and 3; per-run `environment.txt` and `config.toml` in the archives.
- [x] **Provide an architecture diagram.** `report/figures/architecture.tex` (TikZ), drawn for the four-GPU node, with a TP layer diagram in `report/figures/tp-layer.tex`.
- [x] **Report with the five sections** (Project Overview, System Design, Implementation Details, Performance Evaluation, Discussion). `report/report.tex` → `report/report.pdf` (LaTeX, 5 A4 pages, built by `tools/build-docs.sh`). Includes the Slurm launch and client excerpts and an experimental-setup table. Overview fits page 1; System Design, Implementation Details and Discussion are each under one page. Corrected version of 2026-12-16 ([CHANGES.md](CHANGES.md)); every changed number checked against the evidence and every page inspected.
- [x] **Presentation with the same five sections.** `presentation/slides.tex` → `presentation/slides.pdf` (default beamer theme, 19 slides plus a backup code slide, 16:9, TikZ diagrams). The footer of every slide shows its section title. Speaker notes (`presentation/notes.md`, also in `slides.pdfpc` and `slides.pptx`) give a 20-minute timing (Overview 2:30, System Design 3:00, Implementation Details 3:00, Performance Evaluation 8:30, Discussion 3:00) and prepared answers to likely questions. Slide text follows the structural rules of ASD-STE100; the vocabulary was not checked against the official dictionary. Corrected and inspected 2026-12-16.
- [x] **Submit the report before December 16.** The previous version (commit `25c42d8`) was submitted.
- [ ] **Present on 16 December, 13:00–17:15.** Materials are ready; the outcome is unrecorded.

## Team methodology and execution

- [x] Pin Pythia 1.4B revision `fedc38a16eea3bd36a96b906d78d11d2ce18ed79`, vLLM 0.10.2 V0 and FP16.
- [x] Validate Iris runtime and TP=1/2/4 streaming smokes.
- [x] Placement-instrumented TP=1/2 baseline: all 27 cells passed, with TP=2 rank-to-UUID mapping recorded directly (`evidence/baseline-replacement-tp1-tp2/`). The [original campaign review](campaign-results/review/REVIEW.md) is archived; formal team sign-off is unrecorded and the final report does not rely on that archive.
- [x] Frozen releases: both staged releases are byte-identical to commit `c9c7eed`.
- [x] Matched cohort: 18 cells, three repeats, randomized within repeat blocks, serialized with dependencies, one pinned node. All accepted.
- [x] TP=4 peak search: 4 single-run cells, one follow-up probe, three-repeat confirmations of the three best settings (9 cells). All accepted. One attempt (job 6537676) failed on a port clash before starting a server and was repeated.
- [x] Per-run acceptance gates and independent recomputation from raw data; all 32 final-benchmark runs pass from the packaged repository copy (`tools/verify_evidence.py`).
- [x] Bounded launcher startup and teardown with recorded evidence; none of the 32 accepted final-benchmark runs needed a forced shutdown. Earlier TP=1/2 runs used the older launcher without this record.
- [x] Package the reviewed evidence (baseline, Phase 1 sweep, TP=4 N=1,024, final cohorts) with hashes: `python3 evidence/verify-package.py`.
- [x] 43 local unit and mock-server tests pass. They do not replace GPU or result validation.
- [x] Fresh-clone check on the development machine: install, 43 tests, evidence hash verification, independent re-derivation and `analyse --same-node` reproduce the 18-cell cohort (6 strong and 6 weak pairs).
- [x] Client-side ITL (per-token gaps at the client) for the Phase 1 sweep, the matched cohort and the peak search (`evidence/final-benchmark/client-itl/`). The engine histogram's 10 ms first bucket makes engine ITL percentiles uninformative at low load (see the campaign review).
- [x] Recheck all 101 packaged runs from raw records and quantify the HTTP KV discrepancy across cohorts. All 859 in-window HTTP KV readings in the matched cohort were zero despite nonzero engine logs; some other runs had nonzero HTTP values. The reported KV measurements use the engine logs. See [closeout verification](evidence/closeout-20261216.md).
- [x] Bound teardown in the experimental replica launcher and verify the delayed worker case with a local mock.
- [x] Locate the extra queue and decode time at the TP=4 throughput plateau from the accepted Iris runs (`tools/export_phase_data.py`).
- [x] Reproduce the HTTP gauge sampling bias on one RTX 5070 Ti and verify the separate telemetry pool with 512 completed streams. The two short local throughput settings are documented and kept apart from Iris ([follow-up](evidence/rtx-followup/README.md)).
- [x] Repeat the fresh-clone check on another machine: Aion CPU job `16836271` (Python 3.13.1) passed all 43 tests, 1,885 file checks, plot-data regeneration and the 18-run same-node recheck. See [closeout verification](evidence/closeout-20261216.md).

## Research follow-ups

- Isolate the Iris scaling and plateau costs with device traces. The request-phase analysis measures the latency effects.
- Tune TP=1/2 and benchmark replicas against a matched TP run on Iris. Bounded follow-up requests timed out before GPU allocation. The V100 peak covers TP=4; the local one-GPU check does not fill the missing V100 cells.

## Corrected-version handoff

- [x] README replaced with the final overview, commands, results and limitations.
- [x] Visually inspect the exported report and slide PDFs. Inspected page by page on 2026-12-16, after the corrections.
- [x] Check the deliverables against the supplied brief: the report was due before 16 December; the five-section presentation is scheduled for 16 December. Changes are listed in [CHANGES.md](CHANGES.md).
- [ ] Send the corrected package on 17 December. The delivery ZIP is ready; the corrected submission and its receipt are unrecorded.
