# Changes since the submitted version

**Submitted version:** commit `25c42d8` (report and slides of 15 December 2026).
**This version:** 16 December 2026.

The original Iris benchmark results are unchanged. The follow-up adds a request-phase breakdown of those results and four short measurements on a separate RTX 5070 Ti. See [the verified follow-up](evidence/rtx-followup/README.md).

## Throughput and telemetry follow-up

- **Iris TP=4:** at a fixed 8,192-token limit, raising concurrency from 256 to 384 added 0.9% throughput. Mean queue time rose from 0.74 to 1.15 s and mean decode time from 5.24 to 7.38 s (medians of three run means). A new stacked chart shows where the extra request time appears.
- **Local RTX TP=1:** raising concurrency from 64 to 80 and the batched-token limit from 4,096 to 8,192 gave 2,703 → 2,735 output tokens/s and 989 → 1,251 ms TTFT p95. These are two short local runs, separate from the V100 results.
- **KV telemetry:** in one paired run the old shared pool produced 16 zero readings; a separate connection saw nonzero KV use in 90 of 97 scrapes. The client now gives metrics their own pool, verified in a separate 512-request run and an HTTP regression check. The new presentation graph shows both samplers on the same timeline.
- **Open Iris measurements:** no new allocation was available for tuned TP=1/2, a matched replica comparison or a GPU trace. The replica numbers remain estimates.

## Report (`report/report.pdf`, 5 pages, same structure)

### Corrections

| Where | Submitted text | Corrected text | Basis |
|---|---|---|---|
| §5, Replicas | "TP lowers the latency of a lightly loaded service" | TP shortens the time between tokens at light load, but the first token comes later: at four requests per GPU, one TP = 4 server has a median ITL of 6.0 ms and a TTFT p95 of 150 ms; four single-GPU replicas would have 6.5 ms and 88 ms (estimate) | matched cohort, client ITL |
| §1, §5 | "48 all-reduces per step, whatever the TP size" | 48 layer all-reduces per step at TP = 2 and 4 (none at TP = 1), plus one all-reduce in the input embedding and one gather of the output logits | vLLM 0.10.2 source (`gpt_neox.py`, `vocab_parallel_embedding.py`, `logits_processor.py`) |
| §4 | GPU memory "13.7–13.9 GiB in every cell" | 13.7–14.2 GiB: the peak-search cells reach 14.2 GiB | `memory_mean_mib` in all analyses |
| §5 | KV pool at the peak "4.6× larger" | 4.3–4.6× larger, depending on the scheduler limits | `kv_capacity` of the peak runs |
| §4, Table 1 | peak search: 12 runs | 14 accepted runs; Figure 5 shows 12, because three repeats replace the single runs of two settings | run journals and analyses |
| §4 | "the three experiments" | "the four experiments", as in Table 1 | — |
| Abstract | "By estimate, four single-GPU replicas would do better at this load." | states that the comparison is an estimate (not measured) and names the load: 64 concurrent requests | — |

### Additions required by the brief

- **Requests per second:** 15.9, 22.0 and 30.9 requests/s at TP = 1, 2 and 4 (C = 64); 40.4 requests/s at the peak.
- **TTFT p50** next to TTFT p95: 759 → 355 ms from TP = 1 to TP = 4.
- **Host (CPU) memory:** the task peaks at 8.0, 15.4 and 29.9 GiB at TP = 1, 2 and 4, about 7.5–8 GiB per TP rank.
- **KV sampling:** in-window engine-log snapshots every 5 s, at least 9 per run.
- **HTTP KV gauge:** clarified that it read zero throughout the matched cohort, while some other cells had nonzero HTTP readings. Reported occupancy still comes from engine logs ([audit](evidence/closeout-20261216.md)).
- **Acceptance counts and failures:** all 32 final cells (52,480 requests) and all 36 sweep cells passed, with no failed request. One further job stopped before its server started, because its network port was in use, and that setting was run again.
- **Replica estimate:** states that the single-GPU numbers come from iris-183, which differs from iris-184 by 0.7% at TP = 1, C = 64.

### Layout and wording

- Author order: José Valdivia Agüero, Esteban Leiva Montenegro, Isaac Palma Medina.
- The report stays at 5 pages. Figures are slightly smaller, and Figure 5 now stands before the paragraph that discusses it.
- To make room, three sentences repeated elsewhere were shortened or moved:
  - the earlier cross-node TP = 4 result (1.96×), which is still in `README.md` and `evidence/`;
  - the two-TP = 2-replica estimate (4,677 tokens/s), which is still on slide 16;
  - the remark that ratios of medians differ by at most 1.5 points, which is now in the speaker notes.

## Slides and speaker notes

- The footer of every slide shows its section title ("1. Project Overview" to "5. Discussion"), as the brief asks for the same five titled sections. The code slide is labelled "Backup".
- The corrections above also appear on slides 4, 10, 14, 15, 16 and 19.
- Slide 13 shows requests per second, and slide 14 shows host memory.
- Author order as in the report.
- Speaker notes:
  - Names and neutral hand-overs replace the placeholders.
  - The timing follows the plan: Overview 2:30, System Design 3:00, Implementation Details 3:00, Performance Evaluation 8:30, Discussion 3:00.
  - Page 20 has prepared answers to thirteen likely questions.
- `slides.pdfpc` and `slides.pptx` are rebuilt from the notes.

## Repository

- `evidence/final-benchmark/peak-probe/peak-probe-slurm-6537676-failed-port-probe.log`: the log of the failed job, cited by `evidence/README.md` but missing from Git, is now tracked. `.gitignore` keeps job logs inside `evidence/`.
- `report/architecture.svg` and `report/figures/{baseline-n256,sweep,final}/` are removed (26 unused figure copies). The same figures remain in `evidence/*/analysis/`.
- `tools/export_plot_data.py` writes Unix line endings and accepts `--help`.
- `tests/test_replica_launcher.py` no longer depends on `pip` being present in the system Python.
- The experimental two-replica launcher now waits for the server process groups to drain within a bound. The mock startup-failure test covers a worker that exits after its server.
- Launcher tests use their mock `module` command even when Slurm exports an Lmod function. The recorded GPU runs still refer to the frozen release.
- The README, `requirements.md`, `evidence/README.md`, `evidence/recheck-20261215.md` and `campaign-results/review/` describe all reviews as team work. The use of AI assistance (Claude) stays disclosed.
- `evidence/recheck-20261215.md` records that the brief sets no total page limit.

## How to check this version

```bash
python -m unittest discover -s tests -q        # 43 tests
python3 evidence/verify-package.py             # 1885 listed files checked, 0 problems
python3 tools/export_plot_data.py && git status --short report/data   # no output: plot data reproduces
tools/build-docs.sh                            # report 5 pages, slides 20 pages
```
