# Evidence

Reviewed measurement data and analysis for every result in the report. A run is included here only after the acceptance checks below. Pilots, smoke tests and unreviewed attempts are not packaged as results.

## Layout

| Directory | Contents | Cells | Node |
|---|---|---:|---|
| `final-benchmark/matched-cohort/` | **Headline result.** TP=1/2/4 strong (C=64, N=2,048) and weak (C=4P, N=256P), three repeats | 18 | iris-184 |
| `final-benchmark/peak-search/` | TP=4 scheduler search, one run per setting (`max_num_seqs` = C = 64/128/256, batched tokens 4,096/8,192) | 4 | iris-184 |
| `final-benchmark/peak-probe/` | Follow-up probe (384 sequences) and the records of the failed and cancelled jobs | 1 accepted | iris-184 |
| `final-benchmark/peak-confirm/` | Three repeats each of the three best settings | 9 | iris-184 |
| `phase1-concurrency-tp1-tp2/` | TP=1/2 concurrency sweep, C=1–64, N=1,024 | 36 | iris-183 |
| `tp4-n1024-cross-node/` | TP=4, C=32/64, N=1,024 | 6 | iris-184 |
| `cross-node-tp1-tp2-tp4-n1024/` | Analysis only: pairs the two rows above. **Cross-node cross-check, not the headline** | – | – |
| `baseline-replacement-tp1-tp2/` | Earlier placement-instrumented TP=1/2 baseline, C=1–16, N=256/512 | 27 | iris-183 |
| `rtx-followup/` | Separate one-GPU check: two throughput settings, paired KV diagnosis and telemetry-fix verification | 4 completed | RTX 5070 Ti / WSL2 |

`final-benchmark/results-tables.md` holds the tables generated from these analyses. `final-benchmark/client-itl/` holds client-side inter-token latency per run (JSON) and per cohort (`client-itl-tables.md`), computed from the raw request records by `tools/client_itl.py`; the numbers for the Phase 1 sweep agree with the team's review of the original campaign. `final-benchmark/release-main.sha256` and `release-extra.sha256` list the files of the two staged releases used on Iris; every listed file is byte-identical to commit `c9c7eed` of this repository. The extra release adds only two peak-search configurations.

Per cohort: `*-runs.tar.xz` (run directories), `*-manifests.tar.xz` (prompt manifests and warmups; the final cohort's are shared by the peak cohorts), `analysis/` (`audit.json`, `accepted.csv`, pair files and figures), `*-jobs.jsonl` (submission journals, including failed submissions), `evidence-check-*.json` (independent re-derivation) and `*.files.tsv` (original and packaged SHA-256, size and path of every file).

## Redaction

Only the cluster account name (replaced by `USER`) and local home-directory paths (replaced by `<local-path>`) were changed, in text files. The unmodified originals are held outside the repository; their SHA-256 values are in the first column of each `*.files.tsv`.

## Verify

```bash
python3 evidence/verify-package.py                 # every archive member matches its packaged SHA-256 and size
mkdir /tmp/m /tmp/r
tar -xJf evidence/final-benchmark/matched-cohort/matched-cohort-manifests.tar.xz -C /tmp/m
tar -xJf evidence/final-benchmark/matched-cohort/matched-cohort-runs.tar.xz -C /tmp/r
python3 tools/verify_evidence.py /tmp/r --manifests /tmp/m \
  --release-hashes evidence/final-benchmark/release-main.sha256
```

`tools/verify_evidence.py` does not use `status.json` figures. It recomputes elapsed time, tokens/s, TTFT, the concurrency bound, ITL counts, preemption, GPU scope, rank placement and teardown from raw request records, Prometheus snapshots and logs, and checks that each run's `config.toml` belongs to the frozen release. All 32 final-benchmark runs pass from the packaged copy.

## Acceptance checks per run

Job **and** step accounting `0:0`; checksummed transfer; request identities equal the manifest prefix; every request completed with 512 prompt and 128 output tokens; timing window and throughput recomputed; closed-loop concurrency never above C; ITL histogram count equals `N × 127`; at least two fully in-window KV snapshots; one sampled GPU UUID per TP rank; one task cgroup; rank/PID/PCI/UUID placement for TP>1; no preemption or swapping in the server log; bounded graceful shutdown (`teardown.txt`: `forced=no`, `remaining=no`) with no surviving GPU worker; node and warmup identity; frozen-release configuration.

## Exclusions and failures

- Job 6537676 (`peak-s256-b16384`, repeat 1) failed in 2 s: the launcher's port probe reported `Address already in use` before any server started. No measurement exists (`peak-probe/*failed-port-probe.log`). The setting was repeated three times as jobs 6537966–6537968 (accepted). The cause of the port clash was not established.
- Jobs 6537682–6537687 were queued behind job 6537676 and cancelled by Slurm without running (journals in `peak-probe/`).
- The first submission attempt of the matched cohort was rejected by Slurm (`Job dependency problem`); nothing was queued. The accepted submission is `final-cohort-jobs-2.jsonl`.
- The original archived campaign (`../campaign-results/`) did not record the TP=2 rank-to-UUID mapping. The team's review (`../campaign-results/review/REVIEW.md`) accepted its 27 cells under a documented criterion; this evidence tree instead uses the placement-instrumented replacement, `baseline-replacement-tp1-tp2/`, which records the mapping directly. The original cells are not mixed into any analysis here.
