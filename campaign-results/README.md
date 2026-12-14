# Iris campaign evidence

**Preliminary raw data — not validated final results.** The 27 jobs and their recorded Slurm steps completed `0:0` on 2026-12-14, but each run still needs workload, measurement, hardware and placement review. In particular, TP=2 rank-to-GPU UUID mapping was not established by the original review. Do not treat the CSV or archive as accepted scaling conclusions.

| File | Contents |
|---|---|
| `raw-campaign-20261214.tar.gz` | Manifests, original job artifacts and scheduler logs copied from Iris. Contains synthetic token IDs, hostnames, GPU UUIDs and historical filesystem paths. |
| `raw-files.sha256` | SHA-256 for each file inside the archive, relative to the extracted root. |
| `slurm-accounting.txt` | Captured job and step states, exit codes, elapsed times and nodes. |
| `preliminary-cells.csv` | Unreviewed cell-level fields copied from each `status.json`; not accepted analysis. |

The local copy was compared against Iris using `rsync -rnc` before packaging. The checksums protect and identify the packaged file bytes; they do not prove the correctness of any measurement. The frozen serving release and model snapshot are not embedded in this archive.

To inspect on Linux:

```bash
mkdir -p /path/to/new/extracted-campaign
tar -xzf campaign-results/raw-campaign-20261214.tar.gz -C /path/to/new/extracted-campaign
cd /path/to/new/extracted-campaign
sha256sum -c /path/to/repository/campaign-results/raw-files.sha256
```

Use an empty extraction directory. Follow the main [README](../README.md#inspect-and-validate-the-campaign) for manual review and analysis. The archive has no `accepted.json` files; creating one requires a documented review. The previous provisional TP=1 review and downgraded TP=2 review records were local-only and are not included.
