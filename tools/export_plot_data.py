#!/usr/bin/env python3
"""Export the plot and table data of the LaTeX report and slides from reviewed evidence.

Reads only committed, reviewed analyses under evidence/ (audit.json, pair files, client ITL)
and writes small CSV files that pgfplots reads. Every value is a median over repeats, with
the minimum and maximum as error-bar bounds. Standard library only.

    python3 tools/export_plot_data.py            # writes report/data/*.csv
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"
OUT = ROOT / "report" / "data"


def run_name(path):
    return Path(path.rstrip("/")).parent.name if path.rstrip("/").endswith("cell") else Path(path).name


def accepted(analysis):
    rows = json.loads((analysis / "audit.json").read_text())
    if any(r["reasons"] for r in rows):
        raise SystemExit(f"{analysis}: not every run is accepted")
    for r in rows:
        r["run"] = run_name(r["path"])
    return rows


def client_itl(name):
    return {r["run"].split("/")[-1]: r for r in json.loads((EV / "final-benchmark/client-itl" / name).read_text())}


def stats(values):
    values = [v for v in values if v is not None]
    return statistics.median(values), min(values), max(values)


def gpu_mean(row, key):
    return statistics.mean(v[key] for v in row["gpu"].values())


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(header)
        for row in rows:
            out.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in row])


def med_cols(rows, *getters):
    cols = []
    for get in getters:
        m, lo, hi = stats([get(r) for r in rows])
        cols += [m, m - lo, hi - m]          # median, minus, plus (pgfplots explicit error bars)
    return cols


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    # 1. Concurrency sweep, TP=1/2, N=1,024 (iris-183).
    sweep = accepted(EV / "phase1-concurrency-tp1-tp2/analysis")
    itl = client_itl("client-itl-phase1-sweep.json")
    groups = defaultdict(list)
    for r in sweep:
        r["itl_p50"] = itl[r["run"]]["p50_ms"]
        groups[(r["tp"], r["concurrency"])].append(r)
    for tp in (1, 2):
        write(f"sweep-tp{tp}.csv",
              ["c", "tok", "tokm", "tokp", "ttft95", "ttft95m", "ttft95p", "itl50", "itl50m", "itl50p"],
              [[c] + med_cols(rs, lambda r: r["output_tokens_s"], lambda r: r["ttft_p95_ms"],
                              lambda r: r["itl_p50"])
               for (t, c), rs in sorted(groups.items()) if t == tp])

    # 2. Matched cohort on iris-184: strong (C=64) and weak (C=4P) cells.
    cohort = accepted(EV / "final-benchmark/matched-cohort/analysis")
    itl = client_itl("client-itl-matched.json")
    for r in cohort:
        r["itl_p50"] = itl[r["run"]]["p50_ms"]
    strong_pairs = json.loads((EV / "final-benchmark/matched-cohort/analysis/strong-pairs.json").read_text())
    weak_pairs = json.loads((EV / "final-benchmark/matched-cohort/analysis/weak-pairs.json").read_text())
    rows = []
    for tp in (1, 2, 4):
        rs = [r for r in cohort if r["tp"] == tp and r["concurrency"] == 64]
        sp = [p["speedup"] for p in strong_pairs if p["tp"] == tp] or [1.0]
        rows.append([tp] + med_cols(rs, lambda r: r["output_tokens_s"], lambda r: r["ttft_p95_ms"],
                                    lambda r: r["itl_p50"], lambda r: gpu_mean(r, "utilization_mean_percent"),
                                    lambda r: r["cpu"]["cpu_percent_of_allocated"],
                                    lambda r: r["kv"]["mean_percent"])
                    + list(stats(sp)) + [rs[0]["kv_capacity"]["capacity_tokens"]])
    write("strong.csv", ["tp", "tok", "tokm", "tokp", "ttft95", "ttft95m", "ttft95p", "itl50", "itl50m", "itl50p",
                         "gpuutil", "gpuutilm", "gpuutilp", "cpu", "cpum", "cpup", "kv", "kvm", "kvp",
                         "speedup", "speedupmin", "speedupmax", "kvpool"], rows)
    for row in rows:   # one file per TP for the grouped resource bars: metric index, value, plus, minus
        tp, gpu, cpu, kv = row[0], row[10:13], row[13:16], row[16:19]
        write(f"resources-tp{tp}.csv", ["m", "v", "n", "p"],
              [[i, *metric] for i, metric in enumerate((gpu, kv, cpu))])
    rows = []
    for tp in (1, 2, 4):
        rs = [r for r in cohort if r["tp"] == tp and r["concurrency"] == 4 * tp]
        eff = [100 * p["efficiency"] for p in weak_pairs if p["tp"] == tp] or [100.0]
        e, lo, hi = stats(eff)
        rows.append([tp] + med_cols(rs, lambda r: r["output_tokens_s"], lambda r: r["duration_s"])
                    + [e, e - lo, hi - e])
    write("weak.csv", ["tp", "tok", "tokm", "tokp", "elapsed", "elapsedm", "elapsedp", "eff", "effm", "effp"], rows)

    # 3. TP=4 scheduler search: single search runs, plus three-repeat confirmations.
    itl = {}
    for name in ("client-itl-peak-search.json", "client-itl-peak-probe.json", "client-itl-peak-confirm.json"):
        itl.update(client_itl(name))
    stage = {"search": accepted(EV / "final-benchmark/peak-search/analysis"),
             "confirm": accepted(EV / "final-benchmark/peak-confirm/analysis")}
    settings = [("search", 64, 4096), ("search", 128, 4096), ("search", 256, 4096),
                ("confirm", 256, 8192), ("confirm", 256, 16384), ("confirm", 384, 8192)]
    rows = []
    for i, (where, seqs, batched) in enumerate(settings):
        rs = [r for r in stage[where] if itl[r["run"]]["max_num_seqs"] == seqs
              and itl[r["run"]]["max_num_batched_tokens"] == batched]
        if not rs:
            raise SystemExit(f"no runs for {where} {seqs}/{batched}")
        rows.append([i, seqs, batched, len(rs)] + med_cols(rs, lambda r: r["output_tokens_s"],
                                                           lambda r: r["ttft_p95_ms"]))
    write("peak.csv", ["idx", "seqs", "batched", "runs", "tok", "tokm", "tokp", "ttft95", "ttft95m", "ttft95p"], rows)
    print(f"wrote {len(list(OUT.glob('*.csv')))} files to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
