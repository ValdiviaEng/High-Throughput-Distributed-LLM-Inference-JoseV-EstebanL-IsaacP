#!/usr/bin/env python3
"""Client-side inter-token latency from raw request records of reviewed runs.

For each run: gaps between consecutive streamed events of the same request, pooled over all requests.
Valid as per-token ITL only when every event carries exactly one token; runs where that fails are flagged.
Also reports the share of gaps under 0.2 ms (events delivered back to back in one network read), which
indicates client-side coalescing. Usage: client-itl.py RUNS_DIR [--json OUT]
"""

import argparse
import json
import statistics
from pathlib import Path


def pct(sorted_values, q):
    pos = (len(sorted_values) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--json", type=Path, help="write per-run results here (must not exist)")
    args = parser.parse_args()
    results = []
    for status in sorted(args.runs.glob("job-*/cell/status.json")):
        run = status.parent.parent
        st = json.loads(status.read_text())
        gaps, multi, events = [], 0, 0
        with (status.parent / "requests.jsonl").open() as handle:
            for line in handle:
                evs = json.loads(line)["events"]
                events += len(evs)
                multi += sum(1 for e in evs if len(e["ids"]) != 1)
                gaps.extend((b["at_ns"] - a["at_ns"]) / 1e6 for a, b in zip(evs, evs[1:]))
        gaps.sort()
        config = (run / "config.toml").read_text()
        seqs = next(int(l.split("=")[1]) for l in config.splitlines() if l.startswith("max_num_seqs"))
        batched = next(int(l.split("=")[1]) for l in config.splitlines() if l.startswith("max_num_batched_tokens"))
        results.append({"run": run.name, "tp": st["tp"], "concurrency": st["concurrency"], "count": st["count"],
                        "repeat": st["repeat"], "max_num_seqs": seqs, "max_num_batched_tokens": batched,
                        "gaps": len(gaps), "events": events,
                        "multi_token_events": multi, "p50_ms": pct(gaps, .5), "p95_ms": pct(gaps, .95),
                        "p99_ms": pct(gaps, .99), "mean_ms": statistics.fmean(gaps),
                        "under_0.2ms": sum(1 for g in gaps if g < 0.2) / len(gaps)})
    groups = {}
    for r in results:
        groups.setdefault((r["tp"], r["concurrency"], r["count"], r["max_num_seqs"], r["max_num_batched_tokens"]),
                          []).append(r)
    print("| TP | C | N | max_num_seqs | Batched tokens | Runs | ITL p50 (ms) | ITL p95 (ms) | ITL p99 (ms) | Mean (ms) "
          "| Gaps < 0.2 ms (%) | Multi-token events |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(groups):
        g = groups[key]
        f = lambda k, d=2: f"{statistics.median(r[k] for r in g):.{d}f} ({min(r[k] for r in g):.{d}f}–{max(r[k] for r in g):.{d}f})"
        print(f"| {key[0]} | {key[1]} | {key[2]:,} | {key[3]} | {key[4]:,} | {len(g)} | {f('p50_ms')} | {f('p95_ms')} | {f('p99_ms')} | "
              f"{f('mean_ms')} | {100 * statistics.median(r['under_0.2ms'] for r in g):.1f} | {sum(r['multi_token_events'] for r in g)} |")
    if args.json:
        with args.json.open("x", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
