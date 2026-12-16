#!/usr/bin/env python3
"""Re-derive the short RTX follow-up and summarize the paired HTTP scrapes."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from export_plot_data import write
from verify_evidence import itl_total, max_overlap, quantile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_bench.analysis import engine_log_cache  # noqa: E402
from llm_bench.workload import read_manifest  # noqa: E402


def gauge_samples(path, start, end):
    rows = []
    for line in path.read_text().splitlines():
        sample = json.loads(line)
        sent, received = sample["request_start_ns"], sample["monotonic_ns"]
        if start <= sent <= received <= end:
            values = [value for name, value in sample.get("metrics", {}).items()
                      if name.startswith("vllm:gpu_cache_usage_perc{")]
            if len(values) == 1:
                rows.append(((received - start) / 1e9, 100 * values[0], (received - sent) / 1e9))
    if not rows:
        raise ValueError(f"{path}: no complete in-window HTTP KV readings")
    return rows


def gauge_summary(samples):
    return {
        "samples": len(samples),
        "nonzero": sum(value > 0 for _, value, _ in samples),
        "median_scrape_s": statistics.median(seconds for _, _, seconds in samples),
        "peak_percent": max(value for _, value, _ in samples),
    }


def check(run, manifest, plot_data):
    cell = run / "cell"
    status = json.loads((cell / "status.json").read_text())
    rows = [json.loads(line) for line in (cell / "requests.jsonl").read_text().splitlines()]
    count = status["count"]
    start, end = status["start_ns"], status["end_ns"]
    lengths = manifest["input_tokens"], manifest["output_tokens"]
    expected = manifest["rows"][:count]
    if (status["status"] != "raw_complete" or len(rows) != count
            or status["manifest_hash"] != manifest["manifest_hash"]
            or [(r["request_id"], r["prompt_hash"]) for r in rows]
            != [(r["request_id"], r["prompt_hash"]) for r in expected]):
        raise ValueError(f"{run}: request completion or manifest mismatch")
    itls = []
    for row in rows:
        events = row["events"]
        times = [event["at_ns"] for event in events]
        if (row["status"] != "ok" or (row["usage"]["prompt_tokens"], row["usage"]["completion_tokens"]) != lengths
                or len(times) != lengths[1] or any(len(event["ids"]) != 1 for event in events)
                or not start <= row["send_ns"] <= times[0] <= times[-1] <= row["terminal_ns"] <= end
                or times != sorted(times)):
            raise ValueError(f"{run}: invalid token timing or request status")
        itls.extend((b - a) / 1e6 for a, b in zip(times, times[1:]))
    peak = max_overlap(rows)
    if peak != status["concurrency"]:
        raise ValueError(f"{run}: observed concurrency {peak} differs from the planned load")
    if itl_total(cell / "metrics-after.prom") - itl_total(cell / "metrics-before.prom") != len(itls):
        raise ValueError(f"{run}: engine ITL histogram count disagrees with client records")
    throughput = count * lengths[1] / ((end - start) / 1e9)
    ttft = quantile([(row["events"][0]["at_ns"] - row["send_ns"]) / 1e6 for row in rows], .95)
    if not (math.isclose(throughput, status["output_tokens_s"]) and math.isclose(ttft, status["ttft_p95_ms"])):
        raise ValueError(f"{run}: throughput or TTFT does not match the client summary")
    log = (run / "server.log").read_text()
    if "Application shutdown complete" not in log or "CUDA out of memory" in log:
        raise ValueError(f"{run}: missing clean application shutdown or CUDA ran out of memory")
    try:
        cache = engine_log_cache(log, status["start_utc_ns"], status["end_utc_ns"], status["wall_clock_skew_ns"])
    except ValueError:
        cache = None
    shared = gauge_samples(cell / "telemetry.jsonl", start, end)
    result = {
        "run": run.name, "concurrency": peak, "requests": count, "tokens_s": throughput,
        "ttft_p95_ms": ttft, "itl_p50_ms": statistics.median(itls),
        "kv_pool_tokens": status["kv_capacity"]["capacity_tokens"],
        "wall_clock_skew_ms": status["wall_clock_skew_ns"] / 1e6,
        "engine_log_samples": cache["samples"] if cache else None,
        "client_http": gauge_summary(shared),
    }
    separate = run / "independent-telemetry.jsonl"
    if separate.exists():
        independent = gauge_samples(separate, start, end)
        result["independent_http"] = gauge_summary(independent)
        if plot_data:
            for name, values in (("shared", shared), ("independent", independent)):
                write(f"kv-scrape-{name}.csv", ["time", "kv"], [v[:2] for v in values])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--plot-data", action="store_true")
    parser.add_argument("--json", type=Path, help="write the verified summary to this file")
    args = parser.parse_args()
    manifest = read_manifest(args.manifest)
    dirs = sorted(p.parent.parent for p in args.runs.glob("*/cell/status.json"))
    if not dirs:
        parser.error("no completed run artifacts")
    summary = json.dumps([check(p, manifest, args.plot_data) for p in dirs], indent=2) + "\n"
    if args.json:
        args.json.write_text(summary)
    else:
        print(summary, end="")


if __name__ == "__main__":
    main()
