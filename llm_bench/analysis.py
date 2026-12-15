"""Analysis functions explicitly separate stream events and token intervals."""

import math
import statistics
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .workload import digest


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def request_metrics(row):
    events = row["events"]
    if not events:
        return {"ttft_ms": None, "tpot_ms": None, "client_itl_ms": None}
    first, last = events[0]["at_ns"], events[-1]["at_ns"]
    count = sum(len(event["ids"]) for event in events)
    timestamps = [event["at_ns"] for event in events]
    granular = all(len(event["ids"]) == 1 for event in events) and len(set(timestamps)) == len(timestamps)
    return {
        "ttft_ms": (first - row["send_ns"]) / 1e6,
        "tpot_ms": (last - first) / (count - 1) / 1e6 if count > 1 else None,
        # Only a diagnostic: TCP delivery may coalesce between reads.
        "client_itl_ms": [(b - a) / 1e6 for a, b in zip(timestamps, timestamps[1:])] if granular else None,
    }


def summarize(results, start_ns, end_ns):
    if end_ns <= start_ns:
        raise ValueError("invalid run interval")
    valid = [row for row in results if row["status"] == "ok"]
    metrics = [request_metrics(row) for row in valid]
    duration = (end_ns - start_ns) / 1e9
    return {
        "attempted": len(results),
        "completed": len(valid),
        "duration_s": duration,
        "output_tokens_generated": sum(row["actual_output_tokens"] for row in valid),
        "output_tokens_s": sum(row["actual_output_tokens"] for row in valid) / duration,
        "requests_s": len(valid) / duration,
        "ttft_p50_ms": quantile([x["ttft_ms"] for x in metrics if x["ttft_ms"] is not None], 0.5),
        "ttft_p95_ms": quantile([x["ttft_ms"] for x in metrics if x["ttft_ms"] is not None], 0.95),
        "tpot_p50_ms": quantile([x["tpot_ms"] for x in metrics if x["tpot_ms"] is not None], 0.5),
    }


def steady_state(results, concurrency, min_window_s=5.0):
    """Output tokens/s while the closed loop is full (ramp-up and drain excluded).

    The window opens when every one of the first `concurrency` requests has
    produced a token and closes when the last request is sent, after which the
    number of active streams only falls. Tokens are attributed by chunk arrival
    time, so the rate is approximate to one stream chunk. Returns an empty
    result when the run is too short for a window.
    """
    ok = sorted((r for r in results if r["status"] == "ok" and r["events"]), key=lambda r: r["send_ns"])
    empty = {"steady_window_s": None, "steady_output_tokens_s": None, "steady_fraction": None}
    if len(ok) <= concurrency or concurrency < 1:
        return empty
    opened = max(r["events"][0]["at_ns"] for r in ok[:concurrency])
    closed = ok[-1]["send_ns"]
    window = (closed - opened) / 1e9
    if window < min_window_s:
        return empty
    tokens = sum(len(e["ids"]) for r in ok for e in r["events"] if opened < e["at_ns"] <= closed)
    total = (max(r["terminal_ns"] for r in ok) - min(r["send_ns"] for r in ok)) / 1e9
    return {"steady_window_s": window, "steady_output_tokens_s": tokens / window,
            "steady_fraction": window / total}


def speedup(baseline_seconds, parallel_seconds, gpus):
    if baseline_seconds <= 0 or parallel_seconds <= 0 or gpus < 1:
        raise ValueError("invalid scaling input")
    factor = baseline_seconds / parallel_seconds
    return factor, factor / gpus


def median_or_none(values):
    return statistics.median(values) if values else None


def gauge_coverage(samples, start_ns, end_ns, interval_s):
    """Bounded sample-and-hold; do not interpolate across missing scrapes."""
    if end_ns <= start_ns or interval_s <= 0:
        raise ValueError("invalid sample interval")
    points = []
    for sample in samples:
        if sample.get("kind") != "engine" or "error" in sample:
            continue
        matching = [v for k, v in sample.get("metrics", {}).items()
                    if k.split("{", 1)[0] in ("vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc")]
        if len(matching) != 1 or not 0 <= matching[0] <= 1:
            continue
        points.append((sample["monotonic_ns"], matching[0]))
    points.sort()
    covered, area = 0, 0.0
    cap_ns = int(3 * interval_s * 1e9)
    for i, (stamp, value) in enumerate(points):
        next_time = points[i + 1][0] if i + 1 < len(points) else end_ns
        left, right = max(stamp, start_ns), min(next_time, end_ns, stamp + cap_ns)
        if right > left:
            covered += right - left
            area += value * (right - left)
    active = [value for stamp, value in points if start_ns <= stamp <= end_ns]
    return {"samples": len(active), "coverage": covered / (end_ns - start_ns),
            "mean_percent": 100 * area / covered if covered else None,
             "sampled_peak_percent": 100 * max(active) if active else None}


def engine_log_cache(log, start_utc_ns, end_utc_ns, skew_ns):
    """Use UTC log snapshots, quantized to 1 s; omit boundary-ambiguous lines."""
    if skew_ns > 100_000_000 or end_utc_ns <= start_utc_ns:
        raise ValueError("wall/monotonic clocks disagree")
    start = datetime.fromtimestamp(start_utc_ns / 1e9, tz=timezone.utc)
    year = start.year
    pattern = re.compile(
        r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[metrics\.py:\d+\].*?"
        r"Running: (\d+) reqs,.*?GPU KV cache usage: ([\d.]+)%"
    )
    snapshots = []
    for line in log.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        stamp = datetime.strptime(f"{year}-{match.group(1)}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        ns = int(stamp.timestamp() * 1e9)
        # A logged second represents [ns, ns+1s), not an exact instant.
        if ns >= start_utc_ns and ns + 1_000_000_000 <= end_utc_ns:
            snapshots.append({"utc": stamp.isoformat(), "running": int(match.group(2)),
                              "cache_percent": float(match.group(3))})
    values = [x["cache_percent"] for x in snapshots]
    return {"source": "vLLM V0 engine log; 5 s nominal interval, rounded to 0.1%",
            "samples": len(values), "snapshots": snapshots,
            "mean_percent": statistics.mean(values) if values else None,
            "sampled_peak_percent": max(values) if values else None}


def compatible_strong(base, other):
    keys = ("scope", "repeat", "concurrency", "count", "selected_workload_hash",
            "config_hash", "model", "revision", "input_tokens", "output_tokens", "hardware_fingerprint")
    return (base["tp"] == 1 and other["tp"] >= 1
            and all(base.get(k) is not None and base.get(k) == other.get(k) for k in keys))


def compatible_weak(base, other):
    keys = ("scope", "repeat", "prefix_workload_hash", "config_hash", "model",
            "revision", "input_tokens", "output_tokens", "hardware_fingerprint")
    p = other.get("tp", 0)
    return (base.get("tp") == 1 and p > 1
            and base["count"] == base.get("weak_baseline_count", base["count"])
            and base["concurrency"] == base.get("weak_baseline_concurrency", base["concurrency"])
            and other.get("count") == base.get("count", 0) * p
            and other.get("concurrency") == base.get("concurrency", 0) * p
            and all(base.get(k) is not None and base.get(k) == other.get(k) for k in keys))


def cpu_samples(samples, start_ns, end_ns):
    """CPU% over sampled cgroup interval; memory in MiB, scoped to this cgroup."""
    data = [x for x in samples if start_ns <= x["monotonic_ns"] <= end_ns]
    points = []
    memory = []
    for row in data:
        values = row.get("values", {})
        try:
            if "cpuacct_usage" in values:
                used_ns = int(values["cpuacct_usage"])
            else:
                stat = dict(line.split() for line in values["cpu_stat"].splitlines())
                used_ns = int(stat["usage_usec"]) * 1000
            points.append((row["monotonic_ns"], used_ns, row["allocated_cpus"]))
        except (KeyError, TypeError, ValueError):
            pass
        try:
            memory.append(int(values.get("memory_current", values.get("memory_usage"))) / 2**20)
        except (TypeError, ValueError):
            pass
    percent = None
    points.sort()
    if len(points) >= 2:
        a, b = points[0], points[-1]
        if b[0] > a[0] and b[1] >= a[1] and a[2] == b[2] and a[2] > 0:
            percent = 100 * (b[1] - a[1]) / (b[0] - a[0]) / a[2]
    return {"cpu_percent_of_allocated": percent, "cpu_samples": len(points),
            "memory_mean_mib": statistics.mean(memory) if memory else None,
            "memory_sampled_peak_mib": max(memory) if memory else None}


def gpu_samples(samples, start_ns, end_ns):
    devices = {}
    for sample in samples:
        if not start_ns <= sample["monotonic_ns"] <= end_ns:
            continue
        for line in sample.get("rows", []):
            try:
                uuid, used, total, util = [x.strip() for x in line.split(",")]
                devices.setdefault(uuid, []).append((float(used), float(total), float(util)))
            except (TypeError, ValueError):
                continue
    return {uuid: {"samples": len(rows),
                   "memory_mean_mib": statistics.mean(x[0] for x in rows),
                   "memory_sampled_peak_mib": max(x[0] for x in rows),
                   "memory_total_mib": rows[0][1],
                   "utilization_mean_percent": statistics.mean(x[2] for x in rows)}
            for uuid, rows in devices.items()}


def histogram_upper_ms(buckets, q):
    """Return a conservative upper bucket bound, not a fabricated exact percentile."""
    if not buckets or buckets[-1][1] <= 0:
        return None
    target = q * buckets[-1][1]
    for label, count in buckets:
        bound = float(label)
        if count >= target:
            return bound * 1000 if math.isfinite(bound) else None
    return None


def make_plots(accepted, strong, weak, output):
    if not accepted:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def line_plot(filename, series, ylabel, xlabel="Concurrent requests", ideal=None):
        fig, ax = plt.subplots(figsize=(7, 4))
        plotted = False
        for label, values in series.items():
            groups = {}
            for x, y in values:
                if y is not None and math.isfinite(y):
                    groups.setdefault(x, []).append(y)
            if not groups:
                continue
            xs = sorted(groups)
            ys = [statistics.median(groups[x]) for x in xs]
            lower = [ys[i] - min(groups[x]) for i, x in enumerate(xs)]
            upper = [max(groups[x]) - ys[i] for i, x in enumerate(xs)]
            ax.errorbar(xs, ys, yerr=[lower, upper], marker="o", capsize=3, label=label)
            plotted = True
        if plotted:
            if ideal:
                ideal_x = sorted({x for values in series.values() for x, y in values if y is not None})
                ax.plot(ideal_x, [ideal(x) for x in ideal_x], "--", color="gray", label="Ideal")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(output / filename)
        plt.close(fig)

    # Do not pool strong and weak cells at the same concurrency: their
    # request counts and draining periods differ.
    accepted = [r for r in accepted if r["count"] == r["baseline_count"]]
    tps = sorted({r["tp"] for r in accepted})
    for filename, key, label in [
        ("throughput.svg", "output_tokens_s", "Output tokens/s"),
        ("steady-throughput.svg", "steady_output_tokens_s", "Steady-state output tokens/s"),
        ("request-throughput.svg", "requests_s", "Completed requests/s"),
        ("elapsed.svg", "duration_s", "Timed run elapsed (s)"),
        ("ttft-p50.svg", "ttft_p50_ms", "Request TTFT p50 (ms)"),
        ("ttft-p95.svg", "ttft_p95_ms", "Request TTFT p95 (ms)"),
        ("itl-p50-upper.svg", "itl_p50_upper_ms", "Engine ITL p50 bucket upper bound (ms)"),
        ("itl-p95-upper.svg", "itl_p95_upper_ms", "Engine ITL p95 bucket upper bound (ms)"),
    ]:
        line_plot(filename, {f"TP={p}": [(r["concurrency"], r.get(key)) for r in accepted
                                        if r["tp"] == p] for p in tps}, label)
    line_plot("kv-cache.svg", {f"TP={p}": [(r["concurrency"], r["kv"]["mean_percent"])
                                            for r in accepted if r["tp"] == p] for p in tps},
              "Mean logged KV occupancy (%)")
    line_plot("cpu.svg", {f"TP={p}": [(r["concurrency"], r["cpu"]["cpu_percent_of_allocated"])
                                      for r in accepted if r["tp"] == p] for p in tps},
              "CPU utilization (% of allocated CPUs)")
    line_plot("cpu-memory.svg", {f"TP={p}": [(r["concurrency"], r["cpu"]["memory_sampled_peak_mib"])
                                             for r in accepted if r["tp"] == p] for p in tps},
              "Cgroup memory sampled peak (MiB)")
    line_plot("gpu-memory.svg", {f"TP={p}": [
        (r["concurrency"], statistics.mean(v["memory_mean_mib"] for v in r["gpu"].values()))
        for r in accepted if r["tp"] == p and r["gpu"]] for p in tps}, "GPU memory mean per device (MiB)")
    line_plot("gpu-utilization.svg", {f"TP={p}": [
        (r["concurrency"], statistics.mean(v["utilization_mean_percent"] for v in r["gpu"].values()))
        for r in accepted if r["tp"] == p and r["gpu"]] for p in tps}, "GPU utilization mean per device (%)")
    loads = sorted({p["concurrency"] for p in strong})
    line_plot("strong-speedup.svg", {f"C={c}": [(1, 1)] + [(p["tp"], p["speedup"]) for p in strong
                                                           if p["concurrency"] == c] for c in loads},
              "Strong speedup vs TP=1", "GPUs (TP ranks)", ideal=lambda p: p)
    line_plot("strong-efficiency.svg", {f"C={c}": [(1, 100)] + [(p["tp"], 100 * p["efficiency"]) for p in strong
                                                               if p["concurrency"] == c] for c in loads},
              "Strong efficiency (%)", "GPUs (TP ranks)", ideal=lambda _p: 100)
    line_plot("weak-efficiency.svg", {"weak serving": ([(1, 100)] if weak else [])
                                     + [(p["tp"], 100 * p["efficiency"]) for p in weak]},
              "Weak serving efficiency (%)", "GPUs (TP ranks)", ideal=lambda _p: 100)
    line_plot("weak-elapsed.svg", {"weak serving": [(1, p["base_seconds"]) for p in weak]
                                  + [(p["tp"], p["other_seconds"]) for p in weak]},
              "Weak serving elapsed (s)", "GPUs (TP ranks)")
    line_plot("weak-throughput.svg", {"weak serving": [(1, p["base_tokens_s"]) for p in weak]
                                     + [(p["tp"], p["other_tokens_s"]) for p in weak]},
              "Weak serving output tokens/s", "GPUs (TP ranks)")


def analyse_tree(results, output, campaign=None, *, same_node=False):
    target = Path(output)
    target.mkdir(parents=True, exist_ok=False)
    records = []
    root = Path(results) / campaign if campaign else Path(results)
    for path in sorted(root.rglob("status.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            row["path"] = str(path.parent)
            samples = [json.loads(line) for line in (path.parent / "telemetry.jsonl").read_text().splitlines()]
            row["kv_gauge_diagnostic"] = gauge_coverage(
                samples, row["start_ns"], row["end_ns"], row.get("telemetry_interval_seconds", 0.5))
            row["kv"] = engine_log_cache((path.parent.parent / "server.log").read_text(),
                                         row["start_utc_ns"], row["end_utc_ns"], row["wall_clock_skew_ns"])
            cpu = [json.loads(line) for line in (path.parent / "cpu-memory.jsonl").read_text().splitlines()]
            gpu = [json.loads(line) for line in (path.parent / "gpu.jsonl").read_text().splitlines()]
            row["cpu"] = cpu_samples(cpu, row["start_ns"], row["end_ns"])
            row["gpu"] = gpu_samples(gpu, row["start_ns"], row["end_ns"])
            row["itl_p50_upper_ms"] = histogram_upper_ms(row.get("engine_itl_bucket_counts", []), 0.50)
            row["itl_p95_upper_ms"] = histogram_upper_ms(row.get("engine_itl_bucket_counts", []), 0.95)
            reasons = []
            if row["status"] != "raw_complete" or row["scope"] != "final":
                reasons.append("not a raw-complete final run")
            requests = [json.loads(line) for line in (path.parent / "requests.jsonl").read_text().splitlines()]
            ids = [r["request_id"] for r in requests]
            if (len(requests) != row["count"] or len(set(ids)) != row["count"]
                    or any(r["status"] != "ok"
                           or r.get("actual_output_tokens") != row["output_tokens"]
                           or r.get("usage", {}).get("prompt_tokens") != row["input_tokens"]
                           or sum(len(e["ids"]) for e in r["events"]) != row["output_tokens"]
                           or not row["start_ns"] <= r["send_ns"] <= r["terminal_ns"] <= row["end_ns"]
                           for r in requests)
                    or digest([r["prompt_hash"] for r in sorted(requests, key=lambda x: x["request_id"])])
                       != row["selected_workload_hash"]):
                reasons.append("request counts, hashes, tokens or timed boundaries invalid")
            if not row.get("engine_itl_validated"):
                reasons.append("engine ITL count not validated")
            if row["itl_p95_upper_ms"] is None:
                reasons.append("ITL percentile has no finite bucket upper bound")
            if row["kv"]["samples"] < 2:
                reasons.append("fewer than two unambiguous in-window engine KV snapshots")
            if not row.get("kv_capacity", {}).get("capacity_tokens"):
                reasons.append("missing GPU KV-cache capacity")
            if row["cpu"]["cpu_percent_of_allocated"] is None or row["cpu"]["memory_sampled_peak_mib"] is None:
                reasons.append("insufficient CPU or memory samples")
            if len(row["gpu"]) != row.get("tp") or any(d["samples"] < 2 for d in row["gpu"].values()):
                reasons.append("GPU sample count or device count mismatch")
            duration = (row["end_ns"] - row["start_ns"]) / 1e9
            if (duration <= 0 or not math.isclose(duration, row["duration_s"], rel_tol=1e-12)
                    or not math.isclose(row["count"] * row["output_tokens"] / duration,
                                        row["output_tokens_s"], rel_tol=1e-12)):
                reasons.append("elapsed or throughput summary differs from run evidence")
            try:
                approval = json.loads((path.parent / "accepted.json").read_text())
                if (approval["manifest_hash"] != row["manifest_hash"]
                        or approval["config_hash"] != row["config_hash"]
                        or not approval["reviewer"] or not approval["hardware_fingerprint"]
                        or not all(approval.get(k) is True for k in (
                            "rank_placement_verified", "kv_capacity_verified",
                            "itl_semantics_verified", "gpu_scope_verified", "cpu_scope_verified"))):
                    raise ValueError("review fields do not match or are incomplete")
                row["hardware_fingerprint"] = approval["hardware_fingerprint"]
            except (OSError, KeyError, ValueError, json.JSONDecodeError):
                reasons.append("missing/incomplete human review of hardware, scope and metric semantics")
            row["reasons"] = reasons
            records.append(row)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            records.append({"path": str(path.parent), "reasons": [f"invalid evidence: {exc}"]})
    duplicates = {}
    for row in records:
        if not row["reasons"]:
            key = tuple(row[k] for k in ("tp", "concurrency", "count", "repeat", "scope", "config_hash"))
            duplicates.setdefault(key, []).append(row)
    for same in duplicates.values():
        if len(same) > 1:
            for row in same:
                row["reasons"].append("multiple approved attempts for one cell; select one")
    (target / "audit.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    accepted = [r for r in records if not r["reasons"]]
    if same_node and accepted:
        nodes = {r.get("node") for r in accepted}
        if len(nodes) != 1 or not next(iter(nodes)):
            raise ValueError("same-node analysis requires one recorded node; see audit.json")
        for repeat in {r["repeat"] for r in accepted}:
            warmups = {(r.get("warmup_manifest_hash"), r.get("warmup_count"))
                       for r in accepted if r["repeat"] == repeat}
            if len(warmups) != 1 or not all(next(iter(warmups))):
                raise ValueError(f"repeat {repeat} lacks a common recorded warmup; see audit.json")
    for row in accepted:
        row["output_tokens_s_per_gpu"] = row["output_tokens_s"] / row["tp"]
    for row in accepted:
        if row.get("steady_output_tokens_s"):
            row["steady_output_tokens_s_per_gpu"] = row["steady_output_tokens_s"] / row["tp"]
    fields = ["path", "tp", "repeat", "concurrency", "count", "duration_s", "output_tokens_s",
              "output_tokens_s_per_gpu", "steady_window_s", "steady_output_tokens_s",
              "steady_output_tokens_s_per_gpu", "steady_fraction", "node",
              "ttft_p50_ms", "ttft_p95_ms", "itl_p50_upper_ms", "itl_p95_upper_ms", "selected_workload_hash"]
    with (target / "accepted.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(accepted)
    scaling = []
    for base in [r for r in accepted if r.get("tp") == 1]:
        for other in [r for r in accepted if r.get("tp", 0) > 1 and compatible_strong(base, r)]:
            s, e = speedup(base["duration_s"], other["duration_s"], other["tp"])
            scaling.append({"base": base["path"], "other": other["path"], "tp": other["tp"],
                            "concurrency": other["concurrency"], "repeat": other["repeat"],
                            "speedup": s, "efficiency": e})
    (target / "strong-pairs.json").write_text(json.dumps(scaling, indent=2) + "\n")
    weak = []
    for base in [r for r in accepted if r.get("tp") == 1]:
        for other in [r for r in accepted if compatible_weak(base, r)]:
            weak.append({"base": base["path"], "other": other["path"],
                         "tp": other["tp"], "repeat": other["repeat"],
                         "base_seconds": base["duration_s"], "other_seconds": other["duration_s"],
                         "base_tokens_s": base["output_tokens_s"], "other_tokens_s": other["output_tokens_s"],
                         "efficiency": base["duration_s"] / other["duration_s"],
                         "throughput_ratio": other["output_tokens_s"] / base["output_tokens_s"]})
    (target / "weak-pairs.json").write_text(json.dumps(weak, indent=2) + "\n")
    make_plots(accepted, scaling, weak, target)
    return {"attempts": len(records), "accepted": len(accepted), "strong_pairs": len(scaling),
            "weak_pairs": len(weak), "notice": "ITL uses histogram bucket upper bounds; inspect audit.json."}
