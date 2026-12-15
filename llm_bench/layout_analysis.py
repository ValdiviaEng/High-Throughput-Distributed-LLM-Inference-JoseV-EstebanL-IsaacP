"""Pair already-reviewed TP2 and two-replica experiments without mixing schemas."""

import math


def compare_layout(control, replicas):
    """Compare two independently reviewed, normalized records for one repeat."""
    for row, layout in ((control, "tp2"), (replicas, "two-tp1-replicas")):
        if (row.get("layout") != layout or row.get("scope") != "final"
                or row.get("reviewed") is not True or row.get("gpu_count") != 2
                or row.get("warmup_per_replica") != 16
                or not row.get("engine_itl_validated")
                or row.get("completed") != row.get("count")
                or type(row.get("count")) is not int or row["count"] < 1
                or not isinstance(row.get("duration_s"), (int, float))
                or not math.isfinite(row["duration_s"]) or row["duration_s"] <= 0):
            raise ValueError(f"{layout} is not a fully reviewed comparable run")
    keys = ("repeat", "concurrency", "count", "selected_workload_hash", "config_hash",
            "model", "revision", "input_tokens", "output_tokens", "hardware_fingerprint",
            "allocated_cpus", "gpu_count")
    if any(control.get(k) is None or control.get(k) != replicas.get(k) for k in keys):
        raise ValueError("layout controls do not match")
    if (replicas.get("replica_request_counts") != [replicas["count"] // 2, replicas["count"] // 2]
            or replicas.get("replica_completed_counts") != replicas.get("replica_request_counts")
            or replicas["count"] % 2):
        raise ValueError("replica load or completions are not balanced")
    result = {"repeat": control["repeat"], "concurrency": control["concurrency"],
              "count": control["count"], "control_duration_s": control["duration_s"],
              "replica_duration_s": replicas["duration_s"],
              "elapsed_speedup": control["duration_s"] / replicas["duration_s"]}
    for name, row in (("control", control), ("replicas", replicas)):
        tokens = row.get("output_tokens_generated")
        if type(tokens) is not int or tokens != row["count"] * row["output_tokens"]:
            raise ValueError(f"{name} generated-token total mismatch")
        result[f"{name}_tokens_s"] = tokens / row["duration_s"]
        result[f"{name}_tokens_s_per_gpu"] = tokens / row["duration_s"] / row["gpu_count"]
        result[f"{name}_ttft_p95_ms"] = row.get("ttft_p95_ms")
        result[f"{name}_itl_p95_upper_ms"] = row.get("itl_p95_upper_ms")
    return result
