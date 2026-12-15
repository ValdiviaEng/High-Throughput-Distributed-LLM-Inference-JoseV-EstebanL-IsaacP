#!/usr/bin/env python3
"""Independent re-derivation of every headline number in a directory of runs.

Does not trust status.json: elapsed time, token throughput, TTFT percentiles, ITL counts,
the closed-loop concurrency bound, preemption, errors, GPU scope and provenance are all
recomputed from raw request records, Prometheus snapshots and logs.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from llm_bench.analysis import engine_log_cache  # noqa: E402
from llm_bench.placement import verify as verify_placement  # noqa: E402
from llm_bench.workload import read_manifest  # noqa: E402

ITL = "vllm:inter_token_latency_seconds_bucket"


def quantile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def itl_total(path):
    best = None
    for line in path.read_text().splitlines():
        if line.startswith(ITL) and 'le="+Inf"' in line:
            if best is not None:
                raise ValueError("multiple +Inf series")
            best = float(line.rsplit(" ", 1)[1])
    if best is None:
        raise ValueError("no +Inf bucket")
    return best


def max_overlap(rows):
    edges = sorted([(r["send_ns"], 1) for r in rows] + [(r["terminal_ns"], -1) for r in rows],
                   key=lambda e: (e[0], e[1]))
    active = peak = 0
    for _, delta in edges:
        active += delta
        peak = max(peak, active)
    return peak


def close(a, b, rel=1e-6):
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-9)


def check(run, manifests, release_hashes):
    cell = run / "cell"
    st = json.loads((cell / "status.json").read_text())
    errors, info = [], {}
    manifest = read_manifest(manifests / f"manifest-{st['repeat']}.json")
    rows = [json.loads(x) for x in (cell / "requests.jsonl").read_text().splitlines()]
    n, tp = st["count"], st["tp"]
    out_tokens, in_tokens = st["output_tokens"], st["input_tokens"]
    if st["status"] != "raw_complete" or st["scope"] != "final" or st["completed"] != n or len(rows) != n:
        errors.append("status/scope/completion mismatch")
    if sorted((r["request_id"], r["prompt_hash"]) for r in rows) != sorted(
            (r["request_id"], r["prompt_hash"]) for r in manifest["rows"][:n]):
        errors.append("request identities differ from the manifest prefix")
    bad = [r["request_id"] for r in rows
           if r["status"] != "ok" or r["usage"]["prompt_tokens"] != in_tokens
           or r["usage"]["completion_tokens"] != out_tokens
           or sum(len(e["ids"]) for e in r["events"]) != out_tokens
           or not r["send_ns"] <= r["events"][0]["at_ns"] <= r["events"][-1]["at_ns"] <= r["terminal_ns"]
           or any(b["at_ns"] < a["at_ns"] for a, b in zip(r["events"], r["events"][1:]))]
    if bad:
        errors.append(f"{len(bad)} requests with invalid status, tokens or event ordering")
    start, end = st["start_ns"], max(r["terminal_ns"] for r in rows)
    if min(r["send_ns"] for r in rows) < start:
        errors.append("request sent before the measured window")
    duration = (end - start) / 1e9
    tokens = sum(r["usage"]["completion_tokens"] for r in rows)
    if not close(duration, st["duration_s"]) or not close(tokens / duration, st["output_tokens_s"]):
        errors.append("elapsed or tokens/s differs from raw records")
    ttft = [(r["events"][0]["at_ns"] - r["send_ns"]) / 1e6 for r in rows]
    if not (close(quantile(ttft, .5), st["ttft_p50_ms"]) and close(quantile(ttft, .95), st["ttft_p95_ms"])):
        errors.append("TTFT percentiles differ from raw records")
    peak = max_overlap(rows)
    if peak > st["concurrency"]:
        errors.append(f"closed-loop bound exceeded: {peak} > {st['concurrency']}")
    delta = itl_total(cell / "metrics-after.prom") - itl_total(cell / "metrics-before.prom")
    if delta != n * (out_tokens - 1):
        errors.append(f"ITL observations {delta} != {n * (out_tokens - 1)}")
    log = (run / "server.log").read_text(errors="replace")
    kv = engine_log_cache(log, st["start_utc_ns"], st["end_utc_ns"], st["wall_clock_skew_ns"])
    if kv["samples"] < 2:
        errors.append("fewer than two in-window KV snapshots")
    preempt = len(re.findall(r"preempt", log, re.I))
    swapped = max([int(x) for x in re.findall(r"Swapped: (\d+) reqs", log)] or [0])
    fatal = len(re.findall(r"out of memory|CUDA error|OutOfMemory|Traceback \(most recent call last\)", log, re.I))
    if preempt or swapped:
        errors.append(f"preemption or swapping seen (preempt lines {preempt}, max swapped {swapped})")
    if "Application shutdown complete" not in log or "/health HTTP/1.1" not in log:
        errors.append("readiness or shutdown evidence missing")
    env = (run / "environment.txt").read_text()
    for needle in ("vllm==0.10.2", "transformers==4.55.4", "iris-18"):
        if needle not in env:
            errors.append(f"environment lacks {needle}")
    gpu_rows = [json.loads(x) for x in (cell / "gpu.jsonl").read_text().splitlines()]
    seen = {}
    for s in gpu_rows:
        if start <= s["monotonic_ns"] <= end:
            for line in s.get("rows", []):
                seen.setdefault(line.split(",")[0].strip(), []).append(float(line.split(",")[3]))
    if len(seen) != tp or any(len(v) < 2 for v in seen.values()):
        errors.append("GPU telemetry scope differs from the TP degree")
    if (run / "launcher-cgroup.txt").read_text() != (run / "server-cgroup.txt").read_text():
        errors.append("cgroup mismatch")
    if tp > 1:
        try:
            verify_placement(run)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"placement: {exc}")
    teardown = run / "teardown.txt"
    if teardown.exists() and "forced=no" not in teardown.read_text():
        errors.append("teardown was forced or incomplete")
    if release_hashes is not None:
        import hashlib
        digest = hashlib.sha256((run / "config.toml").read_bytes()).hexdigest()
        if digest not in release_hashes:
            errors.append("config.toml is not a file of the frozen release")
    node = re.search(r"^(iris-\d+)$", env, re.M)
    info.update(tp=tp, concurrency=st["concurrency"], count=n, repeat=st["repeat"], peak_active=peak,
                tokens_s=tokens / duration, duration_s=duration, ttft_p95_ms=quantile(ttft, .95),
                kv_samples=kv["samples"], node=node.group(1) if node else None,
                preempt_lines=preempt, fatal_log_lines=fatal, max_swapped=swapped,
                steady_tokens_s=st.get("steady_output_tokens_s"), uuids=sorted(seen))
    return {"run": run.name, "errors": errors, **info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="directory of job-* run directories")
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--release-hashes", type=Path, help="release.sha256 of the frozen release")
    parser.add_argument("--output", type=Path, help="write the JSON report here (must not exist)")
    args = parser.parse_args()
    hashes = None
    if args.release_hashes:
        hashes = {line.split()[0] for line in args.release_hashes.read_text().splitlines() if line.strip()}
    results = []
    for status in sorted(args.runs.glob("job-*/cell/status.json")):
        try:
            results.append(check(status.parent.parent, args.manifests, hashes))
        except Exception as exc:  # noqa: BLE001
            results.append({"run": status.parent.parent.name, "errors": [f"{type(exc).__name__}: {exc}"]})
    report = {"runs": len(results), "clean": sum(not r["errors"] for r in results),
              "problems": [{"run": r["run"], "errors": r["errors"]} for r in results if r["errors"]],
              "details": results}
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    print(json.dumps({k: report[k] for k in ("runs", "clean", "problems")}, indent=2))
    return 0 if report["clean"] == report["runs"] and results else 1


if __name__ == "__main__":
    raise SystemExit(main())
