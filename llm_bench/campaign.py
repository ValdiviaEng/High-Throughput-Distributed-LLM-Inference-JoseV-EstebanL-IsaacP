"""Run one workload against an already-running loopback server."""

import asyncio
import json
import os
import socket
import time
from pathlib import Path
from urllib.parse import urlparse

import aiohttp

from .analysis import steady_state, summarize
from .client import run_requests
from .telemetry import cache_capacity, cgroup_loop, gpu_loop, histogram_delta, sample_loop, scrape
from .workload import digest, read_manifest


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def ensure_loopback(url):
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("benchmark server must be HTTP on loopback")
    return url.rstrip("/")


async def run_cell(cfg, args):
    base = ensure_loopback(args.url)
    manifest = read_manifest(args.manifest)
    warmup = read_manifest(args.warmup_manifest)
    w, model = cfg["workload"], cfg["model"]
    if manifest["model"] != model["name"] or warmup["model"] != model["name"]:
        raise ValueError("model and manifest differ")
    if manifest["revision"] != warmup["revision"]:
        raise ValueError("warmup and measured model revisions differ")
    if not model["path"] or Path(model["path"]).resolve().name != manifest["revision"]:
        raise ValueError("config model path and manifest revision differ")
    if set(x["prompt_hash"] for x in manifest["rows"]) & set(x["prompt_hash"] for x in warmup["rows"]):
        raise ValueError("warmup and measurement prompts overlap")
    if manifest["input_tokens"] != w["input_tokens"] or manifest["output_tokens"] != w["output_tokens"]:
        raise ValueError("manifest and config lengths differ")
    if warmup["input_tokens"] != w["input_tokens"] or warmup["output_tokens"] != w["output_tokens"]:
        raise ValueError("warmup and config lengths differ")
    if min(args.count, args.concurrency, args.tp, args.repeat) < 1:
        raise ValueError("count, concurrency, TP and repeat must be positive")
    if len(manifest["rows"]) < args.count or not warmup["rows"]:
        raise ValueError("insufficient manifest requests")
    weak_requests = w.get("weak_requests", w["requests"])
    if "weak_requests" in w and args.scope == "final" and len(warmup["rows"]) != w["warmup_requests"]:
        raise ValueError("warmup request count differs from the benchmark profile")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    result = {"status": "incomplete", "tp": args.tp, "scope": args.scope,
              "repeat": args.repeat, "concurrency": args.concurrency,
              "count": args.count, "manifest_hash": manifest["manifest_hash"],
              "selected_workload_hash": digest([x["prompt_hash"] for x in manifest["rows"][:args.count]]),
              "prefix_workload_hash": digest([x["prompt_hash"] for x in manifest["rows"][:min(args.count, weak_requests)]]),
              "config_hash": digest(cfg), "model": model["name"],
              "input_tokens": w["input_tokens"], "output_tokens": w["output_tokens"],
              "baseline_count": w["requests"],
              "telemetry_interval_seconds": cfg["telemetry"]["interval_seconds"],
              "revision": manifest["revision"], "created_utc": time.time(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
              "warmup_manifest_hash": warmup["manifest_hash"], "warmup_count": len(warmup["rows"])}
    if "weak_requests" in w:
        result.update(weak_baseline_count=weak_requests, weak_baseline_concurrency=w.get("weak_concurrency", 4))
    write_json(output / "status.json", result)
    timeout = aiohttp.ClientTimeout(total=w["request_timeout_seconds"], connect=10)
    connector = aiohttp.TCPConnector(limit=max(args.concurrency, 2))
    stop = asyncio.Event()
    tasks = []
    try:
        # A saturated streaming pool would delay scrapes until requests finish.
        async with (
            aiohttp.ClientSession(timeout=timeout, connector=connector) as session,
            aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=1)) as metrics,
        ):
            async with session.get(base + "/v1/models") as response:
                response.raise_for_status()
                models = await response.json()
                if model["alias"] not in [item["id"] for item in models.get("data", [])]:
                    raise ValueError("expected model alias not served")
            _, _, warm = await run_requests(session, base, model["alias"], warmup["rows"],
                                             w["output_tokens"], min(w.get("warmup_concurrency", args.concurrency),
                                                                    len(warmup["rows"])))
            if any(row["status"] != "ok" for row in warm):
                raise ValueError("warmup failed: " + repr([r.get("error") for r in warm if r["status"] != "ok"]))
            before = await scrape(metrics, base)
            (output / "metrics-before.prom").write_text(before, encoding="utf-8")
            try:
                result["kv_capacity"] = cache_capacity(before)
            except ValueError as exc:
                result["kv_capacity_error"] = str(exc)
            tasks = [
                asyncio.create_task(sample_loop(metrics, base, output / "telemetry.jsonl", stop,
                                                cfg["telemetry"]["interval_seconds"])),
                asyncio.create_task(gpu_loop(output / "gpu.jsonl", stop,
                                             cfg["telemetry"]["gpu_interval_seconds"])),
                asyncio.create_task(cgroup_loop(output / "cpu-memory.jsonl", stop,
                                                cfg["telemetry"]["gpu_interval_seconds"])),
            ]
            anchor_mono = time.monotonic_ns()
            anchor_wall = time.time_ns()
            start, end, rows = await run_requests(session, base, model["alias"],
                                                  manifest["rows"][:args.count], w["output_tokens"],
                                                  args.concurrency)
            end_wall = time.time_ns()
            end_mono = time.monotonic_ns()
            stop.set()
            await asyncio.gather(*tasks)
            with (output / "requests.jsonl").open("w", encoding="utf-8") as out:
                for row in rows:
                    out.write(json.dumps(row) + "\n")
            after = await scrape(metrics, base)
            (output / "metrics-after.prom").write_text(after, encoding="utf-8")
            summary = summarize(rows, start, end)
            summary.update(steady_state(rows, args.concurrency))
            summary["start_ns"], summary["end_ns"] = start, end
            summary["start_utc_ns"] = anchor_wall + (start - anchor_mono)
            summary["end_utc_ns"] = end_wall - (end_mono - end)
            summary["wall_clock_skew_ns"] = abs((end_wall - anchor_wall) - (end_mono - anchor_mono))
            try:
                bins = histogram_delta(before, after, "vllm:inter_token_latency_seconds")
                summary["engine_itl_bucket_counts"] = [
                    ["+Inf" if bound == float("inf") else bound, count] for bound, count in bins
                ]
                summary["engine_itl_sample_count"] = bins[-1][1]
                expected = sum(max(0, r.get("actual_output_tokens", 0) - 1) for r in rows if r["status"] == "ok")
                summary["engine_itl_expected_samples"] = expected
                summary["engine_itl_validated"] = bins[-1][1] == expected
            except ValueError as exc:
                summary["engine_itl_error"] = str(exc)
            write_json(output / "summary.json", summary)
            result.update(summary)
            # A complete request stream alone is not a validated benchmark:
            # cache coverage, placement and histogram semantics still need review.
            result["status"] = "raw_complete" if summary["completed"] == args.count else "partial"
            write_json(output / "status.json", result)
            return 0 if result["status"] == "raw_complete" else 1
    except Exception as exc:
        stop.set()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        result["error"] = f"{type(exc).__name__}: {exc}"
        write_json(output / "status.json", result)
        raise
