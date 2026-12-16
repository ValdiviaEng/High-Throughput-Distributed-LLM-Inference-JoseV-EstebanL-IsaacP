"""Experimental two-replica workload runner; raw evidence is not acceptance."""

import asyncio
import json
import os
import time
from pathlib import Path

import aiohttp

from .analysis import summarize
from .campaign import ensure_loopback, write_json
from .client import run_requests, run_requests_multi
from .telemetry import cache_capacity, cgroup_loop, gpu_loop, histogram_delta, merge_histograms, sample_loop, scrape
from .workload import digest, read_manifest


async def run_replica_cell(cfg, args):
    bases = [ensure_loopback(url) for url in args.urls]
    if len(bases) != 2 or len(set(bases)) != 2:
        raise ValueError("exactly two distinct loopback replica URLs are required")
    manifest, warmup = read_manifest(args.manifest), read_manifest(args.warmup_manifest)
    w, model = cfg["workload"], cfg["model"]
    if (manifest["model"] != model["name"] or warmup["model"] != model["name"]
            or manifest["revision"] != warmup["revision"]
            or not model["path"] or Path(model["path"]).resolve().name != manifest["revision"]):
        raise ValueError("model path or manifest revision mismatch")
    if any((m["input_tokens"], m["output_tokens"]) != (w["input_tokens"], w["output_tokens"])
           for m in (manifest, warmup)):
        raise ValueError("manifest and config lengths differ")
    if {r["prompt_hash"] for r in manifest["rows"]} & {r["prompt_hash"] for r in warmup["rows"]}:
        raise ValueError("warmup and measurement prompts overlap")
    if min(args.count, args.concurrency, args.repeat) < 1:
        raise ValueError("count, concurrency and repeat must be positive")
    if len(manifest["rows"]) < args.count or not warmup["rows"]:
        raise ValueError("insufficient manifest requests")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "schema_version": 1, "status": "incomplete", "layout": "two-tp1-replicas",
        "scope": args.scope, "repeat": args.repeat, "concurrency": args.concurrency,
        "count": args.count, "manifest_hash": manifest["manifest_hash"],
        "selected_workload_hash": digest([r["prompt_hash"] for r in manifest["rows"][:args.count]]),
        "config_hash": digest(cfg), "model": model["name"], "revision": manifest["revision"],
        "input_tokens": w["input_tokens"], "output_tokens": w["output_tokens"],
        "replica_count": 2, "replica_endpoints": bases, "warmup_per_replica": len(warmup["rows"]),
        "routing": "round-robin by manifest order", "created_utc": time.time(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    status_path = output / "replica-status.json"
    write_json(status_path, result)
    stop = asyncio.Event()
    tasks = []
    try:
        timeout = aiohttp.ClientTimeout(total=w["request_timeout_seconds"], connect=10)
        connector = aiohttp.TCPConnector(limit=max(args.concurrency, 2))
        async with (
            aiohttp.ClientSession(timeout=timeout, connector=connector) as session,
            aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=len(bases))) as metrics_session,
        ):
            for index, base in enumerate(bases):
                async with session.get(base + "/v1/models") as response:
                    response.raise_for_status()
                    models = await response.json()
                    if model["alias"] not in [item["id"] for item in models.get("data", [])]:
                        raise ValueError(f"expected model alias not served on replica {index}")
                _, _, warm = await run_requests(session, base, model["alias"], warmup["rows"],
                                                 w["output_tokens"], min(args.concurrency, len(warmup["rows"])))
                if any(row["status"] != "ok" for row in warm):
                    raise ValueError(f"warmup failed on replica {index}")
            before = [await scrape(metrics_session, base) for base in bases]
            result["replica_kv_capacity"] = []
            for index, metrics in enumerate(before):
                (output / f"replica-{index}-metrics-before.prom").write_text(metrics, encoding="utf-8")
                try:
                    result["replica_kv_capacity"].append(cache_capacity(metrics))
                except ValueError as exc:
                    result["replica_kv_capacity"].append({"error": str(exc)})
                tasks.append(asyncio.create_task(sample_loop(
                    metrics_session, bases[index], output / f"replica-{index}-telemetry.jsonl",
                    stop, cfg["telemetry"]["interval_seconds"])))
            tasks.extend([
                asyncio.create_task(gpu_loop(output / "gpu.jsonl", stop, cfg["telemetry"]["gpu_interval_seconds"])),
                asyncio.create_task(cgroup_loop(output / "cpu-memory.jsonl", stop,
                                                cfg["telemetry"]["gpu_interval_seconds"])),
            ])
            anchor_mono, anchor_wall = time.monotonic_ns(), time.time_ns()
            start, end, rows = await run_requests_multi(
                session, bases, model["alias"], manifest["rows"][:args.count],
                w["output_tokens"], args.concurrency)
            end_wall, end_mono = time.time_ns(), time.monotonic_ns()
            stop.set()
            await asyncio.gather(*tasks)
            with (output / "requests.jsonl").open("x", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            after = [await scrape(metrics_session, base) for base in bases]
            for index, metrics in enumerate(after):
                (output / f"replica-{index}-metrics-after.prom").write_text(metrics, encoding="utf-8")
            summary = summarize(rows, start, end)
            summary.update(start_ns=start, end_ns=end,
                           start_utc_ns=anchor_wall + start - anchor_mono,
                           end_utc_ns=end_wall - (end_mono - end),
                           wall_clock_skew_ns=abs((end_wall - anchor_wall) - (end_mono - anchor_mono)))
            summary["replica_request_counts"] = [
                sum(r["replica_index"] == index for r in rows) for index in range(2)]
            summary["replica_completed_counts"] = [
                sum(r["replica_index"] == index and r["status"] == "ok" for r in rows) for index in range(2)]
            try:
                bins = [histogram_delta(before[i], after[i], "vllm:inter_token_latency_seconds")
                        for i in range(2)]
                expected = [sum(max(0, r.get("actual_output_tokens", 0) - 1)
                                for r in rows if r["replica_index"] == i and r["status"] == "ok")
                            for i in range(2)]
                if any(bins[i][-1][1] != expected[i] for i in range(2)):
                    raise ValueError("replica ITL observation count mismatch")
                combined = merge_histograms(bins)
                summary["replica_itl_sample_counts"] = [x[-1][1] for x in bins]
                summary["engine_itl_bucket_counts"] = [
                    ["+Inf" if bound == float("inf") else bound, count] for bound, count in combined]
                summary["engine_itl_validated"] = True
            except ValueError as exc:
                summary["engine_itl_validated"] = False
                summary["engine_itl_error"] = str(exc)
            result.update(summary)
            result["status"] = "raw_complete" if summary["completed"] == args.count else "partial"
            write_json(status_path, result)
            return 0 if result["status"] == "raw_complete" else 1
    except Exception as exc:
        stop.set()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        result["error"] = f"{type(exc).__name__}: {exc}"
        write_json(status_path, result)
        raise
