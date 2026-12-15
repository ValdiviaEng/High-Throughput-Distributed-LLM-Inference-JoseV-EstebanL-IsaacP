"""Raw engine and GPU telemetry; absent observations stay absent."""

import asyncio
import math
import re
import time
from pathlib import Path


async def scrape(session, base_url):
    async with session.get(base_url + "/metrics") as response:
        response.raise_for_status()
        return await response.text()


def parse_prometheus(text):
    result = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r'^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+(\S+)', line)
        if match:
            value = float(match.group(2))
            if math.isfinite(value):
                result[match.group(1)] = value
    return result


def cache_capacity(text):
    rows = [line for line in text.splitlines() if line.startswith("vllm:cache_config_info{")]
    if len(rows) != 1:
        raise ValueError("expected exactly one cache configuration")
    labels = dict(re.findall(r'([a-zA-Z_][a-zA-Z_0-9]*)="([^"]*)"', rows[0]))
    try:
        blocks, size = int(labels["num_gpu_blocks"]), int(labels["block_size"])
    except (KeyError, ValueError) as exc:
        raise ValueError("missing GPU cache block capacity or block size") from exc
    if blocks <= 0 or size <= 0:
        raise ValueError("invalid GPU cache capacity")
    return {"gpu_blocks": blocks, "block_size_tokens": size, "capacity_tokens": blocks * size}


def histogram_delta(before, after, metric):
    b, a = parse_prometheus(before), parse_prometheus(after)
    prefix = metric + "_bucket{"
    before_keys = {key for key in b if key.startswith(prefix)}
    after_keys = {key for key in a if key.startswith(prefix)}
    if before_keys != after_keys:
        raise ValueError("histogram bucket series changed during run")
    buckets = {}
    for key in after_keys:
        match = re.search(r'(?:^|[,{\s])le="([^"]+)"', key)
        if not match:
            raise ValueError("histogram bucket has no bound")
        # Refuse to combine multiple model/engine series accidentally.
        bound = float(match.group(1))
        if math.isnan(bound) or bound < 0:
            raise ValueError("invalid ITL histogram bucket bound")
        if bound in buckets:
            raise ValueError("multiple histogram label sets")
        delta = a[key] - b[key]
        if delta < 0:
            raise ValueError("histogram counter reset")
        buckets[bound] = delta
    if not buckets or float("inf") not in buckets:
        raise ValueError("histogram missing +Inf")
    ordered = sorted(buckets.items())
    if any(x[1] > y[1] for x, y in zip(ordered, ordered[1:])):
        raise ValueError("nonmonotone histogram")
    return ordered


def merge_histograms(histograms):
    """Sum cumulative histogram deltas with identical ordered bucket bounds.

    The caller must independently verify that the input windows represent the
    same measured phase and that every replica supplied a valid delta.
    """
    if not histograms or any(not buckets for buckets in histograms):
        raise ValueError("all replica histograms are required")
    bounds = [bound for bound, _ in histograms[0]]
    if (bounds[-1] != float("inf") or any(not math.isfinite(b) for b in bounds[:-1])
            or any(a >= b for a, b in zip(bounds, bounds[1:]))):
        raise ValueError("invalid histogram bucket bounds")
    totals = [0.0] * len(bounds)
    for buckets in histograms:
        if [bound for bound, _ in buckets] != bounds:
            raise ValueError("replica histogram bounds differ")
        counts = [count for _, count in buckets]
        if any(not math.isfinite(v) or v < 0 for v in counts):
            raise ValueError("invalid histogram count")
        if any(a > b for a, b in zip(counts, counts[1:])):
            raise ValueError("nonmonotone histogram")
        totals = [a + b for a, b in zip(totals, counts)]
    return list(zip(bounds, totals))


def histogram_quantile(buckets, q):
    if not 0 <= q <= 1 or not buckets or buckets[-1][1] <= 0:
        return None
    target = q * buckets[-1][1]
    lower_bound, lower_count = 0.0, 0.0
    for bound, count in buckets:
        if count >= target:
            if bound == float("inf"):
                return None
            return lower_bound if count == lower_count else (
                lower_bound + (bound - lower_bound) * (target - lower_count) / (count - lower_count)
            )
        lower_bound, lower_count = bound, count
    return None


async def sample_loop(session, base_url, path, stop, interval):
    with path.open("w", encoding="utf-8") as out:
        while not stop.is_set():
            import json
            sample = {"request_start_ns": time.monotonic_ns(), "kind": "engine"}
            try:
                sample["metrics"] = parse_prometheus(await scrape(session, base_url))
            except Exception as exc:
                sample["error"] = f"{type(exc).__name__}: {exc}"
            sample["monotonic_ns"] = time.monotonic_ns()
            sample["wall_time_ns"] = time.time_ns()
            out.write(json.dumps(sample, allow_nan=False) + "\n")
            out.flush()
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass


async def gpu_loop(path, stop, interval):
    import json
    with path.open("w", encoding="utf-8") as out:
        while not stop.is_set():
            sample = {"request_start_ns": time.monotonic_ns(), "kind": "nvidia-smi",
                      "scope": "devices visible to nvidia-smi; verify allocated UUIDs"}
            try:
                proc = await asyncio.create_subprocess_exec(
                    "nvidia-smi", "--query-gpu=uuid,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=5)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    raise
                if proc.returncode:
                    raise RuntimeError(stderr.decode(errors="replace").strip())
                sample["rows"] = stdout.decode().strip().splitlines()
            except Exception as exc:
                sample["error"] = f"{type(exc).__name__}: {exc}"
            sample["monotonic_ns"] = time.monotonic_ns()
            sample["wall_time_ns"] = time.time_ns()
            out.write(json.dumps(sample) + "\n")
            out.flush()
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass


def cgroup_files():
    """Find this process's cgroup counters; unavailable files remain absent."""
    groups = {}
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        if not controllers:
            base = Path("/sys/fs/cgroup") / relative.lstrip("/")
            groups.update({"cpu_stat": base / "cpu.stat", "memory_current": base / "memory.current",
                           "memory_peak": base / "memory.peak"})
        for controller in controllers.split(","):
            base = Path("/sys/fs/cgroup") / controller / relative.lstrip("/")
            if controller == "cpuacct":
                groups["cpuacct_usage"] = base / "cpuacct.usage"
            if controller == "memory":
                groups["memory_usage"] = base / "memory.usage_in_bytes"
                groups["memory_peak"] = base / "memory.max_usage_in_bytes"
    return groups


async def cgroup_loop(path, stop, interval):
    import json
    try:
        paths = cgroup_files()
    except OSError:
        paths = {}
    with path.open("w", encoding="utf-8") as out:
        while not stop.is_set():
            sample = {"request_start_ns": time.monotonic_ns(), "kind": "cgroup",
                      "scope": "client process cgroup; verify it contains server and workers",
                      "allocated_cpus": len(__import__("os").sched_getaffinity(0)), "values": {}}
            for name, file in paths.items():
                try:
                    sample["values"][name] = file.read_text().strip()
                except OSError as exc:
                    sample["values"][name] = {"error": str(exc)}
            if not paths:
                sample["error"] = "no cgroup counters found"
            sample["monotonic_ns"] = time.monotonic_ns()
            sample["wall_time_ns"] = time.time_ns()
            out.write(json.dumps(sample) + "\n")
            out.flush()
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass
