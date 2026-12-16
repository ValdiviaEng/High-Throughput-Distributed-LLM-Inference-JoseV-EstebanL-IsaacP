#!/usr/bin/env python3
"""Reproduce the vLLM request-phase figure from the accepted Iris archives."""

import json
import math
import statistics
import sys
import tarfile
import tomllib
from collections import defaultdict
from pathlib import Path

from export_plot_data import EV, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_bench.telemetry import parse_prometheus  # noqa: E402

PHASES = ("queue", "prefill", "decode")
ARCHIVES = (
    "matched-cohort/matched-cohort-runs.tar.xz",
    "peak-confirm/peak-confirm-runs.tar.xz",
)


def mean_phase(before, after, phase, requests):
    root = f'vllm:request_{phase}_time_seconds'
    labels = '{model_name="bench-model"}'
    count = root + "_count" + labels
    total = root + "_sum" + labels
    if after[count] - before[count] != requests:
        raise ValueError(f"{phase}: histogram does not contain {requests} measured requests")
    delta = after[total] - before[total]
    if delta < 0:
        raise ValueError(f"{phase}: histogram sum decreased")
    return delta / requests


def phase_rows():
    groups = defaultdict(list)
    needed = {"config.toml", "cell/status.json", "cell/metrics-before.prom", "cell/metrics-after.prom"}
    for archive in ARCHIVES:
        runs = defaultdict(dict)
        with tarfile.open(EV / "final-benchmark" / archive, "r|xz") as stream:
            for member in stream:
                root, _, name = member.name.partition("/")
                if member.isfile() and name in needed:
                    runs[root][name] = stream.extractfile(member).read().decode()
        for name, run in sorted(runs.items()):
            status = json.loads(run["cell/status.json"])
            if status["tp"] != 4 or status["count"] != 2048:
                continue
            config = tomllib.loads(run["config.toml"])["model"]
            setting = status["concurrency"], config["max_num_batched_tokens"]
            before = parse_prometheus(run["cell/metrics-before.prom"])
            after = parse_prometheus(run["cell/metrics-after.prom"])
            phases = [mean_phase(before, after, p, status["count"]) for p in PHASES]
            inference = mean_phase(before, after, "inference", status["count"])
            if not math.isclose(sum(phases[1:]), inference, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError(f"{name}: prefill and decode do not add up to inference time")
            groups[setting].append(phases)
    for index, ((concurrency, batch), repeats) in enumerate(sorted(groups.items())):
        if len(repeats) != 3:
            raise ValueError(f"C={concurrency}, batch={batch}: expected three accepted repeats")
        yield [index, concurrency, batch] + [statistics.median(p) for p in zip(*repeats)]


if __name__ == "__main__":
    write("tp4-phases.csv", ["idx", "concurrency", "batched", *PHASES], phase_rows())
