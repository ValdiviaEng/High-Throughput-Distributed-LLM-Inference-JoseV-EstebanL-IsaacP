"""Cross-run evidence audit for the 2026-12-14 Iris campaign.

Checks what `llm_bench analyse` does not: accounting, manifest/config identity,
environment and hardware identity, rank/device evidence, cgroup scope, engine
log health and teardown timing. Read-only; prints JSON to stdout.

    python campaign-results/review/audit_runs.py /path/to/extracted \
        campaign-results/slurm-accounting.txt > audit-extra.json
"""

import hashlib
import json
import re
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm_bench.workload import digest  # noqa: E402

LOG_TS = re.compile(r"(?:INFO|WARNING|ERROR) (\d\d-\d\d \d\d:\d\d:\d\d)")
SNAP = re.compile(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[metrics\.py:\d+\].*?Running: (\d+) reqs, "
                  r"Swapped: (\d+) reqs, Pending: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")


def log_ns(stamp, year):
    dt = datetime.strptime(f"{year}-{stamp}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1e9)


def accounting(path):
    jobs = {}
    for line in Path(path).read_text().splitlines()[1:]:
        jid, name, state, code, elapsed, node = line.split("|")
        jobs.setdefault(jid.split(".")[0], []).append((jid, state, code, node))
    return jobs


def audit(run, manifests, jobs):
    status = json.loads((run / "cell/status.json").read_text())
    env = (run / "environment.txt").read_text()
    log = (run / "server.log").read_text()
    year = datetime.fromtimestamp(status["start_utc_ns"] / 1e9, tz=timezone.utc).year
    tp, conc, rep, jid = status["tp"], status["concurrency"], status["repeat"], status["slurm_job_id"]
    m = re.match(r"job-(\d+)-tp(\d+)-c(\d+)-r(\d+)$", run.name)
    out = {"run": run.name, "job": jid, "tp": tp, "concurrency": conc, "count": status["count"],
           "repeat": rep, "problems": [], "notes": []}
    bad = out["problems"].append

    # Identity: directory, accounting, manifest, config.
    if not m or (m[1], int(m[2]), int(m[3]), int(m[4])) != (jid, tp, conc, rep):
        bad("directory name disagrees with status.json")
    steps = jobs.get(jid, [])
    if len(steps) != 4 or any(s[1] != "COMPLETED" or s[2] != "0:0" or s[3] != "iris-183" for s in steps):
        bad(f"accounting: {steps}")
    man = manifests[rep]
    rows = man["rows"]
    if status["manifest_hash"] != man["manifest_hash"]:
        bad("manifest hash differs from manifest-<repeat>.json")
    if status["selected_workload_hash"] != digest([r["prompt_hash"] for r in rows[:status["count"]]]):
        bad("selected workload hash does not recompute")
    if status["prefix_workload_hash"] != digest([r["prompt_hash"] for r in rows[:256]]):
        bad("prefix workload hash does not recompute")
    if status["count"] != 256 * (2 if (tp, conc, status["count"]) == (2, 8, 512) else 1) or status["baseline_count"] != 256:
        bad("unexpected request count")
    # load_config() substitutes $MODEL_DIR into model.path before hashing.
    cfg = tomllib.loads((run / "config.toml").read_text())
    model_dir = re.search(r"Initializing a V0 LLM engine .*? config: model='([^']+)'", log)
    cfg["model"]["path"] = model_dir[1] if model_dir else ""
    out["config_identical_to_repo"] = (run / "config.toml").read_bytes() == (ROOT / "configs/experiment.toml").read_bytes()
    if digest(cfg) != status["config_hash"]:
        bad("config.toml + model path does not hash to config_hash")
    if status["revision"] not in log or f"tensor_parallel_size={tp}," not in log or "dtype=torch.float16" not in log:
        bad("server log model revision / TP size / dtype mismatch")
    for flag in ("enable_prefix_caching=False", "chunked_prefill_enabled=False", "Initializing a V0 LLM engine (v0.10.2)"):
        if flag not in log:
            bad(f"server log lacks {flag}")
    if not 0 <= status["wall_clock_skew_ns"] < 1_000_000:
        bad(f"clock skew {status['wall_clock_skew_ns']} ns")

    # Environment and hardware.
    out["pip_freeze_sha"] = hashlib.sha256("\n".join(
        l for l in env.splitlines() if re.match(r"^[A-Za-z0-9_.-]+==", l)).encode()).hexdigest()[:16]
    host = env.splitlines()[1].strip()
    cvd = re.search(r"CUDA_VISIBLE_DEVICES=(\S+)", env)[1]
    cpus = re.search(r"Cpus_allowed_list:\s*(\S+)", env)[1]
    ncpu = sum(int(b) - int(a) + 1 for a, b in (p.split("-") if "-" in p else (p, p) for p in cpus.split(",")))
    smi = re.findall(r"GPU (\d): (Tesla [^(]+?) \(UUID: (GPU-[0-9a-f-]+)\)", env)
    topo = re.search(r"GPU0\s+X\s+(\S+)", env)
    out.update(host=host, cuda_visible=cvd, cpus=cpus, ncpu=ncpu,
               gpus=[(i, n.strip(), u) for i, n, u in smi], nvlink=topo[1] if topo else None)
    if host != "iris-183":
        bad(f"host {host}")
    if cvd != ",".join(str(i) for i in range(tp)) or len(smi) != tp:
        bad(f"visible devices {cvd} / {len(smi)} listed for TP={tp}")
    if ncpu != 7 * tp:
        bad(f"{ncpu} CPUs allowed for TP={tp}")
    if any(n.strip() != "Tesla V100-SXM2-16GB" for _, n, _ in smi):
        bad("GPU model is not V100-SXM2-16GB")
    if tp == 2 and (not topo or topo[1] != "NV2"):
        bad("TP=2 without recorded NV2 link")

    # Rank evidence: TP ranks, one worker per rank, per-rank memory profile.
    ranks = sorted(int(x) for x in re.findall(r"TP rank (\d+)", log))
    profiles = re.findall(r"model weights take ([\d.]+)GiB.*?reserved for KV Cache is ([\d.]+)GiB", log)
    workers = set(re.findall(r"VllmWorkerProcess pid=(\d+)", log))
    out.update(tp_ranks=ranks, worker_processes=len(workers), weights_gib=[float(w) for w, _ in profiles])
    if tp == 2 and (ranks != [0, 1] or len(workers) != 1 or len(profiles) != 2):
        bad("TP=2 rank/worker evidence incomplete")
    if tp == 1 and (ranks not in ([], [0]) or workers):
        bad("TP=1 has extra ranks or workers")
    blocks = re.search(r"# cuda blocks: (\d+)", log)
    if not blocks or int(blocks[1]) != status["kv_capacity"]["gpu_blocks"] or \
            status["kv_capacity"]["capacity_tokens"] != 16 * int(blocks[1]):
        bad("KV capacity disagrees with server log")
    startup_free = re.findall(r"Free memory on device \(([\d.]+)/([\d.]+) GiB\) on startup", log)
    out["startup_free_gib"] = [float(a) for a, _ in startup_free]
    if not startup_free or any(float(a) < 15.4 for a, _ in startup_free):
        bad(f"GPU not clean at startup: {startup_free}")

    # Sampled GPU UUIDs must equal the listed (allocated) devices.
    uuids = {u for _, _, u in smi}
    sampled = set()
    for line in (run / "cell/gpu.jsonl").read_text().splitlines():
        sampled |= {r.split(",")[0].strip() for r in json.loads(line).get("rows", [])}
    if sampled != uuids:
        bad(f"sampled GPU UUIDs {sampled} != listed {uuids}")

    # cgroup: server and client in the job's step-0 task cgroup.
    srv, lau = (run / "server-cgroup.txt").read_text(), (run / "launcher-cgroup.txt").read_text()
    if srv != lau or f"job_{jid}/step_0/task_0" not in srv:
        bad("server/launcher cgroup mismatch")

    # Engine snapshots inside the timed window: queueing, swapping, running requests.
    snaps = [(log_ns(a, year), int(r), int(s), int(p), float(k)) for a, r, s, p, k in SNAP.findall(log)]
    inwin = [x for x in snaps if x[0] >= status["start_utc_ns"] and x[0] + 1e9 <= status["end_utc_ns"]]
    out["kv_snapshots"] = [(r, p, k) for _, r, _, p, k in inwin]
    if any(s for _, _, s, _, _ in snaps):
        bad("requests swapped to CPU")
    if any(p for _, _, _, p, _ in inwin):
        out["notes"].append("pending requests in a timed-window snapshot")
    if any(r != conc for _, r, _, _, _ in inwin):
        out["notes"].append(f"running != concurrency in snapshot(s): {[r for _, r, *_ in inwin]}")

    # Teardown begins only after the timed window ends.
    term = []
    for line in log.splitlines():
        if "Terminating local vLLM worker processes" in line or "Shutting down FastAPI HTTP server" in line:
            term.append(log_ns(LOG_TS.search(line)[1], year))
    tb = log.count("Traceback")
    out["tracebacks"] = tb
    if not term or min(term) + 1e9 < status["end_utc_ns"]:
        bad("shutdown logged before end of timed window")
    first_tb = log.find("Traceback")
    if first_tb >= 0 and "Shutting down FastAPI HTTP server" not in log[:first_tb] \
            and "Terminating local vLLM worker processes" not in log[:first_tb]:
        bad("traceback before shutdown")
    if "ERROR" in log:
        bad("ERROR line in server log")
    out["teardown_after_end_s"] = (min(term) - status["end_utc_ns"]) / 1e9 if term else None
    return out


def main():
    root, acct = Path(sys.argv[1]), sys.argv[2]
    manifests = {r: json.loads((root / f"manifest-{r}.json").read_text()) for r in (1, 2, 3)}
    warm = {r: json.loads((root / f"warmup-{r}.json").read_text()) for r in (1, 2, 3)}
    measured = {r["prompt_hash"] for m in manifests.values() for r in m["rows"]}
    jobs = accounting(acct)
    runs = sorted(p for p in root.glob("job-*") if p.is_dir())
    results = [audit(run, manifests, jobs) for run in runs]
    report = {
        "runs": len(runs),
        "manifest_seeds": {r: m["seed"] for r, m in manifests.items()},
        "warmup_seeds": {r: m["seed"] for r, m in warm.items()},
        "warmup_disjoint_from_all_measured": all(
            not ({x["prompt_hash"] for x in w["rows"]} & measured) for w in warm.values()),
        "pip_freeze_variants": sorted({r["pip_freeze_sha"] for r in results}),
        "gpu_uuid_sets": sorted({tuple(u for *_, u in r["gpus"]) for r in results}),
        "runs_with_problems": [r["run"] for r in results if r["problems"]],
        "results": results,
    }
    json.dump(report, sys.stdout, indent=1, default=list)
    print()


if __name__ == "__main__":
    main()
