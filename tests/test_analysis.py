import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from llm_bench.analysis import analyse_tree
from llm_bench.workload import digest


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib not installed")
class AnalysisIntegrationTests(unittest.TestCase):
    def test_matched_strong_and_weak_from_reviewed_fixture(self):
        # All numbers are fixtures. TemporaryDirectory keeps them out of results/.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_root = root / "runs"
            run_root.mkdir()
            utc = 1_797_264_000_000_000_000
            for name, tp, concurrency, n in [("base", 1, 4, 2), ("strong", 2, 4, 2), ("weak", 2, 8, 4)]:
                parent = run_root / name
                cell = parent / "cell"
                cell.mkdir(parents=True)
                requests = [{"request_id": i, "prompt_hash": f"p{i}", "status": "ok",
                             "actual_output_tokens": 2, "usage": {"prompt_tokens": 3},
                             "events": [{"ids": [1]}, {"ids": [2]}],
                             "send_ns": 1, "terminal_ns": 29_000_000_000} for i in range(n)]
                row = {"status": "raw_complete", "scope": "final", "tp": tp, "repeat": 1,
                       "count": n, "concurrency": concurrency, "baseline_count": 2,
                       "start_ns": 0, "end_ns": 30_000_000_000,
                       "start_utc_ns": utc, "end_utc_ns": utc + 30_000_000_000,
                       "kv_capacity": {"capacity_tokens": 57344},
                       "wall_clock_skew_ns": 1000, "engine_itl_validated": True,
                       "engine_itl_bucket_counts": [[0.01, n], ["+Inf", n]],
                       "manifest_hash": "manifest", "selected_workload_hash": digest([f"p{i}" for i in range(n)]),
                       "prefix_workload_hash": digest(["p0", "p1"]), "config_hash": "config",
                        "model": "fixture", "revision": "rev", "input_tokens": 3, "output_tokens": 2,
                        "node": "iris-test", "warmup_manifest_hash": "warmup", "warmup_count": 16,
                       "duration_s": 30, "output_tokens_s": n / 15, "ttft_p50_ms": 5, "ttft_p95_ms": 10}
                (cell / "status.json").write_text(json.dumps(row))
                (cell / "requests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in requests))
                (cell / "telemetry.jsonl").write_text("")
                cpu = [{"monotonic_ns": i * 1_000_000_000, "allocated_cpus": 4,
                        "values": {"cpuacct_usage": str(i * 500_000_000), "memory_usage": "1048576"}}
                       for i in (1, 10, 20)]
                (cell / "cpu-memory.jsonl").write_text("".join(json.dumps(x) + "\n" for x in cpu))
                gpu = [{"monotonic_ns": i * 1_000_000_000,
                        "rows": [f"GPU-{p}, 100, 16000, 50" for p in range(tp)]} for i in (1, 10, 20)]
                (cell / "gpu.jsonl").write_text("".join(json.dumps(x) + "\n" for x in gpu))
                # utc is 2026-12-14 16:00 UTC.
                log = "\n".join(f"INFO 12-14 16:00:{s:02d} [metrics.py:398] Running: 4 reqs, GPU KV cache usage: 4.0%."
                                for s in (5, 10, 15, 20, 25))
                (parent / "server.log").write_text(log)
                approval = {"manifest_hash": "manifest", "config_hash": "config", "reviewer": "fixture",
                            "hardware_fingerprint": "v100", "rank_placement_verified": True,
                            "kv_capacity_verified": True, "itl_semantics_verified": True,
                            "gpu_scope_verified": True, "cpu_scope_verified": True}
                (cell / "accepted.json").write_text(json.dumps(approval))
            summary = analyse_tree(run_root, root / "plots", same_node=True)
            self.assertEqual((summary["accepted"], summary["strong_pairs"], summary["weak_pairs"]), (3, 1, 1))
            self.assertTrue((root / "plots/strong-speedup.svg").exists())
            self.assertIn("output_tokens_s_per_gpu", (root / "plots/accepted.csv").read_text())

            path = run_root / "weak/cell/status.json"
            row = json.loads(path.read_text())
            row["node"] = "other-node"
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "one recorded node"):
                analyse_tree(run_root, root / "mixed", same_node=True)
            row.update(node="iris-test", warmup_manifest_hash="other-warmup")
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "common recorded warmup"):
                analyse_tree(run_root, root / "warmup-mismatch", same_node=True)
