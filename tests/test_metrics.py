import unittest
import json
import tempfile
import types
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from llm_bench.analysis import analyse_tree, compatible_strong, compatible_weak, cpu_samples, engine_log_cache, gauge_coverage, gpu_samples, histogram_upper_ms, quantile, request_metrics, speedup
from llm_bench.telemetry import cache_capacity, histogram_delta, histogram_quantile, merge_histograms
from llm_bench.workload import create_manifest, digest, generate, generate_shared_prefix, read_manifest


class MetricTests(unittest.TestCase):
    def test_timing_example(self):
        row = {"send_ns": 10_000_000, "events": [
            {"at_ns": 80_000_000, "ids": [1]},
            {"at_ns": 105_000_000, "ids": [2]},
            {"at_ns": 140_000_000, "ids": [3]},
        ]}
        actual = request_metrics(row)
        self.assertEqual(actual["ttft_ms"], 70)
        self.assertEqual(actual["tpot_ms"], 30)
        self.assertEqual(actual["client_itl_ms"], [25, 35])
        row["events"][1]["ids"].append(4)
        self.assertIsNone(request_metrics(row)["client_itl_ms"])

    def test_scaling_and_quantile(self):
        self.assertEqual(speedup(10, 4, 2), (2.5, 1.25))
        self.assertEqual(quantile([1, 2, 3], 0.5), 2)
        self.assertIsNone(quantile([], 0.95))
        with self.assertRaises(ValueError):
            speedup(10, 0, 2)

    def test_histogram_delta_and_reset(self):
        before = 'm_bucket{le="1",model="x"} 2\nm_bucket{le="+Inf",model="x"} 4\n'
        after = 'm_bucket{le="1",model="x"} 4\nm_bucket{le="+Inf",model="x"} 7\n'
        bins = histogram_delta(before, after, "m")
        self.assertEqual(bins, [(1.0, 2), (float("inf"), 3)])
        self.assertEqual(histogram_quantile(bins, 0.5), 0.75)
        self.assertIsNone(histogram_quantile(bins, 0.95))
        with self.assertRaises(ValueError):
            histogram_delta(after, before, "m")
        for before_text, after_text in ((before, f'm_bucket{{le="+Inf"}} 8\n'),
                                         (f'm_bucket{{le="+Inf"}} 2\n', after)):
            with self.assertRaisesRegex(ValueError, "series changed"):
                histogram_delta(before_text, after_text, "m")

    def test_cache_capacity(self):
        sample = 'vllm:cache_config_info{block_size="16",num_gpu_blocks="3584"} 1.0\n'
        self.assertEqual(cache_capacity(sample)["capacity_tokens"], 57344)
        with self.assertRaises(ValueError):
            cache_capacity("")

    def test_merge_replica_histogram_counts_and_reject_invalid(self):
        inf = float("inf")
        self.assertEqual(merge_histograms([[(0.01, 2), (inf, 3)], [(0.01, 4), (inf, 5)]]),
                         [(0.01, 6), (inf, 8)])
        for invalid in [[], [[(0.01, 1), (inf, 2)], []],
                        [[(0.01, 1), (inf, 2)], [(0.02, 1), (inf, 2)]],
                        [[(0.01, 2), (inf, 1)]], [[(0.01, -1), (inf, 2)]],
                        [[(0.01, 1)]], [[(0.01, float("nan")), (inf, 2)]]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                merge_histograms(invalid)

    def test_deterministic_unique_and_exclusion(self):
        a = generate(range(100), [0, 1], 10, 8, 42)
        self.assertEqual(digest(a), digest(generate(range(100), [0, 1], 10, 8, 42)))
        self.assertTrue(all(not ({0, 1} & set(row["prompt_ids"])) for row in a))
        self.assertEqual(len({row["prompt_hash"] for row in a}), 10)

    def test_large_workload_prefix_is_deterministic(self):
        rows = generate(range(100), [0, 1], 1025, 8, 43)
        self.assertEqual(len(rows[:1024]), 1024)
        self.assertEqual([r["request_id"] for r in rows[:1024]], list(range(1024)))
        self.assertEqual(len({r["prompt_hash"] for r in rows}), 1025)
        self.assertEqual(rows[:1024], generate(range(100), [0, 1], 1024, 8, 43))

    def test_shared_prefix_workload_and_manifest_validation(self):
        prefix, rows = generate_shared_prefix(range(100), [0, 1], 100, 16, 8, 43, 99)
        again = generate_shared_prefix(range(100), [0, 1], 100, 16, 8, 43, 99)
        self.assertEqual((prefix, rows), again)
        self.assertTrue(all(r["prompt_ids"][:8] == prefix and len(r["prompt_ids"]) == 16 for r in rows))
        self.assertEqual(len({r["prompt_hash"] for r in rows}), 100)
        self.assertTrue(all(not ({0, 1} & set(r["prompt_ids"])) for r in rows))
        other, _ = generate_shared_prefix(range(100), [0, 1], 1, 16, 8, 43, 100)
        self.assertNotEqual(prefix, other)
        for invalid in (0, 16, 17, -1):
            with self.assertRaises(ValueError):
                generate_shared_prefix(range(100), [0, 1], 1, 16, invalid, 43, 99)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            data = {"input_tokens": 16, "output_tokens": 2, "rows": rows,
                    "shared_prefix": {"length": 8, "seed": 99, "prefix_hash": digest(prefix)}}
            data["manifest_hash"] = digest(data)
            path.write_text(json.dumps(data))
            self.assertEqual(read_manifest(path)["shared_prefix"]["length"], 8)
            data["shared_prefix"]["prefix_hash"] = "invalid"
            del data["manifest_hash"]
            data["manifest_hash"] = digest(data)
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "shared-prefix"):
                read_manifest(path)

    def test_create_shared_prefix_manifest_from_mock_tokenizer(self):
        tokenizer = types.SimpleNamespace(get_vocab=lambda: {str(i): i for i in range(100)},
                                          all_special_ids=[0, 1])
        factory = types.SimpleNamespace(from_pretrained=lambda path, local_files_only: tokenizer)
        fake_transformers = types.SimpleNamespace(AutoTokenizer=factory)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / "snapshots" / ("a" * 40)
            snapshot.mkdir(parents=True)
            cfg = {"model": {"path": str(snapshot), "name": "fixture"},
                   "workload": {"input_tokens": 16, "output_tokens": 2}}
            with patch.dict("sys.modules", {"transformers": fake_transformers}):
                out = root / "measured.json"
                result_hash = create_manifest(cfg, out, 100, 43, shared_prefix_tokens=8, prefix_seed=99)
                result = read_manifest(out)
                self.assertEqual(result["manifest_hash"], result_hash)
                self.assertEqual(result["shared_prefix"]["length"], 8)
                self.assertEqual(len(result["rows"]), 100)
                with self.assertRaises(FileExistsError):
                    create_manifest(cfg, out, 100, 43, shared_prefix_tokens=8, prefix_seed=99)
                with self.assertRaises(ValueError):
                    create_manifest(cfg, root / "bad.json", 10, 43, shared_prefix_tokens=8)
                with self.assertRaises(ValueError):
                    create_manifest(cfg, root / "bad.json", 10, 43, prefix_seed=99)

    def test_coverage_respects_missing_samples(self):
        samples = [
            {"kind": "engine", "monotonic_ns": 0, "metrics": {"vllm:gpu_cache_usage_perc": 0.2}},
            {"kind": "engine", "monotonic_ns": 10_000_000_000, "metrics": {"vllm:gpu_cache_usage_perc": 0.8}},
        ]
        result = gauge_coverage(samples, 0, 10_000_000_000, 1)
        self.assertAlmostEqual(result["coverage"], 0.3)
        self.assertAlmostEqual(result["mean_percent"], 20)
        self.assertEqual(result["sampled_peak_percent"], 80)

    def test_scaling_refuses_mismatched_hash(self):
        base = {"tp": 1, "selected_workload_hash": "same"}
        other = {"tp": 2, "selected_workload_hash": "different"}
        self.assertFalse(compatible_strong(base, other))

    def test_resource_scopes_and_units(self):
        samples = [
            {"monotonic_ns": 0, "allocated_cpus": 4,
             "values": {"cpuacct_usage": "1000000000", "memory_usage": "1048576"}},
            {"monotonic_ns": 1_000_000_000, "allocated_cpus": 4,
             "values": {"cpuacct_usage": "3000000000", "memory_usage": "2097152"}},
        ]
        result = cpu_samples(samples, 0, 1_000_000_000)
        self.assertEqual(result["cpu_percent_of_allocated"], 50)
        self.assertEqual(result["memory_mean_mib"], 1.5)
        result = gpu_samples([{"monotonic_ns": 1, "rows": ["GPU-abc, 100, 16000, 50"]}], 0, 2)
        self.assertEqual(result["GPU-abc"]["utilization_mean_percent"], 50)

    def test_weak_scaling_requires_matching_prefix(self):
        shared = {"scope": "final", "repeat": 1, "prefix_workload_hash": "a",
                  "config_hash": "b", "model": "m", "revision": "r", "input_tokens": 2,
                  "output_tokens": 3, "hardware_fingerprint": "v100"}
        base = dict(shared, tp=1, count=128, concurrency=4)
        other = dict(shared, tp=2, count=256, concurrency=8)
        self.assertTrue(compatible_weak(base, other))
        other["prefix_workload_hash"] = "different"
        self.assertFalse(compatible_weak(base, other))

    def test_histogram_upper_bound_not_interpolated(self):
        self.assertEqual(histogram_upper_ms([[0.01, 4], ["+Inf", 4]], 0.95), 10)
        self.assertIsNone(histogram_upper_ms([[0.01, 1], ["+Inf", 4]], 0.95))

    def test_log_cache_uses_utc_window_and_rejects_boundaries(self):
        start = int(datetime(2026, 12, 14, 16, 0, 0, tzinfo=timezone.utc).timestamp() * 1e9)
        lines = "\n".join(
            f"INFO 12-14 16:00:{s:02d} [metrics.py:398] Running: 4 reqs, GPU KV cache usage: {v}%."
            for s, v in [(0, 1), (5, 2), (10, 4), (15, 8)]
        )
        result = engine_log_cache(lines, start + 1, start + 15_000_000_000, 10)
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["mean_percent"], 3)
        self.assertEqual(result["sampled_peak_percent"], 4)
        with self.assertRaises(ValueError):
            engine_log_cache(lines, start, start + 1, 200_000_000)

    def test_smoke_data_never_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cell = root / "run"
            cell.mkdir()
            status = {"status": "raw_complete", "scope": "smoke", "tp": 1, "start_ns": 0,
                      "end_ns": 30_000_000_000, "engine_itl_validated": True,
                      "engine_itl_bucket_counts": [[0.01, 1], ["+Inf", 1]]}
            (cell / "status.json").write_text(json.dumps(status))
            samples = [{"kind": "engine", "monotonic_ns": i * 1_000_000_000,
                        "metrics": {"vllm:gpu_cache_usage_perc": 0.5}} for i in range(30)]
            (cell / "telemetry.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
            (cell / "cpu-memory.jsonl").write_text("")
            (cell / "gpu.jsonl").write_text("")
            (cell / "requests.jsonl").write_text("")
            result = analyse_tree(root, root / "analysis")
            self.assertEqual(result["accepted"], 0)
            self.assertFalse((root / "analysis" / "throughput.svg").exists())
