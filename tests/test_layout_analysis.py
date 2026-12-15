import copy
import unittest

from llm_bench.layout_analysis import compare_layout


class LayoutAnalysisTests(unittest.TestCase):
    def setUp(self):
        common = dict(scope="final", reviewed=True, gpu_count=2, allocated_cpus=14,
                      warmup_per_replica=16, engine_itl_validated=True, completed=1024, count=1024,
                      repeat=1, concurrency=32, selected_workload_hash="hash", config_hash="config",
                      model="model", revision="revision", input_tokens=512, output_tokens=128,
                      output_tokens_generated=1024 * 128, hardware_fingerprint="fixture")
        self.control = dict(common, layout="tp2", duration_s=100, ttft_p95_ms=500)
        self.replicas = dict(common, layout="two-tp1-replicas", duration_s=80, ttft_p95_ms=600,
                             replica_request_counts=[512, 512], replica_completed_counts=[512, 512])

    def test_matched_comparison(self):
        result = compare_layout(self.control, self.replicas)
        self.assertEqual(result["elapsed_speedup"], 1.25)
        self.assertEqual(result["replicas_tokens_s_per_gpu"], 819.2)
        self.assertEqual(result["replicas_ttft_p95_ms"], 600)

    def test_rejects_mismatches_and_partial_results(self):
        variants = [("config_hash", "different"), ("selected_workload_hash", "different"),
                    ("hardware_fingerprint", "different"), ("allocated_cpus", 7),
                    ("warmup_per_replica", 4), ("scope", "pilot"), ("reviewed", False),
                    ("engine_itl_validated", False), ("completed", 1023),
                    ("output_tokens_generated", 0), ("replica_request_counts", [513, 511]),
                    ("replica_completed_counts", [512, 511]), ("duration_s", float("nan"))]
        for key, value in variants:
            replica = copy.deepcopy(self.replicas)
            replica[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_layout(self.control, replica)
