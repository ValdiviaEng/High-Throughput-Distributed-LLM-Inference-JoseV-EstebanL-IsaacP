import unittest

from llm_bench.launch_config import launch_options


class LaunchConfigTests(unittest.TestCase):
    def setUp(self):
        self.model = {"path": "/tmp/model", "alias": "bench-model", "max_model_len": 2048,
                      "dtype": "half", "gpu_memory_utilization": 0.85,
                      "max_num_seqs": 64, "max_num_batched_tokens": 4096}

    def test_default_and_explicit_variants(self):
        self.assertEqual(launch_options(self.model, "/tmp/model"), (4096, "--no-enable-prefix-caching", 64))
        self.model.update(max_num_batched_tokens=8192, enable_prefix_caching=True, max_num_seqs=256)
        self.assertEqual(launch_options(self.model, "/tmp/model"), (8192, "--enable-prefix-caching", 256))

    def test_invalid_configuration_fails(self):
        for key, value in [("max_num_batched_tokens", 0), ("max_num_batched_tokens", True),
                           ("max_num_batched_tokens", 1024), ("max_num_seqs", 0),
                           ("max_num_seqs", 2048), ("max_num_seqs", True), ("max_num_seqs", "64"),
                           ("enable_prefix_caching", "false"), ("dtype", "float32")]:
            model = dict(self.model, **{key: value})
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                launch_options(model, "/tmp/model")
        with self.assertRaises(ValueError):
            launch_options(self.model, "/tmp/other-model")
