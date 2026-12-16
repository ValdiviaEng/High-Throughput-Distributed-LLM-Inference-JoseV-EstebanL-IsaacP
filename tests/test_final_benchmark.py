import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from llm_bench.__main__ import load_config, plan


ROOT = Path(__file__).resolve().parents[1]


class FinalBenchmarkTests(unittest.TestCase):
    def test_final_profile_plans_all_strong_and_weak_cells(self):
        cells = plan(load_config(ROOT / "configs/final-benchmark.toml"))
        actual = {(r["tp"], r["concurrency"], r["requests"], r["repeat"], r["comparison"]) for r in cells}
        expected = {(tp, 64, 2048, r, "strong") for tp in (1, 2, 4) for r in (1, 2, 3)}
        expected.update((tp, 4 * tp, 256 * tp, r, "weak")
                        for tp in (1, 2, 4) for r in (1, 2, 3))
        self.assertEqual(actual, expected)
        self.assertEqual(len(cells), len(expected))
        self.assertEqual(len(plan(load_config(ROOT / "configs/experiment.toml"))), 27)

    def test_peak_search_profiles_differ_only_in_scheduler_limits(self):
        from llm_bench.launch_config import launch_options

        names = ("peak-s64", "peak-s128", "peak-s256", "peak-s256-b8192",
                 "peak-s384-b8192", "peak-s256-b16384")
        profiles = {}
        for name in names:
            cfg = load_config(ROOT / f"configs/{name}.toml")
            cfg["model"]["path"] = "/tmp/model"
            seqs = cfg["model"]["max_num_seqs"]
            self.assertEqual(plan(cfg), [{"tp": 4, "repeat": 1, "concurrency": seqs,
                                          "requests": 2048, "comparison": "strong"}])
            self.assertEqual(launch_options(cfg["model"], "/tmp/model")[2], seqs)
            for key in ("max_num_seqs", "max_num_batched_tokens"):
                cfg["model"].pop(key)
            cfg["workload"].pop("concurrency")
            profiles[name] = cfg
        self.assertEqual(len({repr(cfg) for cfg in profiles.values()}), 1)

    def run_launcher(self, root, *, stubborn=False, unready=False):
        fake = root / "bin"
        fake.mkdir()
        venv = root / "venv/bin"
        venv.mkdir(parents=True)
        (venv / "activate").touch()
        config = root / "selected.toml"
        config.write_text((ROOT / "configs/final-benchmark.toml").read_text()
                          .replace("startup_timeout_seconds = 240", "startup_timeout_seconds = 2")
                          .replace("drain_timeout_seconds = 30", "drain_timeout_seconds = 1"))
        python = shlex.quote(sys.executable)
        scripts = {
            "module": "#!/bin/bash\nexit 0\n",
            "python": '#!/bin/bash\nif [[ "$1" == "-m" && "$2" == "llm_bench" ]]; then\n'
                      '  printf "%s\\n" "$@" > "$TEST_MARKER.args"\n  exit\nfi\n'
                      f'exec {python} "$@"\n',
            "curl": "#!/bin/bash\n[[ -f $TEST_MARKER && $TEST_UNREADY == no ]]\n",
            "nvidia-smi": "#!/bin/bash\nexit 0\n",
            "vllm": f"#!{sys.executable}\n"
                    "import os, signal\n"
                    "if os.environ['TEST_STUBBORN'] == 'yes':\n"
                    "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "open(os.environ['TEST_MARKER'], 'w').close()\n"
                    "while True:\n"
                    "    signal.pause()\n",
        }
        for name, script in scripts.items():
            path = fake / name
            path.write_text(script)
            path.chmod(0o755)
        marker = root / "ready"
        env = dict(os.environ, PATH=str(fake) + os.pathsep + os.environ["PATH"], BENCH_VENV=str(root / "venv"),
                   BENCH_CONFIG=str(config), MODEL_DIR=str(root / "model"), RUN_PARENT=str(root),
                   MANIFEST="unused", WARMUP_MANIFEST="unused", TP="4", CONCURRENCY="64", REQUESTS="1024",
                   REPEAT="1", SCOPE="smoke", SLURM_JOB_ID="9876544", TEST_MARKER=str(marker),
                   TEST_STUBBORN="yes" if stubborn else "no", TEST_UNREADY="yes" if unready else "no")
        # Lmod can supply its function via either Bash's startup file or the environment.
        env.pop("BASH_ENV", None)
        env.pop("BASH_FUNC_module%%", None)
        result = subprocess.run(["bash", "slurm/serve-cell.sh"], cwd=ROOT, env=env,
                                capture_output=True, text=True, timeout=12)
        run = root / "job-9876544-tp4-c64-r1"
        self.assertTrue((run / "config.toml").is_file(), result.stderr)
        self.assertEqual(config.read_bytes(), (run / "config.toml").read_bytes())
        return result, run, marker

    def test_launcher_uses_profile_and_records_graceful_teardown(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, run, marker = self.run_launcher(Path(tmp))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(str(run / "config.toml"), marker.with_suffix(".args").read_text().splitlines())
            self.assertIn("forced=no\nremaining=no", (run / "teardown.txt").read_text())

    def test_launcher_bounds_timeout_and_forced_teardown(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, run, marker = self.run_launcher(Path(tmp), stubborn=True, unready=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Server readiness timed out", result.stderr)
            self.assertFalse(marker.with_suffix(".args").exists())
            self.assertIn("forced=yes\nremaining=no", (run / "teardown.txt").read_text())
