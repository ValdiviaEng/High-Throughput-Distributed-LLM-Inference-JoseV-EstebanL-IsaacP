import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ReplicaLauncherTests(unittest.TestCase):
    def test_partial_startup_waits_for_first_server_and_its_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake = root / "bin"
            fake.mkdir()
            wrapper = fake / "python"
            wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
            wrapper.chmod(0o755)
            venv = root / "venv/bin"
            venv.mkdir(parents=True)
            (venv / "activate").write_text("# mock environment\n")
            model = root / ("a" * 40)
            model.mkdir()
            pid_file = root / "started-pids"
            scripts = {
                "module": "#!/bin/bash\nexit 0\n",
                "nvidia-smi": (
                    "#!/bin/bash\n"
                    "if [[ \"$*\" == *'--query-gpu=uuid'* ]]; then printf 'GPU-0\\nGPU-1\\n'; "
                    "elif [[ \"$*\" == *'--query-gpu=index,uuid '* ]]; then printf '0, GPU-0\\n1, GPU-1\\n'; "
                    "elif [[ \"$*\" == *'--query-gpu=index'* ]]; then printf '0, GPU-0, 0000:01:00.0\\n1, GPU-1, 0000:02:00.0\\n'; "
                    "else printf 'mock GPU inventory\\n'; fi\n"
                ),
                "curl": "#!/bin/bash\nexit 1\n",
                "vllm": (
                    "#!/bin/bash\n"
                    "printf '%s\\n' \"$$\" >> \"$REPLICA_TEST_PID_FILE\"\n"
                    "if [[ \"$CUDA_VISIBLE_DEVICES\" == 1 ]]; then sleep 0.2; exit 23; fi\n"
                    # Model a worker that outlives its server during teardown.
                    "(trap '' TERM; exec sleep 2) &\n"
                    "trap 'exit 0' TERM\n"
                    "while :; do sleep 0.1; done\n"
                ),
            }
            for name, body in scripts.items():
                file = fake / name
                file.write_text(body)
                file.chmod(0o755)
            env = dict(os.environ, PATH=str(fake) + os.pathsep + os.environ["PATH"],
                       BENCH_VENV=str(root / "venv"), MODEL_DIR=str(model), RUN_PARENT=str(root),
                       MANIFEST=str(root / "measured.json"), WARMUP_MANIFEST=str(root / "warmup.json"),
                       CONCURRENCY="2", REQUESTS="2", REPEAT="1", SCOPE="pilot",
                       SLURM_JOB_ID="9876543", REPLICA_TEST_PID_FILE=str(pid_file),
                       CUDA_VISIBLE_DEVICES="0,1")
            env.pop("BASH_ENV", None)
            env.pop("BASH_FUNC_module%%", None)
            result = subprocess.run(["bash", "slurm/serve-replicas.sh"], cwd=ROOT, env=env,
                                    capture_output=True, text=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("A server exited", result.stderr)
            pids = [int(x) for x in pid_file.read_text().splitlines()]
            self.assertEqual(len(pids), 2)
            for pid in pids:
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)
            cleanup = root / "job-9876543-replicas2-c2-r1/post-cleanup-groups.txt"
            self.assertEqual(len(cleanup.read_text().splitlines()), 2)
            self.assertTrue(all(line.endswith("=absent") for line in cleanup.read_text().splitlines()))


if __name__ == "__main__":
    unittest.main()
