import asyncio
import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("aiohttp"), "aiohttp not installed")
class MultiClientTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from aiohttp import web

        self.runners = []
        self.urls = []
        self.active = 0
        self.peak = 0
        self.requests = [[], []]
        self.counts = [0, 0]
        self.bad_histogram_replica = None

        for replica in range(2):
            app = web.Application()

            async def completion(request, replica=replica):
                body = await request.json()
                prompt = body["prompt"]
                self.requests[replica].append(prompt[0])
                self.active += 1
                self.peak = max(self.peak, self.active)
                try:
                    await asyncio.sleep(0.01)
                    if prompt[0] == 3:
                        return web.Response(status=500, text="failure")
                    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                    await response.prepare(request)
                    if prompt[0] == 5:
                        await response.write(b'data: {"choices":[{"token_ids":[11]}]}')
                        return response
                    self.counts[replica] += 1
                    for token in (11, 12):
                        await response.write(("data: " + json.dumps(
                            {"choices": [{"token_ids": [token]}]}) + "\n\n").encode())
                    await response.write(b'data: {"choices":[{"finish_reason":"length"}]}\n\n')
                    usage = {"prompt_tokens": 2, "completion_tokens": 2}
                    await response.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n").encode())
                    await response.write(b"data: [DONE]\n\n")
                    return response
                finally:
                    self.active -= 1

            app.router.add_post("/v1/completions", completion)

            async def models(_request):
                return web.json_response({"data": [{"id": "bench-model"}]})

            async def metrics(_request, replica=replica):
                bucket = "0.02" if replica == self.bad_histogram_replica else "0.01"
                return web.Response(text=(
                    f'vllm:inter_token_latency_seconds_bucket{{le="{bucket}",model="x"}} {self.counts[replica]}\n'
                    f'vllm:inter_token_latency_seconds_bucket{{le="+Inf",model="x"}} {self.counts[replica]}\n'
                    'vllm:cache_config_info{block_size="16",num_gpu_blocks="10"} 1.0\n'))

            app.router.add_get("/v1/models", models)
            app.router.add_get("/metrics", metrics)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            self.runners.append(runner)
            self.urls.append(f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}")

    async def asyncTearDown(self):
        for runner in self.runners:
            await runner.cleanup()

    async def test_round_robin_global_limit_and_failures(self):
        import aiohttp
        from llm_bench.client import run_requests_multi

        rows = [{"request_id": i, "prompt_ids": [i, i], "prompt_hash": str(i)} for i in range(8)]
        async with aiohttp.ClientSession() as session:
            start, end, results = await run_requests_multi(session, self.urls, "bench-model", rows, 2, 3)
        self.assertGreater(end, start)
        self.assertLessEqual(self.peak, 3)
        self.assertEqual([sorted(requests) for requests in self.requests], [[0, 2, 4, 6], [1, 3, 5, 7]])
        self.assertEqual([r["request_id"] for r in results], list(range(8)))
        self.assertEqual([r["replica_index"] for r in results], [i % 2 for i in range(8)])
        self.assertEqual([r["request_id"] for r in results if r["status"] == "failed"], [3, 5])
        self.assertEqual(len([r for r in results if r["status"] == "ok"]), 6)
        self.assertEqual(results[3]["http_status"], 500)
        self.assertIn("truncated", results[5]["error"])
        self.assertTrue(all(r["actual_output_tokens"] == 2 for r in results if r["status"] == "ok"))

    async def test_rejects_bad_endpoints_and_concurrency(self):
        from llm_bench.client import run_requests_multi

        for urls, concurrency in [([], 1), ([self.urls[0], self.urls[0]], 1),
                                  (["https://example.com"], 1), (self.urls, 0)]:
            with self.subTest(urls=urls, concurrency=concurrency), self.assertRaises(ValueError):
                await run_requests_multi(None, urls, "bench-model", [], 2, concurrency)

    async def test_replica_campaign_keeps_raw_evidence_separate(self):
        from llm_bench.replica_campaign import run_replica_cell
        from llm_bench.workload import digest

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            revision = "a" * 40
            model_path = root / revision
            model_path.mkdir()
            cfg = {"model": {"name": "fixture", "alias": "bench-model", "path": str(model_path)},
                   "workload": {"input_tokens": 2, "output_tokens": 2, "request_timeout_seconds": 5},
                   "telemetry": {"interval_seconds": 0.05, "gpu_interval_seconds": 0.1}}

            def write_manifest(path, first_ids):
                rows = [{"request_id": i, "prompt_ids": [n, n], "prompt_hash": digest([n, n])}
                        for i, n in enumerate(first_ids)]
                data = {"model": "fixture", "revision": revision, "input_tokens": 2,
                        "output_tokens": 2, "rows": rows}
                data["manifest_hash"] = digest(data)
                path.write_text(json.dumps(data))

            measured, warmup = root / "measured.json", root / "warmup.json"
            write_manifest(measured, [10, 11, 12, 13])
            write_manifest(warmup, [20, 21])
            args = argparse.Namespace(urls=self.urls, manifest=str(measured), warmup_manifest=str(warmup),
                                      output=str(root / "output"), scope="pilot", repeat=1,
                                      count=4, concurrency=2)
            self.assertEqual(await run_replica_cell(cfg, args), 0)
            result = json.loads((root / "output/replica-status.json").read_text())
            self.assertEqual(result["status"], "raw_complete")
            self.assertEqual(result["replica_request_counts"], [2, 2])
            self.assertEqual(result["replica_completed_counts"], [2, 2])
            self.assertEqual(result["replica_itl_sample_counts"], [2, 2])
            self.assertEqual(result["engine_itl_bucket_counts"], [[0.01, 4], ["+Inf", 4]])
            self.assertTrue(result["engine_itl_validated"])
            self.assertEqual([x["capacity_tokens"] for x in result["replica_kv_capacity"]], [160, 160])
            self.assertFalse((root / "output/status.json").exists())

    async def test_replica_campaign_rejects_mismatched_histogram(self):
        from llm_bench.replica_campaign import run_replica_cell
        from llm_bench.workload import digest

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            revision = "a" * 40
            model_path = root / revision
            model_path.mkdir()
            cfg = {"model": {"name": "fixture", "alias": "bench-model", "path": str(model_path)},
                   "workload": {"input_tokens": 2, "output_tokens": 2, "request_timeout_seconds": 5},
                   "telemetry": {"interval_seconds": 0.05, "gpu_interval_seconds": 0.1}}
            def write_manifest(path, first_ids):
                rows = [{"request_id": i, "prompt_ids": [n, n], "prompt_hash": digest([n, n])}
                        for i, n in enumerate(first_ids)]
                data = {"model": "fixture", "revision": revision, "input_tokens": 2,
                        "output_tokens": 2, "rows": rows}
                data["manifest_hash"] = digest(data)
                path.write_text(json.dumps(data))
            measured, warmup = root / "measured.json", root / "warmup.json"
            write_manifest(measured, [10, 11])
            write_manifest(warmup, [20])
            args = argparse.Namespace(urls=self.urls, manifest=str(measured), warmup_manifest=str(warmup),
                                      output=str(root / "output"), scope="pilot", repeat=1,
                                      count=2, concurrency=2)
            self.bad_histogram_replica = 1
            self.assertEqual(await run_replica_cell(cfg, args), 0)
            result = json.loads((root / "output/replica-status.json").read_text())
            self.assertEqual(result["status"], "raw_complete")
            self.assertFalse(result["engine_itl_validated"])
            self.assertIn("bounds differ", result["engine_itl_error"])
            self.assertNotIn("engine_itl_bucket_counts", result)

    async def test_replica_campaign_records_failed_request_without_retry(self):
        from llm_bench.replica_campaign import run_replica_cell
        from llm_bench.workload import digest

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            revision = "a" * 40
            model_path = root / revision
            model_path.mkdir()
            cfg = {"model": {"name": "fixture", "alias": "bench-model", "path": str(model_path)},
                   "workload": {"input_tokens": 2, "output_tokens": 2, "request_timeout_seconds": 5},
                   "telemetry": {"interval_seconds": 0.05, "gpu_interval_seconds": 0.1}}
            def write_manifest(path, first_ids):
                rows = [{"request_id": i, "prompt_ids": [n, n], "prompt_hash": digest([n, n])}
                        for i, n in enumerate(first_ids)]
                data = {"model": "fixture", "revision": revision, "input_tokens": 2,
                        "output_tokens": 2, "rows": rows}
                data["manifest_hash"] = digest(data)
                path.write_text(json.dumps(data))
            measured, warmup = root / "measured.json", root / "warmup.json"
            write_manifest(measured, [10, 3])
            write_manifest(warmup, [20])
            args = argparse.Namespace(urls=self.urls, manifest=str(measured), warmup_manifest=str(warmup),
                                      output=str(root / "output"), scope="pilot", repeat=1,
                                      count=2, concurrency=2)
            self.assertEqual(await run_replica_cell(cfg, args), 1)
            result = json.loads((root / "output/replica-status.json").read_text())
            requests = [json.loads(line) for line in (root / "output/requests.jsonl").read_text().splitlines()]
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["completed"], 1)
            self.assertEqual(result["replica_request_counts"], [1, 1])
            self.assertEqual(result["replica_completed_counts"], [1, 0])
            self.assertEqual(requests[1]["status"], "failed")
            self.assertEqual(self.requests[1].count(3), 1)


if __name__ == "__main__":
    unittest.main()
