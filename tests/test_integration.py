import argparse
import asyncio
import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_bench.workload import digest


@unittest.skipUnless(importlib.util.find_spec("aiohttp"), "aiohttp not installed")
class MockServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from aiohttp import web

        self.web = web
        self.count = 0
        self.active_streams = 0
        self.scraped_at_full_load = asyncio.Event()
        app = web.Application()

        async def models(_request):
            return web.json_response({"data": [{"id": "bench-model"}]})

        async def metrics(_request):
            if self.active_streams == 2:
                self.scraped_at_full_load.set()
            return web.Response(text=(
                f'vllm:inter_token_latency_seconds_bucket{{le="1",model="x"}} {self.count}\n'
                f'vllm:inter_token_latency_seconds_bucket{{le="+Inf",model="x"}} {self.count}\n'
                'vllm:gpu_cache_usage_perc{model="x"} 0.25\n'
            ))

        async def completion(request):
            body = await request.json()
            if body["prompt"] == [99, 99]:
                await asyncio.sleep(0.2)
                return web.Response()
            if body["prompt"] == [98, 98]:
                return web.Response(status=500, text="fixture failure")
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            if body["prompt"] in ([1, 2], [3, 4]):
                # Both streaming connections stay open until the metrics request arrives.
                self.active_streams += 1
                try:
                    await asyncio.wait_for(self.scraped_at_full_load.wait(), timeout=2)
                finally:
                    self.active_streams -= 1
            for token in [11, 12]:
                frame = json.dumps({"choices": [{"token_ids": [token]}]})
                await response.write(("data: " + frame + "\n\n").encode())
            self.count += 1
            usage = {"prompt_tokens": len(body["prompt"]), "completion_tokens": 2}
            await response.write(b'data: {"choices":[{"finish_reason":"length"}]}\n\n')
            await response.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n").encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app.router.add_get("/v1/models", models)
        app.router.add_get("/metrics", metrics)
        app.router.add_post("/v1/completions", completion)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        await self.runner.cleanup()

    async def test_real_http_fixture(self):
        from llm_bench.campaign import run_cell

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            revision = "a" * 40
            model_path = root / revision
            model_path.mkdir()
            cfg = {"model": {"name": "fixture", "alias": "bench-model", "path": str(model_path)},
                   "workload": {"input_tokens": 2, "output_tokens": 2, "request_timeout_seconds": 5,
                                "requests": 2, "weak_requests": 1, "warmup_requests": 1},
                   "telemetry": {"interval_seconds": 0.05, "gpu_interval_seconds": 0.1}}
            def manifest(path, ids):
                rows = [{"request_id": i, "prompt_ids": pair, "prompt_hash": digest(pair)}
                        for i, pair in enumerate(ids)]
                data = {"model": "fixture", "revision": revision, "input_tokens": 2,
                        "output_tokens": 2, "rows": rows}
                data["manifest_hash"] = digest(data)
                path.write_text(json.dumps(data))
            measured, warm = root / "measured.json", root / "warm.json"
            manifest(measured, [[1, 2], [3, 4], [7, 8]])
            manifest(warm, [[5, 6]])
            args = argparse.Namespace(url=f"http://127.0.0.1:{self.port}", manifest=str(measured),
                                      warmup_manifest=str(warm), output=str(root / "output"),
                                      tp=1, scope="smoke", repeat=1, count=2, concurrency=2)
            self.assertEqual(await run_cell(cfg, args), 0)
            result = json.loads((root / "output/status.json").read_text())
            self.assertEqual(result["status"], "raw_complete")
            self.assertEqual(result["completed"], 2)
            self.assertEqual(result["output_tokens"], 2)
            self.assertEqual(result["output_tokens_generated"], 4)
            self.assertTrue(result["engine_itl_validated"])
            self.assertTrue(self.scraped_at_full_load.is_set())
            self.assertEqual(result["weak_baseline_count"], 1)
            self.assertEqual(result["prefix_workload_hash"], digest([digest([1, 2])]))
            self.assertEqual(result["warmup_manifest_hash"], json.loads(warm.read_text())["manifest_hash"])
            self.assertEqual(result["warmup_count"], 1)
            self.assertTrue(result["node"])
            records = [json.loads(line) for line in (root / "output/requests.jsonl").read_text().splitlines()]
            self.assertEqual([r["request_id"] for r in records], [0, 1])
            self.assertEqual([r["prompt_hash"] for r in records], [digest([1, 2]), digest([3, 4])])

    async def test_large_queue_respects_concurrency(self):
        from llm_bench.client import run_requests

        active = 0
        peak = 0

        async def fake_request(_session, _url, _alias, row, _output_tokens):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            return {"request_id": row["request_id"], "terminal_ns": time.monotonic_ns(),
                    "status": "ok"}

        rows = [{"request_id": i} for i in range(1024)]
        with patch("llm_bench.client.one_request", side_effect=fake_request):
            start, end, result = await run_requests(None, "http://localhost", "model", rows, 128, 64)
        self.assertEqual(peak, 64)
        self.assertLessEqual(peak, 64)
        self.assertGreater(end, start)
        self.assertEqual([r["request_id"] for r in result], list(range(1024)))
        self.assertTrue(all(r["status"] == "ok" for r in result))

    async def test_timeout_and_http_failure(self):
        import aiohttp
        from llm_bench.client import one_request

        base = f"http://127.0.0.1:{self.port}"
        timeout = aiohttp.ClientTimeout(total=0.05)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            row = {"request_id": 1, "prompt_ids": [99, 99], "prompt_hash": "fixture"}
            result = await one_request(session, base, "bench-model", row, 2)
            self.assertEqual(result["status"], "failed")
            self.assertIn("Timeout", result["error"])
        async with aiohttp.ClientSession() as session:
            row = {"request_id": 2, "prompt_ids": [98, 98], "prompt_hash": "fixture"}
            result = await one_request(session, base, "bench-model", row, 2)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["http_status"], 500)
