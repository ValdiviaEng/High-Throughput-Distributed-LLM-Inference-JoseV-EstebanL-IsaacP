"""Closed-loop streaming client; token events are never interpolated."""

import asyncio
import json
import time
from urllib.parse import urlparse


class SSEDecoder:
    def __init__(self):
        self.buffer = b""

    def feed(self, chunk):
        self.buffer += chunk
        events = []
        # Normalize complete lines, preserving a CR split across reads.
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            line = line.removesuffix(b"\r")
            if not hasattr(self, "lines"):
                self.lines = []
            if not line:
                data = [x[5:].lstrip(b" ") for x in self.lines if x.startswith(b"data:")]
                self.lines = []
                if data:
                    events.append(b"\n".join(data).decode("utf-8"))
            else:
                self.lines.append(line)
        return events

    def finish(self):
        if self.buffer or getattr(self, "lines", []):
            raise ValueError("truncated SSE event")


def extract_event(data):
    if data == "[DONE]":
        return {"done": True}
    obj = json.loads(data)
    if "error" in obj:
        raise ValueError("server returned an SSE error")
    choices = obj.get("choices") or []
    if len(choices) > 1:
        raise ValueError("multiple choices are not supported")
    choice = choices[0] if choices else {}
    ids = choice.get("token_ids") or []
    if not isinstance(ids, list) or any(type(x) is not int for x in ids):
        raise ValueError("invalid generated token IDs")
    return {"ids": ids, "usage": obj.get("usage"), "finish_reason": choice.get("finish_reason")}


async def one_request(session, base_url, alias, row, output_tokens):
    sent = time.monotonic_ns()
    result = {
        "request_id": row["request_id"], "prompt_hash": row["prompt_hash"],
        "expected_input_tokens": len(row["prompt_ids"]), "expected_output_tokens": output_tokens,
        "send_ns": sent, "events": [], "status": "failed",
    }
    body = {
        "model": alias, "prompt": row["prompt_ids"], "max_tokens": output_tokens,
        "temperature": 0, "n": 1, "stream": True, "return_token_ids": True,
        "ignore_eos": True, "add_special_tokens": False,
        "stream_options": {"include_usage": True},
    }
    done = False
    try:
        async with session.post(base_url + "/v1/completions", json=body) as response:
            result["http_status"] = response.status
            response.raise_for_status()
            decoder = SSEDecoder()
            async for chunk in response.content.iter_any():
                now = time.monotonic_ns()
                for data in decoder.feed(chunk):
                    event = extract_event(data)
                    if event.get("done"):
                        done = True
                    if event.get("ids"):
                        result["events"].append({"at_ns": now, "ids": event["ids"]})
                    if event.get("usage") is not None:
                        result["usage"] = event["usage"]
                    if event.get("finish_reason") is not None:
                        result["finish_reason"] = event["finish_reason"]
            decoder.finish()
        result["terminal_ns"] = time.monotonic_ns()
        usage = result.get("usage") or {}
        n = sum(len(e["ids"]) for e in result["events"])
        if not done or not result.get("finish_reason"):
            raise ValueError("missing terminal marker or finish reason")
        if usage.get("prompt_tokens") != len(row["prompt_ids"]):
            raise ValueError("server input token count mismatch")
        if usage.get("completion_tokens") != n or n != output_tokens:
            raise ValueError("server output token count mismatch")
        result["actual_output_tokens"] = n
        result["status"] = "ok"
    except Exception as exc:
        result["terminal_ns"] = time.monotonic_ns()
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


async def run_requests(session, base_url, alias, rows, output_tokens, concurrency):
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    queue = asyncio.Queue()
    for row in rows:
        queue.put_nowait(row)
    results = []
    start = time.monotonic_ns()

    async def worker():
        while True:
            try:
                row = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            results.append(await one_request(session, base_url, alias, row, output_tokens))
            queue.task_done()

    await asyncio.gather(*(worker() for _ in range(min(concurrency, len(rows)))))
    end = max((x["terminal_ns"] for x in results), default=time.monotonic_ns())
    return start, end, sorted(results, key=lambda x: x["request_id"])


async def run_requests_multi(session, base_urls, alias, rows, output_tokens, concurrency):
    """Route whole requests round-robin with one global concurrency limit."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    urls = []
    for url in base_urls:
        parsed = urlparse(url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("benchmark servers must be HTTP on loopback")
        urls.append(url.rstrip("/"))
    if not urls or len(set(urls)) != len(urls):
        raise ValueError("distinct benchmark servers are required")
    queue = asyncio.Queue()
    for index, row in enumerate(rows):
        queue.put_nowait((index % len(urls), row))
    results = []
    start = time.monotonic_ns()

    async def worker():
        while True:
            try:
                replica, row = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            result = await one_request(session, urls[replica], alias, row, output_tokens)
            result["replica_index"] = replica
            results.append(result)
            queue.task_done()

    await asyncio.gather(*(worker() for _ in range(min(concurrency, len(rows)))))
    end = max((x["terminal_ns"] for x in results), default=time.monotonic_ns())
    return start, end, sorted(results, key=lambda x: x["request_id"])
