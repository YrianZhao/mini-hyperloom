"""Loopback streaming client. The client, not the HTTP server, owns the clock."""

from __future__ import annotations

import asyncio
import json
import math
import re
from time import perf_counter_ns

from ..spec import digest
from .protocol import LOADS, MODEL_ALIAS, OUTPUT, cases, inputs


class Stream:
    """State machine for vLLM's single-choice completion SSE (+ final usage)."""

    def __init__(self):
        self.first = self.last = self.usage = self.finish = None
        self.done = False

    def push(self, obj, now):
        if self.done:
            raise ValueError("data after DONE")
        if obj == "[DONE]":
            self.done = True
            return
        choices = obj["choices"]
        if choices:
            if len(choices) != 1 or choices[0]["index"] != 0 or self.finish is not None:
                raise ValueError("unexpected choice or extra content")
            choice = choices[0]
            if choice["text"]:
                if self.first is None:
                    self.first = now
                self.last = now
            self.finish = choice.get("finish_reason")
        if obj.get("usage") is not None:
            if self.usage is not None:
                raise ValueError("duplicate usage")
            self.usage = obj["usage"]

    def sample(self, idx, start, end):
        if (
            not self.done
            or self.finish != "length"
            or self.usage is None
            or self.first is None
        ):
            raise ValueError(
                "truncated or empty stream, unexpected EOS or missing usage"
            )
        n = self.usage["completion_tokens"]
        if n != OUTPUT:
            raise ValueError("short completion")
        return [idx, self.usage["prompt_tokens"], n, start, self.first, self.last, end]


async def completion(session, idx, prompt, clock):
    body = {
        "model": MODEL_ALIAS,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": OUTPUT,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "add_special_tokens": False,
    }
    state = Stream()
    start = clock()
    async with session.post("/v1/completions", json=body) as response:
        response.raise_for_status()
        if response.content_type != "text/event-stream":
            raise ValueError("server did not provide SSE")
        async for line in response.content:
            now = clock()
            line = line.strip()
            if not line or line.startswith(b":"):
                continue
            if not line.startswith(b"data:"):
                raise ValueError("unsupported SSE field")
            data = line[5:].strip()
            state.push("[DONE]" if data == b"[DONE]" else json.loads(data), now)
    return state.sample(idx, start, clock())


async def quality(session, idx, case, clock):
    body = {
        "model": MODEL_ALIAS,
        "temperature": 0,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": case["prompt"]}],
    }
    async with session.post("/v1/chat/completions", json=body) as response:
        response.raise_for_status()
        obj = await response.json()
    (choice,) = obj["choices"]
    if choice["finish_reason"] not in ("length", "stop"):
        raise ValueError("failed quality request")
    return choice["message"]["content"]


async def batch(session, fn, prompts, concurrency):
    """Refill slots on completion, not in fixed waves. Failures cannot shrink the denominator."""
    remaining = enumerate(prompts)
    rows = [None] * len(prompts)
    origin = perf_counter_ns()

    def clock():
        return (perf_counter_ns() - origin) // 1000

    async def slot():
        for idx, prompt in remaining:
            rows[idx] = await fn(session, idx, prompt, clock)

    slots = [asyncio.create_task(slot()) for _ in range(concurrency)]
    try:
        await asyncio.gather(*slots)
        return rows, clock()
    finally:
        for task in slots:
            task.cancel()
        await asyncio.gather(*slots, return_exceptions=True)


def counters(text):
    """Single local server. Read histogram sum and count, never average bucket cutoffs."""
    fields = {}
    for key in ("count", "sum"):
        pattern = (
            r"^vllm:request_queue_time_seconds_" + key + r"(?:\{[^}\n]*\})?\s+(\S+)"
        )
        samples = [float(v) for v in re.findall(pattern, text, re.MULTILINE)]
        if not samples or any(not math.isfinite(x) or x < 0 for x in samples):
            raise ValueError("missing or invalid queue time histogram")
        fields[key] = sum(samples)
    if not fields["count"].is_integer():
        raise ValueError("invalid queue count")
    return [int(fields["count"]), fields["sum"]]


async def snapshot(session):
    async with session.get("/metrics") as response:
        response.raise_for_status()
        return counters(await response.text())


async def workloads(session, mode):
    names = list(LOADS) if mode == "final" else ["main"]
    results = {}
    for name in names:
        c = LOADS[name][0]
        warm_rows, _ = await batch(session, completion, inputs(name, True), c)
        before = await snapshot(session)
        prompts = inputs(name)
        rows, elapsed = await batch(session, completion, prompts, c)
        after = await snapshot(session)
        results[name] = {
            "hash": digest(prompts),
            "elapsed_us": elapsed,
            "samples": rows,
            "queue_before": before,
            "queue_after": after,
            "warm_n": len(warm_rows),
        }
    splits = ("dev", "test") if mode == "final" else ("dev",)
    answers = {}
    for split in splits:
        answers[split], _ = await batch(session, quality, cases(split), 16)
    return {"workloads": results, "answers": answers}


async def smoke(session):
    row = await completion(
        session, 0, inputs("main", True)[0], lambda: perf_counter_ns() // 1000
    )
    # A smoke run never sees held-out data and cannot be imported as a scored round.
    counts = await snapshot(session)
    reply = await quality(session, 0, cases("dev")[0], None)
    return {
        "prompt_tokens": row[1],
        "tokens": row[2],
        "queue_count": counts[0],
        "sample": reply,
    }
