"""One independent timer per planned arrival. Never replace an overdue request."""

import asyncio
from time import perf_counter_ns

from ..goodput.runner import snapshot
from ..quant.runner import numeric
from ..serving.client import batch
from ..spec import digest
from .design import SLOTS, schedule


async def at_rate(session, data, rate, *, send=numeric):
    gate = asyncio.Semaphore(SLOTS)
    origin = perf_counter_ns()

    def now():
        return (perf_counter_ns() - origin) // 1000

    async def request(i, ids):
        at = i * 1_000_000 // rate
        # Some event loops wake slightly early. Never start before the target.
        while (left := at - now()) > 0:
            await asyncio.sleep(left / 1e6)
        awake = now()
        async with gate:
            row = await send(session, i, ids, now)
        return [*row, at, awake]

    tasks = [asyncio.create_task(request(i, ids)) for i, ids in enumerate(data)]
    try:
        samples = await asyncio.gather(*tasks)
        return samples, now()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def measure(session, phase, prepared):
    key, banks, choice = prepared
    results = {}
    warm = banks["warm"]
    for split, rate in schedule(key, phase, choice):
        data = banks[split]
        await batch(session, numeric, warm, SLOTS)
        before, d0, p0 = await snapshot(session)
        samples, elapsed = await at_rate(session, data, rate)
        after, d1, p1 = await snapshot(session)
        results[f"{split}-{rate}"] = {
            "bank": split,
            "rate": rate,
            "warm_n": len(warm),
            "warm_encoded": digest(warm),
            "encoded": digest(data),
            "queue_before": before,
            "queue_after": after,
            "preemptions": [p0, p1],
            "dispatch": {k: d1[k] - d0[k] for k in d0},
            "samples": samples,
            "elapsed_us": elapsed,
        }
    return results
