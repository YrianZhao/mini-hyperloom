"""Serial retrieval at three target positions. Never pad a prompt with arbitrary token IDs."""

from __future__ import annotations

import random
from functools import lru_cache

from .workloads import chat, fingerprint

# Each language pair sees the same layout but different document keys.
WINDOWS = (192, 1024, 2048, 4096)
LINES = {192: 7, 1024: 62, 2048: 130, 4096: 267}
ROWS = {"warm": 2, "probe": 12}
LOCATIONS = ("start", "middle", "end")


@lru_cache(None)
def cases(pool, window):
    n = ROWS[pool]
    available = LINES[window]
    # Give each document its own disjoint pool of order numbers and pickup codes.
    # Preserve both the lookup key and the target value when adding distractors.
    maximum = max(LINES.values()) + 1
    values = random.Random(1082581).sample(
        range(100000, 1000000), 2 * maximum * sum(ROWS.values())
    )
    output = []
    for i in range(n):
        off = (i if pool == "warm" else i + ROWS["warm"]) * 2 * maximum
        orders = values[off : off + available]
        codes = values[off + maximum : off + maximum + available]
        position = i // 2 % 3
        slot = (0, available // 2, available - 1)[position]
        pairs = list(zip(orders, codes))
        pairs.insert(slot, pairs.pop(0))
        intro = (
            f"下面每行依次是订单号和取件码。请找到订单 {orders[0]} 的取件码，只输出取件码数字。"
            if i % 2 == 0
            else f"Each row contains an order number and a pickup code. Return only the digits of the pickup code for order {orders[0]}."
        )
        body = "\n".join(f"{a} | {b}" for a, b in pairs)
        output.append(
            {
                "text": chat(intro + "\n" + body),
                "target": str(codes[0]),
                "slot": slot,
                "position": LOCATIONS[position],
                "lang": "zh" if i % 2 == 0 else "en",
            }
        )
    random.Random(66473 + window).shuffle(output)
    return output


def encode(folder):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    return {
        pool: {
            str(w): [
                r.ids
                for r in tok.encode_batch(
                    [q["text"] for q in cases(pool, w)], add_special_tokens=False
                )
            ]
            for w in WINDOWS
        }
        for pool in ROWS
    }


def receipt(prompts):
    return {
        pool: {w: fingerprint(batch) for w, batch in groups.items()}
        for pool, groups in prompts.items()
    }
