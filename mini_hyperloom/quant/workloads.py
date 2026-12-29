"""Deterministic, bilingual, automatically checkable inputs, with no model downloads."""

from __future__ import annotations

import random
from functools import lru_cache

from ..serving.protocol import inputs
from ..spec import digest

# The pilot and validation banks use different IDs. Validation uses the same
# task family and is therefore evidence of repeatability, not domain transfer.
N = {
    "warm": {"serial": 2, "batch": 8, "route": 16, "stock": 8},
    "pilot": {"serial": 16, "batch": 64, "route": 128, "stock": 64},
    "hold": {"batch": 128, "route": 256, "stock": 128},
}
LIMITS = {"serial": 1, "batch": 8, "route": 8, "stock": 8}
FIXED = ("serial", "batch")
REGEX = r"[0-9]{1,8}"


def chat(prompt):
    # Explicit template, emitted once. No per-checkpoint hidden system message.
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
    )


def route_case(i, ids, rng):
    zh = i % 2 == 0
    multi = bool((i // 2) % 2)
    # Four equally likely slots. An unrelated row shares the same status.
    slot = (i // 4) % 4
    target, *others = [str(next(ids)) for _ in range(4)]
    a, b = rng.sample(
        ("Kite", "Echo", "Raven", "Cedar", "Lotus", "Oak", "Pine", "Snow"), 2
    )
    if zh:
        active, stale = "待处理", "已结案"
        instruction = (
            (f"当前值班组为 {a}。请找出当前值班组唯一待处理的工单号，只输出编号数字。")
            if multi
            else "请找出唯一待处理的工单号，只输出编号数字。"
        )
    else:
        active, stale = "pending", "closed"
        instruction = (
            (
                f"Team {a} is on duty. Return only the digits of the one pending ticket "
                "for the team on duty."
            )
            if multi
            else "Return only the digits of the one pending ticket."
        )
    rows = [
        (b, active if multi else stale, others[0]),
        (a, stale, others[1]),
        (b, stale, others[2]),
    ]
    rng.shuffle(rows)
    rows.insert(slot, (a, active, target))
    body = "\n".join(f"{team} | {state} | {number}" for team, state, number in rows)
    return {
        "text": chat(instruction + "\n" + body),
        "target": target,
        "lang": "zh" if zh else "en",
        "kind": "team" if multi else "single",
        "slot": slot,
    }


def stock_case(i, rng):
    # A separate diagnostic, deliberately no chain of examples or explanations.
    # Six-digit balances, outflows and replenishments. Do not use to choose a model.
    zh = i % 2 == 0
    a = rng.randrange(400000, 800000)
    b, c = rng.randrange(11000, 99999), rng.randrange(11000, 99999)
    plus = bool((i // 2) % 2)
    if zh:
        op = "入库" if plus else "再次出库"
        prompt = (
            f"仓库原有 {a} 件，先出库 {b} 件，然后{op} {c} 件。剩余多少件？只输出数字。"
        )
    else:
        op = "receives" if plus else "ships"
        prompt = (
            f"A warehouse starts with {a} items, ships {b} items, then {op} {c} items. "
            "How many remain? Return only the digits."
        )
    return {
        "text": chat(prompt),
        "target": str(a - b + (c if plus else -c)),
        "lang": "zh" if zh else "en",
        "kind": "return" if plus else "ship",
    }


@lru_cache(None)
def bank(split, load):
    n = N[split][load]
    if load in FIXED:
        if split == "hold":
            rng = random.Random(729571)
            return [[rng.randrange(1000, 16000) for _ in range(128)] for _ in range(n)]
        return inputs("c8", split == "warm")[:n]
    rng = random.Random({"warm": 13657, "pilot": 50312, "hold": 92281}[split])
    if load == "route":
        # Completely disjoint random IDs, same range and same length in each bank.
        ids = random.Random(721125).sample(
            range(100000, 1000000), 4 * sum(row["route"] for row in N.values())
        )
        off = {
            "warm": 0,
            "pilot": N["warm"]["route"],
            "hold": N["warm"]["route"] + N["pilot"]["route"],
        }[split] * 4
        stream = iter(ids[off : off + 4 * n])
        rows = [route_case(i, stream, rng) for i in range(n)]
    else:
        rows = [stock_case(i, rng) for i in range(n)]
    rng.shuffle(rows)
    return rows


def tokens(folder, split, load):
    """CPU-only preparation for live runs. No targets are passed into the server."""
    if load in FIXED:
        return bank(split, load)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    data = [row["text"] for row in bank(split, load)]
    return [item.ids for item in tok.encode_batch(data, add_special_tokens=False)]


def input_receipt(folder):
    return {
        s: {k: fingerprint(tokens(folder, s, k)) for k in counts}
        for s, counts in N.items()
    }


def fingerprint(prompts):
    return {"ids": digest(prompts), "lengths": [len(x) for x in prompts]}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(
        description="Reproduce pinned input IDs using a verified tokenizer."
    )
    p.add_argument("model", type=Path)
    print(json.dumps(input_receipt(p.parse_args().model), indent=2))
