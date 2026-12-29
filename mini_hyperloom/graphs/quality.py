"""Separate follow-up to a failed free-text holdout. Never send target values as grammar."""

from __future__ import annotations

import re

from ..serving.protocol import MODEL_ALIAS, cases, grade

PATTERNS = {"ticket": r"[0-9]{1,8}", "json": r'\{"id":"[0-9]{1,8}"\}'}


def questions(split):
    if split != "fresh":
        return cases(split)
    # New IDs and phrasing. Half include an unrelated account ID of the same length.
    result = []
    for i in range(32):
        target = str(57113 + 137 * i)
        note = f"Ticket {target} is pending."
        if i % 2:
            note = f"Account {89021 - 231 * i} opened ticket {target}."
        result.append(
            {
                "kind": "ticket",
                "target": target,
                "prompt": f"Output only the digits of the ticket ID in the note. Note: {note}",
            }
        )
    return result


def assess(split, outputs):
    if split != "fresh":
        return grade(split, outputs)
    items = questions(split)
    n = len(items)
    if len(outputs) != n or not all(isinstance(v, str) and v.strip() for v in outputs):
        raise ValueError("incomplete new challenge")
    strict, value = [], []
    for i, (case, reply) in enumerate(zip(items, outputs)):
        if reply.strip() != case["target"]:
            strict.append(i)
        if re.findall(r"\d+", reply) != [case["target"]]:
            value.append(i)
    return {
        "n": n,
        "strict_miss": strict,
        "value_miss": value,
        "score": 1 - len(strict) / n,
        "value_score": 1 - len(value) / n,
    }


async def structured(session, idx, item, clock):
    body = {
        "model": MODEL_ALIAS,
        "temperature": 0,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "structured_outputs": {"regex": PATTERNS[item["kind"]]},
    }
    async with session.post("/v1/chat/completions", json=body) as res:
        res.raise_for_status()
        obj = await res.json()
    (choice,) = obj["choices"]
    if choice["finish_reason"] != "stop":
        raise ValueError("incomplete constrained output")
    text = choice["message"]["content"]
    if re.fullmatch(PATTERNS[item["kind"]], text) is None:
        raise ValueError("grammar was not enforced")
    return text
