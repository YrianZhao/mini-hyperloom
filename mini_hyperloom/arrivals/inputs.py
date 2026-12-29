"""Disjoint six-digit tickets for two sweep orders and two held-out checks."""

import random
from functools import lru_cache

from ..quant.workloads import N, fingerprint, route_case

COUNTS = {"warm": 16, "fit1": 64, "fit2": 64, "test1": 96, "test2": 96}


@lru_cache(None)
def prompts():
    # Draw IDs only from the complement of all three original ticket banks.
    # A rejection sampler avoids building the nearly million-element set.
    forbidden = set(
        random.Random(721125).sample(
            range(100000, 1000000), 4 * sum(row["route"] for row in N.values())
        )
    )
    numbers = random.Random(428261)

    def stream():
        while True:
            val = numbers.randrange(100000, 1000000)
            if val not in forbidden:
                forbidden.add(val)
                yield val

    ids = stream()
    banks = {}
    for i, (part, n) in enumerate(COUNTS.items()):
        rng = random.Random(740119 + i)
        cases = [route_case(idx, ids, rng) for idx in range(n)]
        rng.shuffle(cases)
        banks[part] = cases
    return banks


def encode(folder):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    return {
        k: [
            item.ids
            for item in tokenizer.encode_batch(
                [q["text"] for q in cases], add_special_tokens=False
            )
        ]
        for k, cases in prompts().items()
    }


def receipt(data):
    return {k: fingerprint(v) for k, v in data.items()}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    print(
        json.dumps(
            receipt(encode(cli.parse_args().checkpoint)), indent=2, sort_keys=True
        )
    )
