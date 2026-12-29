"""Layout contract and small CPU oracles. No third-party dependency in offline replays."""

from __future__ import annotations

from ..quant.models import PROFILES

SUPPORTED = {"32-awq": 27648, "72-awq": 29696}
MODULE_SHA = "b0106202a6ef8e3aefc54143aa81af9c487c62f030ef096342888d505130945a"
ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def shapes(key):
    m = PROFILES[key]
    hidden = m["hidden_size"]
    kv = m["kv_heads"] * m["head_size"]
    mid = SUPPORTED[key]
    return {
        "qkv": (hidden, hidden + 2 * kv),
        "out": (hidden, hidden),
        "gate_up": (hidden, 2 * mid),
        "down": (mid, hidden),
    }


def matrix_count(key):
    return PROFILES[key]["layers"] * len(shapes(key))


def receipt_shapes(key):
    return {f"{k}x{n}": PROFILES[key]["layers"] for k, n in shapes(key).values()}


def packed_bytes(key):
    """The Q weights and packed zero points transformed by the new loader."""
    return PROFILES[key]["layers"] * sum(
        (k + k // 128) * n // 2 for k, n in shapes(key).values()
    )


def word(values):
    if len(values) != 8 or any(type(x) is not int or not 0 <= x < 16 for x in values):
        raise ValueError("expected eight unsigned 4-bit fields")
    return sum(v << (4 * i) for i, v in enumerate(values))


def awq_word(values):
    return word(values[::2] + values[1::2])


def read_word(x):
    return [(x >> (j * 4)) & 15 for j in ORDER]


def tile_reference(packed):
    """An 8x8 reference. List entries are independent of device endian conventions."""
    if len(packed) != 8:
        raise ValueError("expected a full tile")
    return [word(list(row)) for row in zip(*(read_word(v) for v in packed))]


def checked_module():
    from pathlib import Path

    from vllm.model_executor.layers.quantization import awq_marlin

    from ..spec import file_hash

    if (
        file_hash(Path(awq_marlin.__file__)) != MODULE_SHA
        or tuple(awq_marlin._REVERSE_AWQ_PACK_ORDER) != ORDER
    ):
        raise RuntimeError("untested vLLM conversion layout")
    return awq_marlin
