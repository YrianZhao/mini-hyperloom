"""Read only safetensors metadata after file verification. Never load a GPU or tensor."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from ..scale.models import identity
from .models import PROFILES, verify_weights, weight_bytes

WIDTH = {"F16": 2, "BF16": 2, "I32": 4}
EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
PROJECTION = re.compile(
    r"model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)|mlp\.(?:gate|up|down))_proj\."
    r"(?:qweight|weight)$"
)


def describe(f):
    n = int.from_bytes(f.read(8), "little")
    if not 2 <= n <= 100_000_000:
        raise ValueError("bad safetensors header length")
    header = f.read(n)
    if len(header) != n:
        raise ValueError("short header")
    tensors = json.loads(header)
    tensors.pop("__metadata__", None)
    entries = {}
    offset = 0
    for name, t in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"]):
        start, stop = t["data_offsets"]
        shape = t["shape"]
        dtype = t["dtype"]
        if (
            dtype not in WIDTH
            or not shape
            or any(type(v) is not int or v <= 0 for v in shape)
            or type(start) is not int
            or type(stop) is not int
            or start != offset
            or stop - start != math.prod(shape) * WIDTH[dtype]
        ):
            raise ValueError("incorrect dtype, shape or offsets")
        entries[name] = (dtype, stop - start)
        offset = stop
    if not entries or f.seek(0, 2) != 8 + n + offset:
        raise ValueError("tensor data length mismatch")
    return {
        "bytes": 8 + n,
        "sha256": hashlib.sha256(header).hexdigest(),
        "count": len(entries),
    }, entries


def inspect(folder, key):
    snapshot = verify_weights(key, folder)
    headers = {}
    owners = {}
    sizes = Counter()
    counts = Counter()
    for name in sorted(snapshot):
        if not name.endswith(".safetensors"):
            continue
        with (folder / name).open("rb") as f:
            headers[name], entries = describe(f)
        for field, (dtype, nbytes) in entries.items():
            if field in owners:
                raise ValueError("duplicate tensor across shards")
            owners[field] = name
            if field in (EMBED, HEAD):
                group = field
            elif PROJECTION.fullmatch(field):
                group = "projection." + field.rsplit(".", 1)[-1]
            else:
                group = field.rsplit(".", 1)[-1]
            key_dtype = group + "/" + dtype
            counts[key_dtype] += 1
            sizes[key_dtype] += nbytes
    index = folder / "model.safetensors.index.json"
    if index.exists() and json.loads(index.read_text())["weight_map"] != owners:
        raise ValueError("shard index and tensor owners differ")
    cfg = json.loads((folder / "config.json").read_text())
    receipt = {
        "key": key,
        "revision": PROFILES[key]["revision"],
        "tie_embeddings": cfg["tie_word_embeddings"],
        "vocab_size": cfg["vocab_size"],
        "headers": headers,
        "sizes": dict(sizes),
        "counts": dict(counts),
    }
    if snapshot != identity(folder):
        raise ValueError("weight files changed during inspection")
    validate(key, receipt)
    return receipt


def validate(key, receipt):
    m = PROFILES[key]
    h, s, c = (receipt[k] for k in ("headers", "sizes", "counts"))
    if (
        receipt["key"] != key
        or receipt["revision"] != m["revision"]
        or type(receipt["tie_embeddings"]) is not bool
        or type(receipt["vocab_size"]) is not int
        or receipt["vocab_size"] <= 0
        or set(h) != {x for x in m["files"] if x.endswith(".safetensors")}
        or not s
        or set(s) != set(c)
        or any(type(v) is not int or v <= 0 for v in [*s.values(), *c.values()])
        or any(
            type(v["bytes"]) is not int
            or not 10 <= v["bytes"] < m["files"][k]["bytes"]
            or type(v["count"]) is not int
            or v["count"] <= 0
            or not re.fullmatch("[0-9a-f]{64}", v["sha256"])
            for k, v in h.items()
        )
        or sum(v["count"] for v in h.values()) != sum(c.values())
        or sum(v["bytes"] for v in h.values()) + sum(s.values()) != weight_bytes(key)
    ):
        raise ValueError("file totals or model identity changed")
    dtype = "F16" if m["method"] else "BF16"
    embedding = m["hidden_size"] * receipt["vocab_size"] * 2
    head = s.get(HEAD + "/" + dtype, 0)
    main = "projection.qweight/I32" if m["method"] else "projection.weight/BF16"
    scale = s.get("scales/F16", 0)
    width = m["bits"]
    matrix_elements = s.get(main, 0) * 8 // width
    if (
        s.get(EMBED + "/" + dtype) != embedding
        or head not in (0, embedding)
        or (not head and not receipt["tie_embeddings"])
        or c.get(main) != m["layers"] * 7
        or (
            m["method"]
            and (
                scale * m["group_size"] != matrix_elements * 2
                or s.get("qzeros/I32", 0) * 8 != width * (scale // 2)
            )
        )
        or (not m["method"] and scale)
    ):
        raise ValueError("unexplained embedding, head or quantization layout")
    totals = {
        "safetensors": weight_bytes(key),
        "headers": sum(v["bytes"] for v in h.values()),
        "projections": s[main],
        "group_data": scale + s.get("qzeros/I32", 0) + s.get("g_idx/I32", 0),
        "embedding": embedding,
        "output_head": head,
        "other": sum(v for k, v in s.items() if k.startswith(("weight/", "bias/"))),
    }
    raw = totals["other"] + embedding + head
    if (
        sum(totals.values()) != 2 * weight_bytes(key)
        or matrix_elements + raw // 2 != m["parameters"]
    ):
        raise ValueError("unclassified storage or parameter count mismatch")
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=PROFILES)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    o = p.parse_args()
    result = inspect(o.folder, o.key)
    with o.out.open("x") as fh:
        print(json.dumps(result, sort_keys=True, indent=2), file=fh)
    print(o.key, validate(o.key, result))
