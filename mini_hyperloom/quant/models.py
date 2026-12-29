"""Pinned official Qwen2.5 safetensors, with separate storage and compute types."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from ..scale.models import CATALOG, SOURCES, identity, transfer, verify_file

PROFILES = json.loads(Path(__file__).with_name("models.json").read_text())
# Load the exact five-size campaign's unquantized 14B files, casting to FP16.
PROFILES["14-fp16"] = dict(
    CATALOG["14"], hidden_size=5120, method=None, bits=16, group_size=None
)
LIMIT_MIB = {
    "0.5-awq": 8 * 1024,
    "0.5-g8": 8 * 1024,
    "14-fp16": 34 * 1024,
    "14-awq": 15 * 1024,
    "32-awq": 24 * 1024,
    "32-g4": 24 * 1024,
    "32-g8": 39 * 1024,
    "72-awq": 42 * 1024 + 512,
}


def weight_bytes(key):
    return sum(
        row["bytes"]
        for name, row in PROFILES[key]["files"].items()
        if name.endswith(".safetensors")
    )


def kv_bytes(key):
    m = PROFILES[key]
    return 2 * 2 * m["layers"] * m["kv_heads"] * m["head_size"]


def validate_config(key, config):
    m = PROFILES[key]
    expected = {
        "architectures": ["Qwen2ForCausalLM"],
        "num_hidden_layers": m["layers"],
        "hidden_size": m["hidden_size"],
        "num_key_value_heads": m["kv_heads"],
        "num_attention_heads": m["hidden_size"] // m["head_size"],
        "torch_dtype": "float16" if m["method"] else "bfloat16",
    }
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("wrong Qwen checkpoint or storage dtype")
    q = config.get("quantization_config")
    if not m["method"]:
        if q is not None:
            raise ValueError("expected original weights")
        return
    if not isinstance(q, dict) or (
        q.get("quant_method"),
        q.get("bits"),
        q.get("group_size"),
    ) != (m["method"], m["bits"], m["group_size"]):
        raise ValueError("unexpected quantization method, width or group size")
    if m["method"] == "awq" and (
        q.get("zero_point") is not True or q.get("version") != "gemm"
    ):
        raise ValueError("unsupported AWQ layout")
    if m["method"] == "gptq" and (
        q.get("sym") is not True or q.get("desc_act") is not False
    ):
        raise ValueError("unsupported GPTQ layout")


def verify_weights(key, folder):
    files = PROFILES[key]["files"]
    snapshot = identity(folder)
    if set(snapshot) != set(files):
        raise ValueError("unexpected files or unfinished download")
    for name, expected in files.items():
        verify_file(folder / name, expected)
    index = folder / "model.safetensors.index.json"
    shards = {k for k in files if k.endswith(".safetensors")}
    if index.exists():
        if set(json.loads(index.read_text())["weight_map"].values()) != shards:
            raise ValueError("unexpected shard index")
    elif shards != {"model.safetensors"}:
        raise ValueError("missing shard index")
    validate_config(key, json.loads((folder / "config.json").read_text()))
    if snapshot != identity(folder):
        raise ValueError("weights changed during verification")
    return snapshot


def fetch(key, folder, source="hf"):
    m = PROFILES[key]
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink():
        raise ValueError("use a private regular directory")
    revision = m["revision"] if source == "hf" else "master"
    base = f"{SOURCES[source]}/{m['repository']}/resolve/{revision}"
    for name, record in m["files"].items():
        if name.startswith(".") or Path(name).name != name:
            raise ValueError("unexpected filename")
        dest, tmp = folder / name, folder / (name + ".part")
        if (
            dest.is_symlink()
            or tmp.is_symlink()
            or (tmp.exists() and (not tmp.is_file() or tmp.stat().st_nlink != 1))
        ):
            raise ValueError("unsafe destination")
        if dest.exists():
            verify_file(dest, record)
            continue
        if shutil.disk_usage(folder).free < record["bytes"] + 2 * 1024**3:
            raise OSError("insufficient storage")
        for attempt in range(5):
            try:
                transfer(base + "/" + name, tmp, record["bytes"])
                break
            except OSError as exc:
                if attempt == 4:
                    raise RuntimeError(f"{name}: {type(exc).__name__}") from None
                time.sleep(2**attempt)
        verify_file(tmp, record)
        os.link(tmp, dest)
        tmp.unlink()
        print(key, "verified", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=PROFILES)
    p.add_argument("folder", type=Path)
    p.add_argument("--source", choices=SOURCES, default="hf")
    p.add_argument("--verify", action="store_true")
    opts = p.parse_args()
    if not opts.verify:
        fetch(opts.key, opts.folder, opts.source)
    verify_weights(opts.key, opts.folder)
    print("Verified", opts.key, len(PROFILES[opts.key]["files"]), "files")
