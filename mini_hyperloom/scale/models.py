"""Pinned BF16 Qwen2.5-Instruct manifests and a resumable public-file downloader."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..spec import file_hash

SIZES = ("0.5", "1.5", "3", "7", "14")
CATALOG = json.loads(Path(__file__).with_name("models.json").read_text())
SOURCES = {"hf": "https://huggingface.co", "ms": "https://www.modelscope.cn/models"}


def kv_bytes_per_token(size):
    model = CATALOG[size]
    return 2 * 2 * model["layers"] * model["kv_heads"] * model["head_size"]


def verify_file(path, expected):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != expected["bytes"]
        or file_hash(path) != expected["sha256"]
    ):
        raise ValueError(f"unexpected bytes for {path.name}")


def identity(folder):
    """Reject file replacement between runs, without re-reading 30 GB on each boot."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("expected a local model directory")
    result = {}
    for p in folder.iterdir():
        if p.is_symlink() or not p.is_file():
            raise ValueError("unexpected file type")
        stat = p.stat()
        result[p.name] = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_ctime_ns,
            stat.st_mtime_ns,
        )
    return result


def verify_weights(size, folder):
    files = CATALOG[size]["files"]
    start = identity(folder)
    if set(files) != set(start):
        raise ValueError("unexpected model directory entries")
    for name, expected in files.items():
        verify_file(folder / name, expected)
    index = folder / "model.safetensors.index.json"
    shards = {k for k in files if k.endswith(".safetensors")}
    if index.exists():
        if set(json.loads(index.read_text())["weight_map"].values()) != shards:
            raise ValueError("incomplete model shard index")
    elif shards != {"model.safetensors"}:
        raise ValueError("missing shard index")
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["architectures"] != ["Qwen2ForCausalLM"] or cfg["torch_dtype"] != "bfloat16":
        raise ValueError("expected a BF16 Qwen2 architecture")
    if start != identity(folder):
        raise ValueError("model files changed during verification")
    return start


def transfer(url, tmp, length):
    offset = tmp.stat().st_size if tmp.exists() else 0
    if offset == length:
        return
    if offset > length:
        raise ValueError("partial file is too large")
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urlopen(Request(url, headers=headers), timeout=90) as stream:
        if stream.status == 200:
            offset = 0
        elif stream.status != 206 or not stream.headers.get(
            "Content-Range", ""
        ).startswith(f"bytes {offset}-"):
            raise ValueError("bad range response")
        size = stream.headers.get("Content-Length")
        if size is not None and int(size) > length - offset:
            raise ValueError("response larger than expected")
        with tmp.open("ab" if offset else "wb") as f:
            total = offset
            while True:
                data = stream.read(4 * 1024 * 1024)
                if not data:
                    break
                total += len(data)
                if total > length:
                    raise ValueError("response larger than expected")
                f.write(data)
    if tmp.stat().st_size != length:
        raise OSError("short download")


def fetch(size, dest, source):
    meta = CATALOG[size]
    revision = meta["revision"] if source == "hf" else "master"
    url = f"{SOURCES[source]}/{meta['repository']}/resolve/{revision}"
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    if dest.is_symlink():
        raise ValueError("expected a dedicated directory")
    for name, record in meta["files"].items():
        if name != Path(name).name or name.startswith("."):
            raise ValueError("unexpected filename")
        path = dest / name
        part = dest / (name + ".part")
        if (
            path.is_symlink()
            or part.is_symlink()
            or (part.exists() and part.stat().st_nlink != 1)
        ):
            raise ValueError("refusing linked download target")
        if path.exists():
            verify_file(path, record)
            continue
        if shutil.disk_usage(dest).free < record["bytes"] + 2 * 1024**3:
            raise OSError("insufficient storage for shard")
        print("fetch", size, name, record["bytes"], flush=True)
        start = time.monotonic()
        for i in range(5):
            try:
                transfer(url + "/" + name, part, record["bytes"])
                break
            except (TimeoutError, URLError, HTTPError, OSError) as error:
                if i == 4:
                    raise RuntimeError(
                        f"failed to fetch {name}: {type(error).__name__}"
                    ) from None
                print("retry", name, type(error).__name__, flush=True)
                time.sleep(2**i)
        verify_file(part, record)
        os.link(part, path)
        part.unlink()
        print(
            "verified", size, name, round(time.monotonic() - start, 2), "s", flush=True
        )
    print("completed", meta["repository"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("size", choices=SIZES)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--source", choices=SOURCES, default="hf")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify:
        verify_weights(args.size, args.directory)
        print("Verified all files for", args.size)
    else:
        fetch(args.size, args.directory, args.source)
