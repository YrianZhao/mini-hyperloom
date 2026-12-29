"""Fetch exactly the public files used in the bundled, measured experiment."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .spec import MODEL, WEIGHTS_SHA256, file_hash

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SOURCES = {
    "huggingface": f"https://huggingface.co/{MODEL}/resolve/{REVISION}",
    "modelscope": f"https://www.modelscope.cn/models/{MODEL}/resolve/master",
}
NAMES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "merges.txt",
    "vocab.json",
    "model.safetensors",
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", choices=SOURCES, default="huggingface")
    args = cli.parse_args()
    sample = (
        Path(__file__).resolve().parents[1] / "artifacts" / "rtx4090" / "manifest.json"
    )
    expected = json.loads(sample.read_text())["contract"]["files"]
    if expected["model.safetensors"] != WEIGHTS_SHA256:
        raise ValueError("unexpected model manifest")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        target = args.output / name
        if target.exists():
            if file_hash(target) != expected[name]:
                raise FileExistsError("different file already exists: " + name)
            continue
        print("Fetching", name, flush=True)
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            part = Path(tmp) / name
            with (
                urlopen(SOURCES[args.source] + "/" + name, timeout=120) as src,
                part.open("xb") as out,
            ):
                shutil.copyfileobj(src, out, length=1024 * 1024)
            if file_hash(part) != expected[name]:
                raise ValueError("unexpected file digest: " + name)
            os.link(part, target)
    print("Verified", MODEL)


if __name__ == "__main__":
    main()
