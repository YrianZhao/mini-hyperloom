"""Size-study preregistration. One fixed, symmetric A/B/C comparison per model."""

from __future__ import annotations

import random
import re
from pathlib import Path

from ..graphs.design import CONTROL, GRAPH, args_for
from ..graphs.design import SIZES as CAPTURE
from ..graphs.quality import PATTERNS, assess, questions
from ..serving.protocol import HOLDOUT_MIN, TPOT_MAX, TTFT_MAX, contract
from ..spec import file_hash
from .models import CATALOG, kv_bytes_per_token

KV = 1024**3
BOOT_LIMIT = 420
TIMEOUT = 35
MODES = {"A": CONTROL, "B": GRAPH, "C": CONTROL}
ORDER = ("cal1", "cal2", "cal3", "A1", "B1", "C1", "C2", "B2", "A2")
SPLITS = ("test", "fresh", "unseen")
QUALITY_C = 16
BASE = Path(__file__).resolve().parents[1]


def arm(tag):
    if tag not in ORDER and tag != "smoke":
        raise ValueError("unknown visit")
    if tag == "smoke":
        return "B"
    return "A" if tag.startswith("cal") else tag[0]


def arguments(group):
    argv = [
        "--worker-cls",
        "mini_hyperloom.scale.lifecycle.SingleCardWorker",
        *args_for(MODES[group]),
    ]
    argv[argv.index("--kv-cache-memory-bytes") + 1] = str(KV)
    if group == "C":
        argv.extend(["--max-num-seqs", "16"])
    return argv


def probes(split):
    if split != "unseen":
        return questions(split)
    # No correctness hints in the regular expression. Position and language
    # are balanced independently of the six-digit target.
    rng = random.Random(20261227)
    ids = rng.sample(range(100000, 999999), 64)
    out = []
    for i in range(32):
        answer, other = map(str, ids[2 * i : 2 * i + 2])
        chinese = i % 2 == 0
        reverse = (i // 2) % 2 == 1
        if chinese:
            segments = [f"客户编号 {other}", f"工单编号 {answer}"]
            instruction = "从下列客服记录中提取工单编号。只输出工单编号的数字。"
        else:
            segments = [f"Customer ID {other}", f"Support ticket ID {answer}"]
            instruction = "Extract the support ticket ID. Reply with digits only. "
        if reverse:
            segments.reverse()
        note = ("，" if chinese else ", ").join(segments)
        out.append(
            {
                "kind": "ticket",
                "target": answer,
                "prompt": instruction + note + ("。" if chinese else "."),
            }
        )
    return out


def score(split, answers):
    if split != "unseen":
        return assess(split, answers)
    cases = probes(split)
    if len(answers) != len(cases) or not all(
        isinstance(a, str) and a.strip() for a in answers
    ):
        raise ValueError("incomplete new quality split")
    strict, values = [], []
    for i, (q, a) in enumerate(zip(cases, answers)):
        if a.strip() != q["target"]:
            strict.append(i)
        if re.findall(r"\d+", a) != [q["target"]]:
            values.append(i)
    n = len(cases)
    return {
        "n": n,
        "score": 1 - len(strict) / n,
        "value_score": 1 - len(values) / n,
        "strict_miss": strict,
        "value_miss": values,
    }


def quality_order(tag):
    # Keep order fixed within each pair for all arms, reverse it in the other pair.
    return ("structured", "plain") if tag.endswith("2") else ("plain", "structured")


def validate_runtime(group, size, cfg):
    expected = {
        "dtype": "torch.bfloat16",
        "kv_bytes": KV,
        "compilation": 0,
        "mode": MODES[group],
        "tp": 1,
        "prefix": False,
        "eager": False,
        "chunked": True,
        "max_model_len": 512,
        "max_num_seqs": 16 if group == "C" else 256,
        "max_num_batched_tokens": 2048,
        "torch": "2.11.0+cu130",
        "cuda": "13.0",
        "layers": CATALOG[size]["layers"],
        "kv_heads": CATALOG[size]["kv_heads"],
        "hidden_size": {"0.5": 896, "1.5": 1536, "3": 2048, "7": 3584, "14": 5120}[
            size
        ],
    }
    if any(type(cfg.get(k)) is not type(v) or cfg[k] != v for k, v in expected.items()):
        raise ValueError("model, environment or effective settings drift")
    if group == "B" and cfg.get("sizes") != CAPTURE:
        raise ValueError("different capture sizes")
    if group != "B" and cfg.get("sizes") != []:
        raise ValueError("unexpected capture sizes")


def protocol(size):
    parent = contract()
    meta = CATALOG[size]
    if KV // kv_bytes_per_token(size) // 16 * 16 < 16 * 288:
        raise ValueError("insufficient KV budget for longest load")
    files = [
        "scale/" + f + ".py"
        for f in ("__main__", "models", "design", "judge", "runner", "server", "guard")
    ]
    files += ["graphs/" + f + ".py" for f in ("design", "quality", "run", "server")]
    files += [
        "__main__.py",
        "__init__.py",
        "scale/__init__.py",
        "scale/models.json",
        "scale/lifecycle.py",
        "serving/__init__.py",
        "graphs/__init__.py",
    ]
    return {
        "environment_lock": file_hash(BASE.parent / "constraints-linux-py310.txt"),
        "schema": "mh-size-v1",
        "size": size,
        "model": meta,
        "versions": parent["versions"],
        "source": {
            **parent["source"],
            **{name: file_hash(BASE / name) for name in files},
        },
        "loads": parent["loads"],
        "sample_columns": parent["sample_columns"],
        "sampling": parent["sampling"],
        "quality": {
            "calibration": probes("dev"),
            "final": {k: probes(k) for k in SPLITS},
            "regex": PATTERNS,
            "order": {tag: list(quality_order(tag)) for tag in ORDER},
            "concurrency": QUALITY_C,
            "stop_at_eos": True,
            "max_tokens": 32,
        },
        "arms": {g: arguments(g) for g in MODES},
        "order": list(ORDER),
        "limits": {
            "holdout": HOLDOUT_MIN,
            "ttft": TTFT_MAX,
            "tpot": TPOT_MAX,
            "strict": 0.5,
            "request_s": TIMEOUT,
            "round_s": BOOT_LIMIT,
            "max_preemptions": 0,
            "stop_mib": meta["stop_mib"],
        },
        "science": "Two prespecified comparisons B/A and C/A. No searching the holdouts.",
        "quality_gate": "Structured answers for each item and split. Free-generation scores are reported separately.",
    }
