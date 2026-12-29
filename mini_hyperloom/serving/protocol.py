"""Predeclared schedule, public synthetic inputs, and strict vs value-only checks."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from ..spec import MODEL, VLLM_VERSION, answers, digest, file_hash, question

DEFAULT = "default"
FACTORIAL = ("4x512", "16x512", "4x2048", "16x2048")
MIDPOINT = "8x512"
DIAGNOSTIC = "16x512"
N, WARM, OUTPUT = 128, 16, 32
LOADS = {"main": (16, 128), "c8": (8, 128), "long": (16, 256), "mixed": (16, None)}
KV_BYTES = 256 * 1024**2
TTFT_MAX, TPOT_MAX, HOLDOUT_MIN = 1.15, 1.10, 0.95
ROUND_TIMEOUT = 180
REQUEST_TIMEOUT = 25
MODEL_ALIAS = "mini-qwen"
BASE = Path(__file__).resolve().parents[1]


def knobs(label):
    if label == DEFAULT:
        return {}
    if label not in (*FACTORIAL, MIDPOINT):
        raise ValueError("unregistered scheduler configuration")
    return dict(
        zip(("max_num_seqs", "max_num_batched_tokens"), map(int, label.split("x")))
    )


def server_args(label):
    # No implicit 4x512. Omitting both flags lets vLLM resolve its own server defaults.
    argv = [
        "--served-model-name",
        MODEL_ALIAS,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "512",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.12",
        "--kv-cache-memory-bytes",
        str(KV_BYTES),
        "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
        "--tensor-parallel-size",
        "1",
        "--seed",
        "17",
        "--load-format",
        "safetensors",
        "--generation-config",
        "vllm",
        "--disable-uvicorn-access-log",
        "--no-enable-log-requests",
    ]
    for key, value in knobs(label).items():
        argv.extend(["--" + key.replace("_", "-"), str(value)])
    return argv


def natural(i):
    # Self-authored bilingual support prompts. No production logs or user input.
    topics = (
        "缓存命中率降低",
        "客户端超时",
        "服务启动变慢",
        "排队时间增加",
        "请求长度变化",
        "文件读取变慢",
        "流式响应中断",
        "工作进程退出",
    )
    context = (
        "这是一项校内演示，环境没有公网流量。",
        "已有上一版服务的请求日志和运行记录。",
        "请求量从早上到中午逐步上升，下午回落。",
        "后台刚调整了分批处理的上限。",
        "升级后有同学报告第一次请求需要更长时间。",
        "监控提供每分钟的总请求数和错误数。",
        "有些请求来自同一客户端的重试。",
        "演示机还有定期写入的日志文件。",
        "可以安排一台离线机器，使用固定样本重放。",
        "下次演示需要给同学解释处理思路。",
    )
    if i % 2:
        task = (
            "Identify the next measurement",
            "Write a short status update",
            "Summarize two risks",
            "Suggest one controlled test",
        )[(i // 2) % 4]
        sentences = (
            " The service is tested in a teaching lab.",
            " A client sends a mix of short and long jobs.",
            " The server processes requests in batches.",
            " A new version was deployed yesterday.",
            " Traffic peaks around noon and drops later.",
            " Some requests come from clients with slow connections.",
            " The current log records end to end times only.",
            " A second client reported timeout errors.",
            " The team can replay an anonymized trace.",
            " Every retry has a distinct request identifier.",
        )
        return (
            f"Case {i}. {task} for a queue with {3 + i % 17} pending jobs."
            + "".join(sentences[: (i // 8 * 3 + i) % 11])
            + "\nAnswer in plain English."
        )
    return (
        f"记录 {i}。请给实习生写一段排查建议。现象是{topics[(i // 2) % 8]}。"
        + "".join(context[: (i // 8 * 3 + i) % 11])
        + "\n请先列出值得核对的两个指标。"
    )


def inputs(name, warm=False):
    _, length = LOADS[name]
    count = WARM if warm else N
    if length is None:
        return [natural(i + (1000 if warm else 0)) for i in range(count)]
    rng = random.Random(43 + int(warm))
    suffix = random.Random(719 + int(warm))
    return [
        [rng.randrange(1000, 16000) for _ in range(128)]
        + [suffix.randrange(1000, 16000) for _ in range(length - 128)]
        for _ in range(count)
    ]


def cases(split):
    if split not in ("dev", "test"):
        raise ValueError("invalid quality split")
    dev = split == "dev"
    ids = answers() if dev else [str(1100 + i * 17) for i in range(20)]
    rows = [
        {
            "kind": "ticket",
            "target": v,
            "prompt": question(v)
            if dev
            else f"Read the support note and output just its ticket number. Note: ticket {v} was closed.",
        }
        for v in ids
    ]
    for i in range(12):
        v = str((2100 if dev else 4400) + i * 29)
        text = (
            f"Item ID {v} was shipped." if dev else f"Order with ID {v} was received."
        )
        rows.append(
            {
                "kind": "json",
                "target": v,
                "prompt": 'Extract the ID. Return only JSON like {"id":"123"} with a string value. '
                + text,
            }
        )
    return rows


def grade(split, outputs):
    tests = cases(split)
    if len(outputs) != len(tests) or not all(
        isinstance(v, str) and v.strip() for v in outputs
    ):
        raise ValueError("incomplete quality evaluation")
    strict_miss, value_miss = [], []
    for i, (item, reply) in enumerate(zip(tests, outputs)):
        key, reply = item["target"], reply.strip()
        if re.findall(r"\d+", reply) != [key]:
            value_miss.append(i)
        if item["kind"] == "ticket":
            passed = reply == key
        else:
            try:
                # Reject duplicate JSON keys, extra fields and incorrect field types.
                passed = reply.startswith("{") and json.loads(
                    reply, object_pairs_hook=list
                ) == [("id", key)]
            except ValueError:
                passed = False
        if not passed:
            strict_miss.append(i)
    n = len(tests)
    return {
        "n": n,
        "strict_miss": strict_miss,
        "value_miss": value_miss,
        "score": 1 - len(strict_miss) / n,
        "value_score": 1 - len(value_miss) / n,
    }


def contract():
    pinned = json.loads((BASE.parent / "artifacts/rtx4090/manifest.json").read_text())
    names = ["spec.py", "worker.py", "guard.py", "search.py"]
    names += [
        "serving/" + f + ".py"
        for f in ("protocol", "client", "server", "launch", "judge", "runner")
    ]
    names += sorted("gate/" + p.name for p in (BASE / "gate").glob("*.py"))
    return {
        "schema": "mh-http-1",
        "model": MODEL,
        "files": pinned["contract"]["files"],
        "versions": {
            "vllm": VLLM_VERSION,
            "torch": "2.11.0",
            "aiohttp": "3.14.5",
            "transformers": "4.57.6",
        },
        "source": {s: file_hash(BASE / s) for s in names},
        "common_args": server_args(DEFAULT),
        "default_omits": list(knobs(DIAGNOSTIC)),
        "levels": list(FACTORIAL),
        "optional": MIDPOINT,
        "max_screen_candidates": 5,
        "diagnostic_when_none": DIAGNOSTIC,
        "independent_order": ["A1", "B1", "B2", "A2"],
        "diagnostic_repeat": list(reversed(FACTORIAL)),
        "limits": {
            "ttft": TTFT_MAX,
            "tpot": TPOT_MAX,
            "holdout": HOLDOUT_MIN,
            "round_s": ROUND_TIMEOUT,
            "request_s": REQUEST_TIMEOUT,
            "stop_mib": 8192,
        },
        "loads": {
            name: {
                "concurrency": c,
                "input_tokens": length,
                "requests": N,
                "warmup": WARM,
                "hash": digest(inputs(name)),
                "warmup_hash": digest(inputs(name, True)),
            }
            for name, (c, length) in LOADS.items()
        },
        "sampling": {
            "temperature": 0,
            "max_tokens": OUTPUT,
            "ignore_eos": True,
            "stream": True,
        },
        "sample_columns": [
            "id",
            "prompt_tokens",
            "completion_tokens",
            "submit_us",
            "first_content_us",
            "last_content_us",
            "stream_end_us",
        ],
        "quality": {
            "dev": cases("dev"),
            "test": cases("test"),
            "temperature": 0,
            "max_tokens": 32,
            "concurrency": 16,
            "ignore_eos": False,
        },
    }
