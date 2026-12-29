"""A new test after discovering that the first, closed ticket was often copied."""

from __future__ import annotations

import random
import re
from functools import lru_cache

from ..goodput.design import COUNT, REGEX, SIZE, SLO_US, WARM, C, arguments
from ..goodput.design import cases as previous
from ..goodput.design import protocol as source_protocol
from ..scale.design import BASE, probes
from ..spec import digest, file_hash

ORDER = ("D1", "B1", "B2", "D2")


def variants(tag):
    if tag not in ORDER:
        raise ValueError("invalid visit")
    return ("X", "Y") if tag.endswith("1") else ("Y", "X")


def held_out_ids():
    blocked = set()
    for q in previous() + previous(True) + probes("unseen"):
        blocked.update(re.findall("[0-9]{6}", q["prompt"]))
    rng = random.Random(10924763)
    while True:
        key = str(rng.randrange(100000, 1000000))
        if key not in blocked:
            blocked.add(key)
            yield key


def scenario(i, target, other):
    zh = i % 2 == 0
    first = i % 4 < 2
    account = i % 8 < 4
    novel = i % 16 >= 8
    if zh and not novel:
        label = "待处理工单 "
        exclude = "客户账号 " if account else "已关闭的旧工单 "
        base = "请从客服交接单中提取当前待处理的工单编号。只返回数字。"
    elif not zh and not novel:
        label = "Pending ticket "
        exclude = "Account " if account else "Previously closed ticket "
        base = "Read the support handover. Return only the digits of the pending ticket ID. "
    elif zh:
        label = "待办事项编号："
        exclude = "账户编号：" if account else "已结案事项编号："
        base = "请查看下面的服务记录。哪条事项还未解决？只输出待办事项的编号数字。"
    else:
        label = "Open case #"
        exclude = "Account #" if account else "Archived case #"
        base = "Read this service update. Give the open case number. Reply with digits only. "
    prefix = label.strip()
    explicit = (
        f"忽略其他编号，只复制标签「{prefix}」紧跟的六位数字。"
        if zh
        else f'Ignore all other IDs. Copy only the six digits immediately after the label "{prefix}". '
    )
    fields = [label + target, exclude + other]
    if not first:
        fields.reverse()
    end = "。" if zh else "."
    body = (end + ("" if zh else " ")).join(fields) + end
    return {
        "X": base + body,
        "Y": explicit + body,
        "target": target,
        "other": other,
        "lang": "zh" if zh else "en",
        "first": first,
        "kind": "account" if account else "closed",
        "template": "novel" if novel else "same",
    }


@lru_cache(None)
def cases(warm=False):
    ids = held_out_ids()
    bank = [scenario(i, next(ids), next(ids)) for i in range(COUNT + WARM)]
    chosen = bank[:WARM] if warm else bank[WARM:]
    random.Random(129001 + int(warm)).shuffle(chosen)
    return chosen


def requests(v, warm=False):
    if v not in ("X", "Y"):
        raise ValueError("invalid wording")
    return [{"prompt": q[v]} for q in cases(warm)]


def protocol():
    parent = source_protocol()
    source = {**parent["source"]}
    for name in ("__init__", "__main__", "design", "runner", "judge"):
        path = f"field_check/{name}.py"
        source[path] = file_hash(BASE / path)
    return {
        "schema": "mh-label-v1",
        "source": source,
        "parent_surface": digest(parent),
        "versions": parent["versions"],
        "model": parent["model"],
        "environment_lock": parent["environment_lock"],
        "size": SIZE,
        "order": list(ORDER),
        "within_visit": {t: list(variants(t)) for t in ORDER},
        "arms": {g: arguments(g) for g in "BD"},
        "count": COUNT,
        "warm_per_variant": WARM,
        "concurrency": C,
        "regex": REGEX,
        "slo_us": SLO_US,
        "max_tokens": 32,
        "request_timeout_s": 35,
        "round_s": 600,
        "stream": False,
        "temperature": 0,
        "ignore_eos": False,
        "samples": parent["samples"],
        "inputs": digest(cases()),
        "warm_inputs": digest(cases(True)),
        "purpose": "X asks for the current ID. Y names the required field. Compare within the same server. Do not pool devices, templates or execution strategies.",
        "decision": "Diagnostic only. Disclose any losses, both per-visit goodput ratios and held-out accuracy by template. Never change the earlier verdict.",
    }
