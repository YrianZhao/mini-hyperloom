"""A bounded offline queue experiment. Keep all model inputs byte-identical."""

from __future__ import annotations

import random
from collections import deque
from functools import lru_cache

from ..curve import protocol as curve_protocol
from ..curve import validate_auto
from ..goodput.design import COUNT, WARM, C, cases
from ..goodput.design import arguments as automatic
from ..scale.design import BASE
from ..spec import digest, file_hash

SIZES = ("3", "7")
# R/G use prefix caching. X/Y are matched controls with the cache off.
TAGS = ("R1", "G1", "X1", "Y1", "Y2", "X2", "G2", "R2")
SHUFFLE = (274707, 274711)
DOCUMENTS = 128
MIN_QUALITY = 0.95
MIN_GAIN = 0.05
MIN_HIT_DELTA = 0.10
MAX_P95_RATIO = 1.10
MIN_INTERACTION = 0.05


def arguments(arm):
    if arm not in ("R", "G", "X", "Y"):
        raise ValueError("unknown prefix arm")
    argv = automatic("D")
    if arm in ("R", "G"):
        argv[argv.index("--no-enable-prefix-caching")] = "--enable-prefix-caching"
    return argv


def validate(size, arm, cfg):
    if size not in SIZES or arm not in ("R", "G", "X", "Y"):
        raise ValueError("wrong size or treatment")
    if cfg.get("prefix") is not (arm in ("R", "G")):
        raise ValueError("prefix cache setting drifted")
    validate_auto(size, dict(cfg, prefix=False))


def playbook(doc):
    """Synthetic playbook shared by four tickets. Site-specific data starts up front."""
    departments = (
        "orders",
        "returns",
        "accounts",
        "renewals",
        "payments",
        "repairs",
        "delivery",
        "billing",
    )
    shifts = ("Monday", "Tuesday", "Wednesday", "Thursday")
    topics = ("first contact", "status updates", "handover", "closure")
    a, b, c = doc % 8, doc // 8 % 4, doc // 32 % 4
    return (
        f"Desk {doc:03d} / {departments[a]} / {shifts[b]} / {topics[c]}.\n"
        "You handle a batch of support records for this desk. Work on the record at the end of this message only. "
        "For each handover the next shift must see the identifier of the pending ticket. "
        "The source can be in English or Chinese. A record describes a single pending case. "
        "A customer account identifies a person and can appear before or after that case. "
        "A closed ticket is kept in the record as history and must not be routed to the new shift.\n"
        "How to read the handover\n"
        "Read the whole note before selecting an identifier. Identify the field that is explicitly marked pending. "
        "For Chinese notes look for 待处理工单. For English notes look for Pending ticket. "
        "Copy the digits attached to that field without changing their order. "
        "Do not select an identifier just because it is the first number on the page or the last number in the note. "
        "Never combine digits from separate fields. Ignore the desk number in this playbook. "
        "The service validates the returned identifier against the pending case.\n"
        "Output contract\n"
        "This response goes directly into an existing ticket queue. Return only the pending ticket number. "
        "Do not add the field name, punctuation, Markdown, an explanation, a greeting or a translation. "
        "Do not include account numbers or closed ticket numbers. "
        "The queue accepts one identifier per response. Retain the original digits exactly.\n"
        f"End of the {departments[a]} playbook. The live handover follows.\n"
    )


@lru_cache(None)
def jobs(warm=False):
    data = []
    for i, ticket in enumerate(cases(warm)):
        # No warm-up request contains one of the timed playbooks.
        doc = DOCUMENTS + i if warm else i % DOCUMENTS
        prefix = playbook(doc)
        data.append({"index": i, "prefix": prefix, "prompt": prefix + ticket["prompt"]})
    return tuple(data)


def arrival(pair):
    if pair not in (1, 2):
        raise ValueError("unknown arrival permutation")
    items = list(jobs())
    random.Random(SHUFFLE[pair - 1]).shuffle(items)
    return items


def order(ready, group, width=C):
    """Retain FIFO inside a prefix. Round-robin a window of already waiting prefixes."""
    if type(width) is not int or width < 1:
        raise ValueError("positive integral window required")
    if not group:
        return list(ready)
    queues = {}
    for item in ready:
        queues.setdefault(item["prefix"], deque()).append(item)
    waiting = list(queues.values())
    result = []
    for i in range(0, len(waiting), width):
        active = deque(waiting[i : i + width])
        while active:
            q = active.popleft()
            result.append(q.popleft())
            if q:
                active.append(q)
    return result


def restore(queue, rows):
    """Return the replies by original job ID. Keep the separate arrival-order evidence."""
    if len(queue) != len(rows):
        raise ValueError("missing replies")
    answers = [None] * len(rows)
    for slot, (item, row) in enumerate(zip(queue, rows)):
        i = item["index"]
        if (
            row[0] != slot
            or type(i) is not int
            or not 0 <= i < len(rows)
            or answers[i] is not None
        ):
            raise ValueError("wrong job ID or duplicate reply")
        if not isinstance(row[-1], str) or not row[-1]:
            raise ValueError("missing answer")
        answers[i] = row[-1]
    return answers


def planned(tag):
    if tag not in TAGS:
        raise ValueError("bad visit")
    return order(arrival(int(tag[1])), tag[0] in ("G", "Y"))


def protocol(size):
    if size not in SIZES:
        raise ValueError("unsupported prefix study size")
    prior = curve_protocol(size)
    sources = {**prior["source"]}
    for name in ("__init__", "__main__", "design", "judge", "runner", "server"):
        src = f"prefix/{name}.py"
        sources[src] = file_hash(BASE / src)
    return {
        **prior,
        "schema": "mh-prefix-order-v1",
        "source": sources,
        "arms": {k: arguments(k) for k in "RGXY"},
        "order": list(TAGS),
        "documents": DOCUMENTS,
        "warm": WARM,
        "count": COUNT,
        "warm_hash": digest(jobs(True)),
        "timed_hash": digest(jobs()),
        "answer_hash": digest(cases()),
        "shuffle": list(SHUFFLE),
        "orders": {t: digest([v["index"] for v in planned(t)]) for t in TAGS},
        "samples": [
            "original_item",
            "input_tokens",
            "output_tokens",
            "start_us",
            "finish_us",
            "answer",
        ],
        "target": "correct responses per offline batch second including input reordering and answer restoration",
        "timing": "ready queue, order and send, restore original answer order. Server setup and warmup excluded. Request latency starts at send.",
        "admission": {
            "minimum_pair_gain": MIN_GAIN,
            "minimum_each_correct_fraction": MIN_QUALITY,
            "minimum_cache_hit_share_delta": MIN_HIT_DELTA,
            "maximum_request_p95_ratio": MAX_P95_RATIO,
            "allowed_new_errors_per_pair": 0,
            "minimum_pair_gain_minus_cache_off_gain": MIN_INTERACTION,
        },
    }
