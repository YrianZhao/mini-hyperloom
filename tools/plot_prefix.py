"""Produce the dependency-free README figure from the two paired experiments."""

import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs/assets/prefix.svg"
DATA = ROOT / "artifacts/rtx4090-prefix/pairs.csv"


def figure():
    with DATA.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    layers = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 332" '
        'width="1040" height="332" role="img" aria-labelledby="title desc">',
        '<title id="title">Ticket reordering under two cache settings</title>',
        '<desc id="desc">Mean relative change in correct tickets per second. '
        "The 7B model passes both comparisons. The 3B model exceeds the latency limit.</desc>",
        "<style>text{font-family:system-ui,sans-serif;fill:#ecf5f9}"
        ".minor{font-size:15px;fill:#afc5d5}.mono{font-family:monospace;font-size:17px}"
        ".bold{font-size:20px;font-weight:700}</style>",
        '<rect width="1040" height="332" rx="12" fill="#0e2434"/>',
        '<text x="32" y="43" font-size="24" font-weight="700">Does ticket reordering help?</text>',
        '<text x="32" y="73" class="minor">Change in correct tickets per second  ·  mean of two paired runs</text>',
        '<text x="1006" y="43" text-anchor="end" class="minor">Qwen2.5-Instruct   /   vLLM</text>',
        '<path d="M32 94H1008M32 202H1008" stroke="#355060"/>',
    ]
    left, width = 222, 398
    for tick in (0, 20, 40, 60):
        x = left + tick * width / 80
        layers.append(
            f'<path d="M{x} 108V296" stroke="#385363" stroke-dasharray="3 4"/>'
            f'<text x="{x}" y="318" class="minor" text-anchor="middle">{tick}%</text>'
        )
    for size, y in (("7", 148), ("3", 254)):
        subset = [r for r in rows if r["size_b"] == size]
        if [r["pair"] for r in subset] != ["1", "2"]:
            raise ValueError(f"expected exactly two {size}B pairs")
        layers.append(f'<text x="32" y="{y + 7}" class="bold">{size}B</text>')
        for flag, key, offset, color in (
            ("Cache on", "on_gain", -18, "#62dec0"),
            ("Cache off", "off_gain", 19, "#a7bfe6"),
        ):
            gain = mean(float(r[key]) for r in subset)
            if not 0 <= gain <= 0.80:
                raise ValueError("chart axis needs adjustment")
            w = gain * width / 0.80
            layers.append(
                f'<text x="94" y="{y + offset + 6}" font-size="17">{flag}</text>'
                f'<rect x="{left}" y="{y + offset - 10}" width="{w:.3f}" '
                f'height="20" fill="{color}" />'
                f'<text x="{left + w + 12:.1f}" y="{y + offset + 6}" '
                f'class="mono" style="fill:{color}">{gain:+.2%}</text>'
            )
        passed = all(r["both_pairs_pass"] == "True" for r in subset)
        worst = max(float(r["p95_ratio"]) for r in subset) - 1
        status, color = ("PASS", "#62dec0") if passed else ("REJECT", "#ffc180")
        layers.append(
            f'<text x="732" y="{y - 8}" class="bold" style="fill:{color}">{status}</text>'
            f'<text x="732" y="{y + 23}" class="minor">Worst paired P95  {worst:+.2%}</text>'
        )
    layers.append("</svg>")
    return "\n".join(layers) + "\n"


if __name__ == "__main__":
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(figure(), encoding="utf-8")
