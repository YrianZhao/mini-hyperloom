"""Post-hoc repeatability checks. Never imported by the selection or acceptance code."""

from __future__ import annotations


def repeatability(rounds):
    """Compare constrained fresh-item correctness within and across graph modes.

    Only the final four visits are paired. Round order and probe order are not
    controlled across the two visits of an arm. Differences are descriptive.
    """
    final = [r for r in rounds if r["mode"] == "final"]
    keys = ("A1", "B1", "B2", "A2")
    if [r["tag"] for r in final] != list(keys):
        raise ValueError("expected a complete A1 B1 B2 A2 comparison")
    misses = {}
    sizes = set()
    for row in final:
        q = row["quality"]["fresh"]
        errors = set(q["strict_miss"])
        if (
            len(errors) != len(q["strict_miss"])
            or not errors <= set(range(q["n"]))
            or row["tag"] in misses
        ):
            raise ValueError("inconsistent item identities")
        sizes.add(q["n"])
        misses[row["tag"]] = errors
    if len(sizes) != 1 or min(sizes) < 1:
        raise ValueError("incompatible question sets")
    a1, b1, b2, a2 = (misses[key] for key in keys)
    return {
        "n": sizes.pop(),
        "a_flips": sorted(a1 ^ a2),
        "b_flips": sorted(b1 ^ b2),
        "lost_both": sorted((b1 & b2) - (a1 | a2)),
        "fixed_both": sorted((a1 & a2) - (b1 | b2)),
    }
