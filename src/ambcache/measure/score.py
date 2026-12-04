"""String scores for a follow-up generation.

Called by src/ambcache/experiments/phase0.py. The authored decide.same_answer
helper does not score a stale reading separately, so this module does.
"""

from __future__ import annotations

import re


def normalize(text: str) -> str:
    value = (text or "").lower().strip().replace("%", " percent ")
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def exact_match(output: str, gold: str) -> bool:
    return normalize(output) == normalize(gold)


def contains_match(output: str, gold: str) -> bool:
    needle = normalize(gold)
    if not needle:
        return False
    return f" {needle} " in f" {normalize(output)} "


def score_output(output: str, true_gold: str, wrong_gold: str) -> dict[str, bool]:
    return {
        "exact_true": exact_match(output, true_gold),
        "contains_true": contains_match(output, true_gold),
        "stale_exact": exact_match(output, wrong_gold),
        "stale_contains": contains_match(output, wrong_gold),
    }
