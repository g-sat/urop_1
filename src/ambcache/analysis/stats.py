"""Paired bootstrap intervals and McNemar tests for Phase 0.

Called by src/ambcache/experiments/phase0.py. No existing stats module
computes a rebuild-minus-append gap. Inputs are aligned 0/1 lists.
"""

from __future__ import annotations

import math
import random
from typing import Any


def paired_gap(left: list[int], right: list[int], resamples: int, seed: int) -> dict[str, float]:
    """Mean of left minus right. The interval is the 2.5 and 97.5 percentiles."""
    if len(left) != len(right) or not left:
        raise ValueError("paired outcomes must be non-empty and aligned")
    if resamples < 2:
        raise ValueError("resamples must be at least 2")
    point = sum(a - b for a, b in zip(left, right, strict=True)) / len(left)
    rng = random.Random(seed)
    n = len(left)
    draws: list[float] = []
    for _ in range(resamples):
        total = 0
        for _item in range(n):
            index = rng.randrange(n)
            total += left[index] - right[index]
        draws.append(total / n)
    draws.sort()
    low = draws[int(0.025 * (resamples - 1))]
    high = draws[min(resamples - 1, int(0.975 * (resamples - 1)))]
    return {
        "gap": point,
        "gap_points": 100.0 * point,
        "ci_low": low,
        "ci_high": high,
        "ci_low_points": 100.0 * low,
        "ci_high_points": 100.0 * high,
        "excludes_zero": low > 0.0 or high < 0.0,
    }


def mcnemar(left: list[int], right: list[int]) -> dict[str, float]:
    """McNemar test with continuity correction. b is left-only, c is right-only."""
    if len(left) != len(right) or not left:
        raise ValueError("paired outcomes must be non-empty and aligned")
    only_left = sum(1 for a, b in zip(left, right, strict=True) if a == 1 and b == 0)
    only_right = sum(1 for a, b in zip(left, right, strict=True) if a == 0 and b == 1)
    discordant = only_left + only_right
    if discordant == 0 or abs(only_left - only_right) <= 1:
        statistic = 0.0
        p_value = 1.0
    else:
        statistic = (abs(only_left - only_right) - 1) ** 2 / discordant
        p_value = math.erfc(math.sqrt(statistic / 2.0))
    return {
        "only_left": float(only_left),
        "only_right": float(only_right),
        "statistic": statistic,
        "p_value": p_value,
    }


def exact_mcnemar(left: list[int], right: list[int]) -> dict[str, float]:
    """Exact two-sided McNemar test. Ties are dropped.

    Discordant pairs are a fair coin under the null. With b pairs only in
    the left list and c only in the right, the probability is twice the
    chance of a Binomial(b + c, 1/2) count at least as extreme as the
    larger of b and c.
    """
    if len(left) != len(right) or not left:
        raise ValueError("paired outcomes must be non-empty and aligned")
    only_left = sum(1 for a, b in zip(left, right, strict=True) if a == 1 and b == 0)
    only_right = sum(1 for a, b in zip(left, right, strict=True) if a == 0 and b == 1)
    discordant = only_left + only_right
    if discordant == 0:
        p_value = 1.0
    else:
        majority = max(only_left, only_right)
        tail = sum(math.comb(discordant, k) for k in range(majority, discordant + 1)) / (2**discordant)
        p_value = min(1.0, 2.0 * tail)
    return {
        "only_left": float(only_left),
        "only_right": float(only_right),
        "discordant": float(discordant),
        "p_value": p_value,
    }


def go_decision(gap_points: float, excludes_zero: bool, minimum_points: float) -> bool:
    """True when the rebuild-minus-append gap is at least the minimum and the CI misses 0."""
    return excludes_zero and gap_points >= minimum_points


def comparison_record(
    left: list[int],
    right: list[int],
    resamples: int,
    seed: int,
    minimum_points: float,
) -> dict[str, Any]:
    gap = paired_gap(left, right, resamples, seed)
    return {
        **gap,
        "mcnemar": mcnemar(left, right),
        "go": go_decision(gap["gap_points"], bool(gap["excludes_zero"]), minimum_points),
        "n": len(left),
    }
