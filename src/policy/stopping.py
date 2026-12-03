"""Myopic ASK / ANSWER_AND_RECORD / ANSWER rule under a prefix-cache cost.

Called by tests/jpri_metering/test_threshold.py. The sanity-check runner
does not call this: it always edits both placements so the joules can be
compared. This rule is the decision the threshold theorem describes.
"""

from __future__ import annotations

from typing import Literal

from policy.placement import Placement
from theory.cost import PrefillCost
from theory.threshold import cache_threshold

Action = Literal["ASK", "ANSWER_AND_RECORD", "ANSWER"]


def invalidated_length(placement: Placement, l_tail: float, l_suffix: float) -> float:
    """Tokens recomputed when the stored reading changes.

    Early edits the ledger at the front, so the chained cache drops the tail.
    Append edits the ledger in the last block, so only the suffix is new.
    """
    if l_tail < 0 or l_suffix < 0:
        raise ValueError("lengths must be nonnegative")
    if placement == "early":
        return l_tail
    if placement == "append":
        return l_suffix
    raise ValueError(f"unknown placement: {placement}")


def choose_action(
    q: float,
    *,
    c_ask: float,
    cost: PrefillCost,
    placement: Placement,
    l_tail: float,
    l_suffix: float,
    task_loss: float = 0.0,
) -> Action:
    """Ask when the expected invalidation exceeds the cost of one appended question.

    q is the probability that the committed reading is later rejected.
    q = 0 answers without a record. Otherwise the action is
    ANSWER_AND_RECORD when q is at most the cutoff, and ASK when q is above it.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must lie in [0, 1]")
    length = invalidated_length(placement, l_tail, l_suffix)
    if q == 0.0:
        return "ANSWER"
    tau = cache_threshold(c_ask, cost, length, task_loss)
    if q > tau:
        return "ASK"
    return "ANSWER_AND_RECORD"
