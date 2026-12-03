"""Ask/answer thresholds for constant token cost and for cache invalidation.

Called by policy.stopping and by tests/jpri_metering/test_threshold.py.
No GPU runner calls this module. The statements are myopic: one ask versus
one commitment, which is the standard expected-value-of-information comparison.
"""

from __future__ import annotations

from theory.cost import PrefillCost


def constant_lambda_threshold(n_ask: float, n_wrong: float, lam: float) -> float:
    """Threshold on q when both the ask and the mistake cost λ times a token count.

    λ cancels, so the cutoff does not depend on λ, on tail length, or on turn.
    ASK when q > n_ask / n_wrong.
    """
    if lam <= 0:
        raise ValueError("lam must be positive")
    if n_ask <= 0 or n_wrong <= 0:
        raise ValueError("token counts must be positive")
    return n_ask / n_wrong


def cache_threshold(
    c_ask: float,
    cost: PrefillCost,
    length: float,
    task_loss: float = 0.0,
) -> float:
    """Cutoff τ(L) = c_ask / (C(L) + ρ). ASK when q > τ(L).

    If τ(L) > 1, no belief asks. ρ is an optional task loss in the same
    units as C. ρ = 0 is the pure invalidation comparison.
    """
    if c_ask <= 0:
        raise ValueError("c_ask must be positive")
    if task_loss < 0:
        raise ValueError("task_loss must be nonnegative")
    denom = cost.at(length) + task_loss
    if denom == 0:
        return float("inf")
    if denom < 0:
        raise ValueError("invalidation cost plus task loss must be nonnegative")
    return c_ask / denom


def threshold_is_strictly_decreasing(
    c_ask: float,
    cost: PrefillCost,
    lengths: list[float],
    task_loss: float = 0.0,
) -> bool:
    """True when each longer tail has a strictly smaller ask cutoff."""
    if len(lengths) < 2:
        raise ValueError("need at least two lengths")
    taus = [cache_threshold(c_ask, cost, length, task_loss) for length in lengths]
    return all(taus[i + 1] < taus[i] for i in range(len(taus) - 1))


def thresholds_follow_tail(
    c_ask: float,
    cost: PrefillCost,
    tail_by_turn: list[float],
    task_loss: float = 0.0,
) -> list[float]:
    """Cutoff at each turn. Nondecreasing tails produce a nonincreasing cutoff."""
    return [cache_threshold(c_ask, cost, length, task_loss) for length in tail_by_turn]
