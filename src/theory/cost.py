"""Prefix re-prefill cost C(L) = α L + β L².

Called by theory.threshold, theory.fit, and policy.stopping.
The ledger still attributes a turn by linear token share; this function
is the cost the ask/answer threshold uses, not a replacement for that split.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PrefillCost:
    """Joules to re-prefill an uncached tail of L tokens.

    α is the linear term (FFN and projections). β is the quadratic
    attention term. Both are nonnegative and at least one is positive,
    so C is strictly increasing on [0, ∞).
    """

    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha and beta must be nonnegative")
        if self.alpha == 0 and self.beta == 0:
            raise ValueError("alpha and beta cannot both be zero")

    def at(self, length: float) -> float:
        if length < 0:
            raise ValueError("length must be nonnegative")
        return self.alpha * length + self.beta * length * length

    def derivative(self, length: float) -> float:
        if length < 0:
            raise ValueError("length must be nonnegative")
        return self.alpha + 2.0 * self.beta * length
