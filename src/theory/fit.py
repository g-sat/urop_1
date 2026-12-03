"""Least squares fit of C(L) = α L + β L² through the origin.

Called by tests/jpri_metering/test_threshold.py. A measured sweep of tail
lengths can call fit_prefill later. The T4 sanity check has only two edit
lengths, so it is not an identification of α and β.
"""

from __future__ import annotations

from theory.cost import PrefillCost


def fit_prefill(lengths: list[float], joules: list[float]) -> PrefillCost:
    """Return nonnegative α, β with the smaller residual sum of squares.

    The design has no intercept: idle energy has to be removed before the call.
    A negative unconstrained coefficient is dropped and the other term is refit.
    """
    if len(lengths) != len(joules) or len(lengths) < 2:
        raise ValueError("need at least two (length, joules) pairs of equal length")
    if any(length <= 0 for length in lengths):
        raise ValueError("lengths must be positive")
    if len(set(lengths)) < 2:
        raise ValueError("lengths must take at least two distinct values")

    alpha, beta = _unconstrained(lengths, joules)
    if alpha >= 0 and beta >= 0 and (alpha > 0 or beta > 0):
        return PrefillCost(alpha, beta)

    candidates: list[PrefillCost] = []
    alpha_only = _slope(lengths, joules, power=1)
    if alpha_only > 0:
        candidates.append(PrefillCost(alpha_only, 0.0))
    beta_only = _slope(lengths, joules, power=2)
    if beta_only > 0:
        candidates.append(PrefillCost(0.0, beta_only))
    if not candidates:
        raise ValueError("joules are not increasing in tail length under C(L)")
    return min(candidates, key=lambda cost: _sse(lengths, joules, cost))


def _unconstrained(lengths: list[float], joules: list[float]) -> tuple[float, float]:
    scale = max(lengths)
    scaled = [length / scale for length in lengths]
    s_l2 = sum(length ** 2 for length in scaled)
    s_l3 = sum(length ** 3 for length in scaled)
    s_l4 = sum(length ** 4 for length in scaled)
    s_ly = sum(length * joule for length, joule in zip(scaled, joules, strict=True))
    s_l2y = sum((length ** 2) * joule for length, joule in zip(scaled, joules, strict=True))
    gram = abs(s_l2 * s_l4) + s_l3 * s_l3
    det = s_l2 * s_l4 - s_l3 * s_l3
    if gram == 0 or abs(det) <= 1e-12 * gram:
        raise ValueError("lengths do not identify a quadratic")
    alpha = (s_ly * s_l4 - s_l2y * s_l3) / det
    beta = (s_l2 * s_l2y - s_l3 * s_ly) / det
    return alpha / scale, beta / (scale * scale)


def _slope(lengths: list[float], joules: list[float], power: int) -> float:
    weight = [length ** power for length in lengths]
    denom = sum(w * w for w in weight)
    numer = sum(w * joule for w, joule in zip(weight, joules, strict=True))
    return numer / denom


def _sse(lengths: list[float], joules: list[float], cost: PrefillCost) -> float:
    return sum((joule - cost.at(length)) ** 2 for length, joule in zip(lengths, joules, strict=True))
