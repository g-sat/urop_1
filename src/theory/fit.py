"""Least squares fit of C(L) = α L + β L² through the origin.

Called by tests/jpri_metering/test_threshold.py. A measured sweep of tail
lengths can call fit_prefill later. The T4 sanity check has only two edit
lengths, so it is not an identification of α and β.
"""

from __future__ import annotations

import math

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


class AffinePrefill:
    """C(L) = γ + α L + β L² with every coefficient nonnegative.

    A positive intercept with α = β = 0 is a flat series. It is not an
    identification of the prefill slope.
    """

    def __init__(self, gamma: float, alpha: float, beta: float) -> None:
        if gamma < 0 or alpha < 0 or beta < 0:
            raise ValueError("gamma, alpha, and beta must be nonnegative")
        if gamma == 0 and alpha == 0 and beta == 0:
            raise ValueError("the fitted cost cannot be identically zero")
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta

    def at(self, length: float) -> float:
        if length < 0:
            raise ValueError("length must be nonnegative")
        return self.gamma + self.alpha * length + self.beta * length * length

    @property
    def slope_identified(self) -> bool:
        return self.alpha > 0 or self.beta > 0

    @property
    def n_parameters(self) -> int:
        return int(self.gamma > 0) + int(self.alpha > 0) + int(self.beta > 0)


def information_criteria(n: int, sse: float, n_parameters: int) -> dict[str, float]:
    """Gaussian AIC and BIC from a residual sum of squares."""
    if n < 2 or n_parameters < 1 or sse < 0:
        raise ValueError("need n >= 2, a positive parameter count, and sse >= 0")
    sigma = sse / n if sse > 0 else 1e-300
    log_term = n * math.log(sigma)
    return {"aic": log_term + 2 * n_parameters, "bic": log_term + n_parameters * math.log(n)}


def fit_affine(lengths: list[float], joules: list[float]) -> AffinePrefill:
    """Nonnegative least squares for γ + α L + β L².

    Each subset of the three coefficients is fit by ordinary least squares.
    A subset with a negative coefficient is dropped. The retained subset
    with the smallest residual sum of squares is the fit.
    """
    if len(lengths) != len(joules) or len(lengths) < 3:
        raise ValueError("an intercept model needs at least three pairs")
    if any(length < 0 for length in lengths):
        raise ValueError("lengths must be nonnegative")
    if len(set(lengths)) < 2:
        raise ValueError("lengths must take at least two distinct values")
    masks = (
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    )
    best: AffinePrefill | None = None
    best_sse = math.inf
    for mask in masks:
        fitted = _ols_masked(lengths, joules, mask)
        if fitted is None:
            continue
        sse = sum((joule - fitted.at(length)) ** 2 for length, joule in zip(lengths, joules, strict=True))
        if sse < best_sse:
            best = fitted
            best_sse = sse
    if best is None:
        raise ValueError("no nonnegative intercept model fits these joules")
    return best


def _ols_masked(
    lengths: list[float],
    joules: list[float],
    mask: tuple[int, int, int],
) -> AffinePrefill | None:
    active = [index for index, bit in enumerate(mask) if bit]
    design = []
    for length in lengths:
        row = (1.0, length, length * length)
        design.append([row[index] for index in active])
    coeffs = _solve_normal(design, joules)
    if coeffs is None or any(coeff < -1e-8 for coeff in coeffs):
        return None
    values = [0.0, 0.0, 0.0]
    for index, coeff in zip(active, coeffs, strict=True):
        values[index] = max(0.0, coeff)
    if values == [0.0, 0.0, 0.0]:
        return None
    return AffinePrefill(*values)


def _solve_normal(design: list[list[float]], joules: list[float]) -> list[float] | None:
    width = len(design[0])
    gram = [[0.0] * width for _ in range(width)]
    rhs = [0.0] * width
    for row, joule in zip(design, joules, strict=True):
        for i in range(width):
            rhs[i] += row[i] * joule
            for j in range(width):
                gram[i][j] += row[i] * row[j]
    return _gaussian(gram, rhs)


def _gaussian(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    size = len(rhs)
    aug = [row[:] + [rhs[index]] for index, row in enumerate(matrix)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        for j in range(col, size + 1):
            aug[col][j] /= scale
        for row in range(size):
            if row == col:
                continue
            factor = aug[row][col]
            for j in range(col, size + 1):
                aug[row][j] -= factor * aug[col][j]
    return [aug[row][size] for row in range(size)]
