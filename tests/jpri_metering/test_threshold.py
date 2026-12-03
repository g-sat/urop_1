"""Stationary token threshold, monotone cache threshold, and the action rule.

Covers theory.threshold, theory.fit, and policy.stopping. No earlier test file
covers those modules.
"""

from __future__ import annotations

import pytest

from policy.stopping import choose_action
from theory.cost import PrefillCost
from theory.fit import fit_prefill
from theory.threshold import (
    cache_threshold,
    constant_lambda_threshold,
    threshold_is_strictly_decreasing,
    thresholds_follow_tail,
)

COST = PrefillCost(alpha=1.0, beta=0.001)
C_ASK = 100.0
TAILS = [64.0, 256.0, 512.0, 896.0, 2048.0]


def test_lambda_cancels_and_ignores_scale() -> None:
    short = constant_lambda_threshold(32, 128, lam=1.0)
    doubled = constant_lambda_threshold(32, 128, lam=5.0)
    assert short == pytest.approx(0.25)
    assert doubled == pytest.approx(short)


def test_cache_cutoff_falls_as_the_tail_grows() -> None:
    assert threshold_is_strictly_decreasing(C_ASK, COST, TAILS)
    taus = [cache_threshold(C_ASK, COST, length) for length in TAILS]
    assert taus[0] > 1.0
    assert taus[-1] < taus[1] < taus[0]


def test_deeper_turns_inherit_the_longer_tail() -> None:
    tails = [100.0, 100.0, 400.0, 900.0]
    taus = thresholds_follow_tail(C_ASK, COST, tails)
    assert taus[1] == pytest.approx(taus[0])
    assert taus[2] < taus[1]
    assert taus[3] < taus[2]


def test_same_belief_asks_on_the_long_tail_and_records_on_the_short_one() -> None:
    q = 0.2
    assert (
        choose_action(q, c_ask=C_ASK, cost=COST, placement="append", l_tail=896, l_suffix=64)
        == "ANSWER_AND_RECORD"
    )
    assert (
        choose_action(q, c_ask=C_ASK, cost=COST, placement="early", l_tail=896, l_suffix=64)
        == "ASK"
    )


def test_zero_span_records_instead_of_raising() -> None:
    assert (
        choose_action(0.4, c_ask=C_ASK, cost=COST, placement="append", l_tail=896, l_suffix=0)
        == "ANSWER_AND_RECORD"
    )
    assert cache_threshold(C_ASK, COST, 0.0) == float("inf")


def test_huge_lambda_still_cancels() -> None:
    assert constant_lambda_threshold(32, 128, lam=1e308) == pytest.approx(0.25)


def test_fit_recovers_a_quadratic_on_tiny_lengths() -> None:
    true = PrefillCost(0.5, 0.01)
    lengths = [1e-6, 2e-6, 3e-6]
    joules = [true.at(length) for length in lengths]
    fitted = fit_prefill(lengths, joules)
    assert fitted.alpha == pytest.approx(0.5, rel=1e-6)
    assert fitted.beta == pytest.approx(0.01, rel=1e-6)


def test_zero_belief_answers_without_a_record() -> None:
    assert (
        choose_action(0.0, c_ask=C_ASK, cost=COST, placement="early", l_tail=896, l_suffix=64)
        == "ANSWER"
    )


def test_fit_recovers_a_known_quadratic() -> None:
    true = PrefillCost(0.5, 0.01)
    lengths = [10.0, 20.0, 40.0, 80.0]
    joules = [true.at(length) for length in lengths]
    fitted = fit_prefill(lengths, joules)
    assert fitted.alpha == pytest.approx(0.5)
    assert fitted.beta == pytest.approx(0.01)


def test_fit_drops_a_negative_quadratic_term() -> None:
    lengths = [10.0, 20.0, 40.0]
    joules = [2.0 * length for length in lengths]
    fitted = fit_prefill(lengths, joules)
    assert fitted.alpha == pytest.approx(2.0)
    assert fitted.beta == pytest.approx(0.0)


def test_falling_joules_are_not_a_prefill_cost() -> None:
    with pytest.raises(ValueError):
        fit_prefill([10.0, 20.0, 40.0], [-1.0, -2.0, -4.0])
