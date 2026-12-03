"""Length-sweep fit and live follow-up scoring. No GPU.

Covers benchmark.sweep_fit.aggregate, benchmark.live_decision.plan, and
policy.placement.invalidated_span_tokens. test_threshold.py fits synthetic
pairs but does not group measured rows. No earlier test file covers the
live follow-up score.
"""

from __future__ import annotations

from benchmark.live_decision import jpri_from_rows, plan, score_followup, spans_from_token_ids
from benchmark.sweep_fit import aggregate
from policy.placement import EVIDENCE_REPEATS, build_messages, evidence_text


def test_shorter_evidence_is_a_shorter_prompt() -> None:
    short = evidence_text("item", 0, "Q?", repeats=2)
    long = evidence_text("item", 0, "Q?", repeats=8)
    assert short.count("invoice") == 2
    assert long.count("invoice") == 8
    assert len(long) > len(short)
    messages = build_messages(
        question="Q?",
        followup="Later?",
        reading="one",
        placement="append",
        item_id="item",
        seed=0,
        repeats=EVIDENCE_REPEATS,
    )
    assert messages[1]["content"].count("invoice") == EVIDENCE_REPEATS


def test_invalidated_span_keeps_the_shared_suffix() -> None:
    before = [1, 2, 3, 4, 5]
    after = [1, 9, 3, 4, 5]
    spans = spans_from_token_ids(before, after)
    assert spans["invalidated"] == 4
    assert spans["edit"] == 1


def test_early_points_recover_a_nonnegative_quadratic() -> None:
    def row(repeats: int, length: int, joules: float) -> dict:
        return {
            "placement": "early",
            "repeats": repeats,
            "prompt_tokens": length,
            "cached_tokens": 0,
            "e_prefill_j": joules,
            "e_prefill_idle_sub_j": joules,
            "e_reprefill_invalidation": joules,
        }

    rows = [
        row(4, 100, 2.0),
        row(8, 200, 6.0),
        row(16, 400, 20.0),
        {
            "placement": "append",
            "repeats": 4,
            "prompt_tokens": 100,
            "cached_tokens": 90,
            "e_prefill_j": 0.4,
            "e_prefill_idle_sub_j": 0.4,
            "e_reprefill_invalidation": 0.4,
        },
    ]
    # C(L) = 0.01 L + 0.0001 L^2 matches 2, 6, 20.
    summary = aggregate(rows)
    assert summary["fit_error"] is None
    assert summary["fit"]["alpha"] == 0.01
    assert abs(summary["fit"]["beta"] - 0.0001) < 1e-9
    assert summary["c_ask_j"] == 0.4


def test_plan_asks_on_the_long_tail_and_records_on_the_suffix() -> None:
    decided = plan(0.2, c_ask=100.0, alpha=1.0, beta=0.001, l_tail=896, l_suffix=64)
    assert decided["actions"]["append"] == "ANSWER_AND_RECORD"
    assert decided["actions"]["early"] == "ASK"
    assert decided["trace"]["0.0"]["early"] == "ANSWER"


def test_followup_score_and_jpri_use_exact_match_as_resolution() -> None:
    scored = score_followup("The stored answer is yes.", "yes")
    assert scored["contains"] is True
    assert scored["exact"] is False
    summary = jpri_from_rows(
        [
            {"e_request_j": 10.0, "followup_exact": True},
            {"e_request_j": 5.0, "followup_exact": False},
        ]
    )
    assert summary["n_followup_exact"] == 1
    assert summary["jpri_followup_exact"] == 15.0
