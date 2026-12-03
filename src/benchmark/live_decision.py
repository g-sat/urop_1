"""Choose an action from tokenized spans, then score the follow-up string.

Called by scripts/run_live_policy.py. tests/jpri_metering/test_upgrade.py
checks the span split and the follow-up score. The GPU script is what
sends the chosen prompt; this module does not open a socket.
"""

from __future__ import annotations

import re
from typing import Any

from ambiguity_layer.latent.decide import same_answer
from policy.placement import Placement, edited_token_count, invalidated_span_tokens
from policy.stopping import choose_action
from theory.cost import PrefillCost

TRACE_QS = (0.0, 0.05, 0.10, 0.5, 1.0)


def _normalize(text: str) -> str:
    value = (text or "").lower().strip().replace("%", " percent ")
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def contains_answer(completion: str, gold: str) -> bool:
    """True when the normalized gold string occurs inside the completion.

    same_answer is exact. A 32-token reply often wraps the gold phrase.
    """
    needle = _normalize(gold)
    return bool(needle) and needle in _normalize(completion)


def spans_from_token_ids(before: list[int], after: list[int]) -> dict[str, int]:
    """Invalidated span and the smaller edit count, for one placement."""
    return {
        "invalidated": invalidated_span_tokens(before, after),
        "edit": edited_token_count(before, after),
    }


def plan(
    q: float,
    *,
    c_ask: float,
    alpha: float,
    beta: float,
    l_tail: float,
    l_suffix: float,
) -> dict[str, Any]:
    """Action for each placement, plus the cutoff trace at fixed beliefs.

    q is the belief passed by the runner. It is not computed from the
    follow-up gold. The trace does not send extra requests.
    """
    cost = PrefillCost(alpha, beta)
    actions: dict[str, str] = {}
    for placement in ("append", "early"):
        actions[placement] = choose_action(
            q,
            c_ask=c_ask,
            cost=cost,
            placement=placement,  # type: ignore[arg-type]
            l_tail=l_tail,
            l_suffix=l_suffix,
        )
    trace = {
        str(belief): {
            placement: choose_action(
                belief,
                c_ask=c_ask,
                cost=cost,
                placement=placement,  # type: ignore[arg-type]
                l_tail=l_tail,
                l_suffix=l_suffix,
            )
            for placement in ("append", "early")
        }
        for belief in TRACE_QS
    }
    return {"q": q, "actions": actions, "trace": trace, "l_tail": l_tail, "l_suffix": l_suffix}


def score_followup(completion: str, gold: str) -> dict[str, bool]:
    """Exact string match, and whether the gold answer occurs inside the reply."""
    return {"exact": same_answer(completion, gold), "contains": contains_answer(completion, gold)}


def messages_for_action(
    action: str,
    *,
    placement: Placement,
    evidence: str,
    followup: str,
    reading: str,
) -> list[dict[str, str]]:
    """Prompt that carries out ASK, ANSWER_AND_RECORD, or ANSWER."""
    if action == "ANSWER_AND_RECORD" and placement == "early":
        return [
            {"role": "system", "content": "You are a clerk.\nInterpretation ledger:\n" + reading},
            {"role": "user", "content": evidence},
            {"role": "assistant", "content": "Recorded."},
            {"role": "user", "content": followup},
        ]
    if action == "ASK":
        last = "Ask one clarifying question about which reading is meant. Do not answer the follow-up."
    elif action == "ANSWER":
        last = followup
    elif action == "ANSWER_AND_RECORD":
        last = "Interpretation ledger:\n" + reading + "\n" + followup
    else:
        raise ValueError(f"unknown action: {action}")
    return [
        {"role": "system", "content": "You are a clerk."},
        {"role": "user", "content": evidence},
        {"role": "assistant", "content": "Recorded."},
        {"role": "user", "content": last},
    ]


def jpri_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Energy over the count of follow-ups that exactly match the committed gold.

    An ASK does not commit a reading, so it adds energy and does not add a
    resolved intent. This is not a human intent label.
    """
    total = sum(float(row["e_request_j"]) for row in rows)
    matched = [row for row in rows if row.get("followup_exact")]
    return {
        "exchange_j_sum": total,
        "n_requests": len(rows),
        "n_followup_exact": len(matched),
        "jpri_followup_exact": (total / len(matched)) if matched else None,
        "resolution": "exact match of the generated follow-up to the committed reading's gold answer",
    }
