"""Decide ASK versus ANSWER_AND_RECORD from joules measured in the same run.

Called by scripts/run_unified.py. policy.stopping.choose_action needs a
prefill curve and a length. This runner has measured joules for the ask path
and the record path, so the cutoff is their ratio. Keep-and-correct is
executed and scored in that run; Algorithm 1 does not emit it.
"""

from __future__ import annotations


def algorithm1_action(c_ask_j: float, c_record_j: float, q: float = 1.0) -> dict[str, float | str]:
    """ASK when q is strictly above c_ask / c_record. rho is zero.

    q is 1 when the stored reading is the wrong one. A record path that costs
    no more than the ask has cutoff at least 1, so the rule records.
    """
    if c_ask_j < 0 or c_record_j < 0:
        raise ValueError("costs must be nonnegative")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must lie in [0, 1]")
    if c_record_j == 0:
        tau = float("inf")
        action = "ANSWER_AND_RECORD"
    else:
        tau = c_ask_j / c_record_j
        action = "ASK" if q > tau else "ANSWER_AND_RECORD"
    return {"q": q, "tau": tau, "c_ask_j": c_ask_j, "c_record_j": c_record_j, "rho": 0.0, "action": action}


def action_summary(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Mean joules and follow-up accuracy for each executed action."""
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row["action"]), []).append(row)
    out: dict[str, dict[str, float]] = {}
    for action, group in grouped.items():
        joules = [float(row["joules_idle_sub"]) for row in group]
        correct = [1.0 if row["contains_true"] else 0.0 for row in group]
        out[action] = {
            "n": float(len(group)),
            "mean_j": sum(joules) / len(joules),
            "accuracy": sum(correct) / len(correct),
            "n_correct": float(sum(correct)),
        }
    return out
