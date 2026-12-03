"""Turn length-sweep rows into an (α, β) fit.

Called by scripts/run_length_sweep.py. tests/jpri_metering/test_upgrade.py
checks the aggregation. The two-length sanity check does not call this:
two points of mixed placement do not identify the quadratic.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from theory.fit import fit_prefill


def idle_reprefill_j(row: dict[str, Any]) -> float:
    """Re-prefill joules after the measured idle power is removed.

    The ledger stores gross prefill joules and the idle-subtracted prefill
    joules separately. The re-prefill bucket is a share of the gross figure.
    The same share of the idle-subtracted figure is what the fit sees.
    """
    gross = float(row["e_prefill_j"])
    if gross <= 0.0:
        return 0.0
    share = float(row["e_reprefill_invalidation"]) / gross
    return float(row["e_prefill_idle_sub_j"]) * share


def measured_length(row: dict[str, Any]) -> int:
    """Uncached prompt tokens on the edit. A full hit is not a tail length."""
    return max(0, int(row["prompt_tokens"]) - int(row["cached_tokens"]))


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean length and idle-subtracted joules at each (placement, repeats)."""
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["placement"]), int(row["repeats"]))].append(row)
    points: list[dict[str, Any]] = []
    for (placement, repeats), group in sorted(groups.items()):
        lengths = [measured_length(row) for row in group]
        joules = [idle_reprefill_j(row) for row in group]
        points.append(
            {
                "placement": placement,
                "repeats": repeats,
                "n": len(group),
                "length_tokens": sum(lengths) / len(lengths),
                "joules_idle_sub": sum(joules) / len(joules),
                "joules_gross_reprefill": sum(float(row["e_reprefill_invalidation"]) for row in group)
                / len(group),
            }
        )
    return {"points": points, **_fit_early(points)}


def _mean_ask_price(points: list[dict[str, Any]], key: str) -> float:
    values = [float(point[key]) for point in points if point["placement"] == "append"]
    if not values:
        return 0.0
    return sum(values) / len(values)


def _fit_early(points: list[dict[str, Any]]) -> dict[str, Any]:
    early = [
        point
        for point in points
        if point["placement"] == "early" and point["length_tokens"] > 0 and point["joules_idle_sub"] > 0
    ]
    c_ask = _mean_ask_price(points, "joules_idle_sub")
    c_ask_gross = _mean_ask_price(points, "joules_gross_reprefill")
    ask = c_ask if c_ask > 0 else c_ask_gross
    out: dict[str, Any] = {
        "c_ask_j": ask,
        "c_ask_source": "append_idle_subtracted" if c_ask > 0 else "append_gross_reprefill",
        "fit": None,
        "fit_error": None,
    }
    lengths = [float(point["length_tokens"]) for point in early]
    joules = [float(point["joules_idle_sub"]) for point in early]
    if len({round(length, 3) for length in lengths}) < 2:
        out["fit_error"] = "early edits did not yield two distinct positive tail lengths"
        return out
    try:
        cost = fit_prefill(lengths, joules)
    except ValueError as exc:
        out["fit_error"] = str(exc)
        return out
    out["fit"] = {"alpha": cost.alpha, "beta": cost.beta}
    return out
