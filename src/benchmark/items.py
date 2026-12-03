"""Latent items for the sanity check.

Called by src/benchmark/sanity.py and scripts/run_sanity_check.py.
No existing loader selects deferred-latent rows for the energy runner.

Reads in-memory dicts from ambiguity_layer.latent.broad_cases.
Fields used: id, gold, question, readings, immediate_answers, followup,
followup_answers. It does not write a dataset file.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def _ensure_repo_on_path() -> None:
    root = Path(__file__).resolve().parents[2]
    text = str(root)
    if text not in sys.path:
        sys.path.insert(0, text)


def load_constructed() -> list[dict[str, Any]]:
    _ensure_repo_on_path()
    from ambiguity_layer.latent.broad_cases import constructed_cases

    return list(constructed_cases())


def _same_answer(left: str, right: str) -> bool:
    _ensure_repo_on_path()
    from ambiguity_layer.latent.decide import same_answer

    return bool(same_answer(left, right))


def is_deferred_latent(item: dict[str, Any]) -> bool:
    if item.get("gold") != "latent":
        return False
    immediate = [str(x) for x in item.get("immediate_answers") or []]
    follow = [str(x) for x in item.get("followup_answers") or []]
    readings = [str(x) for x in item.get("readings") or []]
    if len(readings) < 2 or len(immediate) < 2 or len(follow) < 2:
        return False
    if not all(_same_answer(immediate[0], other) for other in immediate[1:]):
        return False
    if all(_same_answer(follow[0], other) for other in follow[1:]):
        return False
    return True


def select_latent_items(n: int) -> list[dict[str, Any]]:
    """First ``n`` latent items in id order. The set does not depend on the seed."""
    if n < 1:
        raise ValueError("n must be at least 1")
    chosen = [item for item in load_constructed() if is_deferred_latent(item)]
    chosen.sort(key=lambda item: str(item["id"]))
    if len(chosen) < n:
        raise RuntimeError(
            f"Need {n} deferred-latent items; the authored pool has {len(chosen)}. "
            "These items are not human-validated."
        )
    return chosen[:n]
