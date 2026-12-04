"""Export authored latent items for two annotators and score their file.

Called by scripts/prepare_validation.py and scripts/score_agreement.py.
validated stays false on export. score_annotations marks an item only when
both annotators say it is latent and they name the same true reading.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ambcache.data.agreement import cohens_kappa, krippendorff_alpha_nominal
from ambcache.data.loader import adapt_authored, repo_root


def authored_latent_items() -> list[dict[str, Any]]:
    """Every deferred-latent authored item, unvalidated, in id order."""
    root = repo_root()
    src = root / "src"
    for entry in (str(src), str(root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    from benchmark.items import is_deferred_latent, load_constructed

    rows = [item for item in load_constructed() if is_deferred_latent(item)]
    rows.sort(key=lambda item: str(item["id"]))
    exported = []
    for raw in rows:
        item = adapt_authored(raw)
        exported.append(
            {
                "item_id": item.id,
                "question": item.question,
                "readings": item.readings,
                "shared_answer": item.shared_answer,
                "followup": item.followup,
                "followup_gold": item.followup_gold,
                "proposed_true_reading": item.true_reading,
                "source": "authored",
                "validated": False,
                "annotator_a": None,
                "annotator_b": None,
            }
        )
    if len(exported) < 2:
        raise RuntimeError("the authored pool has fewer than two latent items")
    return exported


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def score_annotations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Agreement on whether the item is latent, then on the true reading.

    An annotator value is a mapping with keys valid (bool) and, when valid,
    true_reading ("A" or "B"). Items missing either annotator are skipped.
    """
    paired = [row for row in rows if _present(row.get("annotator_a")) and _present(row.get("annotator_b"))]
    if len(paired) < 2:
        raise ValueError("need at least two items with both annotators")
    valid_a = ["yes" if row["annotator_a"]["valid"] else "no" for row in paired]
    valid_b = ["yes" if row["annotator_b"]["valid"] else "no" for row in paired]
    both_valid = [row for row in paired if row["annotator_a"]["valid"] and row["annotator_b"]["valid"]]
    reading_units: list[list[str | None]] = [
        [row["annotator_a"]["true_reading"], row["annotator_b"]["true_reading"]] for row in both_valid
    ]
    agreed = [
        row for row in both_valid if row["annotator_a"]["true_reading"] == row["annotator_b"]["true_reading"]
    ]
    report: dict[str, Any] = {
        "n_paired": len(paired),
        "n_pool": len(rows),
        "cohen_kappa_valid": cohens_kappa(valid_a, valid_b),
        "n_both_valid": len(both_valid),
        "n_agreed_reading": len(agreed),
        "human_validated": False,
    }
    if len(both_valid) >= 2:
        report["krippendorff_alpha_reading"] = krippendorff_alpha_nominal(reading_units)
    else:
        report["krippendorff_alpha_reading"] = None
    report["agreed_ids"] = [str(row["item_id"]) for row in agreed]
    return report


def _present(value: Any) -> bool:
    return isinstance(value, dict) and "valid" in value
