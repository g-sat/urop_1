"""Cohen's kappa and nominal Krippendorff's alpha for two annotators.

Called by scripts/score_agreement.py. No item is marked validated here.
The caller writes a validated file only after reading the coefficient.
"""

from __future__ import annotations


def cohens_kappa(left: list[str], right: list[str]) -> float:
    """Cohen's kappa on paired nominal labels. 1 is perfect agreement."""
    if len(left) != len(right) or not left:
        raise ValueError("annotator labels must be non-empty and aligned")
    n = len(left)
    labels = sorted(set(left) | set(right))
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / n
    expected = 0.0
    for label in labels:
        expected += (left.count(label) / n) * (right.count(label) / n)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def krippendorff_alpha_nominal(units: list[list[str | None]]) -> float:
    """Nominal Krippendorff alpha. None is a missing rating.

    Each unit is one item's ratings. Units with fewer than two ratings
    are dropped. Alpha is 1 when the remaining units agree perfectly.
    """
    pairable = [[value for value in unit if value is not None] for unit in units]
    pairable = [values for values in pairable if len(values) > 1]
    if len(pairable) < 2:
        raise ValueError("alpha needs at least two items with two ratings")
    categories = sorted({value for values in pairable for value in values})
    index = {category: position for position, category in enumerate(categories)}
    size = len(categories)
    coincidence = [[0.0] * size for _ in range(size)]
    for values in pairable:
        width = len(values)
        for i, left in enumerate(values):
            for j, right in enumerate(values):
                if i == j:
                    continue
                coincidence[index[left]][index[right]] += 1.0 / (width - 1)
    total = sum(sum(row) for row in coincidence)
    if total <= 1:
        raise ValueError("not enough pairable ratings")
    disagreement = sum(coincidence[i][j] for i in range(size) for j in range(size) if i != j) / total
    margins = [sum(coincidence[c]) for c in range(size)]
    chance_agreement = sum(margin * (margin - 1) for margin in margins) / (total * (total - 1))
    chance = 1.0 - chance_agreement
    if chance == 0.0:
        return 1.0
    return 1.0 - disagreement / chance
