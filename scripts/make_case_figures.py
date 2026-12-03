"""Draw the 12-case baseline chart from results/latent_eval.json.

Run after scripts/eval_latent.py:
    python scripts/make_case_figures.py
Writes paper/figures/baseline_comparison.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "latent_eval.json"
OUT = ROOT / "paper" / "figures"

BARS = [
    ("this_rule", "This rule"),
    ("current_answer_only", "Current answers\nonly"),
    ("two_readings_means_decision", "Two readings\nmeans ask"),
    ("always_latent", "Always\nlatent"),
    ("always_decision", "Always\ndecision"),
    ("always_none", "Always\nnone"),
]


def baseline_chart() -> None:
    summary = json.loads(EVAL.read_text(encoding="utf-8"))["summary"]
    n = summary["n"]
    names = [label for _key, label in BARS]
    scores = [summary["baselines"][key] for key, _label in BARS]
    colors = ["#2F855A"] + ["#8D99AE"] * (len(BARS) - 1)
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    bars = ax.bar(names, scores, color=colors)
    ax.set_ylim(0, n + 2)
    ax.set_ylabel(f"Correct labels out of {n}")
    ax.set_title(f"This rule against baselines on the same {n} cases")
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, score + 0.25, str(score), ha="center")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "baseline_comparison.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    baseline_chart()
    print(f"Wrote {OUT / 'baseline_comparison.png'}")
