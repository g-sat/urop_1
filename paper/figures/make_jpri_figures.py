"""Figures for the JPRI conference draft.

Nothing else plots results/sanity_results/turns.csv. The user asked for a
conference paper with figures. This file reads conversation_id, turn_index,
and e_reprefill_invalidation, and writes jpri_threshold.pdf and
jpri_decision.pdf beside itself. paper/beamer/make_slide_figures.py draws
the older AmbigQA slides and does not read this CSV.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from theory.cost import PrefillCost
from theory.threshold import cache_threshold

ROOT = Path(__file__).resolve().parents[2]
TURNS = ROOT / "results" / "sanity_results" / "turns.csv"
OUT = Path(__file__).resolve().parent

COST = PrefillCost(alpha=1.0, beta=0.001)
C_ASK = 100.0


def _edits() -> list[dict[str, str]]:
    with TURNS.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if row["turn_index"] == "1"]


def _seed_means(rows: list[dict[str, str]]) -> dict[str, list[float]]:
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        parts = row["conversation_id"].split("/")
        seed, placement = parts[1], parts[2]
        buckets[(placement, seed)].append(float(row["e_reprefill_invalidation"]))
    out: dict[str, list[float]] = {"append": [], "early": []}
    for placement in out:
        for seed in ("s0", "s1", "s2"):
            vals = buckets[(placement, seed)]
            out[placement].append(sum(vals) / len(vals))
    return out


def _mean_std(vals: list[float]) -> tuple[float, float]:
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, var ** 0.5


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def plot_threshold() -> None:
    lengths = list(range(96, 2049, 8))
    taus = [cache_threshold(C_ASK, COST, float(length)) for length in lengths]
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.plot(lengths, taus, color="#1f4e79", lw=1.8)
    ax.axhline(1.0, color="#888888", lw=0.6, ls="--")
    ax.set_xlabel(r"Invalidated span $L$ (tokens)", labelpad=4)
    ax.set_ylabel(r"Ask cutoff $\tau(L)$", labelpad=6)
    ax.set_xlim(96, 2048)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "jpri_threshold.pdf")


def plot_decision() -> None:
    """Actions from the measured edit joules, not from a fitted quadratic."""
    c_ask = 5.05
    tau_early = c_ask / 53.46
    fig, ax = plt.subplots(figsize=(3.45, 1.85))
    ax.barh(1, 1.0, color="#1f4e79", height=0.55)
    ax.barh(0, tau_early, color="#1f4e79", height=0.55)
    ax.barh(0, 1.0 - tau_early, left=tau_early, color="#b85c38", height=0.55)
    ax.set_yticks([0, 1], ["Early", "Append"])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlabel(r"Belief $q$", labelpad=4)
    ax.tick_params(axis="x", labelsize=8)
    ax.text(0.50, 1, "record", ha="center", va="center", color="white", fontsize=8)
    ax.text((tau_early + 1.0) / 2, 0, "ask", ha="center", va="center", color="white", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "jpri_decision.pdf")
    print(f"tau_early {tau_early:.4f}")


def main() -> None:
    plot_threshold()
    plot_decision()
    seed_means = _seed_means(_edits())
    for placement, vals in seed_means.items():
        mean, std = _mean_std(vals)
        print(f"{placement} {mean:.3f} +/- {std:.3f}")


if __name__ == "__main__":
    main()
