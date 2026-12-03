"""Slide-only charts for paper/beamer/main.tex. Does not touch paper/figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
DECISION = "#C05621"
LATENT = "#1F6F78"
NONE = "#5C6B73"
INK = "#1C1917"
AUTHORED = "#B7D4D6"

plt.rcParams.update(
    {
        "font.size": 13,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": "#C8C2B8",
    }
)


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


def _bare(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=0)


def policy() -> None:
    rows = [
        ("Ask if answers differ", 0.907, 0.911),
        ("Ask if decision or latent", 0.913, 0.917),
        ("Ask if k ≥ 2", 0.913, 0.918),
        ("MiniLM, cosine 0.72", 0.851, 0.848),
        ("Always ask", 0.534, 0.697),
        ("Always answer", 0.466, 0.0),
    ]
    rows.reverse()
    labels = [row[0] for row in rows]
    acc = [row[1] for row in rows]
    f1 = [row[2] for row in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.barh(y + 0.16, acc, height=0.30, color=LATENT, label="Accuracy")
    ax.barh(y - 0.16, f1, height=0.30, color=DECISION, label="F1")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score")
    ax.legend(frameon=False, loc="lower right")
    _bare(ax)
    fig.tight_layout()
    _save(fig, "ambigqa_policy_comparison.png")


def totals() -> None:
    labels = ["Decision", "None", "Latent"]
    values = [1026, 955, 21]
    colors = [DECISION, NONE, LATENT]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    bars = ax.bar(labels, values, color=colors, width=0.72)
    ax.set_ylabel("Questions")
    ax.set_ylim(0, 1250)
    for bar, value, color in zip(bars, values, colors):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 28,
            str(value),
            ha="center",
            va="bottom",
            fontsize=14,
            color=color,
            fontweight="bold",
        )
    for tick, color in zip(ax.get_xticklabels(), colors):
        tick.set_color(color)
        tick.set_fontweight("bold")
        tick.set_fontsize(13)
    _bare(ax)
    fig.tight_layout()
    _save(fig, "ambigqa_label_totals.png")


def confusion() -> None:
    matrix = np.array([[71, 5, 856], [955, 16, 99]], dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1, 2], ["Decision", "Latent", "None"])
    ax.set_yticks([0, 1], ["Single answer", "Multiple QAs"])
    ax.set_xlabel("This rule", fontsize=14)
    ax.set_ylabel("AmbigQA annotation", fontsize=14)
    for tick, color in zip(ax.get_xticklabels(), [DECISION, LATENT, NONE]):
        tick.set_color(color)
        tick.set_fontweight("bold")
    peak = matrix.max()
    for i in range(2):
        total = matrix[i].sum()
        for j in range(3):
            count = int(matrix[i, j])
            share = 100.0 * count / total
            ink = "white" if count > peak * 0.55 else INK
            ax.text(j, i, f"{count}\n{share:.1f}%", ha="center", va="center", color=ink, fontsize=13)
    ax.tick_params(length=0)
    fig.tight_layout()
    _save(fig, "ambigqa_confusion.png")


def turns() -> None:
    labels = ["Ask if\nk ≥ 2", "This rule", "Store", "Forget"]
    match = [1.0, 1.0, 1.0, 0.5]
    spent = [1.0, 0.0, 0.0, 0.0]
    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.15))
    for ax, values, ylabel in (
        (axes[0], match, "Turn-2 match"),
        (axes[1], spent, "Clarification turns"),
    ):
        ax.bar(x - width / 2, values, width, color=LATENT, label="AmbigQA, n = 21")
        ax.bar(x + width / 2, values, width, color=DECISION, label="Authored, n = 128")
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_ylim(0, 1.28)
        ax.set_xticks(x, labels, fontsize=12)
        _bare(ax)
    axes[1].legend(frameon=False, fontsize=10, loc="upper right")
    fig.tight_layout()
    _save(fig, "broad_turn_policies.png")


if __name__ == "__main__":
    policy()
    totals()
    confusion()
    turns()
