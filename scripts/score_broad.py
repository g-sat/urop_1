"""Second turn, clarifying-question coverage, and string-length token bill.

Called by: python scripts/score_broad.py
Reads data/ambigqa_batches, results/ambigqa_cursor, results/ambigqa_second_pass,
and results/ambigqa_baselines. Reads ambiguity_layer.latent.broad_cases.
Writes results/broad/broad_metrics.json and paper/figures/broad_turn_policies.png.
Does not call a model. Word counts are not a provider usage object.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ambiguity_layer.latent.broad_cases import constructed_cases
from ambiguity_layer.latent.measure import (
    ASK_IF_MANY,
    FORGET,
    RULE,
    STORE,
    clarification_coverage,
    length_row,
    summarize_policies,
)

OUT_JSON = ROOT / "results" / "broad" / "broad_metrics.json"
FIG_DIRS = [ROOT / "results" / "figures", ROOT / "paper" / "figures"]
POLICY_ORDER = [ASK_IF_MANY, RULE, STORE, FORGET]
POLICY_LABELS = {
    ASK_IF_MANY: "Ask if k>=2",
    RULE: "This rule",
    STORE: "Store",
    FORGET: "Forget",
}


def _jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_ambigqa() -> list[dict]:
    questions: dict[str, str] = {}
    for src in sorted((ROOT / "data" / "ambigqa_batches").glob("batch_*.json")):
        for row in json.loads(src.read_text(encoding="utf-8")):
            questions[str(row["id"])] = row["question"]
    revised: dict[str, dict] = {}
    for path in sorted((ROOT / "results" / "ambigqa_second_pass").glob("pass_*.jsonl")):
        for item in _jsonl(path):
            revised[str(item["id"])] = item
    items = []
    for path in sorted((ROOT / "results" / "ambigqa_cursor").glob("batch_*.jsonl")):
        for item in _jsonl(path):
            item = dict(revised.get(str(item["id"]), item))
            item["id"] = str(item["id"])
            item["question"] = questions[item["id"]]
            items.append(item)
    return items


def load_five() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    folder = ROOT / "results" / "ambigqa_baselines"
    for path in sorted(folder.glob("batch_*.jsonl")):
        for item in _jsonl(path):
            found[str(item["id"])] = [str(answer) for answer in item["answers"]]
    return found


def subset_with_five(items: list[dict], five: dict[str, list[str]]) -> list[dict]:
    rows = []
    for item in items:
        answers = five.get(item["id"])
        if not answers:
            continue
        copied = dict(item)
        copied["five_answers"] = answers
        rows.append(copied)
    return rows


def save_figure(ambig_latent: dict, built_latent: dict) -> None:
    policies = POLICY_ORDER
    labels = [POLICY_LABELS[name] for name in policies]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2))
    series = [
        (axes[0], "Turn-2 match on latent items", "mean_turn2_match", (0, 1.05)),
        (axes[1], "Clarification turns on latent items", "mean_clarification_turns", (0, 1.05)),
    ]
    width = 0.36
    xpos = list(range(len(policies)))
    for ax, title, key, ylim in series:
        ambig_vals = [ambig_latent[name][key] for name in policies]
        built_vals = [built_latent[name][key] for name in policies]
        ax.bar(
            [x - width / 2 for x in xpos],
            ambig_vals,
            width,
            color="#2B6CB0",
            label="AmbigQA latent",
        )
        ax.bar(
            [x + width / 2 for x in xpos],
            built_vals,
            width,
            color="#C05621",
            label="Constructed latent",
        )
        ax.set_xticks(xpos, labels, rotation=15, ha="right")
        ax.set_ylim(*ylim)
        ax.set_title(title)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    for folder in FIG_DIRS:
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            folder / "broad_turn_policies.png",
            dpi=160,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def main() -> None:
    ambig = load_ambigqa()
    built = constructed_cases()
    five_map = load_five()
    paired = subset_with_five(ambig, five_map)
    ambig_turns = summarize_policies(ambig)
    built_turns = summarize_policies(built)
    report = {
        "note": (
            "Word counts split stored field text on whitespace and add a short "
            "instruction. They are not provider usage. The direct row uses the "
            "first stored immediate answer as the completion length."
        ),
        "ambigqa_n": len(ambig),
        "constructed_n": len(built),
        "constructed_by_gold": {
            label: sum(item["gold"] == label for item in built)
            for label in ("decision", "latent", "none")
        },
        "turns_ambigqa": ambig_turns,
        "turns_constructed": built_turns,
        "clarification_ambigqa": clarification_coverage(ambig),
        "clarification_constructed": clarification_coverage(built),
        "lengths_ambigqa": {
            "direct": length_row(ambig, mode="direct"),
            "full": length_row(ambig, mode="full"),
            "two_stage": length_row(ambig, mode="two_stage"),
        },
        "lengths_on_five_answer_slice": {
            "n": len(paired),
            "direct": length_row(paired, mode="direct"),
            "five": length_row(paired, mode="five"),
            "full": length_row(paired, mode="full"),
            "two_stage": length_row(paired, mode="two_stage"),
        },
    }
    full_words = report["lengths_ambigqa"]["full"]["completion_words"]
    staged_words = report["lengths_ambigqa"]["two_stage"]["completion_words"]
    report["followup_completion_words_withheld"] = full_words - staged_words
    report["followup_completion_share_withheld"] = (
        round((full_words - staged_words) / full_words, 4) if full_words else 0.0
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_figure(
        ambig_turns["by_label"]["latent"],
        built_turns["by_label"]["latent"],
    )
    print(
        json.dumps(
            {
                "ambigqa_n": report["ambigqa_n"],
                "constructed_n": report["constructed_n"],
                "clarification_ambigqa": report["clarification_ambigqa"],
                "clarification_constructed": report["clarification_constructed"],
                "latent_ambigqa": report["turns_ambigqa"]["by_label"]["latent"],
                "latent_constructed": report["turns_constructed"]["by_label"]["latent"],
                "decision_ambigqa": report["turns_ambigqa"]["by_label"]["decision"],
                "lengths_ambigqa": report["lengths_ambigqa"],
                "lengths_on_five_answer_slice": report["lengths_on_five_answer_slice"],
                "withheld": report["followup_completion_words_withheld"],
                "withheld_share": report["followup_completion_share_withheld"],
                "all_ambigqa": report["turns_ambigqa"]["all"],
                "all_constructed": report["turns_constructed"]["all"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
