"""Draw ask / suffix-replace / rebuild / keep regions from a scenario YAML.

The user runs this file. It reads configs/decision_scenario.yaml, which
states that the joules and the error rate were not measured together.
Writes one PDF and one PNG under results/regions/. No tail curve is invented.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ambcache.policy.regions import Scenario, rebuild_versus_keep_crossover  # noqa: E402

COLORS = {
    "ask": "#4c78a8",
    "suffix_replace": "#54a24b",
    "prefix_rebuild": "#e45756",
    "keep_and_correct": "#f2cf5b",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot decision regions for a stated scenario")
    parser.add_argument("--config", default="configs/decision_scenario.yaml")
    parser.add_argument("--out", default="results/regions/decision_regions")
    args = parser.parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    scenario = Scenario(
        suffix_replace_j=float(raw["suffix_replace_j"]),
        prefix_replace_j=float(raw["prefix_replace_j"]),
        keep_error_rate=float(raw["keep_error_rate"]),
        keep_edit_j=float(raw["keep_edit_j"]),
        c_ask_j=float(raw["c_ask_j"]),
        measured_jointly=bool(raw["measured_jointly"]),
    )
    wrong_max = float(raw["wrong_answer_j_max"])
    grid = 80
    qs = [index / (grid - 1) for index in range(grid)]
    wrongs = [wrong_max * index / (grid - 1) for index in range(grid)]
    names = list(COLORS)
    image = [[names.index(scenario.choose(q, wrong)) for q in qs] for wrong in wrongs]
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    axis.imshow(
        image,
        origin="lower",
        aspect="auto",
        cmap=ListedColormap([COLORS[name] for name in names]),
        vmin=-0.5,
        vmax=len(names) - 0.5,
        extent=(0, 1, 0, wrong_max),
    )
    axis.set_xlabel("q  (probability the stored reading is wrong)")
    axis.set_ylabel("Cost of a wrong follow-up (J)")
    axis.set_title("Scenario regions, not a joint measurement")
    axis.legend(
        handles=[Patch(color=COLORS[name], label=name.replace("_", " ")) for name in names],
        frameon=False,
        fontsize=8,
        loc="upper right",
    )
    crossover = rebuild_versus_keep_crossover(
        scenario.suffix_replace_j,
        scenario.prefix_replace_j,
        scenario.keep_error_rate,
    )
    figure.text(
        0.01,
        0.01,
        f"Rebuild meets keep near {crossover:.0f} J if suffix replacement is unavailable. "
        "Suffix replacement is available here and has task loss 0.",
        fontsize=7,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out.with_suffix(".pdf"))
    figure.savefig(out.with_suffix(".png"))
    plt.close(figure)
    print(out.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
