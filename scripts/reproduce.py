"""Rebuild every result file and paper figure from the stored answer lists. No API calls.

Run from the repo root:
    python scripts/reproduce.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Order matters: make_case_figures reads latent_eval.json, and
# make_ambigqa_score_figures reads baseline_metrics.json.
STEPS = [
    ["-m", "unittest", "tests.test_latent", "tests.test_broad", "tests.test_record"],
    ["scripts/eval_latent.py"],
    ["scripts/make_case_figures.py"],
    ["scripts/score_ambigqa_baselines.py"],
    ["scripts/tune_equivalence.py"],
    ["scripts/make_ambigqa_score_figures.py"],
    ["scripts/score_broad.py"],
    ["scripts/score_revise.py"],
]


def main() -> None:
    for step in STEPS:
        print(f"== {' '.join(step)}", flush=True)
        done = subprocess.run([sys.executable, *step], cwd=ROOT)
        if done.returncode != 0:
            raise SystemExit(f"failed: {' '.join(step)}")
    print("All outputs rebuilt. `git diff --stat results paper/figures` shows what changed.")


if __name__ == "__main__":
    main()
