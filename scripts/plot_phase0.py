"""Draw the Phase 0 accuracy heatmap from one model summary.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ambcache.analysis.figures import plot_accuracy_heatmap  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot Phase 0 append-accuracy heatmap")
    parser.add_argument("--summary", required=True)
    args = parser.parse_args(argv)
    summary_path = Path(args.summary)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    pdf_path = summary_path.with_name("accuracy_kd.pdf")
    png_path = summary_path.with_name("accuracy_kd.png")
    plot_accuracy_heatmap(summary, pdf_path, png_path)
    print(pdf_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
