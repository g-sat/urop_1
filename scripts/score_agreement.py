"""Score two annotators.

The user runs this after filling data/ambcache/annotation_sheet.jsonl.
Writes results/validation/agreement.json. human_validated stays false.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ambcache.data.validation import score_annotations  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cohen kappa and Krippendorff alpha")
    parser.add_argument("--sheet", default="data/ambcache/annotation_sheet.jsonl")
    parser.add_argument("--out", default="results/validation/agreement.json")
    args = parser.parse_args(argv)
    sheet = Path(args.sheet)
    if not sheet.is_absolute():
        sheet = ROOT / sheet
    rows = [json.loads(line) for line in sheet.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = score_annotations(rows)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"kappa_valid {report['cohen_kappa_valid']:.3f}  "
        f"alpha_reading {report['krippendorff_alpha_reading']}  "
        f"agreed {report['n_agreed_reading']} of {report['n_paired']}"
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
