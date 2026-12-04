"""Write the unvalidated annotation sheet for every authored latent item.

The user runs this file. It reads the authored pool and writes
data/ambcache/annotation_sheet.jsonl. Every row has validated false.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ambcache.data.validation import authored_latent_items, write_jsonl  # noqa: E402


def main() -> int:
    rows = authored_latent_items()
    path = ROOT / "data" / "ambcache" / "annotation_sheet.jsonl"
    write_jsonl(path, rows)
    print(f"wrote {len(rows)} unvalidated items to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
