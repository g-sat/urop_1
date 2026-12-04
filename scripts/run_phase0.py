"""Run the Phase 0 contamination experiment.

The user runs this file. It reads a Phase0 YAML config and writes
results/phase0_contamination/<timestamp>/. No earlier script scores
append-correction against a clean rebuild.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ambcache.data.schema import load_phase0_config  # noqa: E402
from ambcache.experiments.phase0 import run_phase0  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 0 contamination go/no-go")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None, help="Existing run directory to continue")
    args = parser.parse_args(argv)
    config = load_phase0_config(Path(args.config))
    resume = Path(args.resume) if args.resume else None
    print(run_phase0(config, resume))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
