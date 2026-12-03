"""Put this repo's src/ ahead of any other top-level benchmark package.

Called by scripts/run_length_sweep.py, scripts/run_live_policy.py, and
scripts/kaggle_two_models.py before they import benchmark or metering.
Kaggle ships a different package named benchmark. Inserting the repo root
first makes `import benchmark` hit that package. This module reads no
data files and writes none.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
_OURS = ("benchmark", "metering", "policy", "theory")


def pin() -> None:
    src = str(SRC)
    for name in list(sys.modules):
        top = name.split(".", 1)[0]
        if top not in _OURS:
            continue
        mod = sys.modules[name]
        path = str(getattr(mod, "__file__", "") or "")
        if path.startswith(src):
            continue
        del sys.modules[name]
    sys.path[:] = [entry for entry in sys.path if entry not in {src, str(ROOT)}]
    # src first so `benchmark` is this repo, then the repo root for ambiguity_layer.
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, src)
