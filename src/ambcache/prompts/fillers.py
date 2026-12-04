"""Seeded neutral filler turns.

Called by src/ambcache/experiments/phase0.py. Reads JSONL objects with
fields user and assistant. A larger d uses a longer prefix of one draw.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ambcache.data.loader import repo_root

Message = dict[str, str]


def load_filler_pool(path: str) -> list[tuple[str, str]]:
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = repo_root() / file_path
    pairs: list[tuple[str, str]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        pairs.append((str(raw["user"]), str(raw["assistant"])))
    if not pairs:
        raise RuntimeError(f"No filler turns in {file_path}")
    return pairs


def filler_prefix(pool: list[tuple[str, str]], d_value: int, seed: int, item_id: str) -> list[Message]:
    rng = random.Random(f"{seed}:{item_id}")
    turns: list[Message] = []
    for _ in range(d_value):
        user, assistant = pool[rng.randrange(len(pool))]
        turns.append({"role": "user", "content": user})
        turns.append({"role": "assistant", "content": assistant})
    return turns
