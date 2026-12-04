"""Load Phase 0 items from JSONL or from the authored latent pool.

Called by scripts/run_phase0.py. The authored adapter reads
benchmark.items.select_latent_items. Those dicts have readings as a list,
not {A, B}, and they have no true_reading. This module writes nothing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ambcache.data.schema import Item, Phase0Config


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_items(config: Phase0Config) -> list[Item]:
    if config.items_path:
        path = Path(config.items_path)
        if not path.is_absolute():
            path = repo_root() / path
        return load_jsonl(path)
    return load_authored(config.authored_n)


def load_jsonl(path: Path) -> list[Item]:
    items = [Item.model_validate(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not items:
        raise RuntimeError(f"No items in {path}")
    return items


def load_authored(n: int) -> list[Item]:
    """First n deferred-latent authored items, in id order.

    Reading A is the first listed reading. Evidence is the question plus the
    shared immediate answer. The source file has neither a true reading nor
    an evidence dialogue.
    """
    root = repo_root()
    src = root / "src"
    for entry in (str(src), str(root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    from benchmark.items import select_latent_items

    return [adapt_authored(raw) for raw in select_latent_items(n)]


def adapt_authored(raw: dict) -> Item:
    readings = [str(value) for value in raw["readings"]]
    immediate = [str(value) for value in raw["immediate_answers"]]
    follow = [str(value) for value in raw["followup_answers"]]
    question = str(raw["question"])
    return Item(
        id=str(raw["id"]),
        evidence_turns=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": immediate[0]},
        ],
        question=question,
        readings={"A": readings[0], "B": readings[1]},
        shared_answer=immediate[0],
        true_reading="A",
        followup=str(raw["followup"]),
        followup_gold={"A": follow[0], "B": follow[1]},
        source="authored",
        validated=False,
        annotators=[],
    )
