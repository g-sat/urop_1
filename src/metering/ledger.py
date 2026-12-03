"""Four-bucket energy ledger: init prefill, re-prefill, active decode, wasted decode."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from metering.cache_telemetry import RequestCacheStats
from metering.joule_meter import EnergyReading

ATTRIBUTION_NOTE = (
    "E_reprefill_invalidation uses linear token share "
    "r / (prompt_tokens - cached_tokens) of the turn's prefill energy, "
    "where r = (prompt_tokens - cached_tokens) - new_tokens. "
    "Prefill cost is not linear. theory.cost.PrefillCost is C(L)=alpha*L+beta*L^2, "
    "used by the ask/answer threshold. This ledger share stays linear."
)


def _safe(n: int | None) -> int:
    return 0 if n is None else int(n)


@dataclass
class TurnRecord:
    conversation_id: str
    turn_index: int
    phase_prefill: str = "prefill"
    phase_decode: str = "decode"
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    new_tokens: int = 0
    e_prefill_j: float = 0.0
    e_decode_j: float = 0.0
    e_prefill_idle_sub_j: float = 0.0
    e_decode_idle_sub_j: float = 0.0
    e_prefill_init: float = 0.0
    e_reprefill_invalidation: float = 0.0
    e_decode_active: float = 0.0
    e_wasted_branch: float = 0.0
    wasted: bool = False
    ttft_s: float | None = None
    total_s: float | None = None
    hit_rate: float | None = None
    created_cache_tokens: int = 0
    under_resolved_prefill: bool = False
    under_resolved_decode: bool = False
    energy_source: str = ""
    cache_source: str = ""
    attribution: str = ATTRIBUTION_NOTE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _split_prefill(
    prompt_tokens: int,
    cached_tokens: int,
    new_tokens: int,
    e_prefill: float,
) -> tuple[float, float, int]:
    """Return (e_init, e_reprefill, r)."""
    uncached = max(0, prompt_tokens - cached_tokens)
    if uncached <= 0:
        return 0.0, 0.0, 0
    r = max(0, uncached - max(0, new_tokens))
    share = r / uncached
    e_re = e_prefill * share
    e_init = e_prefill - e_re
    return e_init, e_re, r


class ConversationLedger:
    def __init__(self, conversation_id: str) -> None:
        self.conversation_id = conversation_id
        self.turns: list[TurnRecord] = []
        self.intent_resolved: bool = False

    def add_turn(
        self,
        *,
        turn_index: int,
        cache: RequestCacheStats,
        prefill: EnergyReading | None,
        decode: EnergyReading | None,
        new_tokens: int | None = None,
        metrics_hit_rate: float | None = None,
    ) -> TurnRecord:
        prompt = _safe(cache.prompt_tokens)
        cached = _safe(cache.cached_tokens)
        completion = _safe(cache.completion_tokens)
        if new_tokens is None:
            new_tokens = max(0, prompt - cached)
        e_pre = prefill.joules if prefill else 0.0
        e_dec = decode.joules if decode else 0.0
        e_init, e_re, _r = _split_prefill(prompt, cached, new_tokens, e_pre)
        hit = None
        if prompt > 0:
            hit = cached / prompt
        if metrics_hit_rate is not None:
            hit = metrics_hit_rate
        rec = TurnRecord(
            conversation_id=self.conversation_id,
            turn_index=turn_index,
            prompt_tokens=prompt,
            cached_tokens=cached,
            completion_tokens=completion,
            new_tokens=new_tokens,
            e_prefill_j=e_pre,
            e_decode_j=e_dec,
            e_prefill_idle_sub_j=prefill.joules_idle_subtracted if prefill else 0.0,
            e_decode_idle_sub_j=decode.joules_idle_subtracted if decode else 0.0,
            e_prefill_init=e_init,
            e_reprefill_invalidation=e_re,
            e_decode_active=e_dec,
            e_wasted_branch=0.0,
            ttft_s=cache.ttft_s,
            total_s=cache.total_s,
            hit_rate=hit,
            created_cache_tokens=_safe(cache.created_cache_tokens),
            under_resolved_prefill=bool(prefill.under_resolved) if prefill else False,
            under_resolved_decode=bool(decode.under_resolved) if decode else False,
            energy_source=(prefill.energy_source if prefill else "")
            or (decode.energy_source if decode else ""),
            cache_source=cache.source,
        )
        self.turns.append(rec)
        return rec

    def mark_wasted(self, turn: int | TurnRecord) -> TurnRecord:
        rec = self.turns[turn] if isinstance(turn, int) else turn
        rec.wasted = True
        rec.e_wasted_branch = rec.e_decode_active
        rec.e_decode_active = 0.0
        return rec

    def mark_intent_resolved(self, resolved: bool = True) -> None:
        self.intent_resolved = resolved

    def totals(self) -> dict[str, float]:
        keys = (
            "e_prefill_init",
            "e_reprefill_invalidation",
            "e_decode_active",
            "e_wasted_branch",
        )
        out = {k: sum(getattr(t, k) for t in self.turns) for k in keys}
        out["e_conversation"] = sum(out.values())
        n_intent = 1.0 if self.intent_resolved else 0.0
        out["jpri"] = out["e_conversation"] / n_intent if n_intent else float("nan")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "intent_resolved": self.intent_resolved,
            "totals": self.totals(),
            "attribution": ATTRIBUTION_NOTE,
            "turns": [t.to_dict() for t in self.turns],
        }

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def write_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [t.to_dict() for t in self.turns]
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def write_run_csv(path: Path, ledgers: list[ConversationLedger]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [t.to_dict() for led in ledgers for t in led.turns]
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
