"""One sanity conversation: prime reading A, then edit the ledger to reading B.

Called by scripts/run_sanity_check.py. No existing runner records both
placements into the four-bucket ledger.

Seeds repeat the same items so the reported standard deviation is energy
noise, not a new sample of questions. ``paper_figure`` stays false.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from metering.cache_telemetry import RequestCacheStats
from metering.joule_meter import EnergyReading, JouleMeter, PhaseWindow
from metering.ledger import ConversationLedger
from policy.placement import Placement, align_readings, build_messages, edited_token_count

RequestFn = Callable[[list[dict[str, str]]], RequestCacheStats]
TokenizeFn = Callable[[list[dict[str, str]]], list[int]]


def mean_std(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return {"mean": mean, "std": 0.0, "n": n}
    var = sum((value - mean) ** 2 for value in values) / (n - 1)
    return {"mean": mean, "std": math.sqrt(var), "n": n}


def _reading_pair(item: dict[str, Any]) -> tuple[str, str]:
    readings = [str(x) for x in item["readings"]]
    return align_readings(readings[0], readings[1])


def new_tokens_for_edit(
    before_ids: list[int] | None,
    after_ids: list[int] | None,
    *,
    placement: Placement,
    uncached: int,
) -> int:
    """How many uncached tokens are new text rather than a recomputed tail."""
    if before_ids is not None and after_ids is not None:
        return min(uncached, edited_token_count(before_ids, after_ids))
    if placement == "append":
        return uncached
    return min(32, uncached)


def run_conversation(
    item: dict[str, Any],
    *,
    seed: int,
    placement: Placement,
    request_fn: RequestFn,
    meter: JouleMeter,
    tokenize_fn: TokenizeFn | None = None,
    repeats: int | None = None,
) -> ConversationLedger:
    reading_a, reading_b = _reading_pair(item)
    common = {
        "question": str(item["question"]),
        "followup": str(item["followup"]),
        "placement": placement,
        "item_id": str(item["id"]),
        "seed": seed,
    }
    if repeats is not None:
        common["repeats"] = repeats
    primed = build_messages(reading=reading_a, **common)
    edited = build_messages(reading=reading_b, **common)
    before_ids = _try_tokenize(tokenize_fn, primed)
    after_ids = _try_tokenize(tokenize_fn, edited)

    repeat_tag = f"/n{repeats}" if repeats is not None else ""
    ledger = ConversationLedger(f"{item['id']}/s{seed}{repeat_tag}/{placement}")
    prime_stats, prime_energy = _timed(meter, f"{placement}-prime", request_fn, primed)
    uncached_prime = max(0, (prime_stats.prompt_tokens or 0) - (prime_stats.cached_tokens or 0))
    ledger.add_turn(
        turn_index=0,
        cache=prime_stats,
        prefill=prime_energy,
        decode=None,
        new_tokens=uncached_prime,
    )
    edit_stats, edit_energy = _timed(meter, f"{placement}-edit", request_fn, edited)
    uncached_edit = max(0, (edit_stats.prompt_tokens or 0) - (edit_stats.cached_tokens or 0))
    ledger.add_turn(
        turn_index=1,
        cache=edit_stats,
        prefill=edit_energy,
        decode=None,
        new_tokens=new_tokens_for_edit(
            before_ids,
            after_ids,
            placement=placement,
            uncached=uncached_edit,
        ),
    )
    ledger.mark_intent_resolved(True)
    return ledger


def _try_tokenize(
    tokenize_fn: TokenizeFn | None,
    messages: list[dict[str, str]],
) -> list[int] | None:
    if tokenize_fn is None:
        return None
    try:
        return list(tokenize_fn(messages))
    except Exception:
        return None


def _timed(
    meter: JouleMeter,
    phase: str,
    request_fn: RequestFn,
    messages: list[dict[str, str]],
) -> tuple[RequestCacheStats, EnergyReading]:
    t0 = meter.now()
    stats = request_fn(messages)
    t1 = meter.now()
    if stats.cached_tokens is None or stats.prompt_tokens is None:
        raise RuntimeError(
            "The engine response has no prompt_tokens or cached_tokens. "
            "Start vLLM with --enable-prefix-caching and --enable-prompt-tokens-details."
        )
    return stats, meter.integrate(PhaseWindow(phase, t0, t1))


def summarize(ledgers: Sequence[ConversationLedger], seeds: Sequence[int]) -> dict[str, Any]:
    """Mean ± sample std across seeds, of the sum over items in that seed."""
    by_placement: dict[str, Any] = {}
    placements = sorted({_placement_of(ledger) for ledger in ledgers})
    for placement in placements:
        per_seed_reprefill: list[float] = []
        per_seed_init: list[float] = []
        per_seed_jpri: list[float] = []
        edit_hit_rates: list[float] = []
        edit_seconds: list[float] = []
        for seed in seeds:
            group = [
                ledger
                for ledger in ledgers
                if _placement_of(ledger) == placement and _seed_of(ledger) == seed
            ]
            per_seed_reprefill.append(
                sum(
                    ledger.turns[1].e_reprefill_invalidation
                    for ledger in group
                    if len(ledger.turns) > 1
                )
            )
            per_seed_init.append(
                sum(ledger.turns[0].e_prefill_init for ledger in group if ledger.turns)
            )
            jpri_values = [ledger.totals()["jpri"] for ledger in group]
            per_seed_jpri.append(
                sum(jpri_values) / len(jpri_values) if jpri_values else float("nan")
            )
        for ledger in ledgers:
            if _placement_of(ledger) != placement or len(ledger.turns) < 2:
                continue
            edit = ledger.turns[1]
            if edit.hit_rate is not None:
                edit_hit_rates.append(edit.hit_rate)
            if edit.total_s is not None:
                edit_seconds.append(edit.total_s)
        by_placement[placement] = {
            "edit_e_reprefill_j_sum_across_items": mean_std(per_seed_reprefill),
            "prime_e_prefill_init_j_sum_across_items": mean_std(per_seed_init),
            "jpri_mean_across_items": mean_std(per_seed_jpri),
            "edit_hit_rate": mean_std(edit_hit_rates),
            "edit_total_s": mean_std(edit_seconds),
        }
    return {
        "paper_figure": False,
        "human_validated": False,
        "max_tokens": 1,
        "energy_note": (
            "Each request generates one token. Its joules are booked to prefill. "
            "Decode and wasted-branch buckets stay at zero in this sanity check."
        ),
        "by_placement": by_placement,
    }


def _placement_of(ledger: ConversationLedger) -> str:
    return ledger.conversation_id.rsplit("/", 1)[-1]


def _seed_of(ledger: ConversationLedger) -> int:
    parts = ledger.conversation_id.split("/")
    token = parts[1] if len(parts) > 1 else "s0"
    return int(token.removeprefix("s"))
