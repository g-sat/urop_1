"""Placement sanity check: message order, item selection, ledger attribution."""

from __future__ import annotations

import time

from benchmark.items import is_deferred_latent, select_latent_items
from benchmark.sanity import run_conversation, summarize
from metering.cache_telemetry import RequestCacheStats, parse_cached_tokens
from metering.joule_meter import JouleMeter
from metering.nvml_backend import FakeNvml
from policy.placement import align_readings, build_messages, edited_token_count


def _item() -> dict:
    return {
        "id": "latent_test",
        "gold": "latent",
        "question": "Did revenue grow?",
        "readings": ["the revenue line", "the profit line"],
        "immediate_answers": ["yes", "yes"],
        "followup": "Did profit grow?",
        "followup_answers": ["not stated", "yes"],
    }


def test_selects_fifty_deferred_latent_items() -> None:
    items = select_latent_items(50)
    assert len(items) == 50
    assert all(is_deferred_latent(item) for item in items)
    assert items == sorted(items, key=lambda item: item["id"])


def test_early_ledger_is_prefix_and_append_ledger_is_suffix() -> None:
    item = _item()
    left, _right = align_readings(item["readings"][0], item["readings"][1])
    early = build_messages(
        question=item["question"],
        followup=item["followup"],
        reading=left,
        placement="early",
        item_id=item["id"],
        seed=0,
    )
    append = build_messages(
        question=item["question"],
        followup=item["followup"],
        reading=left,
        placement="append",
        item_id=item["id"],
        seed=0,
    )
    assert left in early[0]["content"]
    assert left not in append[0]["content"]
    assert left in append[-1]["content"]
    assert early[1]["content"] == append[1]["content"]
    assert item["followup"] in early[-1]["content"]


def test_edited_token_count_keeps_the_shared_tail() -> None:
    before = [1, 2, 3, 9, 9, 4, 5, 6]
    after = [1, 2, 3, 8, 8, 4, 5, 6]
    assert edited_token_count(before, after) == 2


def test_created_cache_tokens_are_parsed() -> None:
    stats = parse_cached_tokens(
        {
            "usage": {
                "prompt_tokens": 735,
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": 0, "created_cache_tokens": 704},
            }
        }
    )
    assert stats.created_cache_tokens == 704
    assert stats.cached_tokens == 0


def test_early_edit_books_reprefill_and_append_edit_does_not() -> None:
    calls = {"n": 0}

    def request(messages: list[dict[str, str]]) -> RequestCacheStats:
        del messages
        time.sleep(0.03)
        calls["n"] += 1
        # Each conversation is prime then edit. Odd calls are primes.
        # Conversations alternate early, then append, in the test below.
        phase = "edit" if calls["n"] % 2 == 0 else "prime"
        which = "early" if calls["n"] <= 2 else "append"
        if phase == "prime":
            cached, created = 0, 704
        elif which == "early":
            cached, created = 0, 704
        else:
            cached, created = 704, 0
        return RequestCacheStats(
            prompt_tokens=735,
            completion_tokens=1,
            cached_tokens=cached,
            source="usage.prompt_tokens_details.cached_tokens",
            total_s=0.05,
            created_cache_tokens=created,
        )

    def tokenize(messages: list[dict[str, str]]) -> list[int]:
        early = "Interpretation ledger:" in messages[0]["content"]
        reading = messages[0]["content"] if early else messages[-1]["content"]
        profit = "the profit line" in reading
        if early:
            return [7 if profit else 3, *range(100, 800)]
        tail = [9] * 40 if profit else [3] * 40
        return [*range(100, 800), *tail]

    backend = FakeNvml()
    backend.energy_mj_value = None
    backend.power_mw_value = 60_000
    item = _item()
    with JouleMeter(backend=backend, poll_s=0.005, gpu_indices=[0]) as meter:
        early = run_conversation(
            item, seed=0, placement="early", request_fn=request, meter=meter, tokenize_fn=tokenize
        )
        append = run_conversation(
            item, seed=0, placement="append", request_fn=request, meter=meter, tokenize_fn=tokenize
        )
    assert early.turns[1].cached_tokens == 0
    assert early.turns[1].created_cache_tokens == 704
    assert early.turns[1].e_reprefill_invalidation > early.turns[1].e_prefill_init
    assert append.turns[1].cached_tokens == 704
    assert append.turns[1].e_reprefill_invalidation == 0.0
    summary = summarize([early, append], [0])
    assert summary["paper_figure"] is False
    assert summary["by_placement"]["early"]["edit_e_reprefill_j_sum_across_items"]["n"] == 1
