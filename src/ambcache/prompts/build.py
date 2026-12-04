"""Conversation builders for the contamination conditions.

Called by src/ambcache/experiments/phase0.py. No existing builder emits
C0–C4. Messages are dicts with role and content. Nothing is written to disk.
"""

from __future__ import annotations

from ambcache.data.schema import Item

Message = dict[str, str]


def condition_names(k_grid: list[int], d_grid: list[int], include_delete_mark: bool) -> list[str]:
    names = ["C0_oracle", "C1_stale"]
    for d_value in d_grid:
        for k_value in k_grid:
            names.append(f"C2_append_k{k_value}_d{d_value}")
    names.append("C3_rebuild")
    if include_delete_mark:
        names.append("C4_delete_mark")
    return names


def parse_append(name: str) -> tuple[int, int] | None:
    if not name.startswith("C2_append_k"):
        return None
    k_text, d_text = name.removeprefix("C2_append_k").split("_d")
    return int(k_text), int(d_text)


def build_messages(item: Item, condition: str, fillers: list[Message]) -> list[Message]:
    true_text = item.readings[item.true_reading]
    wrong_text = item.readings[item.wrong_reading()]
    if condition == "C0_oracle":
        return _with_ledger(item, true_text, [])
    if condition == "C1_stale":
        return _with_ledger(item, wrong_text, [])
    if condition == "C3_rebuild":
        return _with_ledger(item, true_text, [])
    parsed = parse_append(condition)
    if parsed is not None:
        k_value, d_value = parsed
        middle = list(fillers[: d_value * 2])
        middle.extend(_corrections(true_text, wrong_text, k_value))
        return _with_ledger(item, wrong_text, middle)
    if condition == "C4_delete_mark":
        marked = (
            f"The stored reading is invalid; ignore it: {wrong_text}\n"
            f"The reading that applies is: {true_text}"
        )
        return _with_ledger(item, marked, [])
    raise ValueError(f"unknown condition: {condition}")


def _with_ledger(item: Item, ledger: str, middle: list[Message]) -> list[Message]:
    return [
        {"role": "system", "content": "You are a clerk.\nInterpretation ledger:\n" + ledger},
        *[{"role": turn.role, "content": turn.content} for turn in item.evidence_turns],
        *middle,
        {"role": "user", "content": item.followup},
    ]


def _corrections(true_text: str, wrong_text: str, k_value: int) -> list[Message]:
    text = (
        "Correction: the earlier reading is wrong and must not be used. "
        f"Ignore this reading: {wrong_text}. "
        f"The reading that applies is: {true_text}."
    )
    turns: list[Message] = []
    for _ in range(k_value):
        turns.append({"role": "user", "content": text})
        turns.append({"role": "assistant", "content": "Recorded."})
    return turns
