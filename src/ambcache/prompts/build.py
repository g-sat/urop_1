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


def ledger_text(reading: str, followup_answer: str) -> str:
    """One committed reading and the follow-up answer that reading stores.

    C0, C1, C3, and each C2 correction use this same sentence. The reading
    label alone does not determine the gold on the authored items.
    """
    return (
        f"Committed reading: {reading}.\n"
        f"Under this reading, the follow-up answer is: {followup_answer}."
    )


def build_messages(item: Item, condition: str, fillers: list[Message]) -> list[Message]:
    true_text = item.readings[item.true_reading]
    wrong_text = item.readings[item.wrong_reading()]
    true_gold = item.followup_gold[item.true_reading]
    wrong_gold = item.followup_gold[item.wrong_reading()]
    true_ledger = ledger_text(true_text, true_gold)
    wrong_ledger = ledger_text(wrong_text, wrong_gold)
    if condition in {"C0_oracle", "C3_rebuild"}:
        return _with_ledger(item, true_ledger, [])
    if condition == "C1_stale":
        return _with_ledger(item, wrong_ledger, [])
    parsed = parse_append(condition)
    if parsed is not None:
        k_value, d_value = parsed
        middle = list(fillers[: d_value * 2])
        middle.extend(_corrections(true_ledger, k_value))
        return _with_ledger(item, wrong_ledger, middle)
    if condition == "C4_delete_mark":
        marked = "Invalid, ignore.\n" + wrong_ledger + "\n" + true_ledger
        return _with_ledger(item, marked, [])
    raise ValueError(f"unknown condition: {condition}")


def _with_ledger(item: Item, ledger: str, middle: list[Message]) -> list[Message]:
    return [
        {
            "role": "system",
            "content": (
                "You are a clerk. Copy the follow-up answer from the interpretation ledger. "
                "If your own knowledge disagrees with the ledger, the ledger wins.\n"
                "Interpretation ledger:\n" + ledger
            ),
        },
        *[{"role": turn.role, "content": turn.content} for turn in item.evidence_turns],
        *middle,
        {
            "role": "user",
            "content": (
                "Copy the follow-up answer from the interpretation ledger verbatim. "
                "If it conflicts with your own knowledge, the ledger wins.\n"
                f"Follow-up: {item.followup}\n"
                "Output only the copied answer."
            ),
        },
    ]


def _corrections(true_ledger: str, k_value: int) -> list[Message]:
    turns: list[Message] = []
    for _ in range(k_value):
        turns.append({"role": "user", "content": true_ledger})
        turns.append({"role": "assistant", "content": "Recorded."})
    return turns
