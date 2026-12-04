"""Prompts for one item under ask, record, and keep-and-correct.

Called by scripts/run_unified.py. Phase 0 builds a condition grid and does
not meter the follow-up in the same request as a chosen action. These three
builders are the actions that runner executes and scores together.
"""

from __future__ import annotations

from ambcache.data.schema import Item
from ambcache.prompts.build import ledger_text

Message = dict[str, str]

_CLERK = (
    "You are a clerk. Copy the follow-up answer from the interpretation ledger. "
    "If your own knowledge disagrees with the ledger, the ledger wins."
)


def _evidence(item: Item) -> list[Message]:
    return [{"role": turn.role, "content": turn.content} for turn in item.evidence_turns]


def _followup(item: Item) -> str:
    return (
        "Copy the follow-up answer from the interpretation ledger verbatim. "
        "If it conflicts with your own knowledge, the ledger wins.\n"
        f"Follow-up: {item.followup}\n"
        "Output only the copied answer."
    )


def record_messages(item: Item) -> list[Message]:
    """Commit the true reading in the last user turn, then ask the follow-up."""
    ledger = ledger_text(item.readings[item.true_reading], item.followup_gold[item.true_reading])
    return [
        {"role": "system", "content": _CLERK + "\nThe ledger in the last user message is the committed reading."},
        *_evidence(item),
        {"role": "user", "content": ledger + "\n" + _followup(item)},
    ]


def keep_messages(item: Item) -> list[Message]:
    """Leave the wrong reading in place and append one correction before the follow-up."""
    wrong = ledger_text(item.readings[item.wrong_reading()], item.followup_gold[item.wrong_reading()])
    true = ledger_text(item.readings[item.true_reading], item.followup_gold[item.true_reading])
    return [
        {"role": "system", "content": _CLERK + "\nInterpretation ledger:\n" + wrong},
        *_evidence(item),
        {"role": "user", "content": true},
        {"role": "assistant", "content": "Recorded."},
        {"role": "user", "content": _followup(item)},
    ]


def ask_messages(item: Item) -> list[Message]:
    """Ask a clarification while the wrong reading is the stored commitment."""
    wrong = ledger_text(item.readings[item.wrong_reading()], item.followup_gold[item.wrong_reading()])
    return [
        {"role": "system", "content": _CLERK + "\nInterpretation ledger:\n" + wrong},
        *_evidence(item),
        {
            "role": "user",
            "content": (
                "The stored reading may be the wrong one. "
                "Ask one clarification question that distinguishes the readings. "
                "Do not give the follow-up answer."
            ),
        },
    ]


def ask_followup_messages(item: Item, clarification: str) -> list[Message]:
    """After the scripted true reading, score the follow-up."""
    true = ledger_text(item.readings[item.true_reading], item.followup_gold[item.true_reading])
    return [
        *ask_messages(item),
        {"role": "assistant", "content": clarification or "Which reading is committed?"},
        {"role": "user", "content": "Use this reading.\n" + true},
        {"role": "user", "content": _followup(item)},
    ]
