"""Unified ask / record / keep prompts and the same-run cutoff.

No earlier test builds these three actions or chooses from their joules.
"""

from __future__ import annotations

from ambcache.data.schema import Item
from ambcache.experiments.unified import action_summary, algorithm1_action
from ambcache.prompts.unified import ask_followup_messages, keep_messages, record_messages


def _item() -> Item:
    return Item(
        id="u1",
        evidence_turns=[{"role": "user", "content": "When?"}, {"role": "assistant", "content": "Later."}],
        question="When?",
        readings={"A": "morning reading", "B": "evening reading"},
        shared_answer="Later.",
        true_reading="A",
        followup="Which part of the day?",
        followup_gold={"A": "morning-answer", "B": "evening-answer"},
        source="authored",
        validated=False,
    )


def test_record_commits_the_true_reading_and_keep_leaves_the_wrong_one() -> None:
    item = _item()
    recorded = record_messages(item)[-1]["content"]
    assert "morning-answer" in recorded
    assert "evening-answer" not in recorded
    kept = keep_messages(item)
    assert "evening-answer" in kept[0]["content"]
    assert "morning-answer" in kept[3]["content"]
    assert kept[-1]["content"].startswith("Copy the follow-up")


def test_ask_followup_includes_the_scripted_true_reading() -> None:
    messages = ask_followup_messages(_item(), "Morning or evening?")
    assert messages[-3]["content"] == "Morning or evening?"
    assert "morning-answer" in messages[-2]["content"]
    assert "Follow-up:" in messages[-1]["content"]


def test_equal_joules_record_and_a_cheaper_ask_asks() -> None:
    tied = algorithm1_action(5.0, 5.0, q=1.0)
    assert tied["action"] == "ANSWER_AND_RECORD"
    assert tied["tau"] == 1.0
    cheaper_ask = algorithm1_action(4.0, 5.0, q=1.0)
    assert cheaper_ask["action"] == "ASK"
    rows = [
        {"action": "ASK", "joules_idle_sub": 4.0, "contains_true": True},
        {"action": "ASK", "joules_idle_sub": 6.0, "contains_true": False},
        {"action": "ANSWER_AND_RECORD", "joules_idle_sub": 5.0, "contains_true": True},
    ]
    summary = action_summary(rows)
    assert summary["ASK"]["mean_j"] == 5.0
    assert summary["ASK"]["accuracy"] == 0.5
    assert summary["ANSWER_AND_RECORD"]["n_correct"] == 1.0
