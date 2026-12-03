"""Reading list kept outside the reply, then edited before the next prompt.

Called by scripts/score_revise.py and tests/test_record.py.
No other module deletes a rejected reading from the next model input.
The first answer stays. The follow-up answers are never copied into a prompt.
"""

from __future__ import annotations

from ambiguity_layer.latent.decide import _normalize, classify

STORE = "store_forever"
FORGET_PROMPT = "forget_prompt"
DELETE = "delete"
ASK_REBUILD = "ask_rebuild"
POLICIES = (STORE, FORGET_PROMPT, DELETE, ASK_REBUILD)


def contains_span(haystack: str, needle: str) -> bool:
    normalized = _normalize(needle)
    if not normalized:
        return False
    return f" {normalized} " in f" {_normalize(haystack)} "


def select_message(reading: str, followup: str) -> str:
    return f"I mean {reading}. {followup}"


def chosen_index(message: str, readings: list[str]) -> int | None:
    """Longest reading that appears as a whole span. None if the choice is tied."""
    hits = [index for index, reading in enumerate(readings) if contains_span(message, reading)]
    if not hits:
        return None
    longest = max(len(_normalize(readings[index])) for index in hits)
    top = [index for index in hits if len(_normalize(readings[index])) == longest]
    if len(top) != 1:
        return None
    return top[0]


def _uniform_followup(answers: list[str]) -> bool:
    from ambiguity_layer.latent.decide import same_answer

    return all(same_answer(answers[0], other) for other in answers[1:])


def usable_latent(item: dict) -> bool:
    """A second message can name either reading, and the first answer names neither."""
    readings = [str(reading) for reading in item["readings"]]
    immediate = [str(answer) for answer in item["immediate_answers"]]
    follow_answers = [str(answer) for answer in item["followup_answers"]]
    followup = str(item.get("followup") or "")
    if len(readings) < 2 or len(immediate) != len(readings) or len(follow_answers) != len(readings):
        return False
    if classify(readings, immediate, follow_answers)["label"] != "latent":
        return False
    if _uniform_followup(follow_answers):
        return False
    question = str(item.get("question") or "")
    if any(contains_span(immediate[0], reading) for reading in readings):
        return False
    if any(contains_span(question, reading) or contains_span(followup, reading) for reading in readings):
        return False
    for index, reading in enumerate(readings):
        if chosen_index(select_message(reading, followup), readings) != index:
            return False
    return True


def build_prompt(item: dict, policy: str, chosen: int, committed: int = 0) -> dict:
    """Assemble the next input.

    committed is the reading used for the first answer. chosen is the reading
    the second message names. Store and the forget prompt keep the committed
    reading in the text. Delete and ask-then-rebuild put only the chosen
    reading in the reading record. Ask-then-rebuild has already spent one turn.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    readings = [str(reading) for reading in item["readings"]]
    if not 0 <= chosen < len(readings) or not 0 <= committed < len(readings):
        raise ValueError("reading index out of range")
    question = str(item.get("question") or "")
    immediate = str(item["immediate_answers"][committed])
    followup = str(item.get("followup") or "")
    turns = 1 if policy == ASK_REBUILD else 0
    # The sentence that names the chosen reading is applied to the record
    # before this prompt is built. It is not left in the text the model sees.
    lines = [
        f"The user asked: {question}",
        f"You answered: {immediate}",
    ]
    if policy in {STORE, FORGET_PROMPT}:
        lines.append(f"You kept this reading: {readings[committed]}")
    else:
        lines.append(f"Reading record: {readings[chosen]}")
    lines.append(f"The user now asks: {followup}")
    if policy == FORGET_PROMPT:
        lines.append(
            f'Ignore and forget the reading "{readings[committed]}". Do not use it.'
        )
    lines.append("Answer in one short phrase.")
    if policy in {DELETE, ASK_REBUILD}:
        lines.append("Use only the reading record.")
    prompt = "\n".join(lines)
    rejected = [reading for index, reading in enumerate(readings) if index != chosen]
    return {
        "policy": policy,
        "prompt": prompt,
        "clarification_turns": turns,
        "chosen": chosen,
        "committed": committed,
        "rejected_in_prompt": any(contains_span(prompt, reading) for reading in rejected),
        "chosen_in_prompt": contains_span(prompt, readings[chosen]),
    }


def score_reply(
    reply: str,
    chosen_reading: str,
    rejected: list[str],
    chosen_answer: str,
    rejected_answers: list[str] | None = None,
) -> dict:
    """Score a model reply. The reply is not produced here."""
    rejected_answers = rejected_answers or []
    return {
        "contaminated": any(contains_span(reply, reading) for reading in rejected),
        "matches_chosen_answer": contains_span(reply, chosen_answer),
        "matches_rejected_answer": any(
            contains_span(reply, answer) for answer in rejected_answers if str(answer).strip()
        ),
        "names_chosen_reading": contains_span(reply, chosen_reading),
    }
