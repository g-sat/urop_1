"""Second-turn policies, clarifying-question coverage, and string lengths.

Called by scripts/score_broad.py and tests/test_broad.py.
No other module scores a stored reading on the next turn, checks whether a
clarifying question names the divergent answers, or counts the follow-up
strings the label never reads.

Lengths are whitespace-separated words in the stored fields. They are not
provider usage objects. The hosted calls did not store a token bill.
"""

from __future__ import annotations

from ambiguity_layer.latent.decide import _normalize, classify, same_answer

ASK_IF_MANY = "ask_if_k_ge_2"
RULE = "ask_if_answers_differ"
STORE = "answer_and_store"
FORGET = "answer_and_forget"


def word_count(text: str) -> int:
    parts = (text or "").split()
    return len(parts)


def distinct_answers(answers: list[str]) -> list[str]:
    kept: list[str] = []
    for answer in answers:
        if not any(same_answer(answer, earlier) for earlier in kept):
            kept.append(answer)
    return kept


def question_from_answers(answers: list[str]) -> str:
    options = distinct_answers(answers)
    listed = "; ".join(options)
    return f"Which of these did you mean: {listed}?"


def question_from_readings(readings: list[str]) -> str:
    listed = "; ".join(readings)
    return f"Which of these readings did you mean: {listed}?"


def generic_question() -> str:
    return "Which one did you mean?"


def names_answer(question: str, answer: str) -> bool:
    """True when the normalized answer is a whole span of the question."""
    normalized_answer = _normalize(answer)
    if not normalized_answer:
        return False
    padded = f" {_normalize(question)} "
    return f" {normalized_answer} " in padded


def separates(question: str, answers: list[str]) -> bool:
    options = distinct_answers(answers)
    return len(options) >= 2 and all(names_answer(question, option) for option in options)


def followup_needed(readings: list[str], immediate_answers: list[str]) -> bool:
    """The label reads follow-up answers only after two immediate answers match."""
    if len(readings) < 2:
        return False
    return all(same_answer(immediate_answers[0], other) for other in immediate_answers[1:])


def completion_words(item: dict, *, followups: bool) -> int:
    total = sum(word_count(text) for text in item["readings"])
    total += sum(word_count(text) for text in item["immediate_answers"])
    if followups:
        total += word_count(item.get("followup") or "")
        total += sum(word_count(text) for text in item["followup_answers"])
    return total


def turn_policy(item: dict, policy: str) -> dict:
    """Score one policy on one item.

    turn2_match is the chance the follow-up equals the follow-up of the
    reading that produced the immediate answer. Store keeps that reading.
    Forget draws a reading uniformly, including the committed one.
    Ask spends a clarification turn and then uses the reading the user picks,
    so the follow-up matches that commitment.
    current_fixed is true when the sentence returned now is the only one
    the readings allow, or the user was asked before that sentence.
    """
    readings = item["readings"]
    immediate = item["immediate_answers"]
    follow = item["followup_answers"]
    label = classify(readings, immediate, follow)["label"]
    k = len(readings)
    if k < 1 or len(follow) != k:
        raise ValueError("readings and follow-up answers must align")

    committed = follow[0]
    forget_match = sum(same_answer(committed, other) for other in follow) / k
    current_shared = k < 2 or all(same_answer(immediate[0], other) for other in immediate[1:])

    if policy == ASK_IF_MANY:
        asked = k >= 2
        return {
            "policy": policy,
            "label": label,
            "clarification_turns": int(asked),
            "turn2_match": 1.0,
            "current_fixed": True,
        }
    if policy == RULE:
        asked = label == "decision"
        stored = label == "latent"
        return {
            "policy": policy,
            "label": label,
            "clarification_turns": int(asked),
            "turn2_match": 1.0 if asked or stored or current_shared else forget_match,
            "current_fixed": True if asked else current_shared,
        }
    if policy == STORE:
        return {
            "policy": policy,
            "label": label,
            "clarification_turns": 0,
            "turn2_match": 1.0,
            "current_fixed": current_shared,
        }
    if policy == FORGET:
        return {
            "policy": policy,
            "label": label,
            "clarification_turns": 0,
            "turn2_match": forget_match,
            "current_fixed": current_shared,
        }
    raise ValueError(f"unknown policy: {policy}")


def summarize_policies(items: list[dict]) -> dict:
    policies = (ASK_IF_MANY, RULE, STORE, FORGET)
    by_label: dict[str, list[dict]] = {"decision": [], "latent": [], "none": []}
    for item in items:
        label = classify(
            item["readings"],
            item["immediate_answers"],
            item["followup_answers"],
        )["label"]
        by_label[label].append(item)

    def block(group: list[dict]) -> dict:
        rows = {}
        for policy in policies:
            scored = [turn_policy(item, policy) for item in group]
            n = len(scored) or 1
            rows[policy] = {
                "n": len(scored),
                "mean_clarification_turns": round(
                    sum(row["clarification_turns"] for row in scored) / n, 4
                ),
                "mean_turn2_match": round(sum(row["turn2_match"] for row in scored) / n, 4),
                "current_fixed_rate": round(
                    sum(row["current_fixed"] for row in scored) / n, 4
                ),
            }
        return rows

    return {
        "all": block(items),
        "by_label": {label: block(group) for label, group in by_label.items() if group},
    }


def clarification_coverage(items: list[dict]) -> dict:
    """On decision items, which question text names every distinct answer."""
    decision = []
    for item in items:
        label = classify(
            item["readings"],
            item["immediate_answers"],
            item["followup_answers"],
        )["label"]
        if label == "decision":
            decision.append(item)

    answer_hits = 0
    reading_hits = 0
    generic_hits = 0
    for item in decision:
        answers = item["immediate_answers"]
        if separates(question_from_answers(answers), answers):
            answer_hits += 1
        if separates(question_from_readings(item["readings"]), answers):
            reading_hits += 1
        if separates(generic_question(), answers):
            generic_hits += 1
    n = len(decision)
    def rate(hits: int) -> float:
        return round(hits / n, 4) if n else 0.0

    return {
        "n_decision": n,
        "answer_list_names_every_answer": answer_hits,
        "reading_list_names_every_answer": reading_hits,
        "generic_names_every_answer": generic_hits,
        "answer_list_rate": rate(answer_hits),
        "reading_list_rate": rate(reading_hits),
        "generic_rate": rate(generic_hits),
    }


def length_row(items: list[dict], *, mode: str) -> dict:
    prompt_words = 0
    completion = 0
    calls = 0
    for item in items:
        question = word_count(item.get("question") or "")
        if mode == "direct":
            prompt_words += question + word_count("Answer the question in one short phrase.")
            first = item["immediate_answers"][0] if item["immediate_answers"] else ""
            completion += word_count(first)
            calls += 1
        elif mode == "five":
            prompt_words += question + word_count(
                "Write five short answers to the question, one per line."
            )
            completion += sum(word_count(text) for text in item["five_answers"])
            calls += 1
        elif mode == "full":
            prompt_words += question + word_count(
                "Propose up to three readings, one immediate answer per reading, "
                "one follow-up question, and one follow-up answer per reading."
            )
            completion += completion_words(item, followups=True)
            calls += 1
        elif mode == "two_stage":
            prompt_words += question + word_count(
                "Propose up to three readings and one immediate answer per reading."
            )
            completion += completion_words(item, followups=False)
            calls += 1
            if followup_needed(item["readings"], item["immediate_answers"]):
                prompt_words += question + word_count(
                    "The immediate answers match. Write one follow-up and one "
                    "answer to it under each reading."
                )
                prompt_words += sum(word_count(text) for text in item["readings"])
                prompt_words += sum(word_count(text) for text in item["immediate_answers"])
                completion += word_count(item.get("followup") or "")
                completion += sum(word_count(text) for text in item["followup_answers"])
                calls += 1
        else:
            raise ValueError(mode)
    n = len(items) or 1
    return {
        "n": len(items),
        "prompt_words": prompt_words,
        "completion_words": completion,
        "calls": calls,
        "mean_prompt_words": round(prompt_words / n, 2),
        "mean_completion_words": round(completion / n, 2),
        "mean_calls": round(calls / n, 4),
    }
