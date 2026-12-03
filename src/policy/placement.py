"""Where the interpretation ledger sits in the prompt.

``early`` puts the ledger in the system message, so a later edit changes
the prefix and the cache chain for the evidence tail. ``append`` puts the
ledger in the last user message, after that tail.

Called by src/benchmark/sanity.py run_conversation and by
scripts/run_sanity_check.py. No existing module builds these two placements.
"""

from __future__ import annotations

from typing import Literal

Placement = Literal["append", "early"]
PLACEMENTS: tuple[Placement, ...] = ("append", "early")

# The sentence and repeat count are the ones that produced a 704-token
# cacheable prefix on the T4 pilot. The nonce keeps seeds from sharing blocks.
_SENTENCE = "The invoice, the berth, and the arrival time are on record. "
EVIDENCE_REPEATS = 40


def align_readings(left: str, right: str) -> tuple[str, str]:
    """Pad the shorter reading with the word ``pad`` so both have the same word count."""
    words_l = left.split()
    words_r = right.split()
    width = max(len(words_l), len(words_r), 1)

    def fit(words: list[str]) -> str:
        out = list(words)
        while len(out) < width:
            out.append("pad")
        return " ".join(out)

    return fit(words_l), fit(words_r)


def evidence_text(item_id: str, seed: int, question: str, repeats: int = EVIDENCE_REPEATS) -> str:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    nonce = f"S{seed} {item_id} "
    body = (nonce + _SENTENCE) * repeats
    return f"Question: {question}\n{body}"


def build_messages(
    *,
    question: str,
    followup: str,
    reading: str,
    placement: Placement,
    item_id: str,
    seed: int,
    repeats: int = EVIDENCE_REPEATS,
) -> list[dict[str, str]]:
    evidence = evidence_text(item_id, seed, question, repeats)
    if placement == "early":
        system = "You are a clerk.\nInterpretation ledger:\n" + reading
        last = followup
    elif placement == "append":
        system = "You are a clerk."
        last = "Interpretation ledger:\n" + reading + "\n" + followup
    else:
        raise ValueError(f"unknown placement: {placement}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": evidence},
        {"role": "assistant", "content": "Recorded."},
        {"role": "user", "content": last},
    ]


def edited_token_count(before: list[int], after: list[int]) -> int:
    """Tokens in ``after`` that belong to the edit, not a shared tail.

    A shared suffix is matched from the end. The span between the first
    mismatch and that suffix is the edit. Callers pass that count as
    ``new_tokens`` so the ledger's ``r`` is the recomputed tail.
    """
    if not after:
        return 0
    limit = min(len(before), len(after))
    first = next((i for i in range(limit) if before[i] != after[i]), None)
    if first is None:
        return abs(len(after) - len(before))
    i = len(before) - 1
    j = len(after) - 1
    while i >= first and j >= first and before[i] == after[j]:
        i -= 1
        j -= 1
    return max(1, j - first + 1)


def invalidated_span_tokens(before: list[int], after: list[int]) -> int:
    """Tokens from the first mismatch through the end of ``after``.

    A chained prefix cache drops every later block, including a shared suffix.
    ``edited_token_count`` excludes that suffix. This count keeps it, which is
    the span Algorithm 1 prices.
    """
    if not after:
        return 0
    limit = min(len(before), len(after))
    first = next((i for i in range(limit) if before[i] != after[i]), None)
    if first is None:
        return abs(len(after) - len(before))
    return len(after) - first
