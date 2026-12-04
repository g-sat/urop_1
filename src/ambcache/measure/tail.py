"""Build a prompt of a chosen token length and accept only a real miss.

Called by scripts/run_controlled_tail.py. The repeat-count sweep does not
do this: its uncached length is not the requested tail. A point is kept
only when the edit's uncached token count is within one cache block of
the requested length.
"""

from __future__ import annotations

from collections.abc import Callable

BLOCK = 16
_UNIT = "north south east west "


def length_band(values: list[float]) -> dict[str, float | int | None]:
    """Mean, sample sd, and a normal 95% interval for one tail length.

    The interval is across repeats of that length. A zero reading stays in
    the mean. Fewer than two repeats leaves the spread empty.
    """
    if not values:
        raise ValueError("length band needs at least one joule reading")
    n = len(values)
    mean = sum(values) / n
    zeros = sum(1 for value in values if value == 0.0)
    if n < 2:
        return {"n": n, "mean_j": mean, "sd_j": None, "ci95_low": None, "ci95_high": None, "zeros": zeros}
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    sd = variance**0.5
    half = 1.96 * sd / (n**0.5)
    return {
        "n": n,
        "mean_j": mean,
        "sd_j": sd,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "zeros": zeros,
    }


def accept_uncached(target: int, uncached: int, block: int = BLOCK) -> tuple[bool, str]:
    """True when the measured miss is the tail that was requested."""
    if target < block:
        raise ValueError("target must cover at least one cache block")
    if uncached < 0:
        raise ValueError("uncached must be nonnegative")
    gap = abs(uncached - target)
    if gap <= block:
        return True, ""
    return False, f"uncached {uncached} is {gap} tokens from target {target}"


def messages(ledger: str, filler: str, nonce: str) -> list[dict[str, str]]:
    """Ledger text is the start of the system message, so an edit misses the tail."""
    return [
        {"role": "system", "content": f"Ledger {nonce}:\n{ledger}"},
        {"role": "user", "content": filler},
    ]


def fit_filler(
    tokenize: Callable[[list[dict[str, str]]], int],
    ledger: str,
    nonce: str,
    target: int,
    block: int = BLOCK,
) -> str:
    """Grow a neutral filler until the prompt token count is within one block of target."""
    if target < block:
        raise ValueError("target must cover at least one cache block")
    filler = ""
    best = ""
    best_gap = target
    for _ in range(target + 8):
        count = tokenize(messages(ledger, filler, nonce))
        gap = abs(count - target)
        if gap < best_gap:
            best = filler
            best_gap = gap
        if gap <= block:
            return filler
        if count > target + block:
            break
        filler += _UNIT
    if best_gap <= block:
        return best
    raise RuntimeError(f"could not place a prompt within {block} tokens of {target}")
