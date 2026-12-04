"""Ask, suffix-replacement, prefix-rebuild, and keep-and-correct costs.

Called by scripts/plot_regions.py. The joule figures and the keep-and-correct
error rate come from different sessions. This module does not treat them as
one measured edit. ρ is the keep-and-correct failure rate times the cost of
a wrong answer. Suffix replacement and prefix rebuild are assumed to remove
the old line, so their task loss is zero.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    suffix_replace_j: float
    prefix_replace_j: float
    keep_error_rate: float
    keep_edit_j: float
    c_ask_j: float
    measured_jointly: bool = False

    def __post_init__(self) -> None:
        if self.suffix_replace_j < 0 or self.prefix_replace_j < 0 or self.keep_edit_j < 0:
            raise ValueError("joule costs must be nonnegative")
        if not 0.0 <= self.keep_error_rate <= 1.0:
            raise ValueError("keep_error_rate must lie in [0, 1]")
        if self.c_ask_j <= 0:
            raise ValueError("c_ask_j must be positive")
        if self.measured_jointly:
            raise ValueError("these sessions were not measured on the same edit")

    def rho(self, wrong_answer_j: float) -> float:
        """Task loss of keeping the wrong line and appending a correction."""
        if wrong_answer_j < 0:
            raise ValueError("wrong_answer_j must be nonnegative")
        return self.keep_error_rate * wrong_answer_j

    def fix_costs(self, wrong_answer_j: float) -> dict[str, float]:
        """Cost once the stored reading is known to be wrong."""
        return {
            "suffix_replace": self.suffix_replace_j,
            "prefix_rebuild": self.prefix_replace_j,
            "keep_and_correct": self.keep_edit_j + self.rho(wrong_answer_j),
        }

    def choose_fix(self, wrong_answer_j: float) -> str:
        costs = self.fix_costs(wrong_answer_j)
        return min(costs, key=costs.__getitem__)

    def choose(self, q: float, wrong_answer_j: float) -> str:
        """Ex-ante action. q is the probability the stored reading is wrong.

        Asking costs c_ask. Committing pays q times the cheapest fix.
        The name of a commit is the fix that would be used when q occurs.
        """
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must lie in [0, 1]")
        costs = self.fix_costs(wrong_answer_j)
        fix = min(costs, key=costs.__getitem__)
        if q * costs[fix] > self.c_ask_j:
            return "ask"
        return fix


def rebuild_versus_keep_crossover(suffix_j: float, prefix_j: float, error_rate: float) -> float:
    """Wrong-answer cost at which keep-and-correct meets the joule gap.

    This divides a joule gap from the replacement session by an error rate
    from the keep-and-correct session. It is algebra on those inputs.
    """
    if error_rate <= 0 or error_rate > 1:
        raise ValueError("error_rate must lie in (0, 1]")
    if prefix_j < suffix_j:
        raise ValueError("prefix replacement is the more expensive edit in this comparison")
    return (prefix_j - suffix_j) / error_rate
