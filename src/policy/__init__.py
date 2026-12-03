"""State placement and the cache-aware ask/answer rule.

placement.py is called by benchmark.sanity. stopping.py is called by
tests/jpri_metering/test_threshold.py.
"""

from policy.placement import PLACEMENTS, Placement, build_messages
from policy.stopping import choose_action

__all__ = ["PLACEMENTS", "Placement", "build_messages", "choose_action"]
