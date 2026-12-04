"""Fit C(L) = gamma + alpha L + beta L^2 from a sweep summary.

The user runs this on a summary.json from scripts/run_length_sweep.py.
Early-placement points supply length and idle-subtracted joules.
Fewer than three distinct lengths produces no coefficients.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theory.fit import fit_affine, fit_prefill, information_criteria  # noqa: E402


def _sse(lengths: list[float], joules: list[float], predict) -> float:
    return sum((joule - predict(length)) ** 2 for length, joule in zip(lengths, joules, strict=True))


def identify(lengths: list[float], joules: list[float]) -> dict:
    if len(set(lengths)) < 3:
        return {
            "slope_identified": False,
            "fit_error": "need at least three distinct tail lengths to separate an intercept from the slope",
        }
    affine = fit_affine(lengths, joules)
    origin = None
    origin_error = None
    try:
        origin = fit_prefill(lengths, joules)
    except ValueError as exc:
        origin_error = str(exc)
    sse_affine = _sse(lengths, joules, affine.at)
    report = {
        "n": len(lengths),
        "gamma": affine.gamma,
        "alpha": affine.alpha,
        "beta": affine.beta,
        "slope_identified": affine.slope_identified,
        "affine_criteria": information_criteria(len(lengths), sse_affine, affine.n_parameters),
        "origin": None,
        "origin_error": origin_error,
    }
    if origin is not None:
        sse_origin = _sse(lengths, joules, origin.at)
        report["origin"] = {
            "alpha": origin.alpha,
            "beta": origin.beta,
            "criteria": information_criteria(
                len(lengths),
                sse_origin,
                int(origin.alpha > 0) + int(origin.beta > 0),
            ),
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Identify an intercept and prefill slopes")
    parser.add_argument("--summary", required=True)
    args = parser.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    points = [
        point
        for point in summary.get("points", [])
        if point.get("placement") == "early"
        and float(point["length_tokens"]) > 0
        and float(point["joules_idle_sub"]) > 0
    ]
    lengths = [float(point["length_tokens"]) for point in points]
    joules = [float(point["joules_idle_sub"]) for point in points]
    report = identify(lengths, joules)
    print(json.dumps(report, indent=2))
    return 0 if report.get("slope_identified") else 2


if __name__ == "__main__":
    raise SystemExit(main())
