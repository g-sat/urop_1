"""Exact tests, agreement, decision regions, and the intercept fit.

No earlier test covers exact_mcnemar, the annotation score, Scenario, or
fit_affine. The user asked for those three setups.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from ambcache.analysis.stats import exact_mcnemar
from ambcache.data.agreement import cohens_kappa, krippendorff_alpha_nominal
from ambcache.data.validation import score_annotations
from ambcache.policy.regions import Scenario, rebuild_versus_keep_crossover
from theory.fit import fit_affine

_PLOT = Path(__file__).resolve().parents[2] / "scripts" / "plot_regions.py"


def _plot_main():
    spec = importlib.util.spec_from_file_location("plot_regions", _PLOT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_exact_mcnemar_nine_against_zero() -> None:
    left = [1] * 23
    right = [0] * 9 + [1] * 14
    result = exact_mcnemar(left, right)
    assert result["p_value"] == pytest.approx(2**-8)


def test_kappa_and_alpha_are_one_when_raters_match() -> None:
    labels = ["A", "B", "A", "A"]
    assert cohens_kappa(labels, labels) == pytest.approx(1.0)
    alpha = krippendorff_alpha_nominal([[item, item] for item in labels])
    assert alpha == pytest.approx(1.0)


def test_score_annotations_keeps_only_agreed_readings() -> None:
    rows = [
        {
            "item_id": "ok",
            "annotator_a": {"valid": True, "true_reading": "A"},
            "annotator_b": {"valid": True, "true_reading": "A"},
        },
        {
            "item_id": "split",
            "annotator_a": {"valid": True, "true_reading": "A"},
            "annotator_b": {"valid": True, "true_reading": "B"},
        },
        {"item_id": "no", "annotator_a": {"valid": False}, "annotator_b": {"valid": False}},
    ]
    report = score_annotations(rows)
    assert report["agreed_ids"] == ["ok"]
    assert report["human_validated"] is False
    assert report["cohen_kappa_valid"] == pytest.approx(1.0)


def test_suffix_replacement_beats_rebuild_at_the_measured_joules() -> None:
    scenario = Scenario(5.05, 53.46, 9 / 23, 0.0, 5.05, measured_jointly=False)
    assert scenario.choose_fix(59.4) == "suffix_replace"
    assert scenario.choose(1.0, 59.4) == "suffix_replace"
    assert scenario.choose(0.2, 1.0) == "keep_and_correct"
    crossover = rebuild_versus_keep_crossover(5.05, 53.46, 9 / 23)
    assert crossover == pytest.approx((53.46 - 5.05) / (9 / 23))
    with pytest.raises(ValueError):
        Scenario(5.05, 53.46, 0.4, 0.0, 5.05, measured_jointly=True)


def test_affine_fit_recovers_a_line_with_an_intercept() -> None:
    lengths = [1.0, 2.0, 3.0, 4.0]
    joules = [1.5 + 0.25 * length for length in lengths]
    fitted = fit_affine(lengths, joules)
    assert fitted.gamma == pytest.approx(1.5, abs=1e-6)
    assert fitted.alpha == pytest.approx(0.25, abs=1e-6)
    assert fitted.beta == pytest.approx(0.0, abs=1e-6)
    assert fitted.slope_identified is True


def test_tail_point_is_kept_only_inside_one_block() -> None:
    from ambcache.measure.tail import accept_uncached, fit_filler

    assert accept_uncached(256, 260)[0] is True
    assert accept_uncached(256, 200)[0] is False

    def tokenize(payload: list[dict[str, str]]) -> int:
        return len(payload[0]["content"].split()) + len(payload[1]["content"].split())

    filler = fit_filler(tokenize, "reading alpha one", "n", 40)
    count = tokenize(
        [
            {"role": "system", "content": "Ledger n:\nreading alpha one"},
            {"role": "user", "content": filler},
        ]
    )
    assert abs(count - 40) <= 16


def test_unlocked_clocks_are_a_recorded_state() -> None:
    from metering.config import load_sanity_check
    from metering.joule_meter import EnergyReading, energy_record
    from metering.nvml_backend import ClockSnapshot

    config = load_sanity_check()
    assert config.lock_clocks is True
    assert config.strict_clock_lock is False
    reading = EnergyReading(
        phase="edit",
        t0=0.0,
        t1=0.2,
        duration_s=0.2,
        joules_counter=1.5,
        joules_integrated=1.4,
        joules=1.5,
        joules_idle_subtracted=1.1,
        energy_source="nvml_total_energy_counter",
        under_resolved=False,
        n_samples=4,
        mean_power_w=7.5,
        idle_power_w=10.0,
        clocks_start=ClockSnapshot(900, 5000, 900, 40),
        clocks_end=ClockSnapshot(1200, 5000, 1200, 42),
    )
    record = energy_record(reading)
    assert record["duration_s"] == 0.2
    assert record["joules"] == 1.5
    assert record["mean_power_w"] == 7.5
    assert record["clocks_start"]["sm_mhz"] == 900
    assert record["clocks_end"]["memory_mhz"] == 5000


def test_length_band_keeps_a_zero_reading() -> None:
    from ambcache.measure.tail import length_band

    band = length_band([0.0, 2.0, 2.0, 2.0])
    assert band["n"] == 4
    assert band["zeros"] == 1
    assert band["ci95_low"] < band["mean_j"] < band["ci95_high"]


def test_region_plot_writes_both_files(tmp_path: Path) -> None:
    config = tmp_path / "scenario.yaml"
    config.write_text(
        "measured_jointly: false\nsuffix_replace_j: 5\nprefix_replace_j: 50\n"
        "keep_edit_j: 0\nkeep_error_rate: 0.4\nc_ask_j: 5\nwrong_answer_j_max: 100\n",
        encoding="utf-8",
    )
    out = tmp_path / "regions"
    assert _plot_main()(["--config", str(config), "--out", str(out)]) == 0
    assert out.with_suffix(".pdf").stat().st_size > 0
    assert out.with_suffix(".png").stat().st_size > 0
