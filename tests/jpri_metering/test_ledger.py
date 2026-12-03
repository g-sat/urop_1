from __future__ import annotations

from pathlib import Path

from metering.cache_telemetry import RequestCacheStats
from metering.joule_meter import EnergyReading
from metering.ledger import ConversationLedger, _split_prefill
from metering.nvml_backend import ClockSnapshot


def _energy(j: float, name: str = "prefill") -> EnergyReading:
    clk = ClockSnapshot(1, 1, 1, 1)
    return EnergyReading(
        phase=name,
        t0=0.0,
        t1=1.0,
        duration_s=1.0,
        joules_counter=None,
        joules_integrated=j,
        joules=j,
        joules_idle_subtracted=j,
        energy_source="trapezoid_power_integration",
        under_resolved=False,
        n_samples=2,
        mean_power_w=j,
        idle_power_w=0.0,
        clocks_start=clk,
        clocks_end=clk,
    )


def test_reprefill_token_share() -> None:
    # prompt=100, cached=20, new=10, e_prefill=80
    # uncached=80, r=70, e_re=70, e_init=10
    e_init, e_re, r = _split_prefill(100, 20, 10, 80.0)
    assert r == 70
    assert abs(e_re - 70.0) < 1e-9
    assert abs(e_init - 10.0) < 1e-9


def test_mark_wasted_moves_decode() -> None:
    led = ConversationLedger("c1")
    cache = RequestCacheStats(
        prompt_tokens=50,
        completion_tokens=8,
        cached_tokens=0,
        source="usage.cached_tokens",
        ttft_s=0.1,
        total_s=0.5,
    )
    rec = led.add_turn(
        turn_index=0,
        cache=cache,
        prefill=_energy(4.0, "prefill"),
        decode=_energy(6.0, "decode"),
        new_tokens=50,
    )
    assert rec.e_decode_active == 6.0
    assert rec.e_wasted_branch == 0.0
    led.mark_wasted(0)
    assert rec.wasted is True
    assert rec.e_decode_active == 0.0
    assert rec.e_wasted_branch == 6.0
    totals = led.totals()
    assert abs(totals["e_wasted_branch"] - 6.0) < 1e-9
    assert abs(totals["e_decode_active"] - 0.0) < 1e-9


def test_jpri_when_resolved(tmp_path: Path) -> None:
    led = ConversationLedger("c2")
    cache = RequestCacheStats(40, 5, 30, "usage.cached_tokens", 0.05, 0.2)
    led.add_turn(
        turn_index=0,
        cache=cache,
        prefill=_energy(8.0),
        decode=_energy(2.0, "decode"),
        new_tokens=5,
    )
    # uncached=10, r=5, e_re=4, e_init=4
    led.mark_intent_resolved(True)
    tot = led.totals()
    assert abs(tot["e_prefill_init"] - 4.0) < 1e-9
    assert abs(tot["e_reprefill_invalidation"] - 4.0) < 1e-9
    assert abs(tot["jpri"] - 10.0) < 1e-9
    json_path = tmp_path / "c2.json"
    csv_path = tmp_path / "c2.csv"
    led.write_json(json_path)
    led.write_csv(csv_path)
    assert json_path.exists() and csv_path.stat().st_size > 0
    text = json_path.read_text(encoding="utf-8")
    assert "linear token share" in text
