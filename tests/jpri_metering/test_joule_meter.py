from __future__ import annotations

from metering.joule_meter import (
    JouleMeter,
    PhaseWindow,
    PowerSample,
    measured_update_interval_s,
    trapezoid_joules,
)
from metering.nvml_backend import ClockSnapshot, FakeNvml


def _clk() -> ClockSnapshot:
    return ClockSnapshot(sm_mhz=1000, memory_mhz=5000, graphics_mhz=1000, temperature_c=40)


def _sample(t: float, w: float, energy_mj: int | None = None) -> PowerSample:
    return PowerSample(t_s=t, power_w=w, energy_mj=energy_mj, clocks=_clk())


def test_trapezoid_known_trace() -> None:
    samples = [_sample(0.0, 10.0), _sample(1.0, 10.0), _sample(2.0, 20.0)]
    j, n, mean = trapezoid_joules(samples, 0.0, 2.0)
    assert n == 3
    assert abs(j - 25.0) < 1e-9
    assert abs(mean - 12.5) < 1e-9


def test_update_interval_flat_is_unknown() -> None:
    samples = [_sample(i * 0.01, 6.7) for i in range(20)]
    interval = measured_update_interval_s(samples)
    assert interval != interval  # NaN


def test_update_interval_median() -> None:
    samples = []
    p = 10.0
    for i in range(20):
        if i % 5 == 0:
            p += 1.0
        samples.append(_sample(i * 0.01, p))
    interval = measured_update_interval_s(samples)
    assert abs(interval - 0.05) < 1e-9


def test_counter_path_preferred() -> None:
    fake = FakeNvml(energy_mj_value=0, power_mw_value=10000)
    times = [0.0]

    def now() -> float:
        return times[0]

    def sleep(dt: float) -> None:
        times[0] += dt
        fake.energy_mj_value = int(times[0] * 5000)
        fake.power_mw_value = 10000

    meter = JouleMeter(backend=fake, poll_s=0.01, time_fn=now, sleep_fn=sleep)
    t0 = 0.0
    t1 = 1.0
    with meter._lock:
        meter._samples = [
            _sample(t0, 10.0, energy_mj=0),
            _sample(t1, 10.0, energy_mj=5000),
        ]
    reading = meter.integrate(PhaseWindow("decode", t0, t1))
    assert reading.energy_source == "nvml_total_energy_counter"
    assert abs(reading.joules - 5.0) < 1e-9
    assert reading.joules_counter is not None


def test_integration_fallback_when_counter_missing() -> None:
    fake = FakeNvml(energy_mj_value=None, power_mw_value=8000)
    times = [0.0]

    def now() -> float:
        return times[0]

    def sleep(dt: float) -> None:
        times[0] += dt

    meter = JouleMeter(backend=fake, poll_s=0.01, time_fn=now, sleep_fn=sleep)
    t0 = 0.0
    t1 = 2.0
    with meter._lock:
        meter._samples = [
            _sample(0.0, 8.0, energy_mj=None),
            _sample(1.0, 8.0, energy_mj=None),
            _sample(2.0, 8.0, energy_mj=None),
        ]
    reading = meter.integrate(PhaseWindow("prefill", t0, t1))
    assert reading.energy_source == "trapezoid_power_integration"
    assert reading.joules_counter is None
    assert abs(reading.joules - 16.0) < 1e-9


def test_under_resolved_flag() -> None:
    fake = FakeNvml(energy_mj_value=None)
    meter = JouleMeter(backend=fake, poll_s=0.01)
    meter.update_interval_s = 0.08
    with meter._lock:
        meter._samples = [_sample(0.0, 10.0), _sample(0.02, 10.0)]
    short = meter.integrate(PhaseWindow("prefill", 0.0, 0.02))
    long = meter.integrate(PhaseWindow("decode", 0.0, 0.20))
    assert short.under_resolved is True
    assert long.under_resolved is False


def test_idle_subtracted() -> None:
    fake = FakeNvml()
    meter = JouleMeter(backend=fake)
    meter.idle_power_w = 5.0
    with meter._lock:
        meter._samples = [
            _sample(0.0, 15.0, energy_mj=None),
            _sample(1.0, 15.0, energy_mj=None),
        ]
    r = meter.integrate(PhaseWindow("x", 0.0, 1.0))
    assert abs(r.joules - 15.0) < 1e-9
    assert abs(r.joules_idle_subtracted - 10.0) < 1e-9


def test_warmup_at_least_ten() -> None:
    fake = FakeNvml()
    n = {"c": 0}

    def fn() -> None:
        n["c"] += 1

    meter = JouleMeter(backend=fake)
    meter.warmup(fn, n=3)
    assert n["c"] == 10
    assert meter.warmup_n == 10
