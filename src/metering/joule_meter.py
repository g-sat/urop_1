"""Background power sampler, counter-first energy, trapezoid fallback."""

from __future__ import annotations

import math
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from metering.nvml_backend import ClockSnapshot, NvmlBackend, PynvmlBackend


@dataclass(frozen=True)
class PowerSample:
    t_s: float
    power_w: float
    energy_mj: int | None
    clocks: ClockSnapshot
    gpu_index: int = 0


@dataclass(frozen=True)
class PhaseWindow:
    name: str
    t0: float
    t1: float


@dataclass
class EnergyReading:
    phase: str
    t0: float
    t1: float
    duration_s: float
    joules_counter: float | None
    joules_integrated: float
    joules: float
    joules_idle_subtracted: float
    energy_source: str
    under_resolved: bool
    n_samples: int
    mean_power_w: float
    idle_power_w: float
    clocks_start: ClockSnapshot | None
    clocks_end: ClockSnapshot | None
    attribution_note: str = (
        "Prefill/decode split is by client phase windows. "
        "Re-prefill token-share attribution is linear; C_prefill(L)=aL+bL^2 is not assumed."
    )


def trapezoid_joules(samples: Sequence[PowerSample], t0: float, t1: float) -> tuple[float, int, float]:
    """Integrate power over [t0, t1]. Returns (joules, n_used, mean_w)."""
    if t1 <= t0:
        return 0.0, 0, 0.0
    window = [s for s in samples if t0 <= s.t_s <= t1]
    if not window:
        before = [s for s in samples if s.t_s < t0]
        after = [s for s in samples if s.t_s > t1]
        if before and after:
            left = before[-1]
            right = after[0]
            p = 0.5 * (left.power_w + right.power_w)
            return p * (t1 - t0), 0, p
        if before:
            p = before[-1].power_w
            return p * (t1 - t0), 0, p
        if after:
            p = after[0].power_w
            return p * (t1 - t0), 0, p
        return 0.0, 0, 0.0
    if len(window) == 1:
        p = window[0].power_w
        return p * (t1 - t0), 1, p
    joules = 0.0
    for a, b in zip(window, window[1:]):
        dt = b.t_s - a.t_s
        joules += 0.5 * (a.power_w + b.power_w) * dt
    if window[0].t_s > t0:
        joules += window[0].power_w * (window[0].t_s - t0)
    if window[-1].t_s < t1:
        joules += window[-1].power_w * (t1 - window[-1].t_s)
    mean_w = joules / (t1 - t0)
    return joules, len(window), mean_w


def measured_update_interval_s(samples: Sequence[PowerSample], min_delta_w: float = 0.5) -> float:
    """Median time between actual power-register changes."""
    if len(samples) < 3:
        return float("nan")
    changes: list[float] = []
    last_p = samples[0].power_w
    last_t = samples[0].t_s
    for s in samples[1:]:
        if abs(s.power_w - last_p) >= min_delta_w:
            changes.append(s.t_s - last_t)
            last_p = s.power_w
            last_t = s.t_s
    if not changes:
        # Flat power (typical at idle) does not reveal the register refresh.
        return float("nan")
    ordered = sorted(changes)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def clock_record(clk: ClockSnapshot | None) -> dict[str, int | None] | None:
    """JSON fields for one NVML clock sample."""
    if clk is None:
        return None
    return {
        "sm_mhz": clk.sm_mhz,
        "memory_mhz": clk.memory_mhz,
        "graphics_mhz": clk.graphics_mhz,
        "temperature_c": clk.temperature_c,
    }


def energy_record(reading: EnergyReading) -> dict[str, Any]:
    """Joules, duration, mean power, and the clocks at the ends of the window."""
    return {
        "duration_s": reading.duration_s,
        "joules": reading.joules,
        "joules_idle_sub": reading.joules_idle_subtracted,
        "mean_power_w": reading.mean_power_w,
        "idle_power_w": reading.idle_power_w,
        "n_samples": reading.n_samples,
        "energy_source": reading.energy_source,
        "clocks_start": clock_record(reading.clocks_start),
        "clocks_end": clock_record(reading.clocks_end),
    }


def try_lock_graphics_clock(mhz: int | None = None) -> dict[str, Any]:
    """Attempt nvidia-smi -lgc. Application clocks are deprecated on many GeForce drivers."""
    cmd = ["nvidia-smi", "-lgc", str(mhz)] if mhz is not None else ["nvidia-smi", "-lgc"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except FileNotFoundError:
        return {"attempted": True, "succeeded": False, "reason": "nvidia-smi not found"}
    except subprocess.TimeoutExpired:
        return {"attempted": True, "succeeded": False, "reason": "nvidia-smi -lgc timed out"}
    text = (proc.stdout or "") + (proc.stderr or "")
    succeeded = proc.returncode == 0 and "deprecated" not in text.lower() and "not supported" not in text.lower()
    return {
        "attempted": True,
        "succeeded": succeeded,
        "returncode": proc.returncode,
        "output": text.strip()[:500],
    }


class JouleMeter:
    """One background sampler for the whole run; phases are time intervals."""

    def __init__(
        self,
        backend: NvmlBackend | None = None,
        poll_s: float = 0.010,
        gpu_indices: Sequence[int] | None = None,
        time_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.backend = backend or PynvmlBackend()
        self.poll_s = poll_s
        self.gpu_indices = list(gpu_indices) if gpu_indices is not None else [0]
        self._time = time_fn or time.perf_counter
        self._sleep = sleep_fn or time.sleep
        self._samples: list[PowerSample] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.idle_power_w: float = 0.0
        self.update_interval_s: float = float("nan")
        self.clock_lock: dict[str, Any] = {"attempted": False, "succeeded": False}
        self.warmup_n: int = 0
        self._owns_backend = backend is None

    def start(self) -> None:
        self.backend.init()
        if not self.gpu_indices:
            n = self.backend.device_count()
            self.gpu_indices = list(range(max(n, 1)))
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="joule-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._owns_backend:
            self.backend.shutdown()

    def __enter__(self) -> JouleMeter:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def _loop(self) -> None:
        while not self._stop.is_set():
            t = self._time()
            for idx in self.gpu_indices:
                try:
                    mw = self.backend.power_mw(idx)
                    energy = self.backend.energy_mj(idx)
                    clocks = self.backend.clocks(idx)
                except Exception:
                    continue
                sample = PowerSample(
                    t_s=t,
                    power_w=mw / 1000.0,
                    energy_mj=energy,
                    clocks=clocks,
                    gpu_index=idx,
                )
                with self._lock:
                    self._samples.append(sample)
            self._sleep(self.poll_s)

    def snapshot(self) -> list[PowerSample]:
        with self._lock:
            return list(self._samples)

    def now(self) -> float:
        return self._time()

    def measure_idle(self, duration_s: float = 5.0) -> float:
        t0 = self.now()
        self._sleep(duration_s)
        t1 = self.now()
        samples = [s for s in self.snapshot() if t0 <= s.t_s <= t1]
        if not samples:
            self.idle_power_w = 0.0
            return 0.0
        self.idle_power_w = sum(s.power_w for s in samples) / len(samples)
        self.update_interval_s = measured_update_interval_s(samples)
        return self.idle_power_w

    def measure_update_interval(self, duration_s: float = 2.0) -> float:
        t0 = self.now()
        self._sleep(duration_s)
        t1 = self.now()
        samples = [s for s in self.snapshot() if t0 <= s.t_s <= t1]
        self.update_interval_s = measured_update_interval_s(samples)
        return self.update_interval_s

    def lock_clocks(self, mhz: int | None = None) -> dict[str, Any]:
        if mhz is None:
            clk = self.backend.clocks(self.gpu_indices[0])
            mhz = clk.graphics_mhz or clk.sm_mhz
        if mhz is None:
            self.clock_lock = {
                "attempted": False,
                "succeeded": False,
                "reason": "no clock reading to pass to nvidia-smi -lgc",
            }
            return self.clock_lock
        self.clock_lock = try_lock_graphics_clock(int(mhz))
        return self.clock_lock

    def warmup(self, fn: Callable[[], None], n: int = 10) -> None:
        if n < 10:
            n = 10
        for _ in range(n):
            fn()
        self.warmup_n = n

    def integrate(self, phase: PhaseWindow) -> EnergyReading:
        samples = self.snapshot()
        duration = phase.t1 - phase.t0
        joules_int, n_used, mean_w = trapezoid_joules(samples, phase.t0, phase.t1)
        joules_counter = self._counter_delta_j(samples, phase.t0, phase.t1)
        if joules_counter is not None:
            joules = joules_counter
            source = "nvml_total_energy_counter"
        else:
            joules = joules_int
            source = "trapezoid_power_integration"
        idle_sub = max(0.0, joules - self.idle_power_w * duration)
        interval = self.update_interval_s
        under = bool(duration > 0 and not math.isnan(interval) and duration < interval)
        window_samples = [s for s in samples if phase.t0 <= s.t_s <= phase.t1]
        clocks_start = window_samples[0].clocks if window_samples else None
        clocks_end = window_samples[-1].clocks if window_samples else None
        return EnergyReading(
            phase=phase.name,
            t0=phase.t0,
            t1=phase.t1,
            duration_s=duration,
            joules_counter=joules_counter,
            joules_integrated=joules_int,
            joules=joules,
            joules_idle_subtracted=idle_sub,
            energy_source=source,
            under_resolved=under,
            n_samples=n_used,
            mean_power_w=mean_w,
            idle_power_w=self.idle_power_w,
            clocks_start=clocks_start,
            clocks_end=clocks_end,
        )

    def _counter_delta_j(
        self, samples: Sequence[PowerSample], t0: float, t1: float
    ) -> float | None:
        by_gpu: dict[int, list[PowerSample]] = {}
        for s in samples:
            if t0 <= s.t_s <= t1:
                by_gpu.setdefault(s.gpu_index, []).append(s)
        if not by_gpu:
            return None
        total = 0.0
        any_ok = False
        for _idx, group in by_gpu.items():
            with_e = [s for s in group if s.energy_mj is not None]
            if len(with_e) < 2:
                continue
            delta_mj = with_e[-1].energy_mj - with_e[0].energy_mj  # type: ignore[operator]
            if delta_mj < 0:
                continue
            total += delta_mj / 1000.0
            any_ok = True
        return total if any_ok else None


@dataclass
class TimedPhase:
    meter: JouleMeter
    name: str
    t0: float = 0.0
    t1: float = 0.0
    reading: EnergyReading | None = field(default=None, init=False)

    def __enter__(self) -> TimedPhase:
        self.t0 = self.meter.now()
        return self

    def __exit__(self, *exc: object) -> None:
        self.t1 = self.meter.now()
        self.reading = self.meter.integrate(PhaseWindow(self.name, self.t0, self.t1))
