"""GPU capability report: counter, power refresh, idle watts, clock lock."""

from __future__ import annotations

import json
import math
import sys
from typing import Any

from metering.joule_meter import JouleMeter
from metering.nvml_backend import NvmlError, PynvmlBackend


def run_probe(idle_s: float = 3.0, interval_s: float = 2.0) -> dict[str, Any]:
    backend = PynvmlBackend()
    report: dict[str, Any] = {
        "ok": False,
        "error": None,
        "gpu_name": None,
        "driver": None,
        "vram_gb": None,
        "device_count": None,
        "energy_counter_supported": None,
        "idle_power_w": None,
        "update_interval_s": None,
        "clocks": None,
        "clock_lock": None,
    }
    try:
        backend.init()
    except NvmlError as exc:
        report["error"] = str(exc)
        return report
    try:
        n = backend.device_count()
        report["device_count"] = n
        report["gpu_name"] = backend.device_name(0)
        report["driver"] = backend.driver_version()
        report["vram_gb"] = round(backend.memory_total_gb(0), 2)
        report["energy_counter_supported"] = backend.energy_counter_supported(0)
        clk = backend.clocks(0)
        report["clocks"] = {
            "sm_mhz": clk.sm_mhz,
            "memory_mhz": clk.memory_mhz,
            "graphics_mhz": clk.graphics_mhz,
            "temperature_c": clk.temperature_c,
        }
    except Exception as exc:
        report["error"] = f"NVML query failed: {exc}"
        backend.shutdown()
        return report

    meter = JouleMeter(backend=backend, poll_s=0.010, gpu_indices=list(range(max(n, 1))))
    meter.start()
    try:
        report["clock_lock"] = meter.lock_clocks()
        report["idle_power_w"] = round(meter.measure_idle(idle_s), 4)
        interval = meter.update_interval_s
        if math.isnan(interval):
            interval = meter.measure_update_interval(interval_s)
        report["update_interval_s"] = None if math.isnan(interval) else round(interval, 4)
        report["update_interval_note"] = (
            "null means power did not change during the idle window; "
            "the NVML refresh interval is unknown until a load makes power move"
        )
        report["ok"] = True
    finally:
        meter.stop()
    return report


def main(argv: list[str] | None = None) -> int:
    del argv
    report = run_probe()
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        print("probe failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
