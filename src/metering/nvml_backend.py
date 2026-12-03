"""NVML protocol, pynvml backend, and FakeNvml for tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


class NvmlError(RuntimeError):
    pass


@dataclass(frozen=True)
class ClockSnapshot:
    sm_mhz: int | None
    memory_mhz: int | None
    graphics_mhz: int | None
    temperature_c: int | None


@runtime_checkable
class NvmlBackend(Protocol):
    def init(self) -> None: ...

    def shutdown(self) -> None: ...

    def device_count(self) -> int: ...

    def device_name(self, index: int = 0) -> str: ...

    def driver_version(self) -> str: ...

    def memory_total_gb(self, index: int = 0) -> float: ...

    def power_mw(self, index: int = 0) -> int: ...

    def energy_mj(self, index: int = 0) -> int | None:
        """Total energy counter in millijoules, or None if unsupported."""

    def clocks(self, index: int = 0) -> ClockSnapshot: ...

    def energy_counter_supported(self, index: int = 0) -> bool: ...


class PynvmlBackend:
    """Thin wrapper around nvidia-ml-py (pynvml)."""

    def __init__(self) -> None:
        self._nvml = None
        self._handles: dict[int, object] = {}
        self._inited = False

    def init(self) -> None:
        try:
            import pynvml
        except ImportError as exc:
            raise NvmlError("nvidia-ml-py is not installed") from exc
        self._nvml = pynvml
        pynvml.nvmlInit()
        self._inited = True

    def shutdown(self) -> None:
        if self._nvml is not None and self._inited:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        self._inited = False
        self._handles.clear()

    def _handle(self, index: int):
        if not self._inited or self._nvml is None:
            raise NvmlError("NVML not initialized")
        if index not in self._handles:
            self._handles[index] = self._nvml.nvmlDeviceGetHandleByIndex(index)
        return self._handles[index]

    def device_count(self) -> int:
        assert self._nvml is not None
        return int(self._nvml.nvmlDeviceGetCount())

    def device_name(self, index: int = 0) -> str:
        assert self._nvml is not None
        raw = self._nvml.nvmlDeviceGetName(self._handle(index))
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)

    def driver_version(self) -> str:
        assert self._nvml is not None
        raw = self._nvml.nvmlSystemGetDriverVersion()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)

    def memory_total_gb(self, index: int = 0) -> float:
        assert self._nvml is not None
        info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle(index))
        return float(info.total) / (1024**3)

    def power_mw(self, index: int = 0) -> int:
        assert self._nvml is not None
        return int(self._nvml.nvmlDeviceGetPowerUsage(self._handle(index)))

    def energy_mj(self, index: int = 0) -> int | None:
        if self._nvml is None:
            return None
        fn = getattr(self._nvml, "nvmlDeviceGetTotalEnergyConsumption", None)
        if fn is None:
            return None
        try:
            return int(fn(self._handle(index)))
        except Exception:
            return None

    def energy_counter_supported(self, index: int = 0) -> bool:
        return self.energy_mj(index) is not None

    def clocks(self, index: int = 0) -> ClockSnapshot:
        assert self._nvml is not None
        nvml = self._nvml
        handle = self._handle(index)

        def _clock(kind: str) -> int | None:
            const = getattr(nvml, kind, None)
            if const is None:
                return None
            try:
                return int(nvml.nvmlDeviceGetClockInfo(handle, const))
            except Exception:
                return None

        temp = None
        try:
            sensor = getattr(nvml, "NVML_TEMPERATURE_GPU", 0)
            temp = int(nvml.nvmlDeviceGetTemperature(handle, sensor))
        except Exception:
            temp = None
        return ClockSnapshot(
            sm_mhz=_clock("NVML_CLOCK_SM"),
            memory_mhz=_clock("NVML_CLOCK_MEM"),
            graphics_mhz=_clock("NVML_CLOCK_GRAPHICS"),
            temperature_c=temp,
        )


@dataclass
class FakeNvml:
    """Deterministic NVML stand-in. Tests mutate power_trace / energy_trace."""

    name: str = "FakeGPU"
    driver: str = "000.00"
    vram_gb: float = 24.0
    n_devices: int = 1
    power_mw_value: int = 7000
    energy_mj_value: int | None = 0
    sm_mhz: int = 1215
    memory_mhz: int = 5001
    graphics_mhz: int = 1215
    temperature_c: int = 40
    power_trace: list[int] = field(default_factory=list)
    energy_trace: list[int | None] = field(default_factory=list)
    _power_i: int = 0
    _energy_i: int = 0
    _inited: bool = False

    def init(self) -> None:
        self._inited = True
        self._power_i = 0
        self._energy_i = 0

    def shutdown(self) -> None:
        self._inited = False

    def device_count(self) -> int:
        return self.n_devices

    def device_name(self, index: int = 0) -> str:
        return self.name

    def driver_version(self) -> str:
        return self.driver

    def memory_total_gb(self, index: int = 0) -> float:
        return self.vram_gb

    def power_mw(self, index: int = 0) -> int:
        if self.power_trace:
            i = min(self._power_i, len(self.power_trace) - 1)
            self._power_i += 1
            return int(self.power_trace[i])
        return int(self.power_mw_value)

    def energy_mj(self, index: int = 0) -> int | None:
        if self.energy_trace:
            i = min(self._energy_i, len(self.energy_trace) - 1)
            self._energy_i += 1
            return self.energy_trace[i]
        return self.energy_mj_value

    def energy_counter_supported(self, index: int = 0) -> bool:
        if self.energy_trace:
            return any(v is not None for v in self.energy_trace)
        return self.energy_mj_value is not None

    def clocks(self, index: int = 0) -> ClockSnapshot:
        return ClockSnapshot(
            sm_mhz=self.sm_mhz,
            memory_mhz=self.memory_mhz,
            graphics_mhz=self.graphics_mhz,
            temperature_c=self.temperature_c,
        )
