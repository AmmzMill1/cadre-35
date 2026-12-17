"""Opt-in, bounded timing for the live preview. Samples contain no frame data."""

from array import array
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
from math import ceil
from statistics import median
import sys
from time import process_time

# A ten-minute session at 30 FPS fits in the percentile window.
SAMPLE_LIMIT = 32768
_MEMORY_INTERVAL_SECONDS = 10.0


@dataclass(slots=True)
class LatencySamples:
    capacity: int = SAMPLE_LIMIT
    values: array = field(default_factory=lambda: array("d"), init=False)
    count: int = 0
    total: float = 0.0
    maximum: float = 0.0

    def record(self, seconds: float) -> None:
        if len(self.values) < self.capacity:
            self.values.append(seconds)
        else:
            self.values[self.count % self.capacity] = seconds
        self.count += 1
        self.total += seconds
        self.maximum = max(self.maximum, seconds)

    def summary(self) -> str:
        recent = sorted(self.values)
        percentiles = (
            self.total / self.count, median(recent),
            recent[ceil(0.95 * len(recent)) - 1], recent[ceil(0.99 * len(recent)) - 1],
            self.maximum,
        )
        return (
            f"n={self.count} window={len(recent)} "
            + " ".join(
                f"{label}={value * 1000:.3f}"
                for label, value in zip(("mean", "median", "p95", "p99", "max"), percentiles)
            )
            + " ms"
        )


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
        *((name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage",
        )),
    ]


def windows_working_set() -> tuple[int, int] | None:
    """Return current and OS-reported peak resident bytes if available."""
    if sys.platform != "win32":
        return None
    try:
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCounters), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if get_memory(get_process(), ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize, counters.PeakWorkingSetSize
    except (OSError, AttributeError):
        pass
    return None


class PerformanceProfile:
    def __init__(self, started_at: float, target_fps: int) -> None:
        self.started_at = started_at
        self._cpu_started = process_time()
        self.samples: dict[str, LatencySamples] = {}
        self._previous: dict[str, float] = {}
        self._first: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._target_interval = 1 / target_fps
        self._long_preview = 0
        self._short_after_long = 0
        self._previous_interval_long = False
        self._previous_preview_mode: bool | None = None
        self._slowest: tuple[float, str] | None = None
        self._memory: list[int] = []  # first, latest, sampled minimum, sampled maximum, OS peak
        self._memory_at = started_at
        self.sample_memory(started_at)

    def record(self, stage: str, seconds: float) -> None:
        if stage not in self.samples:
            self.samples[stage] = LatencySamples()
        self.samples[stage].record(seconds)

    def mark(self, stream: str, timestamp: float, *, diagnostics: bool | None = None) -> None:
        previous = self._previous.get(stream)
        self._previous[stream] = timestamp
        self._counts[stream] = self._counts.get(stream, 0) + 1
        if previous is None:
            self._first[stream] = timestamp
            if stream == "Preview submit":
                self._previous_preview_mode = diagnostics
            return
        interval = timestamp - previous
        self.record(f"{stream} interval", interval)
        if stream == "Preview submit":
            if diagnostics is not None and diagnostics == self._previous_preview_mode:
                mode = "on" if diagnostics else "off"
                self.record(f"Preview submit interval (diagnostics {mode})", interval)
            self._previous_preview_mode = diagnostics
            long_interval = interval >= 2 * self._target_interval
            self._long_preview += long_interval
            self._short_after_long += self._previous_interval_long and interval <= self._target_interval / 2
            self._previous_interval_long = long_interval

    def record_cycle(
        self, *, ended_at: float, duration: float, read: float, inference: float,
        render: float, events: float, diagnostics: bool,
    ) -> None:
        self.record("Full loop", duration)
        mode = "on" if diagnostics else "off"
        for stage, seconds in (("Full loop", duration), ("Camera read", read),
                               ("MediaPipe inference", inference), ("Window events", events)):
            self.record(f"{stage} (diagnostics {mode})", seconds)
        if self._slowest is None or duration > self._slowest[0]:
            self._slowest = (
                duration,
                f"elapsed={ended_at - self.started_at:.2f} s, loop={duration * 1000:.2f} ms, "
                f"read={read * 1000:.2f}, inference={inference * 1000:.2f}, "
                f"render={render * 1000:.2f}, events={events * 1000:.2f} ms, "
                f"diagnostics={'on' if diagnostics else 'off'}",
            )
        if ended_at >= self._memory_at:
            self.sample_memory(ended_at)

    def sample_memory(self, now: float) -> None:
        self._memory_at = now + _MEMORY_INTERVAL_SECONDS
        memory = windows_working_set()
        if memory is not None:
            current, peak = memory
            if not self._memory:
                self._memory = [current, current, current, current, peak]
            else:
                first, _, minimum, maximum, _ = self._memory
                self._memory = [first, current, min(minimum, current), max(maximum, current), peak]

    def lines(self, ended_at: float) -> list[str]:
        wall = ended_at - self.started_at
        cpu = process_time() - self._cpu_started
        self.sample_memory(ended_at)
        lines = [
            "Latency in ms. Mean and max cover the session. Median, p95 and p99 cover the retained window.",
            f"Session {wall:.2f} s. Process CPU {cpu:.2f} s "
            f"({100 * cpu / wall if wall > 0 else 0:.1f}% of one logical core on average).",
        ]
        for stream, count in self._counts.items():
            elapsed = self._previous[stream] - self._first[stream]
            rate = f"{(count - 1) / elapsed:.2f} FPS" if elapsed > 0 else "unavailable"
            lines.append(f"{stream}: {count} frames, {rate}.")
        if "Preview submit" in self._first:
            lines.append(f"Startup to first preview submission {(self._first['Preview submit'] - self.started_at) * 1000:.2f} ms.")
        lines.extend(f"{name}: {sample.summary()}" for name, sample in self.samples.items())
        if self._slowest is not None:
            lines.append(f"Slowest completed loop: {self._slowest[1]}.")
        lines.append(
            f"Preview intervals at least twice the target period: {self._long_preview}. "
            f"Immediately followed by intervals at most half the target period: {self._short_after_long}."
        )
        lines.append("Application queue overwrites: none (synchronous pipeline). Camera/driver drops and sensor age: unobservable.")
        if self._memory:
            mib = [value / 2**20 for value in self._memory]
            lines.append(
                f"Working set MiB, sampled ~10 s: first {mib[0]:.1f}, end {mib[1]:.1f}, "
                f"min {mib[2]:.1f}, max {mib[3]:.1f}. OS peak {mib[4]:.1f}."
            )
        else:
            lines.append("Process working set unavailable.")
        return lines
