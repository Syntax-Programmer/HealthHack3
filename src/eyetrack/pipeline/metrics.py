"""Lightweight rolling latency, throughput, and RSS memory metrics."""

from __future__ import annotations

from collections import deque
import sys
import time
from typing import Any

import numpy as np


def _windows_working_set_mb() -> float:
    import ctypes
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return 0.0
    return counters.WorkingSetSize / (1024.0 * 1024.0)


def current_rss_mb() -> float:
    """Return resident memory in MiB on Linux, macOS, and Windows without extra dependencies.

    Linux and Windows report the current value; macOS reports the peak (ru_maxrss).
    """
    try:
        if sys.platform.startswith("linux"):
            import os

            with open("/proc/self/statm", encoding="utf-8") as fh:
                pages = int(fh.read().split()[1])
            return pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
        if sys.platform.startswith("win"):
            return _windows_working_set_mb()
        import resource  # Unix-only module

        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # ru_maxrss is bytes on macOS and KiB on other Unixes
        return maxrss / (1024.0 * 1024.0) if sys.platform == "darwin" else maxrss / 1024.0
    except (OSError, ValueError, AttributeError, ImportError):
        return 0.0


class RollingMetrics:
    """Tracks sliding-window processing FPS, end-to-end latency, and stage timings."""

    def __init__(self, window_size: int = 120) -> None:
        self._latencies_ms: deque[float] = deque(maxlen=window_size)
        self._proc_timestamps_ns: deque[int] = deque(maxlen=window_size)
        self._stage_totals_ms: dict[str, deque[float]] = {}
        self._window_size = window_size
        self._frames_processed = 0

    def record_frame(
        self,
        captured_mono_ns: int,
        completed_mono_ns: int,
        stage_timings_ms: dict[str, float],
    ) -> tuple[float, float]:
        """Record one completed frame and return (latency_ms, processing_fps)."""
        self._frames_processed += 1
        latency_ms = max(0.0, (completed_mono_ns - captured_mono_ns) / 1e6)
        self._latencies_ms.append(latency_ms)
        self._proc_timestamps_ns.append(completed_mono_ns)

        for name, val in stage_timings_ms.items():
            buf = self._stage_totals_ms.get(name)
            if buf is None:
                buf = deque(maxlen=self._window_size)
                self._stage_totals_ms[name] = buf
            buf.append(val)

        proc_fps = 0.0
        if len(self._proc_timestamps_ns) >= 2:
            span_ns = self._proc_timestamps_ns[-1] - self._proc_timestamps_ns[0]
            if span_ns > 0:
                proc_fps = (len(self._proc_timestamps_ns) - 1) * 1e9 / span_ns
        return latency_ms, proc_fps

    def summary(self, *, capture_fps: float = 0.0, dropped_frames: int = 0) -> dict[str, Any]:
        lat = np.array(self._latencies_ms, dtype=np.float64) if self._latencies_ms else np.array([0.0])
        proc_fps = 0.0
        if len(self._proc_timestamps_ns) >= 2:
            span_ns = self._proc_timestamps_ns[-1] - self._proc_timestamps_ns[0]
            if span_ns > 0:
                proc_fps = (len(self._proc_timestamps_ns) - 1) * 1e9 / span_ns
        stage_means = {
            k: round(float(np.mean(v)), 3) for k, v in self._stage_totals_ms.items() if len(v) > 0
        }
        return {
            "frames_processed": self._frames_processed,
            "dropped_frames": dropped_frames,
            "capture_fps": round(float(capture_fps), 2),
            "processing_fps": round(float(proc_fps), 2),
            "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
            "latency_max_ms": round(float(np.max(lat)), 2),
            "rss_mb": round(current_rss_mb(), 2),
            "stage_mean_ms": stage_means,
        }


class StageTimer:
    """Minimal perf_counter stopwatch for recording per-stage timings."""

    def __init__(self) -> None:
        self._timings: dict[str, float] = {}
        self._start = time.perf_counter_ns()
        self._last = self._start

    def mark(self, stage_name: str) -> None:
        now = time.perf_counter_ns()
        self._timings[stage_name] = (now - self._last) / 1e6
        self._last = now

    @property
    def timings(self) -> dict[str, float]:
        return self._timings
