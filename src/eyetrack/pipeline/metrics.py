"""Lightweight rolling latency, throughput, and RSS memory metrics."""

from __future__ import annotations

from collections import deque
import resource
import time
from typing import Any

import numpy as np


def current_rss_mb() -> float:
    """Return current resident set size in MiB on Linux without external dependencies."""
    try:
        with open("/proc/self/statm", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return pages * 4096.0 / (1024.0 * 1024.0)
    except OSError:
        # Fallback to resource.getrusage (ru_maxrss is KiB on Linux)
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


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
