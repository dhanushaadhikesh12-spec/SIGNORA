"""Lightweight FPS and processing latency metrics."""

from __future__ import annotations

import resource
import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class PerformanceSnapshot:
    """Point-in-time performance telemetry."""

    fps: float
    frame_time_ms: float
    rss_mb: float


class PerformanceMonitor:
    """Tracks rolling frame rate, frame processing time, and process RSS memory."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=max(window_size, 2))
        self._durations_ms: deque[float] = deque(maxlen=max(window_size, 2))

    def reset(self) -> None:
        """Clear accumulated timings."""
        self._timestamps.clear()
        self._durations_ms.clear()

    def tick(self, processing_duration_s: float | None = None) -> PerformanceSnapshot:
        """Record a processed frame and return current performance stats."""
        now = time.perf_counter()
        self._timestamps.append(now)
        if processing_duration_s is not None:
            self._durations_ms.append(max(0.0, processing_duration_s * 1000.0))

        fps = 0.0
        if len(self._timestamps) >= 2:
            elapsed = self._timestamps[-1] - self._timestamps[0]
            if elapsed > 1e-6:
                fps = (len(self._timestamps) - 1) / elapsed

        avg_ms = (
            sum(self._durations_ms) / len(self._durations_ms)
            if self._durations_ms
            else 0.0
        )

        # On macOS, ru_maxrss is reported in bytes
        rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_mb = rss_bytes / (1024.0 * 1024.0)

        return PerformanceSnapshot(fps=fps, frame_time_ms=avg_ms, rss_mb=rss_mb)
