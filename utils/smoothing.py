"""Real-time signal smoothing utilities (One-Euro Filter & EMA)."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    """Compute smoothing factor alpha for a low-pass filter."""
    if dt <= 0.0:
        return 1.0
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Adaptive low-pass filter: jitter-free when still, responsive when moving fast."""

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        """Clear filter history."""
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def filter(self, value: Iterable[float] | np.ndarray, timestamp: float) -> np.ndarray:
        """Filter an N-dimensional vector at the given timestamp (seconds)."""
        x = np.asarray(value, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None or self._x_prev.shape != x.shape:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = float(timestamp)
            return x.copy()

        dt = max(float(timestamp) - self._t_prev, 1e-4)
        self._t_prev = float(timestamp)

        # Derivative (speed) estimation
        dx = (x - self._x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # Adaptive cutoff increases with speed
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-6))
        a = 1.0 / (1.0 + tau / dt)

        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


class ExponentialMovingAverage:
    """Simple scalar EMA filter."""

    def __init__(self, alpha: float = 0.4) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = float(alpha)
        self._value: float | None = None

    def reset(self) -> None:
        """Reset stored state."""
        self._value = None

    def update(self, sample: float) -> float:
        """Update EMA with a new scalar measurement."""
        s = float(sample)
        if self._value is None:
            self._value = s
        else:
            self._value = self.alpha * s + (1.0 - self.alpha) * self._value
        return self._value

    @property
    def value(self) -> float | None:
        """Return current smoothed value if initialized."""
        return self._value
