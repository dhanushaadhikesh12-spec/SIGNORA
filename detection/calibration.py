"""Interactive calibration recorder and local JSON profile manager for 6-7 motion."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from app.config import DEFAULT_CALIBRATION_PATH, MotionConfig
from detection.models import DetectedHand, WRIST
from detection.motion_tracker import MotionTracker


@dataclass
class CalibrationResult:
    """Outcome of analyzing a calibration recording session."""

    success: bool
    message: str
    measured_amplitude: float = 0.0
    measured_frequency_hz: float = 0.0
    detected_swings: int = 0
    config: MotionConfig | None = None


@dataclass
class CalibrationProfile:
    """Locally persisted numerical calibration parameters (no video/images stored)."""

    min_normalized_amplitude: float
    min_oscillation_cycles: int
    min_frequency_hz: float
    max_frequency_hz: float
    max_lateral_ratio: float
    measured_amplitude: float
    measured_frequency_hz: float
    calibrated_at_iso: str

    def to_motion_config(self, base: MotionConfig | None = None) -> MotionConfig:
        """Apply calibrated parameters onto a MotionConfig copy."""
        cfg = MotionConfig(**asdict(base)) if base is not None else MotionConfig()
        cfg.min_normalized_amplitude = float(self.min_normalized_amplitude)
        cfg.min_oscillation_cycles = int(self.min_oscillation_cycles)
        cfg.min_frequency_hz = float(self.min_frequency_hz)
        cfg.max_frequency_hz = float(self.max_frequency_hz)
        cfg.max_lateral_ratio = float(self.max_lateral_ratio)
        cfg.calibrated = True
        return cfg

    def save(self, path: Path = DEFAULT_CALIBRATION_PATH) -> None:
        """Save calibration profile to a local JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_CALIBRATION_PATH) -> "CalibrationProfile | None":
        """Load calibration profile from local JSON if valid."""
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            valid_keys = set(cls.__dataclass_fields__.keys())
            filtered = {k: v for k, v in raw.items() if k in valid_keys}
            return cls(**filtered)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None


class CalibrationSession:
    """Records wrist trajectory samples during calibration and derives personalized thresholds."""

    def __init__(self, duration_seconds: float = 3.5) -> None:
        self.duration_seconds = float(duration_seconds)
        self._active = False
        self._start_t: float = 0.0
        self._samples: list[tuple[float, float, float, float]] = []  # (t, x, y, hand_size)

    @property
    def is_active(self) -> bool:
        return self._active

    def start(self, now_s: float) -> None:
        """Begin collecting calibration samples."""
        self._active = True
        self._start_t = float(now_s)
        self._samples.clear()

    def cancel(self) -> None:
        """Abort calibration without saving."""
        self._active = False
        self._samples.clear()

    def progress(self, now_s: float) -> float:
        """Return completion fraction in [0.0, 1.0]."""
        if not self._active:
            return 0.0
        elapsed = max(0.0, float(now_s) - self._start_t)
        return min(1.0, elapsed / max(self.duration_seconds, 0.1))

    def record(self, hands: Sequence[DetectedHand], now_s: float) -> bool:
        """Record primary hand wrist sample. Returns True when capture window is complete."""
        if not self._active:
            return False

        if hands:
            # Track the hand with larger confidence/size consistently (slot 0)
            primary = hands[0]
            wrist = primary.landmarks[WRIST]
            self._samples.append(
                (float(now_s), float(wrist[0]), float(wrist[1]), max(primary.hand_size, 0.04))
            )

        if (float(now_s) - self._start_t) >= self.duration_seconds:
            self._active = False
            return True
        return False

    def finalize(self, base_config: MotionConfig | None = None) -> tuple[CalibrationResult, CalibrationProfile | None]:
        """Analyze recorded samples and build a personalized CalibrationProfile if valid."""
        self._active = False
        if len(self._samples) < 18:
            return (
                CalibrationResult(
                    success=False,
                    message="Not enough hand frames captured. Keep your hand clearly visible during calibration.",
                ),
                None,
            )

        ts = np.array([s[0] for s in self._samples], dtype=np.float64)
        xs = np.array([s[1] for s in self._samples], dtype=np.float64)
        ys = np.array([s[2] for s in self._samples], dtype=np.float64)
        scales = np.array([s[3] for s in self._samples], dtype=np.float64)

        if (ts[-1] - ts[0]) < 1.0:
            return (
                CalibrationResult(
                    success=False,
                    message="Hand tracking duration was too short. Hold your hand in view for the full calibration.",
                ),
                None,
            )

        scale = max(float(np.median(scales)), 0.04)
        y_norm = (ys - ys.mean()) / scale
        x_norm = (xs - xs.mean()) / scale

        # Light temporal smoothing for noise immunity
        if len(y_norm) >= 5:
            kernel = np.array([0.2, 0.6, 0.2])
            y_smooth = np.convolve(y_norm, kernel, mode="same")
        else:
            y_smooth = y_norm

        extrema = MotionTracker._extract_extrema(ts, y_smooth, hysteresis=0.16)
        swings: list[float] = []
        dts: list[float] = []
        for i in range(1, len(extrema)):
            swing = abs(extrema[i].y_norm - extrema[i - 1].y_norm)
            dt = extrema[i].t - extrema[i - 1].t
            if swing >= 0.16 and 0.05 <= dt <= 1.2:
                swings.append(swing)
                dts.append(dt)

        if len(swings) < 3:
            return (
                CalibrationResult(
                    success=False,
                    message="Could not detect clear up-and-down 6-7 oscillations. Try larger vertical bounces.",
                    detected_swings=len(swings),
                ),
                None,
            )

        dy_path = float(np.sum(np.abs(np.diff(y_smooth))))
        dx_path = float(np.sum(np.abs(np.diff(x_norm))))
        lateral_ratio = dx_path / max(dy_path, 1e-6)
        if lateral_ratio > 1.6:
            return (
                CalibrationResult(
                    success=False,
                    message="Detected mostly side-to-side motion. Move your hand clearly up and down.",
                    detected_swings=len(swings),
                ),
                None,
            )

        med_amp = float(np.median(swings))
        if med_amp < 0.22:
            return (
                CalibrationResult(
                    success=False,
                    message="Vertical movement amplitude was too small. Bounce your hand a bit more boldly.",
                    measured_amplitude=med_amp,
                    detected_swings=len(swings),
                ),
                None,
            )

        med_dt = float(np.median(dts))
        freq_hz = 1.0 / (2.0 * max(med_dt, 1e-4))

        min_amp = float(np.clip(med_amp * 0.64, 0.22, 1.15))
        min_freq = float(np.clip(freq_hz * 0.55, 0.65, 2.2))
        max_freq = float(np.clip(freq_hz * 1.85, 3.2, 7.5))
        req_cycles = int(np.clip(min(len(swings) - 1, 4), 2, 4))
        max_lat = float(np.clip(max(1.35, lateral_ratio * 1.35), 1.2, 1.85))

        profile = CalibrationProfile(
            min_normalized_amplitude=round(min_amp, 3),
            min_oscillation_cycles=req_cycles,
            min_frequency_hz=round(min_freq, 2),
            max_frequency_hz=round(max_freq, 2),
            max_lateral_ratio=round(max_lat, 2),
            measured_amplitude=round(med_amp, 3),
            measured_frequency_hz=round(freq_hz, 2),
            calibrated_at_iso=datetime.now(timezone.utc).isoformat(),
        )
        motion_cfg = profile.to_motion_config(base_config)

        return (
            CalibrationResult(
                success=True,
                message=(
                    f"Calibration successful! Amplitude {med_amp:.2f}x palm, "
                    f"tempo {freq_hz:.1f} Hz ({len(swings)} swings captured)."
                ),
                measured_amplitude=med_amp,
                measured_frequency_hz=freq_hz,
                detected_swings=len(swings),
                config=motion_cfg,
            ),
            profile,
        )


def reset_calibration_file(path: Path = DEFAULT_CALIBRATION_PATH) -> None:
    """Delete locally saved calibration profile if it exists."""
    if path.exists():
        path.unlink()
