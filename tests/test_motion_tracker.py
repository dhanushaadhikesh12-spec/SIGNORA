"""Unit tests for 6-7 vertical oscillation tracking and calibration."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from app.config import MotionConfig
from detection.calibration import CalibrationProfile, CalibrationSession, reset_calibration_file
from detection.models import DetectedHand
from detection.motion_tracker import MotionTracker


def _make_wrist_hand(x: float, y: float, hand_size: float = 0.2, slot: int = 0) -> DetectedHand:
    """Create a DetectedHand centered at a specific wrist coordinate."""
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[0] = [x, y, 0.0]
    pts[9] = [x, y - hand_size, 0.0]
    pts[5] = [x - 0.4 * hand_size, y - 0.9 * hand_size, 0.0]
    pts[17] = [x + 0.4 * hand_size, y - 0.9 * hand_size, 0.0]
    return DetectedHand(
        hand_index=slot,
        handedness="Right" if slot == 0 else "Left",
        confidence=0.95,
        landmarks=pts,
        bbox=(x - 0.1, y - hand_size, x + 0.1, y),
        hand_size=hand_size,
        palm_center=(x, y - 0.5 * hand_size),
    )


def test_detects_vertical_six_seven_oscillation() -> None:
    cfg = MotionConfig(
        min_normalized_amplitude=0.40,
        min_oscillation_cycles=3,
        cooldown_seconds=2.0,
    )
    tracker = MotionTracker(cfg)

    # Simulate 30 FPS vertical 6-7 bounce at ~2.0 Hz for 1.5 seconds
    detected_count = 0
    for i in range(45):
        t = i / 30.0
        # 2.0 Hz vertical sine wave with 0.14 peak-to-peak / 0.20 hand_size = 0.70 normalized
        y = 0.55 + 0.075 * math.sin(2.0 * math.pi * 2.0 * t)
        analysis = tracker.update([_make_wrist_hand(0.5, y, hand_size=0.2)], t)
        if analysis.detected:
            detected_count += 1

    assert detected_count == 1  # Triggers once and respects cooldown during continuous gesture


def test_allows_repeat_after_cooldown() -> None:
    cfg = MotionConfig(
        min_normalized_amplitude=0.40,
        min_oscillation_cycles=3,
        cooldown_seconds=1.0,
    )
    tracker = MotionTracker(cfg)

    triggers: list[float] = []
    # Burst 1: t = 0.0 .. 1.2s
    for i in range(36):
        t = i / 30.0
        y = 0.55 + 0.075 * math.sin(2.0 * math.pi * 2.2 * t)
        if tracker.update([_make_wrist_hand(0.5, y)], t).detected:
            triggers.append(t)

    # Pause: t = 1.2 .. 2.3s
    for i in range(36, 70):
        t = i / 30.0
        if tracker.update([_make_wrist_hand(0.5, 0.55)], t).detected:
            triggers.append(t)

    # Burst 2: t = 2.33 .. 3.5s
    for i in range(70, 108):
        t = i / 30.0
        y = 0.55 + 0.075 * math.sin(2.0 * math.pi * 2.2 * (t - 2.33))
        if tracker.update([_make_wrist_hand(0.5, y)], t).detected:
            triggers.append(t)

    assert len(triggers) == 2
    assert triggers[1] - triggers[0] >= 1.0


def test_rejects_horizontal_waving_and_micro_jitter() -> None:
    tracker = MotionTracker(MotionConfig())

    # Horizontal wave (bye-bye)
    for i in range(50):
        t = i / 30.0
        x = 0.5 + 0.14 * math.sin(2.0 * math.pi * 2.0 * t)
        y = 0.55 + 0.01 * math.sin(2.0 * math.pi * 2.0 * t)
        assert tracker.update([_make_wrist_hand(x, y)], t).detected is False

    tracker.reset()
    # Random micro-jitter noise
    rng = np.random.default_rng(42)
    for i in range(60):
        t = i / 30.0
        x = 0.5 + float(rng.normal(0.0, 0.004))
        y = 0.55 + float(rng.normal(0.0, 0.004))
        assert tracker.update([_make_wrist_hand(x, y)], t).detected is False


def test_two_hand_alternating_juggle_support() -> None:
    cfg = MotionConfig(
        min_normalized_amplitude=0.42,
        min_oscillation_cycles=3,
        two_hand_bonus_enabled=True,
    )
    tracker = MotionTracker(cfg)

    detected_synced = False
    for i in range(45):
        t = i / 30.0
        # Anti-phase alternating hands ("6... 7...")
        y_left = 0.55 + 0.06 * math.sin(2.0 * math.pi * 2.0 * t)
        y_right = 0.55 - 0.06 * math.sin(2.0 * math.pi * 2.0 * t)
        hands = [
            _make_wrist_hand(0.35, y_left, hand_size=0.2, slot=0),
            _make_wrist_hand(0.65, y_right, hand_size=0.2, slot=1),
        ]
        res = tracker.update(hands, t)
        if res.detected and res.two_hand_synced:
            detected_synced = True
            break

    assert detected_synced is True


def test_calibration_session_and_persistence(tmp_path: Path) -> None:
    session = CalibrationSession(duration_seconds=1.6)
    session.start(0.0)
    for i in range(50):
        t = i / 30.0
        y = 0.55 + 0.07 * math.sin(2.0 * math.pi * 2.0 * t)
        done = session.record([_make_wrist_hand(0.5, y, hand_size=0.2)], t)
        if done:
            break

    result, profile = session.finalize()
    assert result.success is True
    assert profile is not None
    assert result.detected_swings >= 3

    cal_path = tmp_path / "cal.json"
    profile.save(cal_path)
    loaded = CalibrationProfile.load(cal_path)
    assert loaded is not None
    assert loaded.min_normalized_amplitude == profile.min_normalized_amplitude
    assert loaded.to_motion_config().calibrated is True

    reset_calibration_file(cal_path)
    assert CalibrationProfile.load(cal_path) is None


def test_calibration_failure_on_static_hand() -> None:
    session = CalibrationSession(duration_seconds=1.5)
    session.start(0.0)
    for i in range(46):
        t = i / 30.0
        session.record([_make_wrist_hand(0.5, 0.55)], t)

    result, profile = session.finalize()
    assert result.success is False
    assert profile is None
    assert "oscillations" in result.message.lower() or "small" in result.message.lower()
