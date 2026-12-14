"""Unit tests for GestureClassifier stabilization, cooldown, and duplicate suppression."""

from __future__ import annotations

import math

import numpy as np

from app.config import AppConfig, RecognitionMode
from detection.gesture_classifier import GestureClassifier
from detection.models import DetectedHand, GestureType


def _pose_hand(count: int, wrist_y: float = 0.72) -> DetectedHand:
    """Create a valid hand with `count` raised fingers (0..5)."""
    pts = np.zeros((21, 3), dtype=np.float64)
    offset_y = wrist_y - 0.72
    pts[0] = [0.50, 0.72 + offset_y, 0.0]
    pts[1] = [0.44, 0.66 + offset_y, 0.0]
    pts[5] = [0.41, 0.50 + offset_y, 0.0]
    pts[9] = [0.47, 0.48 + offset_y, 0.0]
    pts[13] = [0.53, 0.49 + offset_y, 0.0]
    pts[17] = [0.59, 0.52 + offset_y, 0.0]

    # Thumb raised only when count == 5
    if count >= 5:
        pts[2] = [0.36, 0.60 + offset_y, 0.0]
        pts[3] = [0.30, 0.53 + offset_y, 0.0]
        pts[4] = [0.24, 0.46 + offset_y, 0.0]
    else:
        pts[2] = [0.42, 0.59 + offset_y, 0.0]
        pts[3] = [0.48, 0.54 + offset_y, 0.0]
        pts[4] = [0.54, 0.53 + offset_y, 0.0]

    four = [
        (5, 6, 7, 8, count >= 1),
        (9, 10, 11, 12, count >= 2),
        (13, 14, 15, 16, count >= 3),
        (17, 18, 19, 20, count >= 4),
    ]
    for mcp_i, pip_i, dip_i, tip_i, up in four:
        mx, my, _ = pts[mcp_i]
        if up:
            pts[pip_i] = [mx, my - 0.08, 0.0]
            pts[dip_i] = [mx, my - 0.14, 0.0]
            pts[tip_i] = [mx, my - 0.20, 0.0]
        else:
            pts[pip_i] = [mx, my - 0.04, 0.0]
            pts[dip_i] = [mx, my + 0.03, 0.0]
            pts[tip_i] = [mx, my + 0.08, 0.0]

    hand_size = float(np.linalg.norm(pts[9, :2] - pts[0, :2]))
    return DetectedHand(
        hand_index=0,
        handedness="Right",
        confidence=0.95,
        landmarks=pts,
        bbox=(0.24, 0.28 + offset_y, 0.60, 0.72 + offset_y),
        hand_size=hand_size,
        palm_center=(0.50, 0.54 + offset_y),
    )


def test_finger_stabilization_and_no_duplicate_speech_while_held() -> None:
    cfg = AppConfig(mode=RecognitionMode.FINGER_COUNT)
    cfg.detection.finger_stabilization_frames = 4
    cfg.speech.cooldown_seconds = 0.5
    clf = GestureClassifier(cfg)

    spoken: list[str] = []
    # Hold 1 finger for 15 frames
    for i in range(15):
        t = i / 30.0
        decision, _ = clf.classify([_pose_hand(1)], t)
        if decision.should_speak:
            spoken.append(decision.speech_text)

    assert spoken == ["ONE"]

    # Switch to 3 fingers after cooldown
    for i in range(15, 35):
        t = 0.6 + i / 30.0
        decision, _ = clf.classify([_pose_hand(3)], t)
        if decision.should_speak:
            spoken.append(decision.speech_text)

    assert spoken == ["ONE", "THREE"]


def test_both_mode_prioritizes_six_seven_over_finger_counting() -> None:
    cfg = AppConfig(mode=RecognitionMode.BOTH)
    cfg.detection.finger_stabilization_frames = 4
    clf = GestureClassifier(cfg)

    events: list[tuple[GestureType, str]] = []
    for i in range(48):
        t = i / 30.0
        wy = 0.72 + 0.085 * math.sin(2.0 * math.pi * 2.2 * t)
        decision, _ = clf.classify([_pose_hand(4, wrist_y=wy)], t)
        if decision.should_speak:
            events.append((decision.gesture_type, decision.speech_text))

    assert any(g == GestureType.SIX_SEVEN and text == "SIX SEVEN!" for g, text in events)
