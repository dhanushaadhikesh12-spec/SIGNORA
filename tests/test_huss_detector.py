"""Unit & integration tests for the independent HUSS HUSS HUSS detector and audio routing."""

from __future__ import annotations

import math
from pathlib import Path
import threading

import numpy as np
import pytest

from app.config import AppConfig, HussAudioConfig, HussConfig, RecognitionMode
from audio.meme_audio_player import MemeAudioPlayer
from detection.gesture_classifier import GestureClassifier
from detection.huss_detector import HussDetector
from detection.models import (
    DetectedPose,
    GestureType,
    POSE_LEFT_ELBOW,
    POSE_LEFT_SHOULDER,
    POSE_LEFT_WRIST,
    POSE_RIGHT_ELBOW,
    POSE_RIGHT_SHOULDER,
    POSE_RIGHT_WRIST,
)


def _make_pose(
    wrist_sep_norm: float,
    shoulder_width: float = 0.25,
    wrist_y_offset_norm: float = 0.35,
    mirrored: bool = True,
    visibility: float = 0.95,
) -> DetectedPose:
    """Create a synthetic upper-body pose with configurable wrist separation at chest."""
    lms = np.zeros((33, 3), dtype=np.float64)
    vis = np.full(33, visibility, dtype=np.float64)

    cx, sy = 0.5, 0.35
    sign = 1.0 if mirrored else -1.0
    l_sh_x = cx + sign * 0.5 * shoulder_width
    r_sh_x = cx - sign * 0.5 * shoulder_width

    lms[POSE_LEFT_SHOULDER] = [l_sh_x, sy, 0.0]
    lms[POSE_RIGHT_SHOULDER] = [r_sh_x, sy, 0.0]

    # Elbows sit slightly outside shoulders & below shoulders
    el_y = sy + 0.65 * shoulder_width
    lms[POSE_LEFT_ELBOW] = [cx + sign * 0.72 * shoulder_width, el_y, 0.0]
    lms[POSE_RIGHT_ELBOW] = [cx - sign * 0.72 * shoulder_width, el_y, 0.0]

    # Wrists sit symmetrically around chest center at separation `wrist_sep_norm * shoulder_width`
    wr_y = sy + wrist_y_offset_norm * shoulder_width
    half_sep = 0.5 * wrist_sep_norm * shoulder_width
    lms[POSE_LEFT_WRIST] = [cx + sign * half_sep, wr_y, 0.0]
    lms[POSE_RIGHT_WRIST] = [cx - sign * half_sep, wr_y, 0.0]

    chest_y = sy + 0.35 * shoulder_width
    return DetectedPose(
        landmarks=lms,
        visibility=vis,
        shoulder_width=shoulder_width,
        chest_center=(cx, chest_y),
    )


@pytest.mark.parametrize("mirrored", [True, False])
@pytest.mark.parametrize("shoulder_width", [0.16, 0.28])
def test_huss_detects_two_rapid_cross_uncross_cycles(mirrored: bool, shoulder_width: float) -> None:
    detector = HussDetector(HussConfig(min_cycles=2, cooldown_seconds=2.0))

    # Trajectory: start open (+0.7) -> cross (-0.25) -> uncross (+0.7) -> cross (-0.25) -> uncross (+0.7)
    # Two full cycles at ~1.6 Hz over 1.3s
    triggered = False
    for i in range(45):
        t = i / 30.0
        # Starts open (+0.72), crosses (-0.24) around t=0.25s and t=0.85s, uncrosses rapidly around t=0.5s and t=1.1s
        sep = 0.24 + 0.48 * math.cos(2.0 * math.pi * 1.65 * t)
        pose = _make_pose(sep, shoulder_width=shoulder_width, mirrored=mirrored)
        res = detector.update(pose, [], t)
        if res.detected:
            triggered = True
            assert res.cycles_completed >= 2
            assert res.confidence >= 0.6
            break

    assert triggered is True


def test_huss_rejects_single_cycle_and_static_crossed_arms() -> None:
    detector = HussDetector(HussConfig(min_cycles=2))

    # 1. Static crossed arms for 3 seconds -> must NEVER trigger
    for i in range(90):
        t = i / 30.0
        pose = _make_pose(-0.22)
        res = detector.update(pose, [], t)
        assert res.detected is False
        assert res.is_crossed is True

    detector.reset()

    # 2. Only ONE cross-and-uncross cycle, then remain open -> must NOT trigger
    for i in range(60):
        t = i / 30.0
        if t < 0.25:
            sep = 0.70 - (0.95 * (t / 0.25))
        elif t < 0.50:
            sep = -0.25 + (0.95 * ((t - 0.25) / 0.25))
        else:
            sep = 0.70
        res = detector.update(_make_pose(sep), [], t)
        assert res.detected is False


def test_huss_rejects_slow_uncross_and_overhead_arms() -> None:
    detector = HussDetector(HussConfig(min_cycles=2, min_uncross_speed=0.65))

    # Slow casual crossing/uncrossing (takes ~1.8s per half cycle -> speed ~0.5 < 0.65)
    for i in range(180):
        t = i / 30.0
        sep = 0.22 + 0.45 * math.cos(2.0 * math.pi * 0.25 * t)
        res = detector.update(_make_pose(sep), [], t)
        assert res.detected is False

    detector.reset()

    # Rapid crossing/uncrossing high above head (outside chest zone)
    for i in range(45):
        t = i / 30.0
        sep = 0.24 + 0.48 * math.cos(2.0 * math.pi * 1.65 * t)
        res = detector.update(_make_pose(sep, wrist_y_offset_norm=-1.2), [], t)
        assert res.detected is False


def test_huss_cooldown_and_audio_integration(tmp_path: Path) -> None:
    huss_mp3 = tmp_path / "huss_huss_huss.mp3"
    huss_mp3.write_bytes(b"ID3\x03\x00FAKE_HUSS_MP3")

    played_cmds: list[list[str]] = []
    done = threading.Event()

    class _FakeProc:
        def __init__(self, cmd: list[str]) -> None:
            self.cmd = cmd
            self._d = False

        def poll(self) -> int | None:
            return 0 if self._d else None

        def wait(self, timeout: float | None = None) -> int:
            played_cmds.append(self.cmd)
            self._d = True
            done.set()
            return 0

        def terminate(self) -> None:
            self._d = True

        def kill(self) -> None:
            self._d = True

    cfg = AppConfig(mode=RecognitionMode.HUSS)
    cfg.huss.cooldown_seconds = 1.5
    cfg.huss_audio = HussAudioConfig(enabled=True, file_path=str(huss_mp3), volume=0.9, cooldown_seconds=1.5)

    clf = GestureClassifier(cfg)
    player = MemeAudioPlayer(
        config=cfg.huss_audio,
        popen_factory=lambda cmd: _FakeProc(cmd),
        afplay_available=True,
        clip_label="HUSS HUSS HUSS audio",
        default_path=huss_mp3,
    )

    try:
        triggers = 0
        for i in range(45):
            t = i / 30.0
            sep = 0.24 + 0.48 * math.cos(2.0 * math.pi * 1.65 * t)
            decision, _ = clf.classify([], t, pose=_make_pose(sep))
            if decision.should_speak and decision.gesture_type == GestureType.HUSS:
                triggers += 1
                player.play()

        assert triggers == 1
        assert done.wait(timeout=1.0)
        assert played_cmds[0] == ["afplay", "-v", "0.90", str(huss_mp3)]
    finally:
        player.shutdown()


def test_missing_huss_audio_reports_clear_error(tmp_path: Path) -> None:
    missing = tmp_path / "huss_huss_huss.mp3"
    errs: list[str] = []
    player = MemeAudioPlayer(
        config=HussAudioConfig(enabled=True, file_path=str(missing)),
        on_error=errs.append,
        afplay_available=True,
        clip_label="HUSS HUSS HUSS audio",
        default_path=missing,
    )
    try:
        assert player.play() is False
        assert len(errs) == 1
        assert "huss" in errs[0].lower() and "not found" in errs[0].lower()
    finally:
        player.shutdown()
