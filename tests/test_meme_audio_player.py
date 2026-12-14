"""Unit & integration tests for 6-7 local MP3 playback and gesture-to-audio routing."""

from __future__ import annotations

import math
from pathlib import Path
import threading

import numpy as np

from app.config import AppConfig, MemeAudioConfig, RecognitionMode, SpeechConfig
from audio.meme_audio_player import MemeAudioPlayer
from audio.speech_engine import SpeechEngine
from detection.gesture_classifier import GestureClassifier
from detection.models import DetectedHand, GestureType


class _ControllableAudioProc:
    """Fake afplay process supporting controlled completion to test non-overlap & post-playback cooldown."""

    def __init__(
        self,
        cmd: list[str],
        executed: list[list[str]],
        started_event: threading.Event | None = None,
        release_event: threading.Event | None = None,
        returncode: int = 0,
    ) -> None:
        self.cmd = cmd
        self._executed = executed
        self._started_event = started_event
        self._release_event = release_event
        self._returncode = returncode
        self._done = False

    def poll(self) -> int | None:
        return self._returncode if self._done else None

    def wait(self, timeout: float | None = None) -> int:
        self._executed.append(self.cmd)
        if self._started_event is not None:
            self._started_event.set()
        if self._release_event is not None:
            self._release_event.wait(timeout=timeout or 2.0)
        self._done = True
        return self._returncode

    def terminate(self) -> None:
        self._done = True
        if self._release_event is not None:
            self._release_event.set()

    def kill(self) -> None:
        self.terminate()


def _make_dummy_mp3(path: Path) -> Path:
    path.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x0fFAKE_MP3_AUDIO_BYTES")
    return path


def _pose_hand(count: int, wrist_y: float = 0.72) -> DetectedHand:
    pts = np.zeros((21, 3), dtype=np.float64)
    dy = wrist_y - 0.72
    pts[0] = [0.50, 0.72 + dy, 0.0]
    pts[1] = [0.44, 0.66 + dy, 0.0]
    pts[5] = [0.41, 0.50 + dy, 0.0]
    pts[9] = [0.47, 0.48 + dy, 0.0]
    pts[13] = [0.53, 0.49 + dy, 0.0]
    pts[17] = [0.59, 0.52 + dy, 0.0]

    if count >= 5:
        pts[2] = [0.36, 0.60 + dy, 0.0]
        pts[3] = [0.30, 0.53 + dy, 0.0]
        pts[4] = [0.24, 0.46 + dy, 0.0]
    else:
        pts[2] = [0.42, 0.59 + dy, 0.0]
        pts[3] = [0.48, 0.54 + dy, 0.0]
        pts[4] = [0.54, 0.53 + dy, 0.0]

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
        bbox=(0.24, 0.28 + dy, 0.60, 0.72 + dy),
        hand_size=hand_size,
        palm_center=(0.50, 0.54 + dy),
    )


def test_missing_audio_file_reports_clear_error_without_tts(tmp_path: Path) -> None:
    missing = tmp_path / "six_seven.mp3"
    errors: list[str] = []
    executed: list[list[str]] = []

    player = MemeAudioPlayer(
        config=MemeAudioConfig(enabled=True, file_path=str(missing)),
        popen_factory=lambda cmd: _ControllableAudioProc(cmd, executed),
        on_error=errors.append,
        afplay_available=True,
    )
    try:
        assert player.play() is False
        assert len(executed) == 0
        assert len(errors) == 1
        assert "not found" in errors[0].lower()
    finally:
        player.shutdown()


def test_prevents_overlapping_playback_and_enforces_post_playback_cooldown(tmp_path: Path) -> None:
    mp3 = _make_dummy_mp3(tmp_path / "six_seven.mp3")
    now = [100.0]
    executed: list[list[str]] = []
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def on_state(is_playing: bool, _msg: str | None) -> None:
        if not is_playing:
            finished.set()

    player = MemeAudioPlayer(
        config=MemeAudioConfig(enabled=True, file_path=str(mp3), volume=0.75, cooldown_seconds=2.5),
        popen_factory=lambda cmd: _ControllableAudioProc(cmd, executed, started, release),
        on_playback_state=on_state,
        time_fn=lambda: now[0],
        afplay_available=True,
    )

    try:
        assert player.play() is True
        assert started.wait(timeout=1.0)
        assert player.is_playing is True

        # Overlapping calls while actively playing must be rejected
        assert player.play() is False
        assert player.play(force=True) is False
        assert len(executed) == 1

        # Advance clock to clip end and finish playback at t=103.0
        now[0] = 103.0
        release.set()
        assert finished.wait(timeout=1.0)
        assert player.is_playing is False

        # Within 2.5s post-playback cooldown -> blocked
        now[0] = 104.5
        assert player.play() is False

        # After 2.5s post-playback cooldown -> allowed
        now[0] = 105.6
        started.clear()
        assert player.play() is True
        assert started.wait(timeout=1.0)
        assert len(executed) == 2
        assert executed[0] == ["afplay", "-v", "0.75", str(mp3)]
    finally:
        release.set()
        player.shutdown()


def test_gesture_routing_plays_mp3_for_six_seven_and_tts_for_fingers(tmp_path: Path) -> None:
    mp3 = _make_dummy_mp3(tmp_path / "six_seven.mp3")
    tts_cmds: list[list[str]] = []
    audio_cmds: list[list[str]] = []
    tts_done = threading.Event()
    audio_done = threading.Event()

    cfg = AppConfig(mode=RecognitionMode.BOTH)
    cfg.detection.finger_stabilization_frames = 3
    cfg.speech = SpeechConfig(enabled=True, volume=1.0, cooldown_seconds=0.4)
    cfg.meme_audio = MemeAudioConfig(enabled=True, file_path=str(mp3), volume=0.85, cooldown_seconds=1.5)

    speech = SpeechEngine(
        config=cfg.speech,
        popen_factory=lambda cmd: _ControllableAudioProc(cmd, tts_cmds, started_event=tts_done),
    )
    meme_audio = MemeAudioPlayer(
        config=cfg.meme_audio,
        popen_factory=lambda cmd: _ControllableAudioProc(cmd, audio_cmds, started_event=audio_done),
        afplay_available=True,
    )
    clf = GestureClassifier(cfg)

    try:
        # 1. Hold 2 fingers -> triggers TTS "TWO", NOT MP3
        for i in range(6):
            decision, _ = clf.classify([_pose_hand(2)], i / 30.0)
            if decision.should_speak and decision.gesture_type == GestureType.FINGER_COUNT:
                speech.speak(decision.speech_text)

        assert tts_done.wait(timeout=1.0)
        assert [cmd[-1] for cmd in tts_cmds] == ["TWO"]
        assert len(audio_cmds) == 0

        # 2. Perform 6-7 vertical bounce -> triggers MP3 playback, NOT TTS
        for i in range(6, 55):
            t = i / 30.0
            wy = 0.72 + 0.085 * math.sin(2.0 * math.pi * 2.2 * t)
            decision, _ = clf.classify([_pose_hand(4, wrist_y=wy)], t)
            if decision.should_speak and decision.gesture_type == GestureType.SIX_SEVEN:
                speech.stop_current()
                speech.clear_queue()
                meme_audio.play()

        assert audio_done.wait(timeout=1.0)
        assert len(audio_cmds) == 1
        assert audio_cmds[0] == ["afplay", "-v", "0.85", str(mp3)]
        # Verify TTS was NOT called for SIX SEVEN
        assert all("SIX" not in cmd[-1] for cmd in tts_cmds)
    finally:
        speech.shutdown()
        meme_audio.shutdown()
