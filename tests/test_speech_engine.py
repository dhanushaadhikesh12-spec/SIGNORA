"""Unit tests for SpeechEngine finger-counting TTS queueing and duplicate suppression."""

from __future__ import annotations

import threading

from app.config import SpeechConfig
from audio.speech_engine import SpeechEngine


class _FakeProc:
    def __init__(self, cmd: list[str], executed: list[list[str]], done_event: threading.Event | None = None) -> None:
        self.cmd = cmd
        self._executed = executed
        self._done = False
        self._done_event = done_event

    def poll(self) -> int | None:
        return 0 if self._done else None

    def wait(self, timeout: float | None = None) -> int:
        self._executed.append(self.cmd)
        self._done = True
        if self._done_event is not None:
            self._done_event.set()
        return 0

    def terminate(self) -> None:
        self._done = True

    def kill(self) -> None:
        self._done = True


def test_speech_engine_queues_and_prevents_duplicates() -> None:
    now = [10.0]
    executed: list[list[str]] = []
    done_event = threading.Event()

    def fake_popen(cmd: list[str]) -> _FakeProc:
        return _FakeProc(cmd, executed, done_event)

    cfg = SpeechConfig(enabled=True, voice="Samantha", rate_wpm=200, volume=1.0, cooldown_seconds=1.5)
    engine = SpeechEngine(config=cfg, popen_factory=fake_popen, time_fn=lambda: now[0])

    try:
        assert engine.speak("ONE") is True
        assert done_event.wait(timeout=1.0)
        # Same word within cooldown is blocked
        now[0] += 0.3
        assert engine.speak("ONE") is False

        # Different word after brief settle window speaks
        done_event.clear()
        now[0] += 0.5
        assert engine.speak("THREE") is True
        assert done_event.wait(timeout=1.0)

        assert [cmd[-1] for cmd in executed] == ["ONE", "THREE"]
    finally:
        engine.shutdown()


def test_speech_engine_disabled_respects_mute_and_force() -> None:
    executed: list[list[str]] = []
    done_event = threading.Event()

    cfg = SpeechConfig(enabled=False, volume=1.0)
    engine = SpeechEngine(
        config=cfg,
        popen_factory=lambda cmd: _FakeProc(cmd, executed, done_event),
    )

    try:
        assert engine.speak("TWO") is False
        assert len(executed) == 0

        # Test Voice button uses force=True even when muted
        assert engine.speak("ONE, TWO, THREE", force=True) is True
        assert done_event.wait(timeout=1.0)
        assert len(executed) == 1
        assert executed[0][-1] == "ONE, TWO, THREE"
    finally:
        engine.shutdown()
