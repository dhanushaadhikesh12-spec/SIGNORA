"""Non-blocking offline macOS speech engine for finger counting (ONE through FIVE)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Protocol

from app.config import SpeechConfig


class SubprocessLike(Protocol):
    """Minimal subprocess protocol for clean testing."""

    def poll(self) -> int | None: ...
    def wait(self, timeout: float | None = None) -> int: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...


PopenFactory = Callable[[list[str]], SubprocessLike]


@dataclass(frozen=True)
class SpeechRequest:
    """Queued utterance item."""

    text: str
    voice: str
    rate_wpm: int
    volume: float
    timestamp: float = 0.0


def list_macos_voices() -> list[str]:
    """Query installed macOS voices using `say -v ?`."""
    fallback = ["Samantha", "Daniel", "Karen", "Albert", "Good News", "Jester"]
    if sys.platform != "darwin" or shutil.which("say") is None:
        return fallback
    try:
        proc = subprocess.run(
            ["say", "-v", "?"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return fallback
        voices: list[str] = []
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            # Format: "Voice Name          en_US    # sample"
            parts = line.split("#", 1)[0].strip().rsplit(None, 1)
            if parts:
                name = parts[0].strip()
                if name and name not in voices:
                    voices.append(name)
        return voices if voices else fallback
    except Exception:
        return fallback


class SpeechEngine:
    """Thread-safe, non-blocking macOS speech synthesizer."""

    def __init__(
        self,
        config: SpeechConfig | None = None,
        popen_factory: PopenFactory | None = None,
        on_speech_state: Callable[[str | None], None] | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or SpeechConfig()
        self._popen_factory: PopenFactory = popen_factory or self._default_popen
        self._on_speech_state = on_speech_state
        self._time_fn = time_fn or time.monotonic

        self._queue: queue.Queue[SpeechRequest | None] = queue.Queue(maxsize=6)
        self._lock = threading.Lock()
        self._active_proc: SubprocessLike | None = None
        self._stop_event = threading.Event()

        self._last_spoken_text: str | None = None
        self._last_spoken_at: float = -1e9

        self._say_available = sys.platform == "darwin" and shutil.which("say") is not None
        self._afplay_available = shutil.which("afplay") is not None

        self._worker = threading.Thread(
            target=self._run_worker,
            name="SixSevenSpeechWorker",
            daemon=True,
        )
        self._worker.start()

    @staticmethod
    def _default_popen(cmd: list[str]) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def update_config(self, config: SpeechConfig) -> None:
        """Update speech configuration safely at runtime."""
        with self._lock:
            self.config = config

    def speak(
        self,
        text: str,
        *,
        force: bool = False,
        voice_override: str | None = None,
        rate_override: int | None = None,
        volume_override: float | None = None,
    ) -> bool:
        """Queue speech if enabled and outside cooldown/duplicate bounds."""
        clean_text = text.strip()
        if not clean_text or self._stop_event.is_set():
            return False

        now = self._time_fn()
        with self._lock:
            cfg = self.config
            if not cfg.enabled and not force:
                return False

            if not force:
                if (
                    clean_text == self._last_spoken_text
                    and (now - self._last_spoken_at) < max(cfg.cooldown_seconds, 0.2)
                ):
                    return False
                if (now - self._last_spoken_at) < min(cfg.cooldown_seconds, 0.4):
                    return False

            self._last_spoken_text = clean_text
            self._last_spoken_at = now

            req = SpeechRequest(
                text=clean_text,
                voice=voice_override or cfg.voice,
                rate_wpm=int(rate_override if rate_override is not None else cfg.rate_wpm),
                volume=float(volume_override if volume_override is not None else cfg.volume),
                timestamp=now,
            )

        try:
            self._queue.put_nowait(req)
            return True
        except queue.Full:
            # Drop oldest item to keep speech responsive
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(req)
                return True
            except queue.Full:
                return False

    def _clear_pending_queue(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
                self._queue.task_done()
                if item is None:
                    # Preserve shutdown sentinel if already queued
                    self._queue.put_nowait(None)
                    break
            except queue.Empty:
                break

    def clear_queue(self) -> None:
        """Discard any pending finger-count utterances in the queue."""
        self._clear_pending_queue()

    def stop_current(self) -> None:
        """Terminate any currently speaking subprocess immediately."""
        with self._lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def shutdown(self) -> None:
        """Stop current speech, drain queue, and join worker thread cleanly."""
        self._stop_event.set()
        self.stop_current()
        self._clear_pending_queue()
        try:
            self._queue.put(None, timeout=0.5)
        except queue.Full:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                req = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if req is None:
                self._queue.task_done()
                break

            try:
                self._execute_request(req)
            finally:
                self._queue.task_done()

    def _execute_request(self, req: SpeechRequest) -> None:
        if self._stop_event.is_set():
            return
        if not self._say_available and self._popen_factory is self._default_popen:
            return

        if self._on_speech_state is not None:
            self._on_speech_state(req.text)

        tmp_audio_path: Path | None = None
        try:
            use_afplay = req.volume < 0.96 and self._afplay_available and self._popen_factory is self._default_popen
            if use_afplay:
                fd, tmp_name = tempfile.mkstemp(prefix="six_seven_", suffix=".aiff")
                os.close(fd)
                tmp_audio_path = Path(tmp_name)

                synth_cmd = [
                    "say",
                    "-v",
                    req.voice,
                    "-r",
                    str(req.rate_wpm),
                    "-o",
                    str(tmp_audio_path),
                    req.text,
                ]
                proc = self._popen_factory(synth_cmd)
                with self._lock:
                    self._active_proc = proc
                rc = proc.wait(timeout=8.0)
                if rc == 0 and not self._stop_event.is_set() and tmp_audio_path.exists() and tmp_audio_path.stat().st_size > 4096:
                    play_cmd = [
                        "afplay",
                        "-v",
                        f"{max(0.05, min(1.0, req.volume)):.2f}",
                        str(tmp_audio_path),
                    ]
                    play_proc = self._popen_factory(play_cmd)
                    with self._lock:
                        self._active_proc = play_proc
                    play_proc.wait(timeout=8.0)
                elif not self._stop_event.is_set() and rc != 0:
                    # Fallback to direct `say` if `-o` failed
                    direct_proc = self._popen_factory(["say", "-v", req.voice, "-r", str(req.rate_wpm), req.text])
                    with self._lock:
                        self._active_proc = direct_proc
                    direct_proc.wait(timeout=8.0)
            else:
                cmd = ["say", "-v", req.voice, "-r", str(req.rate_wpm), req.text]
                proc = self._popen_factory(cmd)
                with self._lock:
                    self._active_proc = proc
                proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            self.stop_current()
        except Exception:
            # Never crash the background speech thread
            pass
        finally:
            with self._lock:
                self._active_proc = None
            if tmp_audio_path is not None and tmp_audio_path.exists():
                try:
                    tmp_audio_path.unlink()
                except OSError:
                    pass
            if self._on_speech_state is not None:
                self._on_speech_state(None)
