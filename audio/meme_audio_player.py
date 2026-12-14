"""Asynchronous local audio file playback engine for the 6-7 meme gesture."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Callable, Protocol

from app.config import DEFAULT_SIX_SEVEN_AUDIO_PATH, MemeAudioConfig


class AudioClipConfig(Protocol):
    """Protocol shared by local audio clip configs (6-7 and HUSS)."""

    enabled: bool
    file_path: str
    volume: float
    cooldown_seconds: float


class AudioSubprocessLike(Protocol):
    """Minimal subprocess protocol for testable audio playback."""

    def poll(self) -> int | None: ...
    def wait(self, timeout: float | None = None) -> int: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...


AudioPopenFactory = Callable[[list[str]], AudioSubprocessLike]


class MemeAudioPlayer:
    """Plays a dedicated local gesture audio clip asynchronously without overlap or TTS fallback."""

    def __init__(
        self,
        config: AudioClipConfig | None = None,
        popen_factory: AudioPopenFactory | None = None,
        on_playback_state: Callable[[bool, str | None], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        time_fn: Callable[[], float] | None = None,
        afplay_available: bool | None = None,
        clip_label: str = "6-7 meme audio",
        default_path: Path = DEFAULT_SIX_SEVEN_AUDIO_PATH,
    ) -> None:
        self.config: AudioClipConfig = config or MemeAudioConfig()
        self._clip_label = clip_label
        self._default_path = default_path
        self._popen_factory: AudioPopenFactory = popen_factory or self._default_popen
        self._on_playback_state = on_playback_state
        self._on_error = on_error
        self._time_fn = time_fn or time.monotonic
        self._afplay_available = (
            afplay_available
            if afplay_available is not None
            else (shutil.which("afplay") is not None)
        )

        self._lock = threading.Lock()
        self._is_playing = False
        self._stopped = False
        self._terminated_by_user = False
        self._active_proc: AudioSubprocessLike | None = None
        self._playback_thread: threading.Thread | None = None
        self._last_playback_ended_at: float = -1e9

    @staticmethod
    def _default_popen(cmd: list[str]) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    @property
    def is_playing(self) -> bool:
        """Return True while the 6-7 audio clip is actively playing."""
        with self._lock:
            return self._is_playing

    def update_config(self, config: AudioClipConfig) -> None:
        """Update playback volume, cooldown, and audio path safely."""
        with self._lock:
            self.config = config

    def check_audio_file(self) -> tuple[bool, Path, str]:
        """Validate that the configured local audio file exists and is non-empty."""
        with self._lock:
            raw_path = self.config.file_path or str(self._default_path)
        audio_path = Path(raw_path).expanduser()
        if not audio_path.exists():
            return (
                False,
                audio_path,
                (
                    f"{self._clip_label} file not found at:\n{audio_path}\n\n"
                    f"Place a legally obtained clip at '{audio_path.name}' inside 'assets/audio/' "
                    "or select a local audio file in the Audio panel."
                ),
            )
        if not audio_path.is_file():
            return (
                False,
                audio_path,
                f"Configured {self._clip_label} path is not a file: {audio_path}",
            )
        try:
            if audio_path.stat().st_size <= 0:
                return (
                    False,
                    audio_path,
                    f"Configured {self._clip_label} file is empty: {audio_path}",
                )
        except OSError as exc:
            return False, audio_path, f"Unable to read {self._clip_label} file: {exc}"
        return True, audio_path, ""

    def play(self, *, force: bool = False) -> bool:
        """Start asynchronous playback if idle, enabled, and past post-playback cooldown."""
        with self._lock:
            if self._stopped:
                return False
            if not self.config.enabled and not force:
                return False
            # Requirement 7: Prevent overlapping playback under all circumstances
            if self._is_playing:
                return False

            now = self._time_fn()
            if (
                not force
                and self._last_playback_ended_at > -1e8
                and (now - self._last_playback_ended_at) < self.config.cooldown_seconds
            ):
                return False

            volume = max(0.05, min(1.0, float(self.config.volume)))

        ok, audio_path, err_msg = self.check_audio_file()
        if not ok:
            if self._on_error is not None:
                self._on_error(err_msg)
            return False

        if not self._afplay_available and self._popen_factory is self._default_popen:
            if self._on_error is not None:
                self._on_error(
                    "macOS 'afplay' command was not found on PATH; cannot play local 6-7 audio file."
                )
            return False

        with self._lock:
            if self._stopped or self._is_playing:
                return False
            self._is_playing = True
            self._terminated_by_user = False

            thread = threading.Thread(
                target=self._run_playback,
                args=(audio_path, volume),
                name="SixSevenMemeAudioWorker",
                daemon=True,
            )
            self._playback_thread = thread
            thread.start()
            return True

    def stop(self) -> None:
        """Stop active audio playback immediately if running."""
        with self._lock:
            proc = self._active_proc
            self._terminated_by_user = True
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def shutdown(self) -> None:
        """Stop any running playback and join the background playback thread."""
        with self._lock:
            self._stopped = True
            thread = self._playback_thread
        self.stop()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def _run_playback(self, audio_path: Path, volume: float) -> None:
        if self._on_playback_state is not None:
            self._on_playback_state(True, f"Playing {self._clip_label} ({audio_path.name})")

        cmd = ["afplay", "-v", f"{volume:.2f}", str(audio_path)]
        error_to_report: str | None = None

        try:
            proc = self._popen_factory(cmd)
            with self._lock:
                self._active_proc = proc
            rc = proc.wait(timeout=30.0)
            with self._lock:
                user_stopped = self._terminated_by_user or self._stopped
            if rc != 0 and not user_stopped:
                error_to_report = (
                    f"Failed to play '{audio_path.name}' (afplay exited with code {rc}). "
                    "Verify the audio file is a valid MP3/WAV/M4A/AIFF clip."
                )
        except subprocess.TimeoutExpired:
            self.stop()
            error_to_report = f"Audio playback timed out for '{audio_path.name}'."
        except Exception as exc:
            error_to_report = f"Audio playback error for '{audio_path.name}': {exc}"
        finally:
            ended_at = self._time_fn()
            with self._lock:
                self._active_proc = None
                self._is_playing = False
                self._last_playback_ended_at = ended_at
                self._playback_thread = None

            if self._on_playback_state is not None:
                self._on_playback_state(False, None)
            if error_to_report is not None and self._on_error is not None:
                self._on_error(error_to_report)
