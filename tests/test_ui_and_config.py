"""Smoke tests for configuration persistence and redesigned PySide6 UI pages."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.config import AppConfig, RecognitionMode
from detection.models import DetectionStatus, GestureDecision, GestureType
from ui.main_window import MainWindow


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_app_config_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig(mode=RecognitionMode.SIX_SEVEN)
    cfg.camera.show_landmarks = False
    cfg.speech.cooldown_seconds = 2.75
    cfg.motion.min_normalized_amplitude = 0.55
    cfg.meme_audio.volume = 0.65
    cfg.meme_audio.cooldown_seconds = 3.25

    path = tmp_path / "settings.json"
    cfg.save(path)

    loaded = AppConfig.load(path)
    assert loaded.mode == RecognitionMode.SIX_SEVEN
    assert loaded.camera.show_landmarks is False
    assert loaded.speech.cooldown_seconds == 2.75
    assert loaded.motion.min_normalized_amplitude == 0.55
    assert loaded.meme_audio.volume == 0.65
    assert loaded.meme_audio.cooldown_seconds == 3.25


def test_main_window_navigation_modes_history_and_responsive_inspector() -> None:
    _get_qapp()
    win = MainWindow(config=AppConfig())

    try:
        win.show()

        # Verify all 6 sidebar pages navigate cleanly
        for key, title in (
            ("dashboard", "Dashboard"),
            ("live", "Live Recognition"),
            ("gesture_settings", "Gesture Settings"),
            ("audio_settings", "Audio Settings"),
            ("history", "Recognition History"),
            ("about", "About"),
        ):
            win.navigate_to(key)
            assert win.page_title_lbl.text() == title
            assert win._nav_buttons[key].isChecked() is True

        # Return to Dashboard and test responsive inspector visibility
        win.navigate_to("dashboard")
        win.resize(1220, 780)
        win._update_inspector_visibility()
        assert win.inspector_panel.isVisible() is True

        win.resize(920, 680)
        win._update_inspector_visibility()
        assert win.inspector_panel.isVisible() is False

        # Test all three primary gesture modes
        win._on_mode_selected(RecognitionMode.FINGER_COUNT)
        assert win.config.mode == RecognitionMode.FINGER_COUNT
        win._on_mode_selected(RecognitionMode.SIX_SEVEN)
        assert win.config.mode == RecognitionMode.SIX_SEVEN
        win._on_mode_selected(RecognitionMode.HUSS)
        assert win.config.mode == RecognitionMode.HUSS

        # Simulate recognition result & history entry
        decision = GestureDecision(
            gesture_type=GestureType.FINGER_COUNT,
            label="THREE",
            speech_text="THREE",
            should_speak=False,
            finger_count=3,
            finger_states={"thumb": False, "index": True, "middle": True, "ring": True, "pinky": False},
            confidence=0.92,
            status=DetectionStatus.DETECTED,
            hands_detected=1,
            timestamp=1.0,
        )
        win.live_page.update_decision(decision, RecognitionMode.FINGER_COUNT, time_str="00:45:00")
        assert win.live_page.result_headline.text() == "THREE"
        assert "92%" in win.live_page.result_conf_lbl.text()

        win.live_page.add_recent_row("THREE", "00:45:00", "92%", "Spoken (TTS)")
        win.history_page.add_event("THREE", "00:45:00", "92%", "Spoken (TTS)")
        assert win.history_page.table.rowCount() == 1
        assert win.history_page.table.columnCount() == 4
        win.history_page.clear_entries()
        win.live_page.clear_recent()
        assert win.history_page.table.rowCount() == 0
    finally:
        win.close()
