"""Smoke tests for configuration persistence and PySide6 UI components."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.config import AppConfig, RecognitionMode
from detection.models import DetectionStatus, GestureDecision, GestureType
from ui.main_window import MainWindow
from ui.settings_dialog import SettingsDialog


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_app_config_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig(mode=RecognitionMode.SIX_SEVEN)
    cfg.speech.cooldown_seconds = 2.75
    cfg.motion.min_normalized_amplitude = 0.55
    cfg.meme_audio.volume = 0.65
    cfg.meme_audio.cooldown_seconds = 3.25

    path = tmp_path / "settings.json"
    cfg.save(path)

    loaded = AppConfig.load(path)
    assert loaded.mode == RecognitionMode.SIX_SEVEN
    assert loaded.speech.cooldown_seconds == 2.75
    assert loaded.motion.min_normalized_amplitude == 0.55
    assert loaded.meme_audio.volume == 0.65
    assert loaded.meme_audio.cooldown_seconds == 3.25


def test_main_window_lifecycle_and_panels() -> None:
    _get_qapp()
    win = MainWindow(config=AppConfig())

    try:
        # Mode selection updates panel
        win._on_mode_selected(RecognitionMode.FINGER_COUNT)
        assert win.config.mode == RecognitionMode.FINGER_COUNT
        assert "FINGER COUNT" in win.result_panel.mode_badge.text()

        # Simulate gesture decision update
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
        win.result_panel.update_decision(decision, win.config.mode)
        assert "THREE" in win.result_panel.headline_label.text()
        assert win.result_panel.conf_value_lbl.text() == "92%"

        # Activity history add & clear
        win.history_panel.add_event("3", "THREE")
        win.history_panel.add_event("6-7", "SIX SEVEN!", is_six_seven=True)
        assert win.history_panel.list_widget.count() == 2
        win.history_panel.clear()
        assert win.history_panel.list_widget.count() == 0

        # Settings dialog builds cleanly
        dlg = SettingsDialog(win.config, ["Samantha", "Daniel"], win)
        updated = dlg.result_config()
        assert updated.detection.finger_stabilization_frames == win.config.detection.finger_stabilization_frames
        assert updated.meme_audio.cooldown_seconds == win.config.meme_audio.cooldown_seconds
        dlg.close()
    finally:
        win.close()
