"""Automated UI and configuration tests for Signora."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.config import AppConfig, RecognitionMode
from asl.models import ASLModelStatus, ASLRecognitionResult, ConfidenceTier
from detection.models import DetectionStatus, GestureDecision, GestureType
from ui.main_window import MainWindow


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_app_config_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig(
        mode=RecognitionMode.ASL,
        auto_start_camera=True,
        theme="Light",
        saved_words=["HELLO", "THANK YOU"],
    )
    cfg.camera.show_landmarks = False
    cfg.speech.cooldown_seconds = 2.75
    cfg.motion.min_normalized_amplitude = 0.55
    cfg.meme_audio.volume = 0.65
    cfg.meme_audio.cooldown_seconds = 3.25
    cfg.asl.confidence_threshold = 0.80
    cfg.asl.low_confidence_threshold = 0.50
    cfg.asl.letter_insertion_delay_seconds = 1.1
    cfg.asl.personalization_enabled = True
    cfg.asl.auto_speak_confirmed = True

    path = tmp_path / "settings.json"
    cfg.save(path)

    loaded = AppConfig.load(path)
    assert loaded.mode == RecognitionMode.ASL
    assert loaded.auto_start_camera is True
    assert loaded.saved_words == ["HELLO", "THANK YOU"]
    assert loaded.camera.show_landmarks is False
    assert loaded.speech.cooldown_seconds == 2.75
    assert loaded.motion.min_normalized_amplitude == 0.55
    assert loaded.meme_audio.volume == 0.65
    assert loaded.asl.confidence_threshold == 0.80
    assert loaded.asl.low_confidence_threshold == 0.50
    assert loaded.asl.letter_insertion_delay_seconds == 1.1
    assert loaded.asl.personalization_enabled is True
    assert loaded.asl.auto_speak_confirmed is True


def test_signora_navigation_word_builder_practice_and_settings() -> None:
    _get_qapp()
    win = MainWindow(config=AppConfig())

    try:
        win.show()
        assert "Signora" in win.windowTitle()

        # Verify minimal 5-item Signora sidebar navigation
        for key, title in (
            ("home", "Home"),
            ("sign_reader", "Sign Reader"),
            ("practice", "Practice"),
            ("my_words", "My Words"),
            ("settings", "Settings"),
        ):
            win.navigate_to(key)
            assert win.page_title_lbl.text() == title
            assert win._nav_buttons[key].isChecked() is True

        # Verify Home cards & status
        win.navigate_to("home")
        assert "Camera not connected" in win.home_view.status_pill.text()
        assert win.home_view.start_btn.text() == "Start Signing"

        # Verify Sign Reader hosts CameraWidget & updates simple sign feedback
        win.navigate_to("sign_reader")
        assert win.config.mode == RecognitionMode.ASL
        assert win.camera_widget.parent() is win.asl_view.camera_slot
        assert "Sign recognition" in win.asl_view.ready_pill.text()

        sample_res = ASLRecognitionResult(
            model_status=ASLModelStatus.MODEL_LOADED,
            model_message="Ready",
            raw_letter="C",
            current_letter="C",
            confidence=0.92,
            confidence_tier=ConfidenceTier.HIGH_CONFIDENCE,
            status_label="STABILIZING",
            current_word="",
            sentence_text="",
        )
        win.asl_view.update_asl_result(sample_res, "12:00:00")
        assert win.asl_view.letter_box.text() == "C"
        assert win.asl_view.feedback_pill.text() == "Looks good!"

        # Word Builder actions & My Words synchronization
        win.asl_view._on_add_current_letter()
        win.asl_view.text_builder.append_letter("A")
        win.asl_view.text_builder.append_letter("T")
        win.asl_view.sync_from_builder()
        win._sync_word_views()
        assert win.asl_view.text_edit.toPlainText() == "CAT"
        assert win.my_words_view.text_edit.toPlainText() == "CAT"

        confirmed_words: list[str] = []
        win.asl_view.word_confirmed.connect(confirmed_words.append)
        win.asl_view.confirm_word_btn.click()
        assert confirmed_words == ["CAT"]
        assert "CAT" in win.config.saved_words

        win.asl_view.stop_speech_btn.click()
        win.asl_view._on_clear_text()
        win._sync_word_views()
        assert win.my_words_view.text_edit.toPlainText() == ""

        # Verify Practice page navigation & progress tracking
        win.navigate_to("practice")
        assert win.camera_widget.parent() is win.practice_view.camera_slot
        assert win.practice_view.current_letter == "A"
        win.practice_view.update_live_recognition(
            ASLRecognitionResult(
                model_status=ASLModelStatus.MODEL_LOADED,
                model_message="Ready",
                raw_letter="A",
                current_letter="A",
                confidence=0.94,
                confidence_tier=ConfidenceTier.HIGH_CONFIDENCE,
                status_label="STABILIZING",
                current_word="",
                sentence_text="",
            )
        )
        assert "A" in win.practice_view.practiced_letters
        assert "1 of 26" in win.practice_view.progress_lbl.text()

        # Verify Settings tabs & preserved Extra Gesture Modes inside Advanced Tools
        win.navigate_to("settings")
        assert win.settings_view.tabs.count() == 5
        win.settings_view.tabs.setCurrentIndex(4)  # Advanced Tools
        assert "Coming soon" in win.settings_view.dyn_scope_lbl.text()

        # Preserved legacy detectors still selectable cleanly in Advanced Tools
        win._on_extra_mode_selected(RecognitionMode.FINGER_COUNT)
        assert win.config.mode == RecognitionMode.FINGER_COUNT
        win._on_extra_mode_selected(RecognitionMode.SIX_SEVEN)
        assert win.config.mode == RecognitionMode.SIX_SEVEN
        win._on_extra_mode_selected(RecognitionMode.HUSS)
        assert win.config.mode == RecognitionMode.HUSS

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
    finally:
        win.close()
