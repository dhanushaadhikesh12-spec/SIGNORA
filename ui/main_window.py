"""Main desktop window and navigation controller for Signora."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.config import (
    ASSETS_DIR,
    AUDIO_ASSETS_DIR,
    AppConfig,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_HUSS_AUDIO_PATH,
    DEFAULT_SETTINGS_PATH,
    DEFAULT_SIX_SEVEN_AUDIO_PATH,
    MotionConfig,
    RecognitionMode,
)
from asl.model_manager import ASLModelManager
from asl.models import ASLModelStatus, ConfidenceTier
from asl.text_builder import ASLTextBuilder
from audio.meme_audio_player import MemeAudioPlayer
from audio.speech_engine import SpeechEngine, list_macos_voices
from camera.camera_manager import CameraManager, list_available_cameras
from camera.frame_processor import FrameProcessorThread, FrameUpdate
from detection.calibration import CalibrationProfile, CalibrationResult, reset_calibration_file
from detection.models import DetectionStatus, GestureType
from ui.asl_reader_view import ASLReaderView
from ui.camera_widget import CameraWidget
from ui.home_view import HomeView
from ui.model_personalization_page import ModelPersonalizationPage
from ui.my_words_view import MyWordsView
from ui.pages import (
    AudioSettingsPage,
    GestureSettingsPage,
    HistoryPage,
    LiveWorkspacePage,
)
from ui.practice_view import PracticeView
from ui.settings_view import SettingsView
from ui.styles import LIGHT_STYLESHEET, PALETTE


class MainWindow(QMainWindow):
    """Primary desktop window for Signora — Sign. Understand. Communicate."""

    _speech_status_signal = Signal(object)  # str | None
    _meme_audio_state_signal = Signal(bool, object)
    _meme_audio_error_signal = Signal(str)
    _huss_audio_state_signal = Signal(bool, object)
    _huss_audio_error_signal = Signal(str)

    _NAV_ITEMS: tuple[tuple[str, str], ...] = (
        ("home", "Home"),
        ("sign_reader", "Sign Reader"),
        ("practice", "Practice"),
        ("my_words", "My Words"),
        ("settings", "Settings"),
    )

    def __init__(self, config: AppConfig | None = None, parent=None) -> None:
        super().__init__(parent)
        self.config = config or AppConfig.load(DEFAULT_SETTINGS_PATH)

        cal_profile = CalibrationProfile.load(DEFAULT_CALIBRATION_PATH)
        if cal_profile is not None:
            self.config.motion = cal_profile.to_motion_config(self.config.motion)

        self.setWindowTitle("Signora — Sign. Understand. Communicate.")
        self.resize(1160, 740)
        self.setMinimumSize(820, 580)

        icon_path = ASSETS_DIR / "icons" / "app_icon.svg"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._voices = list_macos_voices()
        self._cameras = list_available_cameras()
        self._current_nav_key = "home"
        self._camera_authorized = False
        self._processor: FrameProcessorThread | None = None
        self._pending_capture_target: tuple[str, str] | None = None
        self._missing_meme_alerted = False
        self._missing_huss_alerted = False

        self._speech_status_signal.connect(self._on_speech_status_ui)
        self._meme_audio_state_signal.connect(self._on_meme_audio_state_ui)
        self._meme_audio_error_signal.connect(self._on_meme_audio_error_ui)
        self._huss_audio_state_signal.connect(self._on_huss_audio_state_ui)
        self._huss_audio_error_signal.connect(self._on_huss_audio_error_ui)

        self.speech_engine = SpeechEngine(
            config=self.config.speech,
            on_speech_state=lambda txt: self._speech_status_signal.emit(txt),
        )
        self.meme_audio_player = MemeAudioPlayer(
            config=self.config.meme_audio,
            on_playback_state=lambda playing, msg: self._meme_audio_state_signal.emit(playing, msg),
            on_error=lambda err: self._meme_audio_error_signal.emit(err),
            clip_label="Extra motion clip 1",
            default_path=DEFAULT_SIX_SEVEN_AUDIO_PATH,
        )
        self.huss_audio_player = MemeAudioPlayer(
            config=self.config.huss_audio,
            on_playback_state=lambda playing, msg: self._huss_audio_state_signal.emit(playing, msg),
            on_error=lambda err: self._huss_audio_error_signal.emit(err),
            clip_label="Extra motion clip 2",
            default_path=DEFAULT_HUSS_AUDIO_PATH,
        )

        self.shared_text_builder = ASLTextBuilder(autocomplete_enabled=self.config.asl.autocomplete_enabled)

        self.setStyleSheet(LIGHT_STYLESHEET)
        self._build_ui(icon_path)
        self._refresh_audio_statuses()
        self._refresh_asl_model_status_idle()
        self.navigate_to("home")

        if self.config.auto_start_camera:
            QTimer.singleShot(150, self.start_camera)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self, icon_path: Path) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # 1. Clean Narrow White Sidebar (5 beginner items)
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setMinimumWidth(196)
        sidebar.setMaximumWidth(216)
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(14, 18, 14, 16)
        sb_lay.setSpacing(6)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        logo_lbl = QLabel()
        logo_lbl.setFixedSize(34, 34)
        if icon_path.exists():
            logo_lbl.setPixmap(
                QPixmap(str(icon_path)).scaled(
                    34,
                    34,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        brand_text = QVBoxLayout()
        brand_text.setSpacing(0)
        app_name = QLabel("Signora")
        app_name.setStyleSheet(f"font-size: 17px; font-weight: 700; color: {PALETTE['text_primary']};")
        app_sub = QLabel("Sign. Understand. Communicate.")
        app_sub.setStyleSheet(f"font-size: 10px; color: {PALETTE['text_secondary']};")
        brand_text.addWidget(app_name)
        brand_text.addWidget(app_sub)
        brand_row.addWidget(logo_lbl)
        brand_row.addLayout(brand_text)
        brand_row.addStretch()
        sb_lay.addLayout(brand_row)

        sep1 = QFrame()
        sep1.setObjectName("Separator")
        sb_lay.addSpacing(10)
        sb_lay.addWidget(sep1)
        sb_lay.addSpacing(8)

        self._nav_buttons: dict[str, QPushButton] = {}
        nav_icons = {
            "home": "⌂  Home",
            "sign_reader": "✋  Sign Reader",
            "practice": "★  Practice",
            "my_words": "✎  My Words",
            "settings": "⚙  Settings",
        }
        for key, label in self._NAV_ITEMS:
            btn = QPushButton(nav_icons.get(key, label))
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=key: self.navigate_to(k))
            self._nav_buttons[key] = btn
            sb_lay.addWidget(btn)

        sb_lay.addStretch()

        sep2 = QFrame()
        sep2.setObjectName("Separator")
        sb_lay.addWidget(sep2)
        offline_lbl = QLabel("Works privately on your Mac")
        offline_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_secondary']}; padding: 6px 4px 0 4px;")
        sb_lay.addWidget(offline_lbl)
        shell.addWidget(sidebar)

        # 2. Main Area (Top Bar + Stacked Pages)
        main_col = QWidget()
        main_lay = QVBoxLayout(main_col)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(54)
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(24, 0, 24, 0)

        self.page_title_lbl = QLabel("Home")
        self.page_title_lbl.setObjectName("PageTitle")

        self.system_status_pill = QLabel("Camera not connected")
        self._set_system_status("Camera not connected", PALETTE["text_secondary"], PALETTE["bg_secondary"])

        top_lay.addWidget(self.page_title_lbl)
        top_lay.addStretch()
        top_lay.addWidget(self.system_status_pill)
        main_lay.addWidget(top_bar)

        # Shared camera preview widget
        self.camera_widget = CameraWidget(
            cameras=self._cameras,
            selected_device=self.config.camera.device_index,
            show_landmarks=self.config.camera.show_landmarks,
        )
        self.camera_widget.start_camera_clicked.connect(self.start_camera)
        self.camera_widget.stop_camera_clicked.connect(self.stop_camera)
        self.camera_widget.restart_camera_clicked.connect(self.restart_camera)
        self.camera_widget.camera_selected.connect(self._on_camera_selected)
        self.camera_widget.show_landmarks_toggled.connect(self._on_landmarks_toggled)

        # Primary 5 Signora pages
        self.home_view = HomeView()
        self.home_view.start_signing_clicked.connect(self._on_home_start_signing)
        self.home_view.open_practice_clicked.connect(lambda: self.navigate_to("practice"))
        self.home_view.open_words_clicked.connect(lambda: self.navigate_to("my_words"))

        self.asl_view = ASLReaderView(self.config.asl, text_builder=self.shared_text_builder)
        self.asl_view.speak_text_clicked.connect(self._on_asl_speak_text)
        self.asl_view.stop_speech_clicked.connect(self._on_stop_speech_clicked)
        self.asl_view.word_confirmed.connect(self._on_asl_word_confirmed)
        self.asl_view.open_voice_settings_clicked.connect(self._open_voice_settings)
        self.asl_view.buffer_updated.connect(self._sync_word_views)

        self.practice_view = PracticeView()
        self.practice_view.learn_my_hand_clicked.connect(self._on_practice_learn_my_hand)

        self.my_words_view = MyWordsView(self.shared_text_builder, saved_words=self.config.saved_words)
        self.my_words_view.speak_text_clicked.connect(self._on_asl_speak_text)
        self.my_words_view.stop_speech_clicked.connect(self._on_stop_speech_clicked)
        self.my_words_view.saved_words_changed.connect(self._on_saved_words_changed)
        self.my_words_view.buffer_updated.connect(self._sync_word_views)

        # Preserved Advanced Tools & Legacy Modes (kept cleanly out of beginner sidebar)
        self.model_personalization_page = ModelPersonalizationPage(self.config)
        self.model_personalization_page.capture_calibration_clicked.connect(self._on_capture_calibration_samples)
        self.model_personalization_page.capture_collection_clicked.connect(self._on_capture_collection_sample)
        self.model_personalization_page.personalization_changed.connect(self._on_personalization_changed)
        self.model_personalization_page.reload_model_clicked.connect(self._on_reload_asl_model)
        self.model_personalization_page.select_model_clicked.connect(self._on_browse_asl_model)

        self.gesture_settings_page = GestureSettingsPage(self.config)
        self.gesture_settings_page.settings_applied.connect(self._on_gesture_settings_applied)
        self.gesture_settings_page.calibrate_clicked.connect(self._on_calibrate_clicked)
        self.gesture_settings_page.reset_calibration_clicked.connect(self._on_reset_calibration)

        self.audio_settings_page = AudioSettingsPage(self.config, self._voices)
        self.audio_settings_page.speech_changed.connect(self._on_speech_config_changed)
        self.audio_settings_page.meme_audio_changed.connect(self._on_meme_audio_config_changed)
        self.audio_settings_page.huss_audio_changed.connect(self._on_huss_audio_config_changed)
        self.audio_settings_page.test_speech_clicked.connect(self._on_test_speech)
        self.audio_settings_page.test_meme_clicked.connect(self._on_test_meme_audio)
        self.audio_settings_page.select_meme_file_clicked.connect(self._on_choose_meme_audio)
        self.audio_settings_page.test_huss_clicked.connect(self._on_test_huss_audio)
        self.audio_settings_page.select_huss_file_clicked.connect(self._on_choose_huss_audio)

        self.history_page = HistoryPage(max_items=self.config.max_history_items)

        self.live_page = LiveWorkspacePage(self.camera_widget, self.config.mode)
        self.live_page.set_dashboard_mode(False)
        self.live_page.mode_selected.connect(self._on_extra_mode_selected)
        self.history_page.history_cleared.connect(self.live_page.clear_recent)

        self.settings_view = SettingsView(
            config=self.config,
            cameras=self._cameras,
            voices=self._voices,
            advanced_widgets={
                "model_personalization": self.model_personalization_page,
                "gesture_settings": self.gesture_settings_page,
                "audio_settings": self.audio_settings_page,
                "history": self.history_page,
                "extra_modes": self.live_page,
            },
        )
        self.settings_view.config_changed.connect(self._on_simple_settings_changed)
        self.settings_view.restart_camera_clicked.connect(self.restart_camera)
        self.settings_view.camera_selected.connect(self._on_camera_selected)
        self.settings_view.test_voice_clicked.connect(self._on_test_asl_voice)
        self.settings_view.stop_voice_clicked.connect(self._on_stop_speech_clicked)
        self.settings_view.reset_personalization_clicked.connect(self._on_reset_personalization_from_settings)
        self.settings_view.reset_preferences_clicked.connect(self._on_reset_all_preferences)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.home_view)      # 0: Home
        self.stack.addWidget(self.asl_view)       # 1: Sign Reader
        self.stack.addWidget(self.practice_view)  # 2: Practice
        self.stack.addWidget(self.my_words_view)  # 3: My Words
        self.stack.addWidget(self.settings_view)  # 4: Settings

        main_lay.addWidget(self.stack, stretch=1)
        shell.addWidget(main_col, stretch=1)

    # ------------------------------------------------------------------
    # Navigation & Mode Selection
    # ------------------------------------------------------------------
    def navigate_to(self, key: str) -> None:
        """Switch active primary Signora page cleanly."""
        self._current_nav_key = key
        for k, btn in self._nav_buttons.items():
            btn.setChecked(k == key)

        titles = dict(self._NAV_ITEMS)
        self.page_title_lbl.setText(titles.get(key, "Home"))

        if key == "home":
            self.stack.setCurrentWidget(self.home_view)
        elif key == "sign_reader":
            self.asl_view.attach_camera_widget(self.camera_widget)
            self._apply_mode(RecognitionMode.ASL)
            self.asl_view.sync_from_builder()
            self.stack.setCurrentWidget(self.asl_view)
        elif key == "practice":
            self.practice_view.attach_camera_widget(self.camera_widget)
            self._apply_mode(RecognitionMode.ASL)
            self.stack.setCurrentWidget(self.practice_view)
        elif key == "my_words":
            self.my_words_view.sync_from_builder()
            self.stack.setCurrentWidget(self.my_words_view)
        elif key == "settings":
            self.settings_view.sync_from_config(self.config)
            self.gesture_settings_page.sync_from_config(self.config)
            self.model_personalization_page.refresh_all()
            self.stack.setCurrentWidget(self.settings_view)

    def _on_home_start_signing(self) -> None:
        self.navigate_to("sign_reader")
        if self._processor is None or not self._processor.isRunning():
            self.start_camera()

    def _open_voice_settings(self) -> None:
        self.navigate_to("settings")
        self.settings_view.tabs.setCurrentIndex(2)  # Voice tab

    def _sync_word_views(self) -> None:
        self.asl_view.sync_from_builder()
        self.my_words_view.sync_from_builder()

    # ------------------------------------------------------------------
    # Camera Lifecycle
    # ------------------------------------------------------------------
    def start_camera(self) -> None:
        """Authorize camera on main thread if needed and start background processing."""
        if self._processor is not None and self._processor.isRunning():
            return

        self._set_system_status("Connecting camera...", PALETTE["primary_blue"], PALETTE["light_blue"])
        if not self._camera_authorized:
            if not CameraManager.ensure_macos_permission(self.config.camera.device_index):
                msg = (
                    "Signora cannot access the camera yet.\n"
                    "Enable Camera permission in System Settings → Privacy & Security → Camera."
                )
                self._set_system_status("Camera not connected", PALETTE["error"], PALETTE["error_bg"])
                self.home_view.set_status(False, "Camera permission needed")
                self.camera_widget.show_unavailable(msg)
                self.settings_view.set_camera_permission_status("Permission needed in macOS Settings", is_error=True)
                return
            self._camera_authorized = True

        self.camera_widget.set_camera_running(True, "Connecting...")
        self.settings_view.set_camera_permission_status("Camera permission granted")

        self._processor = FrameProcessorThread(self.config, self)
        self._processor.frame_ready.connect(self._on_frame_ready)
        self._processor.update_ready.connect(self._on_update_ready)
        self._processor.camera_status_changed.connect(self._on_camera_status)
        self._processor.calibration_progress.connect(self._on_calibration_progress)
        self._processor.calibration_finished.connect(self._on_calibration_finished)
        self._processor.asl_model_reloaded.connect(self._on_asl_model_reloaded)
        self._processor.asl_personalization_reloaded.connect(self._on_personalization_reloaded_ui)
        self._processor.asl_samples_captured.connect(self._on_asl_samples_captured_ui)
        self._processor.error_occurred.connect(self._on_processor_error)
        self._processor.start()

    def stop_camera(self) -> None:
        """Stop webcam capture and reset preview cleanly."""
        if self._processor is not None:
            self._processor.stop()
            self._processor.deleteLater()
            self._processor = None

        self.camera_widget.show_ready()
        self.home_view.set_status(False, "Camera not connected")
        self._set_system_status("Camera not connected", PALETTE["text_secondary"], PALETTE["bg_secondary"])

    def restart_camera(self) -> None:
        """Restart the active webcam pipeline cleanly."""
        self.stop_camera()
        self.start_camera()

    def _on_camera_selected(self, device_index: int) -> None:
        self.config.camera.device_index = int(device_index)
        self._camera_authorized = False
        self.camera_widget.set_cameras(self._cameras, self.config.camera.device_index)
        self.settings_view.sync_from_config(self.config)
        self.config.save(DEFAULT_SETTINGS_PATH)
        if self._processor is not None:
            self.restart_camera()

    def _on_landmarks_toggled(self, checked: bool) -> None:
        self.config.camera.show_landmarks = checked
        self.settings_view.sync_from_config(self.config)
        if self._processor is not None:
            self._processor.update_config(self.config)

    def _on_frame_ready(self, image: QImage) -> None:
        self.camera_widget.update_frame(image)

    # ------------------------------------------------------------------
    # Real-Time Frame Updates
    # ------------------------------------------------------------------
    def _on_update_ready(self, update: FrameUpdate) -> None:
        decision = update.decision
        now_str = datetime.now().strftime("%H:%M:%S")
        self.home_view.set_status(True, "Camera ready")

        if self.config.mode == RecognitionMode.ASL and decision.asl_result is not None:
            asl_res = decision.asl_result
            if self._current_nav_key == "practice":
                self.practice_view.update_live_recognition(asl_res)
            else:
                self.asl_view.update_asl_result(asl_res, now_str)
                if asl_res.inserted_letter:
                    self.history_page.add_event(
                        f"Letter {asl_res.inserted_letter}",
                        now_str,
                        f"{int(round(asl_res.confidence * 100))}%",
                        "Added to word",
                    )

            self.model_personalization_page.update_live_comparison(asl_res)

            if asl_res.model_status != ASLModelStatus.MODEL_LOADED:
                self._set_system_status("Setup needed", PALETTE["error"], PALETTE["error_bg"])
            elif asl_res.confidence_tier == ConfidenceTier.HIGH_CONFIDENCE and asl_res.current_letter:
                self._set_system_status(
                    f"Recognizing {asl_res.current_letter}",
                    PALETTE["success"],
                    PALETTE["success_bg"],
                )
            else:
                self._set_system_status("Ready to sign", PALETTE["primary_blue"], PALETTE["light_blue"])
            return

        # Optional Extra Gesture Modes (when triggered inside Settings -> Advanced)
        self.live_page.update_decision(
            decision,
            self.config.mode,
            time_str=now_str if decision.should_speak else None,
        )
        if decision.status == DetectionStatus.DETECTED and decision.label:
            self._set_system_status(f"Recognized: {decision.label}", PALETTE["success"], PALETTE["success_bg"])
        elif decision.status == DetectionStatus.TRACKING:
            self._set_system_status("Ready to sign", PALETTE["primary_blue"], PALETTE["light_blue"])
        elif decision.status == DetectionStatus.CALIBRATING:
            self._set_system_status("Calibrating...", PALETTE["primary_blue"], PALETTE["light_blue"])
        else:
            self._set_system_status("Camera ready", PALETTE["text_secondary"], PALETTE["bg_secondary"])

        if decision.should_speak and decision.speech_text:
            audio_status = self._dispatch_gesture_audio(decision.gesture_type, decision.speech_text)
            conf_str = f"{int(round(decision.confidence * 100))}%"
            self.live_page.add_recent_row(decision.label, now_str, conf_str, audio_status)
            self.history_page.add_event(decision.label, now_str, conf_str, audio_status)

    def _dispatch_gesture_audio(self, gesture_type: GestureType, text: str) -> str:
        """Route triggered extra gesture events to TTS or dedicated local clips."""
        if gesture_type == GestureType.SIX_SEVEN:
            self.speech_engine.stop_current()
            self.speech_engine.clear_queue()
            self.huss_audio_player.stop()
            if not self.config.meme_audio.enabled:
                return "Muted"
            ok, path, _ = self.meme_audio_player.check_audio_file()
            if not ok:
                self.meme_audio_player.play()
                return "File Missing"
            started = self.meme_audio_player.play()
            return f"Played ({path.name})" if started else "Skipped (Cooldown / Active)"

        if gesture_type == GestureType.HUSS:
            self.speech_engine.stop_current()
            self.speech_engine.clear_queue()
            self.meme_audio_player.stop()
            if not self.config.huss_audio.enabled:
                return "Muted"
            ok, path, _ = self.huss_audio_player.check_audio_file()
            if not ok:
                self.huss_audio_player.play()
                return "File Missing"
            started = self.huss_audio_player.play()
            return f"Played ({path.name})" if started else "Skipped (Cooldown / Active)"

        if not self.config.speech.enabled:
            return "Muted"
        if self.meme_audio_player.is_playing or self.huss_audio_player.is_playing:
            return "Skipped (Clip Active)"
        self.speech_engine.speak(text)
        return "Spoken (Voice)"

    def _on_camera_status(self, connected: bool, status_text: str) -> None:
        if connected:
            self.camera_widget.set_camera_running(True, "Camera ready")
            self.home_view.set_status(True, "Camera ready")
            self._set_system_status("Ready to sign", PALETTE["success"], PALETTE["success_bg"])
            self.settings_view.set_camera_permission_status("Camera ready")
        elif "error" in status_text.lower():
            self.camera_widget.set_camera_running(False, "Camera unavailable")
            self.home_view.set_status(False, "Camera problem")
            self._set_system_status("Camera problem", PALETTE["error"], PALETTE["error_bg"])
            self.settings_view.set_camera_permission_status("Camera error", is_error=True)
        else:
            self.camera_widget.show_ready()
            self.home_view.set_status(False, "Camera not connected")
            self._set_system_status("Camera not connected", PALETTE["text_secondary"], PALETTE["bg_secondary"])

    def _on_processor_error(self, message: str) -> None:
        self.stop_camera()
        self.camera_widget.show_unavailable(message)
        self.settings_view.set_camera_permission_status(message, is_error=True)
        self._set_system_status("Camera problem", PALETTE["error"], PALETTE["error_bg"])

    # ------------------------------------------------------------------
    # Settings, Personalization & Word Builder Actions
    # ------------------------------------------------------------------
    def _apply_mode(self, mode: RecognitionMode) -> None:
        self.config.mode = mode
        self.live_page.set_active_mode(mode)
        if self._processor is not None:
            self._processor.update_config(self.config)
            self._processor.request_reset()

    def _on_extra_mode_selected(self, mode: RecognitionMode) -> None:
        if mode == RecognitionMode.ASL:
            self.navigate_to("sign_reader")
            return
        self.live_page.attach_camera_widget(self.camera_widget)
        self._apply_mode(mode)

    def _on_simple_settings_changed(self) -> None:
        self.camera_widget.landmarks_chk.blockSignals(True)
        self.camera_widget.landmarks_chk.setChecked(self.config.camera.show_landmarks)
        self.camera_widget.landmarks_chk.blockSignals(False)
        self.shared_text_builder.autocomplete_enabled = self.config.asl.autocomplete_enabled
        self.asl_view.sync_from_builder()
        self.speech_engine.update_config(self.config.speech)
        if self._processor is not None:
            self._processor.update_config(self.config)
        self.config.save(DEFAULT_SETTINGS_PATH)

    def _on_saved_words_changed(self, words: list[str]) -> None:
        self.config.saved_words = list(words)
        self.config.save(DEFAULT_SETTINGS_PATH)

    def _on_reset_personalization_from_settings(self) -> None:
        ans = QMessageBox.question(
            self,
            "Reset Personalized Learning",
            "Clear the signs Signora has learned for your hand? The main recognition model will stay safe.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.model_personalization_page.personalizer.reset()
            self.model_personalization_page.refresh_all()
            self._on_personalization_changed()
            QMessageBox.information(self, "Reset Complete", "Personalized hand learning has been reset.")

    def _on_reset_all_preferences(self) -> None:
        saved = list(self.config.saved_words)
        self.config = AppConfig(saved_words=saved)
        self.config.save(DEFAULT_SETTINGS_PATH)
        self.settings_view.sync_from_config(self.config)
        self.gesture_settings_page.sync_from_config(self.config)
        self.camera_widget.landmarks_chk.setChecked(self.config.camera.show_landmarks)
        self.speech_engine.update_config(self.config.speech)
        if self._processor is not None:
            self._processor.update_config(self.config)
        QMessageBox.information(self, "Preferences Reset", "Signora preferences have been restored to defaults.")

    def _on_gesture_settings_applied(self, updated_cfg: AppConfig) -> None:
        updated_cfg.mode = self.config.mode
        updated_cfg.asl = self.config.asl
        updated_cfg.speech = self.config.speech
        updated_cfg.meme_audio = self.config.meme_audio
        updated_cfg.huss_audio = self.config.huss_audio
        updated_cfg.saved_words = self.config.saved_words
        self.config = updated_cfg
        self.camera_widget.landmarks_chk.setChecked(self.config.camera.show_landmarks)
        if self._processor is not None:
            self._processor.update_config(self.config)
        self.config.save(DEFAULT_SETTINGS_PATH)
        QMessageBox.information(self, "Settings Saved", "Gesture settings have been updated.")

    def _on_calibrate_clicked(self) -> None:
        if self._processor is None or not self._processor.isRunning():
            QMessageBox.information(
                self,
                "Turn Camera On First",
                "Turn on the camera before calibrating this optional gesture.",
            )
            return
        reply = QMessageBox.information(
            self,
            "Calibrate Optional Motion Gesture",
            "Click OK and perform the vertical motion in front of the camera for 3.5 seconds.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Ok and self._processor is not None:
            self.live_page.attach_camera_widget(self.camera_widget)
            self._processor.request_calibration(duration_seconds=3.5)

    def _on_calibration_progress(self, progress: float, hint: str) -> None:
        self.camera_widget.set_calibration_state(True, progress, hint)

    def _on_calibration_finished(self, result: CalibrationResult, profile: CalibrationProfile | None) -> None:
        self.camera_widget.set_calibration_state(False)
        if result.success and profile is not None and result.config is not None:
            self.config.motion = result.config
            profile.save(DEFAULT_CALIBRATION_PATH)
            self.gesture_settings_page.sync_from_config(self.config)
            if self._processor is not None:
                self._processor.update_config(self.config)
            QMessageBox.information(self, "Calibration Complete", result.message)
        else:
            QMessageBox.warning(self, "Calibration Failed", result.message)

    def _on_reset_calibration(self) -> None:
        reset_calibration_file(DEFAULT_CALIBRATION_PATH)
        two_hand = self.config.motion.two_hand_bonus_enabled
        self.config.motion = MotionConfig(two_hand_bonus_enabled=two_hand, calibrated=False)
        self.gesture_settings_page.sync_from_config(self.config)
        if self._processor is not None:
            self._processor.update_config(self.config)
            self._processor.request_reset()
        QMessageBox.information(self, "Calibration Reset", "Motion thresholds restored to defaults.")

    # ------------------------------------------------------------------
    # Audio & Speech
    # ------------------------------------------------------------------
    def _on_speech_config_changed(self) -> None:
        self.speech_engine.update_config(self.config.speech)
        if self._processor is not None:
            self._processor.update_config(self.config)

    def _on_meme_audio_config_changed(self) -> None:
        self.meme_audio_player.update_config(self.config.meme_audio)
        self._refresh_audio_statuses()

    def _on_huss_audio_config_changed(self) -> None:
        self.huss_audio_player.update_config(self.config.huss_audio)
        self._refresh_audio_statuses()

    def _on_test_speech(self) -> None:
        self.speech_engine.speak("ONE, TWO, THREE", force=True)

    def _on_test_asl_voice(self) -> None:
        self.speech_engine.speak(
            "Hello! Signora voice output is ready.",
            force=True,
            voice_override=self.config.asl.speech_voice,
            rate_override=self.config.asl.speech_rate_wpm,
            volume_override=self.config.asl.speech_volume,
        )

    def _on_test_meme_audio(self) -> None:
        self._missing_meme_alerted = False
        self.meme_audio_player.play(force=True)

    def _on_test_huss_audio(self) -> None:
        self._missing_huss_alerted = False
        self.huss_audio_player.play(force=True)

    def _import_audio_file(self, title: str, default_dest: Path) -> Path | None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            title,
            str(AUDIO_ASSETS_DIR),
            "Audio Files (*.mp3 *.wav *.m4a *.aiff)",
        )
        if not file_path:
            return None
        src = Path(file_path)
        AUDIO_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        dest = default_dest if src.suffix.lower() == ".mp3" else (AUDIO_ASSETS_DIR / src.name)
        try:
            if src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
        except OSError as exc:
            QMessageBox.warning(self, "Audio Import Error", f"Could not copy audio file:\n{exc}")
            return None
        return dest

    def _on_choose_meme_audio(self) -> None:
        dest = self._import_audio_file("Select Audio File", DEFAULT_SIX_SEVEN_AUDIO_PATH)
        if dest is None:
            return
        self.config.meme_audio.file_path = str(dest)
        self.meme_audio_player.update_config(self.config.meme_audio)
        self._missing_meme_alerted = False
        self._refresh_audio_statuses()
        self.config.save(DEFAULT_SETTINGS_PATH)

    def _on_choose_huss_audio(self) -> None:
        dest = self._import_audio_file("Select Second Audio File", DEFAULT_HUSS_AUDIO_PATH)
        if dest is None:
            return
        self.config.huss_audio.file_path = str(dest)
        self.huss_audio_player.update_config(self.config.huss_audio)
        self._missing_huss_alerted = False
        self._refresh_audio_statuses()
        self.config.save(DEFAULT_SETTINGS_PATH)

    def _refresh_audio_statuses(self) -> None:
        m_ok, m_path, _ = self.meme_audio_player.check_audio_file()
        h_ok, h_path, _ = self.huss_audio_player.check_audio_file()
        self.audio_settings_page.set_meme_file_status(
            m_ok, f"Available — {m_path}" if m_ok else f"Missing — expected at {m_path}"
        )
        self.audio_settings_page.set_huss_file_status(
            h_ok, f"Available — {h_path}" if h_ok else f"Missing — expected at {h_path}"
        )

    def _on_speech_status_ui(self, text: str | None) -> None:
        self.audio_settings_page.set_speech_status(text)

    def _on_meme_audio_state_ui(self, _playing: bool, _msg: str | None) -> None:
        pass

    def _on_huss_audio_state_ui(self, _playing: bool, _msg: str | None) -> None:
        pass

    def _on_meme_audio_error_ui(self, error_msg: str) -> None:
        self._refresh_audio_statuses()
        if not self._missing_meme_alerted:
            self._missing_meme_alerted = True
            QMessageBox.warning(self, "Audio Clip Error", error_msg)

    def _on_huss_audio_error_ui(self, error_msg: str) -> None:
        self._refresh_audio_statuses()
        if not self._missing_huss_alerted:
            self._missing_huss_alerted = True
            QMessageBox.warning(self, "Audio Clip Error", error_msg)

    def _on_asl_speak_text(self, text: str) -> None:
        if not self.config.asl.speech_enabled:
            QMessageBox.information(
                self,
                "Voice Turned Off",
                "Turn on spoken voice output in Settings → Voice to hear your words read aloud.",
            )
            return
        self.speech_engine.speak(
            text,
            force=True,
            voice_override=self.config.asl.speech_voice,
            rate_override=self.config.asl.speech_rate_wpm,
            volume_override=self.config.asl.speech_volume,
        )

    def _on_stop_speech_clicked(self) -> None:
        self.speech_engine.clear_queue()
        self.speech_engine.stop_current()

    def _on_asl_word_confirmed(self, word: str) -> None:
        now_str = datetime.now().strftime("%H:%M:%S")
        self.history_page.add_event(f"Word: {word}", now_str, "Confirmed", "My Words")
        if word not in self.config.saved_words and len(word) >= 2:
            self.config.saved_words.insert(0, word)
            self.my_words_view.set_saved_words(self.config.saved_words)
            self.config.save(DEFAULT_SETTINGS_PATH)
        if self.config.asl.speech_enabled and self.config.asl.auto_speak_confirmed:
            self._on_asl_speak_text(word)

    # ------------------------------------------------------------------
    # ASL Model & Personalization Wiring
    # ------------------------------------------------------------------
    def _refresh_asl_model_status_idle(self) -> None:
        status, msg, _ = ASLModelManager(self.config.asl.model_path).load()
        self.asl_view.set_model_status(status, msg)
        self.model_personalization_page.set_model_status(status, msg)

    def _on_asl_model_reloaded(self, status: ASLModelStatus, message: str) -> None:
        self.asl_view.set_model_status(status, message)
        self.model_personalization_page.set_model_status(status, message)

    def _on_reload_asl_model(self) -> None:
        if self._processor is not None and self._processor.isRunning():
            self._processor.update_config(self.config)
            self._processor.request_asl_model_reload()
        else:
            self._refresh_asl_model_status_idle()

    def _on_browse_asl_model(self) -> None:
        start_dir = str(Path(self.config.asl.model_path).parent) if self.config.asl.model_path else "models"
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Trained ASL Model",
            start_dir,
            "Model Files (*.joblib *.npz *.pkl *.keras *.h5)",
        )
        if path:
            self.config.asl.model_path = path
            self.config.save(DEFAULT_SETTINGS_PATH)
            self._on_reload_asl_model()

    def _on_practice_learn_my_hand(self, letter: str) -> None:
        if letter in ("J", "Z"):
            QMessageBox.information(
                self,
                "Motion Sign",
                f"{letter} uses hand movement in the air rather than a single still hand shape.",
            )
            return
        self._on_capture_calibration_samples(letter)

    def _on_capture_calibration_samples(self, letter: str) -> None:
        if self._processor is None or not self._processor.isRunning():
            QMessageBox.information(
                self,
                "Turn Camera On First",
                "Turn on your camera first, hold the sign steady in view, and then try again.",
            )
            return
        if self.config.mode != RecognitionMode.ASL:
            self._apply_mode(RecognitionMode.ASL)
        self._pending_capture_target = ("personalization", letter)
        self.model_personalization_page.pers_feedback_lbl.setText(
            f"Learning your '{letter}' sign (~1.1s). Hold your hand steady..."
        )
        self._processor.request_asl_sample_capture(count=5, purpose="personalization")

    def _on_capture_collection_sample(self, label: str) -> None:
        if self._processor is None or not self._processor.isRunning():
            QMessageBox.information(
                self,
                "Turn Camera On First",
                "Turn on your camera first and hold the sign steady in view.",
            )
            return
        if self.config.mode != RecognitionMode.ASL:
            self._apply_mode(RecognitionMode.ASL)
        self._pending_capture_target = ("collection", label)
        self.model_personalization_page.exp_status_lbl.setText(f"Recording 3 samples for '{label}'...")
        self._processor.request_asl_sample_capture(count=3, purpose="collection")

    def _on_asl_samples_captured_ui(self, payload: dict) -> None:
        samples = payload.get("samples", [])
        target = self._pending_capture_target
        self._pending_capture_target = None
        if not target:
            return
        purpose, label = target
        if purpose == "personalization":
            self.model_personalization_page.apply_captured_calibration_samples(label, samples)
            if self._current_nav_key == "practice":
                QMessageBox.information(
                    self,
                    "Sign Learning",
                    self.model_personalization_page.pers_feedback_lbl.text(),
                )
        elif purpose == "collection":
            self.model_personalization_page.apply_captured_collection_sample(label, samples)

    def _on_personalization_changed(self) -> None:
        if self._processor is not None and self._processor.isRunning():
            self._processor.request_personalization_reload()

    def _on_personalization_reloaded_ui(self, letters: list) -> None:
        self.model_personalization_page.pers_count_pill.setText(f"{len(letters)} Signs Practiced")

    # ------------------------------------------------------------------
    # Helpers & Shutdown
    # ------------------------------------------------------------------
    def _set_system_status(self, text: str, fg: str, bg: str) -> None:
        self.system_status_pill.setText(text)
        self.system_status_pill.setStyleSheet(
            f"padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {PALETTE['border']};"
        )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Cleanly release camera, MediaPipe, audio/speech workers, and save settings on exit."""
        self.config.save(DEFAULT_SETTINGS_PATH)
        self.stop_camera()
        self.speech_engine.shutdown()
        self.meme_audio_player.shutdown()
        self.huss_audio_player.shutdown()
        super().closeEvent(event)
