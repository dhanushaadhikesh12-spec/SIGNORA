"""Main application window with left sidebar navigation, live workspace, and inspector."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent, QIcon, QImage, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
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
from audio.meme_audio_player import MemeAudioPlayer
from audio.speech_engine import SpeechEngine, list_macos_voices
from camera.camera_manager import CameraManager, list_available_cameras
from camera.frame_processor import FrameProcessorThread, FrameUpdate
from detection.calibration import CalibrationProfile, CalibrationResult, reset_calibration_file
from detection.models import DetectionStatus, GestureType
from ui.camera_widget import CameraWidget
from ui.inspector_panel import InspectorPanel
from ui.pages import (
    AboutPage,
    AudioSettingsPage,
    GestureSettingsPage,
    HistoryPage,
    LiveWorkspacePage,
)
from ui.styles import LIGHT_STYLESHEET, PALETTE


class MainWindow(QMainWindow):
    """Primary desktop window for the SIX SEVEN utility."""

    _speech_status_signal = Signal(object)  # str | None
    _meme_audio_state_signal = Signal(bool, object)
    _meme_audio_error_signal = Signal(str)
    _huss_audio_state_signal = Signal(bool, object)
    _huss_audio_error_signal = Signal(str)

    _NAV_ITEMS: tuple[tuple[str, str], ...] = (
        ("dashboard", "Dashboard"),
        ("live", "Live Recognition"),
        ("gesture_settings", "Gesture Settings"),
        ("audio_settings", "Audio Settings"),
        ("history", "Recognition History"),
        ("about", "About"),
    )

    def __init__(self, config: AppConfig | None = None, parent=None) -> None:
        super().__init__(parent)
        self.config = config or AppConfig.load(DEFAULT_SETTINGS_PATH)

        cal_profile = CalibrationProfile.load(DEFAULT_CALIBRATION_PATH)
        if cal_profile is not None:
            self.config.motion = cal_profile.to_motion_config(self.config.motion)

        self.setWindowTitle("SIX SEVEN")
        self.resize(1220, 780)
        self.setMinimumSize(860, 620)

        icon_path = ASSETS_DIR / "icons" / "app_icon.svg"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._voices = list_macos_voices()
        self._cameras = list_available_cameras()
        self._current_nav_key = "dashboard"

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
            clip_label="SIX SEVEN audio",
            default_path=DEFAULT_SIX_SEVEN_AUDIO_PATH,
        )
        self.huss_audio_player = MemeAudioPlayer(
            config=self.config.huss_audio,
            on_playback_state=lambda playing, msg: self._huss_audio_state_signal.emit(playing, msg),
            on_error=lambda err: self._huss_audio_error_signal.emit(err),
            clip_label="HUSS HUSS HUSS audio",
            default_path=DEFAULT_HUSS_AUDIO_PATH,
        )

        self._missing_meme_alerted = False
        self._missing_huss_alerted = False
        self._camera_authorized = False
        self._processor: FrameProcessorThread | None = None

        self._build_ui(icon_path)
        self.setStyleSheet(LIGHT_STYLESHEET)
        self._refresh_audio_statuses()
        self.navigate_to("dashboard")

    def _build_ui(self, icon_path: Path) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # 1. Narrow White Left Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(212)
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(12, 16, 12, 16)
        sb_lay.setSpacing(6)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        logo_lbl = QLabel()
        logo_lbl.setFixedSize(30, 30)
        if icon_path.exists():
            pix = QPixmap(str(icon_path)).scaled(
                30, 30, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            logo_lbl.setPixmap(pix)
        brand_text = QVBoxLayout()
        brand_text.setSpacing(0)
        app_name = QLabel("SIX SEVEN")
        app_name.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {PALETTE['text_primary']};")
        app_sub = QLabel("Gesture Recognition")
        app_sub.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_secondary']};")
        brand_text.addWidget(app_name)
        brand_text.addWidget(app_sub)
        brand_row.addWidget(logo_lbl)
        brand_row.addLayout(brand_text)
        brand_row.addStretch()
        sb_lay.addLayout(brand_row)

        sep1 = QFrame()
        sep1.setObjectName("Separator")
        sb_lay.addSpacing(8)
        sb_lay.addWidget(sep1)
        sb_lay.addSpacing(6)

        self._nav_buttons: dict[str, QPushButton] = {}
        for key, label in self._NAV_ITEMS:
            btn = QPushButton(label)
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
        offline_lbl = QLabel("100% Local Offline Processing")
        offline_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_secondary']}; padding: 4px 4px 0 4px;")
        sb_lay.addWidget(offline_lbl)
        shell.addWidget(sidebar)

        # 2. Main Column (Top Bar + Stacked Page + Optional Right Inspector)
        main_col = QWidget()
        main_lay = QVBoxLayout(main_col)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # Top Bar
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(54)
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(20, 0, 20, 0)

        self.page_title_lbl = QLabel("Dashboard")
        self.page_title_lbl.setObjectName("PageTitle")

        self.system_status_pill = QLabel("System: Ready")
        self._set_system_status("Ready", PALETTE["text_secondary"], PALETTE["bg_secondary"])

        top_lay.addWidget(self.page_title_lbl)
        top_lay.addStretch()
        top_lay.addWidget(self.system_status_pill)
        main_lay.addWidget(top_bar)

        # Workspace body (center stack + right inspector)
        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)

        self.camera_widget = CameraWidget(
            cameras=self._cameras,
            selected_device=self.config.camera.device_index,
            show_landmarks=self.config.camera.show_landmarks,
        )
        self.camera_widget.start_camera_clicked.connect(self.start_camera)
        self.camera_widget.stop_camera_clicked.connect(self.stop_camera)
        self.camera_widget.camera_selected.connect(self._on_camera_selected)
        self.camera_widget.show_landmarks_toggled.connect(self._on_landmarks_toggled)

        self.live_page = LiveWorkspacePage(self.camera_widget, self.config.mode)
        self.live_page.mode_selected.connect(self._on_mode_selected)
        self.live_page.open_full_history_clicked.connect(lambda: self.navigate_to("history"))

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
        self.history_page.history_cleared.connect(self.live_page.clear_recent)

        self.about_page = AboutPage()

        self.stack = QStackedWidget()
        self.stack.addWidget(self.live_page)              # index 0 (Dashboard & Live Recognition)
        self.stack.addWidget(self.gesture_settings_page)  # index 1
        self.stack.addWidget(self.audio_settings_page)    # index 2
        self.stack.addWidget(self.history_page)           # index 3
        self.stack.addWidget(self.about_page)             # index 4

        self.inspector_panel = InspectorPanel()
        self.inspector_panel.set_gesture("", self._mode_display_name(self.config.mode), 0.0)

        body_row.addWidget(self.stack, stretch=1)
        body_row.addWidget(self.inspector_panel)
        main_lay.addLayout(body_row, stretch=1)
        shell.addWidget(main_col, stretch=1)

    def navigate_to(self, key: str) -> None:
        """Switch active sidebar page and update header & inspector visibility."""
        self._current_nav_key = key
        for k, btn in self._nav_buttons.items():
            btn.setChecked(k == key)

        titles = dict(self._NAV_ITEMS)
        self.page_title_lbl.setText(titles.get(key, "Dashboard"))

        if key == "dashboard":
            self.live_page.set_dashboard_mode(True)
            self.stack.setCurrentWidget(self.live_page)
        elif key == "live":
            self.live_page.set_dashboard_mode(False)
            self.stack.setCurrentWidget(self.live_page)
        elif key == "gesture_settings":
            self.gesture_settings_page.sync_from_config(self.config)
            self.stack.setCurrentWidget(self.gesture_settings_page)
        elif key == "audio_settings":
            self._refresh_audio_statuses()
            self.stack.setCurrentWidget(self.audio_settings_page)
        elif key == "history":
            self.stack.setCurrentWidget(self.history_page)
        elif key == "about":
            self.stack.setCurrentWidget(self.about_page)

        self._update_inspector_visibility()

    def _update_inspector_visibility(self) -> None:
        show_on_page = self._current_nav_key in ("dashboard", "live")
        wide_enough = self.width() >= 1060
        self.inspector_panel.setVisible(show_on_page and wide_enough)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_inspector_visibility()

    def start_camera(self) -> None:
        """Authorize camera on main thread if needed and start background processing."""
        if self._processor is not None and self._processor.isRunning():
            return

        self._set_system_status("Connecting...", PALETTE["primary_blue"], PALETTE["light_blue"])
        if not self._camera_authorized:
            if not CameraManager.ensure_macos_permission(self.config.camera.device_index):
                self._set_system_status("Camera Unavailable", PALETTE["error"], PALETTE["error_bg"])
                self.camera_widget.show_unavailable(
                    "Camera access is disabled or unavailable.\n"
                    "Enable Camera permission in System Settings > Privacy & Security > Camera."
                )
                self.inspector_panel.set_camera_status("Permission Needed", is_error=True)
                return
            self._camera_authorized = True

        self.camera_widget.set_camera_running(True, "Connecting...")
        self.inspector_panel.set_camera_status("Connecting...")

        self._processor = FrameProcessorThread(self.config, self)
        self._processor.frame_ready.connect(self._on_frame_ready)
        self._processor.update_ready.connect(self._on_update_ready)
        self._processor.camera_status_changed.connect(self._on_camera_status)
        self._processor.calibration_progress.connect(self._on_calibration_progress)
        self._processor.calibration_finished.connect(self._on_calibration_finished)
        self._processor.error_occurred.connect(self._on_processor_error)
        self._processor.start()

    def stop_camera(self) -> None:
        """Stop webcam capture and reset preview cleanly."""
        if self._processor is not None:
            self._processor.stop()
            self._processor.deleteLater()
            self._processor = None

        self.camera_widget.show_ready()
        self.inspector_panel.set_camera_status("Disconnected")
        self._set_system_status("Ready", PALETTE["text_secondary"], PALETTE["bg_secondary"])

    def _on_camera_selected(self, device_index: int) -> None:
        self.config.camera.device_index = int(device_index)
        self._camera_authorized = False
        if self._processor is not None:
            self.stop_camera()
            self.start_camera()

    def _on_landmarks_toggled(self, checked: bool) -> None:
        self.config.camera.show_landmarks = checked
        if self._processor is not None:
            self._processor.update_config(self.config)

    def _on_frame_ready(self, image: QImage) -> None:
        self.camera_widget.update_frame(image)

    def _on_update_ready(self, update: FrameUpdate) -> None:
        decision = update.decision
        perf = update.perf
        now_str = datetime.now().strftime("%H:%M:%S")
        mode_text = self._mode_display_name(self.config.mode)

        self.inspector_panel.set_camera_status("Connected", fps=perf.fps, is_ok=True)
        self.live_page.update_decision(
            decision,
            self.config.mode,
            time_str=now_str if decision.should_speak else None,
        )

        active_label = decision.label or (
            decision.huss_analysis.reason
            if self.config.mode == RecognitionMode.HUSS and decision.huss_analysis
            else decision.status.value
        )
        self.inspector_panel.set_gesture(active_label, mode_text, decision.confidence)

        if decision.status == DetectionStatus.DETECTED:
            self._set_system_status(f"Detected: {decision.label}", PALETTE["success"], PALETTE["success_bg"])
        elif decision.status == DetectionStatus.TRACKING:
            self._set_system_status("Tracking", PALETTE["primary_blue"], PALETTE["light_blue"])
        elif decision.status == DetectionStatus.CALIBRATING:
            self._set_system_status("Calibrating", PALETTE["primary_blue"], PALETTE["light_blue"])
        elif decision.status == DetectionStatus.LOW_CONFIDENCE:
            self._set_system_status("Low Confidence", PALETTE["error"], PALETTE["error_bg"])
        else:
            self._set_system_status(decision.status.value, PALETTE["text_secondary"], PALETTE["bg_secondary"])

        if decision.should_speak and decision.speech_text:
            audio_status = self._dispatch_gesture_audio(decision.gesture_type, decision.speech_text)
            conf_str = f"{int(round(decision.confidence * 100))}%"
            self.live_page.add_recent_row(decision.label, now_str, conf_str, audio_status)
            self.history_page.add_event(decision.label, now_str, conf_str, audio_status)

    def _dispatch_gesture_audio(self, gesture_type: GestureType, text: str) -> str:
        """Route triggered gestures to TTS (1-5) or dedicated local audio clips (6-7 / HUSS)."""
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

        # Ordinary finger counting (ONE to FIVE)
        if not self.config.speech.enabled:
            return "Muted"
        if self.meme_audio_player.is_playing or self.huss_audio_player.is_playing:
            return "Deferred (Clip Playing)"
        queued = self.speech_engine.speak(text)
        return "Spoken (TTS)" if queued else "Skipped (Cooldown)"

    def _on_camera_status(self, connected: bool, status_text: str) -> None:
        is_err = "error" in status_text.lower() or "disconnect" in status_text.lower()
        if connected:
            self.camera_widget.set_camera_running(True, status_text)
            self.inspector_panel.set_camera_status(status_text, is_ok=True)
            self._set_system_status("Tracking", PALETTE["primary_blue"], PALETTE["light_blue"])
        elif is_err:
            self.camera_widget.show_unavailable(status_text)
            self.inspector_panel.set_camera_status(status_text, is_error=True)
            self._set_system_status("Camera Error", PALETTE["error"], PALETTE["error_bg"])
        else:
            self.camera_widget.show_ready()
            self.inspector_panel.set_camera_status("Disconnected")
            self._set_system_status("Ready", PALETTE["text_secondary"], PALETTE["bg_secondary"])

    def _on_processor_error(self, message: str) -> None:
        self.stop_camera()
        self.camera_widget.show_unavailable(message)
        self.inspector_panel.set_camera_status("Unavailable", is_error=True)
        self._set_system_status("Camera Error", PALETTE["error"], PALETTE["error_bg"])

    def _on_mode_selected(self, mode: RecognitionMode) -> None:
        self.config.mode = mode
        self.live_page.set_active_mode(mode)
        self.inspector_panel.set_gesture("", self._mode_display_name(mode), 0.0)
        if self._processor is not None:
            self._processor.update_config(self.config)
            self._processor.request_reset()

    def _on_gesture_settings_applied(self, updated_cfg: AppConfig) -> None:
        updated_cfg.mode = self.config.mode
        updated_cfg.speech = self.config.speech
        updated_cfg.meme_audio = self.config.meme_audio
        updated_cfg.huss_audio = self.config.huss_audio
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
                "Start Camera First",
                "Start the camera on the Dashboard before calibrating the SIX SEVEN gesture.",
            )
            return

        reply = QMessageBox.information(
            self,
            "Calibrate SIX SEVEN",
            "Click OK, then switch to the webcam view and bounce your hand up and down "
            "in your natural SIX SEVEN rhythm for 3.5 seconds.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Ok and self._processor is not None:
            self.navigate_to("live")
            self._processor.request_calibration(duration_seconds=3.5)

    def _on_calibration_progress(self, progress: float, hint: str) -> None:
        self.camera_widget.set_calibration_state(True, progress, hint)

    def _on_calibration_finished(
        self,
        result: CalibrationResult,
        profile: CalibrationProfile | None,
    ) -> None:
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
        QMessageBox.information(self, "Calibration Reset", "SIX SEVEN motion thresholds restored to defaults.")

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
        dest = self._import_audio_file("Select SIX SEVEN Audio File", DEFAULT_SIX_SEVEN_AUDIO_PATH)
        if dest is None:
            return
        self.config.meme_audio.file_path = str(dest)
        self.meme_audio_player.update_config(self.config.meme_audio)
        self._missing_meme_alerted = False
        self._refresh_audio_statuses()
        self.config.save(DEFAULT_SETTINGS_PATH)

    def _on_choose_huss_audio(self) -> None:
        dest = self._import_audio_file("Select HUSS HUSS HUSS Audio File", DEFAULT_HUSS_AUDIO_PATH)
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
            m_ok,
            f"Available — {m_path}" if m_ok else f"Missing — expected at {m_path}",
        )
        self.audio_settings_page.set_huss_file_status(
            h_ok,
            f"Available — {h_path}" if h_ok else f"Missing — expected at {h_path}",
        )
        self.inspector_panel.set_clip_readiness(m_ok, h_ok)

    def _on_speech_status_ui(self, text: str | None) -> None:
        self.audio_settings_page.set_speech_status(text)
        if text:
            self.inspector_panel.set_audio_status(f"Speaking: {text}", is_active=True)
        elif not self.meme_audio_player.is_playing and not self.huss_audio_player.is_playing:
            self.inspector_panel.set_audio_status("Idle")

    def _on_meme_audio_state_ui(self, is_playing: bool, message: str | None) -> None:
        if is_playing and message:
            self.inspector_panel.set_audio_status(message, is_active=True)
        else:
            self.inspector_panel.set_audio_status("Idle")
            self._refresh_audio_statuses()

    def _on_huss_audio_state_ui(self, is_playing: bool, message: str | None) -> None:
        if is_playing and message:
            self.inspector_panel.set_audio_status(message, is_active=True)
        else:
            self.inspector_panel.set_audio_status("Idle")
            self._refresh_audio_statuses()

    def _on_meme_audio_error_ui(self, error_msg: str) -> None:
        self.inspector_panel.set_audio_status("SIX SEVEN audio missing", is_error=True)
        self._refresh_audio_statuses()
        if not self._missing_meme_alerted:
            self._missing_meme_alerted = True
            QMessageBox.warning(self, "SIX SEVEN Audio Error", error_msg)

    def _on_huss_audio_error_ui(self, error_msg: str) -> None:
        self.inspector_panel.set_audio_status("HUSS audio missing", is_error=True)
        self._refresh_audio_statuses()
        if not self._missing_huss_alerted:
            self._missing_huss_alerted = True
            QMessageBox.warning(self, "HUSS HUSS HUSS Audio Error", error_msg)

    def _set_system_status(self, text: str, fg: str, bg: str) -> None:
        self.system_status_pill.setText(f"System: {text}")
        self.system_status_pill.setStyleSheet(
            f"padding: 4px 10px; border-radius: 5px; font-size: 12px; font-weight: 600; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {PALETTE['border']};"
        )

    @staticmethod
    def _mode_display_name(mode: RecognitionMode) -> str:
        return {
            RecognitionMode.FINGER_COUNT: "ONE to FIVE",
            RecognitionMode.SIX_SEVEN: "SIX SEVEN",
            RecognitionMode.HUSS: "HUSS HUSS HUSS",
            RecognitionMode.BOTH: "ONE to FIVE + SIX SEVEN",
            RecognitionMode.IDLE: "Paused",
        }.get(mode, "Active")

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Cleanly release camera, MediaPipe, audio/speech workers, and save settings on exit."""
        self.config.save(DEFAULT_SETTINGS_PATH)
        self.stop_camera()
        self.speech_engine.shutdown()
        self.meme_audio_player.shutdown()
        self.huss_audio_player.shutdown()
        super().closeEvent(event)
