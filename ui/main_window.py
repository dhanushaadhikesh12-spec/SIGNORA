"""Main application window combining Header, Live Camera Feed, and Dashboard Panels."""

from __future__ import annotations

from pathlib import Path
import shutil

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.config import (
    ASSETS_DIR,
    AUDIO_ASSETS_DIR,
    AppConfig,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_SETTINGS_PATH,
    DEFAULT_SIX_SEVEN_AUDIO_PATH,
    MotionConfig,
    RecognitionMode,
)
from audio.meme_audio_player import MemeAudioPlayer
from audio.speech_engine import SpeechEngine, list_macos_voices
from camera.camera_manager import CameraManager
from camera.frame_processor import FrameProcessorThread, FrameUpdate
from detection.calibration import CalibrationProfile, CalibrationResult, reset_calibration_file
from detection.models import DetectionStatus, GestureType
from ui.camera_widget import CameraWidget
from ui.dashboard import (
    ActivityHistoryPanel,
    ControlPanel,
    RecognitionResultPanel,
    VoiceOutputPanel,
)
from ui.settings_dialog import SettingsDialog
from ui.styles import DARK_STYLESHEET, PALETTE


class MainWindow(QMainWindow):
    """Primary desktop dashboard window for SIX SEVEN."""

    _speech_status_signal = Signal(object)  # str | None (marshaled safely from speech worker)
    _meme_audio_state_signal = Signal(bool, object)  # (is_playing, status_msg)
    _meme_audio_error_signal = Signal(str)

    def __init__(self, config: AppConfig | None = None, parent=None) -> None:
        super().__init__(parent)
        self.config = config or AppConfig.load(DEFAULT_SETTINGS_PATH)

        # Load personalized 6-7 calibration if saved locally
        cal_profile = CalibrationProfile.load(DEFAULT_CALIBRATION_PATH)
        if cal_profile is not None:
            self.config.motion = cal_profile.to_motion_config(self.config.motion)

        self.setWindowTitle("SIX SEVEN — AI Gesture & Voice Recognition")
        self.resize(1240, 780)
        self.setMinimumSize(1020, 660)

        icon_path = ASSETS_DIR / "icons" / "app_icon.svg"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._voices = list_macos_voices()
        self._speech_status_signal.connect(self._on_speech_status_ui)
        self._meme_audio_state_signal.connect(self._on_meme_audio_state_ui)
        self._meme_audio_error_signal.connect(self._on_meme_audio_error_ui)

        self.speech_engine = SpeechEngine(
            config=self.config.speech,
            on_speech_state=lambda txt: self._speech_status_signal.emit(txt),
        )
        self.meme_audio_player = MemeAudioPlayer(
            config=self.config.meme_audio,
            on_playback_state=lambda playing, msg: self._meme_audio_state_signal.emit(playing, msg),
            on_error=lambda err: self._meme_audio_error_signal.emit(err),
        )
        self._missing_audio_alerted = False
        self._processor: FrameProcessorThread | None = None
        self._last_banner_ts = -1.0

        self._build_ui(icon_path)
        self._refresh_meme_audio_status()
        self.setStyleSheet(DARK_STYLESHEET)

    def _build_ui(self, icon_path: Path) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 16)
        root.setSpacing(14)

        # A. Header Bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 12, 16, 12)
        header_layout.setSpacing(14)

        logo_lbl = QLabel()
        logo_lbl.setFixedSize(42, 42)
        if icon_path.exists():
            pix = QPixmap(str(icon_path)).scaled(
                42, 42, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            logo_lbl.setPixmap(pix)
        logo_lbl.setStyleSheet("background: transparent;")

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_lbl = QLabel("SIX SEVEN")
        title_lbl.setObjectName("AppTitle")
        sub_lbl = QLabel("AI-Powered Hand Gesture Recognition")
        sub_lbl.setObjectName("AppSubtitle")
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)

        self.cam_pill = QLabel("Camera: Disconnected")
        self.cam_pill.setObjectName("StatusPill")
        self.app_pill = QLabel("Status: Idle")
        self.app_pill.setObjectName("StatusPill")
        self.perf_pill = QLabel("FPS: —")
        self.perf_pill.setObjectName("StatusPill")

        header_layout.addWidget(logo_lbl)
        header_layout.addLayout(title_col)
        header_layout.addStretch()
        header_layout.addWidget(self.perf_pill)
        header_layout.addWidget(self.cam_pill)
        header_layout.addWidget(self.app_pill)
        root.addWidget(header)

        # Main 2-column content area
        content = QHBoxLayout()
        content.setSpacing(14)

        # B. Live Camera Panel (left, expanding)
        self.camera_widget = CameraWidget()
        self.camera_widget.start_camera_clicked.connect(self.start_camera)
        content.addWidget(self.camera_widget, stretch=3)

        # Right dashboard column inside a clean scroll area for smaller MacBook displays
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setMinimumWidth(380)
        right_scroll.setMaximumWidth(450)

        right_container = QWidget()
        right_container.setStyleSheet("background: transparent;")
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 4, 0)
        right_layout.setSpacing(12)

        self.result_panel = RecognitionResultPanel()
        self.result_panel.set_mode(self.config.mode)

        self.control_panel = ControlPanel(
            initial_mode=self.config.mode,
            calibrated=self.config.motion.calibrated,
        )
        self.control_panel.start_camera_clicked.connect(self.start_camera)
        self.control_panel.stop_camera_clicked.connect(self.stop_camera)
        self.control_panel.mode_selected.connect(self._on_mode_selected)
        self.control_panel.calibrate_clicked.connect(self._on_calibrate_clicked)
        self.control_panel.reset_calibration_clicked.connect(self._on_reset_calibration)
        self.control_panel.settings_clicked.connect(self._on_open_settings)

        self.voice_panel = VoiceOutputPanel(self.config, self._voices)
        self.voice_panel.speech_config_changed.connect(self._on_speech_config_changed)
        self.voice_panel.meme_audio_config_changed.connect(self._on_meme_audio_config_changed)
        self.voice_panel.test_speech_clicked.connect(self._on_test_speech)
        self.voice_panel.test_meme_audio_clicked.connect(self._on_test_meme_audio)
        self.voice_panel.choose_meme_audio_clicked.connect(self._on_choose_meme_audio)

        self.history_panel = ActivityHistoryPanel(max_items=self.config.max_history_items)

        right_layout.addWidget(self.result_panel)
        right_layout.addWidget(self.control_panel)
        right_layout.addWidget(self.voice_panel)
        right_layout.addWidget(self.history_panel)
        right_layout.addStretch()

        right_scroll.setWidget(right_container)
        content.addWidget(right_scroll, stretch=2)
        root.addLayout(content, stretch=1)

    def start_camera(self) -> None:
        """Start the background camera & MediaPipe processing thread."""
        if self._processor is not None and self._processor.isRunning():
            return

        self._set_cam_pill("Authorizing...", PALETTE["amber"])
        if not getattr(self, "_camera_authorized", False):
            if not CameraManager.ensure_macos_permission(self.config.camera.device_index):
                self._set_cam_pill("Permission Needed", PALETTE["rose"])
                QMessageBox.warning(
                    self,
                    "Camera Permission Required",
                    "Unable to access the webcam.\n\n"
                    "On macOS, open System Settings > Privacy & Security > Camera "
                    "and enable access for Python / Terminal / Antigravity, then try again.",
                )
                return
            self._camera_authorized = True

        self._set_cam_pill("Connecting...", PALETTE["amber"])
        self.camera_widget.show_live_feed()
        self.control_panel.set_camera_running(True)

        self._processor = FrameProcessorThread(self.config, self)
        self._processor.frame_ready.connect(self._on_frame_ready)
        self._processor.update_ready.connect(self._on_update_ready)
        self._processor.camera_status_changed.connect(self._on_camera_status)
        self._processor.calibration_progress.connect(self._on_calibration_progress)
        self._processor.calibration_finished.connect(self._on_calibration_finished)
        self._processor.error_occurred.connect(self._on_processor_error)
        self._processor.start()

    def stop_camera(self) -> None:
        """Stop webcam capture and return to welcome view cleanly."""
        if self._processor is not None:
            self._processor.stop()
            self._processor.deleteLater()
            self._processor = None

        self.control_panel.set_camera_running(False)
        self.camera_widget.show_welcome()
        self._set_cam_pill("Disconnected", PALETTE["text_secondary"])
        self._set_app_pill("Idle", PALETTE["text_secondary"])
        self.perf_pill.setText("FPS: —")

    def _on_frame_ready(self, image: QImage) -> None:
        hand_present = getattr(self, "_last_hands_detected", 0) > 0
        self.camera_widget.update_frame(image, hand_present)

    def _on_update_ready(self, update: FrameUpdate) -> None:
        decision = update.decision
        perf = update.perf
        self._last_hands_detected = decision.hands_detected

        self.perf_pill.setText(f"{perf.fps:0.1f} FPS • {perf.frame_time_ms:0.0f} ms")
        self.result_panel.update_decision(decision, self.config.mode)

        status_color = PALETTE["text_secondary"]
        if decision.status == DetectionStatus.DETECTED:
            status_color = (
                PALETTE["neon_purple"]
                if decision.gesture_type == GestureType.SIX_SEVEN
                else PALETTE["emerald"]
            )
        elif decision.status == DetectionStatus.TRACKING:
            status_color = PALETTE["electric_blue"]
        elif decision.status == DetectionStatus.CALIBRATING:
            status_color = PALETTE["amber"]
        elif decision.status == DetectionStatus.LOW_CONFIDENCE:
            status_color = PALETTE["rose"]
        self._set_app_pill(decision.status.value, status_color)

        if decision.should_speak and decision.speech_text:
            is_67 = decision.gesture_type == GestureType.SIX_SEVEN
            self.camera_widget.notify_gesture(decision.gesture_type, decision.label)
            if is_67:
                # Never use TTS for 6-7: stop any active finger TTS and play local audio clip
                self.speech_engine.stop_current()
                self.speech_engine.clear_queue()
                self.meme_audio_player.play()
            else:
                if not self.meme_audio_player.is_playing:
                    self.speech_engine.speak(decision.speech_text)

            code = "6-7" if is_67 else str(decision.finger_count or "?")
            self.history_panel.add_event(code, decision.label, is_six_seven=is_67)

    def _on_camera_status(self, connected: bool, status_text: str) -> None:
        color = PALETTE["emerald"] if connected else PALETTE["text_secondary"]
        if "error" in status_text.lower() or "disconnect" in status_text.lower():
            color = PALETTE["rose"]
        self._set_cam_pill(status_text, color)
        self.control_panel.set_camera_running(connected)
        if not connected and status_text == "Stopped":
            self.camera_widget.show_welcome()

    def _on_processor_error(self, message: str) -> None:
        self.stop_camera()
        QMessageBox.warning(self, "Camera / Detector Error", message)

    def _on_mode_selected(self, mode: RecognitionMode) -> None:
        self.config.mode = mode
        self.result_panel.set_mode(mode)
        if self._processor is not None:
            self._processor.update_config(self.config)
            self._processor.request_reset()

    def _on_calibrate_clicked(self) -> None:
        if self._processor is None or not self._processor.isRunning():
            QMessageBox.information(
                self,
                "Start Camera First",
                "Please start the camera before calibrating the 6-7 gesture.",
            )
            return

        reply = QMessageBox.information(
            self,
            "Calibrate 6-7 Gesture",
            "When you click OK, keep your hand in view and perform your natural up-and-down "
            "6-7 hand bounce for 3.5 seconds.\n\nNo video is recorded — only numeric motion thresholds are saved locally.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Ok and self._processor is not None:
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
            self.control_panel.set_calibrated(True)
            if self._processor is not None:
                self._processor.update_config(self.config)
            QMessageBox.information(self, "Calibration Complete", result.message)
        else:
            QMessageBox.warning(
                self,
                "Calibration Failed",
                f"{result.message}\n\nYou can try calibrating again anytime.",
            )

    def _on_reset_calibration(self) -> None:
        reset_calibration_file(DEFAULT_CALIBRATION_PATH)
        two_hand = self.config.motion.two_hand_bonus_enabled
        self.config.motion = MotionConfig(two_hand_bonus_enabled=two_hand, calibrated=False)
        self.control_panel.set_calibrated(False)
        if self._processor is not None:
            self._processor.update_config(self.config)
            self._processor.request_reset()
        QMessageBox.information(
            self,
            "Calibration Reset",
            "6-7 motion thresholds have been reset to default values.",
        )

    def _on_open_settings(self) -> None:
        dlg = SettingsDialog(self.config, self._voices, self)
        if dlg.exec() == SettingsDialog.DialogCode.Accepted:
            self.config = dlg.result_config()
            self.speech_engine.update_config(self.config.speech)
            self.meme_audio_player.update_config(self.config.meme_audio)
            self.voice_panel.sync_from_config(self.config)
            self._refresh_meme_audio_status()
            if self._processor is not None:
                self._processor.update_config(self.config)
            self.config.save(DEFAULT_SETTINGS_PATH)

    def _on_speech_config_changed(self) -> None:
        self.speech_engine.update_config(self.config.speech)
        if self._processor is not None:
            self._processor.update_config(self.config)

    def _on_meme_audio_config_changed(self) -> None:
        self.meme_audio_player.update_config(self.config.meme_audio)
        self._refresh_meme_audio_status()

    def _on_test_speech(self) -> None:
        self.speech_engine.speak("ONE, TWO, THREE", force=True)

    def _on_test_meme_audio(self) -> None:
        self._missing_audio_alerted = False
        self.meme_audio_player.play(force=True)

    def _on_choose_meme_audio(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select 6-7 Audio Clip",
            str(AUDIO_ASSETS_DIR),
            "Audio Files (*.mp3 *.wav *.m4a *.aiff)",
        )
        if not file_path:
            return
        src = Path(file_path)
        AUDIO_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        dest = (
            DEFAULT_SIX_SEVEN_AUDIO_PATH
            if src.suffix.lower() == ".mp3"
            else (AUDIO_ASSETS_DIR / src.name)
        )
        try:
            if src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
        except OSError as exc:
            QMessageBox.warning(self, "Audio Import Error", f"Could not copy audio file:\n{exc}")
            return

        self.config.meme_audio.file_path = str(dest)
        self.meme_audio_player.update_config(self.config.meme_audio)
        self._missing_audio_alerted = False
        self._refresh_meme_audio_status()
        self.config.save(DEFAULT_SETTINGS_PATH)

    def _refresh_meme_audio_status(self) -> None:
        ok, audio_path, _err = self.meme_audio_player.check_audio_file()
        if ok:
            self.voice_panel.set_meme_audio_status(True, f"Ready: {audio_path.name}")
        else:
            self.voice_panel.set_meme_audio_status(
                False,
                f"Missing audio file: {audio_path.name} (add to assets/audio/)",
            )

    def _on_meme_audio_state_ui(self, is_playing: bool, message: str | None) -> None:
        if is_playing and message:
            self.voice_panel.set_meme_audio_status(True, message, is_playing=True)
        else:
            self._refresh_meme_audio_status()

    def _on_meme_audio_error_ui(self, error_msg: str) -> None:
        self.voice_panel.set_meme_audio_status(False, f"Audio Error: {Path(self.config.meme_audio.file_path).name} missing/invalid")
        if not self._missing_audio_alerted:
            self._missing_audio_alerted = True
            QMessageBox.warning(self, "6-7 Audio File Error", error_msg)

    def _on_speech_status_ui(self, text: str | None) -> None:
        self.voice_panel.set_speaking_status(text)

    def _set_cam_pill(self, text: str, color: str) -> None:
        self.cam_pill.setText(f"Camera: {text}")
        self.cam_pill.setStyleSheet(
            f"padding: 5px 12px; border-radius: 12px; font-size: 12px; font-weight: 700; "
            f"background-color: {PALETTE['bg_elevated']}; border: 1px solid {color}; color: {color};"
        )

    def _set_app_pill(self, text: str, color: str) -> None:
        self.app_pill.setText(f"Status: {text}")
        self.app_pill.setStyleSheet(
            f"padding: 5px 12px; border-radius: 12px; font-size: 12px; font-weight: 700; "
            f"background-color: {PALETTE['bg_elevated']}; border: 1px solid {color}; color: {color};"
        )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Cleanly release camera, MediaPipe, audio/speech workers, and save settings on exit."""
        self.config.save(DEFAULT_SETTINGS_PATH)
        self.stop_camera()
        self.speech_engine.shutdown()
        self.meme_audio_player.shutdown()
        super().closeEvent(event)
