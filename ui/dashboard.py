"""Dashboard side panels: Recognition Results, Controls, Voice Output, and Activity History."""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.config import AppConfig, RecognitionMode
from detection.models import DetectionStatus, FINGER_NAMES, GestureDecision, GestureType
from ui.styles import PALETTE


class RecognitionResultPanel(QFrame):
    """Displays live detected gesture, finger count, per-finger pills, confidence, and mode."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        header_row = QHBoxLayout()
        title = QLabel("Recognition Result")
        title.setObjectName("CardTitle")
        self.mode_badge = QLabel("BOTH MODES")
        self.mode_badge.setStyleSheet(
            f"background: rgba(139, 92, 246, 0.20); color: {PALETTE['neon_purple']}; "
            f"border: 1px solid {PALETTE['purple']}; border-radius: 10px; padding: 2px 10px; "
            "font-size: 11px; font-weight: 700;"
        )
        header_row.addWidget(title)
        header_row.addStretch()
        header_row.addWidget(self.mode_badge)

        self.headline_label = QLabel("WAITING FOR CAMERA")
        self.headline_label.setObjectName("DetectedHeadline")
        self.headline_label.setWordWrap(True)

        self.status_sub_label = QLabel("Status: Idle • Raised Fingers: —")
        self.status_sub_label.setObjectName("DetectedSub")

        # Five finger state pills
        finger_row = QHBoxLayout()
        finger_row.setSpacing(6)
        self._finger_pills: dict[str, QLabel] = {}
        labels = {"thumb": "T", "index": "I", "middle": "M", "ring": "R", "pinky": "P"}
        for name in FINGER_NAMES:
            pill = QLabel(labels[name])
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill.setFixedHeight(28)
            pill.setToolTip(name.capitalize())
            self._set_finger_pill_active(pill, False)
            self._finger_pills[name] = pill
            finger_row.addWidget(pill)

        # Confidence bar
        conf_row = QHBoxLayout()
        conf_lbl = QLabel("Confidence")
        conf_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 12px; background: transparent;")
        self.conf_value_lbl = QLabel("0%")
        self.conf_value_lbl.setStyleSheet(f"color: {PALETTE['electric_blue']}; font-weight: 700; background: transparent;")
        conf_row.addWidget(conf_lbl)
        conf_row.addStretch()
        conf_row.addWidget(self.conf_value_lbl)

        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setTextVisible(False)

        layout.addLayout(header_row)
        layout.addWidget(self.headline_label)
        layout.addWidget(self.status_sub_label)
        layout.addLayout(finger_row)
        layout.addLayout(conf_row)
        layout.addWidget(self.conf_bar)

    def set_mode(self, mode: RecognitionMode) -> None:
        labels = {
            RecognitionMode.IDLE: "PAUSED",
            RecognitionMode.FINGER_COUNT: "FINGER COUNT (1-5)",
            RecognitionMode.SIX_SEVEN: "6-7 MOTION",
            RecognitionMode.BOTH: "BOTH MODES",
        }
        self.mode_badge.setText(labels.get(mode, "ACTIVE"))

    def update_decision(self, decision: GestureDecision, mode: RecognitionMode) -> None:
        self.set_mode(mode)
        if decision.gesture_type == GestureType.SIX_SEVEN:
            self.headline_label.setText("GESTURE DETECTED: SIX SEVEN!")
            self.headline_label.setStyleSheet(
                f"font-size: 18px; font-weight: 900; color: {PALETTE['neon_purple']}; background: transparent;"
            )
        elif decision.gesture_type == GestureType.FINGER_COUNT and decision.label:
            self.headline_label.setText(f"GESTURE DETECTED: {decision.label}")
            self.headline_label.setStyleSheet(
                f"font-size: 18px; font-weight: 800; color: {PALETTE['electric_blue']}; background: transparent;"
            )
        elif decision.status == DetectionStatus.CALIBRATING:
            self.headline_label.setText("CALIBRATING 6-7 MOTION...")
            self.headline_label.setStyleSheet(
                f"font-size: 16px; font-weight: 800; color: {PALETTE['amber']}; background: transparent;"
            )
        elif decision.hands_detected > 0:
            self.headline_label.setText("HAND DETECTED — READY")
            self.headline_label.setStyleSheet(
                f"font-size: 16px; font-weight: 700; color: {PALETTE['text_primary']}; background: transparent;"
            )
        else:
            self.headline_label.setText("SHOW HAND IN FRAME")
            self.headline_label.setStyleSheet(
                f"font-size: 16px; font-weight: 700; color: {PALETTE['text_secondary']}; background: transparent;"
            )

        fc_text = str(decision.finger_count) if decision.finger_count is not None else "—"
        extra = ""
        if decision.motion_analysis and decision.motion_analysis.two_hand_synced:
            extra = " • 2-Hand Sync"
        self.status_sub_label.setText(f"Status: {decision.status.value} • Raised Fingers: {fc_text}{extra}")

        for name, pill in self._finger_pills.items():
            self._set_finger_pill_active(pill, bool(decision.finger_states.get(name, False)))

        pct = int(round(max(0.0, min(1.0, decision.confidence)) * 100))
        self.conf_bar.setValue(pct)
        self.conf_value_lbl.setText(f"{pct}%")

    @staticmethod
    def _set_finger_pill_active(pill: QLabel, active: bool) -> None:
        if active:
            pill.setStyleSheet(
                f"background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {PALETTE['blue']}, stop:1 {PALETTE['purple']}); "
                f"color: #FFFFFF; border: 1px solid {PALETTE['electric_blue']}; "
                "border-radius: 8px; font-weight: 800;"
            )
        else:
            pill.setStyleSheet(
                f"background-color: {PALETTE['bg_elevated']}; color: {PALETTE['text_muted']}; "
                f"border: 1px solid {PALETTE['border']}; border-radius: 8px; font-weight: 600;"
            )


class ControlPanel(QFrame):
    """Camera lifecycle, recognition mode toggles, calibration, and settings buttons."""

    start_camera_clicked = Signal()
    stop_camera_clicked = Signal()
    mode_selected = Signal(object)  # RecognitionMode
    calibrate_clicked = Signal()
    reset_calibration_clicked = Signal()
    settings_clicked = Signal()

    def __init__(self, initial_mode: RecognitionMode, calibrated: bool, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        title = QLabel("Controls & Modes")
        title.setObjectName("CardTitle")
        layout.addWidget(title)

        cam_row = QHBoxLayout()
        self.start_btn = QPushButton("Start Camera")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.clicked.connect(self.start_camera_clicked.emit)

        self.stop_btn = QPushButton("Stop Camera")
        self.stop_btn.setObjectName("DangerButton")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_camera_clicked.emit)

        cam_row.addWidget(self.start_btn)
        cam_row.addWidget(self.stop_btn)
        layout.addLayout(cam_row)

        mode_grid = QGridLayout()
        mode_grid.setSpacing(8)
        self._mode_buttons: dict[RecognitionMode, QPushButton] = {}
        mode_specs = [
            (RecognitionMode.FINGER_COUNT, "Finger Counting (1-5)", 0, 0),
            (RecognitionMode.SIX_SEVEN, "6-7 Detection", 0, 1),
            (RecognitionMode.BOTH, "Both Modes", 1, 0),
            (RecognitionMode.IDLE, "Pause Detection", 1, 1),
        ]
        for mode, text, r, c in mode_specs:
            btn = QPushButton(text)
            btn.setObjectName("ModeButton")
            btn.setCheckable(True)
            btn.setChecked(mode == initial_mode)
            btn.clicked.connect(lambda _checked=False, m=mode: self._on_mode_btn(m))
            self._mode_buttons[mode] = btn
            mode_grid.addWidget(btn, r, c)
        layout.addLayout(mode_grid)

        cal_row = QHBoxLayout()
        self.calibrate_btn = QPushButton("Calibrate 6-7")
        self.calibrate_btn.setEnabled(False)
        self.calibrate_btn.clicked.connect(self.calibrate_clicked.emit)

        self.reset_cal_btn = QPushButton("Reset Calibration")
        self.reset_cal_btn.clicked.connect(self.reset_calibration_clicked.emit)

        cal_row.addWidget(self.calibrate_btn)
        cal_row.addWidget(self.reset_cal_btn)
        layout.addLayout(cal_row)

        bottom_row = QHBoxLayout()
        self.cal_status_lbl = QLabel("Profile: Calibrated" if calibrated else "Profile: Default")
        self.cal_status_lbl.setStyleSheet(
            f"color: {PALETTE['electric_blue'] if calibrated else PALETTE['text_secondary']}; "
            "font-size: 12px; background: transparent;"
        )
        self.settings_btn = QPushButton("Settings")
        self.settings_btn.clicked.connect(self.settings_clicked.emit)
        bottom_row.addWidget(self.cal_status_lbl)
        bottom_row.addStretch()
        bottom_row.addWidget(self.settings_btn)
        layout.addLayout(bottom_row)

    def _on_mode_btn(self, selected: RecognitionMode) -> None:
        for m, btn in self._mode_buttons.items():
            btn.setChecked(m == selected)
        self.mode_selected.emit(selected)

    def set_camera_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.calibrate_btn.setEnabled(running)

    def set_calibrated(self, calibrated: bool) -> None:
        self.cal_status_lbl.setText("Profile: Calibrated" if calibrated else "Profile: Default")
        self.cal_status_lbl.setStyleSheet(
            f"color: {PALETTE['electric_blue'] if calibrated else PALETTE['text_secondary']}; "
            "font-size: 12px; background: transparent;"
        )


class VoiceOutputPanel(QFrame):
    """Controls for finger-counting TTS and dedicated 6-7 local audio file playback."""

    speech_config_changed = Signal()
    meme_audio_config_changed = Signal()
    test_speech_clicked = Signal()
    test_meme_audio_clicked = Signal()
    choose_meme_audio_clicked = Signal()

    def __init__(self, config: AppConfig, voices: list[str], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._config = config

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        title = QLabel("Audio & Voice Output")
        title.setObjectName("CardTitle")
        self.enabled_chk = QCheckBox("Finger TTS")
        self.enabled_chk.setChecked(config.speech.enabled)
        self.enabled_chk.toggled.connect(self._emit_speech_change)
        top_row.addWidget(title)
        top_row.addStretch()
        top_row.addWidget(self.enabled_chk)
        layout.addLayout(top_row)

        spoken_row = QHBoxLayout()
        self.spoken_lbl = QLabel("Last Spoken (1-5): —")
        self.spoken_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; background: transparent;")
        self.test_btn = QPushButton("Test Voice")
        self.test_btn.clicked.connect(self.test_speech_clicked.emit)
        spoken_row.addWidget(self.spoken_lbl, stretch=1)
        spoken_row.addWidget(self.test_btn)
        layout.addLayout(spoken_row)

        grid = QGridLayout()
        grid.setSpacing(8)

        grid.addWidget(QLabel("TTS Voice:"), 0, 0)
        self.voice_combo = QComboBox()
        self.voice_combo.addItems(voices)
        idx = self.voice_combo.findText(config.speech.voice)
        if idx >= 0:
            self.voice_combo.setCurrentIndex(idx)
        self.voice_combo.currentTextChanged.connect(self._emit_speech_change)
        grid.addWidget(self.voice_combo, 0, 1)

        grid.addWidget(QLabel("TTS Cooldown (s):"), 1, 0)
        self.cooldown_spin = QDoubleSpinBox()
        self.cooldown_spin.setRange(0.3, 10.0)
        self.cooldown_spin.setSingleStep(0.25)
        self.cooldown_spin.setValue(config.speech.cooldown_seconds)
        self.cooldown_spin.valueChanged.connect(self._emit_speech_change)
        grid.addWidget(self.cooldown_spin, 1, 1)

        grid.addWidget(QLabel("TTS Volume:"), 2, 0)
        vol_row = QHBoxLayout()
        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(10, 100)
        self.vol_slider.setValue(int(round(config.speech.volume * 100)))
        self.vol_slider.valueChanged.connect(self._on_vol_changed)
        self.vol_pct_lbl = QLabel(f"{self.vol_slider.value()}%")
        self.vol_pct_lbl.setFixedWidth(38)
        vol_row.addWidget(self.vol_slider)
        vol_row.addWidget(self.vol_pct_lbl)
        grid.addLayout(vol_row, 2, 1)

        layout.addLayout(grid)

        # Divider between Finger Counting TTS and 6-7 Local Audio Clip
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet(f"background-color: {PALETTE['border']}; max-height: 1px;")
        layout.addWidget(divider)

        meme_hdr = QHBoxLayout()
        meme_title = QLabel("6-7 Meme Audio Clip")
        meme_title.setStyleSheet(
            f"color: {PALETTE['neon_purple']}; font-weight: 700; font-size: 12px; background: transparent;"
        )
        self.meme_enabled_chk = QCheckBox("6-7 Audio")
        self.meme_enabled_chk.setChecked(config.meme_audio.enabled)
        self.meme_enabled_chk.toggled.connect(self._emit_meme_change)
        meme_hdr.addWidget(meme_title)
        meme_hdr.addStretch()
        meme_hdr.addWidget(self.meme_enabled_chk)
        layout.addLayout(meme_hdr)

        self.meme_status_lbl = QLabel("Checking assets/audio/six_seven.mp3...")
        self.meme_status_lbl.setWordWrap(True)
        self.meme_status_lbl.setStyleSheet(
            f"color: {PALETTE['text_secondary']}; font-size: 12px; background: transparent;"
        )
        layout.addWidget(self.meme_status_lbl)

        meme_btn_row = QHBoxLayout()
        self.test_meme_btn = QPushButton("Test 6-7 Audio")
        self.test_meme_btn.clicked.connect(self.test_meme_audio_clicked.emit)
        self.choose_audio_btn = QPushButton("Add / Select Audio...")
        self.choose_audio_btn.clicked.connect(self.choose_meme_audio_clicked.emit)
        meme_btn_row.addWidget(self.test_meme_btn)
        meme_btn_row.addWidget(self.choose_audio_btn)
        layout.addLayout(meme_btn_row)

        meme_grid = QGridLayout()
        meme_grid.setSpacing(8)

        meme_grid.addWidget(QLabel("6-7 Cooldown (s):"), 0, 0)
        self.meme_cooldown_spin = QDoubleSpinBox()
        self.meme_cooldown_spin.setRange(0.2, 15.0)
        self.meme_cooldown_spin.setSingleStep(0.25)
        self.meme_cooldown_spin.setValue(config.meme_audio.cooldown_seconds)
        self.meme_cooldown_spin.valueChanged.connect(self._emit_meme_change)
        meme_grid.addWidget(self.meme_cooldown_spin, 0, 1)

        meme_grid.addWidget(QLabel("6-7 Volume:"), 1, 0)
        mvol_row = QHBoxLayout()
        self.meme_vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.meme_vol_slider.setRange(10, 100)
        self.meme_vol_slider.setValue(int(round(config.meme_audio.volume * 100)))
        self.meme_vol_slider.valueChanged.connect(self._on_meme_vol_changed)
        self.meme_vol_pct_lbl = QLabel(f"{self.meme_vol_slider.value()}%")
        self.meme_vol_pct_lbl.setFixedWidth(38)
        mvol_row.addWidget(self.meme_vol_slider)
        mvol_row.addWidget(self.meme_vol_pct_lbl)
        meme_grid.addLayout(mvol_row, 1, 1)

        layout.addLayout(meme_grid)

    def _on_vol_changed(self, value: int) -> None:
        self.vol_pct_lbl.setText(f"{value}%")
        self._emit_speech_change()

    def _on_meme_vol_changed(self, value: int) -> None:
        self.meme_vol_pct_lbl.setText(f"{value}%")
        self._emit_meme_change()

    def _emit_speech_change(self) -> None:
        self._config.speech.enabled = self.enabled_chk.isChecked()
        self._config.speech.voice = self.voice_combo.currentText()
        self._config.speech.cooldown_seconds = float(self.cooldown_spin.value())
        self._config.speech.volume = self.vol_slider.value() / 100.0
        self.speech_config_changed.emit()

    def _emit_meme_change(self) -> None:
        self._config.meme_audio.enabled = self.meme_enabled_chk.isChecked()
        self._config.meme_audio.cooldown_seconds = float(self.meme_cooldown_spin.value())
        self._config.meme_audio.volume = self.meme_vol_slider.value() / 100.0
        self.meme_audio_config_changed.emit()

    def sync_from_config(self, config: AppConfig) -> None:
        self._config = config
        self.blockSignals(True)
        self.enabled_chk.setChecked(config.speech.enabled)
        idx = self.voice_combo.findText(config.speech.voice)
        if idx >= 0:
            self.voice_combo.setCurrentIndex(idx)
        self.cooldown_spin.setValue(config.speech.cooldown_seconds)
        self.vol_slider.setValue(int(round(config.speech.volume * 100)))
        self.vol_pct_lbl.setText(f"{self.vol_slider.value()}%")

        self.meme_enabled_chk.setChecked(config.meme_audio.enabled)
        self.meme_cooldown_spin.setValue(config.meme_audio.cooldown_seconds)
        self.meme_vol_slider.setValue(int(round(config.meme_audio.volume * 100)))
        self.meme_vol_pct_lbl.setText(f"{self.meme_vol_slider.value()}%")
        self.blockSignals(False)

    def set_speaking_status(self, text: str | None) -> None:
        if text:
            self.spoken_lbl.setText(f"Speaking (1-5): \"{text}\"")
            self.spoken_lbl.setStyleSheet(f"color: {PALETTE['electric_blue']}; font-weight: 700; background: transparent;")
        else:
            current = self.spoken_lbl.text()
            if current.startswith("Speaking (1-5):"):
                self.spoken_lbl.setText(current.replace("Speaking (1-5):", "Last Spoken (1-5):"))
            self.spoken_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; background: transparent;")

    def set_meme_audio_status(self, ok: bool, message: str, is_playing: bool = False) -> None:
        if is_playing:
            color = PALETTE["neon_purple"]
            weight = "700"
        elif ok:
            color = PALETTE["emerald"]
            weight = "600"
        else:
            color = PALETTE["rose"]
            weight = "700"
        self.meme_status_lbl.setText(message)
        self.meme_status_lbl.setStyleSheet(
            f"color: {color}; font-size: 12px; font-weight: {weight}; background: transparent;"
        )


class ActivityHistoryPanel(QFrame):
    """Bounded timestamped feed of recent recognized gestures."""

    def __init__(self, max_items: int = 50, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._max_items = max(10, max_items)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)

        top = QHBoxLayout()
        title = QLabel("Activity History")
        title.setObjectName("CardTitle")
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setFixedHeight(28)
        self.clear_btn.clicked.connect(self.clear)
        top.addWidget(title)
        top.addStretch()
        top.addWidget(self.clear_btn)

        self.list_widget = QListWidget()
        self.list_widget.setMinimumHeight(140)

        layout.addLayout(top)
        layout.addWidget(self.list_widget)

    def add_event(self, code: str, label: str, is_six_seven: bool = False) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        item = QListWidgetItem(f"[{ts}]  {code} — {label}")
        if is_six_seven:
            item.setForeground(self.palette().highlight().color())
        self.list_widget.insertItem(0, item)
        while self.list_widget.count() > self._max_items:
            self.list_widget.takeItem(self.list_widget.count() - 1)

    def clear(self) -> None:
        self.list_widget.clear()
