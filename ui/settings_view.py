"""Clean tabbed Settings view with beginner-friendly tabs plus an isolated Advanced tab."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.config import AppConfig
from ui.styles import PALETTE


class SettingsView(QWidget):
    """Organized Signora Settings: General, Camera, Voice, Recognition, and Advanced."""

    config_changed = Signal()
    restart_camera_clicked = Signal()
    camera_selected = Signal(int)
    test_voice_clicked = Signal()
    stop_voice_clicked = Signal()
    reset_personalization_clicked = Signal()
    reset_preferences_clicked = Signal()
    open_extra_modes_clicked = Signal()

    def __init__(
        self,
        config: AppConfig,
        cameras: list[tuple[int, str]],
        voices: list[str],
        advanced_widgets: dict[str, QWidget],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._syncing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 18)
        root.setSpacing(12)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_general_tab(), "General")
        self.tabs.addTab(self._build_camera_tab(cameras), "Camera")
        self.tabs.addTab(self._build_voice_tab(voices), "Voice")
        self.tabs.addTab(self._build_recognition_tab(), "Recognition")
        self.tabs.addTab(self._build_advanced_tab(advanced_widgets), "Advanced Tools")
        root.addWidget(self.tabs)

        self.sync_from_config(config)

    # ------------------------------------------------------------------
    # Tab 1: General
    # ------------------------------------------------------------------
    def _build_general_tab(self) -> QWidget:
        page, lay = self._scroll_tab()
        card = self._card()
        form = QFormLayout(card)
        form.setContentsMargins(20, 18, 20, 18)
        form.setSpacing(12)

        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["Light"])
        self.theme_combo.currentTextChanged.connect(self._apply_simple_settings)
        form.addRow("Appearance:", self.theme_combo)

        self.auto_start_cam_chk = QCheckBox("Turn on camera automatically when Signora opens")
        self.auto_start_cam_chk.toggled.connect(self._apply_simple_settings)
        form.addRow("Startup:", self.auto_start_cam_chk)

        self.autocomplete_chk = QCheckBox("Show quick word suggestions while signing")
        self.autocomplete_chk.toggled.connect(self._apply_simple_settings)
        form.addRow("Suggestions:", self.autocomplete_chk)

        reset_row = QHBoxLayout()
        self.reset_prefs_btn = QPushButton("Reset Application Preferences")
        self.reset_prefs_btn.setObjectName("DangerButton")
        self.reset_prefs_btn.clicked.connect(self._on_reset_preferences_clicked)
        reset_row.addWidget(self.reset_prefs_btn)
        reset_row.addStretch()
        form.addRow("Preferences:", reset_row)

        lay.addWidget(card)

        about_card = self._card()
        a_lay = QVBoxLayout(about_card)
        a_lay.setContentsMargins(20, 16, 20, 16)
        a_lay.setSpacing(6)
        h = QLabel("About Signora")
        h.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {PALETTE['text_primary']};")
        desc = QLabel(
            "Signora — Sign. Understand. Communicate.\n"
            "An AI-powered sign language learning and communication assistant for ASL fingerspelling, "
            "word building, and speech output. Hand tracking, sign recognition, and speech run offline on your Mac."
        )
        desc.setWordWrap(True)
        desc.setObjectName("MutedText")
        a_lay.addWidget(h)
        a_lay.addWidget(desc)
        lay.addWidget(about_card)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 2: Camera
    # ------------------------------------------------------------------
    def _build_camera_tab(self, cameras: list[tuple[int, str]]) -> QWidget:
        page, lay = self._scroll_tab()
        card = self._card()
        form = QFormLayout(card)
        form.setContentsMargins(20, 18, 20, 18)
        form.setSpacing(12)

        self.camera_combo = QComboBox()
        for dev_idx, name in cameras:
            self.camera_combo.addItem(name, dev_idx)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_combo_changed)
        form.addRow("Camera:", self.camera_combo)

        self.mirror_chk = QCheckBox("Mirror camera preview (natural selfie view)")
        self.mirror_chk.toggled.connect(self._apply_simple_settings)
        form.addRow("Preview:", self.mirror_chk)

        self.landmarks_chk = QCheckBox("Show hand outline on video")
        self.landmarks_chk.toggled.connect(self._apply_simple_settings)
        form.addRow("Visual Guide:", self.landmarks_chk)

        self.cam_perm_lbl = QLabel("Camera status: Ready")
        self.cam_perm_lbl.setWordWrap(True)
        form.addRow("Permission Status:", self.cam_perm_lbl)

        btn_row = QHBoxLayout()
        self.restart_cam_btn = QPushButton("Restart Camera")
        self.restart_cam_btn.setObjectName("PrimaryButton")
        self.restart_cam_btn.clicked.connect(self.restart_camera_clicked.emit)
        btn_row.addWidget(self.restart_cam_btn)
        btn_row.addStretch()
        form.addRow("", btn_row)

        lay.addWidget(card)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 3: Voice
    # ------------------------------------------------------------------
    def _build_voice_tab(self, voices: list[str]) -> QWidget:
        page, lay = self._scroll_tab()
        card = self._card()
        form = QFormLayout(card)
        form.setContentsMargins(20, 18, 20, 18)
        form.setSpacing(12)

        self.speech_enabled_chk = QCheckBox("Enable spoken voice output")
        self.speech_enabled_chk.toggled.connect(self._apply_simple_settings)
        form.addRow("Voice:", self.speech_enabled_chk)

        self.auto_speak_chk = QCheckBox("Speak confirmed words automatically")
        self.auto_speak_chk.toggled.connect(self._apply_simple_settings)
        form.addRow("Auto-Speak:", self.auto_speak_chk)

        self.voice_combo = QComboBox()
        self.voice_combo.addItems(voices)
        self.voice_combo.currentTextChanged.connect(self._apply_simple_settings)
        form.addRow("Voice Style:", self.voice_combo)

        self.rate_spin = QSpinBox()
        self.rate_spin.setRange(120, 280)
        self.rate_spin.setSingleStep(10)
        self.rate_spin.setSuffix(" wpm")
        self.rate_spin.valueChanged.connect(self._apply_simple_settings)
        form.addRow("Speaking Speed:", self.rate_spin)

        vol_row = QHBoxLayout()
        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(10, 100)
        self.vol_slider.valueChanged.connect(self._on_vol_changed)
        self.vol_lbl = QLabel("90%")
        self.vol_lbl.setFixedWidth(42)
        vol_row.addWidget(self.vol_slider)
        vol_row.addWidget(self.vol_lbl)
        form.addRow("Volume:", vol_row)

        btn_row = QHBoxLayout()
        self.test_voice_btn = QPushButton("Test Voice")
        self.test_voice_btn.setObjectName("PrimaryButton")
        self.test_voice_btn.clicked.connect(self.test_voice_clicked.emit)

        self.stop_voice_btn = QPushButton("Stop Speech")
        self.stop_voice_btn.clicked.connect(self.stop_voice_clicked.emit)
        btn_row.addWidget(self.test_voice_btn)
        btn_row.addWidget(self.stop_voice_btn)
        btn_row.addStretch()
        form.addRow("", btn_row)

        lay.addWidget(card)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 4: Recognition
    # ------------------------------------------------------------------
    def _build_recognition_tab(self) -> QWidget:
        page, lay = self._scroll_tab()
        card = self._card()
        form = QFormLayout(card)
        form.setContentsMargins(20, 18, 20, 18)
        form.setSpacing(12)

        sens_row = QHBoxLayout()
        self.sens_slider = QSlider(Qt.Orientation.Horizontal)
        self.sens_slider.setRange(35, 85)
        self.sens_slider.valueChanged.connect(self._apply_simple_settings)
        self.sens_lbl = QLabel("Balanced")
        self.sens_lbl.setFixedWidth(74)
        sens_row.addWidget(self.sens_slider)
        sens_row.addWidget(self.sens_lbl)
        form.addRow("Recognition Sensitivity:", sens_row)

        self.hold_delay_spin = QDoubleSpinBox()
        self.hold_delay_spin.setRange(0.3, 2.5)
        self.hold_delay_spin.setSingleStep(0.1)
        self.hold_delay_spin.setSuffix(" s")
        self.hold_delay_spin.valueChanged.connect(self._apply_simple_settings)
        form.addRow("Hold Time Before Adding Letter:", self.hold_delay_spin)

        self.smooth_spin = QSpinBox()
        self.smooth_spin.setRange(2, 12)
        self.smooth_spin.valueChanged.connect(self._apply_simple_settings)
        form.addRow("Sign Stability (frames):", self.smooth_spin)

        self.pers_enabled_chk = QCheckBox("Use personalized hand learning when practiced")
        self.pers_enabled_chk.toggled.connect(self._apply_simple_settings)
        form.addRow("Personal Learning:", self.pers_enabled_chk)

        pers_note = QLabel(
            "Signora can learn how your hand naturally makes a sign. "
            "Practice a letter a few times to help Signora adapt to your hand."
        )
        pers_note.setWordWrap(True)
        pers_note.setObjectName("MutedText")
        form.addRow("", pers_note)

        reset_pers_btn = QPushButton("Reset Personalized Learning")
        reset_pers_btn.setObjectName("DangerButton")
        reset_pers_btn.clicked.connect(self.reset_personalization_clicked.emit)
        r_row = QHBoxLayout()
        r_row.addWidget(reset_pers_btn)
        r_row.addStretch()
        form.addRow("", r_row)

        lay.addWidget(card)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 5: Advanced Tools (isolated technical tools + legacy optional modes)
    # ------------------------------------------------------------------
    def _build_advanced_tab(self, advanced_widgets: dict[str, QWidget]) -> QWidget:
        page, lay = self._scroll_tab()

        banner = QFrame()
        banner.setObjectName("Card")
        b_lay = QVBoxLayout(banner)
        b_lay.setContentsMargins(18, 14, 18, 14)
        b_lay.setSpacing(6)
        b_title = QLabel("Advanced Tools & Recognition Diagnostics")
        b_title.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {PALETTE['primary_blue']};")
        b_desc = QLabel(
            "Optional settings for accuracy thresholds, signs you've practiced, model status/evaluation, "
            "dataset collection, experimental sign vocabulary (coming soon), and optional gesture modes."
        )
        b_desc.setWordWrap(True)
        b_desc.setObjectName("MutedText")
        b_lay.addWidget(b_title)
        b_lay.addWidget(b_desc)
        lay.addWidget(banner)

        # Recognition Accuracy Calibration (advanced thresholds)
        acc_card = self._card()
        acc_form = QFormLayout(acc_card)
        acc_form.setContentsMargins(18, 14, 18, 14)
        acc_form.setSpacing(10)
        acc_hdr = QLabel("Recognition Accuracy Settings (Advanced)")
        acc_hdr.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {PALETTE['text_primary']};")
        acc_form.addRow(acc_hdr)

        self.high_conf_spin = QDoubleSpinBox()
        self.high_conf_spin.setRange(0.45, 0.95)
        self.high_conf_spin.setSingleStep(0.05)
        self.high_conf_spin.valueChanged.connect(self._apply_advanced_thresholds)
        acc_form.addRow("High-Confidence Cutoff:", self.high_conf_spin)

        self.low_conf_spin = QDoubleSpinBox()
        self.low_conf_spin.setRange(0.20, 0.80)
        self.low_conf_spin.setSingleStep(0.05)
        self.low_conf_spin.valueChanged.connect(self._apply_advanced_thresholds)
        acc_form.addRow("Low-Confidence Cutoff:", self.low_conf_spin)

        self.dyn_scope_lbl = QLabel(
            "Experimental Dynamic Sign Vocabulary (HELLO, THANK YOU, PLEASE, HELP, YES, NO, SORRY, GOOD, BAD): "
            "Coming soon — This feature is still being developed (model not available yet)."
        )
        self.dyn_scope_lbl.setWordWrap(True)
        self.dyn_scope_lbl.setObjectName("MutedText")
        acc_form.addRow("Coming Soon:", self.dyn_scope_lbl)
        lay.addWidget(acc_card)

        # Sub-tabs inside Advanced for Model/Personalization, Gesture Settings, Audio & Extra Modes
        sub_tabs = QTabWidget()
        for label, key in (
            ("Model & Learning Tools", "model_personalization"),
            ("Extra Gesture Settings", "gesture_settings"),
            ("Audio & Clips", "audio_settings"),
            ("Session History", "history"),
            ("Extra Gesture Modes", "extra_modes"),
        ):
            w = advanced_widgets.get(key)
            if w is not None:
                sub_tabs.addTab(w, label)
        lay.addWidget(sub_tabs, stretch=1)
        return page

    # ------------------------------------------------------------------
    # Synchronization helpers
    # ------------------------------------------------------------------
    def sync_from_config(self, config: AppConfig) -> None:
        self._syncing = True
        self._config = config
        try:
            idx = self.theme_combo.findText(config.theme)
            if idx >= 0:
                self.theme_combo.setCurrentIndex(idx)
            self.auto_start_cam_chk.setChecked(config.auto_start_camera)
            self.autocomplete_chk.setChecked(config.asl.autocomplete_enabled)

            c_idx = self.camera_combo.findData(config.camera.device_index)
            if c_idx >= 0:
                self.camera_combo.setCurrentIndex(c_idx)
            self.mirror_chk.setChecked(config.camera.mirror_horizontal)
            self.landmarks_chk.setChecked(config.camera.show_landmarks)

            self.speech_enabled_chk.setChecked(config.asl.speech_enabled)
            self.auto_speak_chk.setChecked(config.asl.auto_speak_confirmed)
            v_idx = self.voice_combo.findText(config.asl.speech_voice)
            if v_idx >= 0:
                self.voice_combo.setCurrentIndex(v_idx)
            self.rate_spin.setValue(config.asl.speech_rate_wpm)
            self.vol_slider.setValue(int(round(config.asl.speech_volume * 100)))
            self.vol_lbl.setText(f"{self.vol_slider.value()}%")

            self.sens_slider.setValue(int(round(config.asl.hand_tracking_confidence * 100)))
            self._update_sens_label()
            self.hold_delay_spin.setValue(config.asl.letter_insertion_delay_seconds)
            self.smooth_spin.setValue(config.asl.prediction_smoothing_frames)
            self.pers_enabled_chk.setChecked(config.asl.personalization_enabled)

            self.high_conf_spin.setValue(config.asl.confidence_threshold)
            self.low_conf_spin.setValue(config.asl.low_confidence_threshold)
        finally:
            self._syncing = False

    def set_camera_permission_status(self, text: str, is_error: bool = False) -> None:
        color = PALETTE["error"] if is_error else PALETTE["text_secondary"]
        self.cam_perm_lbl.setText(text)
        self.cam_perm_lbl.setStyleSheet(f"color: {color}; font-weight: 600;")

    def _on_camera_combo_changed(self) -> None:
        if self._syncing:
            return
        dev = self.camera_combo.currentData()
        if dev is not None:
            self.camera_selected.emit(int(dev))

    def _on_vol_changed(self, value: int) -> None:
        self.vol_lbl.setText(f"{value}%")
        self._apply_simple_settings()

    def _update_sens_label(self) -> None:
        val = self.sens_slider.value()
        self.sens_lbl.setText("Sensitive" if val < 50 else ("Strict" if val > 72 else "Balanced"))

    def _apply_simple_settings(self) -> None:
        if self._syncing:
            return
        self._config.theme = self.theme_combo.currentText()
        self._config.auto_start_camera = self.auto_start_cam_chk.isChecked()
        self._config.asl.autocomplete_enabled = self.autocomplete_chk.isChecked()
        self._config.camera.mirror_horizontal = self.mirror_chk.isChecked()
        self._config.camera.show_landmarks = self.landmarks_chk.isChecked()
        self._config.asl.speech_enabled = self.speech_enabled_chk.isChecked()
        self._config.asl.auto_speak_confirmed = self.auto_speak_chk.isChecked()
        self._config.asl.speech_voice = self.voice_combo.currentText()
        self._config.asl.speech_rate_wpm = int(self.rate_spin.value())
        self._config.asl.speech_volume = self.vol_slider.value() / 100.0
        # Keep Finger Counting TTS config aligned with Voice choices
        self._config.speech.voice = self._config.asl.speech_voice
        self._config.speech.rate_wpm = self._config.asl.speech_rate_wpm
        self._config.speech.volume = self._config.asl.speech_volume

        sens = self.sens_slider.value() / 100.0
        self._update_sens_label()
        self._config.asl.hand_tracking_confidence = sens
        self._config.detection.min_hand_detection_confidence = sens
        self._config.asl.letter_insertion_delay_seconds = float(self.hold_delay_spin.value())
        self._config.asl.prediction_smoothing_frames = int(self.smooth_spin.value())
        self._config.asl.personalization_enabled = self.pers_enabled_chk.isChecked()
        self.config_changed.emit()

    def _apply_advanced_thresholds(self) -> None:
        if self._syncing:
            return
        high = float(self.high_conf_spin.value())
        low = min(float(self.low_conf_spin.value()), high - 0.05)
        self._config.asl.confidence_threshold = high
        self._config.asl.low_confidence_threshold = low
        self.config_changed.emit()

    def _on_reset_preferences_clicked(self) -> None:
        ans = QMessageBox.question(
            self,
            "Reset Application Preferences",
            "Restore Signora's general, camera, voice, and recognition settings to defaults?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.reset_preferences_clicked.emit()

    @staticmethod
    def _scroll_tab() -> tuple[QWidget, QVBoxLayout]:
        outer = QWidget()
        o_lay = QVBoxLayout(outer)
        o_lay.setContentsMargins(0, 8, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        b_lay = QVBoxLayout(body)
        b_lay.setContentsMargins(4, 4, 8, 12)
        b_lay.setSpacing(14)
        scroll.setWidget(body)
        o_lay.addWidget(scroll)
        return outer, b_lay

    @staticmethod
    def _card() -> QFrame:
        c = QFrame()
        c.setObjectName("Card")
        return c
