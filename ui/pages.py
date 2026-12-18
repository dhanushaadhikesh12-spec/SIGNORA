"""Modular page views for the SIX SEVEN desktop utility."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.config import AppConfig, RecognitionMode
from detection.models import DetectionStatus, FINGER_NAMES, GestureDecision, GestureType
from ui.camera_widget import CameraWidget
from ui.styles import PALETTE


class LiveWorkspacePage(QWidget):
    """Primary workspace shared by Dashboard and Live Recognition views."""

    mode_selected = Signal(object)  # RecognitionMode
    open_full_history_clicked = Signal()

    def __init__(self, camera_widget: CameraWidget, initial_mode: RecognitionMode, parent=None) -> None:
        super().__init__(parent)
        self.camera_widget = camera_widget
        self._dashboard_mode = True

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(14)

        # Large webcam preview slot (hosts shared CameraWidget)
        self.camera_slot = QFrame()
        self.camera_slot.setStyleSheet("background: transparent; border: none;")
        self.camera_slot_layout = QVBoxLayout(self.camera_slot)
        self.camera_slot_layout.setContentsMargins(0, 0, 0, 0)
        self.camera_slot_layout.addWidget(self.camera_widget)
        root.addWidget(self.camera_slot, stretch=3)

        # Middle row: Recognition Result + Gesture Mode Selector
        mid_row = QHBoxLayout()
        mid_row.setSpacing(14)

        # Recognition Result Card
        res_card = QFrame()
        res_card.setObjectName("Card")
        res_lay = QVBoxLayout(res_card)
        res_lay.setContentsMargins(16, 14, 16, 14)
        res_lay.setSpacing(8)

        res_top = QHBoxLayout()
        res_title = QLabel("Recognition Result")
        res_title.setObjectName("SectionTitle")
        self.res_time_lbl = QLabel("—")
        self.res_time_lbl.setObjectName("MutedText")
        res_top.addWidget(res_title)
        res_top.addStretch()
        res_top.addWidget(self.res_time_lbl)

        self.result_headline = QLabel("Waiting for gesture...")
        self.result_headline.setObjectName("ResultHeadline")
        self.result_headline.setWordWrap(True)

        conf_row = QHBoxLayout()
        self.result_meta_lbl = QLabel("Status: Idle")
        self.result_meta_lbl.setObjectName("MutedText")
        self.result_conf_lbl = QLabel("Confidence: 0%")
        self.result_conf_lbl.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {PALETTE['primary_blue']};"
        )
        conf_row.addWidget(self.result_meta_lbl)
        conf_row.addStretch()
        conf_row.addWidget(self.result_conf_lbl)

        self.result_conf_bar = QProgressBar()
        self.result_conf_bar.setRange(0, 100)
        self.result_conf_bar.setValue(0)
        self.result_conf_bar.setTextVisible(False)

        # Finger pills (shown cleanly in finger counting / combined mode)
        self.finger_row_widget = QWidget()
        f_lay = QHBoxLayout(self.finger_row_widget)
        f_lay.setContentsMargins(0, 2, 0, 0)
        f_lay.setSpacing(6)
        self._finger_pills: dict[str, QLabel] = {}
        short_names = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "pinky": "Pinky"}
        for name in FINGER_NAMES:
            pill = QLabel(short_names[name])
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill.setFixedHeight(26)
            self._set_pill_state(pill, False)
            self._finger_pills[name] = pill
            f_lay.addWidget(pill)

        res_lay.addLayout(res_top)
        res_lay.addWidget(self.result_headline)
        res_lay.addLayout(conf_row)
        res_lay.addWidget(self.result_conf_bar)
        res_lay.addWidget(self.finger_row_widget)
        mid_row.addWidget(res_card, stretch=2)

        # Gesture Mode Selector Card
        mode_card = QFrame()
        mode_card.setObjectName("Card")
        mode_lay = QVBoxLayout(mode_card)
        mode_lay.setContentsMargins(16, 14, 16, 14)
        mode_lay.setSpacing(10)

        mode_top = QHBoxLayout()
        mode_title = QLabel("Gesture Mode")
        mode_title.setObjectName("SectionTitle")
        self.combine_chk = QCheckBox("Combine 1–5 & 6–7")
        self.combine_chk.setChecked(initial_mode == RecognitionMode.BOTH)
        self.combine_chk.toggled.connect(self._on_combine_toggled)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.setChecked(initial_mode == RecognitionMode.IDLE)
        self.pause_btn.setFixedHeight(26)
        self.pause_btn.clicked.connect(self._on_pause_clicked)

        mode_top.addWidget(mode_title)
        mode_top.addStretch()
        mode_top.addWidget(self.combine_chk)
        mode_top.addWidget(self.pause_btn)
        mode_lay.addLayout(mode_top)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(8)
        self._mode_cards: dict[RecognitionMode, QPushButton] = {}
        specs = [
            (RecognitionMode.FINGER_COUNT, "FINGER COUNTING\nONE to FIVE"),
            (RecognitionMode.SIX_SEVEN, "SIX SEVEN\nUp / down hand gesture"),
            (RecognitionMode.HUSS, "HUSS HUSS HUSS\nChest cross & uncross"),
            (RecognitionMode.ASL, "SIGN READER\nSignora A–Z"),
        ]
        for m, text in specs:
            btn = QPushButton(text)
            btn.setObjectName("ModeCard")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setMinimumHeight(62)
            btn.clicked.connect(lambda _c=False, mode=m: self._on_card_clicked(mode))
            self._mode_cards[m] = btn
            cards_row.addWidget(btn)
        mode_lay.addLayout(cards_row)
        mode_lay.addStretch()
        mid_row.addWidget(mode_card, stretch=3)

        root.addLayout(mid_row)

        # Compact Recent History Card (visible on Dashboard, hidden on Live Recognition)
        self.recent_card = QFrame()
        self.recent_card.setObjectName("Card")
        rec_lay = QVBoxLayout(self.recent_card)
        rec_lay.setContentsMargins(16, 12, 16, 12)
        rec_lay.setSpacing(8)

        rec_top = QHBoxLayout()
        rec_title = QLabel("Recent Recognitions")
        rec_title.setObjectName("SectionTitle")
        view_all_btn = QPushButton("View Full History")
        view_all_btn.setFixedHeight(26)
        view_all_btn.clicked.connect(self.open_full_history_clicked.emit)
        rec_top.addWidget(rec_title)
        rec_top.addStretch()
        rec_top.addWidget(view_all_btn)

        self.recent_table = QTableWidget(0, 4)
        self.recent_table.setHorizontalHeaderLabels(["Gesture", "Recognition Time", "Confidence", "Audio Status"])
        self.recent_table.verticalHeader().setVisible(False)
        self.recent_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.recent_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.recent_table.setMaximumHeight(135)
        self.recent_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        rec_lay.addLayout(rec_top)
        rec_lay.addWidget(self.recent_table)
        root.addWidget(self.recent_card)

        self.set_active_mode(initial_mode)

    def attach_camera_widget(self, camera_widget: QWidget) -> None:
        """Re-attach the shared CameraWidget when returning from ASL Reader."""
        if camera_widget.parent() is not self.camera_slot:
            self.camera_slot_layout.addWidget(camera_widget)
        camera_widget.show()

    def set_dashboard_mode(self, is_dashboard: bool) -> None:
        self._dashboard_mode = is_dashboard
        self.recent_card.setVisible(is_dashboard)

    def set_active_mode(self, mode: RecognitionMode) -> None:
        self.combine_chk.blockSignals(True)
        self.pause_btn.blockSignals(True)
        self.combine_chk.setChecked(mode == RecognitionMode.BOTH)
        self.pause_btn.setChecked(mode == RecognitionMode.IDLE)
        self.combine_chk.blockSignals(False)
        self.pause_btn.blockSignals(False)

        for m, btn in self._mode_cards.items():
            checked = (m == mode) or (mode == RecognitionMode.BOTH and m in (RecognitionMode.FINGER_COUNT, RecognitionMode.SIX_SEVEN))
            btn.setChecked(checked)

        self.finger_row_widget.setVisible(mode != RecognitionMode.HUSS)

    def _on_card_clicked(self, mode: RecognitionMode) -> None:
        self.set_active_mode(mode)
        self.mode_selected.emit(mode)

    def _on_combine_toggled(self, checked: bool) -> None:
        new_mode = RecognitionMode.BOTH if checked else RecognitionMode.FINGER_COUNT
        self.set_active_mode(new_mode)
        self.mode_selected.emit(new_mode)

    def _on_pause_clicked(self, checked: bool) -> None:
        new_mode = RecognitionMode.IDLE if checked else RecognitionMode.FINGER_COUNT
        self.set_active_mode(new_mode)
        self.mode_selected.emit(new_mode)

    def update_decision(self, decision: GestureDecision, mode: RecognitionMode, time_str: str | None = None) -> None:
        if decision.gesture_type == GestureType.HUSS:
            self.result_headline.setText("HUSS HUSS HUSS")
            self.result_headline.setStyleSheet(f"font-size: 26px; font-weight: 700; color: {PALETTE['primary_blue']};")
        elif decision.gesture_type == GestureType.SIX_SEVEN:
            self.result_headline.setText("SIX SEVEN")
            self.result_headline.setStyleSheet(f"font-size: 28px; font-weight: 700; color: {PALETTE['primary_blue']};")
        elif decision.gesture_type == GestureType.FINGER_COUNT and decision.label:
            self.result_headline.setText(decision.label)
            self.result_headline.setStyleSheet(f"font-size: 28px; font-weight: 700; color: {PALETTE['primary_blue']};")
        elif decision.status == DetectionStatus.CALIBRATING:
            self.result_headline.setText("Calibrating...")
            self.result_headline.setStyleSheet(f"font-size: 22px; font-weight: 600; color: {PALETTE['text_primary']};")
        else:
            self.result_headline.setText("Waiting for gesture...")
            self.result_headline.setStyleSheet(f"font-size: 22px; font-weight: 600; color: {PALETTE['text_secondary']};")

        if time_str:
            self.res_time_lbl.setText(f"Last detected: {time_str}")

        if mode == RecognitionMode.HUSS and decision.huss_analysis is not None:
            ha = decision.huss_analysis
            self.result_meta_lbl.setText(f"Status: {decision.status.value} • Cycles: {ha.cycles_completed} • {ha.reason}")
        else:
            fc_text = str(decision.finger_count) if decision.finger_count is not None else "—"
            self.result_meta_lbl.setText(f"Status: {decision.status.value} • Raised Fingers: {fc_text}")

        pct = int(round(max(0.0, min(1.0, decision.confidence)) * 100))
        self.result_conf_lbl.setText(f"Confidence: {pct}%")
        self.result_conf_bar.setValue(pct)

        for name, pill in self._finger_pills.items():
            self._set_pill_state(pill, bool(decision.finger_states.get(name, False)))

    def add_recent_row(self, gesture: str, time_str: str, confidence_str: str, audio_status: str) -> None:
        self.recent_table.insertRow(0)
        for col, val in enumerate((gesture, time_str, confidence_str, audio_status)):
            self.recent_table.setItem(0, col, QTableWidgetItem(val))
        while self.recent_table.rowCount() > 4:
            self.recent_table.removeRow(self.recent_table.rowCount() - 1)

    def clear_recent(self) -> None:
        self.recent_table.setRowCount(0)

    @staticmethod
    def _set_pill_state(pill: QLabel, active: bool) -> None:
        if active:
            pill.setStyleSheet(
                f"background-color: {PALETTE['light_blue']}; color: {PALETTE['primary_blue']}; "
                f"border: 1px solid {PALETTE['medium_blue']}; border-radius: 5px; font-weight: 600; font-size: 11px;"
            )
        else:
            pill.setStyleSheet(
                f"background-color: {PALETTE['bg_secondary']}; color: {PALETTE['text_secondary']}; "
                f"border: 1px solid {PALETTE['border']}; border-radius: 5px; font-weight: 500; font-size: 11px;"
            )


class GestureSettingsPage(QWidget):
    """Dedicated configuration page for camera, 1-5, 6-7 calibration/thresholds, and HUSS."""

    settings_applied = Signal(object)  # AppConfig
    calibrate_clicked = Signal()
    reset_calibration_clicked = Signal()

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self._config = AppConfig.from_dict(config.to_dict())

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(14)

        # Card 1: Camera & Finger Counting
        c1 = QFrame()
        c1.setObjectName("Card")
        f1 = QFormLayout(c1)
        f1.setContentsMargins(16, 14, 16, 14)
        f1.setSpacing(10)
        h1 = QLabel("Camera & Finger Counting (ONE to FIVE)")
        h1.setObjectName("CardHeading")
        f1.addRow(h1)

        self.mirror_chk = QCheckBox("Mirror webcam feed horizontally")
        self.mirror_chk.setChecked(self._config.camera.mirror_horizontal)
        f1.addRow("", self.mirror_chk)

        self.landmarks_chk = QCheckBox("Show hand and pose tracking landmarks")
        self.landmarks_chk.setChecked(self._config.camera.show_landmarks)
        f1.addRow("", self.landmarks_chk)

        self.det_conf = QDoubleSpinBox()
        self.det_conf.setRange(0.25, 0.95)
        self.det_conf.setSingleStep(0.05)
        self.det_conf.setValue(self._config.detection.min_hand_detection_confidence)
        f1.addRow("Hand Detection Confidence:", self.det_conf)

        self.stab_frames = QSpinBox()
        self.stab_frames.setRange(2, 15)
        self.stab_frames.setValue(self._config.detection.finger_stabilization_frames)
        f1.addRow("Finger Stabilization Frames:", self.stab_frames)
        layout.addWidget(c1)

        # Card 2: SIX SEVEN Motion & Calibration
        c2 = QFrame()
        c2.setObjectName("Card")
        f2 = QFormLayout(c2)
        f2.setContentsMargins(16, 14, 16, 14)
        f2.setSpacing(10)
        h2 = QLabel("SIX SEVEN Motion Detection & Calibration")
        h2.setObjectName("CardHeading")
        f2.addRow(h2)

        self.min_amp = QDoubleSpinBox()
        self.min_amp.setRange(0.18, 1.50)
        self.min_amp.setSingleStep(0.05)
        self.min_amp.setValue(self._config.motion.min_normalized_amplitude)
        f2.addRow("Min Bounce Amplitude (x palm):", self.min_amp)

        self.min_cycles = QSpinBox()
        self.min_cycles.setRange(2, 8)
        self.min_cycles.setValue(self._config.motion.min_oscillation_cycles)
        f2.addRow("Min Direction Swings:", self.min_cycles)

        self.motion_cooldown = QDoubleSpinBox()
        self.motion_cooldown.setRange(0.8, 8.0)
        self.motion_cooldown.setSingleStep(0.2)
        self.motion_cooldown.setValue(self._config.motion.cooldown_seconds)
        f2.addRow("Detection Cooldown (s):", self.motion_cooldown)

        self.two_hand_chk = QCheckBox("Enable two-hand 6-7 rhythm boost")
        self.two_hand_chk.setChecked(self._config.motion.two_hand_bonus_enabled)
        f2.addRow("", self.two_hand_chk)

        cal_row = QHBoxLayout()
        self.cal_status_lbl = QLabel("Profile: Calibrated" if self._config.motion.calibrated else "Profile: Default")
        self.cal_status_lbl.setObjectName("MutedText")
        self.calibrate_btn = QPushButton("Calibrate 6-7 Gesture")
        self.calibrate_btn.clicked.connect(self.calibrate_clicked.emit)
        self.reset_cal_btn = QPushButton("Reset Calibration")
        self.reset_cal_btn.clicked.connect(self.reset_calibration_clicked.emit)
        cal_row.addWidget(self.cal_status_lbl)
        cal_row.addStretch()
        cal_row.addWidget(self.calibrate_btn)
        cal_row.addWidget(self.reset_cal_btn)
        f2.addRow("Calibration:", cal_row)
        layout.addWidget(c2)

        # Card 3: HUSS HUSS HUSS Detector
        c3 = QFrame()
        c3.setObjectName("Card")
        f3 = QFormLayout(c3)
        f3.setContentsMargins(16, 14, 16, 14)
        f3.setSpacing(10)
        h3 = QLabel("HUSS HUSS HUSS Detection Thresholds")
        h3.setObjectName("CardHeading")
        f3.addRow(h3)

        self.huss_cycles = QSpinBox()
        self.huss_cycles.setRange(2, 6)
        self.huss_cycles.setValue(self._config.huss.min_cycles)
        f3.addRow("Min Cross-Uncross Cycles:", self.huss_cycles)

        self.huss_window = QDoubleSpinBox()
        self.huss_window.setRange(1.5, 6.0)
        self.huss_window.setSingleStep(0.2)
        self.huss_window.setValue(self._config.huss.window_seconds)
        f3.addRow("Sequence Window (s):", self.huss_window)

        self.huss_speed = QDoubleSpinBox()
        self.huss_speed.setRange(0.25, 3.0)
        self.huss_speed.setSingleStep(0.1)
        self.huss_speed.setValue(self._config.huss.min_uncross_speed)
        f3.addRow("Min Rapid Uncross Speed:", self.huss_speed)

        self.huss_conf = QDoubleSpinBox()
        self.huss_conf.setRange(0.35, 0.95)
        self.huss_conf.setSingleStep(0.05)
        self.huss_conf.setValue(self._config.huss.min_confidence)
        f3.addRow("Minimum Confidence:", self.huss_conf)

        self.huss_cooldown = QDoubleSpinBox()
        self.huss_cooldown.setRange(0.8, 10.0)
        self.huss_cooldown.setSingleStep(0.25)
        self.huss_cooldown.setValue(self._config.huss.cooldown_seconds)
        f3.addRow("Detector Cooldown (s):", self.huss_cooldown)
        layout.addWidget(c3)

        # Card 4: Multimodal & Privacy (Phase 9 & 11)
        c4 = QFrame()
        c4.setObjectName("Card")
        f4 = QFormLayout(c4)
        f4.setContentsMargins(16, 14, 16, 14)
        f4.setSpacing(10)
        h4 = QLabel("ASL Multimodal & Local Privacy")
        h4.setObjectName("CardHeading")
        f4.addRow(h4)

        self.multimodal_pose_chk = QCheckBox("Enable optional body pose cues in ASL mode (shoulder/wrist normalization)")
        self.multimodal_pose_chk.setChecked(self._config.asl.multimodal_pose_enabled)
        f4.addRow("", self.multimodal_pose_chk)

        self.multimodal_face_chk = QCheckBox("Reserve non-identifying facial expression hooks (no user ID / cloud telemetry)")
        self.multimodal_face_chk.setChecked(self._config.asl.multimodal_face_enabled)
        f4.addRow("", self.multimodal_face_chk)

        self.pers_blend_spin = QDoubleSpinBox()
        self.pers_blend_spin.setRange(0.10, 0.80)
        self.pers_blend_spin.setSingleStep(0.05)
        self.pers_blend_spin.setValue(self._config.asl.personalization_blend_weight)
        f4.addRow("Personalization Blend Weight:", self.pers_blend_spin)
        layout.addWidget(c4)

        # Action row
        actions = QHBoxLayout()
        actions.addStretch()
        self.save_btn = QPushButton("Save Gesture Settings")
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_btn.clicked.connect(self._apply)
        actions.addWidget(self.save_btn)
        layout.addLayout(actions)
        layout.addStretch()

        scroll.setWidget(body)
        outer.addWidget(scroll)

    def sync_from_config(self, config: AppConfig) -> None:
        self._config = AppConfig.from_dict(config.to_dict())
        self.mirror_chk.setChecked(config.camera.mirror_horizontal)
        self.landmarks_chk.setChecked(config.camera.show_landmarks)
        self.det_conf.setValue(config.detection.min_hand_detection_confidence)
        self.stab_frames.setValue(config.detection.finger_stabilization_frames)
        self.min_amp.setValue(config.motion.min_normalized_amplitude)
        self.min_cycles.setValue(config.motion.min_oscillation_cycles)
        self.motion_cooldown.setValue(config.motion.cooldown_seconds)
        self.two_hand_chk.setChecked(config.motion.two_hand_bonus_enabled)
        self.cal_status_lbl.setText("Profile: Calibrated" if config.motion.calibrated else "Profile: Default")
        self.huss_cycles.setValue(config.huss.min_cycles)
        self.huss_window.setValue(config.huss.window_seconds)
        self.huss_speed.setValue(config.huss.min_uncross_speed)
        self.huss_conf.setValue(config.huss.min_confidence)
        self.huss_cooldown.setValue(config.huss.cooldown_seconds)
        self.multimodal_pose_chk.setChecked(config.asl.multimodal_pose_enabled)
        self.multimodal_face_chk.setChecked(config.asl.multimodal_face_enabled)
        self.pers_blend_spin.setValue(config.asl.personalization_blend_weight)

    def _apply(self) -> None:
        self._config.camera.mirror_horizontal = self.mirror_chk.isChecked()
        self._config.camera.show_landmarks = self.landmarks_chk.isChecked()
        self._config.detection.min_hand_detection_confidence = float(self.det_conf.value())
        self._config.detection.finger_stabilization_frames = int(self.stab_frames.value())
        self._config.motion.min_normalized_amplitude = float(self.min_amp.value())
        self._config.motion.min_oscillation_cycles = int(self.min_cycles.value())
        self._config.motion.cooldown_seconds = float(self.motion_cooldown.value())
        self._config.motion.two_hand_bonus_enabled = self.two_hand_chk.isChecked()
        self._config.huss.min_cycles = int(self.huss_cycles.value())
        self._config.huss.window_seconds = float(self.huss_window.value())
        self._config.huss.min_uncross_speed = float(self.huss_speed.value())
        self._config.huss.min_confidence = float(self.huss_conf.value())
        self._config.huss.cooldown_seconds = float(self.huss_cooldown.value())
        self._config.asl.multimodal_pose_enabled = self.multimodal_pose_chk.isChecked()
        self._config.asl.multimodal_face_enabled = self.multimodal_face_chk.isChecked()
        self._config.asl.personalization_blend_weight = float(self.pers_blend_spin.value())
        self.settings_applied.emit(AppConfig.from_dict(self._config.to_dict()))


class AudioSettingsPage(QWidget):
    """Dedicated audio configuration page for Finger TTS, SIX SEVEN clip, and HUSS clip."""

    speech_changed = Signal()
    meme_audio_changed = Signal()
    huss_audio_changed = Signal()
    test_speech_clicked = Signal()
    test_meme_clicked = Signal()
    select_meme_file_clicked = Signal()
    test_huss_clicked = Signal()
    select_huss_file_clicked = Signal()

    def __init__(self, config: AppConfig, voices: list[str], parent=None) -> None:
        super().__init__(parent)
        self._config = config

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(14)

        # Card 1: Finger Counting Speech (ONE to FIVE)
        tts_card = QFrame()
        tts_card.setObjectName("Card")
        tts_form = QFormLayout(tts_card)
        tts_form.setContentsMargins(16, 14, 16, 14)
        tts_form.setSpacing(10)

        tts_hdr = QHBoxLayout()
        tts_title = QLabel("Finger Counting Speech (ONE to FIVE)")
        tts_title.setObjectName("CardHeading")
        self.tts_enabled = QCheckBox("Enable Speech")
        self.tts_enabled.setChecked(config.speech.enabled)
        self.tts_enabled.toggled.connect(self._emit_speech)
        tts_hdr.addWidget(tts_title)
        tts_hdr.addStretch()
        tts_hdr.addWidget(self.tts_enabled)
        tts_form.addRow(tts_hdr)

        self.voice_combo = QComboBox()
        self.voice_combo.addItems(voices)
        vidx = self.voice_combo.findText(config.speech.voice)
        if vidx >= 0:
            self.voice_combo.setCurrentIndex(vidx)
        self.voice_combo.currentTextChanged.connect(self._emit_speech)
        tts_form.addRow("Speech Voice:", self.voice_combo)

        self.rate_spin = QSpinBox()
        self.rate_spin.setRange(120, 300)
        self.rate_spin.setSingleStep(10)
        self.rate_spin.setValue(config.speech.rate_wpm)
        self.rate_spin.valueChanged.connect(self._emit_speech)
        tts_form.addRow("Speech Speed (WPM):", self.rate_spin)

        tts_vol_row = QHBoxLayout()
        self.tts_vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.tts_vol_slider.setRange(10, 100)
        self.tts_vol_slider.setValue(int(round(config.speech.volume * 100)))
        self.tts_vol_slider.valueChanged.connect(self._on_tts_vol)
        self.tts_vol_lbl = QLabel(f"{self.tts_vol_slider.value()}%")
        self.tts_vol_lbl.setFixedWidth(40)
        tts_vol_row.addWidget(self.tts_vol_slider)
        tts_vol_row.addWidget(self.tts_vol_lbl)
        tts_form.addRow("Volume:", tts_vol_row)

        self.tts_cooldown = QDoubleSpinBox()
        self.tts_cooldown.setRange(0.3, 10.0)
        self.tts_cooldown.setSingleStep(0.25)
        self.tts_cooldown.setValue(config.speech.cooldown_seconds)
        self.tts_cooldown.valueChanged.connect(self._emit_speech)
        tts_form.addRow("Repeat Cooldown (s):", self.tts_cooldown)

        tts_test_row = QHBoxLayout()
        self.tts_status_lbl = QLabel("macOS Offline Speech Ready")
        self.tts_status_lbl.setObjectName("MutedText")
        self.test_tts_btn = QPushButton("Test Speech")
        self.test_tts_btn.clicked.connect(self.test_speech_clicked.emit)
        tts_test_row.addWidget(self.tts_status_lbl)
        tts_test_row.addStretch()
        tts_test_row.addWidget(self.test_tts_btn)
        tts_form.addRow("", tts_test_row)
        layout.addWidget(tts_card)

        # Card 2: SIX SEVEN Audio
        m_card = QFrame()
        m_card.setObjectName("Card")
        m_form = QFormLayout(m_card)
        m_form.setContentsMargins(16, 14, 16, 14)
        m_form.setSpacing(10)

        m_hdr = QHBoxLayout()
        m_title = QLabel("SIX SEVEN Audio Clip")
        m_title.setObjectName("CardHeading")
        self.meme_enabled = QCheckBox("Enable Audio")
        self.meme_enabled.setChecked(config.meme_audio.enabled)
        self.meme_enabled.toggled.connect(self._emit_meme)
        m_hdr.addWidget(m_title)
        m_hdr.addStretch()
        m_hdr.addWidget(self.meme_enabled)
        m_form.addRow(m_hdr)

        self.meme_file_status = QLabel("Checking assets/audio/six_seven.mp3...")
        self.meme_file_status.setWordWrap(True)
        m_form.addRow("Local Audio File:", self.meme_file_status)

        m_vol_row = QHBoxLayout()
        self.meme_vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.meme_vol_slider.setRange(10, 100)
        self.meme_vol_slider.setValue(int(round(config.meme_audio.volume * 100)))
        self.meme_vol_slider.valueChanged.connect(self._on_meme_vol)
        self.meme_vol_lbl = QLabel(f"{self.meme_vol_slider.value()}%")
        self.meme_vol_lbl.setFixedWidth(40)
        m_vol_row.addWidget(self.meme_vol_slider)
        m_vol_row.addWidget(self.meme_vol_lbl)
        m_form.addRow("Volume:", m_vol_row)

        self.meme_cooldown = QDoubleSpinBox()
        self.meme_cooldown.setRange(0.2, 15.0)
        self.meme_cooldown.setSingleStep(0.25)
        self.meme_cooldown.setValue(config.meme_audio.cooldown_seconds)
        self.meme_cooldown.valueChanged.connect(self._emit_meme)
        m_form.addRow("Post-Playback Cooldown (s):", self.meme_cooldown)

        m_btn_row = QHBoxLayout()
        self.test_meme_btn = QPushButton("Test Audio")
        self.test_meme_btn.setObjectName("PrimaryButton")
        self.test_meme_btn.clicked.connect(self.test_meme_clicked.emit)
        self.select_meme_btn = QPushButton("Select Audio File...")
        self.select_meme_btn.clicked.connect(self.select_meme_file_clicked.emit)
        m_btn_row.addWidget(self.test_meme_btn)
        m_btn_row.addWidget(self.select_meme_btn)
        m_btn_row.addStretch()
        m_form.addRow("", m_btn_row)
        layout.addWidget(m_card)

        # Card 3: HUSS HUSS HUSS Audio
        h_card = QFrame()
        h_card.setObjectName("Card")
        h_form = QFormLayout(h_card)
        h_form.setContentsMargins(16, 14, 16, 14)
        h_form.setSpacing(10)

        h_hdr = QHBoxLayout()
        h_title = QLabel("HUSS HUSS HUSS Audio Clip")
        h_title.setObjectName("CardHeading")
        self.huss_enabled = QCheckBox("Enable Audio")
        self.huss_enabled.setChecked(config.huss_audio.enabled)
        self.huss_enabled.toggled.connect(self._emit_huss)
        h_hdr.addWidget(h_title)
        h_hdr.addStretch()
        h_hdr.addWidget(self.huss_enabled)
        h_form.addRow(h_hdr)

        self.huss_file_status = QLabel("Checking assets/audio/huss_huss_huss.mp3...")
        self.huss_file_status.setWordWrap(True)
        h_form.addRow("Local Audio File:", self.huss_file_status)

        h_vol_row = QHBoxLayout()
        self.huss_vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.huss_vol_slider.setRange(10, 100)
        self.huss_vol_slider.setValue(int(round(config.huss_audio.volume * 100)))
        self.huss_vol_slider.valueChanged.connect(self._on_huss_vol)
        self.huss_vol_lbl = QLabel(f"{self.huss_vol_slider.value()}%")
        self.huss_vol_lbl.setFixedWidth(40)
        h_vol_row.addWidget(self.huss_vol_slider)
        h_vol_row.addWidget(self.huss_vol_lbl)
        h_form.addRow("Volume:", h_vol_row)

        self.huss_cooldown = QDoubleSpinBox()
        self.huss_cooldown.setRange(0.2, 15.0)
        self.huss_cooldown.setSingleStep(0.25)
        self.huss_cooldown.setValue(config.huss_audio.cooldown_seconds)
        self.huss_cooldown.valueChanged.connect(self._emit_huss)
        h_form.addRow("Post-Playback Cooldown (s):", self.huss_cooldown)

        h_btn_row = QHBoxLayout()
        self.test_huss_btn = QPushButton("Test Audio")
        self.test_huss_btn.setObjectName("PrimaryButton")
        self.test_huss_btn.clicked.connect(self.test_huss_clicked.emit)
        self.select_huss_btn = QPushButton("Select Audio File...")
        self.select_huss_btn.clicked.connect(self.select_huss_file_clicked.emit)
        h_btn_row.addWidget(self.test_huss_btn)
        h_btn_row.addWidget(self.select_huss_btn)
        h_btn_row.addStretch()
        h_form.addRow("", h_btn_row)
        layout.addWidget(h_card)

        layout.addStretch()
        scroll.setWidget(body)
        outer.addWidget(scroll)

    def _on_tts_vol(self, val: int) -> None:
        self.tts_vol_lbl.setText(f"{val}%")
        self._emit_speech()

    def _on_meme_vol(self, val: int) -> None:
        self.meme_vol_lbl.setText(f"{val}%")
        self._emit_meme()

    def _on_huss_vol(self, val: int) -> None:
        self.huss_vol_lbl.setText(f"{val}%")
        self._emit_huss()

    def _emit_speech(self) -> None:
        self._config.speech.enabled = self.tts_enabled.isChecked()
        self._config.speech.voice = self.voice_combo.currentText()
        self._config.speech.rate_wpm = int(self.rate_spin.value())
        self._config.speech.volume = self.tts_vol_slider.value() / 100.0
        self._config.speech.cooldown_seconds = float(self.tts_cooldown.value())
        self.speech_changed.emit()

    def _emit_meme(self) -> None:
        self._config.meme_audio.enabled = self.meme_enabled.isChecked()
        self._config.meme_audio.volume = self.meme_vol_slider.value() / 100.0
        self._config.meme_audio.cooldown_seconds = float(self.meme_cooldown.value())
        self.meme_audio_changed.emit()

    def _emit_huss(self) -> None:
        self._config.huss_audio.enabled = self.huss_enabled.isChecked()
        self._config.huss_audio.volume = self.huss_vol_slider.value() / 100.0
        self._config.huss_audio.cooldown_seconds = float(self.huss_cooldown.value())
        self.huss_audio_changed.emit()

    def set_speech_status(self, text: str | None) -> None:
        self.tts_status_lbl.setText(f"Speaking: \"{text}\"" if text else "macOS Offline Speech Ready")

    def set_meme_file_status(self, ok: bool, message: str) -> None:
        color = PALETTE["success"] if ok else PALETTE["error"]
        self.meme_file_status.setText(message)
        self.meme_file_status.setStyleSheet(f"color: {color}; font-weight: 600;")

    def set_huss_file_status(self, ok: bool, message: str) -> None:
        color = PALETTE["success"] if ok else PALETTE["error"]
        self.huss_file_status.setText(message)
        self.huss_file_status.setStyleSheet(f"color: {color}; font-weight: 600;")


class HistoryPage(QWidget):
    """Full recognition history table with clear confirmation and empty state."""

    history_cleared = Signal()

    def __init__(self, max_items: int = 50, parent=None) -> None:
        super().__init__(parent)
        self._max_items = max(10, max_items)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(12)

        card = QFrame()
        card.setObjectName("Card")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(16, 14, 16, 14)
        c_lay.setSpacing(10)

        top = QHBoxLayout()
        self.count_lbl = QLabel("0 recognition events recorded")
        self.count_lbl.setObjectName("MutedText")
        self.clear_btn = QPushButton("Clear History")
        self.clear_btn.setObjectName("DangerButton")
        self.clear_btn.setEnabled(False)
        self.clear_btn.clicked.connect(self._on_clear_clicked)
        top.addWidget(self.count_lbl)
        top.addStretch()
        top.addWidget(self.clear_btn)
        c_lay.addLayout(top)

        self.empty_lbl = QLabel(
            "No gestures recorded yet.\nStart the camera on the Dashboard to log recognitions here."
        )
        self.empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; padding: 36px;")

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Gesture", "Recognition Time", "Confidence", "Audio Status"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setVisible(False)

        c_lay.addWidget(self.empty_lbl)
        c_lay.addWidget(self.table, stretch=1)
        layout.addWidget(card, stretch=1)

    def add_event(self, gesture: str, time_str: str, confidence_str: str, audio_status: str) -> None:
        self.table.insertRow(0)
        for col, val in enumerate((gesture, time_str, confidence_str, audio_status)):
            self.table.setItem(0, col, QTableWidgetItem(val))
        while self.table.rowCount() > self._max_items:
            self.table.removeRow(self.table.rowCount() - 1)
        self._sync_state()

    def clear_entries(self) -> None:
        self.table.setRowCount(0)
        self._sync_state()

    def _on_clear_clicked(self) -> None:
        if self.table.rowCount() == 0:
            return
        ans = QMessageBox.question(
            self,
            "Clear Recognition History",
            "Remove all recorded recognition events from this session?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.clear_entries()
            self.history_cleared.emit()

    def _sync_state(self) -> None:
        n = self.table.rowCount()
        self.empty_lbl.setVisible(n == 0)
        self.table.setVisible(n > 0)
        self.clear_btn.setEnabled(n > 0)
        self.count_lbl.setText(f"{n} recognition event{'s' if n != 1 else ''} recorded")


class AboutPage(QWidget):
    """Clean utility overview and offline privacy information."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(14)

        card1 = QFrame()
        card1.setObjectName("Card")
        c1_lay = QVBoxLayout(card1)
        c1_lay.setContentsMargins(18, 16, 18, 16)
        c1_lay.setSpacing(8)
        t1 = QLabel("Signora — Sign. Understand. Communicate.")
        t1.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {PALETTE['text_primary']};")
        b1 = QLabel(
            "An AI-powered sign language learning and communication assistant that helps people "
            "recognize American Sign Language (ASL) hand signs, practice fingerspelling, build words, "
            "and communicate through text and speech.\n\n"
            "All camera frames, hand tracking, sign recognition, and speech stay private and offline on your Mac."
        )
        b1.setWordWrap(True)
        b1.setStyleSheet(f"color: {PALETTE['text_secondary']}; line-height: 1.45;")
        c1_lay.addWidget(t1)
        c1_lay.addWidget(b1)
        layout.addWidget(card1)

        card2 = QFrame()
        card2.setObjectName("Card")
        c2_lay = QVBoxLayout(card2)
        c2_lay.setContentsMargins(18, 16, 18, 16)
        c2_lay.setSpacing(8)
        t2 = QLabel("Signora Features & Optional Modes")
        t2.setObjectName("CardHeading")
        b2 = QLabel(
            "• Sign Reader: Real-time ASL alphabet recognition with word builder and spoken voice.\n"
            "• Practice: Guided A–Z learning with encouraging feedback and progress tracking.\n"
            "• My Words: Manage and save useful words for quick communication.\n"
            "• Optional Extra Modes (Advanced): Finger Counting (1–5) and custom motion clip detectors."
        )
        b2.setWordWrap(True)
        b2.setStyleSheet(f"color: {PALETTE['text_primary']}; line-height: 1.5;")
        c2_lay.addWidget(t2)
        c2_lay.addWidget(b2)
        layout.addWidget(card2)
        layout.addStretch()
