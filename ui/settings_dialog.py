"""Advanced settings dialog for detection, 6-7 motion thresholds, and voice options."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
)

from app.config import AppConfig
from ui.styles import PALETTE


class SettingsDialog(QDialog):
    """Allows fine-tuning CV confidence, motion thresholds, and voice parameters."""

    def __init__(self, config: AppConfig, voices: list[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("SIX SEVEN — Settings")
        self.setMinimumWidth(430)
        self._config = AppConfig.from_dict(config.to_dict())

        root = QVBoxLayout(self)
        root.setSpacing(14)

        form = QFormLayout()
        form.setSpacing(10)

        # Camera
        self.mirror_chk = QCheckBox("Mirror webcam horizontally")
        self.mirror_chk.setChecked(self._config.camera.mirror_horizontal)
        form.addRow(self._section("Camera"), self.mirror_chk)

        # Detection
        self.det_conf = QDoubleSpinBox()
        self.det_conf.setRange(0.25, 0.95)
        self.det_conf.setSingleStep(0.05)
        self.det_conf.setValue(self._config.detection.min_hand_detection_confidence)
        form.addRow("Hand Detection Confidence:", self.det_conf)

        self.stab_frames = QSpinBox()
        self.stab_frames.setRange(2, 15)
        self.stab_frames.setValue(self._config.detection.finger_stabilization_frames)
        form.addRow("Finger Stabilization Frames:", self.stab_frames)

        # 6-7 Motion
        form.addRow(self._section("6-7 Motion Detector"))
        self.min_amp = QDoubleSpinBox()
        self.min_amp.setRange(0.18, 1.50)
        self.min_amp.setSingleStep(0.05)
        self.min_amp.setValue(self._config.motion.min_normalized_amplitude)
        form.addRow("Min Bounce Amplitude (x palm):", self.min_amp)

        self.min_cycles = QSpinBox()
        self.min_cycles.setRange(2, 8)
        self.min_cycles.setValue(self._config.motion.min_oscillation_cycles)
        form.addRow("Min Direction Swings:", self.min_cycles)

        self.motion_cooldown = QDoubleSpinBox()
        self.motion_cooldown.setRange(0.8, 8.0)
        self.motion_cooldown.setSingleStep(0.2)
        self.motion_cooldown.setValue(self._config.motion.cooldown_seconds)
        form.addRow("6-7 Cooldown (s):", self.motion_cooldown)

        self.two_hand_chk = QCheckBox("Enable two-hand 6-7 rhythm boost (Mode C)")
        self.two_hand_chk.setChecked(self._config.motion.two_hand_bonus_enabled)
        form.addRow("", self.two_hand_chk)

        # Speech & Audio
        form.addRow(self._section("Voice & 6-7 Audio"))
        self.rate_spin = QSpinBox()
        self.rate_spin.setRange(120, 300)
        self.rate_spin.setSingleStep(10)
        self.rate_spin.setValue(self._config.speech.rate_wpm)
        form.addRow("Finger TTS Rate (WPM):", self.rate_spin)

        self.meme_audio_cooldown = QDoubleSpinBox()
        self.meme_audio_cooldown.setRange(0.2, 15.0)
        self.meme_audio_cooldown.setSingleStep(0.25)
        self.meme_audio_cooldown.setValue(self._config.meme_audio.cooldown_seconds)
        form.addRow("6-7 Post-Audio Cooldown (s):", self.meme_audio_cooldown)

        self.audio_path_lbl = QLabel(self._config.meme_audio.file_path)
        self.audio_path_lbl.setWordWrap(True)
        self.audio_path_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 11px;")
        form.addRow("6-7 Audio File:", self.audio_path_lbl)

        root.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    @staticmethod
    def _section(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(f"color: {PALETTE['electric_blue']}; font-weight: 700;")
        return lbl

    def result_config(self) -> AppConfig:
        """Return updated AppConfig when dialog is accepted."""
        self._config.camera.mirror_horizontal = self.mirror_chk.isChecked()
        self._config.detection.min_hand_detection_confidence = float(self.det_conf.value())
        self._config.detection.finger_stabilization_frames = int(self.stab_frames.value())
        self._config.motion.min_normalized_amplitude = float(self.min_amp.value())
        self._config.motion.min_oscillation_cycles = int(self.min_cycles.value())
        self._config.motion.cooldown_seconds = float(self.motion_cooldown.value())
        self._config.motion.two_hand_bonus_enabled = self.two_hand_chk.isChecked()
        self._config.speech.rate_wpm = int(self.rate_spin.value())
        self._config.meme_audio.cooldown_seconds = float(self.meme_audio_cooldown.value())
        return self._config
