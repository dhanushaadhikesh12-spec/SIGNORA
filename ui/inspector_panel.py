"""Right-side live status inspector panel (auto-collapses on narrow windows)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
)

from ui.styles import PALETTE


class InspectorPanel(QFrame):
    """Displays Active Gesture, Detection Confidence, Camera Status, and Audio Playback Status."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("InspectorPanel")
        self.setFixedWidth(268)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        heading = QLabel("Live Status")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)

        # 1. Active Gesture Card
        g_card = QFrame()
        g_card.setObjectName("SubCard")
        g_lay = QVBoxLayout(g_card)
        g_lay.setContentsMargins(12, 10, 12, 10)
        g_lay.setSpacing(4)
        g_lbl = QLabel("Active Gesture")
        g_lbl.setObjectName("MutedText")
        self.gesture_value = QLabel("Waiting...")
        self.gesture_value.setWordWrap(True)
        self.gesture_value.setStyleSheet(
            f"font-size: 16px; font-weight: 700; color: {PALETTE['primary_blue']};"
        )
        self.mode_value = QLabel("Mode: —")
        self.mode_value.setObjectName("MutedText")
        g_lay.addWidget(g_lbl)
        g_lay.addWidget(self.gesture_value)
        g_lay.addWidget(self.mode_value)
        layout.addWidget(g_card)

        # 2. Detection Confidence Card
        c_card = QFrame()
        c_card.setObjectName("SubCard")
        c_lay = QVBoxLayout(c_card)
        c_lay.setContentsMargins(12, 10, 12, 10)
        c_lay.setSpacing(6)
        c_row = QHBoxLayout()
        c_lbl = QLabel("Detection Confidence")
        c_lbl.setObjectName("MutedText")
        self.conf_value = QLabel("0%")
        self.conf_value.setStyleSheet(
            f"font-size: 13px; font-weight: 700; color: {PALETTE['text_primary']};"
        )
        c_row.addWidget(c_lbl)
        c_row.addStretch()
        c_row.addWidget(self.conf_value)
        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setTextVisible(False)
        c_lay.addLayout(c_row)
        c_lay.addWidget(self.conf_bar)
        layout.addWidget(c_card)

        # 3. Camera Status Card
        cam_card = QFrame()
        cam_card.setObjectName("SubCard")
        cam_lay = QVBoxLayout(cam_card)
        cam_lay.setContentsMargins(12, 10, 12, 10)
        cam_lay.setSpacing(4)
        cam_lbl = QLabel("Camera Status")
        cam_lbl.setObjectName("MutedText")
        self.camera_status_value = QLabel("Disconnected")
        self.camera_status_value.setStyleSheet(
            f"font-size: 13px; font-weight: 600; color: {PALETTE['text_primary']};"
        )
        self.fps_value = QLabel("FPS: —")
        self.fps_value.setObjectName("MutedText")
        cam_lay.addWidget(cam_lbl)
        cam_lay.addWidget(self.camera_status_value)
        cam_lay.addWidget(self.fps_value)
        layout.addWidget(cam_card)

        # 4. Audio Playback Status Card
        aud_card = QFrame()
        aud_card.setObjectName("SubCard")
        aud_lay = QVBoxLayout(aud_card)
        aud_lay.setContentsMargins(12, 10, 12, 10)
        aud_lay.setSpacing(5)
        aud_lbl = QLabel("Audio Playback Status")
        aud_lbl.setObjectName("MutedText")
        self.audio_status_value = QLabel("Idle")
        self.audio_status_value.setWordWrap(True)
        self.audio_status_value.setStyleSheet(
            f"font-size: 13px; font-weight: 600; color: {PALETTE['text_primary']};"
        )
        self.six_seven_file_lbl = QLabel("6-7 Clip: Checking...")
        self.six_seven_file_lbl.setObjectName("MutedText")
        self.huss_file_lbl = QLabel("HUSS Clip: Checking...")
        self.huss_file_lbl.setObjectName("MutedText")
        aud_lay.addWidget(aud_lbl)
        aud_lay.addWidget(self.audio_status_value)
        aud_lay.addWidget(self.six_seven_file_lbl)
        aud_lay.addWidget(self.huss_file_lbl)
        layout.addWidget(aud_card)

        layout.addStretch()

    def set_gesture(self, label: str, mode_text: str, confidence: float) -> None:
        self.gesture_value.setText(label or "Waiting...")
        self.mode_value.setText(f"Mode: {mode_text}")
        pct = int(round(max(0.0, min(1.0, confidence)) * 100))
        self.conf_value.setText(f"{pct}%")
        self.conf_bar.setValue(pct)

    def set_camera_status(self, text: str, fps: float | None = None, is_error: bool = False, is_ok: bool = False) -> None:
        color = PALETTE["error"] if is_error else (PALETTE["success"] if is_ok else PALETTE["text_primary"])
        self.camera_status_value.setText(text)
        self.camera_status_value.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {color};")
        self.fps_value.setText(f"FPS: {fps:0.1f}" if fps is not None and fps > 0 else "FPS: —")

    def set_audio_status(self, text: str, is_error: bool = False, is_active: bool = False) -> None:
        color = PALETTE["error"] if is_error else (PALETTE["primary_blue"] if is_active else PALETTE["text_primary"])
        self.audio_status_value.setText(text)
        self.audio_status_value.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {color};")

    def set_clip_readiness(self, six_seven_ok: bool, huss_ok: bool) -> None:
        self.six_seven_file_lbl.setText(
            "6-7 Clip: Ready" if six_seven_ok else "6-7 Clip: Missing (six_seven.mp3)"
        )
        self.six_seven_file_lbl.setStyleSheet(
            f"font-size: 12px; color: {PALETTE['success'] if six_seven_ok else PALETTE['error']};"
        )
        self.huss_file_lbl.setText(
            "HUSS Clip: Ready" if huss_ok else "HUSS Clip: Missing (huss_huss_huss.mp3)"
        )
        self.huss_file_lbl.setStyleSheet(
            f"font-size: 12px; color: {PALETTE['success'] if huss_ok else PALETTE['error']};"
        )
