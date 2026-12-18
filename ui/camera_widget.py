"""Clean rectangular webcam preview widget with camera selector and status controls."""

from __future__ import annotations

from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from ui.styles import PALETTE


class _VideoCanvas(QWidget):
    """Minimal, crisp QPainter canvas for live camera frames with subtle 6px corner radius."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 320)
        self._frame: QImage | None = None

    def set_frame(self, image: QImage) -> None:
        self._frame = image
        self.update()

    def clear_frame(self) -> None:
        self._frame = None
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 6, 6)
        painter.setClipPath(clip)
        painter.fillRect(rect, QColor(PALETTE["bg_secondary"]))

        if self._frame is not None and not self._frame.isNull():
            scaled = self._frame.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (self.width() - scaled.width()) / 2.0
            y = (self.height() - scaled.height()) / 2.0
            painter.drawImage(QRectF(x, y, scaled.width(), scaled.height()), scaled)

        painter.setClipping(False)
        painter.setPen(QPen(QColor(PALETTE["border"]), 1.0))
        painter.drawRoundedRect(rect, 6, 6)
        painter.end()


class CameraWidget(QFrame):
    """White card hosting the webcam toolbar, rectangular preview, and unavailable/empty state."""

    start_camera_clicked = Signal()
    stop_camera_clicked = Signal()
    restart_camera_clicked = Signal()
    camera_selected = Signal(int)
    show_landmarks_toggled = Signal(bool)

    def __init__(
        self,
        cameras: list[tuple[int, str]],
        selected_device: int = 0,
        show_landmarks: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._is_running = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 14)
        outer.setSpacing(10)

        # Clean top camera toolbar
        toolbar = QHBoxLayout()
        toolbar.setSpacing(10)

        self._status_dot = QLabel("●")
        self._status_dot.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 11px;")
        self._status_lbl = QLabel("Camera Off")
        self._status_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-weight: 600; font-size: 12px;")

        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(160)
        self.set_cameras(cameras, selected_device)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_combo_changed)

        self.landmarks_chk = QCheckBox("Show Hand Outline")
        self.landmarks_chk.setChecked(show_landmarks)
        self.landmarks_chk.toggled.connect(self.show_landmarks_toggled.emit)

        self.restart_btn = QPushButton("Restart")
        self.restart_btn.setToolTip("Restart camera connection")
        self.restart_btn.clicked.connect(self.restart_camera_clicked.emit)
        self.restart_btn.setVisible(False)

        self.toggle_btn = QPushButton("Turn Camera On")
        self.toggle_btn.setObjectName("PrimaryButton")
        self.toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_btn.clicked.connect(self._on_toggle_clicked)

        toolbar.addWidget(self._status_dot)
        toolbar.addWidget(self._status_lbl)
        toolbar.addStretch()
        toolbar.addWidget(self.camera_combo)
        toolbar.addWidget(self.landmarks_chk)
        toolbar.addWidget(self.restart_btn)
        toolbar.addWidget(self.toggle_btn)
        outer.addLayout(toolbar)

        # Calibration inline bar (hidden except during active calibration)
        self.cal_bar = QFrame()
        self.cal_bar.setObjectName("SubCard")
        cal_layout = QHBoxLayout(self.cal_bar)
        cal_layout.setContentsMargins(10, 6, 10, 6)
        cal_layout.setSpacing(10)
        self.cal_hint_lbl = QLabel("Calibrating 6-7 motion...")
        self.cal_hint_lbl.setStyleSheet(f"color: {PALETTE['primary_blue']}; font-weight: 600; font-size: 12px;")
        self.cal_progress = QProgressBar()
        self.cal_progress.setRange(0, 100)
        self.cal_progress.setFixedWidth(160)
        self.cal_progress.setTextVisible(False)
        cal_layout.addWidget(self.cal_hint_lbl, stretch=1)
        cal_layout.addWidget(self.cal_progress)
        self.cal_bar.setVisible(False)
        outer.addWidget(self.cal_bar)

        # Preview area stack (Page 0: Ready / Unavailable message; Page 1: Live video)
        preview_host = QWidget()
        preview_host.setStyleSheet("background: transparent;")
        self._stack = QStackedLayout(preview_host)
        self._stack.setContentsMargins(0, 0, 0, 0)

        empty_card = QFrame()
        empty_card.setStyleSheet(
            f"background-color: {PALETTE['bg_secondary']}; border: 1px solid {PALETTE['border']}; border-radius: 6px;"
        )
        empty_layout = QVBoxLayout(empty_card)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.setSpacing(10)

        self.empty_title = QLabel("Camera is off")
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_title.setStyleSheet(f"font-size: 16px; font-weight: 600; color: {PALETTE['text_primary']}; border: none;")

        self.empty_desc = QLabel(
            "Turn on your camera so Signora can see your hand signs.\n"
            "Everything stays private on your Mac."
        )
        self.empty_desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_desc.setWordWrap(True)
        self.empty_desc.setStyleSheet(f"font-size: 13px; color: {PALETTE['text_secondary']}; border: none;")

        self.empty_cta = QPushButton("Turn Camera On")
        self.empty_cta.setObjectName("PrimaryButton")
        self.empty_cta.setMinimumWidth(150)
        self.empty_cta.setCursor(Qt.CursorShape.PointingHandCursor)
        self.empty_cta.clicked.connect(self.start_camera_clicked.emit)

        empty_layout.addWidget(self.empty_title)
        empty_layout.addWidget(self.empty_desc)
        empty_layout.addSpacing(4)
        empty_layout.addWidget(self.empty_cta, alignment=Qt.AlignmentFlag.AlignCenter)

        self.canvas = _VideoCanvas()
        self._stack.addWidget(empty_card)
        self._stack.addWidget(self.canvas)
        self._stack.setCurrentIndex(0)

        outer.addWidget(preview_host, stretch=1)

    def set_cameras(self, cameras: list[tuple[int, str]], selected_device: int = 0) -> None:
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for dev_idx, name in cameras:
            self.camera_combo.addItem(name, dev_idx)
        idx = self.camera_combo.findData(selected_device)
        if idx >= 0:
            self.camera_combo.setCurrentIndex(idx)
        self.camera_combo.setEnabled(len(cameras) > 1 or not self._is_running)
        self.camera_combo.blockSignals(False)

    def _on_camera_combo_changed(self) -> None:
        dev = self.camera_combo.currentData()
        if dev is not None:
            self.camera_selected.emit(int(dev))

    def _on_toggle_clicked(self) -> None:
        if self._is_running:
            self.stop_camera_clicked.emit()
        else:
            self.start_camera_clicked.emit()

    def set_camera_running(self, running: bool, status_text: str | None = None) -> None:
        self._is_running = running
        self.camera_combo.setEnabled(not running)
        self.restart_btn.setVisible(running)
        if running:
            self.toggle_btn.setText("Turn Camera Off")
            self.toggle_btn.setObjectName("DangerButton")
            self._status_dot.setStyleSheet(f"color: {PALETTE['success']}; font-size: 11px;")
            self._status_lbl.setText(status_text or "Camera ready")
            self._status_lbl.setStyleSheet(f"color: {PALETTE['success']}; font-weight: 600; font-size: 12px;")
            self._stack.setCurrentIndex(1)
        else:
            self.toggle_btn.setText("Turn Camera On")
            self.toggle_btn.setObjectName("PrimaryButton")
            self.canvas.clear_frame()
            self._stack.setCurrentIndex(0)
            is_err = bool(status_text and ("error" in status_text.lower() or "unavailable" in status_text.lower() or "permission" in status_text.lower() or "problem" in status_text.lower()))
            color = PALETTE["error"] if is_err else PALETTE["text_secondary"]
            self._status_dot.setStyleSheet(f"color: {color}; font-size: 11px;")
            self._status_lbl.setText(status_text or "Camera off")
            self._status_lbl.setStyleSheet(f"color: {color}; font-weight: 600; font-size: 12px;")

        # Refresh stylesheet after dynamic objectName change
        self.toggle_btn.style().unpolish(self.toggle_btn)
        self.toggle_btn.style().polish(self.toggle_btn)

    def show_unavailable(self, message: str) -> None:
        self.empty_title.setText("Camera problem")
        self.empty_desc.setText(message)
        self.set_camera_running(False, "Camera unavailable")

    def show_ready(self) -> None:
        self.empty_title.setText("Camera is off")
        self.empty_desc.setText(
            "Turn on your camera so Signora can see your hand signs.\n"
            "Everything stays private on your Mac."
        )
        self.set_camera_running(False, "Camera off")

    def update_frame(self, image: QImage) -> None:
        if self._stack.currentIndex() != 1:
            self._stack.setCurrentIndex(1)
        self.canvas.set_frame(image)

    def set_calibration_state(self, active: bool, progress: float = 0.0, hint: str = "") -> None:
        self.cal_bar.setVisible(active)
        if active:
            self.cal_progress.setValue(int(round(max(0.0, min(1.0, progress)) * 100)))
            self.cal_hint_lbl.setText(hint or "Perform your natural 6-7 motion...")
