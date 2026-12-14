"""Live webcam display widget with welcome state, calibration HUD, and gesture animations."""

from __future__ import annotations

import math
import time

from PySide6.QtCore import Qt, QRectF, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from detection.models import GestureType
from ui.styles import PALETTE


class _VideoCanvas(QWidget):
    """Custom QPainter canvas rendering live frames and lightweight GPU-friendly HUD animations."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 420)
        self._frame: QImage | None = None
        self._hand_present = False
        self._banner_text = ""
        self._banner_is_six_seven = False
        self._banner_until = 0.0
        self._banner_started = 0.0
        self._cal_active = False
        self._cal_progress = 0.0
        self._cal_hint = ""

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._on_anim_tick)

    def set_frame(self, image: QImage, hand_present: bool) -> None:
        self._frame = image
        self._hand_present = hand_present
        if hand_present and not self._anim_timer.isActive():
            self._anim_timer.start()
        self.update()

    def clear_frame(self) -> None:
        self._frame = None
        self._hand_present = False
        self._banner_text = ""
        self._cal_active = False
        self._anim_timer.stop()
        self.update()

    def trigger_gesture_banner(self, text: str, is_six_seven: bool) -> None:
        now = time.monotonic()
        self._banner_text = text
        self._banner_is_six_seven = is_six_seven
        self._banner_started = now
        self._banner_until = now + (1.65 if is_six_seven else 0.95)
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        self.update()

    def set_calibration_state(self, active: bool, progress: float = 0.0, hint: str = "") -> None:
        self._cal_active = active
        self._cal_progress = max(0.0, min(1.0, progress))
        self._cal_hint = hint
        self.update()

    def _on_anim_tick(self) -> None:
        now = time.monotonic()
        if not self._hand_present and now > self._banner_until and not self._cal_active:
            self._anim_timer.stop()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, 14, 14)
        painter.setClipPath(clip_path)
        painter.fillRect(rect, QColor(PALETTE["bg_card"]))

        if self._frame is not None and not self._frame.isNull():
            scaled = self._frame.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (self.width() - scaled.width()) / 2.0
            y = (self.height() - scaled.height()) / 2.0
            painter.drawImage(QRectF(x, y, scaled.width(), scaled.height()), scaled)

        now = time.monotonic()

        # Subtle tracking glow border when hand is detected
        if self._hand_present:
            pulse = 0.5 + 0.5 * math.sin(now * 5.0)
            glow_color = QColor(0, 212, 255, int(110 + 95 * pulse))
            painter.setPen(QPen(glow_color, 2.5))
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 13, 13)
        else:
            painter.setPen(QPen(QColor(PALETTE["border"]), 1.5))
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 13, 13)

        # Animated gesture overlay banner
        if self._banner_text and now < self._banner_until:
            total = max(0.2, self._banner_until - self._banner_started)
            elapsed = now - self._banner_started
            alpha = 1.0
            if elapsed > total - 0.35:
                alpha = max(0.0, (self._banner_until - now) / 0.35)

            if self._banner_is_six_seven:
                bounce = 1.0 + 0.06 * math.sin(elapsed * 18.0) * max(0.0, 1.0 - elapsed)
                bw = min(self.width() * 0.72, 420.0) * bounce
                bh = 78.0 * bounce
                bx = (self.width() - bw) / 2.0
                by = self.height() - bh - 26.0
                box = QRectF(bx, by, bw, bh)

                grad = QLinearGradient(box.topLeft(), box.bottomRight())
                c1 = QColor(59, 130, 246, int(230 * alpha))
                c2 = QColor(168, 85, 247, int(235 * alpha))
                grad.setColorAt(0.0, c1)
                grad.setColorAt(1.0, c2)

                painter.setBrush(grad)
                painter.setPen(QPen(QColor(255, 255, 255, int(210 * alpha)), 2.0))
                painter.drawRoundedRect(box, 16, 16)

                font = QFont("SF Pro Display", 28, QFont.Weight.Black)
                painter.setFont(font)
                painter.setPen(QColor(255, 255, 255, int(255 * alpha)))
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, self._banner_text)
            else:
                bw = 210.0
                bh = 48.0
                bx = 20.0
                by = 20.0
                box = QRectF(bx, by, bw, bh)
                painter.setBrush(QColor(17, 21, 34, int(220 * alpha)))
                painter.setPen(QPen(QColor(0, 212, 255, int(220 * alpha)), 1.8))
                painter.drawRoundedRect(box, 12, 12)

                font = QFont("SF Pro Display", 17, QFont.Weight.Bold)
                painter.setFont(font)
                painter.setPen(QColor(244, 247, 255, int(255 * alpha)))
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, self._banner_text)

        # Calibration overlay bar at top
        if self._cal_active:
            bar_box = QRectF(24, 18, self.width() - 48, 66)
            painter.setBrush(QColor(11, 14, 24, 225))
            painter.setPen(QPen(QColor(PALETTE["neon_purple"]), 2.0))
            painter.drawRoundedRect(bar_box, 12, 12)

            title_font = QFont("SF Pro Display", 13, QFont.Weight.Bold)
            painter.setFont(title_font)
            painter.setPen(QColor(PALETTE["electric_blue"]))
            painter.drawText(
                QRectF(bar_box.left() + 14, bar_box.top() + 8, bar_box.width() - 28, 22),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"CALIBRATING 6-7 GESTURE ({int(self._cal_progress * 100)}%)",
            )

            hint_font = QFont("SF Pro Text", 12)
            painter.setFont(hint_font)
            painter.setPen(QColor(PALETTE["text_primary"]))
            painter.drawText(
                QRectF(bar_box.left() + 14, bar_box.top() + 30, bar_box.width() - 28, 20),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._cal_hint or "Perform your natural up-and-down 6-7 motion...",
            )

            prog_bg = QRectF(bar_box.left() + 14, bar_box.bottom() - 12, bar_box.width() - 28, 5)
            painter.setBrush(QColor(PALETTE["bg_elevated"]))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(prog_bg, 2.5, 2.5)
            prog_fill = QRectF(
                prog_bg.left(),
                prog_bg.top(),
                prog_bg.width() * self._cal_progress,
                prog_bg.height(),
            )
            painter.setBrush(QColor(PALETTE["neon_purple"]))
            painter.drawRoundedRect(prog_fill, 2.5, 2.5)

        painter.end()


class CameraWidget(QFrame):
    """Container switching cleanly between Welcome Screen and Live Camera Feed."""

    start_camera_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(10, 10, 10, 10)

        # Page 0: Welcome Screen
        welcome = QWidget()
        welcome_layout = QVBoxLayout(welcome)
        welcome_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome_layout.setSpacing(14)

        badge = QLabel("6-7 VISION ENGINE")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(
            f"background: rgba(59, 130, 246, 0.16); color: {PALETTE['electric_blue']}; "
            f"border: 1px solid {PALETTE['blue']}; border-radius: 12px; "
            "padding: 4px 12px; font-weight: 700; font-size: 11px; letter-spacing: 1.4px;"
        )

        title = QLabel("Ready for Real-Time Hand Tracking")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 22px; font-weight: 800; background: transparent;")

        desc = QLabel(
            "Camera access is required to detect your hand landmarks in real time.\n"
            "All computer vision and macOS speech synthesis run 100% locally offline —\n"
            "no video is recorded or sent anywhere."
        )
        desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        desc.setStyleSheet(
            f"color: {PALETTE['text_secondary']}; font-size: 13px; line-height: 1.5; background: transparent;"
        )

        tips = QLabel(
            "• Show 1–5 fingers to hear ONE through FIVE\n"
            "• Bounce your hand up & down to trigger SIX SEVEN!"
        )
        tips.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tips.setStyleSheet(
            f"color: {PALETTE['text_primary']}; background-color: {PALETTE['bg_elevated']}; "
            f"border: 1px solid {PALETTE['border']}; border-radius: 12px; padding: 12px 18px;"
        )

        start_btn = QPushButton("Start Camera & Begin Tracking")
        start_btn.setObjectName("PrimaryButton")
        start_btn.setMinimumHeight(44)
        start_btn.setMinimumWidth(240)
        start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        start_btn.clicked.connect(self.start_camera_clicked.emit)

        btn_row = QHBoxLayout()
        btn_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_row.addWidget(start_btn)

        welcome_layout.addWidget(badge, alignment=Qt.AlignmentFlag.AlignCenter)
        welcome_layout.addWidget(title)
        welcome_layout.addWidget(desc)
        welcome_layout.addWidget(tips)
        welcome_layout.addSpacing(4)
        welcome_layout.addLayout(btn_row)

        # Page 1: Live Video Canvas
        self.canvas = _VideoCanvas()

        self._stack.addWidget(welcome)
        self._stack.addWidget(self.canvas)
        self._stack.setCurrentIndex(0)

    def show_welcome(self) -> None:
        self.canvas.clear_frame()
        self._stack.setCurrentIndex(0)

    def show_live_feed(self) -> None:
        self._stack.setCurrentIndex(1)

    def update_frame(self, image: QImage, hand_present: bool) -> None:
        if self._stack.currentIndex() != 1:
            self._stack.setCurrentIndex(1)
        self.canvas.set_frame(image, hand_present)

    def notify_gesture(self, gesture_type: GestureType, label: str) -> None:
        if gesture_type == GestureType.SIX_SEVEN:
            self.canvas.trigger_gesture_banner(label or "SIX SEVEN!", is_six_seven=True)
        elif gesture_type == GestureType.FINGER_COUNT and label:
            self.canvas.trigger_gesture_banner(label, is_six_seven=False)

    def set_calibration_state(self, active: bool, progress: float = 0.0, hint: str = "") -> None:
        self.canvas.set_calibration_state(active, progress, hint)
