"""Friendly, welcoming Home screen for Signora."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ui.styles import PALETTE


class _FeatureCard(QFrame):
    """Clean white clickable feature card with clear title, description, and action link."""

    clicked = Signal()

    def __init__(self, icon_text: str, title: str, description: str, action_label: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 20, 20, 18)
        lay.setSpacing(10)

        badge = QLabel(icon_text)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedSize(40, 40)
        badge.setStyleSheet(
            f"background-color: {PALETTE['light_blue']}; color: {PALETTE['primary_blue']}; "
            f"border-radius: 10px; font-size: 18px; font-weight: 700;"
        )

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {PALETTE['text_primary']};")

        desc_lbl = QLabel(description)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet(f"font-size: 13px; color: {PALETTE['text_secondary']}; line-height: 1.4;")

        open_btn = QPushButton(action_label)
        open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        open_btn.clicked.connect(self.clicked.emit)

        lay.addWidget(badge)
        lay.addWidget(title_lbl)
        lay.addWidget(desc_lbl, stretch=1)
        lay.addWidget(open_btn, alignment=Qt.AlignmentFlag.AlignLeft)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class HomeView(QWidget):
    """Beginner-friendly Signora Home screen with clear entry actions."""

    start_signing_clicked = Signal()
    open_practice_clicked = Signal()
    open_words_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(28, 24, 28, 28)
        layout.setSpacing(20)

        # Welcome Hero Card
        hero = QFrame()
        hero.setObjectName("Card")
        hero_lay = QVBoxLayout(hero)
        hero_lay.setContentsMargins(28, 26, 28, 26)
        hero_lay.setSpacing(12)

        top_row = QHBoxLayout()
        tagline_lbl = QLabel("Sign. Understand. Communicate.")
        tagline_lbl.setStyleSheet(
            f"font-size: 12px; font-weight: 700; color: {PALETTE['primary_blue']}; "
            f"background-color: {PALETTE['light_blue']}; padding: 4px 10px; border-radius: 6px;"
        )
        self.status_pill = QLabel("Camera not connected")
        self._style_status(False, "Camera not connected")
        top_row.addWidget(tagline_lbl)
        top_row.addStretch()
        top_row.addWidget(self.status_pill)

        welcome_title = QLabel("Welcome to Signora")
        welcome_title.setStyleSheet(f"font-size: 26px; font-weight: 700; color: {PALETTE['text_primary']};")

        welcome_sub = QLabel(
            "Learn signs and communicate with your hands.\n"
            "Show your hand. Signora recognizes your sign. Build a word. Communicate."
        )
        welcome_sub.setWordWrap(True)
        welcome_sub.setStyleSheet(f"font-size: 15px; color: {PALETTE['text_secondary']};")

        cta_row = QHBoxLayout()
        self.start_btn = QPushButton("Start Signing")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setMinimumHeight(44)
        self.start_btn.setMinimumWidth(180)
        self.start_btn.setStyleSheet(
            f"background-color: {PALETTE['medium_blue']}; color: {PALETTE['white']}; "
            f"border: 1px solid {PALETTE['primary_blue']}; border-radius: 8px; "
            "padding: 10px 22px; font-size: 15px; font-weight: 700;"
        )
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self.start_signing_clicked.emit)

        privacy_note = QLabel("Works privately on your Mac. No video is uploaded.")
        privacy_note.setObjectName("MutedText")

        cta_row.addWidget(self.start_btn)
        cta_row.addSpacing(12)
        cta_row.addWidget(privacy_note)
        cta_row.addStretch()

        hero_lay.addLayout(top_row)
        hero_lay.addWidget(welcome_title)
        hero_lay.addWidget(welcome_sub)
        hero_lay.addSpacing(4)
        hero_lay.addLayout(cta_row)
        layout.addWidget(hero)

        # Three Simple Feature Cards
        cards_row = QHBoxLayout()
        cards_row.setSpacing(16)

        self.read_card = _FeatureCard(
            icon_text="A",
            title="Read Signs",
            description="Show a sign to your camera and see what it means.",
            action_label="Open Sign Reader",
        )
        self.read_card.clicked.connect(self.start_signing_clicked.emit)

        self.practice_card = _FeatureCard(
            icon_text="★",
            title="Practice",
            description="Learn and practice ASL letters.",
            action_label="Start Practicing",
        )
        self.practice_card.clicked.connect(self.open_practice_clicked.emit)

        self.words_card = _FeatureCard(
            icon_text="✎",
            title="My Words",
            description="Build words and hear them spoken.",
            action_label="Open My Words",
        )
        self.words_card.clicked.connect(self.open_words_clicked.emit)

        cards_row.addWidget(self.read_card, stretch=1)
        cards_row.addWidget(self.practice_card, stretch=1)
        cards_row.addWidget(self.words_card, stretch=1)
        layout.addLayout(cards_row)

        layout.addStretch()
        scroll.setWidget(body)
        outer.addWidget(scroll)

    def set_status(self, connected: bool, text: str) -> None:
        """Update Home status pill using simple user-friendly wording."""
        self._style_status(connected, text)

    def _style_status(self, ok: bool, text: str) -> None:
        fg = PALETTE["success"] if ok else PALETTE["text_secondary"]
        bg = PALETTE["success_bg"] if ok else PALETTE["bg_secondary"]
        self.status_pill.setText(text)
        self.status_pill.setStyleSheet(
            f"padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {PALETTE['border']};"
        )
