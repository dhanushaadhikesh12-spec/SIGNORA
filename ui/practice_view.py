"""Beginner-friendly ASL alphabet Practice screen for Signora."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.config import DATA_DIR
from asl.models import ASLModelStatus, ASLRecognitionResult, ConfidenceTier
from ui.styles import PALETTE

_ALPHABET = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

_SIMPLE_LETTER_HINTS: dict[str, str] = {
    "A": "Make a gentle fist with your thumb resting along the side of your index finger.",
    "B": "Hold your four fingers straight up together with your thumb folded across your palm.",
    "C": "Curve your fingers and thumb into the shape of a letter C.",
    "D": "Point your index finger straight up while your other fingers curl to touch your thumb.",
    "E": "Curl all fingers gently inward toward your thumb tucked beneath them.",
    "F": "Touch your thumb and index fingertip together in a circle, keeping your other three fingers up.",
    "G": "Point your index finger and thumb sideways toward the side.",
    "H": "Extend your index and middle fingers together pointing sideways.",
    "I": "Keep your pinky finger raised straight up while folding your other fingers.",
    "J": "Raise your pinky finger and draw a J curve downward and up in the air.",
    "K": "Raise your index and middle fingers in a V and place your thumb between them.",
    "L": "Stretch your thumb sideways and your index finger straight up to form an L.",
    "M": "Tuck your thumb underneath your index, middle, and ring fingers.",
    "N": "Tuck your thumb underneath your index and middle fingers.",
    "O": "Bring all fingertips and your thumb together into a round O shape.",
    "P": "Point your index finger forward and middle finger downward with your thumb between them.",
    "Q": "Point your index finger and thumb downward.",
    "R": "Cross your middle finger over your index finger while holding both up.",
    "S": "Close your hand into a fist with your thumb resting across the front of your fingers.",
    "T": "Make a fist with your thumb peeking out between your index and middle fingers.",
    "U": "Hold your index and middle fingers straight up pressed together.",
    "V": "Hold your index and middle fingers up apart in a V shape.",
    "W": "Hold your index, middle, and ring fingers spread up like a W.",
    "X": "Bend your index finger into a hook while folding the remaining fingers.",
    "Y": "Extend your thumb and pinky finger outward while folding the middle three fingers.",
    "Z": "Point your index finger and trace a Z shape in the air.",
}


class PracticeView(QWidget):
    """Guided A-Z ASL practice screen comparing live camera signs against a target letter."""

    learn_my_hand_clicked = Signal(str)  # target letter

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._current_index: int = 0
        self._practiced_letters: set[str] = set()
        self._dataset_dir = DATA_DIR / "asl_alphabet"
        self._matched_current = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 16)
        root.setSpacing(12)

        # Progress header card
        top_card = QFrame()
        top_card.setObjectName("Card")
        top_lay = QHBoxLayout(top_card)
        top_lay.setContentsMargins(16, 12, 16, 12)
        top_lay.setSpacing(12)

        self.progress_lbl = QLabel("Practiced 0 of 26 letters")
        self.progress_lbl.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {PALETTE['text_primary']};")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 26)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(180)
        self.progress_bar.setTextVisible(False)

        self.prev_btn = QPushButton("← Previous")
        self.prev_btn.clicked.connect(self._on_prev)

        self.letter_combo = QComboBox()
        self.letter_combo.addItems(list(_ALPHABET))
        self.letter_combo.currentIndexChanged.connect(self._on_combo_changed)

        self.next_btn = QPushButton("Next →")
        self.next_btn.setObjectName("PrimaryButton")
        self.next_btn.clicked.connect(self._on_next)

        top_lay.addWidget(self.progress_lbl)
        top_lay.addWidget(self.progress_bar)
        top_lay.addStretch()
        top_lay.addWidget(self.prev_btn)
        top_lay.addWidget(self.letter_combo)
        top_lay.addWidget(self.next_btn)
        root.addWidget(top_card)

        # Main split: Webcam (left) + Lesson & Reference Card (right)
        body = QHBoxLayout()
        body.setSpacing(14)

        self.camera_slot = QFrame()
        self.camera_slot.setStyleSheet("background: transparent; border: none;")
        self.camera_slot_layout = QVBoxLayout(self.camera_slot)
        self.camera_slot_layout.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.camera_slot, stretch=3)

        lesson_card = QFrame()
        lesson_card.setObjectName("Card")
        lesson_card.setMinimumWidth(300)
        lesson_card.setMaximumWidth(390)
        l_lay = QVBoxLayout(lesson_card)
        l_lay.setContentsMargins(18, 16, 18, 16)
        l_lay.setSpacing(12)

        self.prompt_title = QLabel("Let's learn A")
        self.prompt_title.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {PALETTE['primary_blue']};")

        self.prompt_sub = QLabel("Make the A hand sign and show it to your camera.")
        self.prompt_sub.setWordWrap(True)
        self.prompt_sub.setStyleSheet(f"font-size: 13px; color: {PALETTE['text_secondary']};")

        # Reference Box (shows real dataset photo if available on disk, otherwise clear guide)
        ref_frame = QFrame()
        ref_frame.setObjectName("SubCard")
        ref_lay = QVBoxLayout(ref_frame)
        ref_lay.setContentsMargins(12, 12, 12, 12)
        ref_lay.setSpacing(6)

        self.ref_image_lbl = QLabel()
        self.ref_image_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ref_image_lbl.setMinimumHeight(140)
        self.ref_image_lbl.setMaximumHeight(170)

        self.ref_caption_lbl = QLabel("")
        self.ref_caption_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ref_caption_lbl.setWordWrap(True)
        self.ref_caption_lbl.setObjectName("MutedText")

        self.tip_lbl = QLabel("")
        self.tip_lbl.setWordWrap(True)
        self.tip_lbl.setStyleSheet(f"font-size: 13px; color: {PALETTE['text_primary']};")

        ref_lay.addWidget(self.ref_image_lbl)
        ref_lay.addWidget(self.ref_caption_lbl)
        ref_lay.addWidget(self.tip_lbl)

        # Encouraging feedback banner
        self.feedback_pill = QLabel("Turn on your camera and show the sign.")
        self.feedback_pill.setWordWrap(True)
        self.feedback_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._style_feedback(PALETTE["text_secondary"], PALETTE["bg_secondary"])

        self.seen_lbl = QLabel("Seeing right now: —")
        self.seen_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.seen_lbl.setObjectName("MutedText")

        btn_row = QHBoxLayout()
        self.retry_btn = QPushButton("Try Again")
        self.retry_btn.clicked.connect(self._on_try_again)
        self.adapt_btn = QPushButton("Learn My Hand")
        self.adapt_btn.setToolTip("Practice this letter a few times so Signora adapts to your hand")
        self.adapt_btn.clicked.connect(lambda: self.learn_my_hand_clicked.emit(self.current_letter))
        btn_row.addWidget(self.retry_btn)
        btn_row.addWidget(self.adapt_btn)

        l_lay.addWidget(self.prompt_title)
        l_lay.addWidget(self.prompt_sub)
        l_lay.addWidget(ref_frame)
        l_lay.addWidget(self.feedback_pill)
        l_lay.addWidget(self.seen_lbl)
        l_lay.addLayout(btn_row)
        l_lay.addStretch()

        body.addWidget(lesson_card, stretch=2)
        root.addLayout(body, stretch=1)

        self._refresh_target()

    @property
    def current_letter(self) -> str:
        return _ALPHABET[self._current_index]

    @property
    def practiced_letters(self) -> set[str]:
        return set(self._practiced_letters)

    def attach_camera_widget(self, camera_widget: QWidget) -> None:
        if camera_widget.parent() is not self.camera_slot:
            self.camera_slot_layout.addWidget(camera_widget)
        camera_widget.show()

    def update_live_recognition(self, result: ASLRecognitionResult) -> None:
        """Compare recognized sign with the active practice target letter."""
        if result.model_status != ASLModelStatus.MODEL_LOADED:
            self.feedback_pill.setText("Sign recognition is not ready yet. Check Settings.")
            self._style_feedback(PALETTE["error"], PALETTE["error_bg"])
            return

        target = self.current_letter
        seen = result.current_letter
        self.seen_lbl.setText(f"Seeing right now: {seen or '—'}")

        if not seen or result.confidence_tier == ConfidenceTier.UNKNOWN_SIGN:
            if not self._matched_current:
                self.feedback_pill.setText("Show your hand clearly in front of the camera.")
                self._style_feedback(PALETTE["text_secondary"], PALETTE["bg_secondary"])
            return

        if seen == target and result.confidence_tier == ConfidenceTier.HIGH_CONFIDENCE:
            self._matched_current = True
            self._practiced_letters.add(target)
            self._update_progress_bar()
            self.feedback_pill.setText(f"Correct! Great job signing {target}!")
            self._style_feedback(PALETTE["success"], PALETTE["success_bg"])
        elif not self._matched_current:
            if seen == target:
                self.feedback_pill.setText(f"Almost! Hold {target} a little steadier.")
            else:
                self.feedback_pill.setText(f"Almost! Seeing {seen}. Try making {target}.")
            self._style_feedback(PALETTE["warning"], PALETTE["warning_bg"])

    def _on_prev(self) -> None:
        self._current_index = (self._current_index - 1) % len(_ALPHABET)
        self.letter_combo.setCurrentIndex(self._current_index)

    def _on_next(self) -> None:
        self._current_index = (self._current_index + 1) % len(_ALPHABET)
        self.letter_combo.setCurrentIndex(self._current_index)

    def _on_combo_changed(self, idx: int) -> None:
        if 0 <= idx < len(_ALPHABET):
            self._current_index = idx
            self._refresh_target()

    def _on_try_again(self) -> None:
        self._matched_current = False
        self.feedback_pill.setText(f"Ready! Make the {self.current_letter} sign.")
        self._style_feedback(PALETTE["primary_blue"], PALETTE["light_blue"])

    def _refresh_target(self) -> None:
        self._matched_current = False
        letter = self.current_letter
        self.prompt_title.setText(f"Let's learn {letter}")
        if letter in ("J", "Z"):
            self.prompt_sub.setText(f"Move your hand to trace {letter} in front of your camera.")
        else:
            self.prompt_sub.setText(f"Make the {letter} hand sign and show it to your camera.")
        self.tip_lbl.setText(_SIMPLE_LETTER_HINTS.get(letter, ""))
        self.seen_lbl.setText("Seeing right now: —")
        self.feedback_pill.setText("Turn on your camera and show the sign.")
        self._style_feedback(PALETTE["text_secondary"], PALETTE["bg_secondary"])
        self._load_reference_photo(letter)
        self._update_progress_bar()

    def _load_reference_photo(self, letter: str) -> None:
        folder = self._dataset_dir / letter
        sample_img: Path | None = None
        if folder.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                matches = sorted(folder.glob(ext))
                if matches:
                    sample_img = matches[0]
                    break
        if sample_img is not None:
            pix = QPixmap(str(sample_img))
            if not pix.isNull():
                self.ref_image_lbl.setPixmap(
                    pix.scaled(145, 145, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
                self.ref_caption_lbl.setText("Example photo (Marxulia ASL dataset)")
                return

        self.ref_image_lbl.setPixmap(QPixmap())
        self.ref_image_lbl.setText(letter)
        self.ref_image_lbl.setStyleSheet(
            f"font-size: 64px; font-weight: 700; color: {PALETTE['primary_blue']}; "
            f"background-color: {PALETTE['white']}; border-radius: 8px;"
        )
        self.ref_caption_lbl.setText("Follow the hand guide below")

    def _update_progress_bar(self) -> None:
        n = len(self._practiced_letters)
        self.progress_bar.setValue(n)
        self.progress_lbl.setText(f"Practiced {n} of {len(_ALPHABET)} letters")

    def _style_feedback(self, fg: str, bg: str) -> None:
        self.feedback_pill.setStyleSheet(
            f"padding: 10px 12px; border-radius: 8px; font-size: 13px; font-weight: 600; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {PALETTE['border']};"
        )
