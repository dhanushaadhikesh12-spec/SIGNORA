"""Clean, beginner-friendly Sign Reader screen for Signora."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.config import ASLConfig
from asl.models import ASLModelStatus, ASLRecognitionResult, ConfidenceTier
from asl.text_builder import ASLTextBuilder
from ui.styles import PALETTE


class ASLReaderView(QWidget):
    """Primary Signora ASL Sign Reader hosting webcam preview, simple sign feedback, word builder, and speech."""

    speak_text_clicked = Signal(str)
    stop_speech_clicked = Signal()
    word_confirmed = Signal(str)
    open_voice_settings_clicked = Signal()
    buffer_updated = Signal()

    def __init__(
        self,
        config: ASLConfig,
        text_builder: ASLTextBuilder | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self.text_builder = text_builder or ASLTextBuilder(autocomplete_enabled=config.autocomplete_enabled)
        self._updating_text_programmatically = False
        self._last_seen_letter: str = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 16)
        root.setSpacing(12)

        # Compact, friendly top strip
        top_strip = QHBoxLayout()
        top_strip.setSpacing(10)

        self.ready_pill = QLabel("Checking sign recognition...")
        self._style_pill(self.ready_pill, PALETTE["text_secondary"], PALETTE["bg_secondary"])

        self.help_btn = QPushButton("? How to use camera")
        self.help_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.help_btn.clicked.connect(self._show_camera_help)

        top_strip.addWidget(self.ready_pill)
        top_strip.addStretch()
        top_strip.addWidget(self.help_btn)
        root.addLayout(top_strip)

        # Main responsive split: Left = Webcam preview, Right = Sign Result + Word Builder + Speech
        body = QHBoxLayout()
        body.setSpacing(16)

        self.camera_slot = QFrame()
        self.camera_slot.setStyleSheet("background: transparent; border: none;")
        self.camera_slot_layout = QVBoxLayout(self.camera_slot)
        self.camera_slot_layout.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.camera_slot, stretch=3)

        right_col = QVBoxLayout()
        right_col.setSpacing(14)

        # 1. Simple Recognition Result Card
        res_card = QFrame()
        res_card.setObjectName("Card")
        res_lay = QVBoxLayout(res_card)
        res_lay.setContentsMargins(20, 18, 20, 18)
        res_lay.setSpacing(10)

        res_top = QHBoxLayout()
        your_sign_lbl = QLabel("Your sign is")
        your_sign_lbl.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {PALETTE['text_secondary']};")
        self.feedback_pill = QLabel("Show your hand clearly")
        self._style_pill(self.feedback_pill, PALETTE["text_secondary"], PALETTE["bg_secondary"])
        res_top.addWidget(your_sign_lbl)
        res_top.addStretch()
        res_top.addWidget(self.feedback_pill)

        center_row = QHBoxLayout()
        center_row.setSpacing(16)
        self.letter_box = QLabel("—")
        self.letter_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.letter_box.setFixedSize(84, 84)
        self.letter_box.setStyleSheet(
            f"background-color: {PALETTE['light_blue']}; color: {PALETTE['primary_blue']}; "
            f"border: 1px solid {PALETTE['medium_blue']}; border-radius: 12px; "
            "font-size: 42px; font-weight: 700;"
        )

        msg_col = QVBoxLayout()
        msg_col.setSpacing(4)
        self.friendly_msg_lbl = QLabel("Turn on your camera and hold a sign in view.")
        self.friendly_msg_lbl.setWordWrap(True)
        self.friendly_msg_lbl.setStyleSheet(
            f"font-size: 16px; font-weight: 600; color: {PALETTE['text_primary']};"
        )
        self.hold_hint_lbl = QLabel("Hold your sign steady to add the letter to your word.")
        self.hold_hint_lbl.setWordWrap(True)
        self.hold_hint_lbl.setObjectName("MutedText")
        msg_col.addWidget(self.friendly_msg_lbl)
        msg_col.addWidget(self.hold_hint_lbl)
        msg_col.addStretch()

        center_row.addWidget(self.letter_box)
        center_row.addLayout(msg_col, stretch=1)

        res_lay.addLayout(res_top)
        res_lay.addLayout(center_row)
        right_col.addWidget(res_card)

        # 2. Word Builder & Speech Card
        wb_card = QFrame()
        wb_card.setObjectName("Card")
        wb_lay = QVBoxLayout(wb_card)
        wb_lay.setContentsMargins(20, 16, 20, 18)
        wb_lay.setSpacing(10)

        wb_hdr = QHBoxLayout()
        wb_title = QLabel("Build a Word")
        wb_title.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {PALETTE['text_primary']};")
        self.cur_word_lbl = QLabel("Current word: —")
        self.cur_word_lbl.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {PALETTE['primary_blue']};")
        wb_hdr.addWidget(wb_title)
        wb_hdr.addStretch()
        wb_hdr.addWidget(self.cur_word_lbl)
        wb_lay.addLayout(wb_hdr)

        # Helpful word completion suggestions
        sug_row = QHBoxLayout()
        sug_row.setSpacing(6)
        self._suggestion_buttons: list[QPushButton] = []
        sug_lbl = QLabel("Quick complete:")
        sug_lbl.setObjectName("MutedText")
        sug_row.addWidget(sug_lbl)
        for _ in range(3):
            sbtn = QPushButton("")
            sbtn.setFixedHeight(26)
            sbtn.setVisible(False)
            sbtn.clicked.connect(lambda _c=False, b=sbtn: self._on_suggestion_clicked(b.text()))
            self._suggestion_buttons.append(sbtn)
            sug_row.addWidget(sbtn)
        sug_row.addStretch()
        wb_lay.addLayout(sug_row)

        self.text_edit = QTextEdit()
        self.text_edit.setPlaceholderText("Your signed letters and words appear here...")
        self.text_edit.setMinimumHeight(88)
        self.text_edit.setMaximumHeight(120)
        self.text_edit.setStyleSheet(
            f"background-color: {PALETTE['white']}; color: {PALETTE['text_primary']}; "
            f"border: 1px solid {PALETTE['border']}; border-radius: 8px; "
            "padding: 8px; font-size: 18px; font-weight: 600;"
        )
        self.text_edit.textChanged.connect(self._on_text_edited)
        wb_lay.addWidget(self.text_edit)

        # Row 1: Simple Word Editing Buttons
        edit_btns = QHBoxLayout()
        edit_btns.setSpacing(8)
        self.add_letter_btn = QPushButton("Add Letter")
        self.add_letter_btn.setToolTip("Add the currently shown letter right away")
        self.add_letter_btn.clicked.connect(self._on_add_current_letter)

        self.space_btn = QPushButton("Add Space")
        self.space_btn.clicked.connect(self._on_space)

        self.backspace_btn = QPushButton("Delete Last Letter")
        self.backspace_btn.clicked.connect(self._on_backspace)

        self.clear_btn = QPushButton("Clear Word")
        self.clear_btn.setObjectName("DangerButton")
        self.clear_btn.clicked.connect(self._on_clear_text)

        for b in (self.add_letter_btn, self.space_btn, self.backspace_btn, self.clear_btn):
            edit_btns.addWidget(b)
        wb_lay.addLayout(edit_btns)

        # Row 2: Speech & Communication Buttons
        speech_btns = QHBoxLayout()
        speech_btns.setSpacing(8)

        self.confirm_word_btn = QPushButton("Confirm Word")
        self.confirm_word_btn.clicked.connect(self._on_confirm_word)

        self.speak_btn = QPushButton("Read Word / Speak")
        self.speak_btn.setObjectName("PrimaryButton")
        self.speak_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.speak_btn.clicked.connect(self._on_speak_clicked)

        self.stop_speech_btn = QPushButton("Stop Speaking")
        self.stop_speech_btn.clicked.connect(self.stop_speech_clicked.emit)

        self.copy_btn = QPushButton("Copy")
        self.copy_btn.clicked.connect(self._on_copy_text)

        self.voice_settings_btn = QPushButton("Voice Settings")
        self.voice_settings_btn.clicked.connect(self.open_voice_settings_clicked.emit)

        speech_btns.addWidget(self.confirm_word_btn)
        speech_btns.addWidget(self.speak_btn)
        speech_btns.addWidget(self.stop_speech_btn)
        speech_btns.addStretch()
        speech_btns.addWidget(self.copy_btn)
        speech_btns.addWidget(self.voice_settings_btn)
        wb_lay.addLayout(speech_btns)

        right_col.addWidget(wb_card)
        right_col.addStretch()

        body.addLayout(right_col, stretch=2)
        root.addLayout(body, stretch=1)

    def attach_camera_widget(self, camera_widget: QWidget) -> None:
        if camera_widget.parent() is not self.camera_slot:
            self.camera_slot_layout.addWidget(camera_widget)
        camera_widget.show()

    def set_model_status(self, status: ASLModelStatus, _message: str = "") -> None:
        if status == ASLModelStatus.MODEL_LOADED:
            self.ready_pill.setText("Sign recognition ready")
            self._style_pill(self.ready_pill, PALETTE["success"], PALETTE["success_bg"])
        elif status in (ASLModelStatus.MODEL_NOT_FOUND, ASLModelStatus.MODEL_NOT_TRAINED):
            self.ready_pill.setText("Sign model needs setup (check Settings → Advanced)")
            self._style_pill(self.ready_pill, PALETTE["error"], PALETTE["error_bg"])
        else:
            self.ready_pill.setText("Sign recognition unavailable")
            self._style_pill(self.ready_pill, PALETTE["error"], PALETTE["error_bg"])

    def update_asl_result(self, result: ASLRecognitionResult, _time_str: str = "") -> None:
        self.set_model_status(result.model_status, result.model_message)

        if result.model_status != ASLModelStatus.MODEL_LOADED:
            self.letter_box.setText("—")
            self.friendly_msg_lbl.setText("Sign recognition is not ready yet.")
            self.feedback_pill.setText("Setup needed")
            self._style_pill(self.feedback_pill, PALETTE["error"], PALETTE["error_bg"])
            return

        display_char = result.current_letter or "—"
        self.letter_box.setText(display_char)
        if result.current_letter:
            self._last_seen_letter = result.current_letter

        tier = result.confidence_tier
        if result.inserted_letter:
            self.text_builder.append_letter(result.inserted_letter)
            self.sync_from_builder()
            self.buffer_updated.emit()
            self.friendly_msg_lbl.setText(f"Great! Added {result.inserted_letter} to your word.")
            self.feedback_pill.setText("Looks good!")
            self._style_pill(self.feedback_pill, PALETTE["success"], PALETTE["success_bg"])
        elif tier == ConfidenceTier.HIGH_CONFIDENCE and result.current_letter:
            self.friendly_msg_lbl.setText(f"Great! We recognized {result.current_letter}.")
            self.feedback_pill.setText("Looks good!")
            self._style_pill(self.feedback_pill, PALETTE["success"], PALETTE["success_bg"])
        elif tier == ConfidenceTier.LOW_CONFIDENCE:
            if result.current_letter:
                self.friendly_msg_lbl.setText(f"Maybe {result.current_letter}? Hold your sign steady.")
            else:
                self.friendly_msg_lbl.setText("Not quite sure yet. Try showing your hand clearly.")
            self.feedback_pill.setText("Not sure. Try again.")
            self._style_pill(self.feedback_pill, PALETTE["warning"], PALETTE["warning_bg"])
        else:
            self.friendly_msg_lbl.setText("Please show your hand clearly in front of the camera.")
            self.feedback_pill.setText("Please show your hand clearly.")
            self._style_pill(self.feedback_pill, PALETTE["error"] if result.current_letter else PALETTE["text_secondary"],
                             PALETTE["error_bg"] if result.current_letter else PALETTE["bg_secondary"])

    def sync_from_builder(self) -> None:
        self._updating_text_programmatically = True
        try:
            if self.text_edit.toPlainText() != self.text_builder.full_text:
                self.text_edit.setPlainText(self.text_builder.full_text)
                cursor = self.text_edit.textCursor()
                cursor.movePosition(cursor.MoveOperation.End)
                self.text_edit.setTextCursor(cursor)
            self.cur_word_lbl.setText(f"Current word: {self.text_builder.current_word or '—'}")
            self._refresh_suggestions()
        finally:
            self._updating_text_programmatically = False

    def _on_add_current_letter(self) -> None:
        if self._last_seen_letter:
            self.text_builder.append_letter(self._last_seen_letter)
            self.sync_from_builder()
            self.buffer_updated.emit()

    def _on_space(self) -> None:
        self.text_builder.space()
        self.sync_from_builder()
        self.buffer_updated.emit()

    def _on_backspace(self) -> None:
        self.text_builder.backspace()
        self.sync_from_builder()
        self.buffer_updated.emit()

    def _on_clear_text(self) -> None:
        self.text_builder.clear_all()
        self.sync_from_builder()
        self.buffer_updated.emit()

    def _on_confirm_word(self) -> None:
        word = self.text_builder.current_word.strip()
        if not word:
            parts = self.text_edit.toPlainText().strip().split()
            word = parts[-1] if parts else ""
        if word:
            if self.text_builder.current_word.strip():
                self.text_builder.space()
                self.sync_from_builder()
                self.buffer_updated.emit()
            self.word_confirmed.emit(word)

    def _on_copy_text(self) -> None:
        txt = self.text_edit.toPlainText().strip()
        if txt:
            QApplication.clipboard().setText(txt)

    def _on_speak_clicked(self) -> None:
        txt = self.text_edit.toPlainText().strip()
        if txt:
            self.speak_text_clicked.emit(txt)

    def _on_suggestion_clicked(self, word: str) -> None:
        if word:
            self.text_builder.apply_suggestion(word)
            self.sync_from_builder()
            self.buffer_updated.emit()

    def _on_text_edited(self) -> None:
        if self._updating_text_programmatically:
            return
        self.text_builder.set_full_text(self.text_edit.toPlainText())
        self.cur_word_lbl.setText(f"Current word: {self.text_builder.current_word or '—'}")
        self._refresh_suggestions()
        self.buffer_updated.emit()

    def _refresh_suggestions(self) -> None:
        self.text_builder.autocomplete_enabled = self._config.autocomplete_enabled
        sugs = self.text_builder.suggestions(limit=3)
        for idx, btn in enumerate(self._suggestion_buttons):
            if idx < len(sugs):
                btn.setText(sugs[idx])
                btn.setVisible(True)
            else:
                btn.setVisible(False)

    def _show_camera_help(self) -> None:
        QMessageBox.information(
            self,
            "How to use the camera",
            "Hold your hand in front of the camera.\n"
            "Keep it inside the frame and wait for Signora to recognize your sign.\n\n"
            "• Hold a letter steady for about a second to add it automatically.\n"
            "• Or click Add Letter at any time.\n"
            "• Move slightly out and back in if you need the same letter twice (like L → L).",
        )

    @staticmethod
    def _style_pill(label: QLabel, fg: str, bg: str) -> None:
        label.setStyleSheet(
            f"padding: 5px 11px; border-radius: 6px; font-size: 12px; font-weight: 600; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {PALETTE['border']};"
        )
