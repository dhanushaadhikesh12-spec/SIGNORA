"""Simple, beginner-friendly My Words communication workspace for Signora."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from asl.text_builder import ASLTextBuilder
from ui.styles import PALETTE


class MyWordsView(QWidget):
    """Manage words built from signing, edit text, speak aloud, and save useful words locally."""

    speak_text_clicked = Signal(str)
    stop_speech_clicked = Signal()
    saved_words_changed = Signal(list)
    buffer_updated = Signal()

    def __init__(self, text_builder: ASLTextBuilder, saved_words: list[str] | None = None, parent=None) -> None:
        super().__init__(parent)
        self.text_builder = text_builder
        self._saved_words: list[str] = list(saved_words or [])
        self._syncing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 20)
        root.setSpacing(14)

        # Current Word / Message Card
        word_card = QFrame()
        word_card.setObjectName("Card")
        w_lay = QVBoxLayout(word_card)
        w_lay.setContentsMargins(20, 18, 20, 18)
        w_lay.setSpacing(12)

        top = QHBoxLayout()
        title = QLabel("Your Message")
        title.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {PALETTE['text_primary']};")
        self.active_word_lbl = QLabel("Current word: —")
        self.active_word_lbl.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {PALETTE['primary_blue']};")
        top.addWidget(title)
        top.addStretch()
        top.addWidget(self.active_word_lbl)
        w_lay.addLayout(top)

        self.text_edit = QTextEdit()
        self.text_edit.setPlaceholderText("Your signed or typed words appear here...")
        self.text_edit.setMinimumHeight(105)
        self.text_edit.setStyleSheet(
            f"background-color: {PALETTE['white']}; color: {PALETTE['text_primary']}; "
            f"border: 1px solid {PALETTE['border']}; border-radius: 8px; "
            "padding: 10px; font-size: 20px; font-weight: 600;"
        )
        self.text_edit.textChanged.connect(self._on_text_edited)
        w_lay.addWidget(self.text_edit)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.delete_letter_btn = QPushButton("Delete a Letter")
        self.delete_letter_btn.clicked.connect(self._on_delete_letter)

        self.add_space_btn = QPushButton("Add Space")
        self.add_space_btn.clicked.connect(self._on_add_space)

        self.clear_btn = QPushButton("Clear Word")
        self.clear_btn.setObjectName("DangerButton")
        self.clear_btn.clicked.connect(self._on_clear)

        self.save_word_btn = QPushButton("Save Useful Word")
        self.save_word_btn.clicked.connect(self._on_save_word)

        self.copy_btn = QPushButton("Copy Word")
        self.copy_btn.clicked.connect(self._on_copy)

        self.stop_btn = QPushButton("Stop Speaking")
        self.stop_btn.clicked.connect(self.stop_speech_clicked.emit)

        self.speak_btn = QPushButton("Speak Word")
        self.speak_btn.setObjectName("PrimaryButton")
        self.speak_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.speak_btn.clicked.connect(self._on_speak)

        for b in (
            self.delete_letter_btn,
            self.add_space_btn,
            self.clear_btn,
            self.save_word_btn,
            self.copy_btn,
        ):
            btn_row.addWidget(b)
        btn_row.addStretch()
        btn_row.addWidget(self.stop_btn)
        btn_row.addWidget(self.speak_btn)
        w_lay.addLayout(btn_row)
        root.addWidget(word_card)

        # Saved Useful Words Card
        saved_card = QFrame()
        saved_card.setObjectName("Card")
        s_lay = QVBoxLayout(saved_card)
        s_lay.setContentsMargins(20, 16, 20, 16)
        s_lay.setSpacing(10)

        s_top = QHBoxLayout()
        s_title = QLabel("Saved Words")
        s_title.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {PALETTE['text_primary']};")
        s_hint = QLabel("Click a saved word to add it to your message, or press Speak Selected.")
        s_hint.setObjectName("MutedText")
        s_top.addWidget(s_title)
        s_top.addSpacing(8)
        s_top.addWidget(s_hint)
        s_top.addStretch()
        s_lay.addLayout(s_top)

        self.saved_list = QListWidget()
        self.saved_list.itemDoubleClicked.connect(self._on_insert_saved)
        self.saved_list.itemClicked.connect(self._on_insert_saved)
        s_lay.addWidget(self.saved_list, stretch=1)

        s_btns = QHBoxLayout()
        self.speak_saved_btn = QPushButton("Speak Selected")
        self.speak_saved_btn.setObjectName("PrimaryButton")
        self.speak_saved_btn.clicked.connect(self._on_speak_selected)

        self.remove_saved_btn = QPushButton("Remove Selected")
        self.remove_saved_btn.clicked.connect(self._on_remove_selected)

        s_btns.addWidget(self.speak_saved_btn)
        s_btns.addWidget(self.remove_saved_btn)
        s_btns.addStretch()
        s_lay.addLayout(s_btns)

        root.addWidget(saved_card, stretch=1)

        self.sync_from_builder()
        self._refresh_saved_list()

    def sync_from_builder(self) -> None:
        self._syncing = True
        try:
            if self.text_edit.toPlainText() != self.text_builder.full_text:
                self.text_edit.setPlainText(self.text_builder.full_text)
                cursor = self.text_edit.textCursor()
                cursor.movePosition(cursor.MoveOperation.End)
                self.text_edit.setTextCursor(cursor)
            self.active_word_lbl.setText(f"Current word: {self.text_builder.current_word or '—'}")
        finally:
            self._syncing = False

    def set_saved_words(self, words: list[str]) -> None:
        self._saved_words = list(words)
        self._refresh_saved_list()

    def _on_text_edited(self) -> None:
        if self._syncing:
            return
        self.text_builder.set_full_text(self.text_edit.toPlainText())
        self.active_word_lbl.setText(f"Current word: {self.text_builder.current_word or '—'}")
        self.buffer_updated.emit()

    def _on_delete_letter(self) -> None:
        self.text_builder.backspace()
        self.sync_from_builder()
        self.buffer_updated.emit()

    def _on_add_space(self) -> None:
        self.text_builder.space()
        self.sync_from_builder()
        self.buffer_updated.emit()

    def _on_clear(self) -> None:
        self.text_builder.clear_all()
        self.sync_from_builder()
        self.buffer_updated.emit()

    def _on_copy(self) -> None:
        txt = self.text_edit.toPlainText().strip()
        if txt:
            QApplication.clipboard().setText(txt)

    def _on_speak(self) -> None:
        txt = self.text_edit.toPlainText().strip()
        if txt:
            self.speak_text_clicked.emit(txt)

    def _on_save_word(self) -> None:
        word = self.text_builder.current_word.strip()
        if not word:
            parts = self.text_edit.toPlainText().strip().split()
            word = parts[-1] if parts else ""
        clean = word.strip().upper()
        if not clean:
            return
        if clean not in self._saved_words:
            self._saved_words.insert(0, clean)
            self._refresh_saved_list()
            self.saved_words_changed.emit(list(self._saved_words))

    def _on_insert_saved(self, item) -> None:
        if item is None:
            return
        self.text_builder.add_word_manual(item.text())
        self.sync_from_builder()
        self.buffer_updated.emit()

    def _on_speak_selected(self) -> None:
        item = self.saved_list.currentItem()
        if item is not None and item.text().strip():
            self.speak_text_clicked.emit(item.text().strip())

    def _on_remove_selected(self) -> None:
        row = self.saved_list.currentRow()
        if 0 <= row < len(self._saved_words):
            del self._saved_words[row]
            self._refresh_saved_list()
            self.saved_words_changed.emit(list(self._saved_words))

    def _refresh_saved_list(self) -> None:
        self.saved_list.clear()
        for w in self._saved_words:
            self.saved_list.addItem(w)
