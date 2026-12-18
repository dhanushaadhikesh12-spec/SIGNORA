"""Unit tests for ASL fingerspelling word and sentence builder."""

from __future__ import annotations

from asl.text_builder import ASLTextBuilder


def test_word_assembly_backspace_space_and_clear() -> None:
    tb = ASLTextBuilder(autocomplete_enabled=True)

    for ch in "HEL":
        tb.append_letter(ch)
    assert tb.current_word == "HEL"
    assert tb.full_text == "HEL"
    assert "HELLO" in tb.suggestions()

    tb.append_letter("L")
    tb.append_letter("O")
    assert tb.full_text == "HELLO"

    tb.space()
    assert tb.current_word == ""
    assert tb.full_text == "HELLO "

    tb.add_word_manual("world")
    assert tb.full_text == "HELLO WORLD "

    tb.backspace()  # removes trailing space
    tb.backspace()  # removes 'D'
    assert tb.full_text == "HELLO WORL"

    # Active word can be cleared independently of committed text
    tb.set_full_text("HELLO ")
    tb.append_letter("T")
    tb.append_letter("E")
    assert tb.current_word == "TE"
    tb.clear_word()
    assert tb.full_text == "HELLO "

    tb.clear_all()
    assert tb.full_text == ""
    assert tb.current_word == ""


def test_apply_suggestion_and_manual_edit_sync() -> None:
    tb = ASLTextBuilder(autocomplete_enabled=True)
    tb.append_letter("P")
    tb.append_letter("L")
    tb.append_letter("E")
    assert "PLEASE" in tb.suggestions()

    tb.apply_suggestion("PLEASE")
    assert tb.full_text == "PLEASE "

    tb.set_full_text("PLEASE HELP")
    assert tb.committed_text == "PLEASE "
    assert tb.current_word == "HELP"
