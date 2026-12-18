"""Fingerspelled word and sentence buffer with editing and prefix suggestions."""

from __future__ import annotations


_COMMON_WORDS: tuple[str, ...] = (
    "ABOUT", "AFTER", "AGAIN", "ALL", "ALWAYS", "AND", "ANSWER", "ARE", "ASK",
    "BAD", "BECAUSE", "BEFORE", "BETTER", "BOOK", "BROTHER", "BYE",
    "CALL", "CAN", "COME", "COOL",
    "DAY", "DO", "DOCTOR", "DRINK",
    "EAT", "ENGLISH", "EXCUSE",
    "FAMILY", "FINE", "FOOD", "FOR", "FRIEND", "FROM",
    "GO", "GOOD", "GOODBYE", "GREAT",
    "HAPPY", "HAVE", "HELLO", "HELP", "HERE", "HOME", "HOW", "HUNGRY",
    "JUST", "KNOW", "LEARN", "LIKE", "LOVE",
    "ME", "MEET", "MORNING", "MOTHER", "MY",
    "NAME", "NEED", "NICE", "NIGHT", "NO", "NOW",
    "OKAY", "OPEN",
    "PLEASE", "PRACTICE",
    "QUESTION",
    "READ", "READY", "RIGHT",
    "SCHOOL", "SEE", "SIGN", "SISTER", "SORRY", "SPEAK", "STOP", "STUDY",
    "TEACHER", "THANK", "THANKS", "THAT", "THE", "THERE", "THEY", "THIS", "TIME", "TODAY", "TOMORROW",
    "UNDERSTAND",
    "WAIT", "WANT", "WATER", "WE", "WELCOME", "WHAT", "WHEN", "WHERE", "WHO", "WHY", "WITH", "WORK", "WRITE",
    "YES", "YESTERDAY", "YOU", "YOUR",
)


class ASLTextBuilder:
    """Manages assembled fingerspelled words, sentence text, and prefix suggestions."""

    def __init__(self, autocomplete_enabled: bool = True) -> None:
        self.autocomplete_enabled = bool(autocomplete_enabled)
        self._committed_text: str = ""
        self._current_word: str = ""

    @property
    def current_word(self) -> str:
        return self._current_word

    @property
    def committed_text(self) -> str:
        return self._committed_text

    @property
    def full_text(self) -> str:
        return f"{self._committed_text}{self._current_word}"

    def append_letter(self, letter: str) -> str:
        """Append one recognized letter to the active word."""
        clean = letter.strip().upper()
        if clean:
            self._current_word += clean
        return self.full_text

    def space(self) -> str:
        """Commit current word with a trailing space."""
        if self._current_word:
            self._committed_text += self._current_word + " "
            self._current_word = ""
        elif self._committed_text and not self._committed_text.endswith(" "):
            self._committed_text += " "
        return self.full_text

    def backspace(self) -> str:
        """Remove the last character from current word or committed text."""
        if self._current_word:
            self._current_word = self._current_word[:-1]
        elif self._committed_text:
            self._committed_text = self._committed_text[:-1]
        return self.full_text

    def add_word_manual(self, word: str) -> str:
        """Append a manually typed word to the text buffer."""
        clean = word.strip().upper()
        if not clean:
            return self.full_text
        if self._current_word:
            self.space()
        if self._committed_text and not self._committed_text.endswith(" "):
            self._committed_text += " "
        self._committed_text += clean + " "
        return self.full_text

    def apply_suggestion(self, word: str) -> str:
        """Complete the current word using a suggested English word."""
        clean = word.strip().upper()
        if not clean:
            return self.full_text
        self._committed_text += clean + " "
        self._current_word = ""
        return self.full_text

    def set_full_text(self, text: str) -> None:
        """Synchronize buffer when user manually edits the sentence field."""
        if not text:
            self._committed_text = ""
            self._current_word = ""
            return
        if text.endswith(" "):
            self._committed_text = text
            self._current_word = ""
        else:
            last_space = text.rfind(" ")
            if last_space >= 0:
                self._committed_text = text[: last_space + 1]
                self._current_word = text[last_space + 1 :]
            else:
                self._committed_text = ""
                self._current_word = text

    def clear_word(self) -> str:
        """Clear only the current active word."""
        self._current_word = ""
        return self.full_text

    def clear_all(self) -> str:
        """Clear both active word and committed sentence buffer."""
        self._committed_text = ""
        self._current_word = ""
        return ""

    def suggestions(self, limit: int = 4) -> list[str]:
        """Return matching word completions for the active prefix."""
        if not self.autocomplete_enabled or not self._current_word:
            return []
        prefix = self._current_word.upper()
        matches = [w for w in _COMMON_WORDS if w.startswith(prefix) and w != prefix]
        return matches[: max(0, limit)]
