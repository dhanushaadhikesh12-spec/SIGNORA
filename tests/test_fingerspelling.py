"""Unit tests for ASL prediction smoothing, confidence gating, and duplicate suppression."""

from __future__ import annotations

from asl.fingerspelling import FingerspellingEngine
from asl.models import ASLPrediction


def test_confidence_threshold_and_smoothing() -> None:
    engine = FingerspellingEngine(
        confidence_threshold=0.75,
        smoothing_window=4,
        insertion_delay_seconds=0.4,
        duplicate_suppression_seconds=0.5,
    )

    # Low-confidence predictions should never insert
    for i in range(15):
        step = engine.process(ASLPrediction("A", 0.55, "static_ml"), i * 0.05)
        assert step.inserted_letter is None
        assert step.status_label == "LOW CONFIDENCE"

    # High-confidence 'H' held past delay inserts once, then stays HELD (no frame-spam)
    inserted: list[str] = []
    for i in range(25):
        t = 1.0 + i * 0.05
        step = engine.process(ASLPrediction("H", 0.92, "static_ml"), t)
        if step.inserted_letter:
            inserted.append(step.inserted_letter)
    assert inserted == ["H"]


def test_double_letter_requires_release_and_spells_hello() -> None:
    engine = FingerspellingEngine(
        confidence_threshold=0.70,
        smoothing_window=3,
        insertion_delay_seconds=0.25,
        duplicate_suppression_seconds=0.35,
        release_frames_required=3,
    )

    word: list[str] = []
    t = 0.0

    def _hold_letter(ch: str, frames: int = 12) -> None:
        nonlocal t
        for _ in range(frames):
            t += 0.05
            step = engine.process(ASLPrediction(ch, 0.90, "static_ml"), t)
            if step.inserted_letter:
                word.append(step.inserted_letter)

    def _release(frames: int = 4) -> None:
        nonlocal t
        for _ in range(frames):
            t += 0.05
            engine.process(None, t)

    _hold_letter("H")
    _hold_letter("E")
    _hold_letter("L")
    # Brief release lets second 'L' insert cleanly
    _release(4)
    _hold_letter("L")
    _hold_letter("O")

    assert "".join(word) == "HELLO"
