"""Temporal prediction smoothing, duplicate suppression, and fingerspelling letter insertion."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

from asl.models import ASLPrediction


@dataclass
class FingerspellingStep:
    """Frame-level output from the fingerspelling state machine."""

    stable_letter: str
    raw_letter: str
    confidence: float
    status_label: str  # "READY" | "STABILIZING" | "LOW CONFIDENCE" | "NO HAND" | "HELD"
    inserted_letter: str | None = None
    hold_progress: float = 0.0


class FingerspellingEngine:
    """Smooths frame predictions and inserts letters into a word buffer without frame-spam."""

    def __init__(
        self,
        confidence_threshold: float = 0.70,
        smoothing_window: int = 5,
        insertion_delay_seconds: float = 0.85,
        duplicate_suppression_seconds: float = 0.90,
        release_frames_required: int = 4,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.smoothing_window = max(1, int(smoothing_window))
        self.insertion_delay_seconds = max(0.1, float(insertion_delay_seconds))
        self.duplicate_suppression_seconds = max(0.1, float(duplicate_suppression_seconds))
        self.release_frames_required = max(1, int(release_frames_required))

        self._history: deque[tuple[str, float]] = deque(maxlen=self.smoothing_window)
        self._candidate_letter: str | None = None
        self._candidate_since_t: float = 0.0

        self._last_inserted_letter: str | None = None
        self._last_inserted_at: float = -1e9
        self._awaiting_release: bool = False
        self._non_matching_frames: int = 0

    def update_settings(
        self,
        *,
        confidence_threshold: float,
        smoothing_window: int,
        insertion_delay_seconds: float,
        duplicate_suppression_seconds: float,
    ) -> None:
        """Update stabilization and timing parameters dynamically."""
        self.confidence_threshold = float(confidence_threshold)
        new_win = max(1, int(smoothing_window))
        if new_win != self.smoothing_window:
            self.smoothing_window = new_win
            self._history = deque(list(self._history)[-new_win:], maxlen=new_win)
        self.insertion_delay_seconds = max(0.1, float(insertion_delay_seconds))
        self.duplicate_suppression_seconds = max(0.1, float(duplicate_suppression_seconds))

    def reset(self) -> None:
        """Reset smoothing buffer and insertion locks."""
        self._history.clear()
        self._candidate_letter = None
        self._candidate_since_t = 0.0
        self._last_inserted_letter = None
        self._last_inserted_at = -1e9
        self._awaiting_release = False
        self._non_matching_frames = 0

    def process(self, prediction: ASLPrediction | None, timestamp_s: float) -> FingerspellingStep:
        """Process one prediction (static or dynamic) and emit an insertion event when ready."""
        if prediction is None or not prediction.letter:
            self._history.clear()
            self._candidate_letter = None
            if self._awaiting_release:
                self._non_matching_frames += 1
                if self._non_matching_frames >= self.release_frames_required:
                    self._awaiting_release = False
                    self._non_matching_frames = 0
            return FingerspellingStep(
                stable_letter="",
                raw_letter="",
                confidence=0.0,
                status_label="NO HAND",
            )

        # Dynamic motion signs (J, Z) are single-stroke events; insert directly if confident & past cooldown
        if prediction.is_dynamic:
            self._history.clear()
            self._candidate_letter = None
            if prediction.confidence < self.confidence_threshold:
                return FingerspellingStep(
                    stable_letter="",
                    raw_letter=prediction.letter,
                    confidence=prediction.confidence,
                    status_label="LOW CONFIDENCE",
                )
            can_insert = (
                prediction.letter != self._last_inserted_letter
                or (timestamp_s - self._last_inserted_at) >= self.duplicate_suppression_seconds
            )
            inserted = prediction.letter if can_insert else None
            if inserted is not None:
                self._last_inserted_letter = inserted
                self._last_inserted_at = timestamp_s
                self._awaiting_release = False
            return FingerspellingStep(
                stable_letter=prediction.letter,
                raw_letter=prediction.letter,
                confidence=prediction.confidence,
                status_label="INSERTED" if inserted else "HELD",
                inserted_letter=inserted,
                hold_progress=1.0,
            )

        # Static sign smoothing over recent frames
        self._history.append((prediction.letter, float(prediction.confidence)))

        weighted_scores: Counter[str] = Counter()
        counts: Counter[str] = Counter()
        for ch, conf in self._history:
            weighted_scores[ch] += conf
            counts[ch] += 1

        best_letter, total_score = weighted_scores.most_common(1)[0]
        mean_conf = float(total_score / max(counts[best_letter], 1))

        if mean_conf < self.confidence_threshold:
            self._candidate_letter = None
            if self._awaiting_release:
                self._non_matching_frames += 1
                if self._non_matching_frames >= self.release_frames_required:
                    self._awaiting_release = False
                    self._non_matching_frames = 0
            return FingerspellingStep(
                stable_letter="",
                raw_letter=prediction.letter,
                confidence=mean_conf,
                status_label="LOW CONFIDENCE",
            )

        # Require release before allowing the same letter to insert again
        if self._awaiting_release:
            if best_letter == self._last_inserted_letter:
                self._non_matching_frames = 0
                return FingerspellingStep(
                    stable_letter=best_letter,
                    raw_letter=prediction.letter,
                    confidence=mean_conf,
                    status_label="HELD",
                    hold_progress=1.0,
                )
            self._non_matching_frames += 1
            if self._non_matching_frames >= self.release_frames_required:
                self._awaiting_release = False
                self._non_matching_frames = 0

        # Track continuous hold duration for current candidate letter
        if best_letter != self._candidate_letter:
            self._candidate_letter = best_letter
            self._candidate_since_t = timestamp_s

        held_s = max(0.0, timestamp_s - self._candidate_since_t)
        progress = min(1.0, held_s / self.insertion_delay_seconds)

        if held_s >= self.insertion_delay_seconds:
            if (
                best_letter == self._last_inserted_letter
                and (timestamp_s - self._last_inserted_at) < self.duplicate_suppression_seconds
            ):
                return FingerspellingStep(
                    stable_letter=best_letter,
                    raw_letter=prediction.letter,
                    confidence=mean_conf,
                    status_label="HELD",
                    hold_progress=1.0,
                )

            self._last_inserted_letter = best_letter
            self._last_inserted_at = timestamp_s
            self._awaiting_release = True
            self._non_matching_frames = 0
            return FingerspellingStep(
                stable_letter=best_letter,
                raw_letter=prediction.letter,
                confidence=mean_conf,
                status_label="INSERTED",
                inserted_letter=best_letter,
                hold_progress=1.0,
            )

        return FingerspellingStep(
            stable_letter=best_letter,
            raw_letter=prediction.letter,
            confidence=mean_conf,
            status_label="STABILIZING",
            hold_progress=progress,
        )
