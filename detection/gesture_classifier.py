"""Temporal gesture stabilization, mode routing, and speech trigger arbitration."""

from __future__ import annotations

from collections import deque
from typing import Sequence

from app.config import AppConfig, RecognitionMode
from detection.finger_counter import FingerCounter
from detection.models import (
    DetectedHand,
    DetectionStatus,
    FINGER_NAMES,
    FingerCountResult,
    GestureDecision,
    GestureType,
    MotionAnalysis,
    NUMBER_WORDS,
)
from detection.motion_tracker import MotionTracker


class GestureClassifier:
    """Coordinates finger counting (1-5) and 6-7 motion detection with stabilization and cooldown."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.finger_counter = FingerCounter(
            min_hand_confidence=self.config.detection.min_hand_detection_confidence,
            min_hand_size=self.config.detection.min_hand_size_px_ratio,
        )
        self.motion_tracker = MotionTracker(self.config.motion)

        self._count_history: deque[int | None] = deque(
            maxlen=max(1, self.config.detection.finger_stabilization_frames)
        )
        self._last_spoken_count: int | None = None
        self._last_count_speech_t: float = -1e9
        self._last_six_seven_t: float = -1e9
        self._suppress_fingers_until: float = -1e9

    def update_config(self, config: AppConfig) -> None:
        """Apply updated configuration dynamically."""
        self.config = config
        self.finger_counter.min_hand_confidence = config.detection.min_hand_detection_confidence
        self.finger_counter.min_hand_size = config.detection.min_hand_size_px_ratio
        self.motion_tracker.update_config(config.motion)
        new_len = max(1, config.detection.finger_stabilization_frames)
        if self._count_history.maxlen != new_len:
            self._count_history = deque(list(self._count_history)[-new_len:], maxlen=new_len)

    def reset(self) -> None:
        """Reset stabilization buffers and motion history."""
        self._count_history.clear()
        self._last_spoken_count = None
        self._last_count_speech_t = -1e9
        self._last_six_seven_t = -1e9
        self._suppress_fingers_until = -1e9
        self.motion_tracker.reset()
        self.motion_tracker.reset_cooldown()

    def classify(
        self,
        hands: Sequence[DetectedHand],
        timestamp_s: float,
    ) -> tuple[GestureDecision, list[FingerCountResult]]:
        """Classify current frame's hands into stabilized gesture output and speech triggers."""
        mode = self.config.mode
        empty_states = {name: False for name in FINGER_NAMES}

        if mode == RecognitionMode.IDLE:
            return (
                GestureDecision(
                    gesture_type=GestureType.NONE,
                    label="",
                    speech_text="",
                    should_speak=False,
                    finger_count=None,
                    finger_states=empty_states,
                    confidence=0.0,
                    status=DetectionStatus.IDLE,
                    hands_detected=len(hands),
                    timestamp=timestamp_s,
                ),
                [],
            )

        if not hands:
            self._count_history.append(None)
            # Reset held-gesture tracking once hand is gone for a brief sequence
            if all(v is None for v in self._count_history):
                self._last_spoken_count = None
            if mode in (RecognitionMode.SIX_SEVEN, RecognitionMode.BOTH):
                self.motion_tracker.update([], timestamp_s)
            return (
                GestureDecision(
                    gesture_type=GestureType.NONE,
                    label="",
                    speech_text="",
                    should_speak=False,
                    finger_count=None,
                    finger_states=empty_states,
                    confidence=0.0,
                    status=DetectionStatus.NO_HAND,
                    hands_detected=0,
                    timestamp=timestamp_s,
                ),
                [],
            )

        # Evaluate per-hand finger counts (for visual highlighting even if mode is 6-7)
        finger_results = [self.finger_counter.count_fingers(hand) for hand in hands]
        primary_fc = finger_results[0]

        # 1. Check 6-7 Motion Recognition when enabled
        motion_analysis: MotionAnalysis | None = None
        if mode in (RecognitionMode.SIX_SEVEN, RecognitionMode.BOTH):
            motion_analysis = self.motion_tracker.update(hands, timestamp_s)
            if motion_analysis.is_active_motion:
                # Suppress accidental finger-count announcements during active 6-7 bouncing
                self._suppress_fingers_until = max(self._suppress_fingers_until, timestamp_s + 0.45)
                self._count_history.clear()

            if motion_analysis.detected:
                self._last_six_seven_t = timestamp_s
                self._suppress_fingers_until = timestamp_s + 0.85
                self._last_spoken_count = None
                return (
                    GestureDecision(
                        gesture_type=GestureType.SIX_SEVEN,
                        label="SIX SEVEN!",
                        speech_text="SIX SEVEN!",
                        should_speak=True,
                        finger_count=primary_fc.count if primary_fc.is_valid else None,
                        finger_states=primary_fc.finger_states if primary_fc.is_valid else empty_states,
                        confidence=motion_analysis.confidence,
                        status=DetectionStatus.DETECTED,
                        motion_analysis=motion_analysis,
                        hands_detected=len(hands),
                        timestamp=timestamp_s,
                    ),
                    finger_results,
                )

        # 2. Check Finger Counting (1-5) when enabled
        if mode in (RecognitionMode.FINGER_COUNT, RecognitionMode.BOTH):
            # Hold recent SIX SEVEN! display briefly after trigger before reverting to finger counts
            if (timestamp_s - self._last_six_seven_t) < 1.1:
                return (
                    GestureDecision(
                        gesture_type=GestureType.SIX_SEVEN,
                        label="SIX SEVEN!",
                        speech_text="",
                        should_speak=False,
                        finger_count=primary_fc.count if primary_fc.is_valid else None,
                        finger_states=primary_fc.finger_states if primary_fc.is_valid else empty_states,
                        confidence=motion_analysis.confidence if motion_analysis else 0.9,
                        status=DetectionStatus.COOLDOWN,
                        motion_analysis=motion_analysis,
                        hands_detected=len(hands),
                        timestamp=timestamp_s,
                    ),
                    finger_results,
                )

            if timestamp_s < self._suppress_fingers_until:
                return (
                    GestureDecision(
                        gesture_type=GestureType.NONE,
                        label="",
                        speech_text="",
                        should_speak=False,
                        finger_count=None,
                        finger_states=empty_states,
                        confidence=motion_analysis.confidence if motion_analysis else 0.0,
                        status=DetectionStatus.TRACKING,
                        motion_analysis=motion_analysis,
                        hands_detected=len(hands),
                        timestamp=timestamp_s,
                    ),
                    finger_results,
                )

            if not primary_fc.is_valid:
                self._count_history.append(None)
                return (
                    GestureDecision(
                        gesture_type=GestureType.NONE,
                        label="",
                        speech_text="",
                        should_speak=False,
                        finger_count=None,
                        finger_states=empty_states,
                        confidence=primary_fc.confidence,
                        status=DetectionStatus.LOW_CONFIDENCE,
                        motion_analysis=motion_analysis,
                        hands_detected=len(hands),
                        timestamp=timestamp_s,
                    ),
                    finger_results,
                )

            self._count_history.append(primary_fc.count)
            needed = self._count_history.maxlen or 5
            is_stable = (
                len(self._count_history) == needed
                and all(c == primary_fc.count for c in self._count_history)
            )

            if is_stable and 1 <= primary_fc.count <= 5:
                word = NUMBER_WORDS[primary_fc.count]
                cooldown_ok = (
                    timestamp_s - self._last_count_speech_t
                ) >= self.config.speech.cooldown_seconds
                changed_from_held = primary_fc.count != self._last_spoken_count
                should_speak = bool(changed_from_held and cooldown_ok)
                if should_speak:
                    self._last_spoken_count = primary_fc.count
                    self._last_count_speech_t = timestamp_s

                return (
                    GestureDecision(
                        gesture_type=GestureType.FINGER_COUNT,
                        label=word,
                        speech_text=word if should_speak else "",
                        should_speak=should_speak,
                        finger_count=primary_fc.count,
                        finger_states=primary_fc.finger_states,
                        confidence=primary_fc.confidence,
                        status=DetectionStatus.DETECTED,
                        motion_analysis=motion_analysis,
                        hands_detected=len(hands),
                        timestamp=timestamp_s,
                    ),
                    finger_results,
                )

            # Valid hand, 0 fingers or still stabilizing
            if is_stable and primary_fc.count == 0:
                self._last_spoken_count = None

            return (
                GestureDecision(
                    gesture_type=GestureType.NONE,
                    label="",
                    speech_text="",
                    should_speak=False,
                    finger_count=primary_fc.count,
                    finger_states=primary_fc.finger_states,
                    confidence=primary_fc.confidence,
                    status=DetectionStatus.STABILIZING if 1 <= primary_fc.count <= 5 else DetectionStatus.TRACKING,
                    motion_analysis=motion_analysis,
                    hands_detected=len(hands),
                    timestamp=timestamp_s,
                ),
                finger_results,
            )

        # SIX_SEVEN only mode when not triggered
        return (
            GestureDecision(
                gesture_type=GestureType.NONE,
                label="SIX SEVEN!" if (timestamp_s - self._last_six_seven_t) < 1.1 else "",
                speech_text="",
                should_speak=False,
                finger_count=primary_fc.count if primary_fc.is_valid else None,
                finger_states=primary_fc.finger_states if primary_fc.is_valid else empty_states,
                confidence=motion_analysis.confidence if motion_analysis else 0.0,
                status=(
                    DetectionStatus.COOLDOWN
                    if (timestamp_s - self._last_six_seven_t) < self.config.motion.cooldown_seconds
                    else DetectionStatus.TRACKING
                ),
                motion_analysis=motion_analysis,
                hands_detected=len(hands),
                timestamp=timestamp_s,
            ),
            finger_results,
        )
