"""Temporal gesture stabilization, mode routing, and speech trigger arbitration."""

from __future__ import annotations

from collections import deque
from typing import Sequence

from app.config import AppConfig, RecognitionMode
from asl.asl_detector import ASLDetector
from asl.models import ASLModelStatus
from detection.finger_counter import FingerCounter
from detection.huss_detector import HussDetector
from detection.models import (
    DetectedHand,
    DetectedPose,
    DetectionStatus,
    FINGER_NAMES,
    FingerCountResult,
    GestureDecision,
    GestureType,
    HussAnalysis,
    MotionAnalysis,
    NUMBER_WORDS,
)
from detection.motion_tracker import MotionTracker


class GestureClassifier:
    """Coordinates finger counting (1-5), 6-7 motion, and HUSS HUSS HUSS detection."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.finger_counter = FingerCounter(
            min_hand_confidence=self.config.detection.min_hand_detection_confidence,
            min_hand_size=self.config.detection.min_hand_size_px_ratio,
        )
        self.motion_tracker = MotionTracker(self.config.motion)
        self.huss_detector = HussDetector(self.config.huss)
        self.asl_detector = ASLDetector(self.config.asl)

        self._count_history: deque[int | None] = deque(
            maxlen=max(1, self.config.detection.finger_stabilization_frames)
        )
        self._last_spoken_count: int | None = None
        self._last_count_speech_t: float = -1e9
        self._last_six_seven_t: float = -1e9
        self._last_huss_t: float = -1e9
        self._suppress_fingers_until: float = -1e9

    def update_config(self, config: AppConfig) -> None:
        """Apply updated configuration dynamically."""
        self.config = config
        self.finger_counter.min_hand_confidence = config.detection.min_hand_detection_confidence
        self.finger_counter.min_hand_size = config.detection.min_hand_size_px_ratio
        self.motion_tracker.update_config(config.motion)
        self.huss_detector.update_config(config.huss)
        self.asl_detector.update_config(config.asl)
        new_len = max(1, config.detection.finger_stabilization_frames)
        if self._count_history.maxlen != new_len:
            self._count_history = deque(list(self._count_history)[-new_len:], maxlen=new_len)

    def reset(self) -> None:
        """Reset stabilization buffers and motion history."""
        self._count_history.clear()
        self._last_spoken_count = None
        self._last_count_speech_t = -1e9
        self._last_six_seven_t = -1e9
        self._last_huss_t = -1e9
        self._suppress_fingers_until = -1e9
        self.motion_tracker.reset()
        self.motion_tracker.reset_cooldown()
        self.huss_detector.reset()
        self.huss_detector.reset_cooldown()
        self.asl_detector.reset()

    def classify(
        self,
        hands: Sequence[DetectedHand],
        timestamp_s: float,
        pose: DetectedPose | None = None,
    ) -> tuple[GestureDecision, list[FingerCountResult]]:
        """Classify current frame's hands/pose into stabilized gesture output and triggers."""
        mode = self.config.mode
        empty_states = {name: False for name in FINGER_NAMES}

        if mode == RecognitionMode.HUSS:
            return self._classify_huss(hands, pose, timestamp_s, empty_states)

        if mode == RecognitionMode.ASL:
            return self._classify_asl(hands, pose, timestamp_s, empty_states)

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

    def _classify_huss(
        self,
        hands: Sequence[DetectedHand],
        pose: DetectedPose | None,
        timestamp_s: float,
        empty_states: dict[str, bool],
    ) -> tuple[GestureDecision, list[FingerCountResult]]:
        """Run independent HUSS HUSS HUSS temporal chest cross-uncross classification."""
        huss_analysis: HussAnalysis = self.huss_detector.update(pose, hands, timestamp_s)

        if huss_analysis.detected:
            self._last_huss_t = timestamp_s
            return (
                GestureDecision(
                    gesture_type=GestureType.HUSS,
                    label="HUSS HUSS HUSS!",
                    speech_text="HUSS HUSS HUSS!",
                    should_speak=True,
                    finger_count=None,
                    finger_states=empty_states,
                    confidence=huss_analysis.confidence,
                    status=DetectionStatus.DETECTED,
                    huss_analysis=huss_analysis,
                    hands_detected=len(hands),
                    timestamp=timestamp_s,
                ),
                [],
            )

        if pose is None:
            status = DetectionStatus.NO_HAND
        elif (timestamp_s - self._last_huss_t) < self.config.huss.cooldown_seconds:
            status = DetectionStatus.COOLDOWN
        else:
            status = DetectionStatus.TRACKING

        return (
            GestureDecision(
                gesture_type=GestureType.NONE,
                label="HUSS HUSS HUSS!" if (timestamp_s - self._last_huss_t) < 1.2 else "",
                speech_text="",
                should_speak=False,
                finger_count=None,
                finger_states=empty_states,
                confidence=huss_analysis.confidence,
                status=status,
                huss_analysis=huss_analysis,
                hands_detected=len(hands),
                timestamp=timestamp_s,
            ),
            [],
        )

    def _classify_asl(
        self,
        hands: Sequence[DetectedHand],
        pose: DetectedPose | None,
        timestamp_s: float,
        empty_states: dict[str, bool],
    ) -> tuple[GestureDecision, list[FingerCountResult]]:
        """Run SIGNBRIDGE AI ASL alphabet & dynamic J/Z classification."""
        asl_res = self.asl_detector.process(hands, timestamp_s, pose=pose)

        if asl_res.inserted_letter:
            status = DetectionStatus.DETECTED
        elif asl_res.hands_detected == 0:
            status = DetectionStatus.NO_HAND
        elif asl_res.status_label == "LOW CONFIDENCE":
            status = DetectionStatus.LOW_CONFIDENCE
        elif asl_res.status_label == "STABILIZING":
            status = DetectionStatus.STABILIZING
        elif asl_res.model_status != ASLModelStatus.MODEL_LOADED and not asl_res.is_dynamic_motion:
            status = DetectionStatus.IDLE
        else:
            status = DetectionStatus.TRACKING

        return (
            GestureDecision(
                gesture_type=GestureType.ASL,
                label=asl_res.current_letter,
                speech_text="",
                should_speak=False,
                finger_count=None,
                finger_states=empty_states,
                confidence=asl_res.confidence,
                status=status,
                asl_result=asl_res,
                hands_detected=asl_res.hands_detected,
                timestamp=timestamp_s,
            ),
            [],
        )
