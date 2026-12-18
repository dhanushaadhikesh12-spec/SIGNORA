"""Continuous sign tracking, movement transition detection, and sequence segmentation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from asl.temporal_classifier import TemporalFrameSample
from detection.models import DetectedHand, DetectedPose, INDEX_TIP, PINKY_TIP, WRIST


@dataclass
class ContinuousSignSegment:
    """Segmented sign window bounded by detected start and end transitions."""

    start_t: float
    end_t: float
    samples: list[TemporalFrameSample] = field(default_factory=list)


@dataclass
class ContinuousTrackingUpdate:
    """Per-frame output from ContinuousSignTracker."""

    state: str  # "IDLE" | "SIGNING" | "TRANSITION"
    wrist_speed: float
    sign_started: bool = False
    sign_ended: bool = False
    completed_segment: ContinuousSignSegment | None = None
    active_duration_s: float = 0.0


class ContinuousSignTracker:
    """Segments continuous signing streams into isolated sign sequences using wrist kinematics."""

    def __init__(
        self,
        transition_speed_threshold: float = 1.65,
        min_sign_frames: int = 6,
        max_buffer_frames: int = 60,
        end_pause_seconds: float = 0.35,
    ) -> None:
        self.transition_speed_threshold = float(transition_speed_threshold)
        self.min_sign_frames = max(3, int(min_sign_frames))
        self.max_buffer_frames = max(15, int(max_buffer_frames))
        self.end_pause_seconds = float(end_pause_seconds)

        self._state: str = "IDLE"
        self._last_wrist: tuple[float, float] | None = None
        self._last_t: float | None = None
        self._last_seen_t: float = -1e9
        self._active_samples: deque[TemporalFrameSample] = deque(maxlen=self.max_buffer_frames)
        self._sign_start_t: float = 0.0

    def reset(self) -> None:
        """Reset tracking state and active segment buffer."""
        self._state = "IDLE"
        self._last_wrist = None
        self._last_t = None
        self._last_seen_t = -1e9
        self._active_samples.clear()
        self._sign_start_t = 0.0

    def update(
        self,
        hands: Sequence[DetectedHand],
        hand_features: np.ndarray | None,
        timestamp_s: float,
        pose: DetectedPose | None = None,
    ) -> ContinuousTrackingUpdate:
        """Track hand/wrist motion and detect sign start, transition, and end events."""
        if not hands:
            completed: ContinuousSignSegment | None = None
            sign_ended = False
            if self._state == "SIGNING" and (timestamp_s - self._last_seen_t) >= self.end_pause_seconds:
                if len(self._active_samples) >= self.min_sign_frames:
                    completed = ContinuousSignSegment(
                        start_t=self._sign_start_t,
                        end_t=self._last_seen_t,
                        samples=list(self._active_samples),
                    )
                    sign_ended = True
                self._active_samples.clear()
                self._state = "IDLE"
                self._last_wrist = None
                self._last_t = None
            return ContinuousTrackingUpdate(
                state=self._state,
                wrist_speed=0.0,
                sign_ended=sign_ended,
                completed_segment=completed,
            )

        primary = hands[0]
        pts = primary.landmarks[:, :2]
        wrist = (float(pts[WRIST, 0]), float(pts[WRIST, 1]))
        scale = max(primary.hand_size, 0.04)

        wrist_speed = 0.0
        if self._last_wrist is not None and self._last_t is not None:
            dt = max(timestamp_s - self._last_t, 1e-4)
            dist = float(np.hypot(wrist[0] - self._last_wrist[0], wrist[1] - self._last_wrist[1])) / scale
            wrist_speed = dist / dt

        self._last_wrist = wrist
        self._last_t = timestamp_s
        self._last_seen_t = timestamp_s

        sample = TemporalFrameSample(
            timestamp_s=timestamp_s,
            hand_features=hand_features,
            wrist_xy=wrist,
            index_tip_xy=(float(pts[INDEX_TIP, 0]), float(pts[INDEX_TIP, 1])),
            pinky_tip_xy=(float(pts[PINKY_TIP, 0]), float(pts[PINKY_TIP, 1])),
            hand_size=scale,
            pose_landmarks=pose.landmarks if pose is not None else None,
            two_hands_present=len(hands) >= 2,
        )

        # Rapid wrist relocation marks a transition between signs
        if wrist_speed > self.transition_speed_threshold:
            completed = None
            sign_ended = False
            if self._state == "SIGNING" and len(self._active_samples) >= self.min_sign_frames:
                completed = ContinuousSignSegment(
                    start_t=self._sign_start_t,
                    end_t=timestamp_s,
                    samples=list(self._active_samples),
                )
                sign_ended = True
            self._active_samples.clear()
            self._state = "TRANSITION"
            return ContinuousTrackingUpdate(
                state=self._state,
                wrist_speed=wrist_speed,
                sign_ended=sign_ended,
                completed_segment=completed,
            )

        sign_started = False
        if self._state != "SIGNING":
            self._state = "SIGNING"
            self._sign_start_t = timestamp_s
            self._active_samples.clear()
            sign_started = True

        self._active_samples.append(sample)
        return ContinuousTrackingUpdate(
            state=self._state,
            wrist_speed=wrist_speed,
            sign_started=sign_started,
            active_duration_s=max(0.0, timestamp_s - self._sign_start_t),
        )
