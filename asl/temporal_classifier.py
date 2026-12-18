"""Dynamic ASL motion recognition (Phase 1 J/Z trajectories & Phase 2 sequence architecture)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from asl.models import ASLPrediction, RecognitionCapabilityTier
from detection.finger_counter import FingerCounter
from detection.models import (
    DetectedHand,
    DetectedPose,
    INDEX_TIP,
    PINKY_TIP,
)


@dataclass(frozen=True)
class DynamicSignSpec:
    """Metadata describing a dynamic ASL vocabulary sign and its current implementation tier."""

    sign: str
    tier: RecognitionCapabilityTier
    notes: str


# Explicitly separates implemented kinematic trajectories (J, Z) from future Phase 2 vocabulary
DYNAMIC_SIGN_CATALOG: tuple[DynamicSignSpec, ...] = (
    DynamicSignSpec("J", RecognitionCapabilityTier.IMPLEMENTED, "Pinky-extended downward scoop & hook trajectory"),
    DynamicSignSpec("Z", RecognitionCapabilityTier.IMPLEMENTED, "Index-extended horizontal-diagonal-horizontal Z trace"),
    DynamicSignSpec("HELLO", RecognitionCapabilityTier.PLANNED, "Requires sequence model + head/forehead pose context"),
    DynamicSignSpec("THANK YOU", RecognitionCapabilityTier.PLANNED, "Requires face/chin + hand outward trajectory"),
    DynamicSignSpec("PLEASE", RecognitionCapabilityTier.PLANNED, "Requires chest pose + circular palm motion"),
    DynamicSignSpec("HELP", RecognitionCapabilityTier.PLANNED, "Requires two-hand interaction + upward lift"),
    DynamicSignSpec("YES", RecognitionCapabilityTier.PLANNED, "Requires wrist nodding sequence"),
    DynamicSignSpec("NO", RecognitionCapabilityTier.PLANNED, "Requires rapid index-middle-thumb pinch sequence"),
    DynamicSignSpec("SORRY", RecognitionCapabilityTier.PLANNED, "Requires chest pose + circular fist motion"),
    DynamicSignSpec("GOOD", RecognitionCapabilityTier.PLANNED, "Requires face/chin + flat-hand downward transition"),
    DynamicSignSpec("BAD", RecognitionCapabilityTier.PLANNED, "Requires face/chin + downward flip orientation change"),
)


@dataclass
class TemporalFrameSample:
    """Single frame entry stored in the Phase 2 temporal sequence buffer."""

    timestamp_s: float
    hand_features: np.ndarray | None
    wrist_xy: tuple[float, float] | None
    index_tip_xy: tuple[float, float] | None
    pinky_tip_xy: tuple[float, float] | None
    hand_size: float
    pose_landmarks: np.ndarray | None = None
    two_hands_present: bool = False


class TemporalSignSequenceBuffer:
    """Rolling multimodal sequence buffer prepared for Phase 2 LSTM / Temporal-CNN classifiers."""

    def __init__(self, max_frames: int = 45, window_seconds: float = 2.0) -> None:
        self.max_frames = max(10, max_frames)
        self.window_seconds = float(window_seconds)
        self._frames: deque[TemporalFrameSample] = deque(maxlen=self.max_frames)

    def clear(self) -> None:
        self._frames.clear()

    def append(self, sample: TemporalFrameSample) -> None:
        self._frames.append(sample)
        cutoff = sample.timestamp_s - self.window_seconds
        while self._frames and self._frames[0].timestamp_s < cutoff:
            self._frames.popleft()

    def as_feature_sequence(self) -> np.ndarray | None:
        """Return (T, D) tensor of hand features when populated, ready for a sequence model."""
        feats = [s.hand_features for s in self._frames if s.hand_features is not None]
        if len(feats) < 8:
            return None
        return np.stack(feats, axis=0)

    @property
    def samples(self) -> list[TemporalFrameSample]:
        return list(self._frames)


class TemporalASLClassifier:
    """Detects dynamic J & Z letter strokes and houses the Phase 2 sequence model interface."""

    def __init__(self, window_seconds: float = 1.8, cooldown_seconds: float = 1.2) -> None:
        self.window_seconds = float(window_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.sequence_buffer = TemporalSignSequenceBuffer(max_frames=45, window_seconds=window_seconds)
        self._finger_counter = FingerCounter(min_hand_confidence=0.45, min_hand_size=0.05)
        self._last_trigger_t: float = -1e9
        self._sequence_model = None  # Placeholder hook for future trained Phase 2 LSTM/TCN model

    def reset(self) -> None:
        self.sequence_buffer.clear()
        self._last_trigger_t = -1e9

    def has_vocabulary_model(self) -> bool:
        """Phase 2 dynamic vocabulary (HELLO, THANK YOU, etc.) is only active when a trained sequence model is loaded."""
        return self._sequence_model is not None

    def update(
        self,
        hands: Sequence[DetectedHand],
        hand_features: np.ndarray | None,
        timestamp_s: float,
        pose: DetectedPose | None = None,
    ) -> ASLPrediction | None:
        """Track fingertip trajectories for J/Z and maintain multimodal sequence buffer."""
        if not hands:
            if self.sequence_buffer.samples and (timestamp_s - self.sequence_buffer.samples[-1].timestamp_s) > 0.4:
                self.sequence_buffer.clear()
            return None

        primary = hands[0]
        pts = primary.landmarks[:, :2]
        sample = TemporalFrameSample(
            timestamp_s=timestamp_s,
            hand_features=hand_features,
            wrist_xy=(float(pts[0, 0]), float(pts[0, 1])),
            index_tip_xy=(float(pts[INDEX_TIP, 0]), float(pts[INDEX_TIP, 1])),
            pinky_tip_xy=(float(pts[PINKY_TIP, 0]), float(pts[PINKY_TIP, 1])),
            hand_size=max(primary.hand_size, 0.04),
            pose_landmarks=pose.landmarks if pose is not None else None,
            two_hands_present=len(hands) >= 2,
        )
        self.sequence_buffer.append(sample)

        if (timestamp_s - self._last_trigger_t) < self.cooldown_seconds:
            return None

        samples = [s for s in self.sequence_buffer.samples if s.timestamp_s > self._last_trigger_t + 0.2]
        if len(samples) < 12:
            return None

        fc = self._finger_counter.count_fingers(primary)
        if not fc.is_valid:
            return None

        states = fc.finger_states
        pinky_only = (
            states.get("pinky", False)
            and not states.get("index", False)
            and not states.get("middle", False)
            and not states.get("ring", False)
        )
        index_only = (
            states.get("index", False)
            and not states.get("middle", False)
            and not states.get("ring", False)
            and not states.get("pinky", False)
        )

        scale = float(np.median([s.hand_size for s in samples]))

        # 1. Dynamic 'J': pinky extended + downward drop followed by inward/lateral hook & slight upward curl
        if pinky_only:
            pts_p = np.array([s.pinky_tip_xy for s in samples if s.pinky_tip_xy is not None], dtype=np.float64)
            j_conf = self._score_j_trajectory(pts_p, scale)
            if j_conf >= 0.72:
                self._last_trigger_t = timestamp_s
                return ASLPrediction(
                    letter="J",
                    confidence=j_conf,
                    source="dynamic_trajectory",
                    is_dynamic=True,
                    top_k=[("J", j_conf)],
                )

        # 2. Dynamic 'Z': index extended + 3-segment zig-zag (horizontal -> diagonal down-left -> horizontal)
        if index_only:
            pts_i = np.array([s.index_tip_xy for s in samples if s.index_tip_xy is not None], dtype=np.float64)
            z_conf = self._score_z_trajectory(pts_i, scale)
            if z_conf >= 0.72:
                self._last_trigger_t = timestamp_s
                return ASLPrediction(
                    letter="Z",
                    confidence=z_conf,
                    source="dynamic_trajectory",
                    is_dynamic=True,
                    top_k=[("Z", z_conf)],
                )

        return None

    @staticmethod
    def _score_j_trajectory(pts: np.ndarray, scale: float) -> float:
        """Score whether pinky-tip trajectory forms a downward stroke + bottom scoop hook."""
        if len(pts) < 12:
            return 0.0
        rel = (pts - pts[0]) / max(scale, 0.04)
        ys = rel[:, 1]
        xs = rel[:, 0]

        max_y_idx = int(np.argmax(ys))
        down_drop = float(ys[max_y_idx] - ys[0])
        if down_drop < 0.45 or max_y_idx < 3 or max_y_idx > len(pts) - 4:
            return 0.0

        # After reaching the bottom of the J, expect a lateral hook & optional slight upward curve
        hook_dx = abs(float(xs[-1] - xs[max_y_idx]))
        hook_up = float(ys[max_y_idx] - ys[-1])
        if hook_dx < 0.25 or hook_up < 0.04:
            return 0.0

        drop_score = min(down_drop / 0.85, 1.0)
        hook_score = min(hook_dx / 0.55, 1.0)
        curl_score = min(hook_up / 0.25, 1.0)
        return float(np.clip(0.45 * drop_score + 0.35 * hook_score + 0.20 * curl_score, 0.0, 0.96))

    @staticmethod
    def _score_z_trajectory(pts: np.ndarray, scale: float) -> float:
        """Score whether index-tip trajectory forms a 3-stroke Z zig-zag."""
        if len(pts) < 14:
            return 0.0
        rel = (pts - pts[0]) / max(scale, 0.04)
        n = len(rel)
        # Split trajectory into 3 temporal thirds: top stroke, diagonal stroke, bottom stroke
        s1 = rel[: n // 3]
        s2 = rel[n // 3 : (2 * n) // 3]
        s3 = rel[(2 * n) // 3 :]
        if len(s1) < 3 or len(s2) < 3 or len(s3) < 3:
            return 0.0

        d1 = s1[-1] - s1[0]
        d2 = s2[-1] - s2[0]
        d3 = s3[-1] - s3[0]

        # Stroke 1 & Stroke 3 should move roughly in the same horizontal direction,
        # while Stroke 2 reverses horizontally AND moves downward (+y)
        horiz_1 = float(d1[0])
        horiz_2 = float(d2[0])
        horiz_3 = float(d3[0])
        vert_2 = float(d2[1])

        if abs(horiz_1) < 0.30 or abs(horiz_3) < 0.30 or vert_2 < 0.30:
            return 0.0
        # Same horizontal direction for top & bottom strokes, opposite for diagonal
        if (horiz_1 * horiz_3) <= 0.0 or (horiz_1 * horiz_2) >= 0.0:
            return 0.0
        if abs(horiz_2) < 0.25:
            return 0.0

        # Top & bottom strokes should be predominantly horizontal compared to vertical drift
        if abs(float(d1[1])) > abs(horiz_1) * 0.65 or abs(float(d3[1])) > abs(horiz_3) * 0.65:
            return 0.0

        amp_score = min((abs(horiz_1) + abs(horiz_2) + abs(horiz_3) + vert_2) / 2.2, 1.0)
        return float(np.clip(0.68 + 0.28 * amp_score, 0.0, 0.96))
