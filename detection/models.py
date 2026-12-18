"""Typed data models for hand landmarks, finger counting, and 6-7 motion tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

import numpy as np


FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")

# Landmark indices according to MediaPipe 21-point hand model
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# MediaPipe Pose upper-body landmark indices used by HUSS detector
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_ELBOW = 13
POSE_RIGHT_ELBOW = 14
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16

NUMBER_WORDS: dict[int, str] = {
    1: "ONE",
    2: "TWO",
    3: "THREE",
    4: "FOUR",
    5: "FIVE",
}


class GestureType(str, Enum):
    """Recognized gesture category."""

    NONE = "none"
    FINGER_COUNT = "finger_count"
    SIX_SEVEN = "six_seven"
    HUSS = "huss"
    ASL = "asl"


class DetectionStatus(str, Enum):
    """Human-readable status of the recognition pipeline."""

    IDLE = "Idle"
    NO_HAND = "No Hand Detected"
    TRACKING = "Tracking Hand"
    STABILIZING = "Stabilizing Gesture"
    DETECTED = "Gesture Detected"
    COOLDOWN = "Cooldown Active"
    CALIBRATING = "Calibrating 6-7"
    LOW_CONFIDENCE = "Low Confidence / Obscured"


@dataclass
class DetectedHand:
    """Single detected hand with normalized (0..1) landmarks and metadata."""

    hand_index: int
    handedness: Literal["Left", "Right", "Unknown"]
    confidence: float
    landmarks: np.ndarray  # Shape (21, 3) in normalized image coords [x, y, z]
    bbox: tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max) normalized
    hand_size: float  # Distance between wrist (0) and middle MCP (9)
    palm_center: tuple[float, float]


@dataclass
class FingerCountResult:
    """Result of per-finger extension analysis on a single hand."""

    is_valid: bool
    count: int
    finger_states: dict[str, bool] = field(
        default_factory=lambda: {name: False for name in FINGER_NAMES}
    )
    confidence: float = 0.0
    reason: str = ""
    handedness: str = "Unknown"


@dataclass
class MotionAnalysis:
    """Output of the 6-7 vertical oscillation analyzer."""

    detected: bool
    confidence: float
    amplitude: float
    oscillation_cycles: int
    frequency_hz: float
    is_active_motion: bool
    two_hand_synced: bool = False
    direction: int = 0  # -1 up (smaller y), +1 down (larger y), 0 neutral
    wrist_trail: list[tuple[float, float]] = field(default_factory=list)
    reason: str = ""


@dataclass
class DetectedPose:
    """Upper-body pose landmarks used for forearm/chest crossing analysis."""

    landmarks: np.ndarray  # Shape (33, 3) normalized [x, y, z]
    visibility: np.ndarray  # Shape (33,) visibility scores [0..1]
    shoulder_width: float
    chest_center: tuple[float, float]


@dataclass
class HussAnalysis:
    """Output of the HUSS HUSS HUSS cross-and-uncross temporal detector."""

    detected: bool
    confidence: float
    cycles_completed: int
    is_crossed: bool
    in_chest_zone: bool
    wrist_separation: float
    forearms_intersecting: bool
    reason: str = ""
    left_wrist_trail: list[tuple[float, float]] = field(default_factory=list)
    right_wrist_trail: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class GestureDecision:
    """Final output emitted by GestureClassifier for each processed frame."""

    gesture_type: GestureType
    label: str  # e.g. "THREE", "SIX SEVEN!", "HUSS HUSS HUSS!", or ""
    speech_text: str  # Text or trigger label when triggered
    should_speak: bool
    finger_count: int | None
    finger_states: dict[str, bool]
    confidence: float
    status: DetectionStatus
    motion_analysis: MotionAnalysis | None = None
    huss_analysis: HussAnalysis | None = None
    asl_result: Any = None
    hands_detected: int = 0
    timestamp: float = 0.0
