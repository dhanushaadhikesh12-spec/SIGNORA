"""Data models and status enums for SIGNBRIDGE AI ASL recognition."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


ASL_ALPHABET: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DYNAMIC_ASL_LETTERS: tuple[str, ...] = ("J", "Z")
STATIC_ASL_LETTERS: tuple[str, ...] = tuple(
    ch for ch in ASL_ALPHABET if ch not in DYNAMIC_ASL_LETTERS
)


class ASLModelStatus(str, Enum):
    """Availability and readiness status of the local ASL classifier model."""

    MODEL_LOADED = "MODEL LOADED"
    MODEL_NOT_FOUND = "MODEL NOT FOUND"
    MODEL_NOT_TRAINED = "MODEL NOT TRAINED"
    LOAD_ERROR = "MODEL LOAD ERROR"


class ConfidenceTier(str, Enum):
    """Three-tier reliability classification for confidence-aware recognition."""

    HIGH_CONFIDENCE = "HIGH CONFIDENCE"
    LOW_CONFIDENCE = "LOW CONFIDENCE"
    UNKNOWN_SIGN = "UNKNOWN SIGN"
    UNAVAILABLE = "UNAVAILABLE"


class RecognitionCapabilityTier(str, Enum):
    """Clarity labels distinguishing implemented vs experimental vs planned Phase 2 features."""

    IMPLEMENTED = "Implemented"
    EXPERIMENTAL = "Experimental"
    PLANNED = "Planned (Phase 2)"


@dataclass(frozen=True)
class ASLPrediction:
    """Single-frame or temporal ASL letter prediction."""

    letter: str
    confidence: float
    source: str  # "static_ml" | "personalized_blend" | "dynamic_trajectory" | "dynamic_vocab" | "none"
    is_dynamic: bool = False
    top_k: list[tuple[str, float]] = field(default_factory=list)
    entropy_norm: float = 0.0
    oov_distance: float = 0.0
    is_out_of_vocabulary: bool = False
    baseline_letter: str = ""
    baseline_confidence: float = 0.0
    personalized_used: bool = False


@dataclass(frozen=True)
class ASLRecognitionResult:
    """Complete output from ASLDetector for UI display and history logging."""

    current_letter: str
    raw_letter: str
    confidence: float
    status_label: str  # e.g. "INSERTED", "STABILIZING", "LOW CONFIDENCE", "UNKNOWN SIGN"
    model_status: ASLModelStatus
    model_message: str
    current_word: str
    sentence_text: str
    suggestions: list[str] = field(default_factory=list)
    inserted_letter: str | None = None
    is_dynamic_motion: bool = False
    hands_detected: int = 0
    confidence_tier: ConfidenceTier = ConfidenceTier.UNAVAILABLE
    confidence_guidance: str = ""
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    baseline_letter: str = ""
    baseline_confidence: float = 0.0
    personalized_used: bool = False
    continuous_state: str = "IDLE"
    dynamic_vocabulary_status: str = "Experimental / No Trained Dynamic Model"
