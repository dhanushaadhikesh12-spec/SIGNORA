"""Confidence-aware calibration, entropy/OOV rejection, and reliability assessment."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from asl.models import ASLPrediction, ConfidenceTier


@dataclass(frozen=True)
class ConfidenceAssessment:
    """Three-tier reliability verdict with user-facing guidance and alternatives."""

    tier: ConfidenceTier
    accepted_letter: str
    candidate_letter: str
    calibrated_confidence: float
    guidance: str
    alternatives: list[tuple[str, float]] = field(default_factory=list)


def calibrate_probabilities(
    probs: np.ndarray,
    temperature: float = 1.25,
) -> np.ndarray:
    """Apply gentle temperature scaling to raw softmax/MLP probabilities to reduce overconfidence."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-9, 1.0)
    if abs(temperature - 1.0) < 1e-6:
        return p / float(p.sum())
    logits = np.log(p) / max(float(temperature), 0.1)
    logits -= float(np.max(logits))
    exp_l = np.exp(logits)
    return exp_l / float(np.sum(exp_l))


def normalized_entropy(probs: np.ndarray) -> float:
    """Compute normalized Shannon entropy in [0.0, 1.0]; 1.0 means completely uniform/uncertain."""
    p = np.asarray(probs, dtype=np.float64)
    k = len(p)
    if k <= 1:
        return 0.0
    p_pos = p[p > 1e-12]
    ent = -float(np.sum(p_pos * np.log(p_pos)))
    return float(np.clip(ent / math.log(k), 0.0, 1.0))


class ConfidenceEvaluator:
    """Evaluates whether an ASL prediction is HIGH CONFIDENCE, LOW CONFIDENCE, or UNKNOWN SIGN."""

    def __init__(
        self,
        high_threshold: float = 0.70,
        low_threshold: float = 0.42,
        max_entropy: float = 0.78,
        oov_distance_limit: float = 1.45,
    ) -> None:
        self.high_threshold = float(high_threshold)
        self.low_threshold = float(low_threshold)
        self.max_entropy = float(max_entropy)
        self.oov_distance_limit = float(oov_distance_limit)

    def update_thresholds(self, high_threshold: float, low_threshold: float) -> None:
        self.high_threshold = float(high_threshold)
        self.low_threshold = min(float(low_threshold), self.high_threshold - 0.05)

    def assess(self, prediction: ASLPrediction | None) -> ConfidenceAssessment:
        """Classify prediction reliability into HIGH CONFIDENCE, LOW CONFIDENCE, or UNKNOWN SIGN."""
        if prediction is None or not prediction.letter:
            return ConfidenceAssessment(
                tier=ConfidenceTier.UNKNOWN_SIGN,
                accepted_letter="",
                candidate_letter="",
                calibrated_confidence=0.0,
                guidance="Unable to recognize confidently.",
                alternatives=[],
            )

        conf = float(prediction.confidence)
        alts = list(prediction.top_k[:3])

        # OOV / excessive uncertainty check
        if prediction.is_out_of_vocabulary or (
            prediction.oov_distance > 0.0 and prediction.oov_distance > self.oov_distance_limit
        ):
            return ConfidenceAssessment(
                tier=ConfidenceTier.UNKNOWN_SIGN,
                accepted_letter="",
                candidate_letter=prediction.letter,
                calibrated_confidence=min(conf, 0.35),
                guidance="Unknown sign — outside trained ASL pose distribution.",
                alternatives=alts,
            )

        if prediction.entropy_norm > self.max_entropy and conf < self.high_threshold:
            return ConfidenceAssessment(
                tier=ConfidenceTier.UNKNOWN_SIGN,
                accepted_letter="",
                candidate_letter=prediction.letter,
                calibrated_confidence=conf,
                guidance="Unable to recognize confidently.",
                alternatives=alts,
            )

        if conf >= self.high_threshold:
            return ConfidenceAssessment(
                tier=ConfidenceTier.HIGH_CONFIDENCE,
                accepted_letter=prediction.letter,
                candidate_letter=prediction.letter,
                calibrated_confidence=conf,
                guidance=f"Recognized: {prediction.letter}",
                alternatives=alts,
            )

        if conf >= self.low_threshold:
            return ConfidenceAssessment(
                tier=ConfidenceTier.LOW_CONFIDENCE,
                accepted_letter="",
                candidate_letter=prediction.letter,
                calibrated_confidence=conf,
                guidance=f"Possible sign: {prediction.letter} — Please repeat the sign.",
                alternatives=alts,
            )

        return ConfidenceAssessment(
            tier=ConfidenceTier.UNKNOWN_SIGN,
            accepted_letter="",
            candidate_letter=prediction.letter,
            calibrated_confidence=conf,
            guidance="Unable to recognize confidently.",
            alternatives=alts,
        )
