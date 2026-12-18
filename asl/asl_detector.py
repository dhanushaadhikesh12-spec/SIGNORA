"""High-level SIGNBRIDGE AI Adaptive ASL Reader pipeline orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from app.config import ASLConfig, DEFAULT_ASL_DYNAMIC_MODEL_PATH, DEFAULT_ASL_MODEL_PATH, DEFAULT_ASL_PERSONALIZATION_PATH
from asl.confidence import ConfidenceEvaluator
from asl.continuous_tracker import ContinuousSignTracker
from asl.dynamic_vocabulary import DynamicVocabularyClassifier
from asl.feature_processor import ASLFeatureProcessor
from asl.fingerspelling import FingerspellingEngine
from asl.model_manager import ASLModelManager
from asl.models import (
    ASLModelStatus,
    ASLPrediction,
    ASLRecognitionResult,
    ConfidenceTier,
)
from asl.personalization import ASLPersonalizer
from asl.static_classifier import StaticASLClassifier
from asl.temporal_classifier import TemporalASLClassifier
from asl.text_builder import ASLTextBuilder
from detection.models import DetectedHand, DetectedPose


class ASLDetector:
    """Combines feature extraction, ML inference, personalization, confidence gating, and J/Z + continuous tracking."""

    def __init__(self, config: ASLConfig | None = None) -> None:
        self.config = config or ASLConfig()
        self.feature_processor = ASLFeatureProcessor()
        self.model_manager = ASLModelManager(self.config.model_path or DEFAULT_ASL_MODEL_PATH)
        self.personalizer = ASLPersonalizer(
            storage_path=self.config.personalization_path or DEFAULT_ASL_PERSONALIZATION_PATH,
            blend_weight=self.config.personalization_blend_weight,
        )
        self.static_classifier = StaticASLClassifier(personalizer=self.personalizer)
        self.confidence_evaluator = ConfidenceEvaluator(
            high_threshold=self.config.confidence_threshold,
            low_threshold=self.config.low_confidence_threshold,
        )
        self.temporal_classifier = TemporalASLClassifier(
            cooldown_seconds=self.config.duplicate_suppression_seconds
        )
        self.continuous_tracker = ContinuousSignTracker()
        self.dynamic_vocabulary = DynamicVocabularyClassifier(
            self.config.dynamic_model_path or DEFAULT_ASL_DYNAMIC_MODEL_PATH
        )
        self.fingerspelling = FingerspellingEngine(
            confidence_threshold=self.config.confidence_threshold,
            smoothing_window=self.config.prediction_smoothing_frames,
            insertion_delay_seconds=self.config.letter_insertion_delay_seconds,
            duplicate_suppression_seconds=self.config.duplicate_suppression_seconds,
        )
        self.text_builder = ASLTextBuilder(autocomplete_enabled=self.config.autocomplete_enabled)
        self.last_valid_features: np.ndarray | None = None
        self.reload_model()

    def reload_model(self, model_path: str | Path | None = None) -> tuple[ASLModelStatus, str]:
        """Attempt to load the configured local ASL model and update classifier readiness."""
        status, message, loaded = self.model_manager.load(model_path)
        self.static_classifier.set_model(loaded)
        self.dynamic_vocabulary.load(self.config.dynamic_model_path or DEFAULT_ASL_DYNAMIC_MODEL_PATH)
        return status, message

    def reload_personalization(self) -> None:
        """Reload locally saved user personalization prototypes."""
        self.personalizer.load()

    def update_config(self, config: ASLConfig) -> None:
        """Apply updated ASL thresholds, smoothing, personalization, and model path."""
        old_path = self.config.model_path
        old_dyn_path = self.config.dynamic_model_path
        self.config = config
        self.personalizer.blend_weight = float(config.personalization_blend_weight)
        self.confidence_evaluator.update_thresholds(
            high_threshold=config.confidence_threshold,
            low_threshold=config.low_confidence_threshold,
        )
        self.fingerspelling.update_settings(
            confidence_threshold=config.confidence_threshold,
            smoothing_window=config.prediction_smoothing_frames,
            insertion_delay_seconds=config.letter_insertion_delay_seconds,
            duplicate_suppression_seconds=config.duplicate_suppression_seconds,
        )
        self.temporal_classifier.cooldown_seconds = config.duplicate_suppression_seconds
        self.text_builder.autocomplete_enabled = config.autocomplete_enabled
        if config.model_path != old_path:
            self.reload_model(config.model_path)
        if config.dynamic_model_path != old_dyn_path:
            self.dynamic_vocabulary.load(config.dynamic_model_path)

    def reset(self) -> None:
        """Reset temporal buffers without clearing user-assembled text."""
        self.fingerspelling.reset()
        self.temporal_classifier.reset()
        self.continuous_tracker.reset()
        self.last_valid_features = None

    def process(
        self,
        hands: Sequence[DetectedHand],
        timestamp_s: float,
        pose: DetectedPose | None = None,
    ) -> ASLRecognitionResult:
        """Run adaptive ASL recognition on current frame hands and update reliability & fingerspelling."""
        model_status = self.model_manager.status
        model_msg = self.model_manager.message
        dyn_vocab_status = self.dynamic_vocabulary.info.status_text

        if not hands:
            self.last_valid_features = None
            cont_upd = self.continuous_tracker.update([], None, timestamp_s, pose=pose)
            self.temporal_classifier.update([], None, timestamp_s, pose=pose)
            self.fingerspelling.process(None, timestamp_s)

            # Check if a completed continuous segment was just segmented for experimental vocab model
            if cont_upd.completed_segment is not None and self.dynamic_vocabulary.info.is_loaded:
                vocab_pred = self.dynamic_vocabulary.predict_segment(cont_upd.completed_segment)
                if vocab_pred is not None:
                    assessment = self.confidence_evaluator.assess(vocab_pred)
                    return ASLRecognitionResult(
                        current_letter=assessment.accepted_letter or vocab_pred.letter,
                        raw_letter=vocab_pred.letter,
                        confidence=assessment.calibrated_confidence,
                        status_label=assessment.tier.value,
                        model_status=model_status,
                        model_message=model_msg,
                        current_word=self.text_builder.current_word,
                        sentence_text=self.text_builder.full_text,
                        suggestions=self.text_builder.suggestions(),
                        inserted_letter=assessment.accepted_letter or None,
                        is_dynamic_motion=True,
                        hands_detected=0,
                        confidence_tier=assessment.tier,
                        confidence_guidance=assessment.guidance,
                        alternatives=assessment.alternatives,
                        continuous_state=cont_upd.state,
                        dynamic_vocabulary_status=dyn_vocab_status,
                    )

            status_label = (
                model_status.value
                if model_status != ASLModelStatus.MODEL_LOADED
                else "NO HAND"
            )
            return ASLRecognitionResult(
                current_letter="",
                raw_letter="",
                confidence=0.0,
                status_label=status_label,
                model_status=model_status,
                model_message=model_msg,
                current_word=self.text_builder.current_word,
                sentence_text=self.text_builder.full_text,
                suggestions=self.text_builder.suggestions(),
                hands_detected=0,
                confidence_tier=ConfidenceTier.UNAVAILABLE,
                confidence_guidance="Show your hand in view to recognize ASL signs.",
                continuous_state=cont_upd.state,
                dynamic_vocabulary_status=dyn_vocab_status,
            )

        primary = hands[0]
        try:
            features = self.feature_processor.extract(
                primary,
                canonicalize_left=self.config.canonicalize_left_hand,
            )
            self.last_valid_features = features
        except ValueError:
            self.last_valid_features = None
            self.fingerspelling.process(None, timestamp_s)
            return ASLRecognitionResult(
                current_letter="",
                raw_letter="",
                confidence=0.0,
                status_label="UNKNOWN SIGN",
                model_status=model_status,
                model_message=model_msg,
                current_word=self.text_builder.current_word,
                sentence_text=self.text_builder.full_text,
                suggestions=self.text_builder.suggestions(),
                hands_detected=len(hands),
                confidence_tier=ConfidenceTier.UNKNOWN_SIGN,
                confidence_guidance="Unable to recognize confidently (obscured hand).",
                continuous_state="IDLE",
                dynamic_vocabulary_status=dyn_vocab_status,
            )

        # Update continuous sign tracker (sign start / signing / transition / end)
        cont_upd = self.continuous_tracker.update(hands, features, timestamp_s, pose=pose)

        # 1. Dynamic J / Z trajectory check
        dyn_pred: ASLPrediction | None = self.temporal_classifier.update(
            hands=hands,
            hand_features=features,
            timestamp_s=timestamp_s,
            pose=pose,
        )
        if dyn_pred is not None:
            assessment = self.confidence_evaluator.assess(dyn_pred)
            step = self.fingerspelling.process(
                dyn_pred if assessment.tier == ConfidenceTier.HIGH_CONFIDENCE else None,
                timestamp_s,
            )
            if step.inserted_letter:
                self.text_builder.append_letter(step.inserted_letter)
            return ASLRecognitionResult(
                current_letter=step.stable_letter or assessment.candidate_letter,
                raw_letter=dyn_pred.letter,
                confidence=assessment.calibrated_confidence,
                status_label=step.status_label if assessment.tier == ConfidenceTier.HIGH_CONFIDENCE else assessment.tier.value,
                model_status=model_status,
                model_message=model_msg,
                current_word=self.text_builder.current_word,
                sentence_text=self.text_builder.full_text,
                suggestions=self.text_builder.suggestions(),
                inserted_letter=step.inserted_letter,
                is_dynamic_motion=True,
                hands_detected=len(hands),
                confidence_tier=assessment.tier,
                confidence_guidance=assessment.guidance,
                alternatives=assessment.alternatives,
                baseline_letter=dyn_pred.letter,
                baseline_confidence=dyn_pred.confidence,
                continuous_state=cont_upd.state,
                dynamic_vocabulary_status=dyn_vocab_status,
            )

        # 2. If no trained static model is loaded, report exact model status honestly
        if not self.static_classifier.is_ready:
            return ASLRecognitionResult(
                current_letter="",
                raw_letter="",
                confidence=0.0,
                status_label=model_status.value,
                model_status=model_status,
                model_message=model_msg,
                current_word=self.text_builder.current_word,
                sentence_text=self.text_builder.full_text,
                suggestions=self.text_builder.suggestions(),
                hands_detected=len(hands),
                confidence_tier=ConfidenceTier.UNAVAILABLE,
                confidence_guidance=model_msg,
                continuous_state=cont_upd.state,
                dynamic_vocabulary_status=dyn_vocab_status,
            )

        # 3. Static ML inference + optional personalization + confidence-aware gating
        static_pred = self.static_classifier.predict(
            features,
            top_k=3,
            use_personalization=self.config.personalization_enabled,
        )
        assessment = self.confidence_evaluator.assess(static_pred)

        # Only feed HIGH CONFIDENCE frames into fingerspelling insertion;
        # LOW CONFIDENCE & UNKNOWN SIGN are rejected cleanly without corrupting the word buffer.
        if assessment.tier == ConfidenceTier.HIGH_CONFIDENCE and static_pred is not None:
            step = self.fingerspelling.process(static_pred, timestamp_s)
            if step.inserted_letter:
                self.text_builder.append_letter(step.inserted_letter)
            status_label = step.status_label
            display_letter = step.stable_letter or static_pred.letter
            inserted = step.inserted_letter
        else:
            self.fingerspelling.process(None, timestamp_s)
            status_label = assessment.tier.value
            display_letter = assessment.candidate_letter if assessment.tier == ConfidenceTier.LOW_CONFIDENCE else ""
            inserted = None

        return ASLRecognitionResult(
            current_letter=display_letter,
            raw_letter=static_pred.letter if static_pred else "",
            confidence=assessment.calibrated_confidence,
            status_label=status_label,
            model_status=model_status,
            model_message=model_msg,
            current_word=self.text_builder.current_word,
            sentence_text=self.text_builder.full_text,
            suggestions=self.text_builder.suggestions(),
            inserted_letter=inserted,
            is_dynamic_motion=False,
            hands_detected=len(hands),
            confidence_tier=assessment.tier,
            confidence_guidance=assessment.guidance,
            alternatives=assessment.alternatives,
            baseline_letter=static_pred.baseline_letter if static_pred else "",
            baseline_confidence=static_pred.baseline_confidence if static_pred else 0.0,
            personalized_used=static_pred.personalized_used if static_pred else False,
            continuous_state=cont_upd.state,
            dynamic_vocabulary_status=dyn_vocab_status,
        )
