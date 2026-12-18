"""Static ASL alphabet classifier with confidence calibration, OOV distance, and personalization."""

from __future__ import annotations

import numpy as np

from asl.confidence import calibrate_probabilities, normalized_entropy
from asl.model_manager import LoadedASLModel
from asl.models import ASLPrediction, DYNAMIC_ASL_LETTERS
from asl.personalization import ASLPersonalizer


def _predict_numpy_mlp(bundle: dict[str, object], vec: np.ndarray) -> np.ndarray:
    """Forward pass through exported StandardScaler + ReLU MLP weights."""
    mean = np.asarray(bundle["scaler_mean"], dtype=np.float64)
    scale = np.asarray(bundle["scaler_scale"], dtype=np.float64)
    weights: list[np.ndarray] = bundle["weights"]  # type: ignore[assignment]
    biases: list[np.ndarray] = bundle["biases"]  # type: ignore[assignment]

    x = (vec - mean) / np.where(scale > 1e-8, scale, 1.0)
    for i, (w, b) in enumerate(zip(weights, biases)):
        x = x @ w + b
        if i < len(weights) - 1:
            x = np.maximum(x, 0.0)
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    probs = exp_x / np.sum(exp_x, axis=1, keepdims=True)
    return probs[0]


class StaticASLClassifier:
    """Runs calibrated inference on 96-dim features with optional user personalization."""

    def __init__(
        self,
        loaded_model: LoadedASLModel | None = None,
        personalizer: ASLPersonalizer | None = None,
    ) -> None:
        self._model = loaded_model
        self._personalizer = personalizer

    @property
    def is_ready(self) -> bool:
        """Return True if a trained model is loaded."""
        return self._model is not None

    def set_model(self, loaded_model: LoadedASLModel | None) -> None:
        """Update the active loaded model."""
        self._model = loaded_model

    def set_personalizer(self, personalizer: ASLPersonalizer | None) -> None:
        """Attach or detach user-specific prototype adapter."""
        self._personalizer = personalizer

    def predict(
        self,
        features: np.ndarray,
        top_k: int = 3,
        use_personalization: bool = True,
    ) -> ASLPrediction | None:
        """Predict static ASL letter with calibrated confidence, OOV ratio, and alternatives."""
        if self._model is None:
            return None

        vec = np.asarray(features, dtype=np.float64).reshape(1, -1)
        if vec.shape[1] != self._model.feature_dim or not np.all(np.isfinite(vec)):
            return None

        classes = self._model.classes
        oov_ratio = 0.0

        if self._model.backend == "sklearn":
            est = self._model.estimator
            if hasattr(est, "predict_proba"):
                raw_probs = np.asarray(est.predict_proba(vec)[0], dtype=np.float64)
            else:
                pred_label = str(est.predict(vec)[0]).upper()
                raw_probs = np.array([1.0 if c == pred_label else 0.0 for c in classes], dtype=np.float64)

            # Compute normalized OOV distance ratio if scaler & oov_radius exist
            oov_radius = self._model.metadata.get("oov_radius")
            if isinstance(oov_radius, (int, float)) and oov_radius > 0 and hasattr(est, "named_steps"):
                scaler = est.named_steps.get("scaler")
                if scaler is not None:
                    z = scaler.transform(vec)[0]
                    dist = float(np.linalg.norm(z))
                    oov_ratio = dist / float(oov_radius)
        elif self._model.backend == "numpy_mlp":
            raw_probs = _predict_numpy_mlp(self._model.estimator, vec)
            oov_radius = self._model.metadata.get("oov_radius")
            if isinstance(oov_radius, (int, float)) and oov_radius > 0:
                mean = np.asarray(self._model.estimator["scaler_mean"], dtype=np.float64)
                scale = np.asarray(self._model.estimator["scaler_scale"], dtype=np.float64)
                z = ((vec - mean) / np.where(scale > 1e-8, scale, 1.0))[0]
                oov_ratio = float(np.linalg.norm(z)) / float(oov_radius)
        elif self._model.backend == "keras":
            raw_probs = np.asarray(self._model.estimator.predict(vec, verbose=0)[0], dtype=np.float64)
        else:
            return None

        if raw_probs.shape[0] != len(classes):
            return None

        # Gentle temperature calibration (temperature=1.2) prevents overconfident raw softmax spikes
        base_probs = calibrate_probabilities(raw_probs, temperature=1.20)

        # Mask out dynamic J and Z from static classification
        base_masked = self._mask_dynamic(base_probs, classes)
        base_idx = int(np.argmax(base_masked))
        baseline_letter = classes[base_idx]
        baseline_conf = float(base_masked[base_idx])

        # Apply optional user-specific prototype adaptation
        final_probs = base_probs
        personalized_used = False
        if use_personalization and self._personalizer is not None:
            final_probs, personalized_used = self._personalizer.adapt_probabilities(
                features=vec[0],
                classes=classes,
                base_probs=base_probs,
            )

        final_masked = self._mask_dynamic(final_probs, classes)
        best_idx = int(np.argmax(final_masked))
        best_conf = float(final_masked[best_idx])
        ent_norm = normalized_entropy(final_masked)

        order = np.argsort(final_masked)[::-1][: max(1, top_k)]
        top_items = [(classes[int(i)], float(final_masked[int(i)])) for i in order]

        return ASLPrediction(
            letter=classes[best_idx],
            confidence=best_conf,
            source="personalized_blend" if personalized_used else "static_ml",
            is_dynamic=False,
            top_k=top_items,
            entropy_norm=ent_norm,
            oov_distance=oov_ratio,
            is_out_of_vocabulary=bool(oov_ratio > 1.45 and not personalized_used),
            baseline_letter=baseline_letter,
            baseline_confidence=baseline_conf,
            personalized_used=personalized_used,
        )

    @staticmethod
    def _mask_dynamic(probs: np.ndarray, classes: tuple[str, ...]) -> np.ndarray:
        masked = probs.copy()
        for idx, ch in enumerate(classes):
            if ch in DYNAMIC_ASL_LETTERS:
                masked[idx] = 0.0
        total = float(masked.sum())
        if total > 1e-9:
            return masked / total
        return probs
