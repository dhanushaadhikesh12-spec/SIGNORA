"""Model lifecycle manager for loading and validating trained ASL alphabet models."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from asl.feature_processor import FEATURE_DIM
from asl.models import ASLModelStatus


@dataclass
class LoadedASLModel:
    """Container holding a validated trained ASL model and its metadata."""

    backend: str  # "sklearn" | "keras"
    estimator: Any
    classes: tuple[str, ...]
    feature_dim: int
    model_path: Path
    metadata: dict[str, Any] = field(default_factory=dict)


class ASLModelManager:
    """Loads local trained ASL alphabet classifiers and reports accurate readiness status."""

    def __init__(self, model_path: Path | str) -> None:
        self.model_path = Path(model_path)
        self.status: ASLModelStatus = ASLModelStatus.MODEL_NOT_FOUND
        self.message: str = ""
        self.loaded_model: LoadedASLModel | None = None

    def load(self, model_path: Path | str | None = None) -> tuple[ASLModelStatus, str, LoadedASLModel | None]:
        """Inspect and load the local model file without crashing when missing or untrained."""
        if model_path is not None:
            self.model_path = Path(model_path)

        path = self.model_path
        self.loaded_model = None

        if not path.exists():
            self.status = ASLModelStatus.MODEL_NOT_FOUND
            self.message = (
                f"Model file not found at '{path}'. "
                "Prepare an ASL dataset and run training/train_asl_alphabet.py to create a trained model."
            )
            return self.status, self.message, None

        if not path.is_file() or path.stat().st_size == 0:
            self.status = ASLModelStatus.MODEL_NOT_TRAINED
            self.message = f"Model file at '{path}' is empty or invalid."
            return self.status, self.message, None

        suffix = path.suffix.lower()
        try:
            if suffix in (".joblib", ".pkl"):
                return self._load_sklearn_bundle(path)
            if suffix in (".keras", ".h5"):
                return self._load_keras_model(path)
            if suffix == ".npz":
                return self._load_npz_weights(path)
            self.status = ASLModelStatus.LOAD_ERROR
            self.message = f"Unsupported ASL model format '{suffix}'. Expected .joblib, .pkl, .npz, or .keras."
            return self.status, self.message, None
        except Exception as exc:
            self.status = ASLModelStatus.LOAD_ERROR
            self.message = f"Failed to load ASL model from '{path}': {exc}"
            return self.status, self.message, None

    def _load_sklearn_bundle(self, path: Path) -> tuple[ASLModelStatus, str, LoadedASLModel | None]:
        payload = joblib.load(path)
        metadata: dict[str, Any] = {}
        if isinstance(payload, dict):
            estimator = payload.get("pipeline") or payload.get("model")
            classes_raw = payload.get("classes")
            trained_flag = bool(payload.get("trained", estimator is not None))
            feature_dim = int(payload.get("feature_dim", FEATURE_DIM))
            metadata = dict(payload.get("metadata", {}))
        else:
            estimator = payload
            classes_raw = getattr(estimator, "classes_", None)
            trained_flag = classes_raw is not None
            feature_dim = FEATURE_DIM

        if estimator is None or not trained_flag or not classes_raw:
            self.status = ASLModelStatus.MODEL_NOT_TRAINED
            self.message = f"Model file '{path.name}' exists but does not contain a trained classifier."
            return self.status, self.message, None

        if not hasattr(estimator, "predict_proba") and not hasattr(estimator, "predict"):
            self.status = ASLModelStatus.LOAD_ERROR
            self.message = f"Object in '{path.name}' is not a valid scikit-learn classifier."
            return self.status, self.message, None

        if feature_dim != FEATURE_DIM:
            self.status = ASLModelStatus.LOAD_ERROR
            self.message = (
                f"Feature dimension mismatch: model expects {feature_dim}, extractor produces {FEATURE_DIM}."
            )
            return self.status, self.message, None

        classes = tuple(str(c).upper() for c in classes_raw)
        loaded = LoadedASLModel(
            backend="sklearn",
            estimator=estimator,
            classes=classes,
            feature_dim=feature_dim,
            model_path=path,
            metadata=metadata,
        )
        self.loaded_model = loaded
        self.status = ASLModelStatus.MODEL_LOADED
        val_acc = metadata.get("val_accuracy")
        acc_note = f" (val accuracy: {val_acc * 100:.1f}%)" if isinstance(val_acc, (int, float)) else ""
        self.message = f"Loaded {path.name} with {len(classes)} ASL classes{acc_note}."
        return self.status, self.message, loaded

    def _load_keras_model(self, path: Path) -> tuple[ASLModelStatus, str, LoadedASLModel | None]:
        try:
            import tensorflow as tf  # type: ignore[import-not-found]
        except ImportError:
            self.status = ASLModelStatus.LOAD_ERROR
            self.message = (
                f"Found Keras model '{path.name}', but TensorFlow is not installed in this environment. "
                "Use a .joblib scikit-learn model or install TensorFlow."
            )
            return self.status, self.message, None

        model = tf.keras.models.load_model(str(path))
        meta_path = path.with_suffix(".json")
        metadata: dict[str, Any] = {}
        classes_raw: list[str] | None = None
        if meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            classes_raw = metadata.get("classes")

        if not classes_raw:
            self.status = ASLModelStatus.MODEL_NOT_TRAINED
            self.message = f"Keras model '{path.name}' is missing class labels metadata ({meta_path.name})."
            return self.status, self.message, None

        # Verify model output dimension matches classes
        output_shape = getattr(model, "output_shape", None)
        if output_shape and output_shape[-1] != len(classes_raw):
            self.status = ASLModelStatus.LOAD_ERROR
            self.message = "Keras model output size does not match class count."
            return self.status, self.message, None

        # Verify weights are finite / initialized
        weights = model.get_weights()
        if not weights or any(not np.all(np.isfinite(w)) for w in weights):
            self.status = ASLModelStatus.MODEL_NOT_TRAINED
            self.message = f"Keras model '{path.name}' has invalid or uninitialized weights."
            return self.status, self.message, None

        loaded = LoadedASLModel(
            backend="keras",
            estimator=model,
            classes=tuple(str(c).upper() for c in classes_raw),
            feature_dim=int(metadata.get("feature_dim", FEATURE_DIM)),
            model_path=path,
            metadata=metadata,
        )
        self.loaded_model = loaded
        self.status = ASLModelStatus.MODEL_LOADED
        self.message = f"Loaded Keras model {path.name} ({len(loaded.classes)} classes)."
        return self.status, self.message, loaded

    def _load_npz_weights(self, path: Path) -> tuple[ASLModelStatus, str, LoadedASLModel | None]:
        """Load portable pure-NumPy MLP weights exported by training/export_model.py."""
        data = np.load(path, allow_pickle=False)
        if "classes" not in data or "scaler_mean" not in data or "scaler_scale" not in data:
            self.status = ASLModelStatus.MODEL_NOT_TRAINED
            self.message = f"NPZ archive '{path.name}' is missing required weights/classes."
            return self.status, self.message, None

        classes = tuple(str(c).upper() for c in data["classes"])
        n_layers = int(data["num_layers"][0]) if "num_layers" in data else 0
        if n_layers <= 0 or not classes:
            self.status = ASLModelStatus.MODEL_NOT_TRAINED
            self.message = f"NPZ archive '{path.name}' does not contain trained layers."
            return self.status, self.message, None

        weights = [np.asarray(data[f"W_{i}"], dtype=np.float64) for i in range(n_layers)]
        biases = [np.asarray(data[f"b_{i}"], dtype=np.float64) for i in range(n_layers)]
        bundle = {
            "scaler_mean": np.asarray(data["scaler_mean"], dtype=np.float64),
            "scaler_scale": np.asarray(data["scaler_scale"], dtype=np.float64),
            "weights": weights,
            "biases": biases,
        }
        meta_path = path.with_suffix(".json")
        metadata: dict[str, Any] = {}
        if meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        loaded = LoadedASLModel(
            backend="numpy_mlp",
            estimator=bundle,
            classes=classes,
            feature_dim=int(bundle["scaler_mean"].shape[0]),
            model_path=path,
            metadata=metadata,
        )
        self.loaded_model = loaded
        self.status = ASLModelStatus.MODEL_LOADED
        self.message = f"Loaded NumPy MLP weights {path.name} ({len(classes)} classes)."
        return self.status, self.message, loaded
