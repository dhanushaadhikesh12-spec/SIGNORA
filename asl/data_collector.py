"""Interactive ASL data collection, sample curation, export, and experimental user training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import (
    DEFAULT_ASL_COLLECTED_PATH,
    DEFAULT_ASL_EXPERIMENTAL_MODEL_PATH,
    DEFAULT_ASL_MODEL_PATH,
)
from asl.feature_processor import FEATURE_DIM
from asl.model_manager import ASLModelManager
from asl.models import ASLModelStatus


@dataclass
class CollectedSample:
    """One labeled user-recorded ASL landmark sample (static or sequence)."""

    sample_id: str
    label: str
    kind: str  # "static" | "sequence"
    features: list[float] | list[list[float]]
    quality_score: float
    created_at_iso: str


class ASLDataCollector:
    """Manages user-collected ASL samples separately from the production model."""

    def __init__(self, storage_path: Path | str = DEFAULT_ASL_COLLECTED_PATH) -> None:
        self.storage_path = Path(storage_path)
        self.samples: list[CollectedSample] = []
        self.load()

    def load(self) -> None:
        """Load collected samples from local JSON if present."""
        self.samples.clear()
        if not self.storage_path.exists():
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            items = raw.get("samples", []) if isinstance(raw, dict) else []
            for item in items:
                if not isinstance(item, dict):
                    continue
                self.samples.append(
                    CollectedSample(
                        sample_id=str(item["sample_id"]),
                        label=str(item["label"]).upper(),
                        kind=str(item.get("kind", "static")),
                        features=item["features"],
                        quality_score=float(item.get("quality_score", 1.0)),
                        created_at_iso=str(item.get("created_at_iso", "")),
                    )
                )
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            self.samples.clear()

    def save(self) -> None:
        """Persist collected samples locally."""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "samples": [asdict(s) for s in self.samples],
        }
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def add_static_sample(self, label: str, features: np.ndarray, quality_score: float = 1.0) -> CollectedSample:
        """Validate and store a 96-dim static landmark sample."""
        arr = np.asarray(features, dtype=np.float64).reshape(-1)
        if arr.shape != (FEATURE_DIM,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected finite ({FEATURE_DIM},) feature vector")
        clean_label = label.strip().upper()
        if not clean_label:
            raise ValueError("Label must not be empty")

        sample = CollectedSample(
            sample_id=uuid.uuid4().hex[:10],
            label=clean_label,
            kind="static",
            features=[round(float(x), 6) for x in arr],
            quality_score=float(np.clip(quality_score, 0.0, 1.0)),
            created_at_iso=datetime.now(timezone.utc).isoformat(),
        )
        self.samples.append(sample)
        self.save()
        return sample

    def add_sequence_sample(
        self,
        label: str,
        sequence: np.ndarray,
        quality_score: float = 1.0,
    ) -> CollectedSample:
        """Validate and store a (T, 96) dynamic landmark sequence sample."""
        arr = np.asarray(sequence, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] != FEATURE_DIM or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected finite (T>=4, {FEATURE_DIM}) sequence array")
        clean_label = label.strip().upper()
        if not clean_label:
            raise ValueError("Label must not be empty")

        sample = CollectedSample(
            sample_id=uuid.uuid4().hex[:10],
            label=clean_label,
            kind="sequence",
            features=[[round(float(v), 6) for v in row] for row in arr],
            quality_score=float(np.clip(quality_score, 0.0, 1.0)),
            created_at_iso=datetime.now(timezone.utc).isoformat(),
        )
        self.samples.append(sample)
        self.save()
        return sample

    def delete_sample(self, sample_id: str) -> bool:
        """Delete a single sample by ID (e.g., to remove an incorrect recording)."""
        before = len(self.samples)
        self.samples = [s for s in self.samples if s.sample_id != sample_id]
        if len(self.samples) != before:
            self.save()
            return True
        return False

    def clear_all(self) -> None:
        """Remove all collected samples."""
        self.samples.clear()
        if self.storage_path.exists():
            self.storage_path.unlink()

    def label_counts(self, kind: str = "static") -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self.samples:
            if s.kind == kind:
                counts[s.label] = counts.get(s.label, 0) + 1
        return dict(sorted(counts.items()))

    def export_static_dataset(self, output_path: Path, val_ratio: float = 0.2, seed: int = 42) -> dict[str, int]:
        """Export collected static samples into a compressed .npz train/val archive."""
        static_items = [s for s in self.samples if s.kind == "static"]
        if len(static_items) < 4:
            raise ValueError("Collect at least 4 static samples before exporting a dataset.")

        X = np.array([s.features for s in static_items], dtype=np.float64)
        y = np.array([s.label for s in static_items])
        classes = np.array(sorted(set(y)))

        can_stratify = (
            len(classes) > 1
            and int(len(y) * val_ratio) >= len(classes)
            and int(len(y) * (1.0 - val_ratio)) >= len(classes)
        )
        X_tr, X_va, y_tr, y_va = train_test_split(
            X,
            y,
            test_size=val_ratio,
            random_state=seed,
            stratify=y if can_stratify else None,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, X_train=X_tr, X_val=X_va, y_train=y_tr, y_val=y_va, classes=classes)
        return {
            "total_samples": len(static_items),
            "num_classes": len(classes),
            "train_samples": len(X_tr),
            "val_samples": len(X_va),
        }

    def train_experimental_user_model(
        self,
        *,
        base_dataset_path: Path | None = None,
        base_model_path: Path = DEFAULT_ASL_MODEL_PATH,
        output_model_path: Path = DEFAULT_ASL_EXPERIMENTAL_MODEL_PATH,
    ) -> dict[str, Any]:
        """Train an isolated experimental model using collected samples (+ optional base dataset)."""
        static_items = [s for s in self.samples if s.kind == "static"]
        if len(static_items) < 4:
            raise ValueError("Collect at least 4 static samples before training an experimental model.")

        X_user = np.array([s.features for s in static_items], dtype=np.float64)
        y_user = np.array([s.label for s in static_items])

        # Evaluate baseline model on user's collected samples before adaptation
        before_acc: float | None = None
        if base_model_path is not None:
            mgr = ASLModelManager(base_model_path)
            st, _, loaded = mgr.load()
            if st == ASLModelStatus.MODEL_LOADED and loaded is not None and loaded.backend == "sklearn":
                base_preds = np.array([str(p).upper() for p in loaded.estimator.predict(X_user)])
                before_acc = float(accuracy_score(y_user, base_preds))

        # Combine with base dataset if provided (keeps full alphabet coverage while adapting to user!)
        if base_dataset_path is not None and base_dataset_path.exists():
            base = np.load(base_dataset_path, allow_pickle=False)
            X_tr_base = np.asarray(base["X_train"], dtype=np.float64)
            y_tr_base = np.asarray([str(c).upper() for c in base["y_train"]])
            X_train = np.vstack([X_tr_base, X_user, X_user])  # Mildly upweight validated user samples
            y_train = np.concatenate([y_tr_base, y_user, y_user])
        else:
            if len(set(y_user)) < 2:
                raise ValueError("Standalone training requires samples from at least 2 distinct sign labels.")
            X_train = X_user
            y_train = y_user

        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        solver="adam",
                        alpha=1e-3,
                        batch_size=min(128, max(8, len(X_train))),
                        max_iter=250,
                        random_state=42,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
        after_user_acc = float(accuracy_score(y_user, [str(p).upper() for p in pipeline.predict(X_user)]))

        val_acc = after_user_acc
        if base_dataset_path is not None and base_dataset_path.exists():
            base = np.load(base_dataset_path, allow_pickle=False)
            X_val_base = np.asarray(base["X_val"], dtype=np.float64)
            y_val_base = np.asarray([str(c).upper() for c in base["y_val"]])
            if len(X_val_base) > 0:
                val_acc = float(accuracy_score(y_val_base, [str(p).upper() for p in pipeline.predict(X_val_base)]))

        classes = [str(c).upper() for c in pipeline.classes_]
        bundle = {
            "pipeline": pipeline,
            "classes": classes,
            "feature_dim": FEATURE_DIM,
            "trained": True,
            "metadata": {
                "experimental": True,
                "user_samples": int(len(X_user)),
                "before_user_accuracy": before_acc,
                "after_user_accuracy": after_user_acc,
                "val_accuracy": val_acc,
            },
        }
        output_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, output_model_path, compress=3)

        return {
            "output_model_path": str(output_model_path),
            "user_samples": len(X_user),
            "before_user_accuracy": before_acc,
            "after_user_accuracy": after_user_acc,
            "val_accuracy": val_acc,
            "classes": classes,
        }
