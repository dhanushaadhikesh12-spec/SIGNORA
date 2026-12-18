"""Train a versioned, confidence-calibrated ASL alphabet classifier with OOV radius tracking."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asl.feature_processor import FEATURE_DIM


MODEL_VERSION = "1.1.0"


def train_asl_model(
    dataset_path: Path,
    output_path: Path,
    hidden_layers: tuple[int, ...] = (128, 64),
    max_iter: int = 350,
    seed: int = 42,
    dataset_source: str = "Marxulia/asl_sign_languages_alphabets_v03",
) -> dict[str, Any]:
    """Train StandardScaler + MLPClassifier, compute OOV radius, and save versioned bundle."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Preprocessed dataset not found at '{dataset_path}'.")

    data = np.load(dataset_path, allow_pickle=False)
    X_train = np.asarray(data["X_train"], dtype=np.float64)
    y_train = np.asarray([str(y).upper() for y in data["y_train"]])
    X_val = np.asarray(data["X_val"], dtype=np.float64)
    y_val = np.asarray([str(y).upper() for y in data["y_val"]])
    X_test = np.asarray(data["X_test"], dtype=np.float64) if "X_test" in data else None
    y_test = np.asarray([str(y).upper() for y in data["y_test"]]) if "y_test" in data else None

    if X_train.ndim != 2 or X_train.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected X_train shape (N, {FEATURE_DIM}), got {X_train.shape}")

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=hidden_layers,
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    batch_size=min(128, max(16, int(len(X_train) * 0.85))),
                    learning_rate_init=1e-3,
                    max_iter=max_iter,
                    early_stopping=len(X_train) >= 100,
                    n_iter_no_change=15,
                    random_state=seed,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    # Compute 99th-percentile standardized Euclidean norm as OOV distribution boundary
    z_train = pipeline.named_steps["scaler"].transform(X_train)
    z_norms = np.linalg.norm(z_train, axis=1)
    oov_radius = float(np.percentile(z_norms, 99.0))

    train_acc = float(accuracy_score(y_train, pipeline.predict(X_train)))
    val_acc = float(accuracy_score(y_val, pipeline.predict(X_val))) if len(X_val) > 0 else train_acc
    test_acc = float(accuracy_score(y_test, pipeline.predict(X_test))) if (X_test is not None and len(X_test) > 0) else None
    classes = [str(c).upper() for c in pipeline.classes_]

    bundle = {
        "pipeline": pipeline,
        "classes": classes,
        "feature_dim": FEATURE_DIM,
        "trained": True,
        "metadata": {
            "version": MODEL_VERSION,
            "trained_at_iso": datetime.now(timezone.utc).isoformat(),
            "dataset_source": dataset_source,
            "train_samples": int(len(X_train)),
            "val_samples": int(len(X_val)),
            "test_samples": int(len(X_test)) if X_test is not None else 0,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "test_accuracy": test_acc,
            "oov_radius": oov_radius,
            "hidden_layers": list(hidden_layers),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)

    return {
        "model_path": str(output_path),
        "version": MODEL_VERSION,
        "classes": classes,
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
        "test_accuracy": test_acc,
        "oov_radius": oov_radius,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train versioned ASL alphabet model.")
    parser.add_argument("--dataset", type=Path, default=Path("data/asl_prepared.npz"))
    parser.add_argument("--output", type=Path, default=Path("models/asl_alphabet_model.joblib"))
    parser.add_argument("--max-iter", type=int, default=350)
    args = parser.parse_args()

    summary = train_asl_model(args.dataset, args.output, max_iter=args.max_iter)
    print(f"Saved trained ASL model v{summary['version']} to: {summary['model_path']}")
    print(f"Classes ({len(summary['classes'])}): {' '.join(summary['classes'])}")
    print(f"Train accuracy: {summary['train_accuracy'] * 100:.2f}%")
    print(f"Validation accuracy: {summary['val_accuracy'] * 100:.2f}%")
    if summary["test_accuracy"] is not None:
        print(f"Held-out test accuracy: {summary['test_accuracy'] * 100:.2f}%")
    print(f"OOV boundary radius (99th pct z-norm): {summary['oov_radius']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
