"""Train a lightweight Apple-Silicon-friendly ASL alphabet MLP classifier."""

from __future__ import annotations

import argparse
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


def train_asl_model(
    dataset_path: Path,
    output_path: Path,
    hidden_layers: tuple[int, ...] = (128, 64),
    max_iter: int = 350,
    seed: int = 42,
) -> dict[str, Any]:
    """Load preprocessed features, train StandardScaler + MLPClassifier, and save model bundle."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Preprocessed dataset not found at '{dataset_path}'. "
            "Run training/preprocess_dataset.py first."
        )

    data = np.load(dataset_path, allow_pickle=False)
    X_train = np.asarray(data["X_train"], dtype=np.float64)
    y_train = np.asarray(data["y_train"])
    X_val = np.asarray(data["X_val"], dtype=np.float64)
    y_val = np.asarray(data["y_val"])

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
    train_acc = float(accuracy_score(y_train, pipeline.predict(X_train)))
    val_acc = float(accuracy_score(y_val, pipeline.predict(X_val))) if len(X_val) > 0 else train_acc
    classes = [str(c).upper() for c in pipeline.classes_]

    bundle = {
        "pipeline": pipeline,
        "classes": classes,
        "feature_dim": FEATURE_DIM,
        "trained": True,
        "metadata": {
            "train_samples": int(len(X_train)),
            "val_samples": int(len(X_val)),
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "hidden_layers": list(hidden_layers),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)

    return {
        "model_path": str(output_path),
        "classes": classes,
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ASL alphabet classifier from preprocessed features.")
    parser.add_argument("--dataset", type=Path, default=Path("data/asl_features.npz"), help="Preprocessed .npz file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/asl_alphabet_model.joblib"),
        help="Destination model path",
    )
    parser.add_argument("--max-iter", type=int, default=350, help="Maximum training epochs")
    args = parser.parse_args()

    summary = train_asl_model(args.dataset, args.output, max_iter=args.max_iter)
    print(f"Saved trained ASL model to: {summary['model_path']}")
    print(f"Classes ({len(summary['classes'])}): {' '.join(summary['classes'])}")
    print(f"Train accuracy: {summary['train_accuracy'] * 100:.2f}%")
    print(f"Validation accuracy: {summary['val_accuracy'] * 100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
