"""Experimental trainer for Phase 7 dynamic ASL vocabulary sequences."""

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
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asl.data_collector import ASLDataCollector
from asl.dynamic_vocabulary import SEQUENCE_FEATURE_DIM, summarize_sequence_features
from asl.temporal_classifier import TemporalFrameSample


def train_dynamic_model_from_collector(
    collector_path: Path,
    output_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train an experimental dynamic ASL vocabulary classifier from recorded sequence samples."""
    collector = ASLDataCollector(collector_path)
    seq_items = [s for s in collector.samples if s.kind == "sequence"]
    if len(seq_items) < 6:
        raise ValueError("Need at least 6 recorded sequence samples across >= 2 vocabulary signs.")

    X_list: list[np.ndarray] = []
    y_list: list[str] = []
    for item in seq_items:
        arr = np.asarray(item.features, dtype=np.float64)
        samples = [
            TemporalFrameSample(
                timestamp_s=i / 30.0,
                hand_features=arr[i],
                wrist_xy=(0.5, 0.5),
                index_tip_xy=None,
                pinky_tip_xy=None,
                hand_size=0.2,
            )
            for i in range(len(arr))
        ]
        vec = summarize_sequence_features(samples)
        if vec is not None:
            X_list.append(vec)
            y_list.append(item.label)

    classes = sorted(set(y_list))
    if len(classes) < 2:
        raise ValueError("Need recorded sequences from at least 2 distinct dynamic signs.")

    X = np.stack(X_list, axis=0)
    y = np.array(y_list)
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, random_state=seed)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=seed)),
        ]
    )
    pipeline.fit(X_tr, y_tr)
    val_acc = float(accuracy_score(y_va, pipeline.predict(X_va))) if len(X_va) > 0 else 0.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "classes": [str(c).upper() for c in pipeline.classes_],
            "feature_dim": SEQUENCE_FEATURE_DIM,
            "trained": True,
            "metadata": {"experimental": True, "val_accuracy": val_acc},
        },
        output_path,
        compress=3,
    )
    return {"model_path": str(output_path), "classes": classes, "val_accuracy": val_acc}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train experimental dynamic ASL vocabulary classifier.")
    parser.add_argument("--collector", type=Path, default=Path("data/user_collected_samples.json"))
    parser.add_argument("--output", type=Path, default=Path("models/asl_dynamic_model.joblib"))
    args = parser.parse_args()

    res = train_dynamic_model_from_collector(args.collector, args.output)
    print(f"Saved experimental dynamic model to: {res['model_path']} (val acc: {res['val_accuracy']*100:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
