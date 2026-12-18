"""Export a trained ASL joblib pipeline into portable NumPy weights + JSON model card."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from asl.model_manager import ASLModelManager
from asl.models import ASLModelStatus


def export_to_numpy_weights(model_path: Path, output_npz: Path) -> dict[str, Any]:
    """Extract StandardScaler + MLP weights from a trained sklearn bundle into portable .npz + .json."""
    mgr = ASLModelManager(model_path)
    status, msg, loaded = mgr.load()
    if status != ASLModelStatus.MODEL_LOADED or loaded is None or loaded.backend != "sklearn":
        raise RuntimeError(f"Expected trained sklearn joblib model ({status.value}): {msg}")

    pipe = loaded.estimator
    scaler = pipe.named_steps["scaler"]
    mlp = pipe.named_steps["mlp"]

    arrays: dict[str, Any] = {
        "classes": np.array(loaded.classes),
        "scaler_mean": np.asarray(scaler.mean_, dtype=np.float64),
        "scaler_scale": np.asarray(scaler.scale_, dtype=np.float64),
        "num_layers": np.array([len(mlp.coefs_)], dtype=np.int32),
    }
    for i, (w, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        arrays[f"W_{i}"] = np.asarray(w, dtype=np.float64)
        arrays[f"b_{i}"] = np.asarray(b, dtype=np.float64)

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, **arrays)

    meta_path = output_npz.with_suffix(".json")
    card = {
        "classes": list(loaded.classes),
        "feature_dim": loaded.feature_dim,
        **loaded.metadata,
    }
    meta_path.write_text(json.dumps(card, indent=2), encoding="utf-8")

    return {
        "npz_path": str(output_npz),
        "json_path": str(meta_path),
        "num_layers": len(mlp.coefs_),
        "classes": list(loaded.classes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export trained ASL model to portable NumPy weights.")
    parser.add_argument("--model", type=Path, default=Path("models/asl_alphabet_model.joblib"))
    parser.add_argument("--output", type=Path, default=Path("models/asl_alphabet_weights.npz"))
    args = parser.parse_args()

    res = export_to_numpy_weights(args.model, args.output)
    print(f"Exported portable weights: {res['npz_path']}")
    print(f"Exported model card: {res['json_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
