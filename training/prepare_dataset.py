"""Prepare train/validation/test splits and optional training-only landmark augmentation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.model_selection import train_test_split

from training.preprocess_dataset import preprocess_image_dataset


def augment_training_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    copies: int = 1,
    noise_std: float = 0.025,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply mild Gaussian perturbation to normalized coordinates/features on training samples only."""
    if copies <= 0 or len(X_train) == 0:
        return X_train, y_train

    rng = np.random.default_rng(seed)
    X_parts = [X_train]
    y_parts = [y_train]
    for _ in range(copies):
        scale_jitter = rng.uniform(0.96, 1.04, size=(len(X_train), 1))
        noise = rng.normal(0.0, noise_std, size=X_train.shape)
        # Keep unit orientation vectors (last 6 features) slightly cleaner
        noise[:, -6:] *= 0.4
        aug = X_train * scale_jitter + noise
        X_parts.append(aug)
        y_parts.append(y_train)

    return np.vstack(X_parts), np.concatenate(y_parts)


def prepare_splits(
    input_npz: Path,
    output_npz: Path,
    test_ratio: float = 0.15,
    augment_copies: int = 1,
    seed: int = 42,
) -> dict[str, int]:
    """Create train/val/test splits from preprocessed features with training-only augmentation."""
    data = np.load(input_npz, allow_pickle=False)
    X_all = np.vstack([np.asarray(data["X_train"], dtype=np.float64), np.asarray(data["X_val"], dtype=np.float64)])
    y_all = np.concatenate([np.asarray(data["y_train"]), np.asarray(data["y_val"])])
    classes = np.array(sorted(set(str(c).upper() for c in y_all)))

    X_tv, X_test, y_tv, y_test = train_test_split(
        X_all, y_all, test_size=test_ratio, random_state=seed, stratify=y_all
    )
    val_rel = test_ratio / max(1.0 - test_ratio, 1e-6)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_rel, random_state=seed, stratify=y_tv
    )

    X_train_aug, y_train_aug = augment_training_features(
        X_train, y_train, copies=augment_copies, seed=seed
    )

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        X_train=X_train_aug,
        y_train=y_train_aug,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        classes=classes,
    )
    return {
        "train_samples": int(len(X_train_aug)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "num_classes": int(len(classes)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare train/val/test ASL feature splits with augmentation.")
    parser.add_argument("--input-dir", type=Path, default=None, help="Optional A..Z image folder to extract first")
    parser.add_argument("--features-npz", type=Path, default=Path("data/asl_features.npz"))
    parser.add_argument("--output", type=Path, default=Path("data/asl_prepared.npz"))
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--augment-copies", type=int, default=1)
    args = parser.parse_args()

    if args.input_dir is not None:
        preprocess_image_dataset(args.input_dir, args.features_npz)

    stats = prepare_splits(
        input_npz=args.features_npz,
        output_npz=args.output,
        test_ratio=args.test_ratio,
        augment_copies=args.augment_copies,
    )
    print("Prepared dataset splits:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
