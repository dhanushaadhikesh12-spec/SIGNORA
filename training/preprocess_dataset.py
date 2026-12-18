"""Preprocess ASL alphabet image folders into normalized 96-dim MediaPipe landmark features."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import numpy as np
from sklearn.model_selection import train_test_split

from app.config import DEFAULT_HAND_MODEL_PATH
from asl.feature_processor import ASLFeatureProcessor
from asl.models import ASL_ALPHABET, DYNAMIC_ASL_LETTERS


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess_image_dataset(
    input_dir: Path,
    output_path: Path,
    hand_model_path: Path = DEFAULT_HAND_MODEL_PATH,
    val_ratio: float = 0.2,
    include_jz: bool = False,
    max_per_class: int | None = None,
    seed: int = 42,
) -> dict[str, int]:
    """Extract 96-dim ASL features from folder-per-letter images and save train/val splits."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {input_dir}")
    if not hand_model_path.exists():
        raise FileNotFoundError(f"MediaPipe hand model not found: {hand_model_path}")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    processor = ASLFeatureProcessor()

    features_list: list[np.ndarray] = []
    labels_list: list[str] = []
    skipped_images = 0
    total_images = 0

    target_letters = ASL_ALPHABET if include_jz else tuple(c for c in ASL_ALPHABET if c not in DYNAMIC_ASL_LETTERS)

    try:
        for letter in target_letters:
            class_dir = input_dir / letter
            if not class_dir.is_dir():
                continue
            img_paths = sorted(
                p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
            )
            if max_per_class is not None:
                img_paths = img_paths[:max_per_class]

            for img_path in img_paths:
                total_images += 1
                bgr = cv2.imread(str(img_path))
                if bgr is None or bgr.size == 0:
                    skipped_images += 1
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect(mp_img)
                if not res.hand_landmarks:
                    skipped_images += 1
                    continue

                coords = np.array([[lm.x, lm.y, lm.z] for lm in res.hand_landmarks[0]], dtype=np.float64)
                handedness = "Right"
                if res.handedness and res.handedness[0]:
                    name = getattr(res.handedness[0][0], "category_name", "Right")
                    if name in ("Left", "Right"):
                        handedness = name

                try:
                    feat = processor.extract_from_array(coords, handedness=handedness)
                except ValueError:
                    skipped_images += 1
                    continue

                features_list.append(feat)
                labels_list.append(letter)
    finally:
        landmarker.close()

    if not features_list:
        raise RuntimeError(
            f"No valid hand landmarks extracted from '{input_dir}'. "
            "Ensure subfolders are named A..Z and contain clear hand images."
        )

    X = np.stack(features_list, axis=0)
    y = np.array(labels_list)
    classes = np.array(sorted(set(labels_list)))

    can_stratify = (
        len(classes) > 1
        and int(len(y) * val_ratio) >= len(classes)
        and int(len(y) * (1.0 - val_ratio)) >= len(classes)
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=val_ratio,
        random_state=seed,
        stratify=y if can_stratify else None,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X_train=X_train,
        X_val=X_val,
        y_train=y_train,
        y_val=y_val,
        classes=classes,
    )

    return {
        "total_images": total_images,
        "extracted_samples": len(features_list),
        "skipped_images": skipped_images,
        "num_classes": len(classes),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess ASL alphabet image dataset into landmark features.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Root folder containing A..Z subfolders")
    parser.add_argument("--output", type=Path, default=Path("data/asl_features.npz"), help="Output .npz feature file")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split fraction")
    parser.add_argument("--include-jz", action="store_true", help="Include dynamic J and Z folders")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap per letter folder")
    args = parser.parse_args()

    stats = preprocess_image_dataset(
        input_dir=args.input_dir,
        output_path=args.output,
        val_ratio=args.val_ratio,
        include_jz=args.include_jz,
        max_per_class=args.max_per_class,
    )
    print("Preprocessing complete:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
