"""Landmark normalization and geometric feature extraction for ASL sign classification."""

from __future__ import annotations

import math

import numpy as np

from detection.models import DetectedHand


FEATURE_DIM = 96

# 15 joint triples (a, b, c) where angle is measured at vertex b
_JOINT_TRIPLES: tuple[tuple[int, int, int], ...] = (
    # Thumb
    (0, 1, 2),
    (1, 2, 3),
    (2, 3, 4),
    # Index
    (0, 5, 6),
    (5, 6, 7),
    (6, 7, 8),
    # Middle
    (0, 9, 10),
    (9, 10, 11),
    (10, 11, 12),
    # Ring
    (0, 13, 14),
    (13, 14, 15),
    (14, 15, 16),
    # Pinky
    (0, 17, 18),
    (17, 18, 19),
    (18, 19, 20),
)

# 15 key landmark distance pairs
_DISTANCE_PAIRS: tuple[tuple[int, int], ...] = (
    # Fingertip to wrist (5)
    (4, 0),
    (8, 0),
    (12, 0),
    (16, 0),
    (20, 0),
    # Adjacent fingertips (4)
    (4, 8),
    (8, 12),
    (12, 16),
    (16, 20),
    # Thumb tip to knuckle bases (4)
    (4, 5),
    (4, 9),
    (4, 13),
    (4, 17),
    # Cross-finger distinctions: F/W/K/R/U/V (2)
    (8, 16),
    (4, 12),
)


def _angle_norm(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior angle ABC normalized to [0.0, 1.0]."""
    ba = a - b
    bc = c - b
    na = float(np.linalg.norm(ba))
    nb = float(np.linalg.norm(bc))
    if na < 1e-7 or nb < 1e-7:
        return 0.0
    cos_v = float(np.dot(ba, bc) / (na * nb))
    cos_v = max(-1.0, min(1.0, cos_v))
    return math.acos(cos_v) / math.pi


def normalize_landmarks(
    landmarks: np.ndarray,
    handedness: str = "Right",
    canonicalize_left: bool = True,
) -> np.ndarray:
    """Translate to wrist origin, scale by 2D palm length, and align left/right hands."""
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected landmarks shape (21, 3), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Landmarks contain non-finite values")

    centered = pts - pts[0]
    scale = float(np.linalg.norm(centered[9, :2]))
    if scale < 1e-4:
        scale = float(np.linalg.norm(centered[5, :2] - centered[17, :2]))
    if scale < 1e-4:
        raise ValueError("Degenerate hand landmarks with near-zero palm size")

    norm = centered / scale
    if canonicalize_left and handedness == "Left":
        norm[:, 0] = -norm[:, 0]
    return norm


class ASLFeatureProcessor:
    """Converts 21-point MediaPipe hand landmarks into a 96-dim geometric feature vector."""

    feature_dim: int = FEATURE_DIM

    def extract(self, hand: DetectedHand, canonicalize_left: bool = True) -> np.ndarray:
        """Extract normalized coordinates, joint angles, pairwise distances, and palm orientation."""
        return self.extract_from_array(
            landmarks=hand.landmarks,
            handedness=hand.handedness,
            canonicalize_left=canonicalize_left,
        )

    def extract_from_array(
        self,
        landmarks: np.ndarray,
        handedness: str = "Right",
        canonicalize_left: bool = True,
    ) -> np.ndarray:
        """Extract the 96-dimensional ASL feature vector from raw (21, 3) landmarks."""
        norm = normalize_landmarks(
            landmarks=landmarks,
            handedness=handedness,
            canonicalize_left=canonicalize_left,
        )

        # 1. Canonical normalized 3D coordinates for landmarks 1..20 (60 features)
        coords_feat = norm[1:].reshape(-1)

        # 2. Joint flexion angles (15 features)
        angles_feat = np.array(
            [_angle_norm(norm[a], norm[b], norm[c]) for a, b, c in _JOINT_TRIPLES],
            dtype=np.float64,
        )

        # 3. Pairwise normalized 3D distances (15 features)
        dists_feat = np.array(
            [float(np.linalg.norm(norm[i] - norm[j])) for i, j in _DISTANCE_PAIRS],
            dtype=np.float64,
        )

        # 4. Palm orientation & hand rotation vectors (6 features)
        up_vec = norm[9] - norm[0]
        up_norm = float(np.linalg.norm(up_vec))
        up_unit = up_vec / max(up_norm, 1e-6)

        v1 = norm[5] - norm[0]
        v2 = norm[17] - norm[0]
        palm_cross = np.cross(v1, v2)
        palm_norm_len = float(np.linalg.norm(palm_cross))
        palm_unit = palm_cross / max(palm_norm_len, 1e-6)

        features = np.concatenate([coords_feat, angles_feat, dists_feat, up_unit, palm_unit])
        if features.shape != (FEATURE_DIM,):
            raise RuntimeError(f"Unexpected feature dimension {features.shape}")
        return features.astype(np.float64, copy=False)
