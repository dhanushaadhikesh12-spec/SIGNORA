"""Unit tests for ASL landmark normalization, feature extraction, model loading, and J/Z trajectories."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest

from asl.feature_processor import ASLFeatureProcessor, FEATURE_DIM, normalize_landmarks
from asl.model_manager import ASLModelManager
from asl.models import ASLModelStatus
from asl.static_classifier import StaticASLClassifier
from asl.temporal_classifier import TemporalASLClassifier
from detection.models import DetectedHand, INDEX_TIP, PINKY_TIP
from training.evaluate_model import evaluate_asl_model
from training.train_asl_alphabet import train_asl_model


def _sample_hand(
    offset: tuple[float, float, float] = (0.4, 0.7, 0.0),
    scale: float = 0.22,
    handedness: str = "Right",
    pinky_only: bool = False,
    index_only: bool = False,
) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[0] = [0.0, 0.0, 0.0]
    pts[1] = [-0.25, -0.25, 0.0]
    pts[2] = [-0.45, -0.50, 0.0]
    pts[3] = [-0.40, -0.70, 0.0]
    pts[4] = [-0.25, -0.80, 0.0]

    bases = [
        (5, -0.35, -0.90, index_only),
        (9, -0.10, -1.00, False),
        (13, 0.15, -0.95, False),
        (17, 0.38, -0.82, pinky_only),
    ]
    for mcp_i, bx, by, up in bases:
        pts[mcp_i] = [bx, by, 0.0]
        if up:
            pts[mcp_i + 1] = [bx, by - 0.35, 0.0]
            pts[mcp_i + 2] = [bx, by - 0.65, 0.0]
            pts[mcp_i + 3] = [bx, by - 0.95, 0.0]
        else:
            pts[mcp_i + 1] = [bx, by - 0.18, 0.0]
            pts[mcp_i + 2] = [bx, by + 0.12, 0.0]
            pts[mcp_i + 3] = [bx, by + 0.30, 0.0]

    if handedness == "Left":
        pts[:, 0] = -pts[:, 0]

    return pts * scale + np.array(offset, dtype=np.float64)


def test_landmark_normalization_translation_scale_and_left_canonicalization() -> None:
    pts_r1 = _sample_hand(offset=(0.2, 0.8, 0.1), scale=0.15, handedness="Right")
    pts_r2 = _sample_hand(offset=(0.7, 0.5, -0.2), scale=0.35, handedness="Right")
    pts_l = _sample_hand(offset=(0.5, 0.6, 0.0), scale=0.25, handedness="Left")

    n1 = normalize_landmarks(pts_r1, handedness="Right")
    n2 = normalize_landmarks(pts_r2, handedness="Right")
    nl = normalize_landmarks(pts_l, handedness="Left")

    assert np.allclose(n1, n2, atol=1e-6)
    assert np.allclose(n1, nl, atol=1e-6)
    assert np.allclose(n1[0], [0.0, 0.0, 0.0])

    with pytest.raises(ValueError):
        normalize_landmarks(np.zeros((21, 3), dtype=np.float64))


def test_feature_extraction_dimension_and_invariance() -> None:
    proc = ASLFeatureProcessor()
    f1 = proc.extract_from_array(_sample_hand(offset=(0.3, 0.7, 0.0), scale=0.18), handedness="Right")
    f2 = proc.extract_from_array(_sample_hand(offset=(0.6, 0.6, 0.2), scale=0.32), handedness="Right")

    assert f1.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(f1))
    assert np.allclose(f1, f2, atol=1e-6)


def test_model_manager_handles_missing_untrained_and_loaded(tmp_path: Path) -> None:
    # 1. Missing model
    missing = tmp_path / "missing.joblib"
    mgr = ASLModelManager(missing)
    st, msg, loaded = mgr.load()
    assert st == ASLModelStatus.MODEL_NOT_FOUND
    assert loaded is None
    assert "not found" in msg.lower()

    # 2. Empty/untrained file
    empty_file = tmp_path / "empty.joblib"
    empty_file.write_bytes(b"")
    st2, _, loaded2 = mgr.load(empty_file)
    assert st2 == ASLModelStatus.MODEL_NOT_TRAINED
    assert loaded2 is None

    # 3. Bundle marked trained=False
    untrained = tmp_path / "untrained.joblib"
    joblib.dump({"pipeline": None, "classes": ["A", "B"], "trained": False}, untrained)
    st3, _, loaded3 = mgr.load(untrained)
    assert st3 == ASLModelStatus.MODEL_NOT_TRAINED
    assert loaded3 is None


def test_training_pipeline_and_static_classifier_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    classes = np.array(["A", "B", "C", "J"])
    X_list, y_list = [], []
    for idx, ch in enumerate(classes):
        center = np.zeros(FEATURE_DIM, dtype=np.float64)
        center[idx * 10 : (idx + 1) * 10] = 2.5
        samples = center + rng.normal(0.0, 0.15, size=(40, FEATURE_DIM))
        X_list.append(samples)
        y_list.extend([ch] * 40)

    from sklearn.model_selection import train_test_split

    X = np.vstack(X_list)
    y = np.array(y_list)
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, stratify=y, random_state=7)
    ds_path = tmp_path / "features.npz"
    np.savez_compressed(ds_path, X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va, classes=classes)

    model_path = tmp_path / "asl_model.joblib"
    summary = train_asl_model(ds_path, model_path, max_iter=150)
    assert summary["val_accuracy"] >= 0.85

    eval_res = evaluate_asl_model(ds_path, model_path)
    assert eval_res["accuracy"] >= 0.85

    mgr = ASLModelManager(model_path)
    st, _, loaded = mgr.load()
    assert st == ASLModelStatus.MODEL_LOADED
    assert loaded is not None

    clf = StaticASLClassifier(loaded)
    # Query 'B' prototype
    q_b = np.zeros(FEATURE_DIM, dtype=np.float64)
    q_b[10:20] = 2.5
    pred_b = clf.predict(q_b)
    assert pred_b is not None
    assert pred_b.letter == "B"
    assert pred_b.confidence >= 0.7

    # Static classifier masks out dynamic 'J' even if queried with J vector
    q_j = np.zeros(FEATURE_DIM, dtype=np.float64)
    q_j[30:40] = 2.5
    pred_j = clf.predict(q_j)
    assert pred_j is not None
    assert pred_j.letter != "J"


def test_temporal_classifier_detects_j_and_z_trajectories() -> None:
    clf = TemporalASLClassifier(cooldown_seconds=1.0)

    # Simulate J stroke (pinky up, moves down then hooks right & slightly up)
    j_detected = False
    for i in range(20):
        t = i / 30.0
        if i < 12:
            dx = 0.0
            dy = (i / 11.0) * 0.16
        else:
            frac = (i - 11) / 8.0
            dx = frac * 0.11
            dy = 0.16 - frac * 0.04
        pts = _sample_hand(offset=(0.5 + dx, 0.4 + dy, 0.0), scale=0.20, pinky_only=True)
        hand = DetectedHand(0, "Right", 0.95, pts, (0.3, 0.3, 0.7, 0.7), 0.20, (0.5, 0.4))
        pred = clf.update([hand], None, t)
        if pred is not None and pred.letter == "J":
            j_detected = True
            assert pred.is_dynamic is True
            break
    assert j_detected is True

    clf.reset()

    # Simulate Z stroke (index up: right -> diagonal down-left -> right)
    z_detected = False
    for i in range(24):
        t = i / 30.0
        if i < 8:
            dx = (i / 7.0) * 0.14
            dy = 0.0
        elif i < 16:
            frac = (i - 7) / 8.0
            dx = 0.14 - frac * 0.14
            dy = frac * 0.14
        else:
            frac = (i - 15) / 8.0
            dx = frac * 0.14
            dy = 0.14
        pts = _sample_hand(offset=(0.45 + dx, 0.45 + dy, 0.0), scale=0.20, index_only=True)
        hand = DetectedHand(0, "Right", 0.95, pts, (0.3, 0.3, 0.7, 0.7), 0.20, (0.5, 0.4))
        pred = clf.update([hand], None, t)
        if pred is not None and pred.letter == "Z":
            z_detected = True
            assert pred.is_dynamic is True
            break
    assert z_detected is True
