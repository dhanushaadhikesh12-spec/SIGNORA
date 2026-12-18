"""Phase 7 & 9 dynamic ASL vocabulary sequence classifier & multimodal feature builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from asl.continuous_tracker import ContinuousSignSegment
from asl.feature_processor import FEATURE_DIM
from asl.models import ASLPrediction
from asl.temporal_classifier import TemporalFrameSample
from detection.models import POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER


DYNAMIC_VOCABULARY_WORDS: tuple[str, ...] = (
    "HELLO",
    "THANK YOU",
    "PLEASE",
    "HELP",
    "YES",
    "NO",
    "SORRY",
    "GOOD",
    "BAD",
)

# Fixed multimodal sequence descriptor size:
# hand_mean (96) + hand_std (96) + hand_delta (96) + wrist_stats (8) + multimodal_flags (4) = 300
SEQUENCE_FEATURE_DIM = FEATURE_DIM * 3 + 12


def summarize_sequence_features(
    samples: Sequence[TemporalFrameSample],
    face_metrics: tuple[float, float] | None = None,
) -> np.ndarray | None:
    """Convert a segmented multimodal sequence into a fixed 300-dim spatio-temporal descriptor."""
    feats = [s.hand_features for s in samples if s.hand_features is not None]
    if len(feats) < 4:
        return None

    mat = np.stack(feats, axis=0)
    mean_f = np.mean(mat, axis=0)
    std_f = np.std(mat, axis=0)
    delta_f = mat[-1] - mat[0]

    wrists = np.array([s.wrist_xy for s in samples if s.wrist_xy is not None], dtype=np.float64)
    if len(wrists) >= 2:
        scales = np.array([s.hand_size for s in samples], dtype=np.float64)
        scale = max(float(np.median(scales)), 0.04)
        w_rel = (wrists - wrists[0]) / scale
        w_disp_x = float(w_rel[-1, 0])
        w_disp_y = float(w_rel[-1, 1])
        w_path = float(np.sum(np.linalg.norm(np.diff(w_rel, axis=0), axis=1)))
        w_range_x = float(np.max(w_rel[:, 0]) - np.min(w_rel[:, 0]))
        w_range_y = float(np.max(w_rel[:, 1]) - np.min(w_rel[:, 1]))
        duration = max(samples[-1].timestamp_s - samples[0].timestamp_s, 0.05)
        w_speed = w_path / duration
    else:
        w_disp_x = w_disp_y = w_path = w_range_x = w_range_y = w_speed = 0.0

    two_hand_ratio = float(np.mean([1.0 if s.two_hands_present else 0.0 for s in samples]))

    # Optional non-identifying upper-body pose context (wrist height relative to shoulders)
    pose_dy = 0.0
    pose_present = 0.0
    pose_samples = [s for s in samples if s.pose_landmarks is not None and s.wrist_xy is not None]
    if pose_samples:
        pose_present = 1.0
        deltas = []
        for s in pose_samples:
            pl = s.pose_landmarks
            assert pl is not None and s.wrist_xy is not None
            sh_y = 0.5 * float(pl[POSE_LEFT_SHOULDER, 1] + pl[POSE_RIGHT_SHOULDER, 1])
            sw = max(float(np.linalg.norm(pl[POSE_LEFT_SHOULDER, :2] - pl[POSE_RIGHT_SHOULDER, :2])), 0.06)
            deltas.append((s.wrist_xy[1] - sh_y) / sw)
        pose_dy = float(np.mean(deltas))

    # Optional non-identifying facial expression cues (e.g., eyebrow/mouth ratio, head pitch delta)
    face_a = float(face_metrics[0]) if face_metrics is not None else 0.0
    face_b = float(face_metrics[1]) if face_metrics is not None else 0.0
    face_present = 1.0 if face_metrics is not None else 0.0

    kinematics = np.array(
        [
            w_disp_x,
            w_disp_y,
            w_path,
            w_range_x,
            w_range_y,
            w_speed,
            two_hand_ratio,
            pose_present,
            pose_dy,
            face_present,
            face_a,
            face_b,
        ],
        dtype=np.float64,
    )
    vec = np.concatenate([mean_f, std_f, delta_f, kinematics])
    if vec.shape != (SEQUENCE_FEATURE_DIM,) or not np.all(np.isfinite(vec)):
        return None
    return vec


@dataclass
class DynamicModelInfo:
    """Status metadata for the Phase 7 dynamic ASL vocabulary classifier."""

    is_loaded: bool
    status_text: str
    classes: tuple[str, ...] = ()
    model_path: Path | None = None


class DynamicVocabularyClassifier:
    """Sequence classifier for dynamic ASL signs (HELLO, THANK YOU, etc.) when a trained model exists."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = Path(model_path) if model_path else None
        self._estimator: Any = None
        self._classes: tuple[str, ...] = ()
        self.info = DynamicModelInfo(
            is_loaded=False,
            status_text="Experimental / Unavailable (No trained dynamic vocabulary model)",
        )
        if self.model_path is not None:
            self.load(self.model_path)

    def load(self, model_path: Path | str) -> DynamicModelInfo:
        """Load a trained dynamic ASL vocabulary classifier if present."""
        path = Path(model_path)
        self.model_path = path
        self._estimator = None
        self._classes = ()

        if not path.exists():
            self.info = DynamicModelInfo(
                is_loaded=False,
                status_text=f"Experimental / Unavailable (No trained model at {path.name})",
                model_path=path,
            )
            return self.info

        try:
            payload = joblib.load(path)
            est = payload.get("pipeline") if isinstance(payload, dict) else payload
            classes_raw = payload.get("classes") if isinstance(payload, dict) else getattr(est, "classes_", None)
            if est is None or not classes_raw:
                raise ValueError("Missing trained estimator or classes")
            self._estimator = est
            self._classes = tuple(str(c).upper() for c in classes_raw)
            self.info = DynamicModelInfo(
                is_loaded=True,
                status_text=f"Experimental Dynamic Model Loaded ({len(self._classes)} signs)",
                classes=self._classes,
                model_path=path,
            )
        except Exception as exc:
            self.info = DynamicModelInfo(
                is_loaded=False,
                status_text=f"Dynamic model load error: {exc}",
                model_path=path,
            )
        return self.info

    def predict_segment(
        self,
        segment: ContinuousSignSegment,
        face_metrics: tuple[float, float] | None = None,
    ) -> ASLPrediction | None:
        """Classify a segmented sign sequence if a trained dynamic vocabulary model is loaded."""
        if not self.info.is_loaded or self._estimator is None:
            return None

        vec = summarize_sequence_features(segment.samples, face_metrics=face_metrics)
        if vec is None:
            return None

        x = vec.reshape(1, -1)
        if hasattr(self._estimator, "predict_proba"):
            probs = np.asarray(self._estimator.predict_proba(x)[0], dtype=np.float64)
            best_idx = int(np.argmax(probs))
            conf = float(probs[best_idx])
            order = np.argsort(probs)[::-1][:3]
            alts = [(self._classes[int(i)], float(probs[int(i)])) for i in order]
            label = self._classes[best_idx]
        else:
            label = str(self._estimator.predict(x)[0]).upper()
            conf = 0.75
            alts = [(label, conf)]

        return ASLPrediction(
            letter=label,
            confidence=conf,
            source="dynamic_vocab",
            is_dynamic=True,
            top_k=alts,
        )
