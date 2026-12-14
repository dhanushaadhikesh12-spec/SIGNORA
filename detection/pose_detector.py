"""MediaPipe PoseLandmarker wrapper for upper-body forearm and chest tracking."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from app.config import DEFAULT_POSE_MODEL_PATH, PoseConfig
from detection.models import (
    DetectedPose,
    POSE_LEFT_SHOULDER,
    POSE_RIGHT_SHOULDER,
)
from utils.smoothing import OneEuroFilter


class PoseDetectorError(RuntimeError):
    """Raised when the MediaPipe PoseLandmarker cannot be initialized."""


class PoseDetector:
    """Detects smoothed upper-body pose landmarks using MediaPipe Tasks PoseLandmarker (VIDEO mode)."""

    def __init__(self, config: PoseConfig | None = None) -> None:
        self.config = config or PoseConfig()
        model_path = Path(self.config.model_path or DEFAULT_POSE_MODEL_PATH)
        if not model_path.exists():
            raise PoseDetectorError(
                f"Pose landmarker model not found at '{model_path}'. "
                "Run setup.sh or download 'pose_landmarker_lite.task' into assets/models/."
            )

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=float(self.config.min_pose_detection_confidence),
            min_pose_presence_confidence=float(self.config.min_pose_presence_confidence),
            min_tracking_confidence=float(self.config.min_tracking_confidence),
        )
        try:
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
        except Exception as exc:
            raise PoseDetectorError(f"Failed to initialize MediaPipe PoseLandmarker: {exc}") from exc

        self._filter = OneEuroFilter(
            min_cutoff=self.config.landmark_smoothing_min_cutoff,
            beta=self.config.landmark_smoothing_beta,
        )
        self._last_timestamp_ms: int = -1

    def reset_smoothing(self) -> None:
        """Reset pose landmark temporal filter."""
        self._filter.reset()

    def close(self) -> None:
        """Release MediaPipe native resources."""
        if hasattr(self, "_landmarker") and self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None  # type: ignore[assignment]

    def detect(self, bgr_frame: np.ndarray, timestamp_s: float) -> DetectedPose | None:
        """Run pose landmark detection on a BGR frame and return smoothed upper-body metrics."""
        if self._landmarker is None or bgr_frame is None or bgr_frame.size == 0:
            return None

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        ts_ms = int(round(timestamp_s * 1000.0))
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        if not result.pose_landmarks:
            self._filter.reset()
            return None

        lm_list = result.pose_landmarks[0]
        coords = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float64)
        visibility = np.array(
            [float(getattr(lm, "visibility", 1.0)) for lm in lm_list],
            dtype=np.float64,
        )

        smoothed = self._filter.filter(coords.reshape(-1), timestamp_s).reshape(len(lm_list), 3)

        l_sh = smoothed[POSE_LEFT_SHOULDER, :2]
        r_sh = smoothed[POSE_RIGHT_SHOULDER, :2]
        shoulder_width = float(np.linalg.norm(l_sh - r_sh))
        chest_x = float(0.5 * (l_sh[0] + r_sh[0]))
        chest_y = float(0.5 * (l_sh[1] + r_sh[1]) + 0.35 * max(shoulder_width, 0.08))

        return DetectedPose(
            landmarks=smoothed,
            visibility=visibility,
            shoulder_width=shoulder_width,
            chest_center=(chest_x, chest_y),
        )
