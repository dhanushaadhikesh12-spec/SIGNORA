"""MediaPipe HandLandmarker wrapper optimized for Apple Silicon offline execution."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from app.config import DEFAULT_HAND_MODEL_PATH, DetectionConfig
from detection.models import DetectedHand, MIDDLE_MCP, WRIST
from utils.smoothing import OneEuroFilter


# Hand skeleton connections extracted from MediaPipe Tasks API
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (int(conn.start), int(conn.end))
    for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS
)


class HandDetectorError(RuntimeError):
    """Raised when the MediaPipe HandLandmarker cannot be initialized."""


class HandDetector:
    """Detects up to N hands per frame using MediaPipe Tasks HandLandmarker (VIDEO mode)."""

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()
        model_path = Path(self.config.model_path or DEFAULT_HAND_MODEL_PATH)
        if not model_path.exists():
            raise HandDetectorError(
                f"Hand landmarker model not found at '{model_path}'. "
                "Run setup.sh or download 'hand_landmarker.task' into assets/models/."
            )

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max(1, min(2, int(self.config.max_num_hands))),
            min_hand_detection_confidence=float(self.config.min_hand_detection_confidence),
            min_hand_presence_confidence=float(self.config.min_hand_presence_confidence),
            min_tracking_confidence=float(self.config.min_tracking_confidence),
        )
        try:
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            raise HandDetectorError(f"Failed to initialize MediaPipe HandLandmarker: {exc}") from exc

        self._filters: dict[int, OneEuroFilter] = {}
        self._last_timestamp_ms: int = -1

    def reset_smoothing(self) -> None:
        """Reset all per-hand landmark filters."""
        self._filters.clear()

    def close(self) -> None:
        """Release MediaPipe native resources."""
        if hasattr(self, "_landmarker") and self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None  # type: ignore[assignment]

    def detect(self, bgr_frame: np.ndarray, timestamp_s: float) -> list[DetectedHand]:
        """Run hand landmark detection on a BGR OpenCV frame and return smoothed hands."""
        if self._landmarker is None or bgr_frame is None or bgr_frame.size == 0:
            return []

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        ts_ms = int(round(timestamp_s * 1000.0))
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        if not result.hand_landmarks:
            # Clear filters when no hands are visible so re-entry snaps cleanly
            self._filters.clear()
            return []

        detected_hands: list[DetectedHand] = []
        active_indices: set[int] = set()

        # Sort hands deterministically left-to-right by wrist X so slot indices remain stable
        raw_items = []
        for idx, lm_list in enumerate(result.hand_landmarks):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float64)
            handedness_str: Literal["Left", "Right", "Unknown"] = "Unknown"
            score = 1.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                name = getattr(cat, "category_name", "Unknown")
                if name in ("Left", "Right"):
                    handedness_str = name
                score = float(getattr(cat, "score", 1.0))
            raw_items.append((float(coords[WRIST, 0]), handedness_str, score, coords))

        raw_items.sort(key=lambda item: item[0])

        for slot_idx, (_, handedness_str, score, coords) in enumerate(raw_items):
            active_indices.add(slot_idx)
            flt = self._filters.get(slot_idx)
            if flt is None:
                flt = OneEuroFilter(
                    min_cutoff=self.config.landmark_smoothing_min_cutoff,
                    beta=self.config.landmark_smoothing_beta,
                )
                self._filters[slot_idx] = flt

            smoothed = flt.filter(coords.reshape(-1), timestamp_s).reshape(21, 3)

            xs = smoothed[:, 0]
            ys = smoothed[:, 1]
            bbox = (
                float(np.clip(xs.min(), 0.0, 1.0)),
                float(np.clip(ys.min(), 0.0, 1.0)),
                float(np.clip(xs.max(), 0.0, 1.0)),
                float(np.clip(ys.max(), 0.0, 1.0)),
            )

            hand_size = float(np.linalg.norm(smoothed[MIDDLE_MCP, :2] - smoothed[WRIST, :2]))
            palm_pts = smoothed[[0, 5, 9, 13, 17], :2]
            palm_center = (float(palm_pts[:, 0].mean()), float(palm_pts[:, 1].mean()))

            detected_hands.append(
                DetectedHand(
                    hand_index=slot_idx,
                    handedness=handedness_str,
                    confidence=score,
                    landmarks=smoothed,
                    bbox=bbox,
                    hand_size=hand_size,
                    palm_center=palm_center,
                )
            )

        # Drop filters for hands that disappeared
        for stale_idx in list(self._filters.keys()):
            if stale_idx not in active_indices:
                del self._filters[stale_idx]

        return detected_hands
