"""macOS-friendly OpenCV webcam manager with clean resource management and error reporting."""

from __future__ import annotations

import sys
import time
from typing import Tuple

import cv2
import numpy as np

from app.config import CameraConfig


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or read."""


def list_available_cameras() -> list[tuple[int, str]]:
    """Enumerate available video input devices safely without initializing QtMultimedia."""
    if sys.platform == "darwin":
        import json
        import subprocess

        try:
            proc = subprocess.run(
                ["system_profiler", "SPCameraDataType", "-json"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                payload = json.loads(proc.stdout)
                cams = payload.get("SPCameraDataType", [])
                if isinstance(cams, list) and cams:
                    result: list[tuple[int, str]] = []
                    for idx, cam in enumerate(cams):
                        name = cam.get("_name") or f"Camera {idx + 1}" if isinstance(cam, dict) else f"Camera {idx + 1}"
                        result.append((idx, str(name)))
                    return result
        except Exception:
            pass
        return [(0, "Built-in Camera")]

    try:
        from PySide6.QtMultimedia import QMediaDevices

        devices = QMediaDevices.videoInputs()
        if devices:
            return [(idx, dev.description() or f"Camera {idx + 1}") for idx, dev in enumerate(devices)]
    except Exception:
        pass
    return [(0, "Built-in Camera")]


class CameraManager:
    """Manages OpenCV VideoCapture lifecycle, configuration, and graceful error handling."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._cap: cv2.VideoCapture | None = None
        self._consecutive_failures: int = 0
        self._max_consecutive_failures: int = 20

    @staticmethod
    def ensure_macos_permission(device_index: int = 0) -> bool:
        """Trigger macOS AVFoundation camera authorization on the main thread if needed."""
        if sys.platform != "darwin":
            return True
        cap = cv2.VideoCapture(device_index, cv2.CAP_AVFOUNDATION)
        opened = cap.isOpened()
        cap.release()
        return opened

    @property
    def is_open(self) -> bool:
        """Return True if the underlying VideoCapture is currently open."""
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> None:
        """Open the webcam device and verify that frames can be read."""
        if self.is_open:
            return

        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.config.device_index, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(self.config.device_index, cv2.CAP_ANY)

        if not cap.isOpened():
            cap.release()
            raise CameraError(
                "Unable to access the webcam. On macOS, ensure Camera permission is enabled "
                "for your terminal / IDE in System Settings > Privacy & Security > Camera."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.config.target_fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Warm up briefly: AVFoundation may take a few reads to deliver the first valid frame
        ok = False
        for _ in range(10):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                ok = True
                break
            time.sleep(0.04)

        if not ok:
            cap.release()
            raise CameraError(
                "Webcam opened, but no frames were received. Check if another app is using "
                "the camera or grant Camera permission in System Settings."
            )

        self._cap = cap
        self._consecutive_failures = 0

    def read_frame(self) -> Tuple[bool, np.ndarray | None]:
        """Read one frame from the camera, mirroring horizontally if configured."""
        if not self.is_open or self._cap is None:
            return False, None

        ret, frame = self._cap.read()
        if not ret or frame is None or frame.size == 0:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._max_consecutive_failures:
                self.close()
                raise CameraError("Camera disconnected or stopped delivering frames.")
            return False, None

        self._consecutive_failures = 0
        if self.config.mirror_horizontal:
            frame = cv2.flip(frame, 1)
        return True, frame

    def close(self) -> None:
        """Release camera hardware resources cleanly."""
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
                self._consecutive_failures = 0

    def __enter__(self) -> "CameraManager":
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
