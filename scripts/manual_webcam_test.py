"""Manual live-webcam diagnostic script for verifying CV + Speech outside the full UI.

Run with:
    .venv/bin/python scripts/manual_webcam_test.py
Press 'q' in the OpenCV window to quit, or 'r' to reset motion tracker.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "six_seven_mpl_cache"))

import cv2

from app.config import AppConfig, DEFAULT_HUSS_AUDIO_PATH, RecognitionMode
from audio.meme_audio_player import MemeAudioPlayer
from audio.speech_engine import SpeechEngine
from camera.camera_manager import CameraError, CameraManager
from camera.frame_processor import FrameProcessorThread
from detection.gesture_classifier import GestureClassifier
from detection.hand_detector import HandDetector
from detection.pose_detector import PoseDetector
from utils.performance import PerformanceMonitor


def main() -> int:
    parser = argparse.ArgumentParser(description="SIX SEVEN manual webcam test")
    parser.add_argument(
        "--mode",
        choices=["both", "finger_count", "six_seven", "huss"],
        default="both",
        help="Recognition mode to test",
    )
    args = parser.parse_args()

    cfg = AppConfig(mode=RecognitionMode(args.mode))
    detector = HandDetector(cfg.detection)
    pose_detector = PoseDetector(cfg.pose)
    classifier = GestureClassifier(cfg)
    speech = SpeechEngine(cfg.speech)
    meme_audio = MemeAudioPlayer(
        cfg.meme_audio,
        on_error=lambda err: print(f"[6-7 AUDIO ERROR] {err}", file=sys.stderr),
    )
    huss_audio = MemeAudioPlayer(
        cfg.huss_audio,
        on_error=lambda err: print(f"[HUSS AUDIO ERROR] {err}", file=sys.stderr),
        clip_label="HUSS HUSS HUSS audio",
        default_path=DEFAULT_HUSS_AUDIO_PATH,
    )
    perf_mon = PerformanceMonitor()

    try:
        with CameraManager(cfg.camera) as cam:
            print(f"Camera open in mode={cfg.mode.value}! Press 'q' to quit, 'r' to reset.")
            while True:
                t0 = time.perf_counter()
                now = time.monotonic()
                ok, frame = cam.read_frame()
                if not ok or frame is None:
                    continue

                hands = detector.detect(frame, now)
                pose = pose_detector.detect(frame, now) if cfg.mode == RecognitionMode.HUSS else None
                decision, finger_results = classifier.classify(hands, now, pose=pose)
                perf = perf_mon.tick(time.perf_counter() - t0)

                if decision.should_speak and decision.speech_text:
                    print(f"[{time.strftime('%H:%M:%S')}] DETECTED: {decision.label} (conf={decision.confidence:.2f})")
                    if decision.gesture_type.value == "six_seven":
                        speech.stop_current()
                        speech.clear_queue()
                        meme_audio.play()
                    elif decision.gesture_type.value == "huss":
                        speech.stop_current()
                        speech.clear_queue()
                        huss_audio.play()
                    else:
                        if not meme_audio.is_playing and not huss_audio.is_playing:
                            speech.speak(decision.speech_text)

                vis = FrameProcessorThread._draw_overlays(
                    frame=frame,
                    hands=hands,
                    finger_results=finger_results,
                    decision=decision,
                    mode=cfg.mode,
                    fps=perf.fps,
                    pose=pose,
                )
                cv2.putText(
                    vis,
                    f"Result: {decision.label or decision.status.value}",
                    (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 212, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("SIX SEVEN - Manual CV Test (q=quit, r=reset)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    classifier.reset()
    except CameraError as exc:
        print(f"Camera error: {exc}", file=sys.stderr)
        return 1
    finally:
        cv2.destroyAllWindows()
        detector.close()
        pose_detector.close()
        speech.shutdown()
        meme_audio.shutdown()
        huss_audio.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
