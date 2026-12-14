#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "==> Creating virtual environment (.venv)..."
python3 -m venv .venv

echo "==> Installing Python dependencies..."
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

MODEL_PATH="assets/models/hand_landmarker.task"
if [ ! -f "$MODEL_PATH" ]; then
    echo "==> Downloading MediaPipe HandLandmarker model for offline use..."
    mkdir -p assets/models
    curl -L -o "$MODEL_PATH" \
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
else
    echo "==> Found existing MediaPipe model at $MODEL_PATH"
fi

POSE_MODEL_PATH="assets/models/pose_landmarker_lite.task"
if [ ! -f "$POSE_MODEL_PATH" ]; then
    echo "==> Downloading MediaPipe PoseLandmarker model for HUSS mode..."
    mkdir -p assets/models
    curl -L -o "$POSE_MODEL_PATH" \
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
else
    echo "==> Found existing PoseLandmarker model at $POSE_MODEL_PATH"
fi

echo "==> Setup complete! Launch the app with:"
echo "    source .venv/bin/activate && python main.py"
