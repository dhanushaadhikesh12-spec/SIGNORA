# SIX SEVEN — AI Gesture & Voice Recognition System

A real-time, 100% offline macOS desktop computer vision application built for Apple Silicon that recognizes **1–5 raised fingers** and the viral **"6-7" up-and-down hand bounce gesture**, responding aloud using native macOS speech synthesis.

---

## Features

- **Mode A — Finger Counting (1–5):**
  - Detects 1 to 5 raised fingers in real time and speaks **ONE**, **TWO**, **THREE**, **FOUR**, **FIVE**.
  - Supports both left and right hands and works across varying hand orientations.
  - Distinguishes the thumb from the other four fingers.
  - Temporal stabilization and duplicate-speech suppression prevent repeated audio while holding a pose.
  - Rejects partially cropped, edge-on, or low-confidence detections.
- **Mode B — 6-7 Meme Motion Recognition:**
  - Tracks wrist coordinates over a rolling time window and analyzes alternating vertical oscillations (amplitude, direction reversals, frequency, vertical purity, and rhythm consistency).
  - Normalizes displacement by palm size so detection works consistently regardless of distance from the webcam.
  - Plays your dedicated local meme audio file (`assets/audio/six_seven.mp3`) asynchronously on recognition (never falls back to text-to-speech).
  - Suppresses false finger-count triggers during active 6-7 movement, prevents overlapping audio playback, and enforces a configurable post-playback cooldown.
- **Mode C — Two-Hand Support:**
  - Tracks up to 2 hands independently (`max_num_hands=2`).
  - Detects synchronized or alternating ("see-saw") two-hand vertical 6-7 motion to boost confidence while keeping single-hand usage effortless.
- **Interactive 6-7 Calibration:**
  - Guides you through a 3.5-second demonstration of your personal 6-7 movement, derives customized amplitude/tempo thresholds, and persists only numerical thresholds locally.
- **Mode D — HUSS HUSS HUSS Gesture:**
  - Uses MediaPipe `PoseLandmarker` (`pose_landmarker_lite.task`) fused with hand wrist landmarks in an independent `HussDetector` (`detection/huss_detector.py`).
  - Tracks shoulder-normalized signed wrist separation, forearm segment intersection, chest-zone framing, and uncrossing velocity over a rolling time window.
  - Requires at least 2 rapid cross-and-uncross cycles in front of the chest (rejects static crossed arms, slow movements, and overhead arm waves).
  - Plays `assets/audio/huss_huss_huss.mp3` asynchronously on recognition (never falls back to TTS; displays a clear error if missing).
- **Dual Offline Audio System:**
  - **Finger Counting (1–5):** Uses macOS `say` (and `afplay` for scaled volume) on a non-blocking background thread.
  - **6-7 Meme Gesture:** Plays `assets/audio/six_seven.mp3` asynchronously via macOS `afplay` with dedicated volume, post-playback cooldown, overlap prevention, a **Test 6-7 Audio** button, and an **Add / Select Audio...** file importer. If the file is missing, the app displays a clear error instead of falling back to TTS.
- **Privacy-First & Offline:**
  - All webcam inference and speech synthesis run locally on your Mac. No video is recorded or transmitted.

---

## Technology Stack

- **Python 3.14** (tested on macOS arm64 / Apple Silicon)
- **OpenCV (`opencv-python`)** — `AVFoundation` webcam capture and HUD overlay drawing
- **MediaPipe Tasks (`mediapipe.tasks.python.vision.HandLandmarker`)** — 21-point hand landmark tracking in `VIDEO` mode (CPU/XNNPACK)
- **NumPy** — Coordinate geometry, vector angles, and trajectory signal analysis
- **PySide6** — Dark-themed desktop UI with QThread background processing
- **macOS `say` / `afplay`** — Offline native speech synthesis

---

## Project Architecture

```text
6-7/
├── main.py                      # Application entry point & dependency check
├── setup.sh                     # Automated venv + model setup script
├── requirements.txt             # Python dependencies
├── pytest.ini                   # Pytest configuration
├── app/
│   ├── application.py           # QApplication bootstrapper
│   └── config.py                # Typed configuration & local JSON persistence
├── camera/
│   ├── camera_manager.py        # OpenCV AVFoundation webcam wrapper
│   └── frame_processor.py       # Background QThread CV pipeline & HUD overlays
├── detection/
│   ├── models.py                # Landmark, finger count, motion, and decision dataclasses
│   ├── hand_detector.py         # MediaPipe HandLandmarker + One-Euro landmark smoothing
│   ├── finger_counter.py        # Orientation-invariant 1–5 finger extension classifier
│   ├── motion_tracker.py        # Rolling wrist tracker & 6-7 oscillation analyzer
│   ├── huss_detector.py         # Independent HUSS HUSS HUSS chest cross-uncross detector
│   ├── pose_detector.py         # MediaPipe PoseLandmarker wrapper for upper-body tracking
│   ├── calibration.py           # Interactive 6-7 calibration & local JSON profile
│   └── gesture_classifier.py    # Temporal stabilization, mode routing & cooldown arbitration
├── audio/
│   ├── meme_audio_player.py     # Asynchronous 6-7 local MP3 playback via afplay
│   └── speech_engine.py         # Non-blocking queued macOS `say` TTS for 1–5 fingers
├── ui/
│   ├── main_window.py           # Sidebar navigation, top bar & layout orchestrator
│   ├── camera_widget.py         # Clean rectangular webcam preview & camera selector
│   ├── pages.py                 # Dashboard/Live, Gesture Settings, Audio Settings, History, About
│   ├── inspector_panel.py       # Collapsible right-side live status inspector
│   └── styles.py                # Clean white & medium-blue macOS utility stylesheet
├── utils/
│   ├── smoothing.py             # One-Euro adaptive filter & EMA
│   └── performance.py           # Rolling FPS, latency & memory monitor
├── scripts/
│   └── manual_webcam_test.py    # Lightweight OpenCV-only live webcam test script
├── tests/
│   ├── test_finger_counter.py
│   ├── test_motion_tracker.py
│   ├── test_gesture_classifier.py
│   ├── test_speech_engine.py
│   └── test_ui_and_config.py
└── assets/
    ├── audio/
    │   ├── six_seven.mp3        # User-supplied 6-7 audio clip
    │   └── huss_huss_huss.mp3   # User-supplied HUSS HUSS HUSS audio clip
    ├── icons/app_icon.svg
    └── models/
        ├── hand_landmarker.task
        └── pose_landmarker_lite.task
```

---

## Installation (macOS Apple Silicon)

### Option 1 — Quick Setup Script

```bash
chmod +x setup.sh
./setup.sh
```

### Option 2 — Manual Setup

1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Verify the offline MediaPipe hand model exists** at `assets/models/hand_landmarker.task` (or download it once):
   ```bash
   mkdir -p assets/models
   curl -L -o assets/models/hand_landmarker.task \
     "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
   ```

4. **Add your 6-7 meme audio clip (legally obtained):**
   Place your audio clip at `assets/audio/six_seven.mp3`:
   ```bash
   cp /path/to/your/legally_obtained_clip.mp3 assets/audio/six_seven.mp3
   ```
   You can also click **Add / Select Audio...** inside the app's **Audio & Voice Output** panel to import a local `.mp3`, `.wav`, `.m4a`, or `.aiff` clip.

After these steps, no internet connection is required to run the application.

---

## macOS Camera Permission

On macOS, the built-in webcam requires explicit permission for the app launching Python (Terminal, iTerm2, or Antigravity):

1. Open **System Settings → Privacy & Security → Camera**.
2. Enable camera access for your terminal / IDE.
3. If macOS denies camera access without prompting, reset and re-trigger the prompt from Terminal:
   ```bash
   tccutil reset Camera
   ```
   Then launch the app again and click **Allow** when macOS asks for Camera permission.

---

## Launching the Application

Activate the virtual environment and start the desktop dashboard:

```bash
source .venv/bin/activate
python main.py
```

Or run directly using the virtual environment interpreter:

```bash
.venv/bin/python main.py
```

For a quick OpenCV-only webcam diagnostic outside the Qt dashboard:

```bash
.venv/bin/python scripts/manual_webcam_test.py
```

---

## Calibrating the 6-7 Gesture

Because everyone performs the 6-7 hand bounce at a slightly different speed and amplitude:

1. Click **Start Camera** and wait for your hand skeleton to appear.
2. Click **Calibrate 6-7** in the Controls panel and confirm **OK**.
3. Hold your hand in view and bounce it up and down in your natural 6-7 rhythm for **3.5 seconds**.
4. The app analyzes your median palm-normalized amplitude, oscillation frequency, and vertical consistency, then saves `data/calibration_profile.json` locally.
5. Use **Reset Calibration** anytime to restore default thresholds.

---

## How the Algorithms Work

### 1. Finger Counting (1–5)

Rather than assuming fingers always point straight toward the top of the screen (`tip.y < pip.y`), `FingerCounter` uses **scale- and orientation-invariant geometry**:

- **Four fingers (Index, Middle, Ring, Pinky):** Checks both radial extension from the wrist (`dist(wrist, tip) > 1.12 * dist(wrist, pip)` and `dist(mcp, tip) > 1.32 * dist(mcp, pip)`) and joint straightness at PIP/DIP joints (`angle >= 135°`).
- **Thumb:** Evaluates thumb straightness (`angle_mcp >= 132°`, `angle_ip >= 138°`) alongside abduction distance from both the index knuckle (`>= 0.52 * palm_width`) and pinky knuckle (`>= 1.06 * palm_width`), cleanly distinguishing an extended thumb from a thumb tucked across the palm on either left or right hands.
- **Validation & Stabilization:** Low-confidence, cropped, or edge-on hands are rejected. Valid counts must remain consistent across `finger_stabilization_frames` (default `5`) consecutive frames before triggering speech, and speech is suppressed while the same pose continues to be held.

### 2. 6-7 Motion Recognition

`MotionTracker` tracks smoothed wrist coordinates `(x, y)` over a rolling `2.0 s` window:

1. **Scale Normalization:** Wrist displacement is divided by median `hand_size` (`dist(wrist, middle_mcp)`) so gesture sensitivity stays consistent close to or far from the webcam.
2. **Hysteresis Peak/Trough Extraction:** Alternating vertical extrema are locked only when reversal exceeds `0.58 * min_normalized_amplitude`, eliminating camera micro-jitter.
3. **Pattern Validation:** Requires `>= min_oscillation_cycles` (default `3` swings) with sufficient amplitude, realistic tempo (`0.9–5.5 Hz`), vertical dominance over horizontal waving (`dx_path / dy_path <= max_lateral_ratio`), and consistent period/amplitude timing.
4. **Two-Hand Enhancement (Mode C):** When two hands are visible, vertical velocity correlation (`|corr(vy_left, vy_right)| >= 0.42`) detects synchronized or alternating "see-saw" 6-7 movements and boosts detection confidence.
5. **Anti-Spam:** Enforces cooldown and requires fresh trajectory samples after each trigger.

---

## Running Automated Tests

```bash
.venv/bin/pytest -v
```

All tests use synthetic landmark trajectories and mocked subprocess/camera interfaces so they run deterministically offline.

---

## Troubleshooting

- **"Unable to access the webcam":** Check **System Settings → Privacy & Security → Camera** and ensure another app (Zoom, FaceTime, Photo Booth) is not locking the camera.
- **"Hand landmarker model not found":** Run `./setup.sh` or ensure `assets/models/hand_landmarker.task` exists.
- **No sound / voice output:** Confirm **Voice Enabled** is checked, volume is above `10%`, and macOS system output is not muted. Test with the **Test Speech** button.
- **6-7 triggers too easily or misses your gesture:** Run **Calibrate 6-7**, or adjust **Min Bounce Amplitude** and **Min Direction Swings** in **Settings**.

---

## Known Limitations

- Extreme motion blur in very dim lighting can reduce MediaPipe landmark confidence.
- Viewing the hand completely edge-on causes fingers to occlude each other; face the palm or back of the hand toward the webcam.
- The 6-7 gesture has multiple regional/personal variations (single-hand bounce vs. two-hand alternating juggle); calibrating tunes the thresholds to your style.

---

## Future Improvements

- Optional custom sound-effect synthesizer / DSP pitch envelope on top of `say`
- Multi-user named calibration profiles
- Exportable session gesture analytics summary (JSON/CSV)
