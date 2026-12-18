# Signora — Sign. Understand. Communicate.

**Signora** is an offline-first macOS desktop sign language learning and communication assistant built with Python, PySide6, OpenCV, MediaPipe, and scikit-learn. Show your hand to your Mac camera, see recognized American Sign Language (ASL) letters, practice the alphabet, build words, and hear them spoken aloud.

---

## What Signora Can Do

- **Home:** Welcoming start screen with a **Start Signing** button, plain camera status indicator, and quick cards for **Read Signs**, **Practice**, and **My Words**.
- **Sign Reader:** Large webcam preview with hand tracking, clear recognized letter display, simple feedback (`Looks good!`, `Not sure. Try again.`, `Please show your hand clearly.`), `? How to use camera` help, and a Word Builder (`Add Letter`, `Add Space`, `Delete Last Letter`, `Clear Word`, `Confirm Word`, `Read Word / Speak`, `Stop Speaking`, `Voice Settings`, `Copy`).
- **Practice:** Interactive guide for learning ASL letters **A–Z** with written instructions, real dataset sample photos when available (`Marxulia/asl_sign_languages_alphabets_v03`), encouraging feedback (`Correct!`, `Almost! Try again.`), alphabet progress bar (`Practiced X of 26 letters`), `Previous`/`Next` navigation, and **Learn My Hand** adaptive learning.
- **My Words:** Simple communication workspace synced with Sign Reader so you can edit text, save useful words locally, copy phrases, and speak them aloud using macOS offline voices.
- **Settings:**
  - **General:** Appearance, automatic camera startup, quick word suggestions, and reset application preferences.
  - **Camera:** Camera device picker, mirror preview, hand outline guide toggle, restart camera, and camera permission status.
  - **Voice:** Enable/disable spoken voice, speak confirmed words automatically, voice selection, speaking speed, volume, **Test Voice**, and **Stop Speech**.
  - **Recognition:** Sensitivity, hold timing, frame stability, personalized hand learning toggle, and reset personalized learning.
  - **Advanced Tools:** Isolated tab hosting confidence cutoffs, practiced sign management, model status & evaluation summary, local dataset collection, experimental user model training, experimental dynamic vocabulary status (*Coming soon*), session history, and optional extra gesture modes.

---

## Project Structure

```text
SIGNORA/
├── main.py                      # Application entry point & dependency check
├── setup.sh                     # Virtual environment setup helper
├── requirements.txt             # Python dependencies
├── pytest.ini                   # Pytest configuration
├── app/
│   ├── application.py           # Qt bootstrapper & macOS GUI session guard
│   └── config.py                # Typed settings persistence & path relocation
├── asl/
│   ├── asl_detector.py          # Sign recognition pipeline orchestrator
│   ├── confidence.py            # Confidence calibration, entropy & unknown-sign checks
│   ├── continuous_tracker.py    # Continuous signing segmenter
│   ├── data_collector.py        # Local sample capture, .npz export & experimental trainer
│   ├── dynamic_vocabulary.py    # Experimental sequence model scaffold (Coming soon)
│   ├── feature_processor.py     # 96-dim normalized hand landmark feature extractor
│   ├── fingerspelling.py        # Temporal stabilization & double-letter handling
│   ├── model_manager.py         # Local .joblib / .npz / .keras model loader
│   ├── models.py                # ASL prediction & confidence data models
│   ├── personalization.py       # Local user prototype adaptation & outlier filtering
│   ├── static_classifier.py     # Calibrated static A–Z neural network inference
│   ├── temporal_classifier.py   # Dynamic J and Z motion trajectory classifier
│   └── text_builder.py          # Shared word/sentence buffer & quick suggestions
├── audio/
│   ├── speech_engine.py         # Non-blocking queued macOS `say` voice engine
│   └── meme_audio_player.py     # Asynchronous local audio playback for extra modes
├── camera/
│   ├── camera_manager.py        # OpenCV AVFoundation capture & safe device lookup
│   └── frame_processor.py       # Background QThread capture & recognition pipeline
├── detection/
│   ├── finger_counter.py        # Optional Finger Counting (1–5) detector
│   ├── hand_detector.py         # MediaPipe HandLandmarker wrapper
│   ├── pose_detector.py         # MediaPipe PoseLandmarker wrapper
│   ├── motion_tracker.py        # Optional vertical motion tracker & calibration
│   ├── huss_detector.py         # Optional chest cross-uncross detector
│   └── gesture_classifier.py    # Mode routing & stabilization
├── training/
│   ├── preprocess_dataset.py    # Extracts 96-dim landmark vectors from A–Z folders
│   ├── prepare_dataset.py       # Stratified train/val/test split & train augmentation
│   ├── train_asl_model.py       # Trains v1.1.0 MLPClassifier + OOV boundary radius
│   ├── evaluate_model.py        # Accuracy, confusion matrix, OOV rejection & latency
│   ├── export_model.py          # Exports portable NumPy weights (.npz) & model card
│   └── train_dynamic_asl.py     # Experimental sequence trainer scaffold
├── ui/
│   ├── main_window.py           # Clean 5-item sidebar navigation & orchestrator
│   ├── home_view.py             # Beginner Home view
│   ├── asl_reader_view.py       # Simplified Sign Reader & Word Builder
│   ├── practice_view.py         # A–Z Practice screen with progress tracker
│   ├── my_words_view.py         # My Words editor & saved phrases
│   ├── settings_view.py         # Tabbed Settings + isolated Advanced Tools
│   ├── model_personalization_page.py # Personalization & local data tools (Advanced)
│   ├── camera_widget.py         # Webcam preview, selector & restart controls
│   ├── pages.py                 # Advanced gesture/audio/history pages
│   └── styles.py                # Clean accessible blue & white design system
├── models/
│   ├── asl_alphabet_model.joblib
│   ├── asl_alphabet_weights.npz
│   └── evaluation_report.json
├── assets/
│   ├── icons/app_icon.svg
│   └── models/
│       ├── hand_landmarker.task
│       └── pose_landmarker_lite.task
└── tests/
```

---

## Supported & Experimental Features

- **Supported Today:**
  - Real-time recognition for **24 static ASL alphabet hand shapes (`A–I`, `K–Y`)** via a trained local neural network (`models/asl_alphabet_model.joblib` / `models/asl_alphabet_weights.npz`).
  - Trajectory recognition for dynamic alphabet letters **`J`** and **`Z`**.
  - Temporal stabilization, duplicate frame suppression, confidence-aware unknown-sign filtering, and local prototype personalization (`data/asl_personalization.json`).
  - Word assembly, local saved words, and offline macOS `say` speech output.
- **Experimental / Coming Soon:**
  - Multi-frame dynamic sign vocabulary (`HELLO`, `THANK YOU`, `PLEASE`, `HELP`, `YES`, `NO`, `SORRY`, `GOOD`, `BAD`) is marked **Coming soon — Model not available yet** until a multi-signer sequence model (`models/asl_dynamic_model.joblib`) is trained.
- **Current Limitations:**
  - Signora is an **ASL alphabet recognition, fingerspelling, and learning assistant**, not a full ASL-to-English grammatical sentence translator.
  - Dim lighting, heavy motion blur, or viewing the hand edge-on reduces landmark confidence.

---

## Installation & macOS Setup (Apple Silicon)

### 1. Create Virtual Environment & Install Dependencies

```bash
cd /Users/dhanushaadhikesh/Projects/SIGNORA
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Or run the setup helper:

```bash
chmod +x setup.sh
./setup.sh
```

### 2. macOS Camera Permission

1. Open **System Settings → Privacy & Security → Camera**.
2. Enable camera access for Terminal / iTerm2 / Antigravity IDE.
3. All camera frames, hand tracking, personalization, and speech run locally on your Mac — no video is uploaded.

---

## Launching Signora

```bash
cd /Users/dhanushaadhikesh/Projects/SIGNORA
.venv/bin/python main.py
```

### Quick Walkthrough

1. Click **Start Signing** on **Home** (or **Turn Camera On** in **Sign Reader**).
2. Hold an ASL letter steady inside the frame until Signora adds it to your word (or press **Add Letter**).
3. Press **Confirm Word**, **Read Word / Speak**, or switch to **My Words** to edit, save phrases, and hear them spoken aloud.
4. Open **Practice** to step through **A–Z** and click **Learn My Hand** to teach Signora your natural hand shape (requires at least 3 consistent captures; inconsistent samples are rejected without modifying the base model).

---

## Dataset & Model Provenance

- **Static ASL Alphabet Dataset:** Derived from [`Marxulia/asl_sign_languages_alphabets_v03`](https://huggingface.co/datasets/Marxulia/asl_sign_languages_alphabets_v03) (`data/asl_alphabet/`, 10,873 images processed into `7,763` valid 96-dimensional landmark feature vectors in `data/asl_features.npz`).
- **Training & Evaluation Pipeline (`training/`):**
  ```bash
  # Prepare 70/15/15 split with training-only augmentation
  .venv/bin/python training/prepare_dataset.py --features-npz data/asl_features.npz --output data/asl_prepared.npz --augment-copies 1

  # Train StandardScaler + MLPClassifier v1.1.0 + OOV radius
  .venv/bin/python training/train_asl_model.py --dataset data/asl_prepared.npz --output models/asl_alphabet_model.joblib

  # Evaluate held-out accuracy, OOV rejection & latency
  .venv/bin/python training/evaluate_model.py --dataset data/asl_prepared.npz --model models/asl_alphabet_model.joblib --save-json models/evaluation_report.json

  # Export portable weights (.npz + .json)
  .venv/bin/python training/export_model.py
  ```
- **Observed Held-Out Metrics (`models/evaluation_report.json`):** `95.45%` accuracy on `1,165` unaugmented test samples across 24 static classes, `100.0%` synthetic OOV rejection, and `0.302 ms/sample` CPU inference latency. Real-world webcam accuracy varies with lighting, framing, and signer differences.

---

## Running Automated Tests

```bash
cd /Users/dhanushaadhikesh/Projects/SIGNORA
MPLCONFIGDIR=/tmp/signora_mpl_cache .venv/bin/pytest -v
```
