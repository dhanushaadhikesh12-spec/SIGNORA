# Signora — Sign. Understand. Communicate.

**Signora** is an offline-first macOS desktop sign language learning and communication assistant built with Python, PySide6, OpenCV, MediaPipe, and scikit-learn. Show your hand to your Mac camera, see recognized American Sign Language (ASL) letters, practice the alphabet, assemble words, and hear them spoken aloud.

---

## What Signora Can Do

- **Home:** Friendly start screen with a **Start Signing** button, plain camera status, and quick cards for **Read Signs**, **Practice**, and **My Words**.
- **Sign Reader:** Live camera feed showing your hand, clear letter recognition, easy feedback (`Looks good!`, `Not sure. Try again.`, `Please show your hand clearly.`), and a Word Builder (`Add Letter`, `Add Space`, `Delete Last Letter`, `Clear Word`, `Confirm Word`, `Read Word / Speak`, `Stop Speaking`).
- **Practice:** Step through ASL letters **A–Z** with clear written hand tips, dataset sample photos when present (`Marxulia/asl_sign_languages_alphabets_v03`), encouraging feedback (`Correct!`, `Almost! Try again.`), alphabet progress tracking, and **Learn My Hand** personalization.
- **My Words:** Manage and edit words made while signing, hear them spoken aloud with macOS offline speech, copy text, and save useful words locally.
- **Settings (Beginner + Advanced):**
  - **General, Camera, Voice, Recognition:** Camera selection & restart, hand outline toggle, macOS offline voice selection/speed/volume, automatic confirmed-word speech, hold timing, sensitivity, and personalized learning on/off or reset.
  - **Advanced Tools:** Isolated technical tab containing recognition accuracy cutoffs, model status & evaluation reports, practiced prototype management, local dataset recording, experimental user model training, experimental dynamic vocabulary status (*Coming soon*), session history, and optional extra gesture modes (Finger Counting 1–5 and motion audio triggers).

---

## Supported & Experimental Features

- **Supported Today:**
  - Real-time recognition for **24 static ASL alphabet hand shapes (`A–I`, `K–Y`)** via a trained local neural network (`models/asl_alphabet_model.joblib` / `models/asl_alphabet_weights.npz`).
  - Motion trajectory recognition for dynamic alphabet letters **`J`** and **`Z`**.
  - Temporal stabilization, duplicate frame suppression, unknown-sign / low-confidence filtering, and local prototype personalization (`data/asl_personalization.json`).
  - Word assembly and offline macOS `say` speech synthesis.
- **Experimental / Coming Soon (Not Ready for Production Use):**
  - Dynamic multi-frame vocabulary signs (`HELLO`, `THANK YOU`, `PLEASE`, `HELP`, `YES`, `NO`, `SORRY`, `GOOD`, `BAD`) remain marked **Coming soon / Model not available yet** until a multi-signer sequence model (`models/asl_dynamic_model.joblib`) is trained.
- **Current Limitations:**
  - Signora is an **ASL alphabet recognition, fingerspelling, and learning assistant** — it is not a full ASL-to-English grammatical sentence translator.
  - Poor lighting, strong backlight, heavy motion blur, or hands angled completely edge-on to the camera can reduce tracking accuracy.

---

## Installation & macOS Setup (Apple Silicon)

### 1. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Or run the included setup helper:

```bash
chmod +x setup.sh
./setup.sh
```

### 2. macOS Camera Permission

1. Open **System Settings → Privacy & Security → Camera**.
2. Allow camera access for Terminal / iTerm2 / Antigravity IDE.
3. All camera frames, recognition, personalization, and speech run locally on your Mac — no video is uploaded.

---

## Launching Signora

```bash
.venv/bin/python main.py
```

### How to Use Signora

1. Click **Start Signing** on the **Home** screen (or **Turn Camera On** in **Sign Reader**).
2. Hold your hand inside the camera frame.
3. Signora recognizes your letter and adds it to your word once held steady (or press **Add Letter**).
4. Press **Confirm Word**, **Read Word / Speak**, or visit **My Words** to edit, save, and hear phrases spoken.
5. Open **Practice** to step through **A–Z** and use **Learn My Hand** so Signora adapts to your natural hand shape (requires at least 3 consistent captures; inconsistent samples are rejected automatically and base weights are never overwritten).

---

## Dataset & Model Provenance

- **Static ASL Alphabet Dataset:** Derived from [`Marxulia/asl_sign_languages_alphabets_v03`](https://huggingface.co/datasets/Marxulia/asl_sign_languages_alphabets_v03) (`data/asl_alphabet/`, 10,873 images processed into `7,763` valid 96-dimensional geometric hand-landmark vectors in `data/asl_features.npz`).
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
- **Held-out Dataset Metrics (`models/evaluation_report.json`):** `95.45%` accuracy on `1,165` unaugmented test samples across 24 static classes, `100.0%` synthetic OOV rejection, `0.302 ms/sample` CPU inference latency. Real-world webcam accuracy varies with lighting, framing, and signer differences.

---

## Running Automated Tests

```bash
MPLCONFIGDIR=/tmp/six_seven_mpl .venv/bin/pytest -v
```
