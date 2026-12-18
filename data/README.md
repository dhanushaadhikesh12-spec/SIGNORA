# Signora — Dataset Preparation Guide

No image dataset is committed in Git history. To prepare and train the local ASL alphabet classifier on macOS:

## 1. Obtain an ASL Alphabet Image Dataset

Download a standard public ASL alphabet image dataset (for example, [`Marxulia/asl_sign_languages_alphabets_v03`](https://huggingface.co/datasets/Marxulia/asl_sign_languages_alphabets_v03), Kaggle **ASL Alphabet**, or **Massey ASL**) and organize images by letter label:

```text
data/asl_alphabet/
├── A/
│   ├── A_0000.jpg
│   └── ...
├── B/
├── C/
...
└── Z/
```

Note: `J` and `Z` are dynamic motion letters in ASL and are recognized at runtime via fingertip trajectories in `asl/temporal_classifier.py`. The preprocessing script skips `J` and `Z` by default when building the static classifier dataset (pass `--include-jz` if you wish to include them).

## 2. Extract Normalized 96-Dim Hand Landmark Features

Run MediaPipe HandLandmarker + `ASLFeatureProcessor` over the image folders:

```bash
.venv/bin/python training/preprocess_dataset.py \
  --input-dir data/asl_alphabet \
  --output data/asl_features.npz
```

## 3. Split, Train & Evaluate

```bash
.venv/bin/python training/prepare_dataset.py \
  --features-npz data/asl_features.npz \
  --output data/asl_prepared.npz \
  --augment-copies 1

.venv/bin/python training/train_asl_model.py \
  --dataset data/asl_prepared.npz \
  --output models/asl_alphabet_model.joblib

.venv/bin/python training/evaluate_model.py \
  --dataset data/asl_prepared.npz \
  --model models/asl_alphabet_model.joblib \
  --save-json models/evaluation_report.json
```

Once `models/asl_alphabet_model.joblib` is created, click **Reload Model** inside **Settings → Advanced Tools → Model & Learning Tools** (or restart Signora) to activate live recognition.
