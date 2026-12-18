# SIGNBRIDGE AI — Dataset Preparation Guide

No dataset is bundled in this repository. To train a real ASL alphabet classifier on your Mac:

## 1. Obtain an ASL Alphabet Image Dataset

Download a standard public ASL alphabet image dataset (for example, the Kaggle **ASL Alphabet** dataset or **Massey ASL** dataset) and organize images by letter label:

```text
data/asl_alphabet/
├── A/
│   ├── A001.jpg
│   └── ...
├── B/
├── C/
...
└── Z/
```

Note: `J` and `Z` are dynamic motion letters in ASL and are recognized at runtime via fingertip motion trajectories in `asl/temporal_classifier.py`. The preprocessing script skips `J` and `Z` by default when building the static classifier dataset (pass `--include-jz` if you wish to keep them in the dataset).

## 2. Extract Normalized 96-Dim Hand Landmark Features

Run MediaPipe HandLandmarker + `ASLFeatureProcessor` over the image folders:

```bash
.venv/bin/python training/preprocess_dataset.py \
  --input-dir data/asl_alphabet \
  --output data/asl_features.npz
```

This stores `X_train`, `y_train`, `X_val`, `y_val`, and `classes` in `data/asl_features.npz` (skips images where MediaPipe cannot detect a clear hand).

## 3. Train & Evaluate

```bash
.venv/bin/python training/train_asl_alphabet.py \
  --dataset data/asl_features.npz \
  --output models/asl_alphabet_model.joblib

.venv/bin/python training/evaluate_model.py \
  --dataset data/asl_features.npz \
  --model models/asl_alphabet_model.joblib
```

Once `models/asl_alphabet_model.joblib` is created, click **Reload Model** in the **ASL Reader** view (or restart the app) to switch status to **MODEL LOADED**.
