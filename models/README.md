# SIGNBRIDGE AI — Local ASL Models Directory

Place your trained ASL alphabet classifier model in this directory:

- **Default model path (scikit-learn MLP pipeline):**
  `models/asl_alphabet_model.joblib`
- **Optional Keras model path (requires TensorFlow):**
  `models/asl_alphabet_model.keras` (alongside `models/asl_alphabet_model.json` containing `"classes"` and `"feature_dim": 96`)

## Model Status Indicators in the App

- **MODEL LOADED** — A valid trained classifier was loaded and verified.
- **MODEL NOT FOUND** — No model file exists at the configured path yet.
- **MODEL NOT TRAINED** — A file exists at the path, but lacks trained weights or class labels.
- **MODEL LOAD ERROR** — The file format is unsupported or incompatible with the 96-dimensional ASL feature vector.

## Why No Fake Model Is Bundled

SIGNBRIDGE AI does not ship random weights, simulated predictions, or hardcoded finger-count guesses. To enable static A–Z recognition (with kinematic trajectory detection for `J` and `Z`), prepare an ASL alphabet dataset as described in `data/README.md` and run:

```bash
.venv/bin/python training/preprocess_dataset.py --input-dir data/asl_alphabet --output data/asl_features.npz
.venv/bin/python training/train_asl_alphabet.py --dataset data/asl_features.npz --output models/asl_alphabet_model.joblib
.venv/bin/python training/evaluate_model.py --dataset data/asl_features.npz --model models/asl_alphabet_model.joblib
```
