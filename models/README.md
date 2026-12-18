# Signora — Local ASL Models Directory

Store trained ASL classifier models in this directory:

- **Default model path (scikit-learn MLP pipeline):**
  `models/asl_alphabet_model.joblib`
- **Exported portable weights (NumPy + JSON model card):**
  `models/asl_alphabet_weights.npz` and `models/asl_alphabet_weights.json`
- **Optional Keras model path (requires TensorFlow):**
  `models/asl_alphabet_model.keras` (alongside `models/asl_alphabet_model.json` containing `"classes"` and `"feature_dim": 96`)

## Model Status in Signora

- **Sign recognition ready (`MODEL LOADED`)** — A valid trained classifier was loaded and verified.
- **Sign model needs setup (`MODEL NOT FOUND` / `MODEL NOT TRAINED`)** — No trained model exists at the configured path yet.
- **Sign recognition unavailable (`MODEL LOAD ERROR`)** — The file format is unsupported or incompatible with the 96-dimensional ASL feature vector.

## Why No Fake Model Is Bundled

Signora does not use random weights, simulated predictions, or hardcoded finger-count guesses for ASL letters. To train or re-evaluate static A–Z classification (paired with kinematic trajectory detection for `J` and `Z`), prepare an ASL dataset as described in `data/README.md` and run:

```bash
.venv/bin/python training/preprocess_dataset.py --input-dir data/asl_alphabet --output data/asl_features.npz
.venv/bin/python training/prepare_dataset.py --features-npz data/asl_features.npz --output data/asl_prepared.npz --augment-copies 1
.venv/bin/python training/train_asl_model.py --dataset data/asl_prepared.npz --output models/asl_alphabet_model.joblib
.venv/bin/python training/evaluate_model.py --dataset data/asl_prepared.npz --model models/asl_alphabet_model.joblib --save-json models/evaluation_report.json
.venv/bin/python training/export_model.py
```
