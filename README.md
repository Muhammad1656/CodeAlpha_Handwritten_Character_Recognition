# CodeAlpha_Character_Recognition

> A production-grade deep learning pipeline for recognizing handwritten digits (0-9) and letters (A-Z) using Convolutional Neural Networks trained on the EMNIST dataset — with full support for real-world inference on custom, user-drawn images (e.g., from MS Paint).

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Overview

This project implements an end-to-end **Handwritten Character Recognition** system. A CNN is trained on the **EMNIST (Extended MNIST)** dataset — a superset of the classic MNIST digits dataset that also includes uppercase and lowercase letters — and is then deployed as a CLI tool capable of classifying handwritten characters from **any external image file**, including simple drawings made in MS Paint, scanned notes, or whiteboard photos.

The defining engineering challenge this project solves is the **domain gap between training data and real-world input**: EMNIST images are white strokes on a black background, while real-world images (MS Paint, scans, photos) are typically the opposite. `predict.py` implements a robust OpenCV preprocessing pipeline — automatic polarity detection, Otsu thresholding, bounding-box cropping, and centering — to bridge this gap reliably.

### Key Features

- 🧠 **Deep CNN architecture** with 3 convolutional blocks, batch normalization, and dropout regularization.
- 📊 **EMNIST `balanced` split** (47 classes: digits + uppercase + a disambiguated lowercase subset) — configurable to `byclass` (62 classes) for full case-sensitivity.
- 🖼️ **Real-world image inference** with automatic black/white polarity correction, bounding-box-based cropping, and aspect-ratio-preserving resize.
- ⚙️ **Centralized configuration** (`config.py`) — every hyperparameter and path lives in one place.
- 🛑 **Training safeguards**: `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau` callbacks.
- 📈 **Automatic training curve generation** (accuracy/loss plots saved as PNG).
- 🧪 **Robust error handling** throughout — missing files, blank images, corrupted models, and dataset download failures all fail gracefully with actionable messages.
- 🔝 **Top-K predictions** with confidence scores, not just a single best guess.

---

## 🏗️ Architecture

### Project Structure

```
CodeAlpha_Character_Recognition/
├── config.py              # Centralized hyperparameters, paths, label mappings
├── model.py                # CNN architecture definition (build_cnn_model)
├── train.py                 # EMNIST loading, preprocessing, training, evaluation
├── predict.py              # CLI inference on custom real-world images
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── models/                   # Saved model checkpoints (.h5) — created at runtime
├── outputs/                  # Training curves, confusion matrices — created at runtime
└── samples/                  # Example test images
```

### CNN Architecture (`model.py`)

| Block | Layers | Output Shape |
|---|---|---|
| Input | `Input(28, 28, 1)` | (28, 28, 1) |
| Conv Block 1 | 2× `Conv2D(32)` + `BatchNorm` + `MaxPool` + `Dropout(0.25)` | (14, 14, 32) |
| Conv Block 2 | 2× `Conv2D(64)` + `BatchNorm` + `MaxPool` + `Dropout(0.25)` | (7, 7, 64) |
| Conv Block 3 | `Conv2D(128)` + `BatchNorm` + `MaxPool` + `Dropout(0.3)` | (3, 3, 128) |
| Head | `Flatten` → `Dense(256)` + `BatchNorm` + `Dropout(0.5)` → `Dense(num_classes, softmax)` | (num_classes,) |

- **Optimizer:** Adam (configurable learning rate, default `0.001`)
- **Loss:** `sparse_categorical_crossentropy` (labels are plain integer indices, not one-hot)
- **Regularization:** L2 weight decay on all Conv/Dense layers + Dropout + BatchNorm
- **Total parameters:** ~448K (lightweight enough to train on CPU)

### Real-World Inference Pipeline (`predict.py`)

```
Input Image (any format/size)
        │
        ▼
Grayscale conversion (cv2.IMREAD_GRAYSCALE)
        │
        ▼
Otsu binary thresholding (auto-adaptive ink/background separation)
        │
        ▼
Polarity auto-detection & inversion
   (ensures white-ink-on-black-background, matching EMNIST convention)
        │
        ▼
Bounding-box detection of ink region → crop with padding → square-pad
        │
        ▼
Resize to 28×28 (INTER_AREA interpolation)
        │
        ▼
Normalize [0,255] → [0,1] → reshape to (1, 28, 28, 1)
        │
        ▼
Model inference → Top-K characters + confidence scores
```

---

## 🚀 Installation

### Prerequisites
- Python 3.9 or higher
- pip
- ~2 GB free disk space (for EMNIST dataset download on first training run)
- An internet connection (required once, to download EMNIST via the `emnist` package)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<Muhammad1656>/CodeAlpha_Handwritten_Character_Recognition.git
cd CodeAlpha_Handwritten_Character_Recognition

# 2. (Recommended) Create a virtual environment
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** The first time you run `train.py`, the `emnist` package will automatically download the EMNIST dataset (~500 MB) from its public mirror. This requires an internet connection but only happens once — subsequent runs use the cached copy.

---

## 🎯 Usage

### 1. Training the Model

```bash
python train.py
```

This will:
1. Download/load the EMNIST `balanced` split (configurable in `config.py`).
2. Normalize and reshape the data.
3. Train the CNN with `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`.
4. Evaluate on the EMNIST test set and print final accuracy.
5. Save the best model to `models/best_model.h5` and the final model to `models/final_model.h5`.
6. Save training/validation accuracy & loss curves to `outputs/training_curves.png`.

**Example output:**
```
[INFO] Loading EMNIST split: 'balanced' (47 classes) ...
[INFO] Loaded 112,800 training samples and 18,800 test samples.
[INFO] Final shapes -> train: (101520, 28, 28, 1), val: (11280, 28, 28, 1), test: (18800, 28, 28, 1)
[INFO] Building CNN architecture ...
...
[RESULT] Test Loss: 0.3214 | Test Accuracy: 0.8923
[INFO] Final model saved to: models/final_model.h5
[INFO] Training curves saved to: outputs/training_curves.png
[DONE] Total training time: 18.4 minutes.
```

### 2. Predicting on a Custom Image (e.g., MS Paint)

1. Open MS Paint (or any drawing tool), draw a single digit or letter in black on a white canvas, and save it as a `.png` (e.g., `my_letter.png`).
2. Run:

```bash
python predict.py --image path/to/my_letter.png
```

**Example output:**
```
========================================
  PREDICTIONS FOR: my_letter.png
========================================
  1. 'A'  --  94.62% confidence
  2. 'R'  --  3.18% confidence
  3. '4'  --  1.05% confidence
========================================
```

#### CLI Options

| Flag | Short | Description | Default |
|---|---|---|---|
| `--image` | `-i` | Path to the input image **(required)** | — |
| `--model` | `-m` | Path to a trained `.h5` model | `models/best_model.h5` |
| `--top-k` | `-k` | Number of top predictions to display | `3` |
| `--debug` | — | Save the preprocessed 28×28 image alongside the input, for visual inspection | off |

```bash
# Example: use the final (non-checkpoint) model and show top 5 predictions
python predict.py -i samples/test_digit_7.png -m models/final_model.h5 -k 5 --debug
```

---

## ⚙️ Configuration

All tunable parameters live in `config.py`. Notable options:

```python
EMNIST_SPLIT = "balanced"   # 'balanced' (47 classes) or 'byclass' (62 classes, case-sensitive)
BATCH_SIZE = 128
EPOCHS = 50                 # Upper bound; EarlyStopping typically stops earlier
LEARNING_RATE = 0.001
BOUNDING_BOX_PADDING = 20   # Padding (px) around detected ink during preprocessing
TOP_K_PREDICTIONS = 3
```

Switching `EMNIST_SPLIT` to `"byclass"` enables full uppercase/lowercase distinction (62 classes) at the cost of longer training time and a class-imbalanced dataset.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| **TensorFlow / Keras** | CNN model definition, training, and inference |
| **OpenCV (cv2)** | Image I/O, thresholding, contour/bounding-box detection, resizing |
| **EMNIST (`emnist` package)** | Source dataset for digits + letters |
| **NumPy** | Array manipulation and normalization |
| **scikit-learn** | Stratified train/validation splitting |
| **Matplotlib** | Training/validation curve visualization |

---

## 🧩 Troubleshooting

### `zipfile.BadZipFile: File is not a zip file` / EMNIST download fails

This is a **known, recurring issue with the `emnist` PyPI package itself** — not your setup. Its download mirrors (Google Drive and the original NIST server) have both become unreliable: Google Drive sometimes returns an HTML "virus scan" warning page instead of the actual file, and the NIST mirror sometimes redirects to its homepage instead of serving `gzip.zip`. When this happens you'll see a tiny (~100-120 KB) "download" instead of the real ~500+ MB file, followed by a zip-parsing error.

**`train.py` already handles this automatically**: if the `emnist` package fails for any reason, it falls back to loading from local CSV files. To use the fallback:

1. Go to the Kaggle dataset **[crawford/emnist](https://www.kaggle.com/datasets/crawford/emnist)** (you'll need a free Kaggle account to download).
2. Download the two CSV files matching your configured split (default is `balanced`):
   - `emnist-balanced-train.csv`
   - `emnist-balanced-test.csv`
   
   (If you changed `EMNIST_SPLIT` in `config.py` to e.g. `byclass`, download `emnist-byclass-train.csv` / `emnist-byclass-test.csv` instead.)
3. Create a `data/` folder inside the project root (next to `config.py`) if it doesn't already exist, and place both CSV files inside it:
   ```
   CodeAlpha_Character_Recognition/
   └── data/
       ├── emnist-balanced-train.csv
       └── emnist-balanced-test.csv
   ```
4. Run `python train.py` again. You'll see `[WARN] emnist package download/extraction failed ...` followed by `[INFO] Loading EMNIST from local CSV files ...` — this is expected and means the fallback is working correctly.

### Other issues

- **`FileNotFoundError: Trained model not found`** — Run `python train.py` before `python predict.py`.
- **Low confidence / wrong predictions on custom images** — Ensure the character is drawn with a thick enough stroke and reasonably centered; use the `--debug` flag to inspect what the model actually "sees" after preprocessing.

---

## 📄 License

This project is released under the MIT License.