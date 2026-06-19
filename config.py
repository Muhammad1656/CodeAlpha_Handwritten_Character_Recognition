"""
config.py
=========
Centralized configuration for the Handwritten Character Recognition project.

Every other module (model.py, train.py, predict.py) imports its constants
from here. This is the SINGLE SOURCE OF TRUTH for hyperparameters, paths,
and dataset metadata. Change values here -- never hard-code them elsewhere.

Author: Senior CV/AI Engineering Team
Project: CodeAlpha_Character_Recognition
"""

import os
import string


# --------------------------------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------------------------------
# Root directory of the project (directory containing this file).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Directory where trained models / checkpoints are saved.
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Directory where plots, logs, and other artifacts are saved.
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Ensure these directories exist at import time so downstream scripts
# never crash on a missing folder.
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Full path to the best-performing saved model (created by ModelCheckpoint).
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.h5")

# Full path to the final model saved at the end of training.
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "final_model.h5")

# Path to the training-history plot (accuracy/loss curves).
TRAINING_PLOT_PATH = os.path.join(OUTPUT_DIR, "training_curves.png")

# Path to the confusion matrix plot generated after evaluation.
CONFUSION_MATRIX_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")


# --------------------------------------------------------------------------
# 2. EMNIST DATASET CONFIGURATION
# --------------------------------------------------------------------------
# Which EMNIST split to use. Options supported by the `emnist` package:
#   'byclass'   -> 62 classes  (0-9, A-Z, a-z)   | unbalanced, most data
#   'bymerge'   -> 47 classes  (merges similar-looking upper/lowercase)
#   'balanced'  -> 47 classes  (balanced samples per class)
#   'letters'   -> 26 classes  (A-Z only, case-insensitive)
#   'digits'    -> 10 classes  (0-9 only)
#   'mnist'     -> 10 classes  (original MNIST digits)
#
# We default to 'balanced' because it gives full digit+letter coverage
# (uppercase + lowercase merged sensibly) with an even class distribution,
# which trains faster and more stably than 'byclass' on commodity hardware.
# Switch to 'byclass' if you need strict case-sensitivity (A vs a).
EMNIST_SPLIT = "balanced"

# --------------------------------------------------------------------------
# 2a. LABEL MAPPINGS PER SPLIT
# --------------------------------------------------------------------------
# EMNIST labels are integer class indices. We need a mapping from class
# index -> human-readable character for displaying predictions. The
# official EMNIST mapping files define these orders explicitly (they are
# NOT simply "0123456789ABCDEFG...").
#
# 'byclass' (62 classes): 0-9, then A-Z, then a-z  (in that exact order)
# 'balanced' (47 classes): digits 0-9, uppercase A-Z, and a SUBSET of
#   lowercase letters that are visually distinct from their uppercase
#   counterparts (e.g. 'c', 'i', 'j', 'k', ... are merged with uppercase
#   because they look identical when handwritten).
#
# The exact 47-class 'balanced' / 'bymerge' mapping, per the official
# EMNIST paper (Cohen et al., 2017) "emnist-balanced-mapping.txt":
#   Index 0-9   : '0'-'9'
#   Index 10-35 : 'A'-'Z'
#   Index 36-46 : 'a','b','d','e','f','g','h','n','q','r','t'
# (Lowercase letters visually similar to uppercase -- c,i,j,k,l,m,o,p,s,u,
#  v,w,x,y,z -- are excluded because 'balanced'/'bymerge' folds them into
#  their uppercase class.)
_BALANCED_LOWERCASE_SUBSET = ["a", "b", "d", "e", "f", "g", "h", "n", "q", "r", "t"]

_BYCLASS_MAPPING = (
    list(string.digits) + list(string.ascii_uppercase) + list(string.ascii_lowercase)
)
_BALANCED_MAPPING = (
    list(string.digits) + list(string.ascii_uppercase) + _BALANCED_LOWERCASE_SUBSET
)

# Master lookup: split name -> ordered list of class labels (index-aligned).
LABEL_MAPPINGS = {
    "byclass": _BYCLASS_MAPPING,      # 62 classes
    "balanced": _BALANCED_MAPPING,    # 47 classes
    "bymerge": _BALANCED_MAPPING,     # 47 classes (same label order as balanced)
    "letters": list(string.ascii_uppercase),  # 26 classes
    "digits": list(string.digits),    # 10 classes
    "mnist": list(string.digits),     # 10 classes
}

# Active label map and class count, derived automatically from EMNIST_SPLIT.
# train.py / predict.py should import CLASS_LABELS and NUM_CLASSES directly
# rather than re-deriving them, to guarantee consistency everywhere.
if EMNIST_SPLIT not in LABEL_MAPPINGS:
    raise ValueError(
        f"Unsupported EMNIST_SPLIT '{EMNIST_SPLIT}'. "
        f"Choose one of: {list(LABEL_MAPPINGS.keys())}"
    )

CLASS_LABELS = LABEL_MAPPINGS[EMNIST_SPLIT]
NUM_CLASSES = len(CLASS_LABELS)

# --------------------------------------------------------------------------
# 2b. MANUAL CSV FALLBACK (for when the `emnist` package's download
#     mirrors are unavailable -- a known recurring issue since both its
#     Google Drive and NIST source URLs have become unreliable).
# --------------------------------------------------------------------------
# If you download the EMNIST CSV files manually (e.g., from the Kaggle
# dataset "crawford/emnist") and place them in a `data/` folder next to
# this file, train.py will automatically use them as a fallback when the
# `emnist` package fails to download. Expected filenames follow the
# pattern: emnist-{split}-train.csv / emnist-{split}-test.csv
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

CSV_TRAIN_PATH = os.path.join(DATA_DIR, f"emnist-{EMNIST_SPLIT}-train.csv")
CSV_TEST_PATH = os.path.join(DATA_DIR, f"emnist-{EMNIST_SPLIT}-test.csv")


# --------------------------------------------------------------------------
# 3. IMAGE / INPUT CONFIGURATION
# --------------------------------------------------------------------------
IMG_HEIGHT = 28
IMG_WIDTH = 28
IMG_CHANNELS = 1  # Grayscale
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# Pixel normalization factor (raw pixel values are 0-255 uint8).
PIXEL_NORM_FACTOR = 255.0


# --------------------------------------------------------------------------
# 4. TRAINING HYPERPARAMETERS
# --------------------------------------------------------------------------
BATCH_SIZE = 128
EPOCHS = 50                 # Upper bound -- EarlyStopping will likely stop sooner.
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.1      # Fraction of training data held out for validation.
RANDOM_SEED = 42            # For reproducibility across numpy/sklearn/TF.

# EarlyStopping configuration
EARLY_STOPPING_MONITOR = "val_loss"
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_RESTORE_BEST = True

# ModelCheckpoint configuration
CHECKPOINT_MONITOR = "val_accuracy"
CHECKPOINT_SAVE_BEST_ONLY = True

# ReduceLROnPlateau configuration (helps squeeze out extra accuracy once
# the model plateaus, without needing a full manual LR schedule).
REDUCE_LR_MONITOR = "val_loss"
REDUCE_LR_FACTOR = 0.5
REDUCE_LR_PATIENCE = 3
REDUCE_LR_MIN_LR = 1e-6


# --------------------------------------------------------------------------
# 5. INFERENCE CONFIGURATION
# --------------------------------------------------------------------------
# Number of top predictions to display in predict.py (e.g., top-3 results).
TOP_K_PREDICTIONS = 3

# Binary threshold value used by cv2.threshold during preprocessing of
# custom (e.g., MS Paint) images. Pixels above this value become 255 in
# the binary mask before EMNIST-style inversion logic is applied.
BINARY_THRESHOLD_VALUE = 127

# Padding (in pixels) added around the detected character's bounding box
# before resizing to 28x28. EMNIST characters are not edge-to-edge; a small
# margin improves recognition accuracy by mimicking the original dataset's
# centering convention.
BOUNDING_BOX_PADDING = 20