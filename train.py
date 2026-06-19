"""
train.py
========
Loads the EMNIST dataset, preprocesses it, trains the CNN defined in
model.py, and persists the best model + training curves to disk.

Pipeline:
    1. Load EMNIST train/test splits via the `emnist` package, falling
       back to manually-downloaded CSV files (see README.md) if the
       package's download mirrors are unavailable.
    2. Normalize pixel values from [0, 255] -> [0, 1].
    3. Reshape flat images into (H, W, 1) tensors for Conv2D layers.
    4. Carve out a validation set from the training data.
    5. Build + compile the CNN (via model.build_cnn_model).
    6. Train with EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau.
    7. Evaluate on the held-out EMNIST test set.
    8. Save accuracy/loss curves as a PNG for the README / report.

Usage:
    python train.py

Author: Senior CV/AI Engineering Team
Project: CodeAlpha_Character_Recognition
"""

import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend -- safe for headless/CI runs.
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

import config
from model import build_cnn_model


def _load_from_csv():
    """
    Load EMNIST data from manually-downloaded CSV files (fallback path).

    Expected CSV format (matches the Kaggle "crawford/emnist" dataset):
        - No header row.
        - Column 0: integer class label.
        - Columns 1-784: flattened 28x28 pixel values (row-major order).

    Returns:
        Tuple of (X_train, y_train, X_test, y_test) as numpy arrays, where
        X_* are uint8 arrays of shape (N, 28, 28) and y_* are integer
        class-index arrays of shape (N,).

    Raises:
        FileNotFoundError: If the expected CSV files are not present in
            config.DATA_DIR.
    """
    import pandas as pd

    if not (os.path.isfile(config.CSV_TRAIN_PATH) and os.path.isfile(config.CSV_TEST_PATH)):
        raise FileNotFoundError(
            "CSV fallback files not found. Expected:\n"
            f"  {config.CSV_TRAIN_PATH}\n"
            f"  {config.CSV_TEST_PATH}\n"
            "Download them manually (see README.md 'Troubleshooting' section) "
            "and place them in the 'data/' folder."
        )

    print(f"[INFO] Loading EMNIST from local CSV files in '{config.DATA_DIR}' ...")

    train_df = pd.read_csv(config.CSV_TRAIN_PATH, header=None)
    test_df = pd.read_csv(config.CSV_TEST_PATH, header=None)

    y_train = train_df.iloc[:, 0].to_numpy(dtype=np.int64)
    X_train = train_df.iloc[:, 1:].to_numpy(dtype=np.uint8).reshape(-1, 28, 28)

    y_test = test_df.iloc[:, 0].to_numpy(dtype=np.int64)
    X_test = test_df.iloc[:, 1:].to_numpy(dtype=np.uint8).reshape(-1, 28, 28)

    # The Kaggle CSV export stores each 28x28 image transposed relative to
    # the `emnist` package's binary loader (which applies .swapaxes(1, 2)
    # internally). We mirror that here so that images look upright and
    # are oriented identically regardless of which loading path is used --
    # this matters because predict.py's preprocessing assumes the same
    # orientation the model was trained on.
    X_train = X_train.swapaxes(1, 2)
    X_test = X_test.swapaxes(1, 2)

    print(f"[INFO] Loaded {X_train.shape[0]:,} training samples and "
          f"{X_test.shape[0]:,} test samples from CSV.")
    return X_train, y_train, X_test, y_test


def load_emnist_data():
    """
    Load the EMNIST train/test splits configured in config.EMNIST_SPLIT.

    Tries the `emnist` package first (auto-downloads on first use). If
    that fails for any reason (the package's download mirrors have been
    unreliable historically), falls back to manually-downloaded CSV files
    in the `data/` folder -- see README.md for download instructions.

    Returns:
        Tuple of (X_train, y_train, X_test, y_test) as numpy arrays, where
        X_* are uint8 arrays of shape (N, 28, 28) and y_* are integer
        class-index arrays of shape (N,).

    Raises:
        RuntimeError: If both the `emnist` package AND the CSV fallback
            fail to provide usable data.
    """
    print(f"[INFO] Loading EMNIST split: '{config.EMNIST_SPLIT}' "
          f"({config.NUM_CLASSES} classes) ...")

    # --- Attempt 1: the `emnist` package (auto-download) ---
    try:
        from emnist import extract_training_samples, extract_test_samples
        X_train, y_train = extract_training_samples(config.EMNIST_SPLIT)
        X_test, y_test = extract_test_samples(config.EMNIST_SPLIT)
        print(f"[INFO] Loaded {X_train.shape[0]:,} training samples and "
              f"{X_test.shape[0]:,} test samples via the emnist package.")
        return X_train, y_train, X_test, y_test
    except ImportError:
        print("[WARN] The 'emnist' package is not installed. "
              "Falling back to local CSV files ...")
    except Exception as exc:
        # Known recurring issue: the emnist package's Google Drive / NIST
        # download mirrors intermittently return an invalid (non-zip)
        # response, raising zipfile.BadZipFile or similar errors.
        print(f"[WARN] emnist package download/extraction failed ({exc}). "
              "Falling back to local CSV files ...")

    # --- Attempt 2: manually-downloaded CSV files ---
    try:
        return _load_from_csv()
    except FileNotFoundError as exc:
        raise RuntimeError(str(exc)) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load EMNIST data from CSV fallback. Original error: {exc}"
        ) from exc


def preprocess_data(X_train, y_train, X_test, y_test):
    """
    Normalize and reshape raw EMNIST arrays into model-ready tensors.

    Args:
        X_train, X_test: uint8 arrays of shape (N, 28, 28).
        y_train, y_test: integer class-index arrays of shape (N,).

    Returns:
        Tuple of (X_train, X_val, y_train, X_val_split, y_train_split,
        y_val, X_test, y_test) -- see inline names; values are float32
        arrays of shape (N, 28, 28, 1) normalized to [0, 1], and integer
        label arrays.
    """
    # --- Normalize pixel intensities from [0, 255] -> [0.0, 1.0] ---
    X_train = X_train.astype("float32") / config.PIXEL_NORM_FACTOR
    X_test = X_test.astype("float32") / config.PIXEL_NORM_FACTOR

    # --- Reshape to add the channel dimension required by Conv2D ---
    # EMNIST arrays come as (N, 28, 28); Conv2D expects (N, 28, 28, 1).
    X_train = X_train.reshape(-1, config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)
    X_test = X_test.reshape(-1, config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)

    # --- Carve out a validation split from the training data ---
    # stratify=y_train ensures every class is proportionally represented
    # in both the training and validation subsets.
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train,
        test_size=config.VALIDATION_SPLIT,
        random_state=config.RANDOM_SEED,
        stratify=y_train,
    )

    print(f"[INFO] Final shapes -> "
          f"train: {X_train_split.shape}, val: {X_val.shape}, test: {X_test.shape}")

    return X_train_split, X_val, y_train_split, y_val, X_test, y_test


def build_callbacks():
    """
    Construct the list of Keras callbacks used during training.

    Returns:
        List of tf.keras.callbacks.Callback instances:
            - EarlyStopping: halts training when val_loss stops improving.
            - ModelCheckpoint: saves the best model (by val_accuracy).
            - ReduceLROnPlateau: shrinks the learning rate on a plateau.
    """
    early_stopping = EarlyStopping(
        monitor=config.EARLY_STOPPING_MONITOR,
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=config.EARLY_STOPPING_RESTORE_BEST,
        verbose=1,
    )

    checkpoint = ModelCheckpoint(
        filepath=config.BEST_MODEL_PATH,
        monitor=config.CHECKPOINT_MONITOR,
        save_best_only=config.CHECKPOINT_SAVE_BEST_ONLY,
        verbose=1,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor=config.REDUCE_LR_MONITOR,
        factor=config.REDUCE_LR_FACTOR,
        patience=config.REDUCE_LR_PATIENCE,
        min_lr=config.REDUCE_LR_MIN_LR,
        verbose=1,
    )

    return [early_stopping, checkpoint, reduce_lr]


def plot_training_curves(history, save_path: str = config.TRAINING_PLOT_PATH):
    """
    Plot and save training/validation accuracy and loss curves.

    Args:
        history: A tf.keras.callbacks.History object returned by model.fit().
        save_path: File path where the resulting PNG plot is saved.
    """
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Accuracy subplot ---
    axes[0].plot(epochs_range, acc, "o-", label="Training Accuracy", color="#2563eb")
    axes[0].plot(epochs_range, val_acc, "o-", label="Validation Accuracy", color="#dc2626")
    axes[0].set_title("Training vs. Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    # --- Loss subplot ---
    axes[1].plot(epochs_range, loss, "o-", label="Training Loss", color="#2563eb")
    axes[1].plot(epochs_range, val_loss, "o-", label="Validation Loss", color="#dc2626")
    axes[1].set_title("Training vs. Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    fig.suptitle(
        f"EMNIST '{config.EMNIST_SPLIT}' Split -- Training History",
        fontsize=14, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Training curves saved to: {save_path}")


def main():
    """Orchestrate the full training pipeline end-to-end."""
    start_time = time.time()

    try:
        np.random.seed(config.RANDOM_SEED)

        # 1. Load raw data.
        X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_emnist_data()

        # 2. Preprocess (normalize, reshape, split).
        X_train, X_val, y_train, y_val, X_test, y_test = preprocess_data(
            X_train_raw, y_train_raw, X_test_raw, y_test_raw
        )

        # 3. Build model.
        print("[INFO] Building CNN architecture ...")
        model = build_cnn_model()
        model.summary()

        # 4. Train.
        print(f"[INFO] Starting training for up to {config.EPOCHS} epochs "
              f"(batch_size={config.BATCH_SIZE}) ...")
        callbacks = build_callbacks()
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=config.EPOCHS,
            batch_size=config.BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )

        # 5. Evaluate on the held-out EMNIST test set.
        print("[INFO] Evaluating on the EMNIST test set ...")
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"[RESULT] Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")

        # 6. Persist final model + training curves.
        model.save(config.FINAL_MODEL_PATH)
        print(f"[INFO] Final model saved to: {config.FINAL_MODEL_PATH}")
        print(f"[INFO] Best checkpoint (by val_accuracy) saved to: {config.BEST_MODEL_PATH}")

        plot_training_curves(history)

        elapsed_minutes = (time.time() - start_time) / 60.0
        print(f"[DONE] Total training time: {elapsed_minutes:.1f} minutes.")

    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[WARN] Training interrupted by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001 -- top-level safety net by design.
        print(f"[ERROR] Unexpected failure during training: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()