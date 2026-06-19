"""
predict.py
==========
Command-line inference script for recognizing a handwritten character
from a real-world image (e.g., drawn in MS Paint, scanned, or photographed).

Crucial CV/preprocessing logic
-------------------------------
EMNIST images are WHITE strokes on a BLACK background. Real-world images
(MS Paint canvases, scanned notebook pages, whiteboard photos) are almost
always the opposite: BLACK/dark strokes on a WHITE/light background. If we
feed a non-inverted image straight into a model trained on EMNIST, the
network will see an (almost) fully-lit image with a dark "hole" where the
character is -- the exact inverse of what it learned -- and predictions
will be near-random.

This script therefore:
    1. Reads the image and converts it to grayscale.
    2. Applies a binary threshold to separate ink from background.
    3. Automatically detects whether the result is "dark ink on light
       background" and inverts it if so, guaranteeing EMNIST-style
       "light ink on dark background" orientation.
    4. Finds the bounding box of the ink region and crops to it (with
       padding), so the character is centered and fills the frame the
       way EMNIST characters do -- this dramatically improves accuracy
       versus naively resizing the entire canvas.
    5. Resizes to 28x28, normalizes to [0, 1], and reshapes to the
       (1, 28, 28, 1) tensor the model expects.

Usage:
    python predict.py --image path/to/character.png
    python predict.py --image path/to/character.png --model models/best_model.h5

Author: Senior CV/AI Engineering Team
Project: CodeAlpha_Character_Recognition
"""

import argparse
import os
import sys

import cv2
import numpy as np

import config

# TensorFlow import is deferred into main()/load_trained_model() so that
# `python predict.py --help` stays fast and doesn't require a GPU-capable
# TF build just to print usage info.


def parse_args() -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Predict the handwritten character (digit or letter) contained "
            "in a single image file."
        )
    )
    parser.add_argument(
        "image", nargs="?", type=str, default=None,
        help="Path to the input image (positional alternative to --image)."
    )
    parser.add_argument(
        "--image", "-i", dest="image_flag", required=False, type=str, default=None,
        help="Path to the input image (e.g., a PNG exported from MS Paint)."
    )
    parser.add_argument(
        "--model", "-m", required=False, type=str,
        default=config.BEST_MODEL_PATH,
        help=f"Path to the trained .h5 model file (default: {config.BEST_MODEL_PATH})."
    )
    parser.add_argument(
        "--top-k", "-k", required=False, type=int,
        default=config.TOP_K_PREDICTIONS,
        help=f"Number of top predictions to display (default: {config.TOP_K_PREDICTIONS})."
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Save the intermediate preprocessed 28x28 image to disk for visual inspection."
    )
    return parser.parse_args()


def resolve_image_path(args: argparse.Namespace) -> str:
    """
    Resolve the image path from either the positional argument or the
    --image/-i flag, supporting both usage styles:
        python predict.py SS.png
        python predict.py --image SS.png

    Raises:
        SystemExit: If neither form was provided.
    """
    path = args.image_flag or args.image
    if not path:
        print(
            "[ERROR] No image path provided. Usage:\n"
            "  python predict.py <image_path>\n"
            "  python predict.py --image <image_path>",
            file=sys.stderr,
        )
        sys.exit(1)
    return path


def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk in grayscale mode.

    Args:
        image_path: Path to the image file.

    Returns:
        A 2D numpy array (H, W) of dtype uint8.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file exists but OpenCV cannot decode it as an image.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found at path: '{image_path}'")

    # IMREAD_GRAYSCALE collapses any RGB(A) image to single-channel grayscale
    # directly during decode, which is faster and simpler than converting
    # via cv2.cvtColor after a color load.
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(
            f"OpenCV failed to decode '{image_path}'. The file may be "
            "corrupted or in an unsupported format."
        )

    return image


def preprocess_for_model(gray_image: np.ndarray,
                          debug_save_path: str = None) -> np.ndarray:
    """
    Convert a raw grayscale image of a handwritten character into the
    normalized (1, 28, 28, 1) tensor expected by the CNN.

    Steps:
        1. Binary threshold (Otsu's method) to cleanly separate ink from
           background regardless of lighting/anti-aliasing.
        2. Auto-detect polarity and invert if needed, so the result is
           ALWAYS white ink (255) on a black background (0) -- matching
           EMNIST's convention.
        3. Isolate the single largest connected ink blob (discarding any
           smaller artifacts such as border lines or stray marks), crop
           to its bounding box with padding.
        4. Dilate the cropped stroke slightly to bold thin lines, which
           preserves fine detail (e.g., a letter's crossbar) through the
           downscale to 28x28.
        5. Resize to 28x28 using area interpolation (best for shrinking).
        6. Normalize pixel values to [0, 1] and reshape for the model.

    Args:
        gray_image: 2D uint8 numpy array, the raw grayscale input image.
        debug_save_path: If provided, the final 28x28 preprocessed image
            is written to this path (scaled back to 0-255) for visual
            debugging.

    Returns:
        A float32 numpy array of shape (1, 28, 28, 1), normalized to [0, 1].

    Raises:
        ValueError: If no ink/foreground pixels are detected at all (i.e.,
            the image appears to be blank).
    """
    # --- Step 1: Binary threshold via Otsu's method ---
    # Otsu automatically picks the optimal threshold from the image's own
    # histogram, which is far more robust than a fixed value across
    # different pen widths, anti-aliasing, and lighting conditions.
    _, binary = cv2.threshold(
        gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # --- Step 2: Auto-detect polarity and invert if necessary ---
    # Heuristic: in a typical MS-Paint-style image, the background
    # (majority of pixels) is white/light and the ink is a minority of
    # dark pixels. After Otsu thresholding, count how many pixels are
    # "on" (255). If MORE than half the image is white, we assume that's
    # the background -- meaning ink is currently black-on-white -- so we
    # invert to get the EMNIST-style white-ink-on-black-background.
    white_pixel_ratio = np.count_nonzero(binary == 255) / binary.size
    if white_pixel_ratio > 0.5:
        binary = cv2.bitwise_not(binary)

    # --- Step 3: Isolate the actual character, ignoring border artifacts ---
    # Screenshots/exports often include a thin border line or UI artifact
    # running along the image edges. Such an artifact can have a LARGER
    # contour area than the actual handwritten character (a thin line
    # spanning the full image width still encloses a sizeable area), so
    # picking the single largest contour by area is not reliable on its
    # own. Instead, we explicitly discard any contour that touches the
    # image border (a real, intentionally-drawn character is virtually
    # never placed flush against the very edge of the canvas) and then
    # pick the largest contour among what remains.
    img_h, img_w = binary.shape
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError(
            "No handwritten strokes detected in the image -- it appears "
            "to be blank after thresholding. Please provide an image with "
            "a clearly visible character."
        )

    def touches_border(contour, margin: int = 2) -> bool:
        """True if the contour's bounding box touches/nears the image edge."""
        bx, by, bw, bh = cv2.boundingRect(contour)
        return (
            bx <= margin
            or by <= margin
            or bx + bw >= img_w - margin
            or by + bh >= img_h - margin
        )

    interior_contours = [c for c in contours if not touches_border(c)]

    # Fall back to ALL contours if every single one touches the border
    # (e.g., a character drawn edge-to-edge with no margin at all) --
    # better to proceed with a possibly-imperfect crop than to fail outright.
    candidate_contours = interior_contours if interior_contours else contours

    largest_contour = max(candidate_contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    # Build a clean mask containing ONLY the largest blob, discarding any
    # smaller artifacts (border lines, dust specks, stray marks) entirely.
    clean_mask = np.zeros_like(binary)
    cv2.drawContours(clean_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
    binary = cv2.bitwise_and(binary, clean_mask)

    pad = config.BOUNDING_BOX_PADDING

    # Clamp padded coordinates to stay within image bounds.
    x_start = max(x - pad, 0)
    y_start = max(y - pad, 0)
    x_end = min(x + w + pad, binary.shape[1])
    y_end = min(y + h + pad, binary.shape[0])

    cropped = binary[y_start:y_end, x_start:x_end]

    # --- Step 4: Thicken thin strokes via dilation ---
    # Hand-drawn characters from trackpads/mice (especially default-width
    # brushes) often have much thinner strokes than EMNIST's training
    # images. When such a thin stroke is downscaled to 28x28, fine details
    # (e.g., a letter's crossbar) can fade or vanish entirely. A light
    # dilation bolds the stroke BEFORE resizing, preserving structure that
    # would otherwise be lost to anti-aliasing during the shrink.
    kernel = np.ones((3, 3), np.uint8)
    cropped = cv2.dilate(cropped, kernel, iterations=1)

    # Make the crop square (pad the shorter dimension) so resizing to
    # 28x28 doesn't distort the character's aspect ratio.
    crop_h, crop_w = cropped.shape
    side = max(crop_h, crop_w)
    square = np.zeros((side, side), dtype=np.uint8)
    y_offset = (side - crop_h) // 2
    x_offset = (side - crop_w) // 2
    square[y_offset:y_offset + crop_h, x_offset:x_offset + crop_w] = cropped

    # --- Step 5: Resize to the model's expected input size ---
    resized = cv2.resize(
        square, (config.IMG_WIDTH, config.IMG_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    if debug_save_path:
        cv2.imwrite(debug_save_path, resized)
        print(f"[DEBUG] Preprocessed 28x28 image saved to: {debug_save_path}")

    # --- Step 6: Normalize and reshape for the model ---
    normalized = resized.astype("float32") / config.PIXEL_NORM_FACTOR
    tensor = normalized.reshape(1, config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)

    return tensor


def load_trained_model(model_path: str):
    """
    Load a trained Keras model from disk.

    Args:
        model_path: Path to a .h5 (or SavedModel directory) file.

    Returns:
        A loaded tf.keras.Model instance.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Run `python train.py` first to train and save a model."
        )

    # Deferred import: avoids paying TensorFlow's import cost for simple
    # `--help` invocations and gives a cleaner error message if TF itself
    # is missing.
    from tensorflow.keras.models import load_model
    model = load_model(model_path)
    return model


def predict_top_k(model, input_tensor: np.ndarray, top_k: int = config.TOP_K_PREDICTIONS):
    """
    Run inference and return the top-k predicted characters with confidences.

    Args:
        model: A loaded tf.keras.Model.
        input_tensor: Preprocessed input of shape (1, 28, 28, 1).
        top_k: Number of top predictions to return.

    Returns:
        List of (character, confidence_percent) tuples, sorted descending
        by confidence.
    """
    probabilities = model.predict(input_tensor, verbose=0)[0]  # shape: (num_classes,)

    # argsort ascending, then reverse and slice for the top-k descending.
    top_indices = np.argsort(probabilities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        character = config.CLASS_LABELS[idx]
        confidence = float(probabilities[idx]) * 100.0
        results.append((character, confidence))

    return results


def main():
    """Run the end-to-end CLI prediction workflow."""
    args = parse_args()
    image_path = resolve_image_path(args)

    try:
        # 1. Load and preprocess the input image.
        gray_image = load_image(image_path)
        debug_path = None
        if args.debug:
            base, _ = os.path.splitext(image_path)
            debug_path = f"{base}_preprocessed_debug.png"
        input_tensor = preprocess_for_model(gray_image, debug_save_path=debug_path)

        # 2. Load the trained model.
        model = load_trained_model(args.model)

        # 3. Run inference.
        top_predictions = predict_top_k(model, input_tensor, top_k=args.top_k)

        # 4. Display results.
        print("\n" + "=" * 40)
        print(f"  PREDICTIONS FOR: {os.path.basename(image_path)}")
        print("=" * 40)
        for rank, (character, confidence) in enumerate(top_predictions, start=1):
            print(f"  {rank}. '{character}'  --  {confidence:.2f}% confidence")
        print("=" * 40 + "\n")

    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 -- top-level safety net by design.
        print(f"[ERROR] Unexpected failure during prediction: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()