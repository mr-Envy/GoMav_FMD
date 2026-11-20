"""
Single-File Inference Engine — Stage 5

Loads the trained model and scaler, extracts features from a single
binary file, and returns a verdict with probability and feature breakdown.

Usage (CLI):
    python -m src.predict <filepath>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

from src.binary_to_image import binary_to_grayscale
from src.config import FEATURE_COLUMNS, MODEL_PATH, SCALER_PATH
from src.fractal_features import extract_all_features


# ── Public API ──────────────────────────────────────────────────────────

def predict_file(filepath: str | Path) -> dict:
    """Analyse a single binary file and return a risk verdict.

    Parameters
    ----------
    filepath : str or Path
        Path to any binary file.

    Returns
    -------
    dict
        ``verdict`` (str), ``probability`` (float), ``features`` (dict),
        ``filename`` (str).
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Load model artefacts
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}.  "
            "Run `python -m src.train` first."
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Extract features
    image = binary_to_grayscale(filepath)
    features = extract_all_features(image)

    # Build feature vector in the correct column order
    available = [c for c in FEATURE_COLUMNS if c in features]
    X = np.array([[features[c] for c in available]])
    X_scaled = scaler.transform(X)

    # Predict
    prob = float(model.predict_proba(X_scaled)[0, 1])
    label = int(model.predict(X_scaled)[0])
    verdict = "MALWARE" if label == 1 else "BENIGN"

    return {
        "verdict": verdict,
        "probability": prob,
        "label": label,
        "features": features,
        "filename": filepath.name,
        "image_shape": image.shape,
    }


# ── CLI ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict whether a binary file is malware."
    )
    parser.add_argument("filepath", help="Path to the binary file to analyse.")
    args = parser.parse_args()

    try:
        result = predict_file(args.filepath)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Pretty-print result
    print(f"\n{'=' * 50}")
    print(f"  File     : {result['filename']}")
    print(f"  Shape    : {result['image_shape']}")
    print(f"  Verdict  : {result['verdict']}")
    print(f"  P(malware): {result['probability']:.4f}")
    print(f"{'=' * 50}")
    print("\nFeature Breakdown:")
    for key, val in result["features"].items():
        print(f"  {key:30s} = {val:.6f}")


if __name__ == "__main__":
    main()
