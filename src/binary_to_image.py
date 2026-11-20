"""
Binary-to-Image Mapper — Stage 1

Converts raw executable files into 2-D grayscale byte-maps
using the Nataraj size-adaptive width table.

Usage (CLI):
    python -m src.binary_to_image <filepath> [--save-png]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from src.config import IMAGES_DIR, NATARAJ_WIDTH_TABLE


# ── Public API ──────────────────────────────────────────────────────────

def _select_width(file_size: int) -> int:
    """Return image width for *file_size* bytes using the Nataraj table."""
    for max_size, width in NATARAJ_WIDTH_TABLE:
        if file_size <= max_size:
            return width
    # Fallback (should never happen because the table ends with inf)
    return NATARAJ_WIDTH_TABLE[-1][1]


def binary_to_grayscale(filepath: str | Path) -> np.ndarray:
    """Read a binary file and return a 2-D ``uint8`` grayscale matrix.

    Parameters
    ----------
    filepath : str or Path
        Path to any binary file (.exe, .dll, .bin, …).

    Returns
    -------
    np.ndarray
        2-D array of shape ``(height, width)`` with dtype ``uint8``.
        The last row is zero-padded if the file size is not an exact
        multiple of the chosen width.
    """
    filepath = Path(filepath)
    raw_bytes = filepath.read_bytes()
    if len(raw_bytes) == 0:
        raise ValueError(f"File is empty: {filepath}")

    byte_array = np.frombuffer(raw_bytes, dtype=np.uint8)
    width = _select_width(len(byte_array))
    height = math.ceil(len(byte_array) / width)

    # Zero-pad to fill the last row completely
    padded_length = height * width
    if len(byte_array) < padded_length:
        byte_array = np.pad(
            byte_array,
            (0, padded_length - len(byte_array)),
            mode="constant",
            constant_values=0,
        )

    return byte_array.reshape(height, width)


def save_grayscale_png(image: np.ndarray, output_path: str | Path) -> Path:
    """Save a 2-D uint8 grayscale array as a PNG file.

    Parameters
    ----------
    image : np.ndarray
        2-D uint8 grayscale matrix.
    output_path : str or Path
        Destination path (parent dirs created automatically).

    Returns
    -------
    Path
        The resolved output path.
    """
    import cv2  # lazy import – only needed when saving

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    return output_path.resolve()


# ── CLI entrypoint ──────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a binary file to a 2-D grayscale byte-map."
    )
    parser.add_argument("filepath", help="Path to the binary file")
    parser.add_argument(
        "--save-png",
        action="store_true",
        help="Export the grayscale image to data/images/",
    )
    args = parser.parse_args()

    filepath = Path(args.filepath)
    if not filepath.exists():
        print(f"Error: file not found -- {filepath}", file=sys.stderr)
        sys.exit(1)

    image = binary_to_grayscale(filepath)
    print(f"Converted {filepath.name}  ->  shape {image.shape}  "
          f"(width selected: {image.shape[1]})")

    if args.save_png:
        out = IMAGES_DIR / f"{filepath.stem}.png"
        save_grayscale_png(image, out)
        print(f"Saved PNG -> {out}")


if __name__ == "__main__":
    main()
