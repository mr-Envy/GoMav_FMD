"""
Dataset Builder & Synthetic Sample Generator — Stage 3

Walks ``data/raw/benign/`` and ``data/raw/malware/``, converts each
binary to a grayscale byte-map, extracts features, and stores the
result as ``data/processed/features.parquet``.

Includes a synthetic-sample generator so the full pipeline can run
end-to-end without real malware samples.

Usage (CLI):
    python -m src.build_dataset                              # features only
    python -m src.build_dataset --generate-samples           # generate + features
    python -m src.build_dataset --generate-samples --n-samples 200
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.binary_to_image import binary_to_grayscale, save_grayscale_png
from src.config import (
    BENIGN_DIR,
    FEATURES_PATH,
    IMAGES_DIR,
    MALWARE_DIR,
    PROCESSED_DIR,
    FEATURE_COLUMNS,
)
from src.fractal_features import extract_all_features


# ── Synthetic Sample Generator ─────────────────────────────────────────

def _generate_benign_binary(path: Path, rng: np.random.Generator) -> None:
    """Create a synthetic *benign-like* binary file.

    Benign executables tend to have:
    - Recognisable header structures (PE/MZ magic bytes)
    - Repetitive code/data sections → moderate entropy
    - Smooth spatial texture → lower fractal dimension
    """
    size = rng.integers(4_096, 65_536)

    # --- Fake PE header (structured, low-entropy) ---
    header = bytearray(b"MZ" + b"\x90" * 58 + b"PE\x00\x00")  # 64 bytes

    # --- Repetitive code section (moderate entropy) ---
    # Repeat a small pattern across a code section
    pattern = bytes(rng.integers(0, 200, size=32, dtype=np.uint8))
    code_len = size // 2
    code_section = (pattern * (code_len // len(pattern) + 1))[:code_len]

    # --- Structured data section (low entropy) ---
    data_section = bytes(rng.integers(0, 60, size=size - len(header) - code_len, dtype=np.uint8))

    payload = bytes(header) + code_section + data_section
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _generate_malware_binary(path: Path, rng: np.random.Generator) -> None:
    """Create a synthetic *malware-like* binary file.

    Malware samples (especially packed/encrypted) tend to have:
    - High-entropy random byte blocks (encrypted payloads)
    - Scattered structured stubs (unpacking shellcode)
    - Complex, non-uniform spatial texture → higher fractal dimension
    """
    size = rng.integers(4_096, 65_536)

    # --- High-entropy encrypted payload (dominant) ---
    encrypted_len = int(size * 0.75)
    encrypted = bytes(rng.integers(0, 256, size=encrypted_len, dtype=np.uint8))

    # --- Shellcode stub (small structured block) ---
    stub = bytes([0xCC, 0x90, 0xEB, 0xFE] * 16)  # 64 bytes

    # --- Obfuscated data (medium-high entropy) ---
    remaining = size - encrypted_len - len(stub)
    obfuscated = bytes(rng.integers(30, 256, size=max(remaining, 0), dtype=np.uint8))

    payload = encrypted + stub + obfuscated
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def generate_synthetic_samples(
    n_benign: int = 100,
    n_malware: int = 100,
    seed: int = 42,
) -> None:
    """Generate synthetic benign and malware binary files.

    Files are saved under ``data/raw/benign/`` and ``data/raw/malware/``.

    Parameters
    ----------
    n_benign, n_malware : int
        Number of samples per class.
    seed : int
        Random seed for reproducibility.
    """
    rng = np.random.default_rng(seed)

    print(f"Generating {n_benign} synthetic benign samples...")
    for i in tqdm(range(n_benign), desc="Benign"):
        _generate_benign_binary(BENIGN_DIR / f"benign_{i:04d}.bin", rng)

    print(f"Generating {n_malware} synthetic malware samples...")
    for i in tqdm(range(n_malware), desc="Malware"):
        _generate_malware_binary(MALWARE_DIR / f"malware_{i:04d}.bin", rng)

    print(f"[OK] Samples saved to {BENIGN_DIR} and {MALWARE_DIR}")


# ── Feature Dataset Builder ────────────────────────────────────────────

def _collect_files(directory: Path) -> list[Path]:
    """Recursively collect all files under *directory*."""
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file() and not p.name.startswith(".")
    )


def build_feature_dataset(save_images: bool = False) -> pd.DataFrame:
    """Walk benign/malware dirs, extract features, return a DataFrame.

    The result is also written to ``data/processed/features.parquet``.

    Parameters
    ----------
    save_images : bool
        If ``True``, export each grayscale byte-map to ``data/images/``.

    Returns
    -------
    pd.DataFrame
        Rows = samples, columns = feature names + ``label`` + ``filename``.
    """
    records: list[dict] = []

    for label, directory in [("benign", BENIGN_DIR), ("malware", MALWARE_DIR)]:
        files = _collect_files(directory)
        if not files:
            print(f"[WARN] No files found in {directory}")
            continue

        print(f"Processing {len(files)} {label} files...")
        for fpath in tqdm(files, desc=label.capitalize()):
            try:
                image = binary_to_grayscale(fpath)
                features = extract_all_features(image)
                features["label"] = 1 if label == "malware" else 0
                features["filename"] = fpath.name
                records.append(features)

                if save_images:
                    save_grayscale_png(
                        image,
                        IMAGES_DIR / label / f"{fpath.stem}.png",
                    )
            except Exception as exc:
                print(f"  [SKIP] {fpath.name}: {exc}", file=sys.stderr)

    if not records:
        print("Error: no samples processed.  Run with --generate-samples first.",
              file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(records)

    # Ensure column order matches config
    ordered_cols = FEATURE_COLUMNS + ["label", "filename"]
    df = df[[c for c in ordered_cols if c in df.columns]]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEATURES_PATH, index=False)
    print(f"[OK] Saved {len(df)} feature vectors -> {FEATURES_PATH}")
    print(f"  Label distribution:\n{df['label'].value_counts().to_string()}")
    return df


# ── CLI ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the feature dataset from raw binary samples."
    )
    parser.add_argument(
        "--generate-samples",
        action="store_true",
        help="Generate synthetic benign/malware binaries first.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=100,
        help="Number of samples per class (default: 100).",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Export grayscale PNGs alongside features.",
    )
    args = parser.parse_args()

    if args.generate_samples:
        generate_synthetic_samples(
            n_benign=args.n_samples,
            n_malware=args.n_samples,
        )

    build_feature_dataset(save_images=args.save_images)


if __name__ == "__main__":
    main()
