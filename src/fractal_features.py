"""
Fractal & Texture Feature Extractor — Stage 2

Extracts interpretable, CPU-efficient feature vectors from 2-D
grayscale byte-maps:

* Differential Box-Counting (DBC) fractal dimension  D ∈ [2, 3]
* Shannon entropy  H ∈ [0, 8]
* Byte-level statistical moments
* GLCM texture descriptors (contrast, homogeneity, energy, correlation)

Usage (library):
    from src.fractal_features import extract_all_features
    features = extract_all_features(grayscale_image)
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats
from skimage.feature import graycomatrix, graycoprops

from src.config import (
    DBC_SCALES,
    GLCM_ANGLES,
    GLCM_DISTANCES,
    GLCM_LEVELS,
    GLCM_PROPERTIES,
)


# ── Differential Box-Counting (DBC) ────────────────────────────────────

def dbc_fractal_dimension(
    image: np.ndarray,
    scales: list[int] | None = None,
) -> tuple[float, float]:
    """Compute the DBC fractal dimension of a 2-D grayscale surface.

    The image is treated as a 3-D surface ``z = intensity(x, y)``.
    For each grid scale *s*, the image is partitioned into
    ``(s × s)`` blocks and the number of boxes required to cover the
    surface is counted.  The fractal dimension *D* is the slope of the
    log-log regression ``log(N) ~ D · log(1/s)``.

    Parameters
    ----------
    image : np.ndarray
        2-D uint8 grayscale matrix.
    scales : list[int], optional
        Box scales to use.  Defaults to :pydata:`DBC_SCALES`.

    Returns
    -------
    D : float
        Estimated fractal dimension (expected range [2.0, 3.0]).
    r_squared : float
        Coefficient of determination of the log-log fit.
    """
    if scales is None:
        scales = DBC_SCALES

    image = image.astype(np.float64)
    H, W = image.shape
    M = max(H, W)
    G = 256  # number of gray levels

    # Filter out scales that are larger than the image dimensions
    valid_scales = [s for s in scales if s <= min(H, W)]
    if len(valid_scales) < 2:
        # Not enough scales for regression — fall back to safe defaults
        return 2.0, 0.0

    log_inv_scales: list[float] = []
    log_counts: list[float] = []

    for s in valid_scales:
        # Number of blocks along each axis
        n_rows = H // s
        n_cols = W // s

        if n_rows == 0 or n_cols == 0:
            continue

        # Crop to exact multiple of s
        cropped = image[:n_rows * s, :n_cols * s]

        # Reshape into (n_rows, s, n_cols, s) blocks
        blocks = cropped.reshape(n_rows, s, n_cols, s).transpose(0, 2, 1, 3)
        # blocks shape: (n_rows, n_cols, s, s)

        # For each block, find min and max intensities
        block_min = blocks.reshape(n_rows, n_cols, -1).min(axis=2)
        block_max = blocks.reshape(n_rows, n_cols, -1).max(axis=2)

        # Sarkar-Chaudhuri DBC z-axis scaling:
        # The spatial grid divides each axis into M/s partitions.
        # The z-axis (gray levels) must be partitioned proportionally,
        # so each z-box has height  s_z = G * s / M.
        # This ensures D ∈ [2, 3] for 2-D surfaces:
        #   flat surface → D ≈ 2.0,  maximally rough → D ≈ 3.0.
        s_z = G * s / M
        n_boxes = np.floor((block_max - block_min) / s_z).astype(np.int64) + 1

        total_boxes = int(n_boxes.sum())
        if total_boxes > 0:
            log_inv_scales.append(np.log(1.0 / s))
            log_counts.append(np.log(total_boxes))

    if len(log_inv_scales) < 2:
        return 2.0, 0.0

    # Linear regression:  log(N) = D * log(1/s) + c
    x = np.array(log_inv_scales)
    y = np.array(log_counts)
    slope, intercept, r_value, _, _ = sp_stats.linregress(x, y)
    r_squared = r_value ** 2

    # Clamp D to theoretical bounds
    D = float(np.clip(slope, 2.0, 3.0))
    return D, float(r_squared)


# ── Shannon Entropy ────────────────────────────────────────────────────

def shannon_entropy(image: np.ndarray) -> float:
    """Compute byte-level Shannon entropy  H ∈ [0, 8].

    Parameters
    ----------
    image : np.ndarray
        Any-shape uint8 array (flattened internally).

    Returns
    -------
    float
        Shannon entropy in bits.
    """
    flat = image.ravel().astype(np.uint8)
    # Count occurrences of each byte value 0–255
    counts = np.bincount(flat, minlength=256).astype(np.float64)
    probs = counts / counts.sum()
    # Avoid log(0)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


# ── Byte Statistics ────────────────────────────────────────────────────

def byte_statistics(image: np.ndarray) -> dict[str, float]:
    """Compute mean, std, skewness and kurtosis of byte values.

    Parameters
    ----------
    image : np.ndarray
        Any-shape uint8 array.

    Returns
    -------
    dict
        Keys: ``byte_mean``, ``byte_std``, ``byte_skew``, ``byte_kurtosis``.
    """
    flat = image.ravel().astype(np.float64)
    return {
        "byte_mean":     float(np.mean(flat)),
        "byte_std":      float(np.std(flat)),
        "byte_skew":     float(sp_stats.skew(flat)),
        "byte_kurtosis": float(sp_stats.kurtosis(flat)),
    }


# ── GLCM Texture Features ─────────────────────────────────────────────

def glcm_features(image: np.ndarray) -> dict[str, float]:
    """Extract GLCM texture descriptors at configured distances & angles.

    Parameters
    ----------
    image : np.ndarray
        2-D uint8 grayscale matrix.

    Returns
    -------
    dict
        Keys follow the pattern ``glcm_{property}_d{distance}``.
    """
    # Ensure uint8
    img = image.astype(np.uint8)

    # Downsample large images to keep GLCM computation tractable
    max_dim = 512
    if img.shape[0] > max_dim or img.shape[1] > max_dim:
        factor_h = max(1, img.shape[0] // max_dim)
        factor_w = max(1, img.shape[1] // max_dim)
        img = img[::factor_h, ::factor_w]

    glcm = graycomatrix(
        img,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )

    result: dict[str, float] = {}
    for d_idx, d in enumerate(GLCM_DISTANCES):
        for prop in GLCM_PROPERTIES:
            val = graycoprops(glcm, prop)[d_idx, 0]
            result[f"glcm_{prop}_d{d}"] = float(val)
    return result


# ── Combined Feature Extraction ────────────────────────────────────────

def extract_all_features(image: np.ndarray) -> dict[str, float]:
    """Extract the full feature vector from a 2-D grayscale byte-map.

    Returns a dict whose keys match :pydata:`FEATURE_COLUMNS` in
    ``config.py``.

    Parameters
    ----------
    image : np.ndarray
        2-D uint8 grayscale matrix.

    Returns
    -------
    dict[str, float]
        Feature vector with all DBC, entropy, byte-stat, and GLCM values.
    """
    D, r2 = dbc_fractal_dimension(image)
    H = shannon_entropy(image)
    b_stats = byte_statistics(image)
    g_feats = glcm_features(image)

    features: dict[str, float] = {
        "dbc_fractal_dim": D,
        "dbc_r_squared":   r2,
        "shannon_entropy": H,
    }
    features.update(b_stats)
    features.update(g_feats)
    return features
