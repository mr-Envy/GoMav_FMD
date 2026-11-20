"""
Unit Tests — Stage 7

Validates DBC fractal dimension bounds, Shannon entropy edge cases,
binary_to_grayscale output integrity, and feature-vector completeness.

Usage:
    python -m pytest tests/ -v
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is importable
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.binary_to_image import binary_to_grayscale
from src.config import FEATURE_COLUMNS
from src.fractal_features import (
    byte_statistics,
    dbc_fractal_dimension,
    extract_all_features,
    glcm_features,
    shannon_entropy,
)


# ── DBC Fractal Dimension Tests ────────────────────────────────────────

class TestDBCFractalDimension:
    """Differential Box-Counting fractal dimension on synthetic surfaces."""

    def test_flat_surface_near_2(self):
        """A perfectly flat surface has D ≈ 2.0."""
        flat = np.full((128, 128), 128, dtype=np.uint8)
        D, R2 = dbc_fractal_dimension(flat)
        assert 2.0 <= D <= 2.3, f"Flat surface D={D}, expected ≈2.0"

    def test_rough_surface_near_3(self):
        """A maximally rough (random) surface should have D closer to 3.0."""
        rng = np.random.default_rng(42)
        rough = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
        D, R2 = dbc_fractal_dimension(rough)
        assert 2.5 <= D <= 3.0, f"Rough surface D={D}, expected >2.5"

    def test_d_in_valid_range(self):
        """D should always be in [2.0, 3.0] for any image."""
        rng = np.random.default_rng(99)
        for _ in range(5):
            img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
            D, R2 = dbc_fractal_dimension(img)
            assert 2.0 <= D <= 3.0, f"D={D} out of [2,3] bounds"
            assert 0.0 <= R2 <= 1.0, f"R²={R2} out of [0,1] bounds"

    def test_r_squared_quality(self):
        """R² should be reasonably high for large random images."""
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
        _, R2 = dbc_fractal_dimension(img)
        assert R2 > 0.8, f"R²={R2}, expected >0.8 for a 256×256 image"

    def test_small_image_does_not_crash(self):
        """Very small images should return safe defaults, not crash."""
        tiny = np.array([[100, 200], [150, 50]], dtype=np.uint8)
        D, R2 = dbc_fractal_dimension(tiny)
        assert 2.0 <= D <= 3.0


# ── Shannon Entropy Tests ──────────────────────────────────────────────

class TestShannonEntropy:
    """Byte-level Shannon entropy."""

    def test_uniform_distribution_max_entropy(self):
        """All 256 byte values equally represented → H ≈ 8.0."""
        uniform = np.arange(256, dtype=np.uint8)
        H = shannon_entropy(uniform)
        assert 7.9 <= H <= 8.0, f"Uniform entropy H={H}, expected ≈8.0"

    def test_constant_zero_entropy(self):
        """All identical bytes → H = 0.0."""
        constant = np.full(1024, 42, dtype=np.uint8)
        H = shannon_entropy(constant)
        assert H == 0.0, f"Constant entropy H={H}, expected 0.0"

    def test_entropy_range(self):
        """H should always be in [0, 8]."""
        rng = np.random.default_rng(123)
        img = rng.integers(0, 256, size=(100, 100), dtype=np.uint8)
        H = shannon_entropy(img)
        assert 0.0 <= H <= 8.0, f"H={H} out of [0,8] bounds"


# ── Binary-to-Grayscale Tests ─────────────────────────────────────────

class TestBinaryToGrayscale:
    """Binary file → 2D uint8 grayscale matrix."""

    def test_valid_output_shape(self):
        """Output should be 2-D uint8 with correct width."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            data = bytes(range(256)) * 10  # 2560 bytes
            f.write(data)
            f.flush()
            img = binary_to_grayscale(f.name)

        assert img.ndim == 2
        assert img.dtype == np.uint8
        # 2560 bytes → width 32 (≤10 KB rule), height = ceil(2560/32) = 80
        assert img.shape == (80, 32)

    def test_empty_file_raises(self):
        """An empty file should raise ValueError."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            f.write(b"")
            f.flush()
            with pytest.raises(ValueError, match="empty"):
                binary_to_grayscale(f.name)

    def test_zero_padding(self):
        """If file size is not a multiple of width, last row is zero-padded."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            f.write(b"\xff" * 33)  # 33 bytes → width 32, height 2
            f.flush()
            img = binary_to_grayscale(f.name)

        assert img.shape == (2, 32)
        # Last row should end with zeros (31 padding bytes)
        assert img[1, 1:].sum() == 0  # bytes 2–32 of row 2 = 0


# ── Byte Statistics Tests ──────────────────────────────────────────────

class TestByteStatistics:
    def test_keys_present(self):
        img = np.zeros((10, 10), dtype=np.uint8)
        stats = byte_statistics(img)
        assert set(stats.keys()) == {"byte_mean", "byte_std", "byte_skew", "byte_kurtosis"}


# ── GLCM Feature Tests ────────────────────────────────────────────────

class TestGLCMFeatures:
    def test_returns_expected_keys(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        feats = glcm_features(img)
        expected = {
            "glcm_contrast_d1", "glcm_homogeneity_d1",
            "glcm_energy_d1", "glcm_correlation_d1",
            "glcm_contrast_d3", "glcm_homogeneity_d3",
            "glcm_energy_d3", "glcm_correlation_d3",
        }
        assert set(feats.keys()) == expected


# ── Full Feature Vector Tests ──────────────────────────────────────────

class TestExtractAllFeatures:
    def test_all_feature_columns_present(self):
        rng = np.random.default_rng(55)
        img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        features = extract_all_features(img)
        for col in FEATURE_COLUMNS:
            assert col in features, f"Missing feature column: {col}"
            assert isinstance(features[col], float), f"{col} is not float"
