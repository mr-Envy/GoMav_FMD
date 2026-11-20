"""
GoMav_FMD — Central configuration.

Paths, Nataraj width-lookup table (Nataraj et al., 2011),
DBC box-counting scales, GLCM parameters, and feature-column names.
"""

from pathlib import Path

# ── Project root (resolves correctly from any CWD) ──────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Directory paths ─────────────────────────────────────────────────────
DATA_DIR        = PROJECT_ROOT / "data"
RAW_DIR         = DATA_DIR / "raw"
BENIGN_DIR      = RAW_DIR / "benign"
MALWARE_DIR     = RAW_DIR / "malware"
IMAGES_DIR      = DATA_DIR / "images"
PROCESSED_DIR   = DATA_DIR / "processed"
FEATURES_PATH   = PROCESSED_DIR / "features.parquet"
MODELS_DIR      = PROJECT_ROOT / "models"
MODEL_PATH      = MODELS_DIR / "rf_fractal_model.joblib"
SCALER_PATH     = MODELS_DIR / "scaler.joblib"

# ── Nataraj width lookup table ──────────────────────────────────────────
# Maps (max_file_size_in_bytes) → image_width.
# Binary files are reshaped into 2-D matrices with this width;
# the height is derived from  ceil(len(bytes) / width).
NATARAJ_WIDTH_TABLE: list[tuple[int, int]] = [
    (10 * 1024,          32),    # ≤ 10 KB
    (30 * 1024,          64),    # ≤ 30 KB
    (60 * 1024,         128),    # ≤ 60 KB
    (100 * 1024,        256),    # ≤ 100 KB
    (200 * 1024,        384),    # ≤ 200 KB
    (500 * 1024,        512),    # ≤ 500 KB
    (1000 * 1024,       768),    # ≤ 1 MB
    (float("inf"),     1024),    # > 1 MB
]

# ── Differential Box-Counting (DBC) ────────────────────────────────────
DBC_SCALES: list[int] = [2, 3, 4, 6, 8, 12, 16, 32, 64]

# ── GLCM parameters ────────────────────────────────────────────────────
GLCM_DISTANCES: list[int] = [1, 3]
GLCM_ANGLES: list[float] = [0.0]            # 0° (horizontal)
GLCM_LEVELS: int = 256                       # full 8-bit range
GLCM_PROPERTIES: list[str] = [
    "contrast", "homogeneity", "energy", "correlation",
]

# ── Feature column names (order matters for model I/O) ──────────────────
FEATURE_COLUMNS: list[str] = [
    # Fractal
    "dbc_fractal_dim",
    "dbc_r_squared",
    # Entropy
    "shannon_entropy",
    # Byte statistics
    "byte_mean",
    "byte_std",
    "byte_skew",
    "byte_kurtosis",
    # GLCM (distance-1)
    "glcm_contrast_d1",
    "glcm_homogeneity_d1",
    "glcm_energy_d1",
    "glcm_correlation_d1",
    # GLCM (distance-3)
    "glcm_contrast_d3",
    "glcm_homogeneity_d3",
    "glcm_energy_d3",
    "glcm_correlation_d3",
]
