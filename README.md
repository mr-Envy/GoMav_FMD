# GoMav_FMD — Fractal-Based Static Malware Detector

**GoMav_FMD** is a lightweight, static malware detection and binary visualization system that converts raw executable files into 2D grayscale byte maps and classifies them using **Differential Box-Counting (DBC) fractal dimension**, **Shannon entropy**, and **Gray-Level Co-occurrence Matrix (GLCM) texture features**.

By analyzing geometric self-similarity and structural complexity across multiple spatial scales, GoMav_FMD detects obfuscated, packed, and polymorphic binaries without executing code or relying on fragile cryptographic hashes.


## Project End Goals & Success Criteria

1. **Zero-Execution Static Pipeline:** Convert arbitrary binary files (`.exe`, `.dll`, `.bin`) into normalized 2D grayscale representations using size-adaptive width mapping (Nataraj et al., 2011) safely without sandbox overhead.
2. **Multi-Scale Fractal & Texture Feature Engineering:** Extract interpretable, CPU-efficient feature vectors combining:
   - **Differential Box-Counting (DBC) Fractal Dimension ($D \in [2.0, 3.0]$)** & log-log regression goodness-of-fit ($R^2$)
   - **Byte-level Shannon Entropy ($H \in [0.0, 8.0]$)** & statistical byte moments
   - **GLCM Texture Descriptors** (Contrast, Homogeneity, Energy, Correlation)
3. **High-Accuracy Classification & Packed-Binary Resilience:**
   - Achieve **$\ge 95\%$ ROC-AUC** and **$\ge 92\%$ F1-Score** on held-out test binaries using Random Forest / XGBoost classifiers.
   - Benchmark **Fractal + Texture hybrid features** against a **Shannon Entropy-only baseline** to evaluate false-positive reduction on legitimate packed executables (e.g., UPX-compressed tools).
4. **Interactive Inspection Dashboard (Streamlit):** Deliver a local web app allowing security analysts to upload any binary, inspect its 2D grayscale byte layout, view the log-log box-counting regression curve, and review feature-level risk explanations.


## System Architecture

```
Raw Binary (.exe / .dll / .bin)
        │
        ▼
[1. Binary-to-Image Mapper]  ──► Size-adaptive 2D uint8 grayscale matrix (src/binary_to_image.py)
        │
        ▼
[2. Feature Extractor]       ──► DBC Fractal Dimension (D, R²), Shannon Entropy, GLCM Texture (src/fractal_features.py)
        │
        ▼
[3. Parquet Feature Store]   ──► Columnar dataset stored at data/processed/features.parquet (src/build_dataset.py)
        │
        ▼
[4. ML Classifier & Eval]    ──► Stratified K-Fold CV, Random Forest vs. XGBoost, ROC-AUC / F1 (src/train.py)
        │
        ▼
[5. Streamlit Dashboard]     ──► Live binary upload, byte-map viewer, log-log D plot, risk verdict (app/streamlit_app.py)

```


## 📂 Project Structure

```

GoMav_FMD/
├── app/
│   └── streamlit_app.py          # Interactive analyst dashboard
├── data/
│   ├── raw/
│   │   ├── benign/               # Clean binary samples (gitignored)
│   │   └── malware/              # Malicious binary samples / image datasets (gitignored)
│   ├── images/                   # Exported 2D grayscale PNG visualizations
│   └── processed/
│       └── features.parquet      # Extracted feature vectors and labels
├── models/
│   ├── rf_fractal_model.joblib   # Trained classification artifact (gitignored)
│   └── scaler.joblib             # Feature scaler artifact (gitignored)
├── notebooks/
│   └── 01_eda_box_counting.ipynb # Exploratory plots comparing benign vs. packed vs. malware D values
├── src/
│   ├── __init__.py
│   ├── config.py                 # Paths, Nataraj width lookup table, DBC box scales
│   ├── binary_to_image.py        # Raw bytes -> padded 2D uint8 matrix
│   ├── fractal_features.py       # Differential Box-Counting, Shannon entropy, GLCM extraction
│   ├── build_dataset.py          # Batch feature extraction pipeline -> Parquet
│   ├── train.py                  # Model training, ablation benchmark, metric reporting
│   └── predict.py                # Single-file inference engine for CLI and UI
├── tests/
│   └── test_box_counting.py      # Unit tests verifying D bounds on synthetic surfaces
├── .gitignore
├── README.md
└── requirements.txt
```