"""
ML Classifier & Evaluation — Stage 4

Trains Random Forest and XGBoost classifiers on the extracted feature
set, performs stratified K-Fold cross-validation, runs an ablation
benchmark (fractal+texture vs. entropy-only), and saves the best model.

Usage (CLI):
    python -m src.train
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURES_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    MODELS_DIR,
    SCALER_PATH,
)

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


# ── Helpers ────────────────────────────────────────────────────────────

def _load_dataset() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load the parquet feature store and return (df, X, y)."""
    if not FEATURES_PATH.exists():
        print(f"Error: {FEATURES_PATH} not found. "
              "Run `python -m src.build_dataset` first.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_parquet(FEATURES_PATH)
    # Ensure only expected feature columns are used (and present)
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    if not available:
        print("Error: no recognized feature columns in the dataset.",
              file=sys.stderr)
        sys.exit(1)

    X = df[available].values.astype(np.float64)
    y = df["label"].values.astype(np.int64)
    return df, X, y


def _evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray,
              y_prob: np.ndarray | None = None) -> dict:
    """Print and return classification metrics."""
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else 0.0
    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(classification_report(y_true, y_pred,
                                target_names=["benign", "malware"]))
    print(f"  ROC-AUC : {auc:.4f}")
    print(f"  F1      : {f1:.4f}")
    print(f"\n  Confusion Matrix:\n{confusion_matrix(y_true, y_pred)}")
    return {"name": name, "f1": f1, "roc_auc": auc}


# ── Training ───────────────────────────────────────────────────────────

def train(n_splits: int = 5) -> None:
    """Train, evaluate, ablate, and save the best model."""
    df, X_all, y = _load_dataset()

    # ── Scale features ──────────────────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    results: list[dict] = []

    # ── 1.  Random Forest (all features) ────────────────────────────
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_pred = cross_val_predict(rf, X_scaled, y, cv=cv, method="predict")
    rf_prob = cross_val_predict(rf, X_scaled, y, cv=cv, method="predict_proba")[:, 1]
    results.append(_evaluate("Random Forest (all features)", y, rf_pred, rf_prob))

    # ── 2.  XGBoost (all features) ──────────────────────────────────
    if _HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        xgb_pred = cross_val_predict(xgb, X_scaled, y, cv=cv, method="predict")
        xgb_prob = cross_val_predict(xgb, X_scaled, y, cv=cv,
                                     method="predict_proba")[:, 1]
        results.append(_evaluate("XGBoost (all features)", y, xgb_pred, xgb_prob))
    else:
        print("\n[WARN] XGBoost not installed -- skipping XGB evaluation.")

    # ── 3.  Ablation: entropy-only baseline ─────────────────────────
    entropy_col = "shannon_entropy"
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    if entropy_col in available:
        ent_idx = available.index(entropy_col)
        X_entropy = X_scaled[:, ent_idx].reshape(-1, 1)

        rf_ent = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        ent_pred = cross_val_predict(rf_ent, X_entropy, y, cv=cv, method="predict")
        ent_prob = cross_val_predict(rf_ent, X_entropy, y, cv=cv,
                                     method="predict_proba")[:, 1]
        results.append(_evaluate("RF Baseline (entropy only)", y, ent_pred, ent_prob))

    # ── Summary table ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ABLATION SUMMARY")
    print("=" * 60)
    summary = pd.DataFrame(results)
    print(summary.to_string(index=False))
    print()

    # ── Save best model ─────────────────────────────────────────────
    # Retrain on full data with the best estimator (Random Forest by default)
    print("Retraining Random Forest on full dataset...")
    rf_final = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_final.fit(X_scaled, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_final, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[OK] Model saved -> {MODEL_PATH}")
    print(f"[OK] Scaler saved -> {SCALER_PATH}")

    # ── Feature importances ─────────────────────────────────────────
    importances = rf_final.feature_importances_
    feat_names = [c for c in FEATURE_COLUMNS if c in df.columns]
    imp_df = (
        pd.DataFrame({"feature": feat_names, "importance": importances})
        .sort_values("importance", ascending=False)
    )
    print("\nFeature Importances:")
    print(imp_df.to_string(index=False))


# ── CLI ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the fractal malware classifier."
    )
    parser.add_argument(
        "--folds", type=int, default=5,
        help="Number of CV folds (default: 5).",
    )
    args = parser.parse_args()
    train(n_splits=args.folds)


if __name__ == "__main__":
    main()
