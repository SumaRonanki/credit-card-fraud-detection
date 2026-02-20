# src/train.py
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline


def tune_threshold(y_true, proba, precision_min=0.10):
    """Pick threshold that maximizes recall while keeping precision >= precision_min."""
    thresholds = np.linspace(0.01, 0.99, 99)
    best = None

    for t in thresholds:
        preds = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()

        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)

        if precision >= precision_min:
            if best is None or recall > best["recall"]:
                best = {
                    "threshold": float(t),
                    "precision": float(precision),
                    "recall": float(recall),
                    "tp": int(tp),
                    "fp": int(fp),
                    "fn": int(fn),
                }

    return best


def cost_score(fp, fn, fp_cost=1, fn_cost=10):
    return fp_cost * fp + fn_cost * fn


def main():
    parser = argparse.ArgumentParser(
        description="Train fraud model (Balanced Random Forest) + threshold tuning"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/creditcard.csv",
        help="Path to creditcard.csv (relative to project root unless absolute)",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory to save model + threshold (relative to project root unless absolute)",
    )
    parser.add_argument(
        "--precision-min",
        type=float,
        default=0.10,
        help="Minimum precision constraint for threshold selection",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=300,
        help="Number of trees in BalancedRandomForest",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--fp-cost",
        type=int,
        default=1,
        help="Cost of a false positive",
    )
    parser.add_argument(
        "--fn-cost",
        type=int,
        default=10,
        help="Cost of a false negative",
    )
    args = parser.parse_args()

    # Resolve paths relative to project root (works no matter where you run from)
    project_root = Path(__file__).resolve().parents[1]

    data_path = Path(args.data_path)
    if not data_path.is_absolute():
        data_path = (project_root / data_path).resolve()

    models_dir = Path(args.models_dir)
    if not models_dir.is_absolute():
        models_dir = (project_root / models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Could not find dataset at: {data_path}\n"
            f"Place creditcard.csv under {project_root / 'data'} or pass --data-path"
        )

    # Load
    df = pd.read_csv(data_path)
    if "Class" not in df.columns:
        raise ValueError("Expected column 'Class' not found in dataset.")

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Split: 60/20/20 stratified
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=args.random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=args.random_state, stratify=y_temp
    )

    print("Project root:", project_root)
    print("Data path:", data_path)
    print("Models dir:", models_dir)
    print("Sizes:", X_train.shape, X_val.shape, X_test.shape)
    print("Fraud rates:", y_train.mean(), y_val.mean(), y_test.mean())

    # Preprocess (scaling not required for trees but keeps pipeline consistent)
    num_cols = X_train.columns.tolist()
    preprocess = ColumnTransformer(
        transformers=[("num", StandardScaler(), num_cols)],
        remainder="drop",
    )

    # Model
    brf = ImbPipeline(
        steps=[
            ("prep", preprocess),
            (
                "model",
                BalancedRandomForestClassifier(
                    n_estimators=args.n_estimators,
                    random_state=args.random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # Train
    brf.fit(X_train, y_train)

    # Validation PR-AUC + threshold tuning
    val_proba = brf.predict_proba(X_val)[:, 1]
    val_ap = average_precision_score(y_val, val_proba)
    best = tune_threshold(y_val.to_numpy(), val_proba, precision_min=args.precision_min)

    print(f"\nValidation PR-AUC: {val_ap:.6f}")
    print("Best threshold (validation):", best)

    if best is None:
        raise RuntimeError(
            "No threshold met the precision constraint. "
            "Try lowering --precision-min (e.g., 0.05)."
        )

    # Test evaluation
    test_proba = brf.predict_proba(X_test)[:, 1]
    test_ap = average_precision_score(y_test, test_proba)
    t = best["threshold"]
    test_preds = (test_proba >= t).astype(int)

    cm = confusion_matrix(y_test, test_preds)
    tn, fp, fn, tp = cm.ravel()
    cost = cost_score(fp, fn, fp_cost=args.fp_cost, fn_cost=args.fn_cost)

    print(f"\nTest PR-AUC: {test_ap:.6f}")
    print("Test confusion matrix:\n", cm)
    print("\nClassification report:\n", classification_report(y_test, test_preds, digits=4))
    print(f"Cost (FP={args.fp_cost}, FN={args.fn_cost}): {cost}")

    # Save artifacts
    model_path = models_dir / "fraud_brf.joblib"
    threshold_path = models_dir / "best_threshold_full.json"
    metrics_path = models_dir / "metrics.json"

    joblib.dump(brf, model_path)

    with open(threshold_path, "w") as f:
        json.dump(best, f)

    with open(metrics_path, "w") as f:
        json.dump(
            {
                "val_pr_auc": float(val_ap),
                "test_pr_auc": float(test_ap),
                "threshold": float(t),
                "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                "cost": int(cost),
                "cost_params": {"fp_cost": int(args.fp_cost), "fn_cost": int(args.fn_cost)},
                "precision_min": float(args.precision_min),
                "n_estimators": int(args.n_estimators),
                "random_state": int(args.random_state),
            },
            f,
            indent=2,
        )

    print("\nSaved model:", model_path)
    print("Saved threshold:", threshold_path)
    print("Saved metrics:", metrics_path)


if __name__ == "__main__":
    main()
