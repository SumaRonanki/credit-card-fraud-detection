# src/predict.py
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Resolve paths relative to project root (works no matter where you run from)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "fraud_brf.joblib"
THRESH_PATH = PROJECT_ROOT / "models" / "best_threshold_full.json"
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Missing {MODEL_PATH}. Run: python src/train.py (from project root) to generate it."
    )

if not THRESH_PATH.exists():
    raise FileNotFoundError(
        f"Missing {THRESH_PATH}. Run: python src/train.py (from project root) to generate it."
    )

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Missing {DATA_PATH}. Place creditcard.csv in the data/ folder."
    )

def main():
    model = joblib.load(MODEL_PATH)

    with open(THRESH_PATH, "r") as f:
        info = json.load(f)
    threshold = info["threshold"]

    # Sample for quick demo 
    df = pd.read_csv(DATA_PATH).sample(5000, random_state=42)
    X = df.drop(columns=["Class"])

    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= threshold).astype(int)

    print("Threshold:", threshold)
    print("Predicted fraud count (sample run):", int(preds.sum()))
    print("Top 10 predicted probabilities:", np.sort(proba)[-10:])

if __name__ == "__main__":
    main()
