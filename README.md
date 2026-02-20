# Credit Card Fraud Detection (Imbalanced ML)

Detect fraudulent credit-card transactions on a highly imbalanced dataset (fraud is rare).  
This project focuses on evaluation methods that make sense for fraud (Precision-Recall / PR-AUC) and selecting a decision threshold based on a business trade-off.

> Dataset note: The dataset is **not included** in this repo.  
> Download the Kaggle **Credit Card Fraud Detection** dataset and place `creditcard.csv` inside `data/`.

---

## Project Structure

```

fraud-detection/
README.md
requirements.txt
requirements_min.txt
.gitignore
src/
 train.py
 predict.py
models/
 fraud_brf.joblib
 best_threshold_full.json
 metrics.json
notebooks/
 01_load_and_check.ipynb
 02_eda.ipynb
 03_baseline_logreg.ipynb
 04_model_balanced_rf.ipynb

```

---

## Results (Final Model: Balanced Random Forest)

- **Validation PR-AUC (Average Precision):** 0.684  
- **Test PR-AUC (Average Precision):** 0.761  
- **Chosen threshold (validation):** 0.47  

**Test Confusion Matrix (threshold = 0.47)**  
- TN = 56174  
- FP = 689  
- FN = 10  
- TP = 89  

**Fraud class metrics (Class = 1)**  
- Precision = 0.114  
- Recall = 0.899  
- F1 = 0.203  

---

## Business Trade-off (Cost-Based)

Simple cost assumption:
- False Positive (FP) = 1 unit (investigation cost)
- False Negative (FN) = 10 units (missed fraud cost)

Cost comparison:
- Logistic Regression cost: **884**
- Balanced Random Forest cost: **789**

Lower cost is better → Balanced Random Forest is preferred under this assumption.

---

## Interpretability

Top features by importance (Balanced Random Forest):  
**V14, V10, V4, V12, V17, V3, V16, V11, V7, V2**

---

## Artifacts

Saved to `models/`:
- Model: `models/fraud_brf.joblib`
- Threshold details: `models/best_threshold_full.json`
- Metrics summary: `models/metrics.json`

---

## How to Run

### 1) Add the Dataset
Place the dataset here:
data/creditcard.csv

### 2) Create Environment + Install (Windows PowerShell)

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```


