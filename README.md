\# Credit Card Fraud Detection (Imbalanced ML)



\## Results (Final Model: Balanced Random Forest)

\- Validation PR-AUC: 0.684

\- Test PR-AUC: 0.761

\- Chosen threshold (validation): 0.47

\- Test confusion matrix: TN=56174, FP=689, FN=10, TP=89

\- Fraud metrics (Class=1): Precision=0.114, Recall=0.899, F1=0.203



\## Business trade-off (cost-based)

Assumption: FP=1 (investigation) and FN=10 (missed fraud)

\- Logistic Regression cost: 884

\- Balanced Random Forest cost: 789



\## Interpretability

Top features by importance: V14, V10, V4, V12, V17, V3, V16, V11, V7, V2.



\## Artifacts

\- Model: models/fraud\_brf.joblib

\- Threshold: models/best\_threshold\_full.json



