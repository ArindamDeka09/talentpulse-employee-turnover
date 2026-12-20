# TalentPulse — Employee Turnover Prediction System

Leak-free supervised ML assignment for **TalentCore Pvt. Ltd.** comparing Baseline Logistic Regression, Tuned L1 (Lasso), and Tuned L2 (Ridge) on `employee_turnover.csv` (1,350 raw rows deduplicated to 900 unique records before splitting).

## Contents
- `TalentPulse.ipynb` — End-to-end audit, stratified 80/20 split, 5-fold CV tuning, ROC/confusion-matrix plots, L1 sparsity analysis, and export
- `talentcore_model.pkl` — Serialized scikit-learn `Pipeline` export
- `employee_turnover.csv` — Source dataset
- `requirements.txt` — Pinned runtime dependencies
