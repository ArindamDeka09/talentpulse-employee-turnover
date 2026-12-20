# TalentPulse — Employee Turnover Prediction System

A leak-free supervised machine learning and HR triage project for **TalentCore Pvt. Ltd.**, built to predict employee attrition (`Employee_Turnover`: `1` = Left, `0` = Stayed) and benchmark **Baseline Logistic Regression (L2)** against **Tuned L1 (Lasso)** and **Tuned L2 (Ridge)** models.

## Problem Statement
Rising employee resignations increase recruitment expenses, delay delivery timelines, and erode institutional knowledge. TalentCore Pvt. Ltd. needs an interpretable, reproducible classifier that flags attrition risk from compensation, tenure, satisfaction, workload, commute, and engineered bonus/training features—without letting duplicate records or unscaled regularization leak information across train/test splits.

## Repository Structure
- `TalentPulse.ipynb` — End-to-end Jupyter notebook covering data audit, deduplication, stratified 80/20 split, 5-fold CV `GridSearchCV` tuning, ROC & confusion matrix diagnostics, L1 coefficient sparsity, and pipeline export
- `app.py` — Streamlit HR risk-scoring UI supporting single-employee slider scoring, dynamic decision thresholds, auto-computed bonus engineering terms, and batch CSV scoring with downloadable results
- `talentcore_model.pkl` — Serialized scikit-learn `Pipeline` (`ColumnTransformer` + `LogisticRegression`)
- `employee_turnover.csv` — Source employee turnover dataset
- `requirements.txt` — Runtime dependencies (`numpy`, `pandas`, `scikit-learn==1.6.1`, `joblib`, `matplotlib`, `seaborn`, `streamlit`)
- `.gitignore` — Excludes local caches, virtual environments, and notebook checkpoints

## Dataset Audit & Leakage Controls
- **Raw vs. deduplicated volume:** `1,350` raw rows and `16` columns (`15` `float64` features + `Employee_Turnover`), containing **450 exact duplicate rows** with `0` conflicting labels. Deduplicating before splitting restores **900 unique records** and prevents train/test leakage.
- **Missingness & balance:** `0` missing values across all columns; deduplicated target distribution is nearly balanced (~`50.89%` stayed / `49.11%` left).
- **Leak-free preprocessing:** `ColumnTransformer` with `SimpleImputer` and `StandardScaler` on numeric columns (plus `OneHotEncoder(handle_unknown="ignore")` if string categoricals are present), fit strictly inside training folds and `GridSearchCV`.

## Model Comparison (900 Deduplicated Rows, 80/20 Stratified Split)
Hyperparameter `C` was tuned over `[0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]` using 5-fold `StratifiedKFold` cross-validation (`scoring="f1"`), selecting `C=1.0` for L1 and `C=0.5` for L2:

| Model | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline LR (L2, C=1.0) | 0.8599 | 0.9467 | 0.8778 | 0.8929 | 0.8523 | 0.8721 | 0.9605 | 9 | 13 |
| Tuned L2 Logistic (C=0.5) | 0.8630 | 0.9469 | 0.8778 | 0.8929 | 0.8523 | 0.8721 | 0.9604 | 9 | 13 |
| Tuned L1 Logistic (C=1.0) | 0.8670 | 0.9475 | 0.8722 | 0.8916 | 0.8409 | 0.8655 | 0.9616 | 9 | 14 |

## Key Findings & L1 Sparsity
- **Model selection trade-off:** **Tuned L1 (`C=1.0`)** leads 5-fold CV (`0.8670` F1, `0.9475` ROC-AUC), while **Baseline LR (`C=1.0`)** and **Tuned L2 (`C=0.5`)** tie on holdout `F1` (`0.8721`, `0.8778` accuracy).
- **Sparsity:** L1 (`C=1.0`) zeroed **1 of 15** features (`Training_Hours`, coefficient `0.0000`), while `Job_Satisfaction`, `Performance_Rating`, `Work_Life_Balance`, `Distance_From_Home`, and `Years_At_Company` carried the largest positive standardized weights.

## Local Setup & Usage
```powershell
git clone [https://github.com/ArindamDeka09/talentpulse-employee-turnover.git](https://github.com/ArindamDeka09/talentpulse-employee-turnover.git)
cd talentpulse-employee-turnover
pip install -r requirements.txt
streamlit run app.py
