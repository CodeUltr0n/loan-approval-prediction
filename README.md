<div align="center">

# Loan Approval Prediction System

### End-to-End Credit Risk Classification & Feature Engineering Pipeline

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Classification-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Wrangling-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)

A leak-free supervised machine learning pipeline predicting loan approvals on **1,000 applicant records** (`950` labeled applications across 20 financial, credit, and demographic features). Includes the exploratory workflow in [`notebooks/Finance-1.ipynb`](notebooks/Finance-1.ipynb) alongside a modular `ColumnTransformer` + `Pipeline` codebase comparing baseline vs. engineered nonlinear features across **Logistic Regression**, **KNN**, **Gaussian Naive Bayes**, and **Random Forest**.

</div>

---

## Business Problem

Manual loan underwriting is slow and inconsistent when combining credit history, debt-to-income (DTI) ratio, collateral, savings, and employment attributes. Automated credit approval models help lenders prioritize low-risk approvals while maintaining high precision to minimize default exposure.

---

## Pipeline Architecture

```
Raw CSV (1,000 rows × 20 cols; 950 labeled applications, 31.37% approved)
   │
   ▼
Leak-Free Preprocessing (src/loan_approval/preprocessing.py)
   ├── Drop unlabeled target rows & Applicant_ID
   ├── Stratified 80/20 Train/Test Split (random_state=42)
   ├── Train-only SimpleImputer (mean for numeric, most_frequent for categorical)
   ├── OrdinalEncoder (Education_Level) + OneHotEncoder (nominal attributes) + StandardScaler
   └── Feature Engineering Ablation: DTI_Ratio_sq, Credit_Score_sq, log1p(Applicant_Income)
   │
   ▼
Model Benchmarking & Evaluation (src/loan_approval/modeling.py)
   └── LogisticRegression vs. KNN (k=5) vs. GaussianNB vs. RandomForest (200 trees)
```

---

## Model Benchmark Results

| Feature Set | Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------------|-------|----------|-----------|--------|----------|---------|
| **baseline** | **RandomForest** | **0.9368** | **0.9000** | **0.9000** | **0.9000** | **0.9820** |
| **engineered** | **RandomForest** | 0.9368 | 0.9000 | 0.9000 | 0.9000 | 0.9819 |
| **engineered** | **LogisticRegression** | 0.8947 | 0.8704 | 0.7833 | 0.8246 | 0.9396 |
| **baseline** | **LogisticRegression** | 0.8895 | 0.8545 | 0.7833 | 0.8174 | 0.9214 |
| **engineered** | **GaussianNB** | 0.8737 | 0.8600 | 0.7167 | 0.7818 | 0.9513 |
| **baseline** | **GaussianNB** | 0.8737 | 0.8600 | 0.7167 | 0.7818 | 0.9419 |
| **engineered** | **KNN (k=5)** | 0.8211 | 0.7241 | 0.7000 | 0.7119 | 0.8810 |
| **baseline** | **KNN (k=5)** | 0.7947 | 0.6721 | 0.6833 | 0.6777 | 0.8476 |

### Key Takeaways

- **Feature Engineering Lift:** Replacing raw `Credit_Score`, `DTI_Ratio`, and `Applicant_Income` with `Credit_Score_sq`, `DTI_Ratio_sq`, and `log1p(Applicant_Income)` improved linear and distance-based models (`LogisticRegression` ROC-AUC `0.9214 -> 0.9396`; `KNN` F1 `0.6777 -> 0.7119`; `GaussianNB` ROC-AUC `0.9419 -> 0.9513`).
- **Best Overall Classifier:** `RandomForest` achieved **93.68% test accuracy**, **0.9000 F1**, and **0.9820 ROC-AUC** out of the box by capturing nonlinear credit score and DTI decision thresholds automatically.

![Credit Score and DTI Drivers](outputs/figures/credit_score_and_dti_drivers.png)

![Model Comparison](outputs/figures/model_comparison.png)

![Confusion Matrix and ROC Curves](outputs/figures/best_model_confusion_and_roc.png)

---

## Project Structure

```
loan-approval-prediction/
├── data/
│   └── loan_approval_data.csv
├── notebooks/
│   └── Finance-1.ipynb
├── src/
│   └── loan_approval/
│       ├── __init__.py
│       ├── config.py
│       ├── preprocessing.py
│       ├── modeling.py
│       └── pipeline.py
├── scripts/
│   └── run_pipeline.py
├── tests/
│   └── test_pipeline.py
├── outputs/
│   ├── figures/
│   ├── metrics.json
│   └── model_benchmark.csv
├── .gitignore
└── requirements.txt
```

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_pipeline.py
python -m unittest discover -s tests -v
```
