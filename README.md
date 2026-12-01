# Task 4 – Model Evaluation and Hyperparameter Tuning

## Project Overview
This project evaluates machine learning classification and regression models using a loan application dataset. It focuses on model evaluation, threshold tuning, ROC-AUC comparison, and hyperparameter optimization.

## Dataset
- File: `loan_preprocessing_practice.csv`
- Records: 800
- Features: Applicant income, loan amount, credit score, employment type, education, property area, and other applicant details.
- Classification target: `loan_approved`
- Regression target: `loan_amount`

## Tasks Completed

### 1. Classification Model Evaluation
Evaluated the following models:
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Metrics:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### 2. ROC Curve Analysis
Compared model performance using ROC curves and ROC-AUC scores.

Output: `task4_roc_curves.png`

### 3. Threshold Tuning
Selected a Logistic Regression decision threshold of 0.39.

- Recall: 76.60%
- Precision: 64.29%

This achieved the required minimum recall of 75% on validation data.

### 4. Hyperparameter Tuning
**Random Forest – GridSearchCV**
- Best parameters: max_depth=5, min_samples_split=5, n_estimators=100
- Best CV ROC-AUC: 0.7069

**XGBoost – RandomizedSearchCV**
- Best parameters: learning_rate=0.01252, max_depth=2, n_estimators=113
- Best CV ROC-AUC: 0.7156
- Iterations: 15

### 5. Regression Evaluation
Compared Linear Regression against a Mean Baseline.

| Metric | Linear Regression | Mean Baseline |
|---|---:|---:|
| MAE | 39378.04 | 68605.68 |
| RMSE | 53474.80 | 97131.28 |
| R² | 0.6959 | -0.0033 |

### 6. Final Classification Evaluation
Selected Logistic Regression based on its mean cross-validation ROC-AUC of 0.7234.

Final test accuracy: 64%.

The model's class 1 recall was 36%, indicating scope for improving detection of the positive class.

## Technologies Used
- Python 3.13
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost

## How to Run

Install the required libraries:

```bash
py -3.13 -m pip install pandas numpy matplotlib scikit-learn xgboost scipy
```

Run the project:

```bash
py -3.13 task4_evaluation.py
```

## Project Files
- `loan_preprocessing_practice.csv` – Dataset
- `task4_evaluation.py` – Complete Python implementation
- `task4_roc_curves.png` – ROC curve visualization
- `classification_results.csv` – Classification comparison results
- `tuning_results.csv` – Hyperparameter tuning comparison

## Conclusion
This project demonstrates classification evaluation, threshold optimization, cross-validation, hyperparameter tuning, and regression model comparison. Logistic Regression achieved the highest mean cross-validation ROC-AUC among the compared classification models.

