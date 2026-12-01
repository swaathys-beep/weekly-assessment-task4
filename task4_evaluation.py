
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score
)
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)

from sklearn.dummy import DummyRegressor

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBClassifier

from scipy.stats import randint, uniform

# Load dataset
df = pd.read_csv("loan_preprocessing_practice.csv")

print("Dataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

# Separate features and target
X = df.drop(columns=["loan_approved", "application_date"])
y = df["loan_approved"]

# Identify numerical and categorical columns
numeric_features = [
    "income",
    "coapplicant_income",
    "loan_amount",
    "credit_score"
]

categorical_features = [
    "employment_type",
    "education",
    "property_area",
    "married",
    "dependents"
]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True).round(3))

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True).round(3))

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

print("\nPreprocessing pipeline created successfully!")

# Create a validation split from training data
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Define four classification models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

# Create pipelines
pipelines = {}

for name, model in models.items():
    pipelines[name] = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

print("\nFour classification pipelines created successfully!")
print("Model training shape:", X_fit.shape)
print("Validation shape:", X_val.shape)

# Store evaluation results
classification_results = []

# Train and evaluate each model
for name, pipeline in pipelines.items():

    pipeline.fit(X_fit, y_fit)

    predictions = pipeline.predict(X_val)

    print("\n================================")
    print(name)
    print("================================")

    print("Accuracy:", round(
        accuracy_score(y_val, predictions), 4
    ))

    print("Precision:", round(
        precision_score(y_val, predictions, zero_division=0), 4
    ))

    print("Recall:", round(
        recall_score(y_val, predictions, zero_division=0), 4
    ))

    print("F1 Score:", round(
        f1_score(y_val, predictions, zero_division=0), 4
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions))

    # Save metrics
    classification_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        )
    })

# Display comparison table
results_df = pd.DataFrame(classification_results)

print("\n===== CLASSIFICATION COMPARISON =====")
print(results_df.round(4).to_string(index=False))
results_df.to_csv("classification_results.csv", index=False)

# Plot ROC curves
plt.figure(figsize=(9, 6))

roc_auc_results = {}

for name, pipeline in pipelines.items():

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_val, probabilities)

    auc_value = roc_auc_score(y_val, probabilities)

    roc_auc_results[name] = auc_value

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_value:.3f})"
    )

# Random classifier reference line
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curves - Classification Models")
plt.legend()
plt.grid(True)

plt.savefig("task4_roc_curves.png", dpi=300, bbox_inches="tight")
plt.show()

print("\n===== ROC-AUC COMPARISON =====")

for name, auc_value in roc_auc_results.items():
    print(name, ":", round(auc_value, 4))

# Threshold tuning using Logistic Regression

best_pipeline = pipelines["Logistic Regression"]

# Get predicted probabilities
y_prob = best_pipeline.predict_proba(X_val)[:, 1]

# Try different thresholds
thresholds = np.arange(0.10, 0.91, 0.01)

threshold_results = []

for threshold in thresholds:

    y_pred_threshold = (y_prob >= threshold).astype(int)

    recall = recall_score(
        y_val, y_pred_threshold, zero_division=0
    )

    precision = precision_score(
        y_val, y_pred_threshold, zero_division=0
    )

    if recall >= 0.75:
        threshold_results.append({
            "Threshold": threshold,
            "Recall": recall,
            "Precision": precision
        })

# Select the qualifying threshold with highest precision
if threshold_results:

    threshold_df = pd.DataFrame(threshold_results)

    best_threshold_row = threshold_df.sort_values(
        by=["Precision", "Threshold"],
        ascending=[False, False]
    ).iloc[0]

    best_threshold = best_threshold_row["Threshold"]

    print("\n===== THRESHOLD TUNING =====")
    print("Selected threshold:", round(best_threshold, 2))
    print("Recall:", round(best_threshold_row["Recall"], 4))
    print("Precision:", round(best_threshold_row["Precision"], 4))

else:
    print("No threshold achieved 75% recall.")

# GridSearchCV for Random Forest

rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ))
])

rf_param_grid = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [5, 10, 15],
    "classifier__min_samples_split": [2, 5, 10]
}

rf_grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1
)

print("\n===== RANDOM FOREST GRID SEARCH =====")

rf_grid_search.fit(X_train, y_train)

print("Best parameters:")
print(rf_grid_search.best_params_)

print("Best CV ROC-AUC:")
print(round(rf_grid_search.best_score_, 4))
# RandomizedSearchCV for XGBoost

xgb_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    ))
])

# Define hyperparameter search ranges
xgb_param_distributions = {
    "classifier__n_estimators": randint(100, 401),
    "classifier__max_depth": randint(2, 7),
    "classifier__learning_rate": uniform(0.01, 0.19)
}

xgb_random_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=xgb_param_distributions,
    n_iter=15,
    cv=5,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\n===== XGBOOST RANDOMIZED SEARCH =====")

xgb_random_search.fit(X_train, y_train)

print("Best parameters:")
print(xgb_random_search.best_params_)

print("Best CV ROC-AUC:")
print(round(xgb_random_search.best_score_, 4))
# Compare Logistic Regression using 5-fold cross-validation

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

logistic_cv_scores = cross_val_score(
    logistic_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

print("\n===== LOGISTIC REGRESSION CROSS-VALIDATION =====")
print("Fold ROC-AUC scores:", logistic_cv_scores.round(4))
print("Mean CV ROC-AUC:", round(logistic_cv_scores.mean(), 4))
# ==========================================
# REGRESSION MODEL vs MEAN BASELINE
# ==========================================

from sklearn.dummy import DummyRegressor

# Remove rows where loan_amount is missing
reg_df = df.dropna(subset=["loan_amount"]).copy()

# Separate regression features and target
reg_X = reg_df.drop(
    columns=["loan_amount", "application_date", "loan_approved"]
)

reg_y = reg_df["loan_amount"]

# Regression feature columns
reg_numeric_features = [
    "income",
    "coapplicant_income",
    "credit_score"
]

reg_categorical_features = [
    "employment_type",
    "education",
    "property_area",
    "married",
    "dependents"
]

# Split regression data
reg_X_train, reg_X_test, reg_y_train, reg_y_test = train_test_split(
    reg_X,
    reg_y,
    test_size=0.20,
    random_state=42
)

# Regression preprocessing
reg_numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

reg_categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

reg_preprocessor = ColumnTransformer(transformers=[
    ("num", reg_numeric_transformer, reg_numeric_features),
    ("cat", reg_categorical_transformer, reg_categorical_features)
])

# Linear Regression pipeline
regression_model = Pipeline(steps=[
    ("preprocessor", reg_preprocessor),
    ("regressor", LinearRegression())
])

# Mean baseline pipeline
mean_baseline = Pipeline(steps=[
    ("preprocessor", reg_preprocessor),
    ("regressor", DummyRegressor(strategy="mean"))
])

# Train both models
regression_model.fit(reg_X_train, reg_y_train)
mean_baseline.fit(reg_X_train, reg_y_train)

# Predictions
reg_predictions = regression_model.predict(reg_X_test)
baseline_predictions = mean_baseline.predict(reg_X_test)

# Calculate metrics
print("\n===== REGRESSION MODEL vs MEAN BASELINE =====")

for name, predictions in [
    ("Linear Regression", reg_predictions),
    ("Mean Baseline", baseline_predictions)
]:

    mae = mean_absolute_error(reg_y_test, predictions)
    rmse = np.sqrt(mean_squared_error(reg_y_test, predictions))
    r2 = r2_score(reg_y_test, predictions)

    print("\n", name)
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))
    # ==========================================
# FINAL CLASSIFICATION MODEL EVALUATION
# ==========================================

# Select Logistic Regression as the best model
best_model = logistic_pipeline

# Train on the complete training dataset
best_model.fit(X_train, y_train)

# Evaluate once on the test dataset
final_predictions = best_model.predict(X_test)
final_probabilities = best_model.predict_proba(X_test)[:, 1]

print("\n===== FINAL MODEL TEST EVALUATION =====")
print("Best Model: Logistic Regression")

print("Accuracy:",
      round(accuracy_score(y_test, final_predictions), 4))

print("Precision:",
      round(precision_score(y_test, final_predictions), 4))

print("Recall:",
      round(recall_score(y_test, final_predictions), 4))

print("F1 Score:",
      round(f1_score(y_test, final_predictions), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, final_probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, final_predictions))

print("\nClassification Report:")
print(classification_report(y_test, final_predictions))
# Save hyperparameter tuning comparison
tuning_results = pd.DataFrame([
    {
        "Model": "Random Forest",
        "Best CV ROC-AUC": rf_grid_search.best_score_
    },
    {
        "Model": "XGBoost",
        "Best CV ROC-AUC": xgb_random_search.best_score_
    },
    {
        "Model": "Logistic Regression",
        "Best CV ROC-AUC": logistic_cv_scores.mean()
    }
])

tuning_results.to_csv("tuning_results.csv", index=False)

print("\nTuning results saved successfully!")