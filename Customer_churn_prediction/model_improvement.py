import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# 1. Load dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset loaded successfully!")

# 2. Clean dataset
df.columns = df.columns.str.strip()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df.dropna(subset=["TotalCharges"], inplace=True)

# 3. Separate features and target
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# 4. Identify column types
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

# 5. Create preprocessing pipeline
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 6. Split: 60% training, 20% validation, 20% testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDataset Split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# 7. Create Logistic Regression model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# 8. Train model
print("\nTraining model...")
model.fit(X_train, y_train)

print("Model training completed!")

# 9. Get validation probabilities
val_probabilities = model.predict_proba(X_val)[:, 1]

# 10. Evaluate default threshold
default_predictions = (val_probabilities >= 0.50).astype(int)

default_f1 = f1_score(y_val, default_predictions)

print("\nDEFAULT THRESHOLD RESULTS")
print("Threshold: 0.50")
print("Precision:", precision_score(y_val, default_predictions))
print("Recall:", recall_score(y_val, default_predictions))
print("F1-score:", default_f1)

# 11. Find best threshold using validation data
best_threshold = 0.50
best_f1 = -1

threshold_results = []

for threshold in np.arange(0.20, 0.81, 0.01):

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

results_df = pd.DataFrame(threshold_results)

print("\nBEST VALIDATION THRESHOLD:", best_threshold)
print("BEST VALIDATION F1-SCORE:", best_f1)

print("\nTOP 10 THRESHOLD RESULTS:")
print(
    results_df.sort_values(
        by="F1-score",
        ascending=False
    ).head(10).to_string(index=False)
)

# 12. Final evaluation on untouched test data
test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFINAL TEST RESULTS")
print("Selected threshold:", best_threshold)

print(
    "Accuracy:",
    accuracy_score(y_test, test_predictions)
)

print(
    "Precision:",
    precision_score(y_test, test_predictions)
)

print(
    "Recall:",
    recall_score(y_test, test_predictions)
)

print(
    "F1-score:",
    f1_score(y_test, test_predictions)
)

print(
    "ROC-AUC:",
    roc_auc_score(y_test, test_probabilities)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )
)

# 13. Save tuned model and threshold together
joblib.dump(
    {
        "model": model,
        "threshold": float(best_threshold)
    },
    "churn_model_tuned.joblib"
)

# 14. Save threshold comparison
results_df.to_csv(
    "threshold_comparison.csv",
    index=False
)

print("\nModel improvement analysis completed!")
print("Saved: churn_model_tuned.joblib")
print("Saved: threshold_comparison.csv")
