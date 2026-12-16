
# ============================================================
# DAIRO SCIENTIFIC PYTHON
# RANDOM FOREST - CUSTOMER CHURN PREDICTION
#
# Algorithm       : Random Forest Classifier
# Framework       : Scikit-learn
# Model Format    : Joblib
# Model Filename  : model.joblib
# Artifact Upload : DAIRO SDK
# ============================================================

import os
import sys
import json
import subprocess
import importlib.util
from datetime import datetime

# ============================================================
# 1. CHECK AND INSTALL REQUIRED PACKAGES
# ============================================================

required_packages = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "joblib": "joblib"
}

for module, package in required_packages.items():

    if importlib.util.find_spec(module) is None:

        print("Installing missing package:", package)

        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            package
        ])

import numpy as np
import pandas as pd
import sklearn
import joblib
import dairo

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 65)
print("DAIRO SCIENTIFIC PYTHON - CUSTOMER CHURN PREDICTION")
print("=" * 65)

print("Python:", sys.version)
print("Scikit-learn:", sklearn.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Joblib:", joblib.__version__)
print("DAIRO SDK: Available")

# ============================================================
# 2. GENERATE CUSTOMER DATASET
# ============================================================

np.random.seed(42)

number_of_customers = 1000

tenure = np.random.randint(
    1, 72, number_of_customers
)

monthly_charges = np.random.randint(
    20, 150, number_of_customers
)

support_calls = np.random.randint(
    0, 10, number_of_customers
)

usage_hours = np.random.randint(
    1, 200, number_of_customers
)

churn_probability = (
    0.15
    + (support_calls * 0.055)
    - (tenure * 0.004)
    + (monthly_charges * 0.001)
)

churn_probability = np.clip(
    churn_probability,
    0.05,
    0.90
)

churn = (
    np.random.random(number_of_customers)
    < churn_probability
).astype(int)

df = pd.DataFrame({
    "tenure": tenure,
    "monthly_charges": monthly_charges,
    "support_calls": support_calls,
    "usage_hours": usage_hours,
    "churn": churn
})

print("\nDataset created successfully")
print(df.head())
print("\nDataset shape:", df.shape)

print("\nChurn distribution:")
print(df["churn"].value_counts())

# ============================================================
# 3. PREPARE TRAINING DATA
# ============================================================

X = df[
    [
        "tenure",
        "monthly_charges",
        "support_calls",
        "usage_hours"
    ]
]

y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ============================================================
# 4. TRAIN RANDOM FOREST MODEL
# ============================================================

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("\nRandom Forest training completed successfully")

# ============================================================
# 5. EVALUATE MODEL
# ============================================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nModel Accuracy:",
      round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)

# ============================================================
# 6. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

# ============================================================
# 7. CREATE LOCAL OUTPUT DIRECTORY
# ============================================================

output_dir = "/tmp/dairo-random-forest-output"

os.makedirs(
    output_dir,
    exist_ok=True
)

print("\nLocal output directory:", output_dir)

# ============================================================
# 8. SAVE TRAINED MODEL
# ============================================================

model_path = os.path.join(
    output_dir,
    "model.joblib"
)

joblib.dump(
    model,
    model_path
)

if not os.path.isfile(model_path):
    raise FileNotFoundError(
        "model.joblib was not created"
    )

model_size = os.path.getsize(model_path)

if model_size == 0:
    raise RuntimeError(
        "model.joblib is empty"
    )

print("\nModel saved successfully:", model_path)
print("Model size:", model_size, "bytes")

# ============================================================
# 9. SAVE DATASET AND PREDICTIONS
# ============================================================

dataset_path = os.path.join(
    output_dir,
    "customer_churn_dataset.csv"
)

df.to_csv(
    dataset_path,
    index=False
)

prediction_results = X_test.copy()

prediction_results["actual_churn"] = y_test.values

prediction_results["predicted_churn"] = predictions

prediction_path = os.path.join(
    output_dir,
    "customer_churn_predictions.csv"
)

prediction_results.to_csv(
    prediction_path,
    index=False
)

importance_path = os.path.join(
    output_dir,
    "feature_importance.csv"
)

importance.to_csv(
    importance_path,
    index=False
)

# ============================================================
# 10. SAVE MODEL METADATA
# ============================================================

metadata = {
    "model_name": "Random Forest Customer Churn",
    "algorithm": "RandomForestClassifier",
    "framework": "scikit-learn",
    "format": "sklearn",
    "model_format": "joblib",
    "model_file": "model.joblib",
    "scikit_learn_version": sklearn.__version__,
    "accuracy": float(accuracy),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "features": list(X.columns),
    "created_at": datetime.now().isoformat()
}

metadata_path = os.path.join(
    output_dir,
    "model_metadata.json"
)

with open(metadata_path, "w") as f:

    json.dump(
        metadata,
        f,
        indent=4
    )

print("\nLocal output files:")

for filename in os.listdir(output_dir):

    print(
        filename,
        os.path.getsize(
            os.path.join(output_dir, filename)
        ),
        "bytes"
    )

# ============================================================
# 11. RELOAD AND VALIDATE MODEL
# ============================================================

loaded_model = joblib.load(model_path)

reloaded_predictions = loaded_model.predict(X_test)

if np.array_equal(
    predictions,
    reloaded_predictions
):

    print("\nModel reload validation: PASSED")

else:

    raise RuntimeError(
        "Model reload validation failed"
    )

# ============================================================
# 12. TEST NEW CUSTOMER PREDICTIONS
# ============================================================

new_customers = pd.DataFrame({
    "tenure": [3, 48, 12],
    "monthly_charges": [120, 65, 100],
    "support_calls": [8, 1, 5],
    "usage_hours": [30, 150, 70]
})

new_predictions = loaded_model.predict(
    new_customers
)

new_customers["predicted_churn"] = new_predictions

new_customers["prediction_label"] = (
    new_customers["predicted_churn"].map({
        0: "Not Likely to Churn",
        1: "Likely to Churn"
    })
)

new_predictions_path = os.path.join(
    output_dir,
    "new_customer_predictions.csv"
)

new_customers.to_csv(
    new_predictions_path,
    index=False
)

print("\nNew Customer Predictions:")
print(new_customers)

# ============================================================
# 13. WRITE MODEL TO DAIRO ARTIFACT STORAGE
# ============================================================

print("\nWriting model to DAIRO artifact storage...")

with open(model_path, "rb") as f:

    model_bytes = f.read()

if not model_bytes:
    raise RuntimeError(
        "Model file contains no data"
    )

# Write the model at the root of DAIRO model storage.
# The SDK is expected to route this to the active run.

dairo.write(
    "model.joblib",
    model_bytes
)

print("DAIRO SDK model write completed")

# Write supporting metadata

with open(metadata_path, "rb") as f:

    metadata_bytes = f.read()

dairo.write(
    "model_metadata.json",
    metadata_bytes
)

print("DAIRO metadata write completed")

# ============================================================
# 14. VERIFY DAIRO ARTIFACT OUTPUT
# ============================================================

print("\nChecking DAIRO artifact storage...")

dairo_files = dairo.ls("")

print("DAIRO output listing:")
print(dairo_files)

print("\nCheck whether model.joblib is present.")

# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("RANDOM FOREST TRAINING COMPLETED")
print("=" * 65)

print("Algorithm: Random Forest Classifier")
print("Framework: Scikit-learn")
print("Model Format: Joblib")
print("Model Filename: model.joblib")

print(
    "Accuracy:",
    round(accuracy * 100, 2),
    "%"
)

print("Local Model:", model_path)

print("Local Model Size:", model_size, "bytes")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("Model Reload Validation: PASSED")

print("DAIRO SDK Write: Completed")

print("\nVerify S3 artifact upload and packaging separately.")

print("=" * 65)
