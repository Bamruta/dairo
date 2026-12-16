
# ============================================================
# DAIRO SCIENTIFIC PYTHON
# RANDOM FOREST - CUSTOMER CHURN PREDICTION
# Training, Evaluation, Saving, Loading and S3 Upload
# DAIRO MODEL FORMAT: SKLEARN / model.joblib
# ============================================================

import os
import sys
import json
import subprocess
import importlib.util
from datetime import datetime

# ------------------------------------------------------------
# 1. CHECK REQUIRED PACKAGES
# ------------------------------------------------------------

required_packages = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "joblib": "joblib",
    "boto3": "boto3"
}

for module, package in required_packages.items():
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", package
        ])

import numpy as np
import pandas as pd
import sklearn
import joblib
import boto3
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
print("Boto3:", boto3.__version__)
print("DAIRO SDK: Available")

# ------------------------------------------------------------
# 2. CONFIGURE STORAGE
# ------------------------------------------------------------

DAIRO_STORAGE_URI = (
    "s3://velero-backup-aws-dha/"
    "dairo-qa/896273f9-6e5d-4d58-9258-1f9613d04c18/"
    "runs/sci-py-test/model/"
)

os.environ["DAIRO_STORAGE_URI"] = DAIRO_STORAGE_URI

bucket = "velero-backup-aws-dha"

s3_prefix = (
    "dairo-qa/896273f9-6e5d-4d58-9258-1f9613d04c18/"
    "scientific-python-random-forest/"
)

s3 = boto3.client("s3")

# ------------------------------------------------------------
# 3. GENERATE CUSTOMER DATASET
# ------------------------------------------------------------

np.random.seed(42)

number_of_customers = 1000

tenure = np.random.randint(1, 72, number_of_customers)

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
    churn_probability, 0.05, 0.90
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

# ------------------------------------------------------------
# 4. PREPARE TRAINING DATA
# ------------------------------------------------------------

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

# ------------------------------------------------------------
# 5. TRAIN RANDOM FOREST MODEL
# ------------------------------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("\nRandom Forest training completed")

# ------------------------------------------------------------
# 6. EVALUATE MODEL
# ------------------------------------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# ------------------------------------------------------------
# 7. FEATURE IMPORTANCE
# ------------------------------------------------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

# ------------------------------------------------------------
# 8. SAVE MODEL AND OUTPUT FILES
# ------------------------------------------------------------

output_dir = "/tmp/dairo-random-forest-output"

os.makedirs(output_dir, exist_ok=True)

# IMPORTANT: DAIRO expects model.joblib at the
# TOP LEVEL of the registered model source.

model_path = os.path.join(
    output_dir,
    "model.joblib"
)

dataset_path = os.path.join(
    output_dir,
    "customer_churn_dataset.csv"
)

prediction_path = os.path.join(
    output_dir,
    "customer_churn_predictions.csv"
)

importance_path = os.path.join(
    output_dir,
    "feature_importance.csv"
)

metadata_path = os.path.join(
    output_dir,
    "model_metadata.json"
)

df.to_csv(dataset_path, index=False)

prediction_results = X_test.copy()
prediction_results["actual_churn"] = y_test.values
prediction_results["predicted_churn"] = predictions

prediction_results.to_csv(
    prediction_path,
    index=False
)

importance.to_csv(
    importance_path,
    index=False
)

# Save model using required filename

joblib.dump(model, model_path)

if not os.path.isfile(model_path):
    raise FileNotFoundError("model.joblib was not created")

if os.path.getsize(model_path) == 0:
    raise RuntimeError("model.joblib is empty")

print("\nModel saved successfully:", model_path)
print("Model size:", os.path.getsize(model_path), "bytes")

# Save metadata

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
    "created_at": datetime.now().isoformat()
}

with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=4)

print("\nAll output files saved locally")

# ------------------------------------------------------------
# 9. RELOAD AND VALIDATE MODEL
# ------------------------------------------------------------

loaded_model = joblib.load(model_path)

reloaded_predictions = loaded_model.predict(X_test)

if np.array_equal(predictions, reloaded_predictions):
    print("Model reload validation: PASSED")
else:
    raise RuntimeError("Model reload validation failed")

# ------------------------------------------------------------
# 10. TEST NEW CUSTOMER PREDICTIONS
# ------------------------------------------------------------

new_customers = pd.DataFrame({
    "tenure": [3, 48, 12],
    "monthly_charges": [120, 65, 100],
    "support_calls": [8, 1, 5],
    "usage_hours": [30, 150, 70]
})

new_predictions = loaded_model.predict(new_customers)

new_customers["predicted_churn"] = new_predictions

new_customers["prediction_label"] = (
    new_customers["predicted_churn"]
    .map({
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

# ------------------------------------------------------------
# 11. UPLOAD OUTPUT FILES TO S3
# ------------------------------------------------------------

print("\nUploading output files to S3...")

for filename in os.listdir(output_dir):

    local_path = os.path.join(output_dir, filename)

    if os.path.isfile(local_path):

        s3_key = s3_prefix + filename

        s3.upload_file(
            local_path,
            bucket,
            s3_key
        )

        s3.head_object(
            Bucket=bucket,
            Key=s3_key
        )

        print("Uploaded and verified:", s3_key)

print("\nS3 upload completed")

# ------------------------------------------------------------
# 12. SAVE MODEL USING DAIRO SDK
# ------------------------------------------------------------

# Write model at the TOP LEVEL of DAIRO model storage.
# Do not use models/ subdirectory.

with open(model_path, "rb") as f:
    model_bytes = f.read()

dairo.write(
    "model.joblib",
    model_bytes
)

print("\nDAIRO SDK model write completed")

# ------------------------------------------------------------
# 13. VERIFY DAIRO MODEL OUTPUT
# ------------------------------------------------------------

print("\nDAIRO model listing:")

dairo_files = dairo.ls("")

print(dairo_files)

print("\nVerify that model.joblib appears at the top level.")

# ------------------------------------------------------------
# 14. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("RANDOM FOREST TRAINING COMPLETED")
print("=" * 65)

print("Algorithm: Random Forest Classifier")
print("Framework: Scikit-learn")
print("Model Format: Joblib")
print("Model Filename: model.joblib")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Local Model:", model_path)

print(
    "S3 Location:",
    "s3://" + bucket + "/" + s3_prefix
)

print("DAIRO SDK write: Completed")

print("\nValidate model registration and packaging separately.")
