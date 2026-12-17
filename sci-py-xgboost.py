
# ============================================================
# DAIRO SCIENTIFIC PYTHON
# XGBOOST - CUSTOMER CHURN PREDICTION
#
# Job Name       : sci-py-xgboost-v2
# Algorithm      : XGBoost Classifier
# Framework      : XGBoost
# Model Format   : Native XGBoost JSON
# Model Filename : model.json
# Artifact Path  : model/model.json
# Storage        : DAIRO SDK + S3
# GPU            : Not Required
# ============================================================

import os
import sys
import json
import importlib.util
from datetime import datetime
from urllib.parse import urlparse

# ============================================================
# 1. CHECK REQUIRED PACKAGES
# ============================================================

required_packages = [
    "numpy",
    "pandas",
    "sklearn",
    "xgboost",
    "dairo",
    "boto3"
]

missing_packages = []

for package in required_packages:
    if importlib.util.find_spec(package) is None:
        missing_packages.append(package)

if missing_packages:
    raise ImportError(
        "Missing required packages: "
        + ", ".join(missing_packages)
        + ". Install them through the DAIRO runtime configuration."
    )

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
import dairo
import boto3

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 70)
print("DAIRO SCIENTIFIC PYTHON - XGBOOST CUSTOMER CHURN")
print("=" * 70)

# ============================================================
# 2. ENVIRONMENT INFORMATION
# ============================================================

print("\nPython:", sys.version)
print("XGBoost:", xgb.__version__)
print("Scikit-learn:", sklearn.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Boto3:", boto3.__version__)
print("DAIRO SDK: Available")

# ============================================================
# 3. DAIRO STORAGE CONFIGURATION
# ============================================================

STORAGE_URI = os.environ.get("DAIRO_STORAGE_URI")

if not STORAGE_URI:
    raise EnvironmentError(
        "DAIRO_STORAGE_URI is not configured"
    )

parsed_uri = urlparse(STORAGE_URI)

if parsed_uri.scheme != "s3" or not parsed_uri.netloc:
    raise ValueError(
        "Invalid DAIRO_STORAGE_URI: " + STORAGE_URI
    )

S3_BUCKET = parsed_uri.netloc

BASE_PREFIX = parsed_uri.path.strip("/")

# Separate backup folder for this new job
S3_PREFIX = (
    BASE_PREFIX + "/" if BASE_PREFIX else ""
) + "sci-py-xgboost-v2/"

S3_DESTINATION = (
    "s3://" + S3_BUCKET + "/" + S3_PREFIX
)

print("\nDAIRO base storage:", STORAGE_URI)
print("Custom S3 backup:", S3_DESTINATION)

# Use credentials configured in the DAIRO pod
session = boto3.Session()
s3_client = session.client("s3")

print("AWS Region:", session.region_name)

# ============================================================
# 4. GENERATE CUSTOMER CHURN DATASET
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

print("\nDataset generated successfully")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nChurn distribution:")
print(df["churn"].value_counts())

# ============================================================
# 5. PREPARE TRAINING DATA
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
# 6. TRAIN XGBOOST MODEL
# ============================================================

model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=2
)

print("\nStarting XGBoost training...")

model.fit(
    X_train,
    y_train
)

print("\nXGBoost training completed successfully")

# ============================================================
# 7. EVALUATE MODEL
# ============================================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(
    "\nModel Accuracy:",
    round(accuracy * 100, 2),
    "%"
)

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
# 8. FEATURE IMPORTANCE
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
# 9. CREATE LOCAL OUTPUT DIRECTORIES
# ============================================================

output_dir = "/tmp/dairo-xgboost-output"

os.makedirs(
    output_dir,
    exist_ok=True
)

print("\nLocal output directory:", output_dir)

# ============================================================
# 10. SAVE NATIVE XGBOOST JSON MODEL
# ============================================================

model_path = os.path.join(
    output_dir,
    "model.json"
)

model.save_model(model_path)

if not os.path.isfile(model_path):
    raise FileNotFoundError(
        "model.json was not created"
    )

model_size = os.path.getsize(model_path)

if model_size == 0:
    raise RuntimeError(
        "model.json is empty"
    )

print("\nModel saved successfully:", model_path)
print("Model size:", model_size, "bytes")

# ============================================================
# 11. SAVE DATASET AND PREDICTIONS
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
# 12. SAVE MODEL METADATA
# ============================================================

metadata = {
    "model_name": "XGBoost Customer Churn",
    "algorithm": "XGBClassifier",
    "framework": "xgboost",
    "format": "xgboost",
    "model_format": "json",
    "model_file": "model.json",
    "xgboost_version": xgb.__version__,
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

print("\nModel metadata saved successfully")

# ============================================================
# 13. RELOAD AND VALIDATE MODEL
# ============================================================

loaded_model = XGBClassifier()

loaded_model.load_model(model_path)

reloaded_predictions = loaded_model.predict(X_test)

if np.array_equal(
    predictions,
    reloaded_predictions
):
    print("\nModel reload validation: PASSED")
else:
    raise RuntimeError(
        "XGBoost model reload validation failed"
    )

# ============================================================
# 14. TEST NEW CUSTOMER PREDICTIONS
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
# 15. WRITE MODEL USING DAIRO SDK
# ============================================================

print("\nWriting model to DAIRO artifact storage...")

with open(model_path, "rb") as f:
    model_bytes = f.read()

if not model_bytes:
    raise RuntimeError(
        "Model file contains no data"
    )

# IMPORTANT:
# Write the model under the model/ artifact directory.
# This is intended to address the previous missing model/
# packaging output.

dairo.write(
    "model/model.json",
    model_bytes
)

print("DAIRO model write completed")

# Save metadata separately from the model directory

with open(metadata_path, "rb") as f:
    metadata_bytes = f.read()

dairo.write(
    "model_metadata.json",
    metadata_bytes
)

print("DAIRO metadata write completed")

# ============================================================
# 16. VERIFY DAIRO ARTIFACT OUTPUT
# ============================================================

print("\nChecking DAIRO artifact storage...")

dairo_files = dairo.ls("model")

print("DAIRO model directory listing:")
print(dairo_files)

# ============================================================
# 17. UPLOAD FILES TO CUSTOM S3 BACKUP LOCATION
# ============================================================

print("\nUploading files to S3 backup...")

files_to_upload = [
    "model.json",
    "model_metadata.json",
    "customer_churn_dataset.csv",
    "customer_churn_predictions.csv",
    "feature_importance.csv",
    "new_customer_predictions.csv"
]

uploaded_objects = []

for filename in files_to_upload:

    local_path = os.path.join(
        output_dir,
        filename
    )

    if not os.path.isfile(local_path):
        raise FileNotFoundError(
            "Missing output file: " + local_path
        )

    s3_key = S3_PREFIX + filename

    print("\nUploading:", filename)

    s3_client.upload_file(
        local_path,
        S3_BUCKET,
        s3_key
    )

    uploaded_objects.append(s3_key)

    print(
        "Uploaded:",
        "s3://" + S3_BUCKET + "/" + s3_key
    )

print("\nAll custom S3 backup files uploaded")

# ============================================================
# 18. VERIFY S3 UPLOAD
# ============================================================

print("\nVerifying S3 objects...")

for s3_key in uploaded_objects:

    response = s3_client.head_object(
        Bucket=S3_BUCKET,
        Key=s3_key
    )

    print(
        "VERIFIED:",
        "s3://" + S3_BUCKET + "/" + s3_key,
        "| Size:",
        response["ContentLength"],
        "bytes"
    )

# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("XGBOOST TRAINING AND VALIDATION COMPLETED")

print("=" * 70)

print("Job: sci-py-xgboost-v2")
print("Algorithm: XGBoost Classifier")
print("Framework: XGBoost")
print("Model Format: Native JSON")
print("Model Filename: model.json")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Model Size:", model_size, "bytes")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Model Reload Validation: PASSED")
print("DAIRO SDK Write: Completed")
print("S3 Backup Upload: Completed")

print("\nDAIRO Artifact Path:")
print("model/model.json")

print("\nCustom S3 Backup Destination:")
print(S3_DESTINATION)

print("\nUploaded Objects:")

for key in uploaded_objects:
    print("s3://" + S3_BUCKET + "/" + key)

print("\nNext Step: Verify model registration and packaging in DAIRO UI.")

print("=" * 70)
