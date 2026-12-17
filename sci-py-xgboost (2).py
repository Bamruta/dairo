
# ============================================================
# DAIRO SCIENTIFIC PYTHON
# XGBOOST - CUSTOMER CHURN PREDICTION
#
# Algorithm       : XGBoost Classifier
# Framework       : XGBoost
# Model Format    : Native XGBoost JSON
# Model Filename  : model.json
# Artifact Upload : DAIRO SDK + S3
#
# S3 DESTINATION:
# s3://velero-backup-aws-dha/dairo-qa/
# 896273f9-6e5d-4d58-9258-1f9613d04c18/
# runs/sci-py-xgboost/model/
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
        + ". Please check the selected XGBoost image."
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
# 3. DAIRO S3 CONFIGURATION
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

# Exact destination bucket
S3_BUCKET = "velero-backup-aws-dha"

# Exact destination prefix
S3_PREFIX = (
    "dairo-qa/"
    "896273f9-6e5d-4d58-9258-1f9613d04c18/"
    "runs/sci-py-xgboost/model/"
)

S3_DESTINATION = (
    "s3://" + S3_BUCKET + "/" + S3_PREFIX
)

print("\nDAIRO base URI:", STORAGE_URI)
print("Final S3 destination:", S3_DESTINATION)

# Use credentials configured in the DAIRO pod
session = boto3.Session()

s3_client = session.client("s3")

print("AWS Region:", session.region_name)

# ============================================================
# 4. GENERATE CUSTOMER DATASET
# ============================================================

print("\n[1] Generating customer dataset...")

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

print("\n[2] Preparing training data...")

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

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ============================================================
# 6. TRAIN XGBOOST MODEL
# ============================================================

print("\n[3] Starting XGBoost training...")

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

model.fit(
    X_train,
    y_train
)

print("\nXGBoost training completed successfully")

# ============================================================
# 7. EVALUATE MODEL
# ============================================================

print("\n[4] Evaluating model...")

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

print("\n[5] Calculating feature importance...")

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
# 9. CREATE LOCAL OUTPUT DIRECTORY
# ============================================================

output_dir = "/tmp/dairo-xgboost-output"

os.makedirs(
    output_dir,
    exist_ok=True
)

print("\nLocal output directory:", output_dir)

# ============================================================
# 10. SAVE XGBOOST MODEL IN NATIVE JSON FORMAT
# ============================================================

print("\n[6] Saving XGBoost model...")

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

print("Model saved successfully:", model_path)
print("Model size:", model_size, "bytes")

# ============================================================
# 11. SAVE DATASET AND PREDICTIONS
# ============================================================

print("\n[7] Saving training outputs...")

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

print("\n[8] Saving model metadata...")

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

print("Model metadata saved successfully")

# ============================================================
# 13. RELOAD AND VALIDATE MODEL
# ============================================================

print("\n[9] Validating saved model...")

loaded_model = XGBClassifier()

loaded_model.load_model(model_path)

reloaded_predictions = loaded_model.predict(X_test)

if np.array_equal(
    predictions,
    reloaded_predictions
):
    print("Model reload validation: PASSED")
else:
    raise RuntimeError(
        "XGBoost model reload validation failed"
    )

# ============================================================
# 14. TEST NEW CUSTOMER PREDICTIONS
# ============================================================

print("\n[10] Testing new customer predictions...")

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

print("\n[11] Writing model to DAIRO artifact storage...")

with open(model_path, "rb") as f:
    model_bytes = f.read()

if not model_bytes:
    raise RuntimeError(
        "Model file contains no data"
    )

dairo.write(
    "model.json",
    model_bytes
)

print("DAIRO model write completed")

with open(metadata_path, "rb") as f:
    metadata_bytes = f.read()

dairo.write(
    "model_metadata.json",
    metadata_bytes
)

print("DAIRO metadata write completed")

# ============================================================
# 16. UPLOAD FILES TO EXACT S3 DESTINATION
# ============================================================

print("\n[12] Uploading files to S3...")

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

print("\nAll files uploaded successfully")

# ============================================================
# 17. VERIFY S3 UPLOAD
# ============================================================

print("\n[13] Verifying S3 objects...")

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

print("\nS3 verification completed successfully")

# ============================================================
# 18. VERIFY DAIRO ARTIFACT STORAGE
# ============================================================

print("\n[14] Checking DAIRO artifact storage...")

try:
    dairo_files = dairo.ls("")

    print("DAIRO output listing:")
    print(dairo_files)

except Exception as e:
    print(
        "DAIRO listing could not be completed:",
        str(e)
    )

# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("XGBOOST TRAINING AND VALIDATION COMPLETED")

print("=" * 70)

print("Algorithm:", "XGBoost Classifier")
print("Framework:", "XGBoost")
print("Model Format:", "Native JSON")
print("Model Filename:", "model.json")

print(
    "Accuracy:",
    round(accuracy * 100, 2),
    "%"
)

print("Local Model:", model_path)
print("Model Size:", model_size, "bytes")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("Model Reload Validation: PASSED")
print("DAIRO SDK Write: Completed")
print("S3 Upload: Completed")
print("S3 Verification: SUCCESS")

print("\nFinal S3 Destination:")
print(S3_DESTINATION)

print("\nUploaded Objects:")

for key in uploaded_objects:
    print(
        "s3://" + S3_BUCKET + "/" + key
    )

print("\nVerify model registration and packaging in DAIRO UI.")

print("=" * 70)
