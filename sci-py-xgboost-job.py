# ============================================================
# DAIRO MLOPS - SCIENTIFIC PYTHON
# END-TO-END XGBOOST CUSTOMER CHURN PREDICTION
#
# Algorithm       : XGBoost Classifier
# Framework       : XGBoost
# Model Format    : Native XGBoost JSON
# Model Filename  : model.json
# Experiment      : sci-py-xgboost-mlflow
# Tracking        : MLflow
# Artifact        : DAIRO SDK + AWS S3
#
# S3 MODEL LOCATION:
# s3://velero-backup-aws-dha/dairo-qa/
# 896273f9-6e5d-4d58-9258-1f9613d04c18/
# runs/sci-py-xgboost/model/model.json
#
# S3 SUPPORTING ARTIFACTS:
# runs/sci-py-xgboost/artifacts/
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import sys
import json
import importlib.util
from datetime import datetime
from urllib.parse import urlparse

print("=" * 70)
print("DAIRO SCIENTIFIC PYTHON - XGBOOST END-TO-END VALIDATION")
print("=" * 70)


# ============================================================
# 2. CHECK REQUIRED PACKAGES
# ============================================================

print("\n[1] Checking required packages...")

required_packages = [
    "numpy",
    "pandas",
    "sklearn",
    "xgboost",
    "dairo",
    "boto3",
    "mlflow"
]

missing_packages = []

for package in required_packages:
    if importlib.util.find_spec(package) is None:
        missing_packages.append(package)

if missing_packages:
    raise ImportError(
        "Missing required packages: "
        + ", ".join(missing_packages)
        + ". Please select an image containing these packages."
    )

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
import dairo
import boto3
import mlflow
import mlflow.xgboost

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("All required packages are available.")

print("\nPython Version:", sys.version)
print("NumPy Version:", np.__version__)
print("Pandas Version:", pd.__version__)
print("Scikit-learn Version:", sklearn.__version__)
print("XGBoost Version:", xgb.__version__)
print("MLflow Version:", mlflow.__version__)
print("Boto3 Version:", boto3.__version__)
print("DAIRO SDK: Available")


# ============================================================
# 3. MLFLOW CONFIGURATION
# ============================================================

print("\n[2] Configuring MLflow...")

MLFLOW_TRACKING_URI = (
    "https://mlflow-896273f9-6e5d-4d58-9258-1f9613d04c18."
    "10-1-148-105.nip.io/"
)

MLFLOW_EXPERIMENT_NAME = "sci-py-xgboost-mlflow"

os.environ["MLFLOW_TRACKING_URI"] = MLFLOW_TRACKING_URI
os.environ["MLFLOW_EXPERIMENT_NAME"] = MLFLOW_EXPERIMENT_NAME

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

experiment = mlflow.set_experiment(
    MLFLOW_EXPERIMENT_NAME
)

print("MLflow Tracking URI:", mlflow.get_tracking_uri())
print("MLflow Experiment:", MLFLOW_EXPERIMENT_NAME)
print("MLflow Experiment ID:", experiment.experiment_id)


# ============================================================
# 4. DAIRO STORAGE CONFIGURATION
# ============================================================

print("\n[3] Configuring DAIRO storage...")

STORAGE_URI = os.environ.get("DAIRO_STORAGE_URI")

if not STORAGE_URI:
    STORAGE_URI = (
        "s3://velero-backup-aws-dha/"
        "dairo-qa/"
        "896273f9-6e5d-4d58-9258-1f9613d04c18/"
    )

parsed_uri = urlparse(STORAGE_URI)

if parsed_uri.scheme != "s3" or not parsed_uri.netloc:
    raise ValueError(
        "Invalid DAIRO_STORAGE_URI: " + STORAGE_URI
    )

print("DAIRO Storage URI:", STORAGE_URI)


# ============================================================
# 5. S3 CONFIGURATION
# ============================================================

print("\n[4] Configuring AWS S3...")

S3_BUCKET = "velero-backup-aws-dha"

BASE_PREFIX = (
    "dairo-qa/"
    "896273f9-6e5d-4d58-9258-1f9613d04c18/"
    "runs/sci-py-xgboost/"
)

MODEL_PREFIX = BASE_PREFIX + "model/"

ARTIFACT_PREFIX = BASE_PREFIX + "artifacts/"

S3_MODEL_DESTINATION = (
    "s3://" + S3_BUCKET + "/" + MODEL_PREFIX
)

S3_ARTIFACT_DESTINATION = (
    "s3://" + S3_BUCKET + "/" + ARTIFACT_PREFIX
)

aws_session = boto3.Session()

s3_client = aws_session.client("s3")

print("S3 Bucket:", S3_BUCKET)
print("Model Destination:", S3_MODEL_DESTINATION)
print("Artifact Destination:", S3_ARTIFACT_DESTINATION)
print("AWS Region:", aws_session.region_name)


# ============================================================
# 6. GENERATE CUSTOMER CHURN DATASET
# ============================================================

print("\n[5] Generating customer churn dataset...")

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

print("\nDataset generated successfully.")
print("\nFirst five records:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nChurn distribution:")
print(df["churn"].value_counts())


# ============================================================
# 7. PREPARE TRAINING AND TEST DATA
# ============================================================

print("\n[6] Preparing training and testing datasets...")

feature_columns = [
    "tenure",
    "monthly_charges",
    "support_calls",
    "usage_hours"
]

X = df[feature_columns]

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
print("Number of features:", len(feature_columns))


# ============================================================
# 8. TRAIN XGBOOST MODEL
# ============================================================

print("\n[7] Starting XGBoost model training...")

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
    y_train,
    verbose=False
)

print("\nXGBoost training completed successfully.")


# ============================================================
# 9. MODEL EVALUATION
# ============================================================

print("\n[8] Evaluating trained model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

print("\nModel Evaluation Results")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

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
# 10. FEATURE IMPORTANCE
# ============================================================

print("\n[9] Calculating feature importance...")

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)


# ============================================================
# 11. CREATE OUTPUT DIRECTORY
# ============================================================

print("\n[10] Creating output directory...")

output_dir = "/tmp/dairo-xgboost-output"

os.makedirs(
    output_dir,
    exist_ok=True
)

print("Output directory:", output_dir)


# ============================================================
# 12. SAVE NATIVE XGBOOST MODEL
# ============================================================

print("\n[11] Saving native XGBoost JSON model...")

model_path = os.path.join(
    output_dir,
    "model.json"
)

model.save_model(model_path)

if not os.path.isfile(model_path):
    raise FileNotFoundError(
        "XGBoost model.json was not generated."
    )

model_size = os.path.getsize(model_path)

if model_size == 0:
    raise RuntimeError(
        "Generated model.json is empty."
    )

print("Model saved:", model_path)
print("Model size:", model_size, "bytes")


# ============================================================
# 13. SAVE DATASET AND PREDICTION OUTPUTS
# ============================================================

print("\n[12] Saving dataset and prediction outputs...")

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

print("Dataset CSV saved.")
print("Prediction CSV saved.")
print("Feature importance CSV saved.")


# ============================================================
# 14. SAVE MODEL METADATA
# ============================================================

print("\n[13] Saving model metadata...")

metadata = {
    "model_name": "XGBoost Customer Churn Prediction",
    "algorithm": "XGBClassifier",
    "framework": "XGBoost",
    "model_format": "Native XGBoost JSON",
    "model_file": "model.json",
    "xgboost_version": xgb.__version__,
    "sklearn_version": sklearn.__version__,
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "features": feature_columns,
    "experiment_name": MLFLOW_EXPERIMENT_NAME,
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

print("Metadata saved successfully.")


# ============================================================
# 15. RELOAD MODEL AND VALIDATE
# ============================================================

print("\n[14] Validating saved XGBoost model...")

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
        "Model reload validation FAILED."
    )


# ============================================================
# 16. MLFLOW EXPERIMENT TRACKING
# ============================================================

print("\n[15] Logging training results to MLflow...")

mlflow_run_id = None

with mlflow.start_run(
    run_name="sci-py-xgboost-customer-churn"
) as run:

    mlflow_run_id = run.info.run_id

    # Log model parameters
    mlflow.log_params({
        "algorithm": "XGBoost Classifier",
        "framework": "xgboost",
        "model_format": "native_json",
        "model_filename": "model.json",
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": 42,
        "test_size": 0.20,
        "feature_count": len(feature_columns),
        "training_records": len(X_train),
        "testing_records": len(X_test)
    })

    # Log evaluation metrics
    mlflow.log_metrics({
        "accuracy": float(accuracy),
        "accuracy_percent": float(accuracy * 100),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    })

    # Log native XGBoost model to MLflow
    mlflow.xgboost.log_model(
        xgb_model=model,
        artifact_path="xgboost-model"
    )

    # Log native JSON file separately
    mlflow.log_artifact(
        model_path,
        artifact_path="native-model"
    )

    # Log metadata
    mlflow.log_artifact(
        metadata_path,
        artifact_path="metadata"
    )

    # Log supporting datasets
    mlflow.log_artifact(dataset_path)
    mlflow.log_artifact(prediction_path)
    mlflow.log_artifact(importance_path)

print("MLflow logging completed successfully.")
print("MLflow Run ID:", mlflow_run_id)
print("MLflow Experiment:", MLFLOW_EXPERIMENT_NAME)


# ============================================================
# 17. TEST NEW CUSTOMER PREDICTIONS
# ============================================================

print("\n[16] Testing new customer predictions...")

new_customers = pd.DataFrame({
    "tenure": [3, 48, 12],
    "monthly_charges": [120, 65, 100],
    "support_calls": [8, 1, 5],
    "usage_hours": [30, 150, 70]
})

new_predictions = loaded_model.predict(
    new_customers
)

new_probabilities = loaded_model.predict_proba(
    new_customers
)[:, 1]

new_customers["predicted_churn"] = new_predictions

new_customers["churn_probability"] = new_probabilities

new_customers["prediction_label"] = (
    new_customers["predicted_churn"].map({
        0: "Not Likely to Churn",
        1: "Likely to Churn"
    })
)

print("\nNew Customer Predictions:")
print(new_customers)

new_predictions_path = os.path.join(
    output_dir,
    "new_customer_predictions.csv"
)

new_customers.to_csv(
    new_predictions_path,
    index=False
)


# ============================================================
# 18. WRITE MODEL TO DAIRO SDK STORAGE
# ============================================================

print("\n[17] Writing model to DAIRO artifact storage...")

with open(model_path, "rb") as f:
    model_bytes = f.read()

if not model_bytes:
    raise RuntimeError(
        "Model file is empty."
    )

# IMPORTANT:
# Only model.json is written at the DAIRO model root.
# Metadata and CSV files are kept separately.

dairo.write(
    "model.json",
    model_bytes
)

print("DAIRO SDK model write completed.")


# ============================================================
# 19. UPLOAD MODEL TO S3
# ============================================================

print("\n[18] Uploading native model to S3...")

model_s3_key = MODEL_PREFIX + "model.json"

s3_client.upload_file(
    model_path,
    S3_BUCKET,
    model_s3_key
)

print(
    "Model uploaded:",
    "s3://" + S3_BUCKET + "/" + model_s3_key
)


# ============================================================
# 20. UPLOAD SUPPORTING ARTIFACTS TO SEPARATE S3 FOLDER
# ============================================================

print("\n[19] Uploading supporting artifacts to S3...")

supporting_files = [
    "model_metadata.json",
    "customer_churn_dataset.csv",
    "customer_churn_predictions.csv",
    "feature_importance.csv",
    "new_customer_predictions.csv"
]

uploaded_artifacts = []

for filename in supporting_files:

    local_path = os.path.join(
        output_dir,
        filename
    )

    if not os.path.isfile(local_path):
        raise FileNotFoundError(
            "Missing file: " + local_path
        )

    s3_key = ARTIFACT_PREFIX + filename

    s3_client.upload_file(
        local_path,
        S3_BUCKET,
        s3_key
    )

    uploaded_artifacts.append(s3_key)

    print(
        "Uploaded:",
        "s3://" + S3_BUCKET + "/" + s3_key
    )


# ============================================================
# 21. VERIFY MODEL IN S3
# ============================================================

print("\n[20] Verifying model in S3...")

model_response = s3_client.head_object(
    Bucket=S3_BUCKET,
    Key=model_s3_key
)

print("Model verification: SUCCESS")

print(
    "Model S3 Size:",
    model_response["ContentLength"],
    "bytes"
)

if model_response["ContentLength"] == 0:
    raise RuntimeError(
        "Uploaded S3 model is empty."
    )


# ============================================================
# 22. VERIFY SUPPORTING ARTIFACTS IN S3
# ============================================================

print("\n[21] Verifying supporting artifacts...")

for s3_key in uploaded_artifacts:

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

print("All S3 artifacts verified successfully.")


# ============================================================
# 23. VERIFY DAIRO ARTIFACT STORAGE
# ============================================================

print("\n[22] Checking DAIRO artifact storage...")

try:

    dairo_files = dairo.ls("")

    print("DAIRO artifact listing:")
    print(dairo_files)

except Exception as e:

    print(
        "DAIRO listing could not be completed:",
        str(e)
    )


# ============================================================
# 24. FINAL VALIDATION SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("DAIRO XGBOOST END-TO-END VALIDATION COMPLETED")

print("=" * 70)

print("\nMODEL INFORMATION")

print("Algorithm:", "XGBoost Classifier")
print("Framework:", "XGBoost")
print("Model Format:", "Native XGBoost JSON")
print("Model Filename:", "model.json")

print("\nTRAINING RESULTS")

print("Dataset Records:", len(df))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nMLFLOW INFORMATION")

print("Tracking URI:", MLFLOW_TRACKING_URI)
print("Experiment:", MLFLOW_EXPERIMENT_NAME)
print("Run ID:", mlflow_run_id)
print("Status:", "SUCCESS")

print("\nDAIRO INFORMATION")

print("DAIRO SDK Write:", "SUCCESS")
print("Model Reload Validation:", "PASSED")

print("\nS3 INFORMATION")

print("Model Destination:")
print(S3_MODEL_DESTINATION + "model.json")

print("\nSupporting Artifacts:")
print(S3_ARTIFACT_DESTINATION)

print("S3 Model Verification:", "SUCCESS")
print("S3 Artifact Verification:", "SUCCESS")

print("\n" + "=" * 70)
print("ALL END-TO-END VALIDATION STEPS COMPLETED")
print("=" * 70)
