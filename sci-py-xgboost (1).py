
# ============================================================
# DAIRO MLOPS - SCIENTIFIC PYTHON
# XGBOOST CUSTOMER CHURN PREDICTION
#
# Framework       : XGBoost
# Algorithm       : XGBoost Classifier
# Model Format    : Native XGBoost JSON
# Model File      : model.json
# Storage         : AWS S3
# ============================================================

import os
import json
import sys
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb
import boto3

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

S3_BUCKET = "velero-backup-aws-dha"

S3_PREFIX = (
    "dairo-qa/"
    "896273f9-6e5d-4d58-9258-1f9613d04c18/"
    "runs/sci-py-xgboost/model/"
)

MODEL_DIR = "/tmp/model-output"
MODEL_PATH = os.path.join(MODEL_DIR, "model.json")

os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 65)
print("DAIRO SCIENTIFIC PYTHON - XGBOOST TRAINING")
print("=" * 65)

print("Python version:", sys.version)
print("XGBoost version:", xgb.__version__)
print("Pandas version:", pd.__version__)

# ------------------------------------------------------------
# 2. GENERATE CUSTOMER CHURN DATASET
# ------------------------------------------------------------

print("\n[1] Generating customer dataset...")

np.random.seed(42)

TOTAL_CUSTOMERS = 5000

data = pd.DataFrame({
    "age": np.random.randint(18, 70, TOTAL_CUSTOMERS),
    "tenure": np.random.randint(1, 72, TOTAL_CUSTOMERS),
    "monthly_charges": np.random.uniform(
        20, 120, TOTAL_CUSTOMERS
    ),
    "total_charges": np.random.uniform(
        100, 8000, TOTAL_CUSTOMERS
    ),
    "support_calls": np.random.randint(
        0, 10, TOTAL_CUSTOMERS
    ),
    "late_payments": np.random.randint(
        0, 8, TOTAL_CUSTOMERS
    )
})

# Generate churn target
churn_score = (
    0.04 * data["support_calls"]
    + 0.06 * data["late_payments"]
    - 0.025 * data["tenure"]
    + 0.012 * data["monthly_charges"]
    - 1.2
)

churn_probability = 1 / (1 + np.exp(-churn_score))

data["churn"] = (
    np.random.random(TOTAL_CUSTOMERS)
    < churn_probability
).astype(int)

print("Dataset shape:", data.shape)
print("\nDataset sample:")
print(data.head())

print("\nChurn distribution:")
print(data["churn"].value_counts())

# ------------------------------------------------------------
# 3. PREPARE FEATURES AND TARGET
# ------------------------------------------------------------

print("\n[2] Preparing training data...")

FEATURE_COLUMNS = [
    "age",
    "tenure",
    "monthly_charges",
    "total_charges",
    "support_calls",
    "late_payments"
]

X = data[FEATURE_COLUMNS]
y = data["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ------------------------------------------------------------
# 4. TRAIN XGBOOST MODEL
# ------------------------------------------------------------

print("\n[3] Training XGBoost classifier...")

model = xgb.XGBClassifier(
    objective="binary:logistic",
    n_estimators=150,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=2
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

print("Model training completed successfully.")

# ------------------------------------------------------------
# 5. MODEL EVALUATION
# ------------------------------------------------------------

print("\n[4] Evaluating model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model accuracy:", round(accuracy, 4))

print("\nClassification report:")
print(classification_report(y_test, predictions))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, predictions))

# ------------------------------------------------------------
# 6. SAVE MODEL IN NATIVE XGBOOST FORMAT
# ------------------------------------------------------------

print("\n[5] Saving trained model...")

model.save_model(MODEL_PATH)

print("Model saved successfully.")
print("Model location:", MODEL_PATH)
print("Model size:", os.path.getsize(MODEL_PATH), "bytes")

if not os.path.isfile(MODEL_PATH):
    raise RuntimeError("Model file was not created.")

if os.path.getsize(MODEL_PATH) == 0:
    raise RuntimeError("Model file is empty.")

# ------------------------------------------------------------
# 7. VERIFY SAVED MODEL
# ------------------------------------------------------------

print("\n[6] Verifying saved model...")

loaded_model = xgb.XGBClassifier()
loaded_model.load_model(MODEL_PATH)

sample_prediction = loaded_model.predict(
    X_test.iloc[:5]
)

print("Reloaded model successfully.")
print("Sample predictions:", sample_prediction.tolist())

# ------------------------------------------------------------
# 8. UPLOAD MODEL TO AWS S3
# ------------------------------------------------------------

print("\n[7] Uploading model to S3...")

s3 = boto3.client("s3")

S3_KEY = S3_PREFIX + "model.json"

s3.upload_file(
    MODEL_PATH,
    S3_BUCKET,
    S3_KEY
)

print("Model upload completed.")

# ------------------------------------------------------------
# 9. VERIFY MODEL IN S3
# ------------------------------------------------------------

print("\n[8] Verifying S3 artifact...")

response = s3.head_object(
    Bucket=S3_BUCKET,
    Key=S3_KEY
)

print("S3 model verified successfully.")
print("Bucket:", S3_BUCKET)
print("Key:", S3_KEY)
print("S3 file size:", response["ContentLength"], "bytes")

# ------------------------------------------------------------
# 10. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("XGBOOST TRAINING COMPLETED SUCCESSFULLY")
print("=" * 65)

print("Framework       : XGBoost")
print("Algorithm       : Binary Classification")
print("Model format    : Native XGBoost JSON")
print("Model filename  : model.json")
print("Accuracy        :", round(accuracy, 4))
print("Local path      :", MODEL_PATH)
print("S3 destination  : s3://" + S3_BUCKET + "/" + S3_KEY)
print("S3 verification : SUCCESS")
print("Completed UTC   :", datetime.now(timezone.utc).isoformat())

print("=" * 65)
