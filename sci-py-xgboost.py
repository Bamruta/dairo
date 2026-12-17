
import os
import sys
import json
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
import dairo

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def log(message):
    print(message, flush=True)


try:
    # --------------------------------------------------
    # 1. ENVIRONMENT INFORMATION
    # --------------------------------------------------

    log("=" * 65)
    log("DAIRO SCIENTIFIC PYTHON - XGBOOST CUSTOMER CHURN")
    log("=" * 65)

    log("Python: " + sys.version)
    log("NumPy: " + np.__version__)
    log("Pandas: " + pd.__version__)
    log("Scikit-learn: " + sklearn.__version__)
    log("XGBoost: " + xgb.__version__)

    # --------------------------------------------------
    # 2. GENERATE CUSTOMER DATASET
    # --------------------------------------------------

    log("\nSTEP 1: Generating customer dataset")

    np.random.seed(42)

    n = 1000

    df = pd.DataFrame({
        "tenure": np.random.randint(1, 72, n),
        "monthly_charges": np.random.randint(20, 150, n),
        "support_calls": np.random.randint(0, 10, n),
        "usage_hours": np.random.randint(1, 200, n)
    })

    probability = (
        0.15
        + df["support_calls"] * 0.055
        - df["tenure"] * 0.004
        + df["monthly_charges"] * 0.001
    )

    probability = np.clip(probability, 0.05, 0.90)

    df["churn"] = (
        np.random.random(n) < probability
    ).astype(int)

    log("Dataset shape: " + str(df.shape))
    log("Dataset generated successfully")

    # --------------------------------------------------
    # 3. PREPARE TRAINING DATA
    # --------------------------------------------------

    log("\nSTEP 2: Preparing training data")

    features = [
        "tenure",
        "monthly_charges",
        "support_calls",
        "usage_hours"
    ]

    X = df[features]
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    log("Training records: " + str(len(X_train)))
    log("Testing records: " + str(len(X_test)))

    # --------------------------------------------------
    # 4. TRAIN XGBOOST MODEL
    # --------------------------------------------------

    log("\nSTEP 3: Training XGBoost model")

    model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
        tree_method="hist"
    )

    model.fit(X_train, y_train)

    log("XGBoost training completed successfully")

    # --------------------------------------------------
    # 5. EVALUATE MODEL
    # --------------------------------------------------

    log("\nSTEP 4: Evaluating model")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    log("Accuracy: " + str(round(accuracy * 100, 2)) + "%")

    log("\nClassification report:")
    log(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    log("Confusion matrix:")
    log(str(confusion_matrix(y_test, predictions)))

    # --------------------------------------------------
    # 6. SAVE MODEL LOCALLY
    # --------------------------------------------------

    log("\nSTEP 5: Saving model")

    output_dir = "/tmp/dairo-xgboost-output"
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, "model.json")

    model.save_model(model_path)

    if not os.path.isfile(model_path):
        raise FileNotFoundError("model.json was not created")

    model_size = os.path.getsize(model_path)

    if model_size == 0:
        raise RuntimeError("model.json is empty")

    log("Model saved: " + model_path)
    log("Model size: " + str(model_size) + " bytes")

    # --------------------------------------------------
    # 7. RELOAD AND VALIDATE MODEL
    # --------------------------------------------------

    log("\nSTEP 6: Validating saved model")

    loaded_model = XGBClassifier()
    loaded_model.load_model(model_path)

    reloaded_predictions = loaded_model.predict(X_test)

    if not np.array_equal(predictions, reloaded_predictions):
        raise RuntimeError("Model reload validation failed")

    log("Model reload validation: PASSED")

    # --------------------------------------------------
    # 8. SAVE METADATA
    # --------------------------------------------------

    metadata = {
        "model_name": "XGBoost Customer Churn",
        "algorithm": "XGBClassifier",
        "framework": "xgboost",
        "model_format": "json",
        "model_file": "model.json",
        "xgboost_version": xgb.__version__,
        "scikit_learn_version": sklearn.__version__,
        "accuracy": float(accuracy),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "features": features,
        "created_at": datetime.now().isoformat()
    }

    metadata_path = os.path.join(
        output_dir,
        "model_metadata.json"
    )

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    log("Model metadata saved")

    # --------------------------------------------------
    # 9. WRITE MODEL TO DAIRO ARTIFACT STORAGE
    # --------------------------------------------------

    log("\nSTEP 7: Writing model to DAIRO artifact storage")

    with open(model_path, "rb") as f:
        model_bytes = f.read()

    if not model_bytes:
        raise RuntimeError("Model file is empty")

    # Expected model artifact directory convention.
    dairo.write("model/model.json", model_bytes)

    log("DAIRO model write call completed")

    # Write metadata separately from the model artifact.
    with open(metadata_path, "rb") as f:
        metadata_bytes = f.read()

    dairo.write("model_metadata.json", metadata_bytes)

    log("DAIRO metadata write call completed")

    # --------------------------------------------------
    # 10. FINAL SUMMARY
    # --------------------------------------------------

    log("\n" + "=" * 65)
    log("XGBOOST TRAINING COMPLETED SUCCESSFULLY")
    log("=" * 65)

    log("Algorithm: XGBoost Classifier")
    log("Model format: Native XGBoost JSON")
    log("Model filename: model.json")
    log("Model size: " + str(model_size) + " bytes")
    log("Accuracy: " + str(round(accuracy * 100, 2)) + "%")
    log("Model reload validation: PASSED")
    log("DAIRO write call: COMPLETED")
    log("Expected artifact path: model/model.json")

    log("=" * 65)

except Exception as error:
    log("\nTRAINING JOB FAILED")
    log(repr(error))
    traceback.print_exc()
    raise
