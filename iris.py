
import os
import json
import xgboost as xgb

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# 1. Configuration
# -----------------------------
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/tmp/model-output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Starting Iris classification training")
print("XGBoost version:", xgb.__version__)

# -----------------------------
# 2. Load Iris dataset
# -----------------------------
iris = load_iris()

X = iris.data
y = iris.target

print("Total samples:", len(X))
print("Features:", iris.feature_names)
print("Classes:", iris.target_names)

# -----------------------------
# 3. Split dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# -----------------------------
# 4. Create XGBoost model
# -----------------------------
model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    eval_metric="mlogloss",
    random_state=42
)

# -----------------------------
# 5. Train model
# -----------------------------
print("Training model...")

model.fit(X_train, y_train)

print("Training completed")

# -----------------------------
# 6. Evaluate model
# -----------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("Classification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    )
)

# -----------------------------
# 7. Save model
# -----------------------------
model_path = os.path.join(
    OUTPUT_DIR,
    "iris_xgboost_model.json"
)

model.save_model(model_path)

print("Model saved locally:", model_path)

# -----------------------------
# 8. Save metrics
# -----------------------------
metrics_path = os.path.join(
    OUTPUT_DIR,
    "metrics.json"
)

metrics = {
    "test_accuracy": float(accuracy),
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "model_type": "XGBoost",
    "dataset": "Iris"
}

with open(metrics_path, "w") as f:
    json.dump(metrics, f)

print("Metrics saved:", metrics_path)

# -----------------------------
# 9. Upload model using DAIRO SDK
# -----------------------------
import dairo

dairo.save_model(model_path)

print("DAIRO model upload request completed!")
print("Iris XGBoost training completed successfully.")
