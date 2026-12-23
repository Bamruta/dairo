
# ============================================
# DAIRO DATA SCIENCE TEST
# Machine Learning without MLflow
# AWS S3 Model Upload and Verification
# ============================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import sklearn
import joblib
import boto3

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ============================================
# CREATE OUTPUT DIRECTORY
# ============================================

output_dir = "dairo_ml_results"
os.makedirs(output_dir, exist_ok=True)

# ============================================
# 1. ENVIRONMENT CHECK
# ============================================

print("\n1. ENVIRONMENT CHECK")

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Joblib:", joblib.__version__)
print("Boto3:", boto3.__version__)

print("All libraries imported successfully!")
print("Current Working Directory:", os.getcwd())

# ============================================
# 2. LOAD DATASET
# ============================================

print("\n2. DATASET LOADING")

iris = load_iris()

X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)
df["target"] = y

print("Dataset loaded successfully!")
print("Features:", X.shape)
print("Target:", y.shape)
print("Classes:", iris.target_names)

print(df.head())

# ============================================
# 3. SPLIT DATASET
# ============================================

print("\n3. DATASET SPLITTING")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ============================================
# 4. TRAIN MODELS
# ============================================

print("\n4. MODEL TRAINING")

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=200)
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Support Vector Machine": make_pipeline(
        StandardScaler(),
        SVC(kernel="linear")
    )
}

results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

    print("Training completed!")
    print("Accuracy:", round(accuracy, 4))

# ============================================
# 5. MODEL COMPARISON
# ============================================

print("\n5. MODEL COMPARISON")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(output_dir, "model_comparison.csv"),
    index=False
)

# ============================================
# 6. ACCURACY VISUALIZATION
# ============================================

print("\n6. ACCURACY VISUALIZATION")

plt.figure(figsize=(8, 5))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.title("Machine Learning Model Comparison")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.ylim(0, 1.1)
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "model_accuracy.png")
)

plt.close()

print("Accuracy graph saved!")

# ============================================
# 7. SELECT BEST MODEL
# ============================================

print("\n7. BEST MODEL")

best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

print("Best model:", best_model_name)
print("Best accuracy:", results_df.iloc[0]["Accuracy"])

# ============================================
# 8. CLASSIFICATION REPORT
# ============================================

print("\n8. CLASSIFICATION REPORT")

predictions = best_model.predict(X_test)

report = classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
)

print(report)

with open(
    os.path.join(output_dir, "classification_report.txt"),
    "w"
) as f:
    f.write(report)

# ============================================
# 9. CONFUSION MATRIX
# ============================================

print("\n9. CONFUSION MATRIX")

cm = confusion_matrix(y_test, predictions)

print(cm)

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap="Blues")
plt.colorbar()

plt.xticks(range(3), iris.target_names)
plt.yticks(range(3), iris.target_names)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

for i in range(3):
    for j in range(3):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "confusion_matrix.png")
)

plt.close()

print("Confusion matrix saved!")

# ============================================
# 10. SAVE TRAINED MODEL
# ============================================

print("\n10. MODEL SAVING")

model_path = os.path.join(
    output_dir,
    "iris_best_model.pkl"
)

joblib.dump(best_model, model_path)

print("Model saved successfully!")
print("File:", os.path.abspath(model_path))
print("File exists:", os.path.exists(model_path))

# ============================================
# 10.1 AWS S3 CONFIGURATION
# ============================================

print("\n10.1 AWS S3 CONFIGURATION")

bucket_name = "velero-backup-aws-dha"

s3_key = (
    "dairo-qa/896273f9-6e5d-4d58-9258-1f9613d04c18/"
    "runs/data-sci-job/model/model.joblib"
)

print("S3 Bucket:", bucket_name)
print("S3 Destination:", s3_key)

# ============================================
# 10.2 UPLOAD MODEL TO AWS S3
# ============================================

print("\n10.2 UPLOADING MODEL TO AWS S3")

if not os.path.exists(model_path):
    raise FileNotFoundError(
        f"Model file not found: {os.path.abspath(model_path)}"
    )

try:

    s3_client = boto3.client("s3")

    s3_client.upload_file(
        model_path,
        bucket_name,
        s3_key
    )

    print("Model uploaded successfully!")
    print("S3 URI:", f"s3://{bucket_name}/{s3_key}")

except Exception as e:

    print("S3 upload failed!")
    print("Error:", str(e))
    raise

# ============================================
# 10.3 VERIFY S3 MODEL UPLOAD
# ============================================

print("\n10.3 VERIFYING S3 UPLOAD")

try:

    response = s3_client.head_object(
        Bucket=bucket_name,
        Key=s3_key
    )

    print("S3 upload verified successfully!")
    print("Bucket:", bucket_name)
    print("File:", s3_key)
    print("File size:", response["ContentLength"], "bytes")
    print("Last Modified:", response["LastModified"])

    print("Model is available in AWS S3!")

except Exception as e:

    print("S3 verification failed!")
    print("Error:", str(e))
    raise

# ============================================
# 11. LOAD MODEL AND TEST PREDICTION
# ============================================

print("\n11. MODEL LOADING AND PREDICTION")

loaded_model = joblib.load(model_path)

sample_prediction = loaded_model.predict(X_test[:5])

print("Actual values:", y_test[:5])
print("Predicted values:", sample_prediction)

# ============================================
# 12. FINAL OUTPUT
# ============================================

print("\n12. GENERATED FILES")

for file in os.listdir(output_dir):
    print(file)

print("\n================================")
print("ALL TESTS COMPLETED SUCCESSFULLY!")
print("================================")

print("\nFINAL MODEL LOCATION:")
print(os.path.abspath(model_path))

print("\nFINAL S3 MODEL LOCATION:")
print(f"s3://{bucket_name}/{s3_key}")

print("\n================================")
print("DAIRO DATA SCIENCE TEST PASSED")
print("================================")
