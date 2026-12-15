
# ============================================================
# DAIRO MLOPS - PYSPARK END-TO-END JUPYTER NOTEBOOK
# Random Forest Classification
# Dataset: Synthetic Iris-like Dataset
# Training, Evaluation, Saving and Model Validation
# S3 Upload Excluded
# No sklearn / No Internet / No boto3
# ============================================================

import os
import sys
import json
import platform
import importlib.util
import csv
import random
import shutil

from datetime import datetime, timezone

print("=" * 70)
print("DAIRO MLOPS - PYSPARK END-TO-END EXECUTION")
print("=" * 70)


# ------------------------------------------------------------
# 1. CHECK REQUIRED PACKAGES
# ------------------------------------------------------------

print("\n1. CHECKING REQUIRED PACKAGES")

required_packages = [
    "pyspark",
    "numpy"
]

for package in required_packages:

    if importlib.util.find_spec(package) is None:

        raise ImportError(
            f"Required package missing: {package}"
        )

import numpy as np
import pyspark

from pyspark.sql import SparkSession

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml import PipelineModel

print("All required packages are available.")


# ------------------------------------------------------------
# 2. SYSTEM INFORMATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("2. SYSTEM INFORMATION")
print("=" * 70)

print("Python Version:", sys.version)
print("Operating System:", platform.platform())
print("Python Executable:", sys.executable)
print("PySpark Version:", pyspark.__version__)
print("NumPy Version:", np.__version__)


# ------------------------------------------------------------
# 3. INITIALIZE SPARK SESSION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("3. SPARK INITIALIZATION")
print("=" * 70)

spark = (
    SparkSession.builder
    .appName("DAIRO-PySpark-RandomForest-Training")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("Spark Session Created Successfully")
print("Spark Version:", spark.version)
print("Spark Application ID:",
      spark.sparkContext.applicationId)
print("Spark Master:",
      spark.sparkContext.master)


# ------------------------------------------------------------
# 4. CREATE OUTPUT DIRECTORY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("4. CREATE MODEL OUTPUT DIRECTORY")
print("=" * 70)

OUTPUT_DIR = "/tmp/pyspark-model-output"

MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "pyspark_random_forest_model"
)

METADATA_PATH = os.path.join(
    OUTPUT_DIR,
    "model_metadata.json"
)

RESULTS_PATH = os.path.join(
    OUTPUT_DIR,
    "execution_results.json"
)

CONFUSION_MATRIX_PATH = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.csv"
)

PREDICTIONS_PATH = os.path.join(
    OUTPUT_DIR,
    "predictions.csv"
)

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Output Directory:", OUTPUT_DIR)


# ------------------------------------------------------------
# 5. CREATE SYNTHETIC IRIS-LIKE DATASET
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("5. DATASET CREATION")
print("=" * 70)

random.seed(42)

feature_names = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

class_names = [
    "setosa",
    "versicolor",
    "virginica"
]

# Approximate feature distributions for three classes.
# This is synthetic data, not the original Iris dataset.

class_parameters = [
    {
        "means": [5.0, 3.4, 1.5, 0.2],
        "std":   [0.25, 0.20, 0.15, 0.08]
    },
    {
        "means": [5.9, 2.8, 4.3, 1.3],
        "std":   [0.35, 0.25, 0.35, 0.15]
    },
    {
        "means": [6.5, 3.0, 5.5, 2.0],
        "std":   [0.35, 0.25, 0.35, 0.20]
    }
]

records = []

for class_index, params in enumerate(class_parameters):

    for _ in range(100):

        features = []

        for mean, std in zip(
            params["means"],
            params["std"]
        ):

            value = random.gauss(mean, std)

            features.append(float(value))

        records.append(
            tuple(features) + (float(class_index),)
        )

columns = feature_names + ["label"]

random.shuffle(records)

df = spark.createDataFrame(
    records,
    columns
)

print("Dataset Created Successfully")
print("Dataset Name: Synthetic Iris-like Dataset")
print("Total Samples:", df.count())
print("Total Features:", len(feature_names))
print("Target Classes:", class_names)

print("\nDataset Preview:")
df.show(10, truncate=False)


# ------------------------------------------------------------
# 6. DATASET VALIDATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("6. DATASET VALIDATION")
print("=" * 70)

print("Dataset Schema:")
df.printSchema()

print("\nDataset Statistics:")
df.describe().show()

print("\nClass Distribution:")

df.groupBy("label") \
    .count() \
    .orderBy("label") \
    .show()

print("\nChecking Null Values:")

for column_name in df.columns:

    null_count = df.filter(
        df[column_name].isNull()
    ).count()

    print(column_name, ":", null_count)


# ------------------------------------------------------------
# 7. FEATURE ENGINEERING
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("7. FEATURE ENGINEERING")
print("=" * 70)

assembler = VectorAssembler(
    inputCols=feature_names,
    outputCol="features"
)

print("Input Features:", feature_names)
print("Output Feature Column: features")
print("Feature Engineering: SUCCESS")


# ------------------------------------------------------------
# 8. TRAIN TEST SPLIT
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("8. TRAIN TEST SPLIT")
print("=" * 70)

training_data, testing_data = df.randomSplit(
    [0.80, 0.20],
    seed=42
)

training_count = training_data.count()
testing_count = testing_data.count()

print("Training Samples:", training_count)
print("Testing Samples:", testing_count)


# ------------------------------------------------------------
# 9. RANDOM FOREST MODEL CONFIGURATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("9. MODEL CONFIGURATION")
print("=" * 70)

rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    predictionCol="prediction",
    numTrees=100,
    maxDepth=5,
    seed=42
)

print("Algorithm: Random Forest Classifier")
print("Framework: PySpark MLlib")
print("Number of Trees: 100")
print("Maximum Depth: 5")
print("Random Seed: 42")


# ------------------------------------------------------------
# 10. MODEL TRAINING
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("10. MODEL TRAINING")
print("=" * 70)

pipeline = Pipeline(
    stages=[
        assembler,
        rf
    ]
)

model = pipeline.fit(training_data)

print("Model Training Completed Successfully!")


# ------------------------------------------------------------
# 11. MODEL PREDICTION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("11. MODEL PREDICTION")
print("=" * 70)

predictions = model.transform(testing_data)

predictions.select(
    "label",
    "prediction",
    "probability"
).show(20, truncate=False)


# ------------------------------------------------------------
# 12. MODEL EVALUATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("12. MODEL EVALUATION")
print("=" * 70)

def evaluate_model(metric_name):

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName=metric_name
    )

    return evaluator.evaluate(predictions)


accuracy = evaluate_model("accuracy")

precision = evaluate_model("weightedPrecision")

recall = evaluate_model("weightedRecall")

f1_score = evaluate_model("f1")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Weighted Precision:", round(precision, 4))
print("Weighted Recall:", round(recall, 4))
print("F1 Score:", round(f1_score, 4))


# ------------------------------------------------------------
# 13. CONFUSION MATRIX
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("13. CONFUSION MATRIX")
print("=" * 70)

confusion_rows = (
    predictions
    .groupBy("label", "prediction")
    .count()
    .orderBy("label", "prediction")
    .collect()
)

matrix = [
    [0 for _ in class_names]
    for _ in class_names
]

for row in confusion_rows:

    actual = int(row["label"])

    predicted = int(row["prediction"])

    matrix[actual][predicted] = int(row["count"])

print("Actual vs Predicted:")

for i, class_name in enumerate(class_names):

    print(class_name, matrix[i])

with open(
    CONFUSION_MATRIX_PATH,
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        ["Actual/Predicted"] + class_names
    )

    for i, class_name in enumerate(class_names):

        writer.writerow(
            [class_name] + matrix[i]
        )

print("Confusion Matrix Saved:", CONFUSION_MATRIX_PATH)


# ------------------------------------------------------------
# 14. SAVE PREDICTIONS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("14. SAVE PREDICTIONS")
print("=" * 70)

prediction_rows = predictions.select(
    "label",
    "prediction"
).collect()

with open(
    PREDICTIONS_PATH,
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "actual_label",
        "predicted_label"
    ])

    for row in prediction_rows:

        writer.writerow([
            int(row["label"]),
            int(row["prediction"])
        ])

print("Predictions Saved:", PREDICTIONS_PATH)


# ------------------------------------------------------------
# 15. SAVE TRAINED MODEL
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("15. SAVE TRAINED MODEL")
print("=" * 70)

model.write().overwrite().save(MODEL_PATH)

print("Model Saved Successfully!")
print("Model Location:", MODEL_PATH)


# ------------------------------------------------------------
# 16. SAVE MODEL METADATA
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("16. SAVE MODEL METADATA")
print("=" * 70)

metadata = {
    "model_name": "dairo-pyspark-random-forest",
    "algorithm": "RandomForestClassifier",
    "framework": "PySpark MLlib",
    "framework_version": pyspark.__version__,
    "spark_version": spark.version,
    "model_format": "Spark ML PipelineModel",
    "dataset": "Synthetic Iris-like Dataset",
    "dataset_type": "Synthetic",
    "total_samples": len(records),
    "training_samples": training_count,
    "testing_samples": testing_count,
    "features": feature_names,
    "classes": class_names,
    "num_trees": 100,
    "max_depth": 5,
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1_score),
    "created_at": datetime.now(timezone.utc).isoformat()
}

with open(METADATA_PATH, "w") as f:

    json.dump(metadata, f, indent=4)

print("Metadata Saved:", METADATA_PATH)


# ------------------------------------------------------------
# 17. LOAD SAVED MODEL
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("17. LOAD SAVED MODEL")
print("=" * 70)

loaded_model = PipelineModel.load(MODEL_PATH)

print("Saved Model Loaded Successfully!")


# ------------------------------------------------------------
# 18. VALIDATE SAVED MODEL PREDICTION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("18. SAVED MODEL VALIDATION")
print("=" * 70)

sample = spark.createDataFrame(
    [
        (5.1, 3.5, 1.4, 0.2)
    ],
    feature_names
)

sample_prediction = loaded_model.transform(sample)

result = sample_prediction.select(
    "prediction",
    "probability"
).first()

predicted_class_index = int(result["prediction"])

predicted_class = class_names[predicted_class_index]

print("Input Sample:", sample.first())
print("Predicted Class:", predicted_class)
print("Prediction Index:", predicted_class_index)
print("Prediction Probability:", result["probability"])
print("Saved Model Validation: SUCCESS")


# ------------------------------------------------------------
# 19. SAVE EXECUTION RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("19. SAVE EXECUTION RESULTS")
print("=" * 70)

execution_results = {
    "status": "SUCCESS",
    "model_name": "dairo-pyspark-random-forest",
    "algorithm": "RandomForestClassifier",
    "framework": "PySpark",
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1_score),
    "predicted_sample": predicted_class,
    "model_path": MODEL_PATH,
    "training_samples": training_count,
    "testing_samples": testing_count,
    "model_validation": "SUCCESS",
    "s3_upload": "SKIPPED",
    "created_at": datetime.now(timezone.utc).isoformat()
}

with open(RESULTS_PATH, "w") as f:

    json.dump(execution_results, f, indent=4)

print("Execution Results Saved:", RESULTS_PATH)


# ------------------------------------------------------------
# 20. LOCAL ARTIFACT VALIDATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("20. LOCAL ARTIFACT VALIDATION")
print("=" * 70)

expected_files = [
    METADATA_PATH,
    RESULTS_PATH,
    CONFUSION_MATRIX_PATH,
    PREDICTIONS_PATH
]

for file_path in expected_files:

    if not os.path.isfile(file_path):

        raise FileNotFoundError(
            f"Missing artifact: {file_path}"
        )

    print(
        "Verified:",
        file_path,
        "| Size:",
        os.path.getsize(file_path),
        "bytes"
    )

if not os.path.isdir(MODEL_PATH):

    raise FileNotFoundError(
        "Saved Spark model directory not found."
    )

model_files = []

for root, dirs, files in os.walk(MODEL_PATH):

    for file_name in files:

        model_files.append(
            os.path.join(root, file_name)
        )

if not model_files:

    raise RuntimeError(
        "Saved Spark model directory is empty."
    )

print("Spark Model Files:", len(model_files))

print("\nLocal Artifact Validation: SUCCESS")


# ------------------------------------------------------------
# 21. FINAL EXECUTION SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DAIRO MLOPS PYSPARK EXECUTION SUMMARY")
print("=" * 70)

print("Environment Validation: SUCCESS")
print("Spark Initialization: SUCCESS")
print("Dataset Creation: SUCCESS")
print("Dataset Validation: SUCCESS")
print("Feature Engineering: SUCCESS")
print("Train/Test Split: SUCCESS")
print("Model Training: SUCCESS")
print("Model Prediction: SUCCESS")
print("Model Evaluation: SUCCESS")
print("Confusion Matrix: SUCCESS")
print("Predictions Saving: SUCCESS")
print("Model Saving: SUCCESS")
print("Model Loading: SUCCESS")
print("Saved Model Prediction: SUCCESS")
print("Metadata Generation: SUCCESS")
print("Execution Results: SUCCESS")
print("Local Artifact Validation: SUCCESS")

print("S3 Upload: SKIPPED")

print("\nModel Accuracy:",
      round(accuracy * 100, 2), "%")

print("\nModel Output Directory:", OUTPUT_DIR)

print("\nGenerated Artifacts:")

print("- PySpark Random Forest Model")
print("- Model Metadata JSON")
print("- Execution Results JSON")
print("- Confusion Matrix CSV")
print("- Predictions CSV")

print("\n" + "=" * 70)
print("END-TO-END PYSPARK EXECUTION COMPLETED")
print("=" * 70)

print(
    "\nNote: Model artifacts are saved and validated locally. "
    "S3 upload is excluded. "
    "DAIRO model registration and endpoint deployment "
    "are separate platform operations."
)


# ------------------------------------------------------------
# 22. STOP SPARK SESSION
# ------------------------------------------------------------

spark.stop()

print("\nSpark Session Stopped Successfully.")
print("NOTEBOOK EXECUTION FINISHED.")
