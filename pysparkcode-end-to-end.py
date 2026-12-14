# ============================================================
# DAIRO MLOPS - PYSPARK END-TO-END JUPYTER NOTEBOOK
# Model Training, Evaluation, Saving and Validation
# S3 Upload Excluded (No Internet / boto3 Unavailable)
# ============================================================

import os
import sys
import json
import platform
import importlib.util
import csv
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
    "sklearn",
    "numpy"
]

for package in required_packages:
    if importlib.util.find_spec(package) is None:
        raise ImportError(
            f"Required package missing: {package}"
        )

import numpy as np

from sklearn.datasets import load_iris

from pyspark.sql import SparkSession

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml import PipelineModel

import pyspark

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
    .appName("DAIRO-PySpark-Iris-Training")
    .getOrCreate()
)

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
    "pyspark_iris_random_forest"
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

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Output Directory:", OUTPUT_DIR)


# ------------------------------------------------------------
# 5. LOAD IRIS DATASET
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("5. DATASET LOADING")
print("=" * 70)

iris = load_iris()

feature_names = list(iris.feature_names)
class_names = iris.target_names.tolist()

print("Dataset: Iris")
print("Total Samples:", len(iris.data))
print("Total Features:", len(feature_names))
print("Target Classes:", class_names)

records = []

for features, target in zip(iris.data, iris.target):
    records.append(
        tuple(float(x) for x in features)
        + (float(target),)
    )

columns = feature_names + ["label"]

df = spark.createDataFrame(records, columns)

print("\nDataset Preview:")
df.show(5, truncate=False)

print("Total Records:", df.count())


# ------------------------------------------------------------
# 6. DATASET VALIDATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("6. DATASET VALIDATION")
print("=" * 70)

print("Dataset Schema:")
df.printSchema()

print("Dataset Statistics:")
df.describe().show()

print("Class Distribution:")
df.groupBy("label").count().orderBy("label").show()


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
# 9. RANDOM FOREST CLASSIFIER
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

print("Algorithm: PySpark Random Forest")
print("Number of Trees: 100")
print("Maximum Depth: 5")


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
).show(10, truncate=False)


# ------------------------------------------------------------
# 12. MODEL EVALUATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("12. MODEL EVALUATION")
print("=" * 70)

evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

precision_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="weightedPrecision"
)

recall_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="weightedRecall"
)

f1_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

precision = precision_evaluator.evaluate(predictions)
recall = recall_evaluator.evaluate(predictions)
f1_score = f1_evaluator.evaluate(predictions)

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

with open(CONFUSION_MATRIX_PATH, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow(
        ["Actual/Predicted"] + class_names
    )

    for i, class_name in enumerate(class_names):
        writer.writerow(
            [class_name] + matrix[i]
        )

print("Confusion Matrix Saved:",
      CONFUSION_MATRIX_PATH)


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

with open(PREDICTIONS_PATH, "w", newline="") as f:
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
    "model_name": "dairo-pyspark-iris-model",
    "algorithm": "RandomForestClassifier",
    "framework": "PySpark",
    "framework_version": pyspark.__version__,
    "spark_version": spark.version,
    "model_format": "Spark ML PipelineModel",
    "dataset": "Iris",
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
print("Saved Model Validation: SUCCESS")


# ------------------------------------------------------------
# 19. SAVE EXECUTION RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("19. SAVE EXECUTION RESULTS")
print("=" * 70)

execution_results = {
    "status": "SUCCESS",
    "model_name": "dairo-pyspark-iris-model",
    "framework": "PySpark",
    "accuracy": float(accuracy),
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
    raise RuntimeError("Saved Spark model directory is empty.")

print("Spark Model Files:", len(model_files))

for path in model_files:
    print("Model Artifact:", path)

print("\nLocal Artifact Validation: SUCCESS")


# ------------------------------------------------------------
# 21. FINAL EXECUTION SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DAIRO MLOPS PYSPARK EXECUTION SUMMARY")
print("=" * 70)

print("Environment Validation: SUCCESS")
print("Spark Initialization: SUCCESS")
print("Dataset Loading: SUCCESS")
print("Feature Engineering: SUCCESS")
print("Train/Test Split: SUCCESS")
print("Model Training: SUCCESS")
print("Model Prediction: SUCCESS")
print("Model Evaluation: SUCCESS")
print("Confusion Matrix Generation: SUCCESS")
print("Model Saving: SUCCESS")
print("Model Loading: SUCCESS")
print("Saved Model Prediction: SUCCESS")
print("Metadata Generation: SUCCESS")
print("Execution Results: SUCCESS")
print("Local Artifact Validation: SUCCESS")

print("S3 Upload: SKIPPED - boto3 unavailable")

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
    "S3 upload is skipped because boto3 is unavailable "
    "and the notebook has no internet connectivity. "
    "DAIRO Training Job creation, model registration "
    "and endpoint deployment are separate platform operations."
)
