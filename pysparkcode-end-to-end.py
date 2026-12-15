
# ============================================================
# DAIRO MLOPS - PYSPARK END-TO-END PROJECT
# CUSTOMER SEGMENTATION USING K-MEANS
#
# Python       : Compatible runtime (3.12/3.13 subject to support)
# PySpark      : 4.2.0
# Algorithm    : K-Means (K=3)
# S3 Upload    : boto3
# Java         : Validate and configure JAVA_HOME automatically
#
# NOTE:
# - Does not use Spark S3A.
# - Saves artifacts locally.
# - Uploads artifacts using boto3.
# - Java must already be installed in the worker container.
# ============================================================

import os
import sys
import json
import random
import platform
import shutil
import re
import subprocess

from pathlib import Path
from datetime import datetime

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

import pyspark

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg, udf
from pyspark.sql.types import StringType

from pyspark.ml.feature import (
    VectorAssembler,
    StandardScaler,
    StandardScalerModel
)

from pyspark.ml.clustering import (
    KMeans,
    KMeansModel
)

from pyspark.ml.evaluation import ClusteringEvaluator


# ============================================================
# 1. CONFIGURATION
# ============================================================

S3_BUCKET = "velero-backup-aws-dha"

S3_PREFIX = (
    "dairo-qa/896273f9-6e5d-4d58-9258-1f9613d04c18/"
    "pyspark-endtoend-dairo-ui/"
)

S3_OUTPUT_PATH = f"s3://{S3_BUCKET}/{S3_PREFIX}"

K_VALUE = 3
RANDOM_SEED = 42

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

LOCAL_BASE = f"/tmp/pyspark-endtoend-{TIMESTAMP}"

DATASET_DIR = os.path.join(LOCAL_BASE, "dataset")
PREDICTIONS_DIR = os.path.join(LOCAL_BASE, "predictions")
MODELS_DIR = os.path.join(LOCAL_BASE, "models")
METADATA_DIR = os.path.join(LOCAL_BASE, "metadata")

KMEANS_MODEL_PATH = os.path.join(MODELS_DIR, "kmeans_model")
SCALER_MODEL_PATH = os.path.join(MODELS_DIR, "scaler_model")

for directory in [
    DATASET_DIR,
    PREDICTIONS_DIR,
    MODELS_DIR,
    METADATA_DIR
]:
    os.makedirs(directory, exist_ok=True)

print("=" * 70)
print("DAIRO MLOPS - PYSPARK K-MEANS CUSTOMER SEGMENTATION")
print("=" * 70)

print("Python version:", sys.version)
print("Platform:", platform.platform())
print("PySpark version:", pyspark.__version__)
print("S3 destination:", S3_OUTPUT_PATH)


# ============================================================
# 2. CHECK PYSPARK
# ============================================================

print("\nSTEP 1: Checking PySpark")

if pyspark.__version__ != "4.2.0":
    raise RuntimeError(
        f"Expected PySpark 4.2.0, found {pyspark.__version__}"
    )

print("PySpark installation: SUCCESS")


# ============================================================
# 3. JAVA VALIDATION AND JAVA_HOME CONFIGURATION
# ============================================================

print("\nSTEP 2: Checking Java runtime")

java_home = os.environ.get("JAVA_HOME")
java_executable = None

# First check the configured JAVA_HOME
if java_home:
    candidate = os.path.join(java_home, "bin", "java")

    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        java_executable = candidate
        print("Existing JAVA_HOME is valid:", java_home)
    else:
        print("Existing JAVA_HOME is invalid:", java_home)

# If JAVA_HOME is missing or invalid, locate Java using PATH
if java_executable is None:

    java_path = shutil.which("java")

    if java_path:
        java_executable = str(Path(java_path).resolve())

        # Derive JAVA_HOME from the resolved Java executable
        java_home = str(Path(java_executable).parent.parent)

        if not os.path.isfile(
            os.path.join(java_home, "bin", "java")
        ):
            raise RuntimeError(
                "Java executable was found, but JAVA_HOME "
                "could not be determined correctly."
            )

        os.environ["JAVA_HOME"] = java_home

        # Add Java bin directory to PATH
        os.environ["PATH"] = (
            os.path.join(java_home, "bin")
            + os.pathsep
            + os.environ.get("PATH", "")
        )

        print("JAVA_HOME configured automatically:", java_home)

    else:
        raise RuntimeError(
            "\nJAVA RUNTIME NOT FOUND.\n"
            "Java is not available in the worker container.\n"
            "Please ask the DAIRO development team to install "
            "a Spark-compatible Java runtime and configure "
            "JAVA_HOME in the worker container."
        )

# Validate Java executable
print("Java executable:", java_executable)
print("JAVA_HOME:", os.environ.get("JAVA_HOME"))

java_result = subprocess.run(
    [java_executable, "-version"],
    capture_output=True,
    text=True
)

java_version_output = (
    java_result.stderr + "\n" + java_result.stdout
).strip()

print("Java version information:")
print(java_version_output)

if java_result.returncode != 0:
    raise RuntimeError("Java version validation failed.")

version_match = re.search(
    r'version\s+"(\d+)|openjdk\s+(\d+)|java\s+(\d+)',
    java_version_output,
    re.IGNORECASE
)

if version_match:
    java_major = int(
        next(group for group in version_match.groups() if group)
    )

    print("Java major version:", java_major)

    if java_major < 17:
        raise RuntimeError(
            "Java 17 or newer is required for Spark 4.x. "
            f"Detected Java version: {java_major}"
        )
else:
    raise RuntimeError(
        "Unable to determine Java major version."
    )

print("Java runtime validation: SUCCESS")


# ============================================================
# 4. CHECK NUMPY AND REQUIRED PACKAGES
# ============================================================

print("\nSTEP 3: Checking required packages")

import numpy
import boto3

print("NumPy version:", numpy.__version__)
print("Boto3 version:", boto3.__version__)
print("PySpark version:", pyspark.__version__)

print("Required package validation: SUCCESS")


# ============================================================
# 5. CHECK AWS S3 CONNECTIVITY
# ============================================================

print("\nSTEP 4: Checking AWS S3 connectivity")

try:
    aws_session = boto3.Session()

    aws_credentials = aws_session.get_credentials()

    if aws_credentials is None:
        raise RuntimeError(
            "AWS credentials not found."
        )

    s3_client = aws_session.client("s3")

    s3_client.head_bucket(Bucket=S3_BUCKET)

    print("AWS credentials: Available")
    print("S3 bucket access: Successful")
    print("Bucket:", S3_BUCKET)

except Exception as error:
    raise RuntimeError(
        "S3 pre-check failed. Check IAM permissions. "
        + str(error)
    )


# ============================================================
# 6. CREATE SPARK SESSION
# ============================================================

print("\nSTEP 5: Starting Spark session")

spark = (
    SparkSession.builder
    .appName("DAIRO-KMeans-Customer-Segmentation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("Spark version:", spark.version)
print("Spark application:", spark.sparkContext.appName)

print("Spark session initialized successfully.")


# ============================================================
# 7. GENERATE SAMPLE CUSTOMER DATASET
# ============================================================

print("\nSTEP 6: Generating customer dataset")

random.seed(RANDOM_SEED)

customers = []

# Three illustrative synthetic customer profiles

for i in range(1, 301):

    if i <= 100:
        age = random.randint(20, 40)
        annual_income = random.randint(15000, 35000)
        spending_score = random.randint(10, 35)

    elif i <= 200:
        age = random.randint(25, 50)
        annual_income = random.randint(65000, 100000)
        spending_score = random.randint(65, 100)

    else:
        age = random.randint(30, 60)
        annual_income = random.randint(35000, 65000)
        spending_score = random.randint(35, 65)

    customers.append((
        i,
        age,
        annual_income,
        spending_score
    ))

customer_columns = [
    "customer_id",
    "age",
    "annual_income",
    "spending_score"
]

customer_df = spark.createDataFrame(
    customers,
    customer_columns
)

total_customers = customer_df.count()

print("Total customers:", total_customers)

customer_df.show(10, truncate=False)


# ============================================================
# 8. DATASET VALIDATION
# ============================================================

print("\nSTEP 7: Validating dataset")

customer_df.printSchema()

customer_df.describe(
    "age",
    "annual_income",
    "spending_score"
).show()

null_counts = {
    field: customer_df.filter(col(field).isNull()).count()
    for field in customer_columns
}

print("Null values:", null_counts)

if any(value > 0 for value in null_counts.values()):
    raise ValueError("Dataset contains null values.")

print("Dataset validation: SUCCESS")


# ============================================================
# 9. FEATURE ENGINEERING
# ============================================================

print("\nSTEP 8: Preparing customer features")

feature_columns = [
    "age",
    "annual_income",
    "spending_score"
]

assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="raw_features"
)

assembled_df = assembler.transform(customer_df)

assembled_df.select(
    "customer_id",
    "raw_features"
).show(5, truncate=False)

print("Feature engineering: SUCCESS")


# ============================================================
# 10. FEATURE SCALING
# ============================================================

print("\nSTEP 9: Scaling features")

scaler = StandardScaler(
    inputCol="raw_features",
    outputCol="features",
    withStd=True,
    withMean=True
)

scaler_model = scaler.fit(assembled_df)

scaled_df = scaler_model.transform(assembled_df)

scaled_df.select(
    "customer_id",
    "features"
).show(5, truncate=False)

print("Feature scaling: SUCCESS")


# ============================================================
# 11. TRAIN K-MEANS MODEL
# ============================================================

print("\nSTEP 10: Training K-Means model")

kmeans = KMeans(
    featuresCol="features",
    predictionCol="prediction",
    k=K_VALUE,
    seed=RANDOM_SEED,
    maxIter=100,
    tol=0.0001,
    initMode="k-means||"
)

kmeans_model = kmeans.fit(scaled_df)

print("K-Means training completed")

print("Number of clusters:", kmeans_model.getK())

print("Cluster centers:")

for index, center in enumerate(kmeans_model.clusterCenters()):
    print(f"Cluster {index}: {center}")


# ============================================================
# 12. GENERATE PREDICTIONS
# ============================================================

print("\nSTEP 11: Generating customer segments")

predictions_df = kmeans_model.transform(scaled_df)

predictions_df.select(
    "customer_id",
    "age",
    "annual_income",
    "spending_score",
    "prediction"
).show(20, truncate=False)

print("Predictions generated successfully.")


# ============================================================
# 13. CLUSTER ANALYSIS
# ============================================================

print("\nSTEP 12: Analyzing customer clusters")

cluster_summary = (
    predictions_df
    .groupBy("prediction")
    .agg(
        count("*").alias("customer_count"),
        avg("age").alias("average_age"),
        avg("annual_income").alias("average_income"),
        avg("spending_score").alias("average_spending_score")
    )
    .orderBy("prediction")
)

cluster_summary.show(truncate=False)

cluster_rows = cluster_summary.collect()

spending_order = sorted(
    cluster_rows,
    key=lambda row: row["average_spending_score"]
)

segment_labels = {}

if len(spending_order) == 3:

    segment_labels[spending_order[0]["prediction"]] = "Low Spending"
    segment_labels[spending_order[1]["prediction"]] = "Medium Spending"
    segment_labels[spending_order[2]["prediction"]] = "High Spending"

else:

    for row in spending_order:
        segment_labels[row["prediction"]] = (
            f"Segment {row['prediction']}"
        )

label_udf = udf(
    lambda cluster_id: segment_labels.get(
        cluster_id,
        "Unknown"
    ),
    StringType()
)

final_predictions_df = predictions_df.withColumn(
    "customer_segment",
    label_udf(col("prediction"))
)

print("Customer segment labels:")

final_predictions_df.select(
    "customer_id",
    "age",
    "annual_income",
    "spending_score",
    "prediction",
    "customer_segment"
).show(20, truncate=False)


# ============================================================
# 14. MODEL EVALUATION
# ============================================================

print("\nSTEP 13: Evaluating K-Means model")

evaluator = ClusteringEvaluator(
    featuresCol="features",
    predictionCol="prediction",
    metricName="silhouette",
    distanceMeasure="squaredEuclidean"
)

silhouette_score = evaluator.evaluate(predictions_df)

print("Silhouette score:", silhouette_score)

print(
    "A higher silhouette score generally indicates "
    "better-separated clusters."
)


# ============================================================
# 15. SAVE ORIGINAL DATASET LOCALLY
# ============================================================

print("\nSTEP 14: Saving original dataset")

dataset_output = os.path.join(
    DATASET_DIR,
    "customers.csv"
)

(
    customer_df
    .coalesce(1)
    .write
    .mode("overwrite")
    .option("header", True)
    .csv(dataset_output)
)

print("Dataset saved:", dataset_output)


# ============================================================
# 16. SAVE CUSTOMER PREDICTIONS LOCALLY
# ============================================================

print("\nSTEP 15: Saving customer predictions")

predictions_output = os.path.join(
    PREDICTIONS_DIR,
    "customer_segments.csv"
)

(
    final_predictions_df.select(
        "customer_id",
        "age",
        "annual_income",
        "spending_score",
        "prediction",
        "customer_segment"
    )
    .coalesce(1)
    .write
    .mode("overwrite")
    .option("header", True)
    .csv(predictions_output)
)

print("Predictions saved:", predictions_output)


# ============================================================
# 17. SAVE CLUSTER SUMMARY
# ============================================================

summary_output = os.path.join(
    PREDICTIONS_DIR,
    "cluster_summary.csv"
)

(
    cluster_summary
    .coalesce(1)
    .write
    .mode("overwrite")
    .option("header", True)
    .csv(summary_output)
)

print("Cluster summary saved:", summary_output)


# ============================================================
# 18. SAVE TRAINED MODELS LOCALLY
# ============================================================

print("\nSTEP 16: Saving trained models")

kmeans_model.write().overwrite().save(
    KMEANS_MODEL_PATH
)

scaler_model.write().overwrite().save(
    SCALER_MODEL_PATH
)

print("K-Means model saved:", KMEANS_MODEL_PATH)
print("Scaler model saved:", SCALER_MODEL_PATH)


# ============================================================
# 19. CREATE TRAINING SUMMARY JSON
# ============================================================

print("\nSTEP 17: Creating training metadata")

training_summary = {
    "project": "DAIRO PySpark K-Means Customer Segmentation",
    "algorithm": "K-Means",
    "k_value": K_VALUE,
    "total_customers": total_customers,
    "features": feature_columns,
    "silhouette_score": float(silhouette_score),
    "spark_version": spark.version,
    "pyspark_version": pyspark.__version__,
    "numpy_version": numpy.__version__,
    "python_version": platform.python_version(),
    "java_home": os.environ.get("JAVA_HOME"),
    "training_timestamp": TIMESTAMP,
    "s3_destination": S3_OUTPUT_PATH,
    "cluster_labels": {
        str(key): value
        for key, value in segment_labels.items()
    }
}

metadata_file = os.path.join(
    METADATA_DIR,
    "training_summary.json"
)

with open(metadata_file, "w") as file:
    json.dump(
        training_summary,
        file,
        indent=4
    )

print(json.dumps(training_summary, indent=4))


# ============================================================
# 20. UPLOAD ALL ARTIFACTS TO S3 USING BOTO3
# ============================================================

print("\nSTEP 18: Uploading artifacts to S3")

uploaded_files = []

for root, directories, files in os.walk(LOCAL_BASE):

    for filename in files:

        local_file_path = os.path.join(root, filename)

        relative_path = os.path.relpath(
            local_file_path,
            LOCAL_BASE
        )

        s3_key = (
            S3_PREFIX
            + relative_path.replace(os.sep, "/")
        )

        print("Uploading:", relative_path)

        s3_client.upload_file(
            local_file_path,
            S3_BUCKET,
            s3_key
        )

        uploaded_files.append(s3_key)

print("All files uploaded successfully.")
print("Number of uploaded files:", len(uploaded_files))


# ============================================================
# 21. VERIFY S3 UPLOAD
# ============================================================

print("\nSTEP 19: Verifying S3 files")

paginator = s3_client.get_paginator("list_objects_v2")

s3_objects = []

for page in paginator.paginate(
    Bucket=S3_BUCKET,
    Prefix=S3_PREFIX
):
    s3_objects.extend(page.get("Contents", []))

if not s3_objects:
    raise RuntimeError(
        "No objects found in S3 after upload."
    )

print("\nFiles available in S3:")

for item in s3_objects:

    print(
        item["Key"],
        "| Size:",
        item["Size"],
        "bytes"
    )

print("Verified S3 object count:", len(s3_objects))


# ============================================================
# 22. RELOAD SAVED MODELS LOCALLY
# ============================================================

print("\nSTEP 20: Reloading saved models")

loaded_scaler = StandardScalerModel.load(
    SCALER_MODEL_PATH
)

loaded_kmeans = KMeansModel.load(
    KMEANS_MODEL_PATH
)

print("Saved models loaded successfully.")


# ============================================================
# 23. TEST WITH NEW CUSTOMER RECORDS
# ============================================================

print("\nSTEP 21: Testing new customer predictions")

new_customers = [
    (901, 25, 25000, 20),
    (902, 35, 85000, 90),
    (903, 45, 50000, 50)
]

new_customer_df = spark.createDataFrame(
    new_customers,
    customer_columns
)

new_assembled_df = assembler.transform(
    new_customer_df
)

new_scaled_df = loaded_scaler.transform(
    new_assembled_df
)

new_predictions_df = loaded_kmeans.transform(
    new_scaled_df
)

new_final_df = new_predictions_df.withColumn(
    "customer_segment",
    label_udf(col("prediction"))
)

new_final_df.select(
    "customer_id",
    "age",
    "annual_income",
    "spending_score",
    "prediction",
    "customer_segment"
).show(truncate=False)


# ============================================================
# 24. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("DAIRO PYSPARK K-MEANS PROJECT COMPLETED")
print("=" * 70)

print("Package validation       : SUCCESS")
print("Java validation          : SUCCESS")
print("AWS credentials          : SUCCESS")
print("S3 connectivity          : SUCCESS")
print("Spark session            : SUCCESS")
print("Dataset generation       : SUCCESS")
print("Dataset validation       : SUCCESS")
print("Feature engineering      : SUCCESS")
print("Feature scaling          : SUCCESS")
print("K-Means training         : SUCCESS")
print("Customer predictions     : SUCCESS")
print("Model evaluation         : SUCCESS")
print("Local model saving       : SUCCESS")
print("S3 artifact upload       : SUCCESS")
print("S3 upload verification   : SUCCESS")
print("Model reload test        : SUCCESS")
print("New customer prediction  : SUCCESS")

print("\nS3 OUTPUT LOCATION:")
print(S3_OUTPUT_PATH)

print("\nLOCAL OUTPUT LOCATION:")
print(LOCAL_BASE)

print("\nTOTAL UPLOADED FILES:", len(uploaded_files))

print("=" * 70)


# ============================================================
# 25. STOP SPARK SESSION
# ============================================================

spark.stop()

print("Spark session stopped successfully.")
