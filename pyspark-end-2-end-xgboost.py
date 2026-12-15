# ============================================================
# DAIRO MLOPS - PYSPARK END-TO-END PROJECT
# CUSTOMER SEGMENTATION USING K-MEANS
#
# Execution Image : XGBoost
# Framework       : PySpark 4.2.0
# Algorithm       : K-Means (K=3)
# Python          : 3.12 / 3.13 (subject to image support)
# Java            : Java 17+
# S3 Upload       : boto3
#
# IMPORTANT:
# - Runs PySpark K-Means inside the XGBoost image.
# - Does not train an XGBoost model.
# - Does not use Spark S3A.
# - Saves artifacts locally first.
# - Uploads artifacts to S3 using boto3.
# - Requires Java, PySpark, NumPy and boto3.
# ============================================================

import os
import sys
import json
import random
import platform
import shutil
import re
import subprocess
import traceback

from pathlib import Path
from datetime import datetime

# ============================================================
# 1. CONFIGURATION
# ============================================================

S3_BUCKET = "velero-backup-aws-dha"

S3_PREFIX = (
    "dairo-qa/896273f9-6e5d-4d58-9258-1f9613d04c18/"
    "pyspark-endtoend-xgboost/"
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
print("Execution Image: XGBoost")
print("=" * 70)

print("Python version:", sys.version)
print("Platform:", platform.platform())
print("Python executable:", sys.executable)
print("S3 destination:", S3_OUTPUT_PATH)


# ============================================================
# 2. PACKAGE VALIDATION
# ============================================================

print("\nSTEP 1: Checking required packages")

try:
    import numpy
    import boto3
    import pyspark

    from botocore.exceptions import ClientError, NoCredentialsError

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

    print("NumPy:", numpy.__version__)
    print("Boto3:", boto3.__version__)
    print("PySpark:", pyspark.__version__)

except Exception as error:
    raise RuntimeError(
        "Required package import failed. "
        "Check PySpark, NumPy and boto3 availability in the XGBoost image. "
        + str(error)
    )

if pyspark.__version__ != "4.2.0":
    raise RuntimeError(
        f"Expected PySpark 4.2.0, found {pyspark.__version__}. "
        "Install or select a compatible image with PySpark 4.2.0."
    )

# XGBoost is optional for this K-Means project.
try:
    import xgboost
    xgboost_version = xgboost.__version__
    print("XGBoost:", xgboost_version)
except ImportError:
    xgboost_version = None
    print("XGBoost package: Not detected (not required for K-Means)")

print("Package validation: SUCCESS")


# ============================================================
# 3. JAVA VALIDATION
# ============================================================

print("\nSTEP 2: Checking Java runtime")

java_home = os.environ.get("JAVA_HOME")
java_executable = None

if java_home:
    candidate = os.path.join(java_home, "bin", "java")

    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        java_executable = candidate
        print("Existing JAVA_HOME is valid:", java_home)
    else:
        print("Existing JAVA_HOME is invalid:", java_home)

if java_executable is None:

    java_path = shutil.which("java")

    if java_path:

        java_executable = str(Path(java_path).resolve())
        java_home = str(Path(java_executable).parent.parent)

        if not os.path.isfile(
            os.path.join(java_home, "bin", "java")
        ):
            raise RuntimeError("Unable to determine JAVA_HOME.")

        os.environ["JAVA_HOME"] = java_home

        os.environ["PATH"] = (
            os.path.join(java_home, "bin")
            + os.pathsep
            + os.environ.get("PATH", "")
        )

        print("JAVA_HOME configured:", java_home)

    else:
        raise RuntimeError(
            "Java not found in XGBoost worker image. "
            "Java 17 or newer must be installed in the container."
        )

print("Java executable:", java_executable)
print("JAVA_HOME:", os.environ["JAVA_HOME"])

java_result = subprocess.run(
    [java_executable, "-version"],
    capture_output=True,
    text=True
)

java_output = (
    java_result.stderr + "\n" + java_result.stdout
).strip()

print(java_output)

if java_result.returncode != 0:
    raise RuntimeError("Java validation failed.")

version_match = re.search(
    r'version\s+"(\d+)',
    java_output,
    re.IGNORECASE
)

if not version_match:
    version_match = re.search(
        r'openjdk\s+(\d+)',
        java_output,
        re.IGNORECASE
    )

if not version_match:
    raise RuntimeError("Unable to identify Java version.")

java_major = int(version_match.group(1))

print("Java major version:", java_major)

if java_major < 17:
    raise RuntimeError(
        f"Java 17 or newer required. Found Java {java_major}."
    )

print("Java validation: SUCCESS")


# ============================================================
# 4. AWS CREDENTIAL AND S3 CONNECTIVITY VALIDATION
# ============================================================

print("\nSTEP 3: Checking AWS S3 connectivity")

aws_session = boto3.Session()

aws_credentials = aws_session.get_credentials()

if aws_credentials is None:
    raise RuntimeError(
        "AWS credentials not found in the worker container."
    )

s3_client = aws_session.client("s3")

try:
    s3_client.head_bucket(Bucket=S3_BUCKET)

    print("AWS credentials: Available")
    print("S3 bucket access: SUCCESS")
    print("Bucket:", S3_BUCKET)

except Exception as error:
    raise RuntimeError(
        "Unable to access S3 bucket. Check IAM permissions. "
        + str(error)
    )


# ============================================================
# 5. CREATE SPARK SESSION
# ============================================================

print("\nSTEP 4: Initializing Spark")

spark = (
    SparkSession.builder
    .appName("DAIRO-XGBoost-Image-KMeans-Project")
    .config("spark.driver.host", "127.0.0.1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("Spark version:", spark.version)
print("Spark application:", spark.sparkContext.appName)
print("Spark master:", spark.sparkContext.master)

print("Spark initialization: SUCCESS")


# ============================================================
# 6. GENERATE CUSTOMER DATASET
# ============================================================

print("\nSTEP 5: Generating synthetic customer dataset")

random.seed(RANDOM_SEED)

customers = []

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
# 7. DATASET VALIDATION
# ============================================================

print("\nSTEP 6: Dataset validation")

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

if total_customers == 0:
    raise ValueError("Dataset is empty.")

print("Dataset validation: SUCCESS")


# ============================================================
# 8. FEATURE ENGINEERING
# ============================================================

print("\nSTEP 7: Feature engineering")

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
# 9. FEATURE SCALING
# ============================================================

print("\nSTEP 8: Feature scaling")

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
# 10. K-MEANS MODEL TRAINING
# ============================================================

print("\nSTEP 9: Training K-Means model")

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

print("K-Means training: SUCCESS")
print("Number of clusters:", kmeans_model.getK())

print("Cluster centers:")

for index, center in enumerate(kmeans_model.clusterCenters()):
    print(f"Cluster {index}: {center}")


# ============================================================
# 11. CUSTOMER PREDICTIONS
# ============================================================

print("\nSTEP 10: Generating customer predictions")

predictions_df = kmeans_model.transform(scaled_df)

predictions_df.select(
    "customer_id",
    "age",
    "annual_income",
    "spending_score",
    "prediction"
).show(20, truncate=False)

print("Customer predictions: SUCCESS")


# ============================================================
# 12. CLUSTER ANALYSIS AND SEGMENT LABELS
# ============================================================

print("\nSTEP 11: Customer cluster analysis")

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

if len(cluster_rows) != K_VALUE:
    raise RuntimeError(
        f"Expected {K_VALUE} populated clusters, "
        f"found {len(cluster_rows)}."
    )

spending_order = sorted(
    cluster_rows,
    key=lambda row: row["average_spending_score"]
)

segment_labels = {
    spending_order[0]["prediction"]: "Low Spending",
    spending_order[1]["prediction"]: "Medium Spending",
    spending_order[2]["prediction"]: "High Spending"
}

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

print("Final customer segmentation:")

final_predictions_df.select(
    "customer_id",
    "age",
    "annual_income",
    "spending_score",
    "prediction",
    "customer_segment"
).show(20, truncate=False)


# ============================================================
# 13. MODEL EVALUATION
# ============================================================

print("\nSTEP 12: Evaluating model")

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
# 14. SAVE ORIGINAL DATASET LOCALLY
# ============================================================

print("\nSTEP 13: Saving original dataset")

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
# 15. SAVE CUSTOMER PREDICTIONS
# ============================================================

print("\nSTEP 14: Saving customer predictions")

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
# 16. SAVE CLUSTER SUMMARY
# ============================================================

print("\nSTEP 15: Saving cluster summary")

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
# 17. SAVE TRAINED MODELS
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
# 18. CREATE TRAINING METADATA
# ============================================================

print("\nSTEP 17: Creating training metadata")

training_summary = {
    "project": "DAIRO PySpark K-Means Customer Segmentation",
    "execution_image": "XGBoost",
    "algorithm": "K-Means",
    "k_value": K_VALUE,
    "total_customers": total_customers,
    "features": feature_columns,
    "silhouette_score": float(silhouette_score),
    "spark_version": spark.version,
    "pyspark_version": pyspark.__version__,
    "numpy_version": numpy.__version__,
    "boto3_version": boto3.__version__,
    "xgboost_version": xgboost_version,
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
# 19. UPLOAD ALL ARTIFACTS TO S3 USING BOTO3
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

if not uploaded_files:
    raise RuntimeError("No local artifacts found for S3 upload.")

print("S3 upload completed.")
print("Uploaded file count:", len(uploaded_files))


# ============================================================
# 20. VERIFY S3 UPLOAD
# ============================================================

print("\nSTEP 19: Verifying uploaded S3 artifacts")

paginator = s3_client.get_paginator("list_objects_v2")

s3_objects = []

for page in paginator.paginate(
    Bucket=S3_BUCKET,
    Prefix=S3_PREFIX
):
    s3_objects.extend(page.get("Contents", []))

uploaded_key_set = set(uploaded_files)

verified_objects = [
    item for item in s3_objects
    if item["Key"] in uploaded_key_set
]

if len(verified_objects) != len(uploaded_files):
    raise RuntimeError(
        "S3 verification failed. "
        f"Uploaded: {len(uploaded_files)}, "
        f"Verified: {len(verified_objects)}"
    )

print("\nVerified S3 files:")

for item in verified_objects:

    print(
        item["Key"],
        "| Size:",
        item["Size"],
        "bytes"
    )

print("S3 upload verification: SUCCESS")
print("Verified object count:", len(verified_objects))


# ============================================================
# 21. RELOAD SAVED MODELS
# ============================================================

print("\nSTEP 20: Reloading saved models")

loaded_scaler = StandardScalerModel.load(
    SCALER_MODEL_PATH
)

loaded_kmeans = KMeansModel.load(
    KMEANS_MODEL_PATH
)

print("Scaler model reload: SUCCESS")
print("K-Means model reload: SUCCESS")


# ============================================================
# 22. TEST NEW CUSTOMER RECORDS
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

print("New customer prediction test: SUCCESS")


# ============================================================
# 23. FINAL PROJECT STATUS
# ============================================================

print("\n" + "=" * 70)
print("DAIRO PYSPARK K-MEANS PROJECT COMPLETED")
print("=" * 70)

print("Execution image          : XGBoost")
print("Package validation       : SUCCESS")
print("Java validation          : SUCCESS")
print("AWS credentials          : SUCCESS")
print("S3 connectivity          : SUCCESS")
print("Spark initialization     : SUCCESS")
print("Dataset generation       : SUCCESS")
print("Dataset validation       : SUCCESS")
print("Feature engineering      : SUCCESS")
print("Feature scaling          : SUCCESS")
print("K-Means model training   : SUCCESS")
print("Customer predictions     : SUCCESS")
print("Model evaluation         : SUCCESS")
print("Local dataset saving     : SUCCESS")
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
# 24. STOP SPARK SESSION
# ============================================================

spark.stop()

print("Spark session stopped successfully.")
print("DAIRO MLOPS PROJECT FINISHED SUCCESSFULLY.")
