
# ============================================================
# DAIRO MLOPS - PYSPARK END-TO-END PROJECT
# CUSTOMER SEGMENTATION USING K-MEANS
#
# Python       : 3.13 compatible
# PySpark      : 4.2.0
# Algorithm    : K-Means (K=3)
# S3 Upload    : boto3
#
# NOTE:
# This code does NOT use Spark S3A.
# It saves artifacts locally and uploads them using boto3.
# ============================================================

import os
import sys
import json
import random
import platform
import shutil
from datetime import datetime

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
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

print("=" * 65)
print("DAIRO MLOPS - PYSPARK K-MEANS CUSTOMER SEGMENTATION")
print("=" * 65)

print("Python version:", sys.version)
print("Platform:", platform.platform())
print("S3 destination:", S3_OUTPUT_PATH)


# ============================================================
# 2. CHECK PYSPARK
# ============================================================

print("\nSTEP 1: Checking PySpark")

try:
    import pyspark

    print("PySpark version:", pyspark.__version__)

except Exception as error:
    raise RuntimeError(
        f"PySpark is not available: {error}"
    )


# ============================================================
# 3. CHECK BOTO3 AND AWS CREDENTIALS
# ============================================================

print("\nSTEP 2: Checking AWS S3 connectivity")

try:
    aws_session = boto3.Session()
    aws_credentials = aws_session.get_credentials()

    if aws_credentials is None:
        raise RuntimeError(
            "AWS credentials not found. Configure an IAM role "
            "or AWS credentials for this notebook."
        )

    s3_client = aws_session.client("s3")

    # Check bucket access
    s3_client.head_bucket(Bucket=S3_BUCKET)

    print("AWS credentials: Available")
    print("S3 bucket access: Successful")
    print("Bucket:", S3_BUCKET)

except Exception as error:
    raise RuntimeError(
        "S3 pre-check failed. Check the notebook's AWS IAM role "
        "and S3 permissions. Details: " + str(error)
    )


# ============================================================
# 4. CREATE SPARK SESSION
# ============================================================

print("\nSTEP 3: Starting Spark session")

spark = (
    SparkSession.builder
    .appName("DAIRO-KMeans-Customer-Segmentation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("Spark version:", spark.version)
print("Spark application:", spark.sparkContext.appName)


# ============================================================
# 5. GENERATE SAMPLE CUSTOMER DATASET
# ============================================================

print("\nSTEP 4: Generating customer dataset")

random.seed(RANDOM_SEED)

customers = []

# Three sample customer profiles.
# These are illustrative synthetic data, not real customers.

for i in range(1, 301):

    if i <= 100:
        # Group A: Lower income, lower spending
        age = random.randint(20, 40)
        annual_income = random.randint(15000, 35000)
        spending_score = random.randint(10, 35)

    elif i <= 200:
        # Group B: Higher income, higher spending
        age = random.randint(25, 50)
        annual_income = random.randint(65000, 100000)
        spending_score = random.randint(65, 100)

    else:
        # Group C: Moderate income and spending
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

print("Total customers:", customer_df.count())

customer_df.show(10, truncate=False)


# ============================================================
# 6. DATASET VALIDATION
# ============================================================

print("\nSTEP 5: Validating dataset")

customer_df.printSchema()

print("Dataset statistics:")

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


# ============================================================
# 7. FEATURE ENGINEERING
# ============================================================

print("\nSTEP 6: Preparing customer features")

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

print("Feature vector created successfully")

assembled_df.select(
    "customer_id",
    "raw_features"
).show(5, truncate=False)


# ============================================================
# 8. FEATURE SCALING
# ============================================================

print("\nSTEP 7: Scaling features")

scaler = StandardScaler(
    inputCol="raw_features",
    outputCol="features",
    withStd=True,
    withMean=True
)

scaler_model = scaler.fit(assembled_df)

scaled_df = scaler_model.transform(assembled_df)

print("Feature scaling completed")

scaled_df.select(
    "customer_id",
    "features"
).show(5, truncate=False)


# ============================================================
# 9. TRAIN K-MEANS MODEL
# ============================================================

print("\nSTEP 8: Training K-Means model")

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
# 10. GENERATE PREDICTIONS
# ============================================================

print("\nSTEP 9: Generating customer segments")

predictions_df = kmeans_model.transform(scaled_df)

print("Predictions generated successfully")

predictions_df.select(
    "customer_id",
    "age",
    "annual_income",
    "spending_score",
    "prediction"
).show(20, truncate=False)


# ============================================================
# 11. CLUSTER ANALYSIS
# ============================================================

print("\nSTEP 10: Analyzing customer clusters")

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

# Create descriptive labels based on average spending.
# K-Means cluster IDs themselves have no fixed business meaning.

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

from pyspark.sql.functions import udf
from pyspark.sql.types import StringType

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
# 12. MODEL EVALUATION
# ============================================================

print("\nSTEP 11: Evaluating K-Means model")

evaluator = ClusteringEvaluator(
    featuresCol="features",
    predictionCol="prediction",
    metricName="silhouette",
    distanceMeasure="squaredEuclidean"
)

silhouette_score = evaluator.evaluate(predictions_df)

print("Silhouette score:", silhouette_score)

print(
    "Interpretation: A higher silhouette score generally "
    "indicates better-separated clusters."
)


# ============================================================
# 13. SAVE DATASET LOCALLY
# ============================================================

print("\nSTEP 12: Saving original dataset")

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
# 14. SAVE PREDICTIONS LOCALLY
# ============================================================

print("\nSTEP 13: Saving customer predictions")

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
# 15. SAVE CLUSTER SUMMARY LOCALLY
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
# 16. SAVE TRAINED MODELS LOCALLY
# ============================================================

print("\nSTEP 14: Saving trained models")

kmeans_model.write().overwrite().save(
    KMEANS_MODEL_PATH
)

scaler_model.write().overwrite().save(
    SCALER_MODEL_PATH
)

print("K-Means model saved:", KMEANS_MODEL_PATH)
print("Scaler model saved:", SCALER_MODEL_PATH)


# ============================================================
# 17. CREATE TRAINING SUMMARY JSON
# ============================================================

print("\nSTEP 15: Creating training metadata")

training_summary = {
    "project": "DAIRO PySpark K-Means Customer Segmentation",
    "algorithm": "K-Means",
    "k_value": K_VALUE,
    "total_customers": customer_df.count(),
    "features": feature_columns,
    "silhouette_score": float(silhouette_score),
    "spark_version": spark.version,
    "pyspark_version": pyspark.__version__,
    "python_version": platform.python_version(),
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
# 18. UPLOAD ALL FILES TO S3 USING BOTO3
# ============================================================

print("\nSTEP 16: Uploading artifacts to S3")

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

print("\nAll files uploaded successfully.")

print("Number of uploaded files:", len(uploaded_files))


# ============================================================
# 19. VERIFY S3 UPLOAD
# ============================================================

print("\nSTEP 17: Verifying S3 files")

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

print("\nVerified S3 object count:", len(s3_objects))


# ============================================================
# 20. RELOAD MODEL AND TEST PREDICTION LOCALLY
# ============================================================

print("\nSTEP 18: Reloading saved models locally")

from pyspark.ml.clustering import KMeansModel
from pyspark.ml.feature import StandardScalerModel

loaded_scaler = StandardScalerModel.load(
    SCALER_MODEL_PATH
)

loaded_kmeans = KMeansModel.load(
    KMEANS_MODEL_PATH
)

print("Saved models loaded successfully.")


# ============================================================
# 21. TEST WITH NEW CUSTOMER RECORDS
# ============================================================

print("\nSTEP 19: Testing new customer predictions")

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
# 22. FINAL STATUS
# ============================================================

print("\n" + "=" * 65)
print("DAIRO PYSPARK K-MEANS PROJECT COMPLETED")
print("=" * 65)

print("Dataset generation       : SUCCESS")
print("Feature engineering      : SUCCESS")
print("Feature scaling          : SUCCESS")
print("K-Means training         : SUCCESS")
print("Customer predictions     : SUCCESS")
print("Model evaluation         : SUCCESS")
print("Local model saving       : SUCCESS")
print("S3 artifact upload       : SUCCESS")
print("S3 upload verification   : SUCCESS")
print("Model reload test        : SUCCESS")

print("\nS3 OUTPUT LOCATION:")
print(S3_OUTPUT_PATH)

print("\nLOCAL OUTPUT LOCATION:")
print(LOCAL_BASE)

print("\nTotal uploaded files:", len(uploaded_files))

print("=" * 65)
