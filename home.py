import os
import json
import numpy as np
import tensorflow as tf
import dairo

from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==================================================
# 1. CONFIGURATION
# ==================================================

np.random.seed(42)
tf.random.set_seed(42)

OUTPUT_DIR = "/tmp/model-output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

WINDOW_SIZE = 7
EPOCHS = 50
BATCH_SIZE = 16

print("TensorFlow version:", tf.__version__)
print("DAIRO SDK imported successfully")

# ==================================================
# 2. GENERATE RETAIL SALES DATA
# ==================================================

days = 500
day = np.arange(days)

sales = (
    200
    + 30 * np.sin(2 * np.pi * day / 7)
    + 0.15 * day
    + np.random.normal(0, 10, days)
).astype(np.float32)

print("Total sales records:", len(sales))
print("Sample sales:", sales[:10])

# ==================================================
# 3. PREPARE DATASET
# Previous 7 days -> Predict next day
# ==================================================

X = []
y = []

for i in range(WINDOW_SIZE, len(sales)):
    X.append(sales[i-WINDOW_SIZE:i])
    y.append(sales[i])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

# Chronological train/test split
split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# Normalize using training data only
x_mean = float(X_train.mean())
x_std = float(X_train.std())
y_mean = float(y_train.mean())
y_std = float(y_train.std())

X_train_scaled = (X_train - x_mean) / x_std
X_test_scaled = (X_test - x_mean) / x_std
y_train_scaled = (y_train - y_mean) / y_std

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==================================================
# 4. BUILD TENSORFLOW MODEL
# ==================================================

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(WINDOW_SIZE,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()

# ==================================================
# 5. TRAIN MODEL
# ==================================================

history = model.fit(
    X_train_scaled,
    y_train_scaled,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    verbose=1
)

print("Training completed successfully.")

# ==================================================
# 6. EVALUATE MODEL
# ==================================================

predictions_scaled = model.predict(
    X_test_scaled,
    verbose=0
)

# Convert predictions back to original sales values
predictions = predictions_scaled.flatten() * y_std + y_mean

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\nModel Evaluation")
print("----------------")
print("MAE:", round(float(mae), 2))
print("RMSE:", round(float(rmse), 2))

# ==================================================
# 7. SAVE TENSORFLOW MODEL
# ==================================================

MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "sales_forecasting_model.keras"
)

model.save(MODEL_PATH)

print("Model saved:", MODEL_PATH)

# ==================================================
# 8. SAVE PREPROCESSING INFORMATION
# ==================================================

preprocessing = {
    "window_size": WINDOW_SIZE,
    "x_mean": x_mean,
    "x_std": x_std,
    "y_mean": y_mean,
    "y_std": y_std
}

with open(
    os.path.join(OUTPUT_DIR, "preprocessing.json"), "w"
) as f:
    json.dump(preprocessing, f, indent=4)

# ==================================================
# 9. SAVE MODEL METRICS
# ==================================================

metrics = {
    "framework": "TensorFlow",
    "use_case": "Retail Sales Forecasting",
    "mae": float(mae),
    "rmse": float(rmse),
    "epochs": EPOCHS,
    "training_samples": len(X_train),
    "testing_samples": len(X_test)
}

with open(
    os.path.join(OUTPUT_DIR, "metrics.json"), "w"
) as f:
    json.dump(metrics, f, indent=4)

print("Metrics saved successfully.")

# ==================================================
# 10. TEST MODEL PREDICTION
# ==================================================

last_7_days = np.array(
    [[210, 225, 230, 220, 240, 250, 235]],
    dtype=np.float32
)

last_7_days_scaled = (last_7_days - x_mean) / x_std

predicted_scaled = model.predict(
    last_7_days_scaled,
    verbose=0
)

predicted_sales = (
    predicted_scaled[0][0] * y_std + y_mean
)

print("\nPrediction Result")
print("-----------------")
print("Previous 7 days sales:", last_7_days[0].tolist())
print("Predicted next day sales:", round(float(predicted_sales), 2))

# ==================================================
# 11. UPLOAD MODEL TO DAIRO
# ==================================================

print("\nUploading model artifacts to DAIRO...")

dairo.save_model(OUTPUT_DIR)

print("Model artifacts uploaded to DAIRO successfully.")

# ==================================================
# 12. DISPLAY OUTPUT FILES
# ==================================================

print("\nGenerated Model Files:")

for file in os.listdir(OUTPUT_DIR):
    print(file)

print("\nTensorFlow training pipeline completed.")
