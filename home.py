
import os
import json
import numpy as np
import tensorflow as tf
import dairo

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------
# 1. Configuration
# --------------------------------

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/tmp/model-output")
MODEL_VERSION_DIR = os.path.join(OUTPUT_DIR, "1")

os.makedirs(MODEL_VERSION_DIR, exist_ok=True)

np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)

# --------------------------------
# 2. Generate House Price Dataset
# --------------------------------

samples = 1000

area = np.random.randint(500, 4000, samples)
bedrooms = np.random.randint(1, 6, samples)
bathrooms = np.random.randint(1, 5, samples)
age = np.random.randint(0, 40, samples)

# Generate sample house prices
price = (
    area * 3000
    + bedrooms * 500000
    + bathrooms * 300000
    - age * 20000
    + np.random.normal(0, 300000, samples)
)

price = np.maximum(price, 500000)

X = np.column_stack([
    area,
    bedrooms,
    bathrooms,
    age
]).astype(np.float32)

y = price.astype(np.float32)

print("Total dataset samples:", len(X))
print("Input features:", X.shape)
print("Target values:", y.shape)

# --------------------------------
# 3. Split Dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Normalize input features using training data
x_mean = X_train.mean(axis=0)
x_std = X_train.std(axis=0)

X_train_scaled = (X_train - x_mean) / x_std
X_test_scaled = (X_test - x_mean) / x_std

# Normalize target values
y_mean = float(y_train.mean())
y_std = float(y_train.std())

y_train_scaled = (y_train - y_mean) / y_std

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------
# 4. Define TensorFlow Model
# --------------------------------

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dense(32, activation="relu"),

    tf.keras.layers.Dense(16, activation="relu"),

    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# --------------------------------
# 5. Train Model
# --------------------------------

history = model.fit(
    X_train_scaled,
    y_train_scaled,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    verbose=1
)

print("Training completed successfully.")

# --------------------------------
# 6. Evaluate Model
# --------------------------------

predictions_scaled = model.predict(
    X_test_scaled,
    verbose=0
)

# Convert predictions to original price values
predictions = (
    predictions_scaled.flatten() * y_std + y_mean
)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

print("Test MAE:", round(float(mae), 2))
print("Test RMSE:", round(float(rmse), 2))

# --------------------------------
# 7. Save TensorFlow Model
# --------------------------------

model_path = os.path.join(
    MODEL_VERSION_DIR,
    "model.keras"
)

model.save(model_path)

print("TensorFlow model saved:", model_path)

# --------------------------------
# 8. Save Preprocessing Information
# --------------------------------

preprocessing = {
    "input_features": [
        "area",
        "bedrooms",
        "bathrooms",
        "age"
    ],
    "feature_mean": x_mean.tolist(),
    "feature_std": x_std.tolist(),
    "target_mean": y_mean,
    "target_std": y_std
}

preprocessing_path = os.path.join(
    MODEL_VERSION_DIR,
    "preprocessing.json"
)

with open(preprocessing_path, "w") as f:
    json.dump(preprocessing, f, indent=4)

print("Preprocessing information saved.")

# --------------------------------
# 9. Save Training Metrics
# --------------------------------

metrics = {
    "test_mae": float(mae),
    "test_rmse": float(rmse),
    "epochs": EPOCHS,
    "final_training_loss": float(history.history["loss"][-1]),
    "model_type": "TensorFlow",
    "export_format": "Keras",
    "dataset": "House Price Prediction",
    "target": "House Price"
}

metrics_path = os.path.join(
    OUTPUT_DIR,
    "metrics.json"
)

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)

print("Metrics saved:", metrics_path)

# --------------------------------
# 10. Test Sample Prediction
# --------------------------------

sample_house = np.array(
    [[1500, 3, 2, 10]],
    dtype=np.float32
)

sample_scaled = (sample_house - x_mean) / x_std

predicted_scaled = model.predict(
    sample_scaled,
    verbose=0
)

predicted_price = (
    predicted_scaled[0][0] * y_std + y_mean
)

print("\nSample House Details")
print("--------------------")
print("Area: 1500 sq ft")
print("Bedrooms: 3")
print("Bathrooms: 2")
print("Age: 10 years")

print(
    "Predicted House Price:",
    round(float(predicted_price), 2)
)

# --------------------------------
# 11. Upload Model Directory Using DAIRO SDK
# --------------------------------

print("\nUploading model artifacts to DAIRO...")

dairo.save_model(OUTPUT_DIR)

print("DAIRO model upload request completed!")

# --------------------------------
# 12. Display Generated Files
# --------------------------------

print("\nGenerated Model Files:")

for root, dirs, files in os.walk(OUTPUT_DIR):
    for filename in files:
        print(os.path.join(root, filename))

print("\nTensorFlow House Price Prediction completed successfully!")
