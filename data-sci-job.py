#============================================
# DAIRO DATA SCIENCE NOTEBOOK TEST
# Machine Learning without MLflow
# ============================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import joblib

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

print("================================")
print("1. ENVIRONMENT CHECK")
print("================================")

print("Python version:", sys.version)
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)
print("Scikit-learn version:", sklearn.__version__)

print("\nAll required libraries imported successfully!")

# ============================================
# 2. LOAD DATASET
# ============================================

print("\n================================")
print("2. DATASET LOADING")
print("================================")

iris = load_iris()

X = iris.data
y = iris.target

print("Dataset loaded successfully!")
print("Features:", X.shape)
print("Target:", y.shape)
print("Classes:", iris.target_names)

df = pd.DataFrame(
    X,
    columns=iris.feature_names
)

df["target"] = y

display(df.head())

# ============================================
# 3. SPLIT DATASET
# ============================================

print("\n================================")
print("3. DATASET SPLITTING")
print("================================")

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
# 4. TRAIN MACHINE LEARNING MODELS
# ============================================

print("\n================================")
print("4. MODEL TRAINING")
print("================================")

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

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

    print("Training completed!")
    print("Accuracy:", round(accuracy, 4))

# ============================================
# 5. MODEL COMPARISON
# ============================================

print("\n================================")
print("5. MODEL COMPARISON")
print("================================")

results_df = pd.DataFrame(results)

display(
    results_df.sort_values(
        by="Accuracy",
        ascending=False
    )
)

# ============================================
# 6. VISUALIZE MODEL ACCURACY
# ============================================

print("\n================================")
print("6. ACCURACY VISUALIZATION")
print("================================")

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
plt.show()

# ============================================
# 7. SELECT BEST MODEL
# ============================================

print("\n================================")
print("7. BEST MODEL")
print("================================")

best_model_name = results_df.loc[
    results_df["Accuracy"].idxmax(),
    "Model"
]

best_model = models[best_model_name]

print("Best model:", best_model_name)

# ============================================
# 8. CLASSIFICATION REPORT
# ============================================

print("\n================================")
print("8. CLASSIFICATION REPORT")
print("================================")

predictions = best_model.predict(X_test)

print(
    classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    )
)

# ============================================
# 9. CONFUSION MATRIX
# ============================================

print("\n================================")
print("9. CONFUSION MATRIX")
print("================================")

cm = confusion_matrix(
    y_test,
    predictions
)

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap="Blues")
plt.colorbar()

plt.xticks(
    range(3),
    iris.target_names
)

plt.yticks(
    range(3),
    iris.target_names
)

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
plt.show()

# ============================================
# 10. SAVE TRAINED MODEL
# ============================================

print("\n================================")
print("10. MODEL SAVING")
print("================================")

model_path = "iris_best_model.pkl"

joblib.dump(
    best_model,
    model_path
)

print("Model saved successfully!")
print("File:", os.path.abspath(model_path))

# ============================================
# 11. LOAD SAVED MODEL AND TEST PREDICTION
# ============================================

print("\n================================")
print("11. MODEL LOADING AND PREDICTION")
print("================================")

loaded_model = joblib.load(model_path)

sample_prediction = loaded_model.predict(
    X_test[:5]
)

print("Actual values:", y_test[:5])
print("Predicted values:", sample_prediction)

print("\n================================")
print("ALL TESTS COMPLETED SUCCESSFULLY!")
print("================================")
