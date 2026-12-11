
# ============================================================
# DAIRO - BASE JUPYTER NOTEBOOK
# Environment Validation and ML Framework Testing
# ============================================================

import os
import sys
import json
import platform
import importlib
import traceback

from datetime import datetime

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/tmp/model-output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("DAIRO BASE JUPYTER NOTEBOOK")
print("Environment and ML Framework Validation")
print("=" * 70)

# ------------------------------------------------------------
# 2. SYSTEM INFORMATION
# ------------------------------------------------------------

print("\n2. SYSTEM INFORMATION")
print("-" * 70)

system_info = {
    "Python Version": sys.version,
    "Python Executable": sys.executable,
    "Operating System": platform.system(),
    "OS Version": platform.version(),
    "Architecture": platform.machine(),
    "Platform": platform.platform(),
    "Hostname": platform.node(),
    "Working Directory": os.getcwd(),
    "Output Directory": OUTPUT_DIR,
    "Execution Time": datetime.now().isoformat()
}

for key, value in system_info.items():
    print(f"{key}: {value}")

# ------------------------------------------------------------
# 3. PACKAGE AVAILABILITY VALIDATION
# ------------------------------------------------------------

print("\n3. PACKAGE AVAILABILITY VALIDATION")
print("-" * 70)

packages = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "scikit-learn": "sklearn",
    "tensorflow": "tensorflow",
    "pytorch": "torch",
    "xgboost": "xgboost",
    "joblib": "joblib",
    "dairo": "dairo"
}

package_status = {}
loaded_modules = {}

for package_name, module_name in packages.items():

    try:
        module = importlib.import_module(module_name)

        version = getattr(module, "__version__", "Available")

        package_status[package_name] = {
            "status": "Installed",
            "version": str(version)
        }

        loaded_modules[package_name] = module

        print(f"[PASS] {package_name}: {version}")

    except Exception as error:

        package_status[package_name] = {
            "status": "Not Available",
            "error": str(error)
        }

        print(f"[SKIP] {package_name}: {error}")

# ------------------------------------------------------------
# 4. TEST RESULT MANAGEMENT
# ------------------------------------------------------------

test_results = {}

def record_result(name, status, details=None):

    test_results[name] = {
        "status": status,
        "details": str(details) if details is not None else ""
    }

    print(f"\n[{status}] {name}")

    if details:
        print("Details:", details)


def run_test(name, function):

    try:
        result = function()
        record_result(name, "PASS", result)
        return result

    except Exception as error:
        record_result(name, "FAIL", repr(error))
        traceback.print_exc()
        return None

# ------------------------------------------------------------
# 5. NUMPY VALIDATION
# ------------------------------------------------------------

print("\n5. NUMPY VALIDATION")
print("-" * 70)

def test_numpy():

    import numpy as np

    array = np.array([10, 20, 30, 40, 50])

    print("Array:", array)
    print("Array Shape:", array.shape)
    print("Array Sum:", np.sum(array))
    print("Array Mean:", np.mean(array))

    assert np.sum(array) == 150

    return "NumPy operations completed successfully"


if "numpy" in loaded_modules:
    run_test("NumPy Validation", test_numpy)
else:
    record_result("NumPy Validation", "SKIP", "NumPy unavailable")

# ------------------------------------------------------------
# 6. PANDAS VALIDATION
# ------------------------------------------------------------

print("\n6. PANDAS VALIDATION")
print("-" * 70)

def test_pandas():

    import pandas as pd

    data = {
        "Name": ["Alice", "Bob", "Charlie"],
        "Age": [25, 30, 35],
        "Score": [85, 90, 95]
    }

    df = pd.DataFrame(data)

    print(df)
    print("\nData Summary:")
    print(df.describe())

    assert len(df) == 3

    return "Pandas DataFrame operations completed successfully"


if "pandas" in loaded_modules:
    run_test("Pandas Validation", test_pandas)
else:
    record_result("Pandas Validation", "SKIP", "Pandas unavailable")

# ------------------------------------------------------------
# 7. MATPLOTLIB VALIDATION
# ------------------------------------------------------------

print("\n7. MATPLOTLIB VALIDATION")
print("-" * 70)

def test_matplotlib():

    import matplotlib
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    x = [1, 2, 3, 4, 5]
    y = [10, 20, 30, 40, 50]

    plt.figure(figsize=(6, 4))
    plt.plot(x, y, marker="o")
    plt.title("DAIRO Validation")
    plt.xlabel("X Values")
    plt.ylabel("Y Values")
    plt.grid(True)

    plot_path = os.path.join(
        OUTPUT_DIR,
        "validation_plot.png"
    )

    plt.savefig(plot_path)
    plt.close()

    assert os.path.exists(plot_path)

    print("Plot saved:", plot_path)

    return "Matplotlib plotting completed successfully"


if "matplotlib" in loaded_modules:
    run_test("Matplotlib Validation", test_matplotlib)
else:
    record_result("Matplotlib Validation", "SKIP",
                  "Matplotlib unavailable")

# ------------------------------------------------------------
# 8. SCIKIT-LEARN MODEL TRAINING
# ------------------------------------------------------------

print("\n8. SCIKIT-LEARN MODEL TRAINING")
print("-" * 70)

def test_sklearn():

    import numpy as np
    import joblib

    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report

    iris = load_iris()

    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", accuracy)
    print(classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    ))

    model_path = os.path.join(
        OUTPUT_DIR,
        "iris_sklearn_model.joblib"
    )

    joblib.dump(model, model_path)

    assert np.array_equal(
        joblib.load(model_path).predict(X_test),
        predictions
    )

    print("Model saved:", model_path)

    return {
        "framework": "Scikit-learn",
        "accuracy": float(accuracy),
        "model_path": model_path
    }


if "scikit-learn" in loaded_modules:
    sklearn_result = run_test("Scikit-learn Training", test_sklearn)
else:
    sklearn_result = None
    record_result("Scikit-learn Training", "SKIP",
                  "Scikit-learn unavailable")

# ------------------------------------------------------------
# 9. XGBOOST MODEL TRAINING
# ------------------------------------------------------------

print("\n9. XGBOOST MODEL TRAINING")
print("-" * 70)

def test_xgboost():

    import xgboost as xgb

    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    iris = load_iris()

    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target
    )

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        eval_metric="mlogloss",
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    model_path = os.path.join(
        OUTPUT_DIR,
        "iris_xgboost_model.json"
    )

    model.save_model(model_path)

    print("XGBoost Version:", xgb.__version__)
    print("Accuracy:", accuracy)
    print("Model saved:", model_path)

    return {
        "framework": "XGBoost",
        "accuracy": float(accuracy),
        "model_path": model_path
    }


if "xgboost" in loaded_modules:
    xgboost_result = run_test("XGBoost Training", test_xgboost)
else:
    xgboost_result = None
    record_result("XGBoost Training", "SKIP", "XGBoost unavailable")

# ------------------------------------------------------------
# 10. TENSORFLOW MODEL TRAINING
# ------------------------------------------------------------

print("\n10. TENSORFLOW MODEL TRAINING")
print("-" * 70)

def test_tensorflow():

    import numpy as np
    import tensorflow as tf

    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    iris = load_iris()

    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target
    )

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(4,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=16,
        verbose=0
    )

    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    model_path = os.path.join(
        OUTPUT_DIR,
        "iris_tensorflow_model.keras"
    )

    model.save(model_path)

    print("TensorFlow Version:", tf.__version__)
    print("Accuracy:", accuracy)
    print("Model saved:", model_path)

    return {
        "framework": "TensorFlow",
        "accuracy": float(accuracy),
        "model_path": model_path
    }


if "tensorflow" in loaded_modules:
    tensorflow_result = run_test("TensorFlow Training", test_tensorflow)
else:
    tensorflow_result = None
    record_result("TensorFlow Training", "SKIP",
                  "TensorFlow unavailable")

# ------------------------------------------------------------
# 11. PYTORCH MODEL TRAINING
# ------------------------------------------------------------

print("\n11. PYTORCH MODEL TRAINING")
print("-" * 70)

def test_pytorch():

    import numpy as np
    import torch
    import torch.nn as nn

    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    iris = load_iris()

    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(4, 16),
        nn.ReLU(),
        nn.Linear(16, 3)
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01
    )

    for epoch in range(100):

        model.train()

        optimizer.zero_grad()

        outputs = model(X_train)

        loss = criterion(outputs, y_train)

        loss.backward()

        optimizer.step()

    model.eval()

    with torch.no_grad():

        predictions = model(X_test).argmax(dim=1)

        accuracy = (
            predictions == y_test
        ).float().mean().item()

    model_path = os.path.join(
        OUTPUT_DIR,
        "iris_pytorch_model.pth"
    )

    torch.save(model.state_dict(), model_path)

    print("PyTorch Version:", torch.__version__)
    print("CUDA Available:", torch.cuda.is_available())
    print("Accuracy:", accuracy)
    print("Model saved:", model_path)

    return {
        "framework": "PyTorch",
        "accuracy": float(accuracy),
        "model_path": model_path
    }


if "pytorch" in loaded_modules:
    pytorch_result = run_test("PyTorch Training", test_pytorch)
else:
    pytorch_result = None
    record_result("PyTorch Training", "SKIP",
                  "PyTorch unavailable")

# ------------------------------------------------------------
# 12. DAIRO SDK VALIDATION AND MODEL UPLOAD
# ------------------------------------------------------------

print("\n12. DAIRO SDK VALIDATION AND MODEL UPLOAD")
print("-" * 70)

def test_dairo_upload():

    import dairo

    # Upload a successfully trained model.
    # Scikit-learn is preferred when available.
    model_result = next(
        (
            result for result in [
                sklearn_result,
                xgboost_result,
                tensorflow_result,
                pytorch_result
            ]
            if result is not None
        ),
        None
    )

    if model_result is None:
        raise RuntimeError("No successfully trained model available")

    model_path = model_result["model_path"]

    print("DAIRO SDK Version:",
          getattr(dairo, "__version__", "Unavailable"))

    print("Selected Model:", model_result["framework"])
    print("Model Path:", model_path)

    dairo.save_model(model_path)

    return "DAIRO model upload request completed"


if "dairo" in loaded_modules:

    run_test("DAIRO Model Upload", test_dairo_upload)

else:

    record_result("DAIRO Model Upload", "SKIP",
                  "DAIRO SDK unavailable")

# ------------------------------------------------------------
# 13. SAVE EXECUTION RESULTS
# ------------------------------------------------------------

print("\n13. SAVING EXECUTION RESULTS")
print("-" * 70)

passed = sum(
    1 for result in test_results.values()
    if result["status"] == "PASS"
)

failed = sum(
    1 for result in test_results.values()
    if result["status"] == "FAIL"
)

skipped = sum(
    1 for result in test_results.values()
    if result["status"] == "SKIP"
)

execution_results = {
    "notebook": "DAIRO Base Jupyter Notebook",
    "execution_time": datetime.now().isoformat(),
    "system_information": system_info,
    "package_status": package_status,
    "test_results": test_results,
    "summary": {
        "total_tests": len(test_results),
        "passed": passed,
        "failed": failed,
        "skipped": skipped
    }
}

results_path = os.path.join(
    OUTPUT_DIR,
    "execution_results.json"
)

with open(results_path, "w") as file:
    json.dump(execution_results, file, indent=4)

print("Execution Results Saved:", results_path)

# ------------------------------------------------------------
# 14. FINAL SUMMARY
# ------------------------------------------------------------

print("\n14. FINAL SUMMARY")
print("=" * 70)

print("Total Tests :", len(test_results))
print("Passed      :", passed)
print("Failed      :", failed)
print("Skipped     :", skipped)

print("\nIndividual Test Results:")

for name, result in test_results.items():

    print(f"{name}: {result['status']}")

print("\nGenerated Output Files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):

    print(os.path.join(OUTPUT_DIR, filename))

print("\nDAIRO BASE JUPYTER EXECUTION COMPLETED")

print("=" * 70)
