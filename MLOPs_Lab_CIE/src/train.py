"""
Task 1 - Experiment Tracking & Model Comparison
------------------------------------------------
Trains LinearRegression and Ridge on the crop yield dataset.
Logs params, metrics, and tags to MLflow.
Selects the best model by MAE (lower = better).
Saves results to results/step1_s1.json
"""

import os
import json
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── 1. Load data ─────────────────────────────────────────────────────────────
# Always run scripts from the MLOPs_Lab_CIE/ folder
df = pd.read_csv("data/training_data.csv")
X = df.drop("yield_tons", axis=1)
y = df["yield_tons"]

# ── 2. Train/test split ───────────────────────────────────────────────────────
# random_state=42 and test_size=0.2 are required by the exam instructions
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 3. Define models ──────────────────────────────────────────────────────────
# Ridge is LinearRegression + L2 penalty (alpha=1.0 by default)
models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
}

# ── 4. MLflow setup ───────────────────────────────────────────────────────────
# All four tasks share this experiment name
EXPERIMENT_NAME = "agriyield-yield-tons"
mlflow.set_experiment(EXPERIMENT_NAME)

results = []
best_model_name = None
best_mae = float("inf")


def compute_metrics(y_true, y_pred):
    """Return MAE, RMSE, R², MAPE as a dict."""
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    # MAPE: mean absolute percentage error (avoid div-by-zero with small epsilon)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


# ── 5. Train, evaluate, log ───────────────────────────────────────────────────
for name, model in models.items():
    with mlflow.start_run(run_name=name):

        # Tag identifies the phase this run belongs to
        mlflow.set_tag("project_phase", "model_selection")

        # Log all hyperparameters (get_params() works for any sklearn estimator)
        mlflow.log_params(model.get_params())

        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Compute and log metrics
        metrics = compute_metrics(y_test.values, y_pred)
        mlflow.log_metrics(metrics)

        # Persist the model artifact inside the run
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Collect results for JSON output
        results.append({
            "name":  name,
            "mae":   round(metrics["mae"],  4),
            "rmse":  round(metrics["rmse"], 4),
            "r2":    round(metrics["r2"],   4),
            "mape":  round(metrics["mape"], 4),
        })

        print(f"{name:20s}  MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}"
              f"  R²={metrics['r2']:.4f}  MAPE={metrics['mape']:.2f}%")

        # Track the winner by MAE
        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            best_model_name = name


# ── 6. Save results JSON ──────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)

output = {
    "experiment_name":   EXPERIMENT_NAME,
    "models":            results,
    "best_model":        best_model_name,
    "best_metric_name":  "mae",
    "best_metric_value": round(best_mae, 4),
}

with open("results/step1_s1.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"\n✅  Task 1 complete — best model: {best_model_name} (MAE={best_mae:.4f})")
print("    Results saved → results/step1_s1.json")
