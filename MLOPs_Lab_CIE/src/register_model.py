"""
Task 3 - Model Versioning / Registration
-----------------------------------------
Reads best hyperparameters from step2_s2.json,
retrains the RandomForest on full training split,
then registers it in the MLflow Model Registry as
"agriyield-yield-tons-predictor" (version 1).

Saves results to results/step3_s6.json
"""

import os
import json
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib

# ── 1. Load best params from Task 2 ──────────────────────────────────────────
with open("results/step2_s2.json") as f:
    task2 = json.load(f)

best_params = {**task2["best_params"], "random_state": 42}
print(f"Using best params from Task 2: {best_params}")

# ── 2. Prepare data ───────────────────────────────────────────────────────────
df = pd.read_csv("data/training_data.csv")
X  = df.drop("yield_tons", axis=1)
y  = df["yield_tons"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 3. MLflow setup ───────────────────────────────────────────────────────────
EXPERIMENT_NAME       = "agriyield-yield-tons"
REGISTERED_MODEL_NAME = "agriyield-yield-tons-predictor"

mlflow.set_experiment(EXPERIMENT_NAME)

# ── 4. Train, log, and register ───────────────────────────────────────────────
with mlflow.start_run(run_name="register-best-model") as run:
    run_id = run.info.run_id

    model = RandomForestRegressor(**best_params)
    model.fit(X_train, y_train)

    joblib.dump(model, "models/best_model.pkl")

    y_pred = model.predict(X_test)
    mae    = float(mean_absolute_error(y_test, y_pred))

    mlflow.log_params(best_params)
    mlflow.log_metric("mae", mae)
    mlflow.set_tag("project_phase", "model_registration")

    # log_model with registered_model_name auto-registers in the Registry.
    # MLflow creates the model entry (if new) and increments the version number.
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name=REGISTERED_MODEL_NAME,
    )

print(f"Run ID: {run_id}")
print(f"Test MAE: {mae:.4f}")

# ── 5. Retrieve the version number MLflow assigned ────────────────────────────
# We query the Registry to find the latest version for our model name.
client = MlflowClient()

# search_model_versions returns all versions; pick the highest number
all_versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
latest_version = max(int(v.version) for v in all_versions)

print(f"Registered as version: {latest_version}")

# ── 6. Save results JSON ──────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)

output = {
    "registered_model_name": REGISTERED_MODEL_NAME,
    "version":               latest_version,
    "run_id":                run_id,
    "source_metric":         "mae",
    "source_metric_value":   round(mae, 4),
}

with open("results/step3_s6.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"\n✅  Task 3 complete — model '{REGISTERED_MODEL_NAME}' v{latest_version} registered")
print("    Results saved → results/step3_s6.json")
