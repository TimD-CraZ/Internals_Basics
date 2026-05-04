"""
Task 4 - Model Promotion (Champion / Challenger)
-------------------------------------------------
1. Assigns the "champion" alias to version 1 (from Task 3).
2. Trains a challenger model with random_state=99 → registers as version 2.
3. Compares v1 MAE vs v2 MAE:
   - If v2 is better  → move "champion" alias to v2  (action = "promoted")
   - If v1 is better  → keep "champion" on v1         (action = "kept")

Saves results to results/step4_s7.json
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

# ── 1. Load context from previous tasks ──────────────────────────────────────
with open("results/step3_s6.json") as f:
    task3 = json.load(f)

with open("results/step2_s2.json") as f:
    task2 = json.load(f)

REGISTERED_MODEL_NAME = task3["registered_model_name"]
v1_version            = task3["version"]          # int
v1_mae                = task3["source_metric_value"]  # float
best_params_base      = task2["best_params"]      # dict without random_state

print(f"Champion (v{v1_version}) MAE = {v1_mae:.4f}")

# ── 2. Prepare data ───────────────────────────────────────────────────────────
df = pd.read_csv("data/training_data.csv")
X  = df.drop("yield_tons", axis=1)
y  = df["yield_tons"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42    # same split so comparison is fair
)

# ── 3. MLflow setup ───────────────────────────────────────────────────────────
EXPERIMENT_NAME = "agriyield-yield-tons"
mlflow.set_experiment(EXPERIMENT_NAME)
client = MlflowClient()

# ── 4. Assign "champion" alias to version 1 ───────────────────────────────────
# Aliases are human-readable pointers like "champion", "staging", "production".
# set_registered_model_alias(model_name, alias, version_string)
client.set_registered_model_alias(
    REGISTERED_MODEL_NAME,
    "champion",
    str(v1_version),
)
print(f"Alias 'champion' → v{v1_version}")

# ── 5. Train challenger with random_state=99 ──────────────────────────────────
# Same hyperparams, different random seed → different tree splits → different MAE
challenger_params = {**best_params_base, "random_state": 99}

with mlflow.start_run(run_name="challenger-model") as run:
    model_v2 = RandomForestRegressor(**challenger_params)
    model_v2.fit(X_train, y_train)

    y_pred_v2 = model_v2.predict(X_test)
    v2_mae    = float(mean_absolute_error(y_test, y_pred_v2))

    mlflow.log_params(challenger_params)
    mlflow.log_metric("mae", v2_mae)
    mlflow.set_tag("project_phase", "model_promotion")
    mlflow.set_tag("role", "challenger")

    # Register challenger — MLflow auto-increments the version number
    mlflow.sklearn.log_model(
        sk_model=model_v2,
        artifact_path="model",
        registered_model_name=REGISTERED_MODEL_NAME,
    )

print(f"Challenger MAE = {v2_mae:.4f}")

# ── 6. Get the version number MLflow gave the challenger ──────────────────────
all_versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
v2_version   = max(int(v.version) for v in all_versions)  # newest = highest

print(f"Challenger registered as version: {v2_version}")

# ── 7. Promotion decision ─────────────────────────────────────────────────────
if v2_mae < v1_mae:
    # Challenger is better → move the "champion" alias to v2
    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "champion",
        str(v2_version),
    )
    action          = "promoted"
    champion_version = v2_version
    print(f"✅  Challenger promoted → 'champion' now points to v{v2_version}")
else:
    # Champion holds → no alias change needed
    action          = "kept"
    champion_version = v1_version
    print(f"✅  Champion retained → 'champion' stays on v{v1_version}")

# ── 8. Save results JSON ──────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)

output = {
    "registered_model_name": REGISTERED_MODEL_NAME,
    "alias_name":            "champion",
    "champion_version":      champion_version,
    "challenger_version":    v2_version,
    "action":                action,
}

with open("results/step4_s7.json", "w") as f:
    json.dump(output, f, indent=2)

print("\n    Results saved → results/step4_s7.json")
