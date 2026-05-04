"""
Task 2 - Hyperparameter Tuning
-------------------------------
Tunes a RandomForestRegressor using grid search (3-fold CV).
The parameter grid (n_estimators, max_depth, min_samples_split)
is designed for tree-based models, so RF is the correct choice here.

Each trial is logged as a nested MLflow run under "tuning-agriyield".
Best config is selected by cross-validated MAE.
Saves results to results/step2_s2.json
"""

import os
import json
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from itertools import product
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, make_scorer

# ── 1. Load data ─────────────────────────────────────────────────────────────
df = pd.read_csv("data/training_data.csv")
X = df.drop("yield_tons", axis=1)
y = df["yield_tons"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 2. Parameter grid (exactly as specified in the question) ──────────────────
param_grid = {
    "n_estimators":    [50, 150, 250],
    "max_depth":       [5, 10, 20],
    "min_samples_split": [2, 3, 5],
}

# Total trials = 3 × 3 × 3 = 27
all_combinations = list(product(
    param_grid["n_estimators"],
    param_grid["max_depth"],
    param_grid["min_samples_split"],
))

# ── 3. MLflow setup ───────────────────────────────────────────────────────────
EXPERIMENT_NAME = "agriyield-yield-tons"
mlflow.set_experiment(EXPERIMENT_NAME)

# Negative MAE scorer for cross_val_score (sklearn maximises, so we negate)
neg_mae_scorer = make_scorer(mean_absolute_error, greater_is_better=False)

best_cv_mae   = float("inf")
best_test_mae = float("inf")
best_params   = {}
total_trials  = 0

# ── 4. Grid search with nested MLflow runs ────────────────────────────────────
# The parent run groups all trials under a single "tuning-agriyield" name.
# Each trial is a child (nested=True) run so MLflow UI shows them hierarchically.
with mlflow.start_run(run_name="tuning-agriyield") as parent_run:

    for n_est, max_d, min_split in all_combinations:
        total_trials += 1
        trial_name = f"rf_n{n_est}_d{max_d}_s{min_split}"

        with mlflow.start_run(run_name=trial_name, nested=True):

            params = {
                "n_estimators":    n_est,
                "max_depth":       max_d,
                "min_samples_split": min_split,
                "random_state":    42,
            }

            model = RandomForestRegressor(**params)

            # 3-fold cross-validation on training set
            # cross_val_score returns array of scores; we negate to get positive MAE
            cv_scores = cross_val_score(
                model, X_train, y_train,
                cv=3,
                scoring=neg_mae_scorer
            )
            cv_mae = float(-cv_scores.mean())   # positive value

            # Also train on full X_train and evaluate on held-out test set
            model.fit(X_train, y_train)
            y_pred   = model.predict(X_test)
            test_mae = float(mean_absolute_error(y_test, y_pred))

            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metric("cv_mae",   cv_mae)
            mlflow.log_metric("test_mae", test_mae)

            print(f"  Trial {total_trials:>2}  {trial_name:30s}  "
                  f"cv_mae={cv_mae:.4f}  test_mae={test_mae:.4f}")

            # Track best by CV MAE (generalisation metric)
            if cv_mae < best_cv_mae:
                best_cv_mae   = cv_mae
                best_test_mae = test_mae
                # Store params without random_state (it's infrastructure, not a hyper-param)
                best_params = {
                    "n_estimators":      n_est,
                    "max_depth":         max_d,
                    "min_samples_split": min_split,
                }

    # Log summary metrics on the parent run too
    mlflow.log_metric("best_cv_mae",   best_cv_mae)
    mlflow.log_metric("best_test_mae", best_test_mae)
    mlflow.log_dict(best_params, "best_params.json")

# ── 5. Save results JSON ──────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)

output = {
    "search_type":    "grid",
    "n_folds":        3,
    "total_trials":   total_trials,
    "best_params":    best_params,
    "best_mae":       round(best_test_mae, 4),
    "best_cv_mae":    round(best_cv_mae,   4),
    "parent_run_name": "tuning-agriyield",
}

with open("results/step2_s2.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"\n✅  Task 2 complete — {total_trials} trials")
print(f"    Best params: {best_params}")
print(f"    Best CV MAE: {best_cv_mae:.4f}  |  Test MAE: {best_test_mae:.4f}")
print("    Results saved → results/step2_s2.json")
