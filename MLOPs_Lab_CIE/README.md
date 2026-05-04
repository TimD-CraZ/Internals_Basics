# MLOPs Lab CIE — AgriYield Crop Yield Prediction

**USN:** 1BM23AI232 | **Course:** MLOps (24AM6AEMLO)

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Running the Tasks

**Always run from inside `MLOPs_Lab_CIE/`**

```bash
cd MLOPs_Lab_CIE

# Task 1 — Experiment Tracking & Model Comparison
python src/train.py

# Task 2 — Hyperparameter Tuning (27 trials, ~1–2 min)
python src/tune.py

# Task 3 — Model Registration
python src/register_model.py

# Task 4 — Model Promotion
python src/promote_model.py
```

## Viewing MLflow UI (optional, for demonstration)

```bash
mlflow ui
# Open http://127.0.0.1:5000 in your browser
```

## Output Files

| File | Task |
|------|------|
| `results/step1_s1.json` | Task 1 — model comparison |
| `results/step2_s2.json` | Task 2 — hyperparameter tuning |
| `results/step3_s6.json` | Task 3 — model registry |
| `results/step4_s7.json` | Task 4 — promotion decision |
