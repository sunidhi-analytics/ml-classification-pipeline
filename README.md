# End-to-End ML Classification Pipeline

**Employee Churn Prediction | XGBoost + SHAP Explainability + MLflow Model Registry**

A production-ready binary classification pipeline for predicting employee churn. Designed to demonstrate applied ML engineering best practices: no data leakage, proper validation, explainable predictions, fairness auditing, and experiment tracking.

---

## Results

| Metric | Value |
|---|---|
| ROC-AUC | ~0.84 |
| Average Precision | ~0.72 |
| F1 Score | ~0.67 |
| Training samples | 3,500 |
| Features | 20 (12 raw + 8 engineered) |

---

## Structure

```
ml-classification-pipeline/
├── notebooks/
│   └── ml_classification_pipeline.ipynb   # Full end-to-end notebook
├── src/
│   ├── data_prep.py          # Synthetic HR data generation + train/val/test split
│   ├── features.py           # Feature engineering + sklearn ColumnTransformer pipeline
│   ├── train.py              # XGBoost training, CV, RandomizedSearchCV tuning, evaluation
│   ├── explainability.py     # SHAP global/local explanations + fairness audit
│   └── model_registry.py     # MLflow experiment tracking + model registry
├── outputs/                  # Generated charts, scored CSV
├── requirements.txt
└── README.md
```

---

## Pipeline Architecture

```
Raw Data
   |
   v
engineer_features()          # Derived: engagement_composite, comp_risk, stagnation_score, etc.
   |
   v
build_preprocessor()         # ColumnTransformer: StandardScaler + OrdinalEncoder + passthrough
   |                         # Fitted ONLY on training data (no leakage)
   v
XGBClassifier                # scale_pos_weight for class imbalance
   |                         # 5-fold StratifiedKFold CV
   |                         # RandomizedSearchCV (30 iterations)
   v
evaluate_model()             # ROC-AUC, Avg Precision, F1, confusion matrix
   |
   v
SHAP TreeExplainer           # Global: beeswarm + bar chart
                             # Local: waterfall for individual predictions
   |
   v
fairness_audit()             # Churn rate + prediction rate by gender / department
   |
   v
MLflow                       # Params, metrics, artifacts, model registry
   |
   v
Risk Scoring                 # Probability + tier (High / Medium / Low) for all employees
```

---

## Key Design Decisions

**Class imbalance:** `scale_pos_weight = neg/pos ratio (~3.5)` rather than SMOTE, to avoid synthetic sample artifacts in HR data.

**Threshold tuning:** Default threshold lowered to 0.40 (from 0.50) to prioritize recall on the minority class (churners) since false negatives are more costly than false positives in retention contexts.

**Feature engineering:**
- `engagement_composite`: weighted average of survey, manager, and peer scores
- `comp_risk`: binary flag for employees paid >10% below band midpoint
- `stagnation_score`: combines promotion lag and raise history
- `burnout_risk`: overtime >10hrs/week flag

**SHAP:** TreeExplainer used (not KernelExplainer) for XGBoost — 100x faster with identical results for tree-based models.

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Launch notebook
jupyter notebook notebooks/ml_classification_pipeline.ipynb

# Or run data prep standalone
cd src && python data_prep.py
```

**MLflow UI:**
```bash
mlflow ui --backend-store-uri ./mlruns
# Open http://localhost:5000
```

---

## Business Context

This pipeline answers: *"Which employees are most likely to leave, and why?"*

Outputs feed into:
- **HR partner dashboards** - high-risk watchlist with intervention priority
- **Compensation review cycles** - flag underpaid employees before they leave
- **Manager effectiveness** - correlate manager ratings with team churn
- **Onboarding programs** - identify early-tenure (high-risk) employees for check-ins

The fairness audit ensures predictions are not systematically biased against protected demographic groups before deployment.

---

*Part of [Sunidhi Sharma's Data Science portfolio](https://sunidhi-analytics.github.io/Portfolio-Sunidhi)*
