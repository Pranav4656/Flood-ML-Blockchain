import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

from sklearn.calibration import calibration_curve

from xgboost import XGBClassifier


# ============================================================
# Paths
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "preprocessed_data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# Load data
# ============================================================

def load_csv(filename):
    path = os.path.join(DATA_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    return pd.read_csv(path)


X_train = load_csv("X_train.csv")
X_test = load_csv("X_test.csv")

y_train = load_csv("y_train.csv").iloc[:, 0].astype(int)
y_test = load_csv("y_test.csv").iloc[:, 0].astype(int)


print("\n=== DATA LOADED ===")
print(f"X_train: {X_train.shape}")
print(f"X_test:  {X_test.shape}")


# ============================================================
# Models
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=20260903
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=20260903,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=20260903,
        n_jobs=-1
    ),

    "MLP": MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=10,
        random_state=20260903
    )
}


# ============================================================
# Train models
# ============================================================

probabilities = {}

print("\n" + "=" * 60)
print("TRAINING MODELS")
print("=" * 60)

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    probabilities[model_name] = model.predict_proba(
        X_test
    )[:, 1]


# ============================================================
# Diagnostic metrics
# ============================================================

diagnostic_results = []

for model_name, prob in probabilities.items():

    diagnostic_results.append({
        "Model": model_name,
        "ROC_AUC": roc_auc_score(y_test, prob),
        "PR_AUC": average_precision_score(y_test, prob),
        "Brier_Score": brier_score_loss(y_test, prob),
        "Log_Loss": log_loss(y_test, prob, labels=[0, 1])
    })


diagnostic_df = pd.DataFrame(diagnostic_results)

diagnostic_path = os.path.join(
    RESULTS_DIR,
    "model_diagnostics.csv"
)

diagnostic_df.to_csv(
    diagnostic_path,
    index=False
)


print("\n" + "=" * 60)
print("MODEL DIAGNOSTICS")
print("=" * 60)

print(
    diagnostic_df.to_string(index=False)
)


# ============================================================
# ROC Curve
# ============================================================

plt.figure(figsize=(8, 6))

for model_name, prob in probabilities.items():

    fpr, tpr, _ = roc_curve(
        y_test,
        prob
    )

    auc = roc_auc_score(
        y_test,
        prob
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (AUC={auc:.4f})"
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Flood Detection Models")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

roc_path = os.path.join(
    RESULTS_DIR,
    "roc_curves.png"
)

plt.savefig(
    roc_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# Precision-Recall Curve
# ============================================================

plt.figure(figsize=(8, 6))

baseline_rate = y_test.mean()

for model_name, prob in probabilities.items():

    precision, recall, _ = precision_recall_curve(
        y_test,
        prob
    )

    ap = average_precision_score(
        y_test,
        prob
    )

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{model_name} (AP={ap:.4f})"
    )


plt.axhline(
    baseline_rate,
    linestyle="--",
    linewidth=1,
    label=f"Positive rate={baseline_rate:.4f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve — Flood Detection Models")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

pr_path = os.path.join(
    RESULTS_DIR,
    "precision_recall_curves.png"
)

plt.savefig(
    pr_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# Calibration Curve
# ============================================================

plt.figure(figsize=(8, 6))

for model_name, prob in probabilities.items():

    fraction_positive, mean_predicted = calibration_curve(
        y_test,
        prob,
        n_bins=10,
        strategy="quantile"
    )

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        linewidth=2,
        label=model_name
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1,
    label="Perfect calibration"
)

plt.xlabel("Mean predicted probability")
plt.ylabel("Observed flood frequency")
plt.title("Calibration Curve — Flood Detection Models")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

calibration_path = os.path.join(
    RESULTS_DIR,
    "calibration_curves.png"
)

plt.savefig(
    calibration_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# Final
# ============================================================

print("\n" + "=" * 60)
print("DIAGNOSTIC ANALYSIS COMPLETED")
print("=" * 60)

print("\nSaved:")
print(diagnostic_path)
print(roc_path)
print(pr_path)
print(calibration_path)