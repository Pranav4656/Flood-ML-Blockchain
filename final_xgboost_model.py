import os
import json
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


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
X_val = load_csv("X_val.csv")
X_test = load_csv("X_test.csv")

y_train = load_csv("y_train.csv").iloc[:, 0].astype(int)
y_val = load_csv("y_val.csv").iloc[:, 0].astype(int)
y_test = load_csv("y_test.csv").iloc[:, 0].astype(int)


print("\n=== DATA LOADED ===")
print(f"X_train: {X_train.shape}")
print(f"X_val:   {X_val.shape}")
print(f"X_test:  {X_test.shape}")


# ============================================================
# Final XGBoost configuration
# Same configuration as the clean baseline experiment.
# No additional hyperparameter tuning.
# ============================================================

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=20260903,
    n_jobs=-1
)


# ============================================================
# Train on TRAINING SET ONLY
# ============================================================

print("\n" + "=" * 60)
print("TRAINING FINAL XGBOOST")
print("=" * 60)

model.fit(
    X_train,
    y_train
)

print("Training completed.")


# ============================================================
# Validation probabilities
# ============================================================

val_probability = model.predict_proba(
    X_val
)[:, 1]


# ============================================================
# Select final decision threshold using VALIDATION ONLY
# Objective: maximize F2
# ============================================================

print("\n" + "=" * 60)
print("SELECTING FINAL THRESHOLD FROM VALIDATION DATA")
print("=" * 60)

threshold_rows = []

for threshold in np.arange(
    0.05,
    0.91,
    0.01
):

    val_prediction = (
        val_probability >= threshold
    ).astype(int)

    threshold_rows.append({
        "threshold": float(threshold),
        "accuracy": accuracy_score(
            y_val,
            val_prediction
        ),
        "precision": precision_score(
            y_val,
            val_prediction,
            zero_division=0
        ),
        "recall": recall_score(
            y_val,
            val_prediction,
            zero_division=0
        ),
        "f1": f1_score(
            y_val,
            val_prediction,
            zero_division=0
        ),
        "f2": fbeta_score(
            y_val,
            val_prediction,
            beta=2,
            zero_division=0
        )
    })


threshold_df = pd.DataFrame(
    threshold_rows
)

best_index = threshold_df["f2"].idxmax()
best_row = threshold_df.loc[best_index]

final_threshold = float(
    best_row["threshold"]
)

print(f"Selected threshold: {final_threshold:.2f}")
print(
    f"Validation F2: "
    f"{best_row['f2'] * 100:.4f}%"
)
print(
    f"Validation recall: "
    f"{best_row['recall'] * 100:.4f}%"
)
print(
    f"Validation precision: "
    f"{best_row['precision'] * 100:.4f}%"
)


# ============================================================
# Final TEST evaluation
# Test set is used only here.
# ============================================================

print("\n" + "=" * 60)
print("FINAL TEST EVALUATION")
print("=" * 60)

test_probability = model.predict_proba(
    X_test
)[:, 1]

test_prediction = (
    test_probability >= final_threshold
).astype(int)


# ============================================================
# Metrics
# ============================================================

test_accuracy = accuracy_score(
    y_test,
    test_prediction
)

test_precision = precision_score(
    y_test,
    test_prediction,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_prediction,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_prediction,
    zero_division=0
)

test_f2 = fbeta_score(
    y_test,
    test_prediction,
    beta=2,
    zero_division=0
)

test_roc_auc = roc_auc_score(
    y_test,
    test_probability
)

test_pr_auc = average_precision_score(
    y_test,
    test_probability
)

cm = confusion_matrix(
    y_test,
    test_prediction
)

tn, fp, fn, tp = cm.ravel()


# ============================================================
# Print final results
# ============================================================

print(
    f"Threshold : {final_threshold:.2f}"
)

print(
    f"Accuracy  : {test_accuracy * 100:.4f}%"
)

print(
    f"Precision : {test_precision * 100:.4f}%"
)

print(
    f"Recall    : {test_recall * 100:.4f}%"
)

print(
    f"F1-score  : {test_f1 * 100:.4f}%"
)

print(
    f"F2-score  : {test_f2 * 100:.4f}%"
)

print(
    f"ROC-AUC   : {test_roc_auc * 100:.4f}%"
)

print(
    f"PR-AUC    : {test_pr_auc * 100:.4f}%"
)

print("\nConfusion Matrix:")
print(cm)


# ============================================================
# Save final model
# ============================================================

model_path = os.path.join(
    RESULTS_DIR,
    "final_xgboost_model.json"
)

model.save_model(
    model_path
)


# ============================================================
# Save final metrics
# ============================================================

metrics_df = pd.DataFrame([{
    "Model": "Final XGBoost",
    "Threshold": final_threshold,
    "Test_Accuracy": test_accuracy,
    "Test_Precision": test_precision,
    "Test_Recall": test_recall,
    "Test_F1": test_f1,
    "Test_F2": test_f2,
    "Test_ROC_AUC": test_roc_auc,
    "Test_PR_AUC": test_pr_auc,
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp)
}])

metrics_path = os.path.join(
    RESULTS_DIR,
    "final_model_results.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)


# ============================================================
# Save validation threshold search
# ============================================================

threshold_path = os.path.join(
    RESULTS_DIR,
    "final_model_validation_thresholds.csv"
)

threshold_df.to_csv(
    threshold_path,
    index=False
)


# ============================================================
# Save test predictions
# ============================================================

predictions_df = pd.DataFrame({
    "actual_flood_event": y_test,
    "predicted_probability": test_probability,
    "predicted_flood_event": test_prediction
})

predictions_path = os.path.join(
    RESULTS_DIR,
    "final_model_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)


# ============================================================
# Save model configuration
# ============================================================

config = {
    "model": "XGBoost",
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 20260903,
    "selected_threshold": final_threshold,
    "threshold_selection_metric": "F2",
    "threshold_selection_dataset": "validation"
}

config_path = os.path.join(
    RESULTS_DIR,
    "final_model_config.json"
)

with open(
    config_path,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        config,
        f,
        indent=2
    )


# ============================================================
# Final
# ============================================================

print("\n" + "=" * 60)
print("FINAL XGBOOST MODEL COMPLETED")
print("=" * 60)

print("\nSaved:")
print(model_path)
print(metrics_path)
print(predictions_path)
print(threshold_path)
print(config_path)

print("\nThe test set was used only for final evaluation.")