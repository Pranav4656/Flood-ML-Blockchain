import os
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
# Calculate training class imbalance
# ============================================================

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

base_scale_pos_weight = negative_count / positive_count

print("\n=== TRAINING CLASS DISTRIBUTION ===")
print(f"Non-flood: {negative_count}")
print(f"Flood    : {positive_count}")
print(f"Base scale_pos_weight: {base_scale_pos_weight:.4f}")


# ============================================================
# Evaluation helper
# ============================================================

def evaluate(y_true, probability, threshold):

    prediction = (
        probability >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        prediction
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(
            y_true, prediction
        ),
        "precision": precision_score(
            y_true, prediction,
            zero_division=0
        ),
        "recall": recall_score(
            y_true, prediction,
            zero_division=0
        ),
        "f1": f1_score(
            y_true, prediction,
            zero_division=0
        ),
        "f2": fbeta_score(
            y_true, prediction,
            beta=2,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probability
        ),
        "pr_auc": average_precision_score(
            y_true, probability
        ),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1])
    }


# ============================================================
# Test several cost weights
# Validation only
# ============================================================

# Values are multiples of the natural class imbalance.
weight_multipliers = [
    0.75,
    1.00,
    1.25,
    1.50,
    2.00,
    2.50
]

thresholds = np.arange(
    0.10,
    0.91,
    0.01
)

validation_candidates = []


for multiplier in weight_multipliers:

    scale_pos_weight = (
        base_scale_pos_weight * multiplier
    )

    print("\n" + "=" * 60)
    print(
        f"TRAINING COST-SENSITIVE XGBOOST"
        f" | multiplier={multiplier:.2f}"
        f" | weight={scale_pos_weight:.4f}"
    )
    print("=" * 60)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=20260903,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    val_probability = model.predict_proba(
        X_val
    )[:, 1]

    for threshold in thresholds:

        result = evaluate(
            y_val,
            val_probability,
            threshold
        )

        result["weight_multiplier"] = multiplier
        result["scale_pos_weight"] = scale_pos_weight

        validation_candidates.append(result)


# ============================================================
# Select configuration using validation F2
# ============================================================

validation_df = pd.DataFrame(
    validation_candidates
)

best_index = validation_df["f2"].idxmax()

best = validation_df.loc[
    best_index
]

best_multiplier = float(
    best["weight_multiplier"]
)

best_scale_pos_weight = float(
    best["scale_pos_weight"]
)

best_threshold = float(
    best["threshold"]
)

print("\n" + "=" * 60)
print("SELECTED CONFIGURATION")
print("=" * 60)

print(
    f"Weight multiplier: {best_multiplier:.2f}"
)

print(
    f"scale_pos_weight: {best_scale_pos_weight:.4f}"
)

print(
    f"Validation threshold: {best_threshold:.2f}"
)

print(
    f"Validation F2: "
    f"{best['f2'] * 100:.4f}%"
)

print(
    f"Validation recall: "
    f"{best['recall'] * 100:.4f}%"
)

print(
    f"Validation precision: "
    f"{best['precision'] * 100:.4f}%"
)


# ============================================================
# Retrain selected model
# ============================================================

print("\n" + "=" * 60)
print("RETRAINING SELECTED MODEL")
print("=" * 60)

final_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=best_scale_pos_weight,
    random_state=20260903,
    n_jobs=-1
)

final_model.fit(
    X_train,
    y_train
)


# ============================================================
# Final test evaluation
# ============================================================

test_probability = final_model.predict_proba(
    X_test
)[:, 1]

test_result = evaluate(
    y_test,
    test_probability,
    best_threshold
)


print("\n" + "=" * 60)
print("COST-SENSITIVE XGBOOST — TEST RESULTS")
print("=" * 60)

print(
    f"Accuracy : "
    f"{test_result['accuracy'] * 100:.4f}%"
)

print(
    f"Precision: "
    f"{test_result['precision'] * 100:.4f}%"
)

print(
    f"Recall   : "
    f"{test_result['recall'] * 100:.4f}%"
)

print(
    f"F1-score : "
    f"{test_result['f1'] * 100:.4f}%"
)

print(
    f"F2-score : "
    f"{test_result['f2'] * 100:.4f}%"
)

print(
    f"ROC-AUC  : "
    f"{test_result['roc_auc'] * 100:.4f}%"
)

print(
    f"PR-AUC   : "
    f"{test_result['pr_auc'] * 100:.4f}%"
)

print("\nCONFUSION MATRIX")

print(
    np.array([
        [test_result["TN"], test_result["FP"]],
        [test_result["FN"], test_result["TP"]]
    ])
)


# ============================================================
# Save results
# ============================================================

result_row = {
    "Method": "Cost-Sensitive XGBoost",
    "Weight_Multiplier": best_multiplier,
    "Scale_Pos_Weight": best_scale_pos_weight,
    "Selected_Threshold": best_threshold,
    "Test_Accuracy": test_result["accuracy"],
    "Test_Precision": test_result["precision"],
    "Test_Recall": test_result["recall"],
    "Test_F1": test_result["f1"],
    "Test_F2": test_result["f2"],
    "Test_ROC_AUC": test_result["roc_auc"],
    "Test_PR_AUC": test_result["pr_auc"],
    "TN": test_result["TN"],
    "FP": test_result["FP"],
    "FN": test_result["FN"],
    "TP": test_result["TP"]
}

result_df = pd.DataFrame(
    [result_row]
)

result_path = os.path.join(
    RESULTS_DIR,
    "cost_sensitive_xgboost_results.csv"
)

result_df.to_csv(
    result_path,
    index=False
)


# Save validation search
validation_path = os.path.join(
    RESULTS_DIR,
    "cost_sensitive_xgboost_validation_search.csv"
)

validation_df.to_csv(
    validation_path,
    index=False
)


# Save test probabilities
prediction_df = pd.DataFrame({
    "actual_flood_event": y_test,
    "probability": test_probability,
    "predicted_flood_event": (
        test_probability >= best_threshold
    ).astype(int)
})

prediction_path = os.path.join(
    RESULTS_DIR,
    "cost_sensitive_xgboost_test_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)


print("\n" + "=" * 60)
print("EXPERIMENT COMPLETED")
print("=" * 60)

print(f"\nResults:")
print(result_path)

print(f"\nValidation search:")
print(validation_path)

print(f"\nTest predictions:")
print(prediction_path)