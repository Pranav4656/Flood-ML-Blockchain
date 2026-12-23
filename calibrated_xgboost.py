import os
import time
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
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
# XGBoost factory
# ============================================================

def make_xgb():
    return XGBClassifier(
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
# Step 1: Generate time-series OOF XGBoost probabilities
# ============================================================

print("\n" + "=" * 60)
print("GENERATING TIME-SERIES OOF XGBOOST PROBABILITIES")
print("=" * 60)

tscv = TimeSeriesSplit(n_splits=5)

oof_probability = np.full(
    len(X_train),
    np.nan,
    dtype=float
)

fold_rows = []

start_time = time.time()

for fold_number, (fit_idx, predict_idx) in enumerate(
    tscv.split(X_train),
    start=1
):

    print(f"\nFold {fold_number}")
    print(
        f"Training rows: {len(fit_idx)} | "
        f"OOF rows: {len(predict_idx)}"
    )

    model = make_xgb()

    model.fit(
        X_train.iloc[fit_idx],
        y_train.iloc[fit_idx]
    )

    oof_probability[predict_idx] = model.predict_proba(
        X_train.iloc[predict_idx]
    )[:, 1]

    fold_rows.append({
        "fold": fold_number,
        "train_rows": len(fit_idx),
        "oof_rows": len(predict_idx),
        "train_start_index": int(fit_idx[0]),
        "train_end_index": int(fit_idx[-1]),
        "oof_start_index": int(predict_idx[0]),
        "oof_end_index": int(predict_idx[-1])
    })


oof_mask = ~np.isnan(oof_probability)

oof_probs = oof_probability[oof_mask]
oof_targets = y_train.to_numpy()[oof_mask]

oof_time = time.time() - start_time

print("\nOOF rows:", len(oof_probs))
print("OOF flood positives:", int(oof_targets.sum()))
print(f"OOF generation time: {oof_time:.2f} seconds")


# ============================================================
# Step 2: Fit probability calibrator using OOF predictions
# ============================================================

print("\n" + "=" * 60)
print("FITTING PROBABILITY CALIBRATOR")
print("=" * 60)

# Logistic regression on logit-transformed probabilities
# = Platt-style calibration.

eps = 1e-6

oof_probs_clipped = np.clip(
    oof_probs,
    eps,
    1 - eps
)

oof_logits = np.log(
    oof_probs_clipped /
    (1 - oof_probs_clipped)
).reshape(-1, 1)

calibrator = LogisticRegression(
    max_iter=2000,
    random_state=20260903
)

calibrator.fit(
    oof_logits,
    oof_targets
)

print("Calibrator fitted successfully.")


# ============================================================
# Step 3: Refit XGBoost on full training data
# ============================================================

print("\n" + "=" * 60)
print("REFITTING XGBOOST ON FULL TRAINING DATA")
print("=" * 60)

final_xgb = make_xgb()

final_xgb.fit(
    X_train,
    y_train
)


# ============================================================
# Raw probabilities
# ============================================================

raw_val_probability = final_xgb.predict_proba(
    X_val
)[:, 1]

raw_test_probability = final_xgb.predict_proba(
    X_test
)[:, 1]


# ============================================================
# Calibration function
# ============================================================

def calibrate_probability(probabilities):

    clipped = np.clip(
        probabilities,
        eps,
        1 - eps
    )

    logits = np.log(
        clipped /
        (1 - clipped)
    ).reshape(-1, 1)

    return calibrator.predict_proba(
        logits
    )[:, 1]


calibrated_val_probability = calibrate_probability(
    raw_val_probability
)

calibrated_test_probability = calibrate_probability(
    raw_test_probability
)


# ============================================================
# Probability-quality metrics
# ============================================================

raw_test_brier = brier_score_loss(
    y_test,
    raw_test_probability
)

raw_test_logloss = log_loss(
    y_test,
    raw_test_probability,
    labels=[0, 1]
)

cal_test_brier = brier_score_loss(
    y_test,
    calibrated_test_probability
)

cal_test_logloss = log_loss(
    y_test,
    calibrated_test_probability,
    labels=[0, 1]
)

raw_test_roc_auc = roc_auc_score(
    y_test,
    raw_test_probability
)

raw_test_pr_auc = average_precision_score(
    y_test,
    raw_test_probability
)

cal_test_roc_auc = roc_auc_score(
    y_test,
    calibrated_test_probability
)

cal_test_pr_auc = average_precision_score(
    y_test,
    calibrated_test_probability
)


print("\n" + "=" * 60)
print("RAW VS CALIBRATED PROBABILITY QUALITY")
print("=" * 60)

print("\nRAW XGBOOST")
print(f"Brier Score: {raw_test_brier:.6f}")
print(f"Log Loss   : {raw_test_logloss:.6f}")
print(f"ROC-AUC    : {raw_test_roc_auc * 100:.4f}%")
print(f"PR-AUC     : {raw_test_pr_auc * 100:.4f}%")

print("\nCALIBRATED XGBOOST")
print(f"Brier Score: {cal_test_brier:.6f}")
print(f"Log Loss   : {cal_test_logloss:.6f}")
print(f"ROC-AUC    : {cal_test_roc_auc * 100:.4f}%")
print(f"PR-AUC     : {cal_test_pr_auc * 100:.4f}%")


# ============================================================
# Step 4: Threshold selection using validation ONLY
# ============================================================

print("\n" + "=" * 60)
print("SELECTING CALIBRATED THRESHOLD USING VALIDATION")
print("=" * 60)

threshold_rows = []

for threshold in np.arange(
    0.05,
    0.91,
    0.01
):

    val_prediction = (
        calibrated_val_probability >= threshold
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

best_idx = threshold_df["f2"].idxmax()

best_row = threshold_df.loc[
    best_idx
]

selected_threshold = float(
    best_row["threshold"]
)

print(
    f"Selected threshold: "
    f"{selected_threshold:.2f}"
)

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
# Step 5: Final test evaluation
# ============================================================

test_prediction = (
    calibrated_test_probability >= selected_threshold
).astype(int)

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

cm = confusion_matrix(
    y_test,
    test_prediction
)

tn, fp, fn, tp = cm.ravel()


# ============================================================
# Print final results
# ============================================================

print("\n" + "=" * 60)
print("CALIBRATED XGBOOST — FINAL TEST RESULTS")
print("=" * 60)

print(
    f"Threshold : {selected_threshold:.2f}"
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
    f"ROC-AUC   : {cal_test_roc_auc * 100:.4f}%"
)

print(
    f"PR-AUC    : {cal_test_pr_auc * 100:.4f}%"
)

print("\nCONFUSION MATRIX")
print(cm)


# ============================================================
# Save results
# ============================================================

result_df = pd.DataFrame([{
    "Method": "Calibrated XGBoost",
    "Selected_Threshold": selected_threshold,
    "Test_Accuracy": test_accuracy,
    "Test_Precision": test_precision,
    "Test_Recall": test_recall,
    "Test_F1": test_f1,
    "Test_F2": test_f2,
    "Test_ROC_AUC": cal_test_roc_auc,
    "Test_PR_AUC": cal_test_pr_auc,
    "Raw_Brier_Score": raw_test_brier,
    "Calibrated_Brier_Score": cal_test_brier,
    "Raw_Log_Loss": raw_test_logloss,
    "Calibrated_Log_Loss": cal_test_logloss,
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp)
}])


result_path = os.path.join(
    RESULTS_DIR,
    "calibrated_xgboost_results.csv"
)

result_df.to_csv(
    result_path,
    index=False
)


threshold_path = os.path.join(
    RESULTS_DIR,
    "calibrated_xgboost_validation_thresholds.csv"
)

threshold_df.to_csv(
    threshold_path,
    index=False
)


oof_df = pd.DataFrame({
    "oof_probability": oof_probability,
    "actual_flood_event": y_train
})

oof_path = os.path.join(
    RESULTS_DIR,
    "calibrated_xgboost_oof_predictions.csv"
)

oof_df.to_csv(
    oof_path,
    index=False
)


fold_df = pd.DataFrame(
    fold_rows
)

fold_path = os.path.join(
    RESULTS_DIR,
    "calibrated_xgboost_time_folds.csv"
)

fold_df.to_csv(
    fold_path,
    index=False
)


prediction_df = pd.DataFrame({
    "actual_flood_event": y_test,
    "raw_probability": raw_test_probability,
    "calibrated_probability": calibrated_test_probability,
    "predicted_flood_event": test_prediction
})

prediction_path = os.path.join(
    RESULTS_DIR,
    "calibrated_xgboost_test_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)


# ============================================================
# Final
# ============================================================

print("\n" + "=" * 60)
print("CALIBRATED XGBOOST EXPERIMENT COMPLETED")
print("=" * 60)

print("\nSaved:")
print(result_path)
print(threshold_path)
print(oof_path)
print(fold_path)
print(prediction_path)