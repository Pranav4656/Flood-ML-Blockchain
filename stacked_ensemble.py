import os
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import TimeSeriesSplit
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
# Factory for fresh base models
# ============================================================

def create_models():
    return {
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


MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "MLP"
]


# ============================================================
# Time-series out-of-fold predictions
# ============================================================

print("\n" + "=" * 60)
print("GENERATING TIME-SERIES OUT-OF-FOLD PREDICTIONS")
print("=" * 60)

# Manual stacking:
# Each OOF prediction is produced by a model trained only on
# earlier dates, then tested on later dates.
tscv = TimeSeriesSplit(n_splits=5)

oof_probability = np.full(
    (len(X_train), len(MODEL_NAMES)),
    np.nan,
    dtype=float
)

fold_records = []

for fold_number, (fit_indices, predict_indices) in enumerate(
    tscv.split(X_train),
    start=1
):

    print(f"\nFold {fold_number}")
    print(
        f"Training rows: {len(fit_indices)} | "
        f"OOF rows: {len(predict_indices)}"
    )

    X_fold_train = X_train.iloc[fit_indices]
    y_fold_train = y_train.iloc[fit_indices]

    X_fold_predict = X_train.iloc[predict_indices]

    fold_records.append({
        "fold": fold_number,
        "train_start": int(fit_indices[0]),
        "train_end": int(fit_indices[-1]),
        "predict_start": int(predict_indices[0]),
        "predict_end": int(predict_indices[-1]),
        "train_rows": len(fit_indices),
        "oof_rows": len(predict_indices)
    })

    models = create_models()

    for model_index, model_name in enumerate(MODEL_NAMES):

        print(f"  Training {model_name}...")

        model = models[model_name]

        model.fit(
            X_fold_train,
            y_fold_train
        )

        oof_probability[predict_indices, model_index] = (
            model.predict_proba(X_fold_predict)[:, 1]
        )


# ============================================================
# Keep only rows that have OOF predictions
# ============================================================

valid_oof_mask = ~np.isnan(
    oof_probability
).any(axis=1)

meta_X_train = oof_probability[
    valid_oof_mask
]

meta_y_train = y_train.iloc[
    np.where(valid_oof_mask)[0]
].to_numpy()

print("\n" + "=" * 60)
print("OOF SUMMARY")
print("=" * 60)

print(
    f"OOF rows available for meta-model: "
    f"{len(meta_X_train)}"
)

print(
    f"Flood positives in OOF rows: "
    f"{int(meta_y_train.sum())}"
)


# ============================================================
# Train meta-model
# ============================================================

meta_model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=20260903
)

meta_model.fit(
    meta_X_train,
    meta_y_train
)


# ============================================================
# Refit base models on ALL training data
# Then generate validation/test probabilities
# ============================================================

print("\n" + "=" * 60)
print("REFITTING BASE MODELS ON FULL TRAINING DATA")
print("=" * 60)

full_models = create_models()

val_probability_matrix = np.zeros(
    (len(X_val), len(MODEL_NAMES)),
    dtype=float
)

test_probability_matrix = np.zeros(
    (len(X_test), len(MODEL_NAMES)),
    dtype=float
)

for model_index, model_name in enumerate(MODEL_NAMES):

    print(f"\nTraining full {model_name}...")

    model = full_models[model_name]

    model.fit(
        X_train,
        y_train
    )

    val_probability_matrix[:, model_index] = (
        model.predict_proba(X_val)[:, 1]
    )

    test_probability_matrix[:, model_index] = (
        model.predict_proba(X_test)[:, 1]
    )


# ============================================================
# Meta-model probabilities
# ============================================================

val_probability = meta_model.predict_proba(
    val_probability_matrix
)[:, 1]

test_probability = meta_model.predict_proba(
    test_probability_matrix
)[:, 1]


# ============================================================
# Validation probability metrics
# ============================================================

val_roc_auc = roc_auc_score(
    y_val,
    val_probability
)

val_pr_auc = average_precision_score(
    y_val,
    val_probability
)

print("\n" + "=" * 60)
print("VALIDATION PROBABILITY METRICS")
print("=" * 60)

print(
    f"ROC-AUC: {val_roc_auc * 100:.4f}%"
)

print(
    f"PR-AUC : {val_pr_auc * 100:.4f}%"
)


# ============================================================
# Threshold selection on validation ONLY
# ============================================================

print("\n" + "=" * 60)
print("SELECTING THRESHOLD USING VALIDATION ONLY")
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

best_row = threshold_df.loc[
    best_index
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
# Final test evaluation
# ============================================================

test_prediction = (
    test_probability >= selected_threshold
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
# Print final test results
# ============================================================

print("\n" + "=" * 60)
print("TIME-AWARE STACKED ENSEMBLE — TEST RESULTS")
print("=" * 60)

print(
    f"Accuracy : {test_accuracy * 100:.4f}%"
)

print(
    f"Precision: {test_precision * 100:.4f}%"
)

print(
    f"Recall   : {test_recall * 100:.4f}%"
)

print(
    f"F1-score : {test_f1 * 100:.4f}%"
)

print(
    f"F2-score : {test_f2 * 100:.4f}%"
)

print(
    f"ROC-AUC  : {test_roc_auc * 100:.4f}%"
)

print(
    f"PR-AUC   : {test_pr_auc * 100:.4f}%"
)

print("\nCONFUSION MATRIX")
print(cm)


# ============================================================
# Save result
# ============================================================

result_df = pd.DataFrame([{
    "Method": "Time-Aware Stacked Ensemble",
    "Selected_Threshold": selected_threshold,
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

result_path = os.path.join(
    RESULTS_DIR,
    "stacked_ensemble_results.csv"
)

result_df.to_csv(
    result_path,
    index=False
)


# ============================================================
# Save threshold search
# ============================================================

threshold_path = os.path.join(
    RESULTS_DIR,
    "stacked_ensemble_validation_thresholds.csv"
)

threshold_df.to_csv(
    threshold_path,
    index=False
)


# ============================================================
# Save OOF predictions
# ============================================================

oof_df = pd.DataFrame(
    oof_probability,
    columns=[
        f"{name}_OOF_Probability"
        for name in MODEL_NAMES
    ]
)

oof_df["actual_flood_event"] = y_train.to_numpy()
oof_df["has_oof_prediction"] = valid_oof_mask

oof_path = os.path.join(
    RESULTS_DIR,
    "stacked_ensemble_oof_predictions.csv"
)

oof_df.to_csv(
    oof_path,
    index=False
)


# ============================================================
# Save fold information
# ============================================================

fold_df = pd.DataFrame(
    fold_records
)

fold_path = os.path.join(
    RESULTS_DIR,
    "stacked_ensemble_time_folds.csv"
)

fold_df.to_csv(
    fold_path,
    index=False
)


# ============================================================
# Save test probabilities
# ============================================================

test_predictions_df = pd.DataFrame({
    "actual_flood_event": y_test,
    "stacked_probability": test_probability,
    "predicted_flood_event": test_prediction
})

test_prediction_path = os.path.join(
    RESULTS_DIR,
    "stacked_ensemble_test_predictions.csv"
)

test_predictions_df.to_csv(
    test_prediction_path,
    index=False
)


# ============================================================
# Final
# ============================================================

print("\n" + "=" * 60)
print("STACKED ENSEMBLE EXPERIMENT COMPLETED")
print("=" * 60)

print("\nSaved:")
print(result_path)
print(threshold_path)
print(oof_path)
print(fold_path)
print(test_prediction_path)