import os
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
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
# Evaluate model at a threshold
# ============================================================

def evaluate_threshold(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "f2": fbeta_score(
            y_true, predictions,
            beta=2,
            zero_division=0
        )
    }


# ============================================================
# Run threshold analysis
# ============================================================

selected_results = []
all_threshold_results = []

thresholds = np.arange(0.10, 0.91, 0.01)

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print(f"TRAINING: {model_name}")
    print("=" * 60)

    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    # --------------------------------------------------------
    # Confirm probability-based model performance
    # --------------------------------------------------------

    val_roc_auc = roc_auc_score(y_val, val_prob)
    val_pr_auc = average_precision_score(y_val, val_prob)

    test_roc_auc = roc_auc_score(y_test, test_prob)
    test_pr_auc = average_precision_score(y_test, test_prob)

    print(f"Validation ROC-AUC: {val_roc_auc * 100:.4f}%")
    print(f"Validation PR-AUC : {val_pr_auc * 100:.4f}%")

    # --------------------------------------------------------
    # Find best threshold ONLY on validation set
    # --------------------------------------------------------

    model_thresholds = []

    for threshold in thresholds:

        result = evaluate_threshold(
            y_val,
            val_prob,
            threshold
        )

        result["Model"] = model_name
        all_threshold_results.append(result)
        model_thresholds.append(result)

    threshold_df = pd.DataFrame(model_thresholds)

    # Optimize F2 because missing flood events is more costly
    best_row = threshold_df.loc[
        threshold_df["f2"].idxmax()
    ]

    best_threshold = float(best_row["threshold"])

    print(
        f"\nSelected validation threshold (max F2): "
        f"{best_threshold:.2f}"
    )

    print(
        f"Validation F2: "
        f"{best_row['f2'] * 100:.4f}%"
    )

    # --------------------------------------------------------
    # Apply the selected threshold ONCE to test set
    # --------------------------------------------------------

    test_result = evaluate_threshold(
        y_test,
        test_prob,
        best_threshold
    )

    test_predictions = (
        test_prob >= best_threshold
    ).astype(int)

    cm = confusion_matrix(
        y_test,
        test_predictions
    )

    print("\nTEST RESULTS AT SELECTED THRESHOLD")
    print(
        f"Accuracy : {test_result['accuracy'] * 100:.4f}%"
    )
    print(
        f"Precision: {test_result['precision'] * 100:.4f}%"
    )
    print(
        f"Recall   : {test_result['recall'] * 100:.4f}%"
    )
    print(
        f"F1-score : {test_result['f1'] * 100:.4f}%"
    )
    print(
        f"F2-score : {test_result['f2'] * 100:.4f}%"
    )
    print(
        f"ROC-AUC  : {test_roc_auc * 100:.4f}%"
    )
    print(
        f"PR-AUC   : {test_pr_auc * 100:.4f}%"
    )

    print("\nCONFUSION MATRIX")
    print(cm)

    selected_results.append({
        "Model": model_name,
        "Selected_Threshold": best_threshold,
        "Test_Accuracy": test_result["accuracy"],
        "Test_Precision": test_result["precision"],
        "Test_Recall": test_result["recall"],
        "Test_F1": test_result["f1"],
        "Test_F2": test_result["f2"],
        "Test_ROC_AUC": test_roc_auc,
        "Test_PR_AUC": test_pr_auc,
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1])
    })


# ============================================================
# Save results
# ============================================================

selected_df = pd.DataFrame(selected_results)
all_threshold_df = pd.DataFrame(all_threshold_results)

selected_path = os.path.join(
    RESULTS_DIR,
    "threshold_optimized_results.csv"
)

threshold_path = os.path.join(
    RESULTS_DIR,
    "threshold_scan_validation.csv"
)

selected_df.to_csv(
    selected_path,
    index=False
)

all_threshold_df.to_csv(
    threshold_path,
    index=False
)


# ============================================================
# Final summary
# ============================================================

print("\n" + "=" * 60)
print("THRESHOLD ANALYSIS COMPLETED")
print("=" * 60)

print("\nResults saved to:")
print(selected_path)
print(threshold_path)

print("\nTEST SUMMARY")
print(
    selected_df[
        [
            "Model",
            "Selected_Threshold",
            "Test_Accuracy",
            "Test_Precision",
            "Test_Recall",
            "Test_F1",
            "Test_F2",
            "Test_ROC_AUC",
            "Test_PR_AUC"
        ]
    ].to_string(index=False)
)