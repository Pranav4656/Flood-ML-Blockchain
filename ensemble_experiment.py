import os
import itertools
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
# Define baseline models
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
# Train models and obtain probabilities
# ============================================================

validation_probabilities = {}
test_probabilities = {}

print("\n" + "=" * 60)
print("TRAINING BASE MODELS FOR ENSEMBLE")
print("=" * 60)

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    validation_probabilities[model_name] = (
        model.predict_proba(X_val)[:, 1]
    )

    test_probabilities[model_name] = (
        model.predict_proba(X_test)[:, 1]
    )

    val_auc = roc_auc_score(
        y_val,
        validation_probabilities[model_name]
    )

    val_pr_auc = average_precision_score(
        y_val,
        validation_probabilities[model_name]
    )

    print(
        f"Validation ROC-AUC: {val_auc * 100:.4f}%"
    )
    print(
        f"Validation PR-AUC : {val_pr_auc * 100:.4f}%"
    )


# ============================================================
# Convert probabilities to arrays
# ============================================================

model_names = list(models.keys())

val_prob_matrix = np.column_stack([
    validation_probabilities[name]
    for name in model_names
])

test_prob_matrix = np.column_stack([
    test_probabilities[name]
    for name in model_names
])


# ============================================================
# Helper functions
# ============================================================

def evaluate_predictions(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        predictions
    )

    return {
        "accuracy": accuracy_score(
            y_true,
            predictions
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "f2": fbeta_score(
            y_true,
            predictions,
            beta=2,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true,
            probabilities
        ),
        "pr_auc": average_precision_score(
            y_true,
            probabilities
        ),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1])
    }


# ============================================================
# Search ensemble weights using VALIDATION ONLY
# ============================================================

print("\n" + "=" * 60)
print("SEARCHING ENSEMBLE WEIGHTS ON VALIDATION SET")
print("=" * 60)

# Candidate weights in steps of 0.25.
# They always sum to 1.0.
candidate_values = [0.0, 0.25, 0.50, 0.75, 1.0]

weight_candidates = []

for weights in itertools.product(
    candidate_values,
    repeat=4
):

    if abs(sum(weights) - 1.0) < 1e-9:
        weight_candidates.append(weights)


best_ensemble = None

for weights in weight_candidates:

    ensemble_val_probability = (
        val_prob_matrix @ np.array(weights)
    )

    # Search threshold using validation set only
    for threshold in np.arange(0.05, 0.91, 0.01):

        result = evaluate_predictions(
            y_val,
            ensemble_val_probability,
            threshold
        )

        # Optimize F2 because flood-event recall
        # is more important than raw accuracy.
        score = result["f2"]

        if (
            best_ensemble is None
            or score > best_ensemble["validation_f2"]
        ):

            best_ensemble = {
                "weights": weights,
                "threshold": float(threshold),
                "validation_f2": score,
                "validation_accuracy": result["accuracy"],
                "validation_precision": result["precision"],
                "validation_recall": result["recall"],
                "validation_f1": result["f1"],
                "validation_roc_auc": result["roc_auc"],
                "validation_pr_auc": result["pr_auc"]
            }


# ============================================================
# Selected ensemble configuration
# ============================================================

weights = np.array(
    best_ensemble["weights"],
    dtype=float
)

selected_threshold = best_ensemble["threshold"]

print("\nSELECTED ENSEMBLE")
print("-" * 60)

for name, weight in zip(model_names, weights):
    print(f"{name}: {weight:.2f}")

print(
    f"\nValidation-selected threshold: "
    f"{selected_threshold:.2f}"
)

print(
    f"Validation F2: "
    f"{best_ensemble['validation_f2'] * 100:.4f}%"
)


# ============================================================
# Final ensemble probabilities
# ============================================================

ensemble_val_probability = (
    val_prob_matrix @ weights
)

ensemble_test_probability = (
    test_prob_matrix @ weights
)


# ============================================================
# Evaluate untouched TEST set
# ============================================================

test_result = evaluate_predictions(
    y_test,
    ensemble_test_probability,
    selected_threshold
)

print("\n" + "=" * 60)
print("ENSEMBLE TEST RESULTS")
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
# Save result
# ============================================================

result_row = {
    "Method": "Weighted Probability Ensemble",
    "Logistic_Regression_Weight": weights[0],
    "Random_Forest_Weight": weights[1],
    "XGBoost_Weight": weights[2],
    "MLP_Weight": weights[3],
    "Selected_Threshold": selected_threshold,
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

result_df = pd.DataFrame([result_row])

output_path = os.path.join(
    RESULTS_DIR,
    "ensemble_results.csv"
)

result_df.to_csv(
    output_path,
    index=False
)


# ============================================================
# Save prediction probabilities
# ============================================================

prediction_df = pd.DataFrame({
    "actual_flood_event": y_test,
    "ensemble_probability": ensemble_test_probability,
    "predicted_flood_event": (
        ensemble_test_probability >= selected_threshold
    ).astype(int)
})

prediction_path = os.path.join(
    RESULTS_DIR,
    "ensemble_test_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)


# ============================================================
# Final output
# ============================================================

print("\n" + "=" * 60)
print("ENSEMBLE EXPERIMENT COMPLETED")
print("=" * 60)

print(f"\nResults saved to:")
print(output_path)

print(f"\nPredictions saved to:")
print(prediction_path)