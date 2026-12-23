import os
import time
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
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

y_train = load_csv("y_train.csv").iloc[:, 0]
y_val = load_csv("y_val.csv").iloc[:, 0]
y_test = load_csv("y_test.csv").iloc[:, 0]

print("\n=== DATA LOADED ===")
print(f"X_train: {X_train.shape}")
print(f"X_val:   {X_val.shape}")
print(f"X_test:  {X_test.shape}")

print(f"\ny_train positives: {int(y_train.sum())}")
print(f"y_val positives:   {int(y_val.sum())}")
print(f"y_test positives:  {int(y_test.sum())}")


# ============================================================
# Evaluation
# ============================================================

def evaluate_model(model_name, model):

    print("\n" + "=" * 60)
    print(f"TRAINING: {model_name}")
    print("=" * 60)

    start_time = time.time()

    model.fit(X_train, y_train)

    train_time = time.time() - start_time

    # Predictions
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    # Probabilities
    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    # -------------------------
    # Validation metrics
    # -------------------------

    val_accuracy = accuracy_score(y_val, val_pred)
    val_precision = precision_score(y_val, val_pred, zero_division=0)
    val_recall = recall_score(y_val, val_pred, zero_division=0)
    val_f1 = f1_score(y_val, val_pred, zero_division=0)
    val_auc = roc_auc_score(y_val, val_prob)
    val_pr_auc = average_precision_score(y_val, val_prob)

    # -------------------------
    # Test metrics
    # -------------------------

    test_accuracy = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, test_prob)
    test_pr_auc = average_precision_score(y_test, test_prob)

    cm = confusion_matrix(y_test, test_pred)

    # -------------------------
    # Print
    # -------------------------

    print(f"Training time: {train_time:.2f} seconds")

    print("\nVALIDATION RESULTS")
    print(f"Accuracy : {val_accuracy * 100:.4f}%")
    print(f"Precision: {val_precision * 100:.4f}%")
    print(f"Recall   : {val_recall * 100:.4f}%")
    print(f"F1-score : {val_f1 * 100:.4f}%")
    print(f"ROC-AUC  : {val_auc * 100:.4f}%")
    print(f"PR-AUC   : {val_pr_auc * 100:.4f}%")

    print("\nTEST RESULTS")
    print(f"Accuracy : {test_accuracy * 100:.4f}%")
    print(f"Precision: {test_precision * 100:.4f}%")
    print(f"Recall   : {test_recall * 100:.4f}%")
    print(f"F1-score : {test_f1 * 100:.4f}%")
    print(f"ROC-AUC  : {test_auc * 100:.4f}%")
    print(f"PR-AUC   : {test_pr_auc * 100:.4f}%")

    print("\nCONFUSION MATRIX")
    print(cm)

    return {
        "Model": model_name,
        "Test_Accuracy": test_accuracy,
        "Test_Precision": test_precision,
        "Test_Recall": test_recall,
        "Test_F1": test_f1,
        "Test_ROC_AUC": test_auc,
        "Test_PR_AUC": test_pr_auc,
        "Train_Time_Seconds": train_time,
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1])
    }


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

results = []

for model_name, model in models.items():

    try:
        result = evaluate_model(model_name, model)
        results.append(result)

    except Exception as e:
        print(f"\nERROR in {model_name}:")
        print(repr(e))


# ============================================================
# Save results
# ============================================================

if results:

    results_df = pd.DataFrame(results)

    output_file = os.path.join(
        RESULTS_DIR,
        "additional_baseline_results.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 60)
    print("ADDITIONAL BASELINE EXPERIMENT COMPLETED")
    print("=" * 60)

    print(f"\nResults saved to:")
    print(output_file)

    print("\nTEST SUMMARY")
    print(
        results_df[
            [
                "Model",
                "Test_Accuracy",
                "Test_Precision",
                "Test_Recall",
                "Test_F1",
                "Test_ROC_AUC",
                "Test_PR_AUC"
            ]
        ].to_string(index=False)
    )

else:
    print("\nNo model completed successfully.")