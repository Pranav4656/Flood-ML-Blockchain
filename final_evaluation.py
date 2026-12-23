import os
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")


# ============================================================
# LOAD MODEL RESULTS
# ============================================================

baseline_path = os.path.join(
    RESULTS_DIR,
    "additional_baseline_results.csv"
)

stacked_path = os.path.join(
    RESULTS_DIR,
    "stacked_ensemble_results.csv"
)

cost_path = os.path.join(
    RESULTS_DIR,
    "cost_sensitive_xgboost_results.csv"
)

calibrated_path = os.path.join(
    RESULTS_DIR,
    "calibrated_xgboost_results.csv"
)

final_path = os.path.join(
    RESULTS_DIR,
    "final_model_results.csv"
)


# ============================================================
# BASELINE RESULTS
# ============================================================

baseline = pd.read_csv(
    baseline_path
)

baseline_clean = baseline[[
    "Model",
    "Test_Accuracy",
    "Test_Precision",
    "Test_Recall",
    "Test_F1",
    "Test_ROC_AUC",
    "Test_PR_AUC"
]].copy()

baseline_clean["Method_Type"] = "Baseline"


# ============================================================
# ADD EXPERIMENTAL METHODS
# ============================================================

extra_rows = []


if os.path.exists(
    stacked_path
):

    stacked = pd.read_csv(
        stacked_path
    )

    row = stacked.iloc[0]

    extra_rows.append({
        "Model": "Time-Aware Stacked Ensemble",
        "Test_Accuracy": row["Test_Accuracy"],
        "Test_Precision": row["Test_Precision"],
        "Test_Recall": row["Test_Recall"],
        "Test_F1": row["Test_F1"],
        "Test_ROC_AUC": row["Test_ROC_AUC"],
        "Test_PR_AUC": row["Test_PR_AUC"],
        "Method_Type": "Experiment"
    })


if os.path.exists(
    cost_path
):

    cost = pd.read_csv(
        cost_path
    )

    row = cost.iloc[0]

    extra_rows.append({
        "Model": "Cost-Sensitive XGBoost",
        "Test_Accuracy": row["Test_Accuracy"],
        "Test_Precision": row["Test_Precision"],
        "Test_Recall": row["Test_Recall"],
        "Test_F1": row["Test_F1"],
        "Test_ROC_AUC": row["Test_ROC_AUC"],
        "Test_PR_AUC": row["Test_PR_AUC"],
        "Method_Type": "Experiment"
    })


if os.path.exists(
    calibrated_path
):

    calibrated = pd.read_csv(
        calibrated_path
    )

    row = calibrated.iloc[0]

    extra_rows.append({
        "Model": "Calibrated XGBoost",
        "Test_Accuracy": row["Test_Accuracy"],
        "Test_Precision": row["Test_Precision"],
        "Test_Recall": row["Test_Recall"],
        "Test_F1": row["Test_F1"],
        "Test_ROC_AUC": row["Test_ROC_AUC"],
        "Test_PR_AUC": row["Test_PR_AUC"],
        "Method_Type": "Experiment"
    })


# ============================================================
# FINAL XGBOOST
# ============================================================

if os.path.exists(
    final_path
):

    final = pd.read_csv(
        final_path
    )

    row = final.iloc[0]

    extra_rows.append({
        "Model": "Final XGBoost (Threshold Optimized)",
        "Test_Accuracy": row["Test_Accuracy"],
        "Test_Precision": row["Test_Precision"],
        "Test_Recall": row["Test_Recall"],
        "Test_F1": row["Test_F1"],
        "Test_ROC_AUC": row["Test_ROC_AUC"],
        "Test_PR_AUC": row["Test_PR_AUC"],
        "Method_Type": "Final"
    })


# ============================================================
# COMBINE
# ============================================================

extra_df = pd.DataFrame(
    extra_rows
)

all_results = pd.concat(
    [
        baseline_clean,
        extra_df
    ],
    ignore_index=True
)


# ============================================================
# CONVERT TO PERCENTAGES
# ============================================================

percentage_columns = [
    "Test_Accuracy",
    "Test_Precision",
    "Test_Recall",
    "Test_F1",
    "Test_ROC_AUC",
    "Test_PR_AUC"
]

display_results = all_results.copy()

for column in percentage_columns:

    display_results[column] = (
        display_results[column] * 100
    ).round(2)


# ============================================================
# PRINT MODEL COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("FINAL ML MODEL COMPARISON")
print("=" * 80)

print(
    display_results.to_string(
        index=False
    )
)


# ============================================================
# BEST MODELS
# ============================================================

print("\n" + "=" * 80)
print("BEST RESULTS BY METRIC")
print("=" * 80)

for column in percentage_columns:

    best_index = all_results[column].idxmax()

    best_model = all_results.loc[
        best_index,
        "Model"
    ]

    best_value = (
        all_results.loc[
            best_index,
            column
        ] * 100
    )

    metric_name = (
        column
        .replace("Test_", "")
        .replace("_", "-")
    )

    print(
        f"{metric_name:12s}: "
        f"{best_model} "
        f"({best_value:.2f}%)"
    )


# ============================================================
# BLOCKCHAIN RESULTS
# ============================================================

batch_path = os.path.join(
    RESULTS_DIR,
    "batch_blockchain_results.csv"
)

blockchain_metrics = {}


if os.path.exists(
    batch_path
):

    blockchain = pd.read_csv(
        batch_path
    )

    total_records = len(
        blockchain
    )

    verified_records = int(
        blockchain["verification_passed"].sum()
    )

    successful_transactions = int(
        blockchain["transaction_hash"].notna().sum()
    )

    total_gas = (
        blockchain["gas_used"]
        .dropna()
        .sum()
    )

    average_gas = (
        blockchain["gas_used"]
        .dropna()
        .mean()
    )

    verification_rate = (
        verified_records /
        total_records
        if total_records > 0
        else 0
    )

    blockchain_metrics = {
        "total_records": total_records,
        "successful_transactions":
            successful_transactions,
        "verified_records":
            verified_records,
        "verification_rate":
            verification_rate,
        "total_gas_used":
            int(total_gas),
        "average_gas_used":
            float(average_gas)
            if pd.notna(average_gas)
            else 0
    }


    print("\n" + "=" * 80)
    print("BLOCKCHAIN PERFORMANCE")
    print("=" * 80)

    print(
        f"Total records       : "
        f"{total_records}"
    )

    print(
        f"Transactions        : "
        f"{successful_transactions}"
    )

    print(
        f"Verified records    : "
        f"{verified_records}"
    )

    print(
        f"Verification rate   : "
        f"{verification_rate * 100:.2f}%"
    )

    print(
        f"Total gas used      : "
        f"{int(total_gas)}"
    )

    print(
        f"Average gas/record  : "
        f"{average_gas:.2f}"
    )


# ============================================================
# SAVE FINAL TABLE
# ============================================================

final_table_path = os.path.join(
    RESULTS_DIR,
    "final_ml_comparison.csv"
)

display_results.to_csv(
    final_table_path,
    index=False
)


# ============================================================
# SAVE BLOCKCHAIN METRICS
# ============================================================

blockchain_table_path = os.path.join(
    RESULTS_DIR,
    "final_blockchain_metrics.csv"
)

if blockchain_metrics:

    blockchain_df = pd.DataFrame([
        blockchain_metrics
    ])

    blockchain_df.to_csv(
        blockchain_table_path,
        index=False
    )


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 80)
print("FINAL EVALUATION COMPLETED")
print("=" * 80)

print("\nSaved:")
print(final_table_path)

if blockchain_metrics:
    print(blockchain_table_path)