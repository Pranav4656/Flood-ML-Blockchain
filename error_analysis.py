import os
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score

from xgboost import XGBClassifier


# ============================================================
# Paths
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "preprocessed_data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# Load preprocessed data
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
# Train models and collect predictions
# ============================================================

prediction_summary = []
error_rows = []

# Original/default threshold
DEFAULT_THRESHOLD = 0.50

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print(f"ANALYZING: {model_name}")
    print("=" * 60)

    model.fit(X_train, y_train)

    test_probability = model.predict_proba(X_test)[:, 1]

    test_prediction = (
        test_probability >= DEFAULT_THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_prediction
    ).ravel()

    roc_auc = roc_auc_score(
        y_test,
        test_probability
    )

    pr_auc = average_precision_score(
        y_test,
        test_probability
    )

    print(f"ROC-AUC: {roc_auc * 100:.4f}%")
    print(f"PR-AUC : {pr_auc * 100:.4f}%")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    prediction_summary.append({
        "Model": model_name,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    # --------------------------------------------------------
    # Error category for every test row
    # --------------------------------------------------------

    for i in range(len(y_test)):

        actual = int(y_test.iloc[i])
        predicted = int(test_prediction[i])
        probability = float(test_probability[i])

        if actual == 1 and predicted == 1:
            category = "TP"
        elif actual == 0 and predicted == 0:
            category = "TN"
        elif actual == 0 and predicted == 1:
            category = "FP"
        else:
            category = "FN"

        error_rows.append({
            "Model": model_name,
            "Test_Index": i,
            "Actual": actual,
            "Predicted": predicted,
            "Probability": probability,
            "Category": category
        })


# ============================================================
# Save prediction/error table
# ============================================================

error_df = pd.DataFrame(error_rows)

error_path = os.path.join(
    RESULTS_DIR,
    "error_categories_all_models.csv"
)

error_df.to_csv(
    error_path,
    index=False
)


# ============================================================
# Statistical profile of TP/FP/FN/TN
# ============================================================

feature_profiles = []

# Important numeric feature columns from preprocessed data
numeric_feature_candidates = [
    "rainfall_24h_mm",
    "rainfall_7d_mm",
    "rainfall_30d_mm",
    "river_discharge_m3s",
    "water_level_m",
    "water_level_change_24h_m",
    "soil_moisture_pct",
    "elevation_m",
    "drainage_capacity_index",
    "urbanization_pct",
    "impervious_surface_pct",
    "humidity_pct",
    "upstream_reservoir_release_m3s",
    "distance_to_river_km",
    "day_of_year"
]

available_numeric_features = [
    feature
    for feature in numeric_feature_candidates
    if feature in X_test.columns
]

for model_name in models.keys():

    model_errors = error_df[
        error_df["Model"] == model_name
    ]

    for category in ["TP", "TN", "FP", "FN"]:

        indices = model_errors.loc[
            model_errors["Category"] == category,
            "Test_Index"
        ].astype(int).values

        if len(indices) == 0:
            continue

        subset = X_test.iloc[indices]

        for feature in available_numeric_features:

            feature_profiles.append({
                "Model": model_name,
                "Category": category,
                "Feature": feature,
                "Count": len(indices),
                "Mean": subset[feature].mean(),
                "Median": subset[feature].median(),
                "Std": subset[feature].std()
            })


profile_df = pd.DataFrame(
    feature_profiles
)

profile_path = os.path.join(
    RESULTS_DIR,
    "error_group_feature_profiles.csv"
)

profile_df.to_csv(
    profile_path,
    index=False
)


# ============================================================
# Feature importance
# ============================================================

importance_rows = []


# ------------------------------------------------------------
# Random Forest importance
# ------------------------------------------------------------

rf_model = models["Random Forest"]

rf_importance = rf_model.feature_importances_

for feature, importance in zip(
    X_train.columns,
    rf_importance
):
    importance_rows.append({
        "Model": "Random Forest",
        "Feature": feature,
        "Importance": float(importance)
    })


# ------------------------------------------------------------
# XGBoost importance
# ------------------------------------------------------------

xgb_model = models["XGBoost"]

xgb_importance = xgb_model.feature_importances_

for feature, importance in zip(
    X_train.columns,
    xgb_importance
):
    importance_rows.append({
        "Model": "XGBoost",
        "Feature": feature,
        "Importance": float(importance)
    })


# ------------------------------------------------------------
# Logistic Regression absolute coefficient importance
# ------------------------------------------------------------

lr_model = models["Logistic Regression"]

lr_importance = np.abs(
    lr_model.coef_[0]
)

for feature, importance in zip(
    X_train.columns,
    lr_importance
):
    importance_rows.append({
        "Model": "Logistic Regression",
        "Feature": feature,
        "Importance": float(importance)
    })


importance_df = pd.DataFrame(
    importance_rows
)


importance_path = os.path.join(
    RESULTS_DIR,
    "feature_importance_baselines.csv"
)

importance_df.to_csv(
    importance_path,
    index=False
)


# ============================================================
# Top features summary
# ============================================================

print("\n" + "=" * 60)
print("TOP FEATURES")
print("=" * 60)

for model_name in [
    "Random Forest",
    "XGBoost",
    "Logistic Regression"
]:

    print(f"\n{model_name}")

    top_features = (
        importance_df[
            importance_df["Model"] == model_name
        ]
        .sort_values(
            "Importance",
            ascending=False
        )
        .head(15)
    )

    print(
        top_features[
            ["Feature", "Importance"]
        ].to_string(index=False)
    )


# ============================================================
# Error counts
# ============================================================

print("\n" + "=" * 60)
print("ERROR DISTRIBUTION")
print("=" * 60)

error_counts = (
    error_df
    .groupby(["Model", "Category"])
    .size()
    .unstack(fill_value=0)
)

print(error_counts)


# ============================================================
# Final files
# ============================================================

summary_df = pd.DataFrame(
    prediction_summary
)

summary_path = os.path.join(
    RESULTS_DIR,
    "error_analysis_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


print("\n" + "=" * 60)
print("ERROR ANALYSIS COMPLETED")
print("=" * 60)

print("\nGenerated files:")
print(error_path)
print(profile_path)
print(importance_path)
print(summary_path)

print("\nUse these files to determine:")
print("- which features are most influential")
print("- what FN flood cases look like")
print("- what FP false-alarm cases look like")
print("- where baseline models fail")