import os
import numpy as np
import pandas as pd

# ============================================================
# Flood Dataset Preprocessing
# ============================================================

INPUT_FILE = "flood_dataset.csv"
OUTPUT_DIR = "preprocessed_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------
if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Could not find {INPUT_FILE}. "
        f"Make sure this script is in the same folder as the CSV."
    )

df = pd.read_csv(INPUT_FILE)

print("\n=== DATASET OVERVIEW ===")
print(f"Shape: {df.shape}")
print(f"Columns: {len(df.columns)}")

# ------------------------------------------------------------
# 2. Basic validation
# ------------------------------------------------------------
required_columns = [
    "station_id",
    "station_name",
    "date",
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
    "land_cover",
    "humidity_pct",
    "upstream_reservoir_release_m3s",
    "distance_to_river_km",
    "day_of_year",
    "flood_event",
]

missing_columns = [c for c in required_columns if c not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# ------------------------------------------------------------
# 3. Convert date
# ------------------------------------------------------------
df["date"] = pd.to_datetime(df["date"], errors="coerce")

if df["date"].isna().any():
    raise ValueError("Invalid date values found.")

# ------------------------------------------------------------
# 4. Sort chronologically
# ------------------------------------------------------------
df = df.sort_values(
    by=["date", "station_id"]
).reset_index(drop=True)

# ------------------------------------------------------------
# 5. Check target
# ------------------------------------------------------------
target_values = sorted(df["flood_event"].dropna().unique().tolist())

if target_values != [0, 1]:
    raise ValueError(
        f"flood_event must contain exactly 0 and 1. Found: {target_values}"
    )

print("\n=== TARGET DISTRIBUTION ===")
target_counts = df["flood_event"].value_counts().sort_index()
print(target_counts)

flood_rate = df["flood_event"].mean() * 100
print(f"Flood-positive rate: {flood_rate:.2f}%")

# ------------------------------------------------------------
# 6. Check missing values
# ------------------------------------------------------------
missing = df.isna().sum()

print("\n=== MISSING VALUES ===")
print(missing[missing > 0])

if missing.sum() == 0:
    print("No missing values found.")

# ------------------------------------------------------------
# 7. Check duplicates
# ------------------------------------------------------------
duplicate_pairs = df.duplicated(
    subset=["station_id", "date"]
).sum()

print("\n=== DUPLICATE CHECK ===")
print(f"Duplicate station/date pairs: {duplicate_pairs}")

if duplicate_pairs != 0:
    raise ValueError("Duplicate station/date pairs detected.")

# ------------------------------------------------------------
# 8. Define features
# ------------------------------------------------------------
categorical_features = [

    "land_cover",
]

numerical_features = [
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
    "day_of_year",
]

target_column = "flood_event"

# ------------------------------------------------------------
# 9. Convert categorical features to one-hot encoding
# ------------------------------------------------------------
categorical_encoded = pd.get_dummies(
    df[categorical_features],
    columns=categorical_features,
    dtype=np.float32
)

# ------------------------------------------------------------
# 10. Numerical features
# ------------------------------------------------------------
numeric_data = df[numerical_features].copy()

# ------------------------------------------------------------
# 11. Chronological split
# ------------------------------------------------------------
unique_dates = np.sort(df["date"].unique())

n_dates = len(unique_dates)

train_end = int(n_dates * 0.70)
val_end = int(n_dates * 0.85)

train_dates = set(unique_dates[:train_end])
val_dates = set(unique_dates[train_end:val_end])
test_dates = set(unique_dates[val_end:])

train_mask = df["date"].isin(train_dates)
val_mask = df["date"].isin(val_dates)
test_mask = df["date"].isin(test_dates)

print("\n=== CHRONOLOGICAL SPLIT ===")

print(
    f"Train dates: {unique_dates[0]} -> "
    f"{unique_dates[train_end - 1]}"
)

print(
    f"Validation dates: {unique_dates[train_end]} -> "
    f"{unique_dates[val_end - 1]}"
)

print(
    f"Test dates: {unique_dates[val_end]} -> "
    f"{unique_dates[-1]}"
)

print(f"\nTrain rows: {train_mask.sum()}")
print(f"Validation rows: {val_mask.sum()}")
print(f"Test rows: {test_mask.sum()}")

# ------------------------------------------------------------
# 12. Standardize numerical features
#     Fit ONLY on training data
# ------------------------------------------------------------
train_numeric = numeric_data.loc[train_mask].astype(np.float64)

train_mean = train_numeric.mean()
train_std = train_numeric.std(ddof=0)

# Prevent division by zero for constant features
train_std = train_std.replace(0, 1.0)

numeric_scaled = (
    numeric_data.astype(np.float64) - train_mean
) / train_std

numeric_scaled = numeric_scaled.astype(np.float32)

# ------------------------------------------------------------
# 13. Combine processed features
# ------------------------------------------------------------
X = pd.concat(
    [
        numeric_scaled.reset_index(drop=True),
        categorical_encoded.reset_index(drop=True),
    ],
    axis=1
)

X.columns = X.columns.astype(str)

y = df[target_column].astype(np.int8)

# ------------------------------------------------------------
# 14. Extract split datasets
# ------------------------------------------------------------
X_train = X.loc[train_mask].reset_index(drop=True)
X_val = X.loc[val_mask].reset_index(drop=True)
X_test = X.loc[test_mask].reset_index(drop=True)

y_train = y.loc[train_mask].reset_index(drop=True)
y_val = y.loc[val_mask].reset_index(drop=True)
y_test = y.loc[test_mask].reset_index(drop=True)

# ------------------------------------------------------------
# 15. Save processed datasets
# ------------------------------------------------------------
X_train.to_csv(
    os.path.join(OUTPUT_DIR, "X_train.csv"),
    index=False
)

X_val.to_csv(
    os.path.join(OUTPUT_DIR, "X_val.csv"),
    index=False
)

X_test.to_csv(
    os.path.join(OUTPUT_DIR, "X_test.csv"),
    index=False
)

y_train.to_csv(
    os.path.join(OUTPUT_DIR, "y_train.csv"),
    index=False
)

y_val.to_csv(
    os.path.join(OUTPUT_DIR, "y_val.csv"),
    index=False
)

y_test.to_csv(
    os.path.join(OUTPUT_DIR, "y_test.csv"),
    index=False
)

# ------------------------------------------------------------
# 16. Save split metadata
# ------------------------------------------------------------
metadata = {
    "total_rows": len(df),
    "total_columns": len(df.columns),
    "train_rows": len(X_train),
    "validation_rows": len(X_val),
    "test_rows": len(X_test),
    "processed_feature_count": X_train.shape[1],
    "flood_positive_rate_percent": flood_rate,
    "train_start": str(unique_dates[0]),
    "train_end": str(unique_dates[train_end - 1]),
    "validation_start": str(unique_dates[train_end]),
    "validation_end": str(unique_dates[val_end - 1]),
    "test_start": str(unique_dates[val_end]),
    "test_end": str(unique_dates[-1]),
}

metadata_df = pd.DataFrame(
    list(metadata.items()),
    columns=["parameter", "value"]
)

metadata_df.to_csv(
    os.path.join(OUTPUT_DIR, "split_metadata.csv"),
    index=False
)

# ------------------------------------------------------------
# 17. Final checks
# ------------------------------------------------------------
print("\n=== PREPROCESSING RESULT ===")
print(f"Original shape: {df.shape}")
print(f"Processed feature count: {X_train.shape[1]}")
print(f"X_train: {X_train.shape}")
print(f"X_val:   {X_val.shape}")
print(f"X_test:  {X_test.shape}")
print(f"y_train: {y_train.shape}")
print(f"y_val:   {y_val.shape}")
print(f"y_test:  {y_test.shape}")

print("\nFiles saved in:")
print(os.path.abspath(OUTPUT_DIR))

print("\nPreprocessing completed successfully.")