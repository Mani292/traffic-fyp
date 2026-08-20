import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


print("=" * 70)
print("TRAFFICSENSE AI - V3 TIME SERIES TRAFFIC PREDICTION")
print("=" * 70)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT = BASE_DIR / "datasets" / "processed" / "traffic_features.csv"
OUTPUT = BASE_DIR / "datasets" / "processed" / "traffic_predictions_v3.csv"
MODEL_OUTPUT = BASE_DIR / "datasets" / "processed" / "traffic_model_v3.pkl"


# ============================================================
# READ DATA
# ============================================================

print("\nReading feature dataset...")

df = pd.read_csv(INPUT)

print("Rows loaded:", len(df))


# ============================================================
# TIME PROCESSING
# ============================================================

df["time"] = pd.to_datetime(
    df["time"],
    format="%H:%M:%S"
)

group_cols = [
    "location",
    "camera",
    "direction"
]

df = df.sort_values(
    group_cols + ["time"]
).reset_index(drop=True)


# ============================================================
# MISSING VEHICLE COUNTS
# ============================================================

vehicle_columns = [
    "car_5min",
    "motorbike_5min",
    "bus_5min",
    "truck_5min"
]

for col in vehicle_columns:
    df[col] = df[col].fillna(0)


# ============================================================
# LAG FEATURES
# ============================================================

print("\nCreating lag features...")

grouped = df.groupby(
    group_cols,
    sort=False
)

df["lag_1"] = grouped["total_vehicles_5min"].shift(1)
df["lag_2"] = grouped["total_vehicles_5min"].shift(2)
df["lag_3"] = grouped["total_vehicles_5min"].shift(3)
df["lag_6"] = grouped["total_vehicles_5min"].shift(6)


# ============================================================
# ROLLING FEATURES
# ============================================================
#
# Calculate rolling values group-by-group explicitly.
# This avoids the pandas 3.x grouped-rolling index issue.
# ============================================================

df["rolling_mean_3"] = (
    grouped["total_vehicles_5min"]
    .transform(
        lambda x: x.shift(1).rolling(
            window=3,
            min_periods=1
        ).mean()
    )
)

df["rolling_mean_6"] = (
    grouped["total_vehicles_5min"]
    .transform(
        lambda x: x.shift(1).rolling(
            window=6,
            min_periods=1
        ).mean()
    )
)

df["rolling_std_3"] = (
    grouped["total_vehicles_5min"]
    .transform(
        lambda x: x.shift(1).rolling(
            window=3,
            min_periods=2
        ).std()
    )
)


# ============================================================
# TIME FEATURES
# ============================================================

df["hour"] = df["time"].dt.hour
df["minute"] = df["time"].dt.minute

df["time_minutes"] = (
    df["hour"] * 60 +
    df["minute"]
)

df["sin_time"] = np.sin(
    2 * np.pi * df["time_minutes"] / 1440
)

df["cos_time"] = np.cos(
    2 * np.pi * df["time_minutes"] / 1440
)


# ============================================================
# TARGET
# ============================================================

print("Creating next-5-minute target...")

df["target_next_5min"] = (
    grouped["total_vehicles_5min"].shift(-1)
)


# ============================================================
# REMOVE INVALID ROWS
# ============================================================

required_columns = [
    "lag_1",
    "lag_2",
    "lag_3",
    "target_next_5min"
]

before = len(df)

df = df.dropna(
    subset=required_columns
).reset_index(drop=True)

print("\nRows after lag/target creation:", len(df))
print("Rows removed:", before - len(df))


# ============================================================
# FEATURES
# ============================================================

numeric_features = [
    "total_vehicles_5min",

    "car_5min",
    "motorbike_5min",
    "bus_5min",
    "truck_5min",

    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",

    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_std_3",

    "hour",
    "minute",
    "time_minutes",

    "sin_time",
    "cos_time",

    "is_morning_peak",
    "is_evening_peak"
]

categorical_features = [
    "location",
    "camera",
    "direction"
]


# Replace any remaining numeric NaN values.
# This mainly handles lag_6 / rolling_std_3 at
# the beginning of each time series.

for col in numeric_features:
    df[col] = df[col].fillna(0)


X = df[
    numeric_features +
    categorical_features
]

y = df["target_next_5min"]


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

print("\n" + "=" * 70)
print("CHRONOLOGICAL TRAIN / TEST SPLIT")
print("=" * 70)


# Rank observations INSIDE each traffic stream.

df["_rank"] = (
    df.groupby(group_cols)
      .cumcount()
)

df["_count"] = (
    df.groupby(group_cols)["time"]
      .transform("count")
)

df["_split_point"] = (
    df["_count"] * 0.80
).astype(int)


train_mask = (
    df["_rank"] < df["_split_point"]
)

test_mask = ~train_mask


X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]


print("Training rows :", len(X_train))
print("Testing rows  :", len(X_test))

print(
    "Training period:",
    df.loc[train_mask, "time"].min().strftime("%H:%M:%S"),
    "→",
    df.loc[train_mask, "time"].max().strftime("%H:%M:%S")
)

print(
    "Testing period :",
    df.loc[test_mask, "time"].min().strftime("%H:%M:%S"),
    "→",
    df.loc[test_mask, "time"].max().strftime("%H:%M:%S")
)


# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ============================================================
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST V3")
print("=" * 70)

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),

        (
            "model",
            RandomForestRegressor(
                n_estimators=400,
                max_depth=16,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


print("Training model...")

model.fit(
    X_train,
    y_train
)

print("Training complete.")


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(
    X_test
)

predictions = np.maximum(
    predictions,
    0
)


# ============================================================
# EVALUATION
# ============================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)


# MAPE excluding zero actual values.

nonzero = y_test != 0

if nonzero.sum() > 0:

    mape = np.mean(
        np.abs(
            (
                y_test[nonzero] -
                predictions[nonzero]
            )
            /
            y_test[nonzero]
        )
    ) * 100

else:

    mape = np.nan


print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

print(f"MAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R²   : {r2:.4f}")
print(f"MAPE : {mape:.2f}%")


# ============================================================
# SAVE RESULTS
# ============================================================

results = df.loc[
    test_mask,
    [
        "location",
        "camera",
        "direction",
        "time",
        "total_vehicles_5min",
        "target_next_5min"
    ]
].copy()

results["predicted_next_5min"] = predictions

results["absolute_error"] = np.abs(
    results["target_next_5min"] -
    results["predicted_next_5min"]
)

results["time"] = results["time"].dt.strftime(
    "%H:%M:%S"
)


# ============================================================
# SAMPLE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)

print(
    results.head(30).to_string(
        index=False
    )
)


# ============================================================
# SAVE CSV
# ============================================================

results.to_csv(
    OUTPUT,
    index=False
)


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_OUTPUT
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("V3 MODEL COMPLETE")
print("=" * 70)

print("\nPredictions:")
print(OUTPUT)

print("\nModel:")
print(MODEL_OUTPUT)

print("\nDone.")