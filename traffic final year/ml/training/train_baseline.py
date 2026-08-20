import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


# ============================================================
# TRAFFICSENSE AI - BASELINE TRAFFIC PREDICTION MODEL
# ============================================================

print("=" * 70)
print("TRAFFICSENSE AI - BASELINE TRAFFIC PREDICTION")
print("=" * 70)


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

DATA_PATH = Path("../../datasets/processed/traffic_features.csv")

print("\nReading feature dataset...")
df = pd.read_csv(DATA_PATH)

print(f"Rows loaded: {len(df)}")
print(f"Columns: {len(df.columns)}")


# ------------------------------------------------------------
# 2. SORT DATA CHRONOLOGICALLY
# ------------------------------------------------------------

df["time"] = pd.to_datetime(
    df["time"],
    format="%H:%M:%S"
)

df = df.sort_values(
    ["location", "camera", "direction", "time"]
).reset_index(drop=True)


# ------------------------------------------------------------
# 3. CREATE FUTURE TARGET
# ------------------------------------------------------------
# We want to predict traffic volume in the NEXT 5 minutes.
#
# Therefore:
#
# Current features
#       ↓
# Predict next 5-minute traffic
#
# ------------------------------------------------------------

group_cols = ["location", "camera", "direction"]

df["target_next_5min"] = (
    df.groupby(group_cols)["total_vehicles_5min"]
      .shift(-1)
)


# ------------------------------------------------------------
# 4. REMOVE ROWS WITHOUT A FUTURE TARGET
# ------------------------------------------------------------

df = df.dropna(subset=["target_next_5min"]).copy()

print(f"Rows after target creation: {len(df)}")


# ------------------------------------------------------------
# 5. CREATE TIME FEATURES
# ------------------------------------------------------------

df["hour"] = df["time"].dt.hour
df["minute"] = df["time"].dt.minute

# Convert time to minutes from midnight
df["minutes_from_midnight"] = (
    df["hour"] * 60 + df["minute"]
)


# ------------------------------------------------------------
# 6. FEATURES
# ------------------------------------------------------------

numeric_features = [
    "hour",
    "minute",
    "minutes_from_midnight",
    "time_slot",
    "is_morning_peak",
    "is_evening_peak",
    "previous_5min_volume",
    "rolling_15min_volume",
]

categorical_features = [
    "location",
    "camera",
    "direction",
]

features = numeric_features + categorical_features

target = "target_next_5min"


# ------------------------------------------------------------
# 7. REMOVE MISSING FEATURE ROWS
# ------------------------------------------------------------

df = df.dropna(
    subset=numeric_features
).copy()


# ------------------------------------------------------------
# 8. TIME-BASED TRAIN/TEST SPLIT
# ------------------------------------------------------------
#
# IMPORTANT:
# We do NOT randomly split traffic time-series data.
#
# First 80%  -> training
# Last 20%   -> testing
#
# ------------------------------------------------------------

df = df.sort_values(
    ["location", "camera", "direction", "time"]
).reset_index(drop=True)

split_index = int(len(df) * 0.80)

train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

print("\n" + "=" * 70)
print("TRAIN / TEST SPLIT")
print("=" * 70)

print(f"Training rows : {len(train_df)}")
print(f"Testing rows  : {len(test_df)}")

print(
    f"\nTraining period: "
    f"{train_df['time'].min().time()} → "
    f"{train_df['time'].max().time()}"
)

print(
    f"Testing period : "
    f"{test_df['time'].min().time()} → "
    f"{test_df['time'].max().time()}"
)


# ------------------------------------------------------------
# 9. PREPARE X AND Y
# ------------------------------------------------------------

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]


# ------------------------------------------------------------
# 10. PREPROCESS CATEGORICAL FEATURES
# ------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features,
        )
    ],
    remainder="passthrough",
)


# ------------------------------------------------------------
# 11. RANDOM FOREST MODEL
# ------------------------------------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)


# ------------------------------------------------------------
# 12. COMPLETE PIPELINE
# ------------------------------------------------------------

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ]
)


# ------------------------------------------------------------
# 13. TRAIN
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST")
print("=" * 70)

print("Training model...")

pipeline.fit(
    X_train,
    y_train
)

print("Training complete.")


# ------------------------------------------------------------
# 14. PREDICTION
# ------------------------------------------------------------

print("\nGenerating predictions...")

predictions = pipeline.predict(X_test)


# ------------------------------------------------------------
# 15. EVALUATION
# ------------------------------------------------------------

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


print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

print(f"MAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R²   : {r2:.4f}")


# ------------------------------------------------------------
# 16. SHOW SAMPLE PREDICTIONS
# ------------------------------------------------------------

results = test_df[
    [
        "location",
        "camera",
        "direction",
        "time",
        "total_vehicles_5min",
        "target_next_5min",
    ]
].copy()

results["predicted_next_5min"] = predictions

results["absolute_error"] = (
    results["target_next_5min"]
    - results["predicted_next_5min"]
).abs()


print("\n" + "=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)

print(
    results.head(20).to_string(
        index=False
    )
)


# ------------------------------------------------------------
# 17. SAVE PREDICTIONS
# ------------------------------------------------------------

OUTPUT_PATH = Path(
    "../../datasets/processed/"
    "traffic_predictions_baseline.csv"
)

results.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 70)
print("BASELINE MODEL COMPLETE")
print("=" * 70)

print(f"\nPredictions saved to:")
print(OUTPUT_PATH.resolve())

print("\nDone.")