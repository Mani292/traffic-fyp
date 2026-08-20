import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


# ============================================================
# TRAFFICSENSE AI - BASELINE V2
# NEXT 5-MINUTE TRAFFIC PREDICTION
# ============================================================

print("=" * 70)
print("TRAFFICSENSE AI - BASELINE V2")
print("=" * 70)


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

DATA_PATH = Path("../../datasets/processed/traffic_features.csv")

print("\nReading feature dataset...")
df = pd.read_csv(DATA_PATH)

print(f"Rows loaded: {len(df)}")


# ------------------------------------------------------------
# 2. CONVERT TIME
# ------------------------------------------------------------

df["time"] = pd.to_datetime(
    df["time"],
    format="%H:%M:%S"
)

df = df.sort_values(
    ["location", "camera", "direction", "time"]
).reset_index(drop=True)


# ------------------------------------------------------------
# 3. CREATE TEMPORAL FEATURES
# ------------------------------------------------------------

group_cols = [
    "location",
    "camera",
    "direction"
]

# Current 5-minute traffic
df["current_volume"] = df["total_vehicles_5min"]


# Previous 5-minute traffic
df["previous_5min_volume"] = (
    df.groupby(group_cols)["current_volume"]
      .shift(1)
)


# Previous 10-minute traffic
df["previous_10min_volume"] = (
    df.groupby(group_cols)["current_volume"]
      .shift(2)
)


# Previous 15-minute traffic
df["previous_15min_volume"] = (
    df.groupby(group_cols)["current_volume"]
      .shift(3)
)


# Rolling 15-minute average
df["rolling_15min_volume"] = (
    df.groupby(group_cols)["current_volume"]
      .transform(
          lambda x: x.shift(1).rolling(
              window=3,
              min_periods=1
          ).mean()
      )
)


# Rolling 30-minute average
df["rolling_30min_volume"] = (
    df.groupby(group_cols)["current_volume"]
      .transform(
          lambda x: x.shift(1).rolling(
              window=6,
              min_periods=1
          ).mean()
      )
)


# ------------------------------------------------------------
# 4. TRAFFIC CHANGE FEATURES
# ------------------------------------------------------------

df["traffic_change"] = (
    df["current_volume"]
    - df["previous_5min_volume"]
)


df["traffic_growth_rate"] = np.where(
    df["previous_5min_volume"] > 0,
    (
        (df["current_volume"]
         - df["previous_5min_volume"])
        / df["previous_5min_volume"]
    ),
    0
)


# ------------------------------------------------------------
# 5. TIME FEATURES
# ------------------------------------------------------------

df["hour"] = df["time"].dt.hour
df["minute"] = df["time"].dt.minute

df["minutes_from_midnight"] = (
    df["hour"] * 60 + df["minute"]
)


# ------------------------------------------------------------
# 6. CREATE FUTURE TARGET
# ------------------------------------------------------------

df["target_next_5min"] = (
    df.groupby(group_cols)["current_volume"]
      .shift(-1)
)


# ------------------------------------------------------------
# 7. REMOVE INVALID ROWS
# ------------------------------------------------------------

df = df.dropna(
    subset=[
        "target_next_5min",
        "previous_5min_volume",
        "previous_10min_volume",
        "previous_15min_volume",
    ]
).copy()


print(f"Rows after feature creation: {len(df)}")


# ------------------------------------------------------------
# 8. TRUE CHRONOLOGICAL SPLIT
# ------------------------------------------------------------
#
# IMPORTANT:
# Split EACH traffic series independently.
#
# Every location/camera/direction combination gets:
#
#     first 80% -> training
#     last 20%  -> testing
#
# ------------------------------------------------------------

train_parts = []
test_parts = []

for key, group in df.groupby(group_cols):

    group = group.sort_values("time").copy()

    split = int(len(group) * 0.80)

    train_parts.append(
        group.iloc[:split]
    )

    test_parts.append(
        group.iloc[split:]
    )


train_df = pd.concat(
    train_parts,
    ignore_index=True
)

test_df = pd.concat(
    test_parts,
    ignore_index=True
)


print("\n" + "=" * 70)
print("CHRONOLOGICAL TRAIN / TEST SPLIT")
print("=" * 70)

print(f"Training rows : {len(train_df)}")
print(f"Testing rows  : {len(test_df)}")

print(
    f"\nExample training period: "
    f"{train_df['time'].min().strftime('%H:%M:%S')} → "
    f"{train_df['time'].max().strftime('%H:%M:%S')}"
)

print(
    f"Example testing period : "
    f"{test_df['time'].min().strftime('%H:%M:%S')} → "
    f"{test_df['time'].max().strftime('%H:%M:%S')}"
)


# ------------------------------------------------------------
# 9. FEATURES
# ------------------------------------------------------------

numeric_features = [
    "hour",
    "minute",
    "minutes_from_midnight",
    "time_slot",
    "is_morning_peak",
    "is_evening_peak",
    "current_volume",
    "previous_5min_volume",
    "previous_10min_volume",
    "previous_15min_volume",
    "rolling_15min_volume",
    "rolling_30min_volume",
    "traffic_change",
    "traffic_growth_rate",
]

categorical_features = [
    "location",
    "camera",
    "direction",
]

features = (
    numeric_features
    + categorical_features
)

target = "target_next_5min"


# ------------------------------------------------------------
# 10. PREPARE TRAINING DATA
# ------------------------------------------------------------

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]


# ------------------------------------------------------------
# 11. PREPROCESS CATEGORICAL VARIABLES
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
# 12. RANDOM FOREST
# ------------------------------------------------------------

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=18,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)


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
print("TRAINING RANDOM FOREST V2")
print("=" * 70)

pipeline.fit(
    X_train,
    y_train
)

print("Training complete.")


# ------------------------------------------------------------
# 14. PREDICT
# ------------------------------------------------------------

print("\nGenerating predictions...")

predictions = pipeline.predict(
    X_test
)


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


# Mean Absolute Percentage Error
# Only calculate where actual traffic > 0

actual = y_test.to_numpy()

valid = actual > 0

if valid.sum() > 0:

    mape = np.mean(
        np.abs(
            (
                actual[valid]
                - predictions[valid]
            )
            / actual[valid]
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


# ------------------------------------------------------------
# 16. SAMPLE PREDICTIONS
# ------------------------------------------------------------

results = test_df[
    [
        "location",
        "camera",
        "direction",
        "time",
        "current_volume",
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

display_columns = [
    "location",
    "camera",
    "direction",
    "time",
    "current_volume",
    "target_next_5min",
    "predicted_next_5min",
    "absolute_error",
]

print(
    results[
        display_columns
    ]
    .head(25)
    .to_string(index=False)
)


# ------------------------------------------------------------
# 17. SAVE RESULTS
# ------------------------------------------------------------

OUTPUT_PATH = Path(
    "../../datasets/processed/"
    "traffic_predictions_baseline_v2.csv"
)

results.to_csv(
    OUTPUT_PATH,
    index=False
)


# ------------------------------------------------------------
# 18. SAVE MODEL
# ------------------------------------------------------------

import joblib

MODEL_PATH = Path(
    "../../datasets/processed/"
    "traffic_baseline_v2.pkl"
)

joblib.dump(
    pipeline,
    MODEL_PATH
)


# ------------------------------------------------------------
# COMPLETE
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("BASELINE V2 COMPLETE")
print("=" * 70)

print("\nPredictions:")
print(OUTPUT_PATH.resolve())

print("\nModel:")
print(MODEL_PATH.resolve())

print("\nDone.")