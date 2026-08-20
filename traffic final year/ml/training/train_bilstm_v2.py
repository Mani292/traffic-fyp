"""
TRAFFICSENSE AI - BiLSTM V2
5-minute traffic-volume prediction

Input:
    ../../datasets/processed/traffic_features.csv

Output:
    ../../datasets/processed/traffic_predictions_bilstm_v2.csv
    ../../datasets/processed/traffic_bilstm_v2.keras
    ../../datasets/processed/scaler_bilstm_v2.pkl
"""

import os
import random
import pickle
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Bidirectional,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

LOOKBACK = 12          # 12 x 5 minutes = 1 hour
TEST_RATIO = 0.20
EPOCHS = 100
BATCH_SIZE = 16

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

INPUT_FILE = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "traffic_features.csv"
)

PREDICTION_FILE = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "traffic_predictions_bilstm_v2.csv"
)

MODEL_FILE = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "traffic_bilstm_v2.keras"
)

SCALER_FILE = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "scaler_bilstm_v2.pkl"
)

# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("TRAFFICSENSE AI - BiLSTM V2")
print("=" * 70)

# ============================================================
# LOAD DATA
# ============================================================

print()
print("Reading feature dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Rows loaded: {len(df)}")

required_columns = [
    "location",
    "camera",
    "direction",
    "time",
    "car_5min",
    "motorbike_5min",
    "bus_5min",
    "truck_5min",
    "total_vehicles_5min",
    "hour",
    "minute",
    "time_slot",
    "is_morning_peak",
    "is_evening_peak",
    "previous_5min_volume",
    "rolling_15min_volume"
]

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# ============================================================
# BASIC CLEANING
# ============================================================

print()
print("Cleaning data...")

df["time"] = df["time"].astype(str)

# Convert numeric columns
numeric_columns = [
    "car_5min",
    "motorbike_5min",
    "bus_5min",
    "truck_5min",
    "total_vehicles_5min",
    "hour",
    "minute",
    "time_slot",
    "is_morning_peak",
    "is_evening_peak",
    "previous_5min_volume",
    "rolling_15min_volume"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Vehicle counts should never be negative
vehicle_columns = [
    "car_5min",
    "motorbike_5min",
    "bus_5min",
    "truck_5min",
    "total_vehicles_5min"
]

for col in vehicle_columns:
    df[col] = df[col].clip(lower=0)

# Missing vehicle values are treated as zero
for col in vehicle_columns:
    df[col] = df[col].fillna(0)

df["previous_5min_volume"] = (
    df["previous_5min_volume"].fillna(0)
)

df["rolling_15min_volume"] = (
    df["rolling_15min_volume"].fillna(
        df["total_vehicles_5min"]
    )
)

# ============================================================
# TIME CONVERSION
# ============================================================

df["_time"] = pd.to_datetime(
    df["time"],
    format="%H:%M:%S",
    errors="coerce"
)

df = df.dropna(subset=["_time"])

# ============================================================
# SORT
# ============================================================

group_cols = [
    "location",
    "camera",
    "direction"
]

df = df.sort_values(
    group_cols + ["_time"]
).reset_index(drop=True)

# ============================================================
# CREATE NEXT-5-MINUTE TARGET
# ============================================================

print()
print("Creating next-5-minute target...")

# IMPORTANT:
# shift(-1) is performed separately for every
# location/camera/direction time series.

df["target_next_5min"] = (
    df.groupby(group_cols, sort=False)[
        "total_vehicles_5min"
    ].shift(-1)
)

# ============================================================
# CREATE LAG FEATURES
# ============================================================

print("Creating temporal lag features...")

# We deliberately DO NOT use:
#
# groupby.apply(..., include_groups=True)
#
# because newer pandas versions reject include_groups=True.

lag_source_columns = [
    "total_vehicles_5min",
    "car_5min",
    "motorbike_5min",
    "bus_5min",
    "truck_5min"
]

lag_values = {}

for col in lag_source_columns:

    for lag in [1, 2, 3, 6, 12]:

        new_col = f"{col}_lag_{lag}"

        lag_values[new_col] = (
            df.groupby(
                group_cols,
                sort=False
            )[col].shift(lag)
        )

for col, values in lag_values.items():
    df[col] = values

# ============================================================
# ROLLING FEATURES
# ============================================================

print("Creating rolling traffic features...")

# Again, avoid groupby.apply().
# Calculate each group's rolling statistics explicitly.

rolling_3 = np.full(len(df), np.nan)
rolling_6 = np.full(len(df), np.nan)
rolling_12 = np.full(len(df), np.nan)

group_indices = df.groupby(
    group_cols,
    sort=False
).groups

for _, indices in group_indices.items():

    # indices are original dataframe indices
    values = df.loc[
        indices,
        "total_vehicles_5min"
    ].astype(float)

    rolling_3[indices] = (
        values
        .rolling(
            window=3,
            min_periods=1
        )
        .mean()
        .values
    )

    rolling_6[indices] = (
        values
        .rolling(
            window=6,
            min_periods=1
        )
        .mean()
        .values
    )

    rolling_12[indices] = (
        values
        .rolling(
            window=12,
            min_periods=1
        )
        .mean()
        .values
    )

df["rolling_3_volume"] = rolling_3
df["rolling_6_volume"] = rolling_6
df["rolling_12_volume"] = rolling_12

# ============================================================
# TIME FEATURES
# ============================================================

print("Creating time features...")

df["hour_sin"] = np.sin(
    2 * np.pi * df["hour"] / 24.0
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["hour"] / 24.0
)

df["minute_sin"] = np.sin(
    2 * np.pi * df["minute"] / 60.0
)

df["minute_cos"] = np.cos(
    2 * np.pi * df["minute"] / 60.0
)

# ============================================================
# REMOVE INVALID ROWS
# ============================================================

before = len(df)

df = df.dropna(
    subset=[
        "target_next_5min",
        "total_vehicles_5min_lag_1",
        "total_vehicles_5min_lag_2",
        "total_vehicles_5min_lag_3",
        "total_vehicles_5min_lag_6",
        "total_vehicles_5min_lag_12"
    ]
).reset_index(drop=True)

print()
print(f"Rows after feature creation: {len(df)}")
print(f"Rows removed: {before - len(df)}")

# ============================================================
# FEATURE LIST
# ============================================================

feature_columns = [

    # Current traffic
    "total_vehicles_5min",
    "car_5min",
    "motorbike_5min",
    "bus_5min",
    "truck_5min",

    # Lag traffic
    "total_vehicles_5min_lag_1",
    "total_vehicles_5min_lag_2",
    "total_vehicles_5min_lag_3",
    "total_vehicles_5min_lag_6",
    "total_vehicles_5min_lag_12",

    # Vehicle-specific lags
    "car_5min_lag_1",
    "motorbike_5min_lag_1",
    "bus_5min_lag_1",
    "truck_5min_lag_1",

    "car_5min_lag_3",
    "motorbike_5min_lag_3",
    "bus_5min_lag_3",
    "truck_5min_lag_3",

    # Rolling traffic
    "rolling_3_volume",
    "rolling_6_volume",
    "rolling_12_volume",

    # Existing features
    "previous_5min_volume",
    "rolling_15min_volume",

    # Time
    "hour",
    "minute",
    "time_slot",
    "is_morning_peak",
    "is_evening_peak",

    # Cyclic time
    "hour_sin",
    "hour_cos",
    "minute_sin",
    "minute_cos"
]

# Make sure everything exists
missing_features = [
    c for c in feature_columns
    if c not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing feature columns: {missing_features}"
    )

# ============================================================
# HANDLE REMAINING NaNs
# ============================================================

df[feature_columns] = (
    df[feature_columns]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

df["target_next_5min"] = (
    df["target_next_5min"]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

# ============================================================
# LOG TRANSFORMATION
# ============================================================

print()
print("Applying log1p target transformation...")

df["target_log"] = np.log1p(
    df["target_next_5min"].clip(lower=0)
)

# ============================================================
# CREATE INDEPENDENT TIME-SERIES SEQUENCES
# ============================================================

print()
print("Creating independent time-series sequences...")
print(f"Lookback: {LOOKBACK} observations = 1 hour")

X_sequences = []
y_values = []
metadata = []

# IMPORTANT:
# Each location/camera/direction gets its own sequence.
#
# This prevents a sequence from crossing:
#   a2 DOWN -> a2 LEFT
# or
#   a2 -> a3
#
# which would be invalid for time-series learning.

for key, group in df.groupby(
    group_cols,
    sort=False
):

    group = group.sort_values(
        "_time"
    ).reset_index(drop=True)

    # Need at least LOOKBACK + 1 observations
    if len(group) <= LOOKBACK:
        continue

    feature_array = (
        group[feature_columns]
        .astype(np.float32)
        .values
    )

    target_array = (
        group["target_log"]
        .astype(np.float32)
        .values
    )

    for i in range(
        LOOKBACK,
        len(group)
    ):

        sequence = feature_array[
            i - LOOKBACK:i
        ]

        target = target_array[i]

        X_sequences.append(sequence)
        y_values.append(target)

        metadata.append({
            "location": group.loc[i, "location"],
            "camera": group.loc[i, "camera"],
            "direction": group.loc[i, "direction"],
            "time": group.loc[i, "time"],
            "actual_target": group.loc[
                i,
                "target_next_5min"
            ]
        })

X = np.asarray(
    X_sequences,
    dtype=np.float32
)

y = np.asarray(
    y_values,
    dtype=np.float32
)

metadata = pd.DataFrame(metadata)

print()
print("Sequence shape:")
print(f"X: {X.shape}")
print(f"y: {y.shape}")
print(f"Metadata: {metadata.shape}")

if len(X) == 0:
    raise ValueError(
        "No sequences were created. "
        "Check the dataset and LOOKBACK value."
    )

# ============================================================
# CHRONOLOGICAL TRAIN / TEST SPLIT
# ============================================================

print()
print("=" * 70)
print("CHRONOLOGICAL TRAIN / TEST SPLIT")
print("=" * 70)

# Sort sequences globally by their prediction timestamp.
# This ensures that the test data represents later observations.

metadata["_time"] = pd.to_datetime(
    metadata["time"],
    format="%H:%M:%S",
    errors="coerce"
)

order = np.argsort(
    metadata["_time"].values
)

X = X[order]
y = y[order]
metadata = metadata.iloc[
    order
].reset_index(drop=True)

split_index = int(
    len(X) * (1 - TEST_RATIO)
)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

meta_train = metadata.iloc[
    :split_index
].copy()

meta_test = metadata.iloc[
    split_index:
].copy()

print(
    f"Training sequences : {len(X_train)}"
)

print(
    f"Testing sequences  : {len(X_test)}"
)

if len(meta_train) > 0:
    print(
        "Training period    : "
        f"{meta_train['_time'].min().strftime('%H:%M:%S')}"
        " → "
        f"{meta_train['_time'].max().strftime('%H:%M:%S')}"
    )

if len(meta_test) > 0:
    print(
        "Testing period     : "
        f"{meta_test['_time'].min().strftime('%H:%M:%S')}"
        " → "
        f"{meta_test['_time'].max().strftime('%H:%M:%S')}"
    )

# ============================================================
# SCALE FEATURES
# ============================================================

print()
print("Scaling input features...")

n_train = X_train.shape[0]
n_test = X_test.shape[0]
n_features = X_train.shape[2]

scaler = StandardScaler()

# Flatten only for fitting the scaler
X_train_2d = X_train.reshape(
    -1,
    n_features
)

X_test_2d = X_test.reshape(
    -1,
    n_features
)

scaler.fit(X_train_2d)

X_train_scaled = scaler.transform(
    X_train_2d
).reshape(
    n_train,
    LOOKBACK,
    n_features
)

X_test_scaled = scaler.transform(
    X_test_2d
).reshape(
    n_test,
    LOOKBACK,
    n_features
)

# Save scaler
with open(
    SCALER_FILE,
    "wb"
) as f:

    pickle.dump(
        scaler,
        f
    )

# ============================================================
# BUILD BiLSTM
# ============================================================

print()
print("=" * 70)
print("BUILDING BiLSTM V2")
print("=" * 70)

model = Sequential([
    Input(
        shape=(
            LOOKBACK,
            n_features
        )
    ),

    Bidirectional(
        LSTM(
            64,
            return_sequences=True
        )
    ),

    Dropout(0.20),

    Bidirectional(
        LSTM(
            32,
            return_sequences=False
        )
    ),

    Dropout(0.20),

    Dense(
        32,
        activation="relu"
    ),

    Dropout(0.10),

    Dense(
        1,
        activation="linear"
    )
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae"]
)

print()
model.summary()

# ============================================================
# CALLBACKS
# ============================================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=12,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 70)
print("TRAINING BiLSTM V2")
print("=" * 70)

history = model.fit(
    X_train_scaled,
    y_train,

    validation_split=0.15,

    epochs=EPOCHS,
    batch_size=BATCH_SIZE,

    callbacks=[
        early_stopping,
        reduce_lr
    ],

    shuffle=False,

    verbose=1
)

# ============================================================
# PREDICTIONS
# ============================================================

print()
print("Generating predictions...")

pred_log = model.predict(
    X_test_scaled,
    verbose=0
).reshape(-1)

# Reverse log1p transformation
predictions = np.expm1(
    pred_log
)

predictions = np.clip(
    predictions,
    0,
    None
)

actual = np.expm1(
    y_test
)

actual = np.clip(
    actual,
    0,
    None
)

# ============================================================
# EVALUATION
# ============================================================

print()
print("=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

mae = mean_absolute_error(
    actual,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        actual,
        predictions
    )
)

r2 = r2_score(
    actual,
    predictions
)

# MAPE:
# Ignore zero actual values because division by zero
# makes MAPE meaningless.

non_zero = actual != 0

if non_zero.sum() > 0:

    mape = np.mean(
        np.abs(
            (
                actual[non_zero]
                - predictions[non_zero]
            )
            /
            actual[non_zero]
        )
    ) * 100

else:
    mape = np.nan

print(
    f"MAE  : {mae:,.2f}"
)

print(
    f"RMSE : {rmse:,.2f}"
)

print(
    f"R²   : {r2:.4f}"
)

print(
    f"MAPE : {mape:.2f}%"
)

# ============================================================
# PREDICTION DATAFRAME
# ============================================================

results = meta_test[
    [
        "location",
        "camera",
        "direction",
        "time"
    ]
].copy()

results["target_next_5min"] = actual

results["predicted_next_5min"] = predictions

results["absolute_error"] = np.abs(
    actual - predictions
)

# ============================================================
# SAMPLE PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)

print(
    results.head(30).to_string(
        index=False
    )
)

# ============================================================
# SAVE PREDICTIONS
# ============================================================

results.to_csv(
    PREDICTION_FILE,
    index=False
)

# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    MODEL_FILE
)

# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_file = os.path.join(
    BASE_DIR,
    "datasets",
    "processed",
    "traffic_bilstm_v2_history.csv"
)

history_df = pd.DataFrame(
    history.history
)

history_df.to_csv(
    history_file,
    index=False
)

# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("BiLSTM V2 MODEL COMPLETE")
print("=" * 70)

print()
print("Predictions:")
print(PREDICTION_FILE)

print()
print("Model:")
print(MODEL_FILE)

print()
print("Scaler:")
print(SCALER_FILE)

print()
print("Training history:")
print(history_file)

print()
print("Done.")