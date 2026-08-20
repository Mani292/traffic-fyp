import os
import random
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

warnings.filterwarnings("ignore")

# ============================================================
# TRAFFICSENSE AI - BiLSTM TIME SERIES TRAFFIC PREDICTION
# ============================================================

print("=" * 70)
print("TRAFFICSENSE AI - BiLSTM TRAFFIC PREDICTION")
print("=" * 70)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

DATA_PATH = "../../datasets/processed/traffic_features.csv"

MODEL_PATH = "../../datasets/processed/traffic_bilstm.keras"
PREDICTION_PATH = "../../datasets/processed/traffic_predictions_bilstm.csv"

SEQUENCE_LENGTH = 12       # Previous 12 x 5 minutes = 1 hour
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

EPOCHS = 100
BATCH_SIZE = 16

SEED = 42

np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)


# ------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------

print("\nReading feature dataset...")

df = pd.read_csv(DATA_PATH)

print("Rows loaded:", len(df))


# ------------------------------------------------------------
# 2. Prepare time
# ------------------------------------------------------------

df["time"] = pd.to_datetime(
    df["time"],
    format="%H:%M:%S"
)

df = df.sort_values(
    ["location", "camera", "direction", "time"]
).reset_index(drop=True)


# ------------------------------------------------------------
# 3. Remove artificial boundary observations
# ------------------------------------------------------------

print("\nChecking boundary observations...")

# A zero followed by a positive traffic value can occur at
# recording boundaries. We remove only leading/trailing
# zero observations from each individual sequence.

clean_groups = []

group_cols = ["location", "camera", "direction"]

for _, group in df.groupby(group_cols, sort=False):

    group = group.copy()
    group = group.sort_values("time").reset_index(drop=True)

    volume = group["total_vehicles_5min"].astype(float)

    # Keep internal zeros.
    non_zero = np.where(volume.values > 0)[0]

    if len(non_zero) == 0:
        continue

    first_valid = non_zero[0]
    last_valid = non_zero[-1]

    group = group.iloc[first_valid:last_valid + 1].copy()

    clean_groups.append(group)


df = pd.concat(clean_groups, ignore_index=True)

print("Rows after boundary cleaning:", len(df))


# ------------------------------------------------------------
# 4. Features
# ------------------------------------------------------------

feature_columns = [
    "total_vehicles_5min",
    "car_5min",
    "motorbike_5min",
    "bus_5min",
    "truck_5min",
    "hour",
    "minute",
    "time_slot",
    "is_morning_peak",
    "is_evening_peak",
]


# Fill missing numerical vehicle values.

vehicle_columns = [
    "car_5min",
    "motorbike_5min",
    "bus_5min",
    "truck_5min",
]

for col in vehicle_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].fillna(0)


df["total_vehicles_5min"] = pd.to_numeric(
    df["total_vehicles_5min"],
    errors="coerce"
)

df = df.dropna(
    subset=["total_vehicles_5min"]
).reset_index(drop=True)


# ------------------------------------------------------------
# 5. Create sequences
# ------------------------------------------------------------

print("\nCreating time-series sequences...")

X_sequences = []
y_values = []

metadata = []

sequence_groups = []

for group_key, group in df.groupby(group_cols, sort=False):

    group = group.sort_values("time").reset_index(drop=True)

    # Need at least sequence length + target.
    if len(group) <= SEQUENCE_LENGTH:
        continue

    values = group[feature_columns].astype(float).values

    targets = group["total_vehicles_5min"].astype(float).values

    for i in range(SEQUENCE_LENGTH, len(group)):

        X_sequences.append(
            values[i - SEQUENCE_LENGTH:i]
        )

        y_values.append(
            targets[i]
        )

        metadata.append({
            "location": group_key[0],
            "camera": group_key[1],
            "direction": group_key[2],
            "time": group.loc[i, "time"],
            "current_volume": targets[i - 1],
        })


X = np.array(X_sequences, dtype=np.float32)
y = np.array(y_values, dtype=np.float32)

metadata = pd.DataFrame(metadata)

print("X shape:", X.shape)
print("y shape:", y.shape)


# ------------------------------------------------------------
# 6. Chronological split
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT")
print("=" * 70)

# Sort all generated sequences chronologically.
order = np.argsort(metadata["time"].values)

X = X[order]
y = y[order]

metadata = metadata.iloc[order].reset_index(drop=True)

n = len(X)

train_end = int(n * TRAIN_RATIO)

val_end = int(
    n * (TRAIN_RATIO + VAL_RATIO)
)

X_train = X[:train_end]
y_train = y[:train_end]

X_val = X[train_end:val_end]
y_val = y[train_end:val_end]

X_test = X[val_end:]
y_test = y[val_end:]

meta_test = metadata.iloc[val_end:].reset_index(drop=True)

print("Training sequences   :", len(X_train))
print("Validation sequences :", len(X_val))
print("Testing sequences    :", len(X_test))

print(
    "\nTraining period:",
    metadata.iloc[:train_end]["time"].min().strftime("%H:%M:%S"),
    "→",
    metadata.iloc[:train_end]["time"].max().strftime("%H:%M:%S")
)

print(
    "Validation period:",
    metadata.iloc[train_end:val_end]["time"].min().strftime("%H:%M:%S"),
    "→",
    metadata.iloc[train_end:val_end]["time"].max().strftime("%H:%M:%S")
)

print(
    "Testing period:",
    metadata.iloc[val_end:]["time"].min().strftime("%H:%M:%S"),
    "→",
    metadata.iloc[val_end:]["time"].max().strftime("%H:%M:%S")
)


# ------------------------------------------------------------
# 7. Scale features
# ------------------------------------------------------------

print("\nScaling features...")

n_features = X_train.shape[2]

feature_scaler = StandardScaler()

X_train_2d = X_train.reshape(
    -1,
    n_features
)

feature_scaler.fit(X_train_2d)


def scale_X(data):

    shape = data.shape

    data = data.reshape(
        -1,
        n_features
    )

    data = feature_scaler.transform(data)

    return data.reshape(shape)


X_train_scaled = scale_X(X_train)
X_val_scaled = scale_X(X_val)
X_test_scaled = scale_X(X_test)


# Scale target separately.

target_scaler = StandardScaler()

y_train_scaled = target_scaler.fit_transform(
    y_train.reshape(-1, 1)
).ravel()

y_val_scaled = target_scaler.transform(
    y_val.reshape(-1, 1)
).ravel()

y_test_scaled = target_scaler.transform(
    y_test.reshape(-1, 1)
).ravel()


# ------------------------------------------------------------
# 8. Build BiLSTM
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("BUILDING BiLSTM MODEL")
print("=" * 70)

model = Sequential([
    Input(
        shape=(
            SEQUENCE_LENGTH,
            n_features
        )
    ),

    Bidirectional(
        LSTM(
            32,
            return_sequences=True
        )
    ),

    Dropout(0.20),

    Bidirectional(
        LSTM(
            16,
            return_sequences=False
        )
    ),

    Dropout(0.20),

    Dense(16, activation="relu"),

    Dense(1)
])


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae"]
)


model.summary()


# ------------------------------------------------------------
# 9. Callbacks
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 10. Train
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TRAINING BiLSTM")
print("=" * 70)

history = model.fit(
    X_train_scaled,
    y_train_scaled,

    validation_data=(
        X_val_scaled,
        y_val_scaled
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    callbacks=[
        early_stopping,
        reduce_lr
    ],

    verbose=1,

    shuffle=False
)


# ------------------------------------------------------------
# 11. Predictions
# ------------------------------------------------------------

print("\nGenerating predictions...")

pred_scaled = model.predict(
    X_test_scaled,
    verbose=0
).ravel()


predictions = target_scaler.inverse_transform(
    pred_scaled.reshape(-1, 1)
).ravel()


# Traffic volume cannot be negative.

predictions = np.maximum(
    predictions,
    0
)


# ------------------------------------------------------------
# 12. Evaluation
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


# MAPE excluding zero targets.

non_zero_mask = y_test != 0

if non_zero_mask.sum() > 0:

    mape = np.mean(
        np.abs(
            (
                y_test[non_zero_mask]
                -
                predictions[non_zero_mask]
            )
            /
            y_test[non_zero_mask]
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
# 13. Persistence baseline
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("PERSISTENCE BASELINE")
print("=" * 70)

persistence_predictions = meta_test[
    "current_volume"
].astype(float).values

persistence_mae = mean_absolute_error(
    y_test,
    persistence_predictions
)

persistence_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        persistence_predictions
    )
)

persistence_r2 = r2_score(
    y_test,
    persistence_predictions
)

print(
    f"Persistence MAE  : {persistence_mae:,.2f}"
)

print(
    f"Persistence RMSE : {persistence_rmse:,.2f}"
)

print(
    f"Persistence R²   : {persistence_r2:.4f}"
)


# ------------------------------------------------------------
# 14. Prediction dataframe
# ------------------------------------------------------------

result = meta_test.copy()

result["target_next_5min"] = y_test

result["predicted_next_5min"] = predictions

result["absolute_error"] = np.abs(
    result["target_next_5min"]
    -
    result["predicted_next_5min"]
)

result["persistence_prediction"] = (
    persistence_predictions
)

result["persistence_absolute_error"] = np.abs(
    result["target_next_5min"]
    -
    result["persistence_prediction"]
)


# Format time.

result["time"] = result["time"].dt.strftime(
    "%H:%M:%S"
)


# ------------------------------------------------------------
# 15. Display samples
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)

print(
    result.head(30).to_string(
        index=False
    )
)


# ------------------------------------------------------------
# 16. Save model
# ------------------------------------------------------------

os.makedirs(
    os.path.dirname(MODEL_PATH),
    exist_ok=True
)

model.save(
    MODEL_PATH
)


# ------------------------------------------------------------
# 17. Save predictions
# ------------------------------------------------------------

result.to_csv(
    PREDICTION_PATH,
    index=False
)


# ------------------------------------------------------------
# 18. Final
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("BiLSTM MODEL COMPLETE")
print("=" * 70)

print("\nModel:")
print(
    os.path.abspath(MODEL_PATH)
)

print("\nPredictions:")
print(
    os.path.abspath(PREDICTION_PATH)
)

print("\nDone.")