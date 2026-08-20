import pandas as pd
from pathlib import Path

INPUT = Path("../../datasets/processed/pune_traffic_5min_clean.csv")
OUTPUT = Path("../../datasets/processed/traffic_features.csv")

print("=" * 70)
print("TRAFFICSENSE AI - TRAFFIC FEATURE ENGINEERING")
print("=" * 70)

print("\nReading cleaned dataset...")
df = pd.read_csv(INPUT)

# Convert time into proper datetime-like values
df["time_dt"] = pd.to_datetime(
    df["time"],
    format="%H:%M:%S"
)

# Sort before calculating differences
group_columns = [
    "location",
    "camera",
    "direction"
]

df = df.sort_values(
    group_columns + ["time_dt"]
).reset_index(drop=True)

# Calculate 5-minute traffic volume from cumulative counters
vehicle_columns = [
    "car",
    "motorbike",
    "bus",
    "truck",
    "total_vehicles"
]

for col in vehicle_columns:
    df[f"{col}_5min"] = (
        df.groupby(group_columns)[col]
        .diff()
    )

# The first observation of every traffic stream has no previous value.
# Remove those rows.
df = df.dropna(
    subset=["total_vehicles_5min"]
).copy()

# Negative differences can occur because of counter resets.
# Mark them as missing rather than treating them as real traffic.
for col in [
    "car_5min",
    "motorbike_5min",
    "bus_5min",
    "truck_5min",
    "total_vehicles_5min"
]:
    df.loc[df[col] < 0, col] = pd.NA

# Recalculate total from individual vehicle classes
df["total_vehicles_5min"] = (
    df["car_5min"].fillna(0)
    + df["motorbike_5min"].fillna(0)
    + df["bus_5min"].fillna(0)
    + df["truck_5min"].fillna(0)
)

# Time-based features
df["hour"] = df["time_dt"].dt.hour
df["minute"] = df["time_dt"].dt.minute

# 5-minute interval number within the hour
df["time_slot"] = df["hour"] * 12 + (df["minute"] // 5)

# Peak-period indicators
df["is_morning_peak"] = (
    (df["hour"] >= 8) &
    (df["hour"] < 11)
).astype(int)

df["is_evening_peak"] = (
    (df["hour"] >= 17) &
    (df["hour"] < 20)
).astype(int)

# Previous traffic volume
df["previous_5min_volume"] = (
    df.groupby(group_columns)["total_vehicles_5min"]
    .shift(1)
)

# Rolling traffic average
df["rolling_15min_volume"] = (
    df.groupby(group_columns)["total_vehicles_5min"]
    .transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )
)

# Keep useful columns
output_columns = [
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

df_output = df[output_columns].copy()

# Save
df_output.to_csv(OUTPUT, index=False)

print("\n" + "=" * 70)
print("FEATURE ENGINEERING COMPLETE")
print("=" * 70)

print("\nOutput:")
print(OUTPUT.resolve())

print("\nRows:", len(df_output))

print("\nColumns:")
for col in df_output.columns:
    print(" -", col)

print("\nFirst 20 records:")
print(
    df_output.head(20).to_string(index=False)
)

print("\nTraffic volume statistics:")
print(
    df_output["total_vehicles_5min"].describe()
)

print("\nNegative traffic volumes:")
print(
    (df_output["total_vehicles_5min"] < 0).sum()
)

print("\nDone.")