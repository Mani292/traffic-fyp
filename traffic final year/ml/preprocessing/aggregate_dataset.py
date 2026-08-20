import pandas as pd
from pathlib import Path

INPUT = Path("../../datasets/processed/pune_traffic_5min.csv")
OUTPUT = Path("../../datasets/processed/pune_traffic_5min_clean.csv")

print("=" * 70)
print("TRAFFICSENSE AI - DATASET AGGREGATION")
print("=" * 70)

print("\nReading dataset...")
df = pd.read_csv(INPUT)

print("Original rows:", len(df))

# Numeric columns
numeric_columns = [
    "car",
    "motorbike",
    "bus",
    "truck"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# Group all repeated observations belonging to the same
# location + camera + direction + 5-minute interval
group_columns = [
    "location",
    "camera",
    "direction",
    "time"
]

print("\nAggregating repeated observations...")

df_clean = (
    df.groupby(group_columns, as_index=False)[numeric_columns]
      .sum()
)

# Recalculate total after aggregation
df_clean["total_vehicles"] = (
    df_clean["car"]
    + df_clean["motorbike"]
    + df_clean["bus"]
    + df_clean["truck"]
)

# Make sure counts are integers
for col in numeric_columns + ["total_vehicles"]:
    df_clean[col] = df_clean[col].round().astype("int64")

# Sort dataset
df_clean = df_clean.sort_values(
    ["location", "camera", "direction", "time"]
).reset_index(drop=True)

# Save
print("\nWriting cleaned dataset...")
df_clean.to_csv(OUTPUT, index=False)

print("\n" + "=" * 70)
print("AGGREGATION COMPLETE")
print("=" * 70)

print("\nOriginal rows :", len(df))
print("Clean rows    :", len(df_clean))
print("Rows removed  :", len(df) - len(df_clean))

print("\nOutput:")
print(OUTPUT.resolve())

print("\nColumns:")
for col in df_clean.columns:
    print(" -", col)

print("\nFirst 20 records:")
print(df_clean.head(20).to_string(index=False))

# Verification
groups = df_clean.groupby(group_columns).size()

print("\n" + "=" * 70)
print("VERIFICATION")
print("=" * 70)

print("Total rows:", len(df_clean))
print("Unique groups:", len(groups))
print("Groups with duplicates:", (groups > 1).sum())
print("Maximum records per group:", groups.max())

print("\nTraffic statistics:")
print(df_clean["total_vehicles"].describe())

print("\nDone.")