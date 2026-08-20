import zipfile
import csv
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("../../datasets/raw/pune_traffic")
OUTPUT = Path("../../datasets/processed/pune_traffic_5min.csv")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# FIND ZIP
# ============================================================

zip_files = list(ROOT.rglob("traffic.zip"))

if not zip_files:
    raise FileNotFoundError("traffic.zip not found")

zip_path = zip_files[0]

print("=" * 70)
print("TrafficSense AI - Pune Dataset Builder")
print("=" * 70)
print()
print("ZIP:")
print(zip_path)
print()


# ============================================================
# PROCESS ALL CSV FILES
# ============================================================

records = []

with zipfile.ZipFile(zip_path) as z:

    csv_files = [
        f for f in z.namelist()
        if f.lower().endswith(".csv")
        and f.startswith("traffic/")
    ]

    print("CSV files found:", len(csv_files))
    print()

    for file_index, file_name in enumerate(csv_files, 1):

        parts = Path(file_name).parts

        # Expected:
        # traffic / Location / Camera / filename.csv

        if len(parts) < 4:
            continue

        location = parts[1]
        camera = parts[2]

        print(
            f"[{file_index}/{len(csv_files)}] "
            f"{location}/{camera}/{Path(file_name).name}"
        )

        # ----------------------------------------------------
        # Read CSV
        # ----------------------------------------------------

        with z.open(file_name) as f:

            reader = csv.DictReader(
                line.decode("utf-8-sig")
                for line in f
            )

            # ------------------------------------------------
            # Remove exact duplicate observations
            # ------------------------------------------------

            unique_rows = set()

            for row in reader:

                time = row.get("Time", "").strip()
                direction = row.get("Direction", "").strip()

                if not time or not direction:
                    continue

                if direction not in {
                    "UP",
                    "DOWN",
                    "LEFT",
                    "RIGHT",
                }:
                    continue

                try:

                    car = int(row.get("car", 0))
                    motorbike = int(row.get("motorbike", 0))
                    bus = int(row.get("bus", 0))
                    truck = int(row.get("truck", 0))

                except (ValueError, TypeError):

                    continue

                # Exact measurement identity
                key = (
                    time,
                    direction,
                    car,
                    motorbike,
                    bus,
                    truck,
                )

                unique_rows.add(key)

        # ----------------------------------------------------
        # Convert unique measurements to 5-minute buckets
        # ----------------------------------------------------

        buckets = defaultdict(
            lambda: {
                "car": 0,
                "motorbike": 0,
                "bus": 0,
                "truck": 0,
            }
        )

        for (
            time,
            direction,
            car,
            motorbike,
            bus,
            truck,
        ) in unique_rows:

            try:

                dt = datetime.strptime(
                    time,
                    "%H:%M:%S"
                )

            except ValueError:

                continue

            bucket_minute = (
                dt.minute // 5
            ) * 5

            bucket_time = dt.replace(
                minute=bucket_minute,
                second=0,
            )

            key = (
                location,
                camera,
                direction,
                bucket_time.strftime("%H:%M:%S"),
            )

            buckets[key]["car"] += car
            buckets[key]["motorbike"] += motorbike
            buckets[key]["bus"] += bus
            buckets[key]["truck"] += truck

        # ----------------------------------------------------
        # Store records
        # ----------------------------------------------------

        for key, values in buckets.items():

            (
                location,
                camera,
                direction,
                time,
            ) = key

            total = (
                values["car"]
                + values["motorbike"]
                + values["bus"]
                + values["truck"]
            )

            records.append(
                {
                    "location": location,
                    "camera": camera,
                    "direction": direction,
                    "time": time,
                    "car": values["car"],
                    "motorbike": values["motorbike"],
                    "bus": values["bus"],
                    "truck": values["truck"],
                    "total_vehicles": total,
                }
            )


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(records)


# ============================================================
# SORT
# ============================================================

df = df.sort_values(
    [
        "location",
        "camera",
        "direction",
        "time",
    ]
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("DATASET BUILD COMPLETE")
print("=" * 70)

print()
print("Output:")
print(OUTPUT)

print()
print("Rows:", len(df))

print()
print("Columns:")
for column in df.columns:
    print(" -", column)

print()
print("Locations:")
print(df["location"].unique())

print()
print("Cameras:")
print(df["camera"].unique())

print()
print("Directions:")
print(df["direction"].unique())

print()
print("Traffic statistics:")
print(
    df["total_vehicles"].describe()
)

print()
print("First 20 records:")
print(
    df.head(20).to_string(index=False)
)

print()
print("=" * 70)