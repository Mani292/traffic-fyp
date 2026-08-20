from pathlib import Path
import zipfile
import csv
from collections import defaultdict
from datetime import datetime


# ============================================================
# TrafficSense - Pune Traffic Data Preprocessor
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "datasets" / "raw" / "pune_traffic"
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "pune_traffic_5min.csv"


# ------------------------------------------------------------
# Find traffic.zip
# ------------------------------------------------------------

zip_files = list(RAW_DIR.rglob("traffic.zip"))

if not zip_files:
    raise FileNotFoundError(
        f"traffic.zip not found inside {RAW_DIR}"
    )

ZIP_PATH = zip_files[0]


# ------------------------------------------------------------
# Create output directory
# ------------------------------------------------------------

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 5-minute time bucket
# ------------------------------------------------------------

def get_5min_bucket(time_string):
    """
    Convert HH:MM:SS into a 5-minute bucket.

    Example:
        09:00:34 -> 09:00:00
        09:04:59 -> 09:00:00
        09:05:01 -> 09:05:00
    """

    time_value = datetime.strptime(
        time_string.strip(),
        "%H:%M:%S"
    )

    minute = (time_value.minute // 5) * 5

    return time_value.replace(
        minute=minute,
        second=0,
        microsecond=0
    ).strftime("%H:%M:%S")


# ------------------------------------------------------------
# Aggregation storage
# ------------------------------------------------------------

aggregated = defaultdict(
    lambda: {
        "car": 0,
        "motorbike": 0,
        "bus": 0,
        "truck": 0,
        "record_count": 0
    }
)


# ------------------------------------------------------------
# Process ZIP
# ------------------------------------------------------------

print("=" * 70)
print("TrafficSense - Pune Traffic Preprocessing")
print("=" * 70)

print(f"\nZIP file:")
print(ZIP_PATH)

processed_files = 0
skipped_files = 0
total_rows = 0


with zipfile.ZipFile(ZIP_PATH, "r") as z:

    csv_files = [
        name
        for name in z.namelist()
        if name.lower().endswith(".csv")
        and not name.lower().endswith("_one.csv")
    ]

    print(f"\nCSV files selected: {len(csv_files)}")

    for csv_name in csv_files:

        parts = Path(csv_name).parts

        # Expected structure:
        # traffic / Location / Camera / filename.csv

        if len(parts) < 4:
            skipped_files += 1
            continue

        location = parts[1]
        camera = parts[2]

        print(f"Processing: {location}/{camera}/{parts[-1]}")

        with z.open(csv_name) as file:

            reader = csv.DictReader(
                line.decode("utf-8-sig")
                for line in file
            )

            required_columns = {
                "Time",
                "Direction",
                "car",
                "motorbike",
                "bus",
                "truck"
            }

            if not required_columns.issubset(
                set(reader.fieldnames or [])
            ):
                print(
                    f"  WARNING: Missing columns in {csv_name}"
                )
                skipped_files += 1
                continue

            for row in reader:

                try:

                    time_value = row["Time"].strip()
                    direction = row["Direction"].strip().upper()

                    car = int(float(row["car"] or 0))
                    motorbike = int(float(row["motorbike"] or 0))
                    bus = int(float(row["bus"] or 0))
                    truck = int(float(row["truck"] or 0))

                    bucket = get_5min_bucket(time_value)

                    key = (
                        location,
                        camera,
                        direction,
                        bucket
                    )

                    aggregated[key]["car"] += car
                    aggregated[key]["motorbike"] += motorbike
                    aggregated[key]["bus"] += bus
                    aggregated[key]["truck"] += truck
                    aggregated[key]["record_count"] += 1

                    total_rows += 1

                except (ValueError, TypeError, KeyError):

                    continue

        processed_files += 1


# ------------------------------------------------------------
# Write processed dataset
# ------------------------------------------------------------

print("\nWriting processed dataset...")

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as output:

    fieldnames = [
        "location",
        "camera",
        "direction",
        "time",
        "car",
        "motorbike",
        "bus",
        "truck",
        "total_vehicles",
        "record_count"
    ]

    writer = csv.DictWriter(
        output,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for key in sorted(aggregated.keys()):

        location, camera, direction, time = key

        data = aggregated[key]

        total_vehicles = (
            data["car"]
            + data["motorbike"]
            + data["bus"]
            + data["truck"]
        )

        writer.writerow({
            "location": location,
            "camera": camera,
            "direction": direction,
            "time": time,
            "car": data["car"],
            "motorbike": data["motorbike"],
            "bus": data["bus"],
            "truck": data["truck"],
            "total_vehicles": total_vehicles,
            "record_count": data["record_count"]
        })


# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETE")
print("=" * 70)

print(f"\nFiles processed : {processed_files}")
print(f"Files skipped   : {skipped_files}")
print(f"Rows processed  : {total_rows}")
print(f"Output records  : {len(aggregated):,}")

print(f"\nOutput:")
print(OUTPUT_FILE)

print("\nColumns:")
print("  location")
print("  camera")
print("  direction")
print("  time")
print("  car")
print("  motorbike")
print("  bus")
print("  truck")
print("  total_vehicles")
print("  record_count")

print("\nDone.")