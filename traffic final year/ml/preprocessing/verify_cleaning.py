import zipfile
import csv
from pathlib import Path
from collections import defaultdict
from datetime import datetime


# ---------------------------------------------------------
# Find Pune traffic ZIP
# ---------------------------------------------------------

root = Path("../../datasets/raw/pune_traffic")

zip_files = list(root.rglob("traffic.zip"))

if not zip_files:
    raise FileNotFoundError("traffic.zip not found")

zip_path = zip_files[0]

print("Using ZIP:")
print(zip_path)
print()


# ---------------------------------------------------------
# Select one file for verification
# ---------------------------------------------------------

file_name = "traffic/AlankarChowk/a2/a2_11.csv"

print("Inspecting:")
print(file_name)
print()


# ---------------------------------------------------------
# Read CSV
# ---------------------------------------------------------

with zipfile.ZipFile(zip_path) as z:

    with z.open(file_name) as f:

        reader = csv.DictReader(
            line.decode("utf-8-sig")
            for line in f
        )

        # Keep only valid rows
        rows = [
            row
            for row in reader
            if row["Time"] and row["Direction"]
        ]


print("Raw valid rows:", len(rows))


# ---------------------------------------------------------
# Remove duplicate repetitions
#
# The same timestamp + direction + vehicle counts
# appears multiple times.
# ---------------------------------------------------------

unique = {}

for row in rows:

    key = (
        row["Time"],
        row["Direction"],
        row["car"],
        row["motorbike"],
        row["bus"],
        row["truck"],
    )

    unique[key] = row


clean_rows = list(unique.values())

print("After duplicate removal:", len(clean_rows))
print()


# ---------------------------------------------------------
# Convert values to integers
# ---------------------------------------------------------

for row in clean_rows:

    row["car"] = int(row["car"])
    row["motorbike"] = int(row["motorbike"])
    row["bus"] = int(row["bus"])
    row["truck"] = int(row["truck"])

    row["total_vehicles"] = (
        row["car"]
        + row["motorbike"]
        + row["bus"]
        + row["truck"]
    )


# ---------------------------------------------------------
# Create 5-minute buckets
# ---------------------------------------------------------

buckets = defaultdict(
    lambda: {
        "car": 0,
        "motorbike": 0,
        "bus": 0,
        "truck": 0,
    }
)


for row in clean_rows:

    dt = datetime.strptime(
        row["Time"],
        "%H:%M:%S"
    )

    minute = (dt.minute // 5) * 5

    bucket = dt.replace(
        minute=minute,
        second=0
    )

    key = (
        bucket.strftime("%H:%M:%S"),
        row["Direction"],
    )

    buckets[key]["car"] += row["car"]
    buckets[key]["motorbike"] += row["motorbike"]
    buckets[key]["bus"] += row["bus"]
    buckets[key]["truck"] += row["truck"]


# ---------------------------------------------------------
# Display first 20 records
# ---------------------------------------------------------

print("First 20 cleaned 5-minute records:")
print("=" * 80)

count = 0

for key, values in sorted(buckets.items()):

    time, direction = key

    total = (
        values["car"]
        + values["motorbike"]
        + values["bus"]
        + values["truck"]
    )

    print(
        f"{time} | "
        f"{direction:5} | "
        f"car={values['car']:4} | "
        f"motorbike={values['motorbike']:4} | "
        f"bus={values['bus']:3} | "
        f"truck={values['truck']:3} | "
        f"TOTAL={total:4}"
    )

    count += 1

    if count >= 20:
        break


print()
print("=" * 80)
print("Verification complete.")