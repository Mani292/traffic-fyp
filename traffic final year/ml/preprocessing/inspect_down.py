import zipfile
import csv
from pathlib import Path
from collections import Counter


# Find ZIP
root = Path("../../datasets/raw/pune_traffic")
zip_path = list(root.rglob("traffic.zip"))[0]

# File to inspect
file_name = "traffic/AlankarChowk/a2/a2_11.csv"

print("ZIP:", zip_path)
print("FILE:", file_name)
print()


with zipfile.ZipFile(zip_path) as z:

    with z.open(file_name) as f:

        reader = csv.DictReader(
            line.decode("utf-8-sig")
            for line in f
        )

        rows = []

        for row in reader:
            if (
                row["Time"]
                and row["Direction"]
                and row["Time"] == "09:10:00"
                and row["Direction"] == "DOWN"
            ):
                rows.append(row)


print("DOWN rows:", len(rows))
print()


# Count unique vehicle-count combinations
combinations = Counter()

for row in rows:

    key = (
        row["car"],
        row["motorbike"],
        row["bus"],
        row["truck"],
    )

    combinations[key] += 1


print("Unique combinations:")
print("=" * 70)

for combination, count in combinations.most_common(30):

    print(
        combination,
        "=>",
        count,
        "times"
    )


print()
print("=" * 70)
print("Unique combinations:", len(combinations))
print("Total rows:", len(rows))