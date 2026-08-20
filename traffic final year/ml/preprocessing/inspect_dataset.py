from pathlib import Path
import zipfile
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "datasets" / "raw" / "pune_traffic"

print("=" * 60)
print("TrafficSense - Pune Dataset Inspector")
print("=" * 60)

# Find traffic.zip automatically
zip_files = list(RAW_DIR.rglob("traffic.zip"))

if not zip_files:
    print("\nERROR: traffic.zip was not found.")
    print(f"Checked: {RAW_DIR}")
    raise SystemExit(1)

zip_path = zip_files[0]

print(f"\nZIP file:")
print(zip_path)

# Inspect ZIP contents
with zipfile.ZipFile(zip_path, "r") as z:
    files = z.namelist()

print(f"\nTotal files inside ZIP: {len(files)}")

csv_files = [
    f for f in files
    if f.lower().endswith(".csv")
]

print(f"CSV files: {len(csv_files)}")

print("\nFirst 20 CSV files:")
for file in csv_files[:20]:
    print(f"  {file}")

# Inspect first CSV
if not csv_files:
    print("\nERROR: No CSV files found.")
    raise SystemExit(1)

first_csv = csv_files[0]

print("\n" + "=" * 60)
print("Inspecting first CSV")
print("=" * 60)

print(f"\nFile: {first_csv}")

with zipfile.ZipFile(zip_path, "r") as z:
    with z.open(first_csv) as f:
        reader = csv.reader(
            line.decode("utf-8-sig")
            for line in f
        )

        header = next(reader)

        print("\nColumns:")
        for column in header:
            print(f"  - {column}")

        print("\nFirst 5 rows:")

        for i, row in enumerate(reader):
            print(row)

            if i >= 4:
                break

print("\n" + "=" * 60)
print("Inspection complete")
print("=" * 60)