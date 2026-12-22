import csv
from pathlib import Path
from PIL import Image

manifest = Path("data/processed/image_manifest.csv")

with manifest.open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

missing = []
bad = []

for row in rows:
    path = Path(row["representative_path"])

    if not path.is_file():
        missing.append(str(path))
        continue

    try:
        with Image.open(path) as img:
            img.verify()
    except Exception as error:
        bad.append((str(path), str(error)))

print("Manifest entries:", len(rows))
print("Missing paths:", len(missing))
print("Unreadable images:", len(bad))

if bad:
    print("First 5 errors:")
    for item in bad[:5]:
        print(item)