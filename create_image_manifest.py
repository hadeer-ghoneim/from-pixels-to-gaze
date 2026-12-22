import json
import csv
import zlib
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent

FIXATIONS_FILE = (
    PROJECT_ROOT
    / "data/raw/fixations/COCOFreeView_fixations_trainval.json"
)

STIMULI_ROOT = PROJECT_ROOT / "data/raw/stimuli"

OUTPUT_DIR = PROJECT_ROOT / "data/processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "image_manifest.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Load fixation records
with FIXATIONS_FILE.open("r", encoding="utf-8") as f:
    records = json.load(f)

fixation_names = sorted({record["name"] for record in records})

# Index all real images while ignoring macOS metadata
image_index = defaultdict(list)

for folder in ["images", "coco_search18_images_TA"]:
    folder_path = STIMULI_ROOT / folder

    for image_path in folder_path.rglob("*"):
        if (
            image_path.is_file()
            and image_path.suffix.lower() in IMAGE_EXTENSIONS
            and not image_path.name.startswith("._")
        ):
            image_index[image_path.name].append(image_path)

# Build manifest
manifest = []
missing = []

for name in fixation_names:
    matches = sorted(image_index.get(name, []))

    if not matches:
        missing.append(name)
        continue

    representative = matches[0]

    manifest.append({
        "image_name": name,
        "representative_path": representative.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "number_of_matches": len(matches),
        "all_matching_paths": ";".join(
            p.relative_to(PROJECT_ROOT).as_posix()
            for p in matches
        ),
    })

# Save CSV
fieldnames = [
    "image_name",
    "representative_path",
    "number_of_matches",
    "all_matching_paths",
]

with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(manifest)

print("Manifest created:", OUTPUT_FILE)
print("Unique fixation images:", len(fixation_names))
print("Manifest rows:", len(manifest))
print("Missing images:", len(missing))
print("Images with multiple matching paths:",
      sum(row["number_of_matches"] > 1 for row in manifest))

if missing:
    print("Missing examples:", missing[:10])