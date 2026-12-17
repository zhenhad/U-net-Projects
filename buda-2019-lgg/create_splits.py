import json
import random
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "kaggle_3m"
OUTPUT = BASE / "splits.json"
SEED = 42

patients = sorted(
    folder.name
    for folder in DATA.iterdir()
    if folder.is_dir() and folder.name.startswith("TCGA_")
)

assert len(patients) == 110, (
    f"Expected 110 patient folders, found {len(patients)}"
)

# Extract patient identity independently of scan/date suffixes.
def subject_id(folder_name):
    return "-".join(folder_name.split("_")[:3])


subject_ids = [subject_id(patient) for patient in patients]
assert len(set(subject_ids)) == len(subject_ids), (
    "Multiple folders belong to the same patient. Group them before splitting."
)

random.Random(SEED).shuffle(patients)

splits = {
    "seed": SEED,
    "train": sorted(patients[:77]),
    "validation": sorted(patients[77:93]),
    "test": sorted(patients[93:]),
}

groups = {
    name: {subject_id(patient) for patient in splits[name]}
    for name in ("train", "validation", "test")
}

assert groups["train"].isdisjoint(groups["validation"])
assert groups["train"].isdisjoint(groups["test"])
assert groups["validation"].isdisjoint(groups["test"])
assert len(set.union(*groups.values())) == 110

# Preserve existing assignments instead of silently overwriting them.
if OUTPUT.exists():
    existing = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert existing == splits, (
        "Existing splits differ. Keep them unchanged and investigate."
    )
    print("Existing splits verified.")
else:
    with OUTPUT.open("x", encoding="utf-8") as file:
        json.dump(splits, file, indent=2)
    print("Created:", OUTPUT)

for name in ("train", "validation", "test"):
    print(f"{name}: {len(splits[name])} patients")

print("Patient overlap: 0")