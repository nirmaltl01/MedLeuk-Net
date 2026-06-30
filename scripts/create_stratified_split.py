import json
from pathlib import Path

from sklearn.model_selection import train_test_split

# Project locations
DATA_ROOT = Path("/home/intern_vk26/leukemia_project/data/leukemia_data")
OUTPUT_FILE = DATA_ROOT / "stratified_split.json"

# Same class order used throughout MedLeuk-Net
CLASS_MAP = {
    "Benign": 0,
    "Early": 1,
    "Pre": 2,
    "Pro": 3,
}

SEED = 42

# Collect every original image and its class label
samples = []

for class_name, class_id in CLASS_MAP.items():
    class_folder = DATA_ROOT / "Original" / class_name

    for image_path in sorted(class_folder.glob("*.jpg")):
        samples.append({
            "path": str(image_path),
            "label": class_id,
            "class_name": class_name,
        })

paths = [sample["path"] for sample in samples]
labels = [sample["label"] for sample in samples]

# First: hold out 5% as the final test set
train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
    paths,
    labels,
    test_size=0.05,
    random_state=SEED,
    stratify=labels,
)

# Second: take 15% of the full dataset for validation.
# 15 / 95 = 0.1578947 of the remaining train+validation portion.
train_paths, val_paths, train_labels, val_labels = train_test_split(
    train_val_paths,
    train_val_labels,
    test_size=(0.15 / 0.95),
    random_state=SEED,
    stratify=train_val_labels,
)

# Rebuild records so paths, labels, and class names stay together
record_by_path = {sample["path"]: sample for sample in samples}

split_data = {
    "seed": SEED,
    "class_map": CLASS_MAP,
    "train": [record_by_path[path] for path in train_paths],
    "val": [record_by_path[path] for path in val_paths],
    "test": [record_by_path[path] for path in test_paths],
}

with open(OUTPUT_FILE, "w") as file:
    json.dump(split_data, file, indent=2)

print(f"Saved fixed stratified split to: {OUTPUT_FILE}")
print()

for split_name in ["train", "val", "test"]:
    split_samples = split_data[split_name]

    class_counts = {
        class_name: sum(
            sample["class_name"] == class_name
            for sample in split_samples
        )
        for class_name in CLASS_MAP
    }

    print(
        f"{split_name.upper():5s}: "
        f"{len(split_samples):4d} images | "
        f"{class_counts}"
    )