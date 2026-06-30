import os
import cv2
import numpy as np
import shutil
from pathlib import Path
from PIL import Image

# ─── CONFIG ───────────────────────────────────────────────
DATA_ROOT   = '/home/intern_vk26/leukemia_project/data/leukemia_data'
YOLO_ROOT   = '/home/intern_vk26/leukemia_project/data/yolo_dataset'
SEED        = 42
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.05
MIN_COVERAGE = 0.02

CLASS_MAP = {'Benign': 0, 'Early': 1, 'Pre': 2, 'Pro': 3}

# Filename patterns per class
FNAME_PATTERNS = {
    'Benign': 'WBC-Benign-',
    'Early':  'WBC-Malignant-Early-',
    'Pre':    'WBC-Malignant-Pre-',
    'Pro':    'WBC-Malignant-Pro-',
}

# ─── CREATE FOLDERS ───────────────────────────────────────
for split in ['train', 'val', 'test']:
    os.makedirs(f"{YOLO_ROOT}/images/{split}", exist_ok=True)
    os.makedirs(f"{YOLO_ROOT}/labels/{split}", exist_ok=True)

print("Folders created.")

# ─── COLLECT USABLE PAIRS ─────────────────────────────────
all_samples = []

for cls, cls_idx in CLASS_MAP.items():
    orig_dir = Path(DATA_ROOT) / 'Original'  / cls
    seg_dir  = Path(DATA_ROOT) / 'Segmented' / cls

    for img_path in sorted(orig_dir.glob('*.jpg')):
        seg_path = seg_dir / img_path.name
        if not seg_path.exists():
            continue

        # Check mask quality
        seg_arr  = np.array(Image.open(seg_path).convert('RGB'))
        binary   = (seg_arr.sum(axis=2) > 30)
        coverage = binary.sum() / binary.size

        if coverage < MIN_COVERAGE:
            continue

        all_samples.append((img_path, seg_path, cls_idx))

print(f"Total usable pairs: {len(all_samples)}")

# ─── SPLIT DATASET ────────────────────────────────────────
rng     = np.random.default_rng(SEED)
indices = rng.permutation(len(all_samples))
n       = len(all_samples)
n_test  = int(n * TEST_SPLIT)
n_val   = int(n * VAL_SPLIT)
n_train = n - n_val - n_test

splits = {
    'train': indices[:n_train],
    'val':   indices[n_train:n_train+n_val],
    'test':  indices[n_train+n_val:]
}

for split_name, split_indices in splits.items():
    print(f"\nProcessing {split_name} "
          f"({len(split_indices)} samples)...")

    for i, idx in enumerate(split_indices):
        img_path, seg_path, cls_idx = all_samples[idx]

        # Load original image and mask
        img     = cv2.imread(str(img_path))
        seg_arr = np.array(
            Image.open(seg_path).convert('RGB'))
        binary  = (seg_arr.sum(axis=2) > 30).astype(np.uint8)

        h, w = binary.shape

        # Find contours to get bounding box
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            continue

        # Get largest contour (main cell)
        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)

        # Skip tiny boxes (noise)
        if bw < 5 or bh < 5:
            continue

        # Convert to YOLO format (normalised 0-1)
        x_center = (x + bw / 2) / w
        y_center = (y + bh / 2) / h
        norm_w   = bw / w
        norm_h   = bh / h

        # Save image
        img_save = f"{YOLO_ROOT}/images/{split_name}/{img_path.stem}.jpg"
        cv2.imwrite(img_save, img)

        # Save label
        label_save = f"{YOLO_ROOT}/labels/{split_name}/{img_path.stem}.txt"
        with open(label_save, 'w') as f:
            f.write(f"{cls_idx} {x_center:.6f} "
                    f"{y_center:.6f} {norm_w:.6f} "
                    f"{norm_h:.6f}\n")

        if i % 300 == 0:
            print(f"  {i}/{len(split_indices)}")

print("\nDone. YOLO dataset ready.")

# ─── COUNT PER SPLIT ──────────────────────────────────────
for split in ['train', 'val', 'test']:
    imgs   = list(Path(
        f"{YOLO_ROOT}/images/{split}").glob('*.jpg'))
    labels = list(Path(
        f"{YOLO_ROOT}/labels/{split}").glob('*.txt'))
    print(f"{split:5s}: {len(imgs)} images, "
          f"{len(labels)} labels")

