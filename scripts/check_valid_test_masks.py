import json
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path.home() / "leukemia_project"
SPLIT_FILE = PROJECT_ROOT / "data/leukemia_data/stratified_split.json"
MIN_COVERAGE = 0.02

def get_seg_path(sample):
    # Mirrors train_unetpp.py exactly: same filename,
    # Segmented/<class_name>/ instead of Original/<class_name>/
    filename = Path(sample["path"]).name
    return PROJECT_ROOT / "data/leukemia_data/Segmented" / sample["class_name"] / filename

def is_mask_valid(seg_path):
    if not seg_path.exists():
        return False, 0.0
    seg_arr = np.array(Image.open(seg_path).convert("RGB"))
    binary = (seg_arr.sum(axis=2) > 30)
    coverage = binary.sum() / binary.size
    return coverage >= MIN_COVERAGE, coverage

def main():
    split = json.load(open(SPLIT_FILE))
    test_samples = split["test"]

    valid, invalid = [], []
    for sample in test_samples:
        seg_path = get_seg_path(sample)
        ok, coverage = is_mask_valid(seg_path)
        (valid if ok else invalid).append((sample, coverage))

    print(f"Total test images: {len(test_samples)}")
    print(f"Valid (usable for Grad-CAM/IoU):   {len(valid)}")
    print(f"Invalid (skipped, near-black mask): {len(invalid)}")

    if invalid:
        print("\nSkipped examples (first 5):")
        for sample, cov in invalid[:5]:
            print(f"  [{sample['class_name']}] {Path(sample['path']).name}  coverage={cov:.4f}")

if __name__ == "__main__":
    main()
