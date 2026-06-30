import json
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path.home() / "leukemia_project"
RESULTS_DIR = PROJECT_ROOT / "results/gradcam_full_evaluation"
OUTPUT_DIR = RESULTS_DIR / "final_figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Load threshold sensitivity results ────────────────────
with open(RESULTS_DIR / "threshold_sensitivity_summary.json") as f:
    threshold_data = json.load(f)

threshold_results = threshold_data["threshold_results"]

thresholds = []
ious = []
dices = []

for threshold_text, metrics in sorted(
    threshold_results.items(),
    key=lambda item: float(item[0]),
):
    thresholds.append(float(threshold_text))
    ious.append(float(metrics["average_iou"]))
    dices.append(float(metrics["average_dice"]))

# ─── Figure 1: threshold sensitivity ───────────────────────
plt.figure(figsize=(8, 5))

plt.plot(
    thresholds,
    ious,
    marker="o",
    linewidth=2,
    label="Average IoU",
)

plt.plot(
    thresholds,
    dices,
    marker="s",
    linewidth=2,
    label="Average Dice",
)

for threshold, iou in zip(thresholds, ious):
    plt.text(
        threshold,
        iou + 0.004,
        f"{iou:.3f}",
        ha="center",
        fontsize=8,
    )

for threshold, dice in zip(thresholds, dices):
    plt.text(
        threshold,
        dice + 0.004,
        f"{dice:.3f}",
        ha="center",
        fontsize=8,
    )

plt.xlabel("Grad-CAM threshold")
plt.ylabel("Average overlap score")
plt.title("Grad-CAM Attention–Pseudo-mask Overlap Across Thresholds")
plt.xticks(thresholds)
plt.ylim(0, max(dices) + 0.05)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

out_path = OUTPUT_DIR / "threshold_sensitivity.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved: {out_path}")

# ─── Use threshold 0.5 for the main per-class figure ───────
MAIN_THRESHOLD = "0.5"
per_class = threshold_results[MAIN_THRESHOLD]["per_class"]

classes = ["Benign", "Early", "Pre", "Pro"]
class_ious = [per_class[c]["average_iou"] for c in classes]
class_dices = [per_class[c]["average_dice"] for c in classes]

# ─── Figure 2: per-class overlap ───────────────────────────
x = np.arange(len(classes))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(
    x - width / 2,
    class_ious,
    width,
    label="Average IoU",
)

plt.bar(
    x + width / 2,
    class_dices,
    width,
    label="Average Dice",
)

plt.xticks(x, classes)
plt.xlabel("Leukemia class")
plt.ylabel("Average overlap score")
plt.title(
    "Grad-CAM Attention–Pseudo-mask Alignment by Class "
    "(Threshold = 0.5)"
)
plt.ylim(0, max(class_dices) + 0.08)
plt.grid(axis="y", alpha=0.3)
plt.legend()

for index, value in enumerate(class_ious):
    plt.text(
        index - width / 2,
        value + 0.008,
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

for index, value in enumerate(class_dices):
    plt.text(
        index + width / 2,
        value + 0.008,
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

plt.tight_layout()

out_path = OUTPUT_DIR / "per_class_overlap.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved: {out_path}")
print("\nXAI summary charts created successfully.")
