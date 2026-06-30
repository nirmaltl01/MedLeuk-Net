import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path.home() / "leukemia_project"
XAI_DIR = PROJECT_ROOT / "results/gradcam_full_evaluation"
OUT_DIR = XAI_DIR / "final_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Load saved evaluation results ─────────────────────────
with open(XAI_DIR / "full_evaluation_summary.json") as f:
    full = json.load(f)

with open(XAI_DIR / "threshold_sensitivity_summary.json") as f:
    sensitivity = json.load(f)

per_image = full["per_image"]

# ─── Overall summary ───────────────────────────────────────
overall_rows = [
    {
        "Metric": "Eligible test images with valid pseudo-masks",
        "Value": full["num_images"],
    },
    {
        "Metric": "Grad-CAM threshold (primary analysis)",
        "Value": full["gradcam_threshold"],
    },
    {
        "Metric": "Average Grad-CAM vs pseudo-mask IoU",
        "Value": round(full["average_iou"], 4),
    },
    {
        "Metric": "Average Grad-CAM vs pseudo-mask Dice",
        "Value": round(full["average_dice"], 4),
    },
    {
        "Metric": "Correct classifications among eligible images",
        "Value": f"{sum(x['true_class'] == x['predicted_class'] for x in per_image)}/{len(per_image)}",
    },
]

overall_df = pd.DataFrame(overall_rows)
overall_path = OUT_DIR / "table_overall_xai_summary.csv"
overall_df.to_csv(overall_path, index=False)

# ─── Per-class summary ─────────────────────────────────────
class_rows = []

for class_name in ["Benign", "Early", "Pre", "Pro"]:
    rows = [x for x in per_image if x["true_class"] == class_name]
    correct = sum(x["true_class"] == x["predicted_class"] for x in rows)

    class_rows.append({
        "Class": class_name,
        "Images": len(rows),
        "Correct predictions": correct,
        "Classification accuracy (%)": round(100 * correct / len(rows), 2),
        "Average IoU": round(sum(x["iou"] for x in rows) / len(rows), 4),
        "Average Dice": round(sum(x["dice"] for x in rows) / len(rows), 4),
    })

class_df = pd.DataFrame(class_rows)
class_path = OUT_DIR / "table_per_class_xai_summary.csv"
class_df.to_csv(class_path, index=False)

# ─── Threshold sensitivity table ───────────────────────────
threshold_rows = []

for threshold, result in sensitivity["threshold_results"].items():
    threshold_rows.append({
        "Grad-CAM threshold": float(threshold),
        "Average IoU": result["average_iou"],
        "Average Dice": result["average_dice"],
    })

threshold_df = pd.DataFrame(threshold_rows).sort_values(
    "Grad-CAM threshold"
)
threshold_path = OUT_DIR / "table_threshold_sensitivity.csv"
threshold_df.to_csv(threshold_path, index=False)

# ─── Representative examples ───────────────────────────────
sorted_images = sorted(per_image, key=lambda x: x["iou"])
lowest = sorted_images[0]
median = sorted_images[len(sorted_images) // 2]
highest = sorted_images[-1]

representative_rows = []
for label, item in [
    ("Lowest IoU", lowest),
    ("Median IoU", median),
    ("Highest IoU", highest),
]:
    representative_rows.append({
        "Example": label,
        "Image": item["image"],
        "True class": item["true_class"],
        "Predicted class": item["predicted_class"],
        "Confidence": item["confidence"],
        "IoU": item["iou"],
        "Dice": item["dice"],
    })

representative_df = pd.DataFrame(representative_rows)
representative_path = OUT_DIR / "table_representative_examples.csv"
representative_df.to_csv(representative_path, index=False)

# ─── Save one readable text report ──────────────────────────
report_path = OUT_DIR / "FINAL_XAI_RESULTS_REPORT.txt"

with open(report_path, "w") as f:
    f.write("=" * 75 + "\n")
    f.write("FINAL QUANTITATIVE GRAD-CAM EXPLAINABILITY RESULTS\n")
    f.write("=" * 75 + "\n\n")

    f.write("OVERALL SUMMARY\n")
    f.write("-" * 75 + "\n")
    f.write(overall_df.to_string(index=False))
    f.write("\n\n")

    f.write("PER-CLASS GRAD-CAM VS PSEUDO-MASK OVERLAP\n")
    f.write("-" * 75 + "\n")
    f.write(class_df.to_string(index=False))
    f.write("\n\n")

    f.write("THRESHOLD SENSITIVITY\n")
    f.write("-" * 75 + "\n")
    f.write(threshold_df.to_string(index=False))
    f.write("\n\n")

    f.write("REPRESENTATIVE EXAMPLES\n")
    f.write("-" * 75 + "\n")
    f.write(representative_df.to_string(index=False))
    f.write("\n\n")

    f.write("INTERPRETATION NOTE\n")
    f.write("-" * 75 + "\n")
    f.write(
        "Pseudo-masks are automatically generated segmentation masks, "
        "not expert clinical ground-truth annotations. Therefore, IoU and "
        "Dice represent approximate spatial consistency between Grad-CAM "
        "attention and pseudo-mask regions, not clinical localization accuracy.\n"
    )

print("\nFinal XAI tables created successfully.\n")
print(f"Overall table        : {overall_path}")
print(f"Per-class table      : {class_path}")
print(f"Threshold table      : {threshold_path}")
print(f"Representative table : {representative_path}")
print(f"Readable report      : {report_path}")
