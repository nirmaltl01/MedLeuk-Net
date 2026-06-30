import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

PROJECT_ROOT = Path.home() / "leukemia_project"

SPLIT_FILE = PROJECT_ROOT / "data/leukemia_data/stratified_split.json"
CHECKPOINT_PATH = (
    PROJECT_ROOT / "models/classifier_comparison/resnet34_best.pth"
)
OUTPUT_FILE = (
    PROJECT_ROOT
    / "results/gradcam_full_evaluation/threshold_sensitivity_summary.json"
)

IMG_SIZE = 256
CLASS_NAMES = ["Benign", "Early", "Pre", "Pro"]
THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]
MIN_COVERAGE = 0.02
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

image_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def build_resnet34():
    model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def get_seg_path(sample):
    filename = Path(sample["path"]).name
    return (
        PROJECT_ROOT
        / "data/leukemia_data/Segmented"
        / sample["class_name"]
        / filename
    )


def load_binary_pseudomask(seg_path):
    seg_arr = np.array(Image.open(seg_path).convert("RGB"))
    binary = (seg_arr.sum(axis=2) > 30).astype(np.uint8)

    mask = Image.fromarray(binary * 255).resize(
        (IMG_SIZE, IMG_SIZE),
        Image.NEAREST,
    )
    return (np.array(mask) > 0).astype(np.uint8)


def is_mask_valid(seg_path):
    if not seg_path.exists():
        return False

    seg_arr = np.array(Image.open(seg_path).convert("RGB"))
    binary = seg_arr.sum(axis=2) > 30
    coverage = binary.sum() / binary.size

    return coverage >= MIN_COVERAGE


def make_gradcam(model, image):
    activations = {}
    gradients = {}

    def forward_hook(module, inputs, output):
        activations["value"] = output.detach()

    def backward_hook(module, grad_input, grad_output):
        gradients["value"] = grad_output[0].detach()

    forward_handle = model.layer4.register_forward_hook(forward_hook)
    backward_handle = model.layer4.register_full_backward_hook(
        backward_hook
    )

    input_tensor = image_transform(image).unsqueeze(0).to(DEVICE)

    output = model(input_tensor)
    predicted_index = output.argmax(dim=1).item()

    model.zero_grad()
    output[0, predicted_index].backward()

    acts = activations["value"][0]
    grads = gradients["value"][0]

    weights = grads.mean(dim=(1, 2))
    cam = torch.zeros(
        acts.shape[1:],
        dtype=torch.float32,
        device=acts.device,
    )

    for channel_index, weight in enumerate(weights):
        cam += weight * acts[channel_index]

    cam = F.relu(cam).detach().cpu().numpy()
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
        (IMG_SIZE, IMG_SIZE),
        Image.BILINEAR,
    )

    forward_handle.remove()
    backward_handle.remove()

    return np.array(cam_img).astype(np.float32) / 255.0


def calculate_overlap(attention_mask, pseudo_mask):
    attention_mask = attention_mask.astype(bool)
    pseudo_mask = pseudo_mask.astype(bool)

    intersection = np.logical_and(attention_mask, pseudo_mask).sum()
    union = np.logical_or(attention_mask, pseudo_mask).sum()

    iou = intersection / (union + 1e-8)
    dice = (2 * intersection) / (
        attention_mask.sum() + pseudo_mask.sum() + 1e-8
    )

    return float(iou), float(dice)


def main():
    print("=" * 72)
    print("Grad-CAM Threshold Sensitivity Evaluation")
    print("=" * 72)
    print(f"Device: {DEVICE}")
    print(f"Thresholds: {THRESHOLDS}")

    with open(SPLIT_FILE) as file:
        split = json.load(file)

    valid_samples = [
        sample for sample in split["test"]
        if is_mask_valid(get_seg_path(sample))
    ]

    print(f"Eligible test images: {len(valid_samples)}")

    model = build_resnet34()
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    state_dict = (
        checkpoint.get("model_state_dict", checkpoint)
        if isinstance(checkpoint, dict)
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    results = {
        threshold: {
            "ious": [],
            "dices": [],
            "per_class": defaultdict(lambda: {
                "ious": [],
                "dices": [],
            }),
        }
        for threshold in THRESHOLDS
    }

    for index, sample in enumerate(valid_samples, start=1):
        image = Image.open(sample["path"]).convert("RGB")
        pseudo_mask = load_binary_pseudomask(get_seg_path(sample))
        cam = make_gradcam(model, image)

        for threshold in THRESHOLDS:
            attention_mask = (cam >= threshold).astype(np.uint8)
            iou, dice = calculate_overlap(attention_mask, pseudo_mask)

            results[threshold]["ious"].append(iou)
            results[threshold]["dices"].append(dice)
            results[threshold]["per_class"][sample["class_name"]]["ious"].append(iou)
            results[threshold]["per_class"][sample["class_name"]]["dices"].append(dice)

        print(
            f"\rProcessed {index}/{len(valid_samples)} images",
            end="",
            flush=True,
        )

    print("\n")

    summary = {
        "num_images": len(valid_samples),
        "threshold_results": {},
    }

    print("THRESHOLD SENSITIVITY SUMMARY")
    print("-" * 72)

    for threshold in THRESHOLDS:
        average_iou = float(np.mean(results[threshold]["ious"]))
        average_dice = float(np.mean(results[threshold]["dices"]))

        print(
            f"Threshold {threshold:.2f} | "
            f"Average IoU: {average_iou:.4f} | "
            f"Average Dice: {average_dice:.4f}"
        )

        per_class_summary = {}

        for class_name in CLASS_NAMES:
            class_values = results[threshold]["per_class"][class_name]

            per_class_summary[class_name] = {
                "num_images": len(class_values["ious"]),
                "average_iou": round(
                    float(np.mean(class_values["ious"])), 6
                ),
                "average_dice": round(
                    float(np.mean(class_values["dices"])), 6
                ),
            }

        summary["threshold_results"][str(threshold)] = {
            "average_iou": round(average_iou, 6),
            "average_dice": round(average_dice, 6),
            "per_class": per_class_summary,
        }

    with open(OUTPUT_FILE, "w") as file:
        json.dump(summary, file, indent=2)

    print("-" * 72)
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
