import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
import matplotlib.pyplot as plt


# ─── PATHS AND SETTINGS ───────────────────────────────────

PROJECT_ROOT = Path.home() / "leukemia_project"

SPLIT_FILE = PROJECT_ROOT / "data/leukemia_data/stratified_split.json"
CLASSIFIER_CHECKPOINT = (
    PROJECT_ROOT / "models/classifier_comparison/resnet34_best.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "results/gradcam_full_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 256
CLASS_NAMES = ["Benign", "Early", "Pre", "Pro"]

GRADCAM_THRESHOLD = 0.50
NUM_IMAGES = None

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)


# ─── SAME CLASSIFIER PREPROCESSING ─────────────────────────

image_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ─── RESNET34 ──────────────────────────────────────────────

def build_resnet34():
    model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


# ─── MASK HELPERS ──────────────────────────────────────────

def get_seg_path(sample):
    filename = Path(sample["path"]).name
    return (
        PROJECT_ROOT
        / "data/leukemia_data/Segmented"
        / sample["class_name"]
        / filename
    )


def load_binary_pseudomask(seg_path):
    seg = Image.open(seg_path).convert("RGB")
    seg_arr = np.array(seg)

    # Exact rule used in UNet and UNet++ training

    binary = (seg_arr.sum(axis=2) > 30).astype(np.uint8)

    mask = Image.fromarray(binary * 255).resize(
        (IMG_SIZE, IMG_SIZE),
        Image.NEAREST,
    )

    return (np.array(mask) > 0).astype(np.uint8)


def is_mask_valid(seg_path, min_coverage=0.02):
    if not seg_path.exists():
        return False

    mask = load_binary_pseudomask(seg_path)
    coverage = mask.mean()

    return coverage >= min_coverage


# ─── GRAD-CAM ──────────────────────────────────────────────

def make_gradcam(model, image):
    activations = {}
    gradients = {}

    def forward_hook(module, inputs, output):
        activations["value"] = output.detach()

    def backward_hook(module, grad_input, grad_output):
        gradients["value"] = grad_output[0].detach()

    target_layer = model.layer4

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    input_tensor = image_transform(image).unsqueeze(0).to(DEVICE)

    model.zero_grad()
    output = model(input_tensor)

    predicted_index = output.argmax(dim=1).item()
    confidence = F.softmax(output, dim=1)[0, predicted_index].item()

    output[0, predicted_index].backward()

    acts = activations["value"][0]
    grads = gradients["value"][0]

    channel_weights = grads.mean(dim=(1, 2))

    cam = torch.zeros(
        acts.shape[1:],
        dtype=torch.float32,
        device=acts.device,
    )

    for channel_index, weight in enumerate(channel_weights):
        cam += weight * acts[channel_index]

    cam = F.relu(cam)
    cam = cam.detach().cpu().numpy()

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    cam_img = Image.fromarray(
        (cam * 255).astype(np.uint8)
    ).resize(
        (IMG_SIZE, IMG_SIZE),
        Image.BILINEAR,
    )

    cam_resized = np.array(cam_img).astype(np.float32) / 255.0

    forward_handle.remove()
    backward_handle.remove()

    return cam_resized, predicted_index, confidence


# ─── OVERLAP METRICS ───────────────────────────────────────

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


# ─── VISUALIZATION ─────────────────────────────────────────

def save_visualization(
    image,
    cam,
    attention_mask,
    pseudo_mask,
    sample,
    predicted_index,
    confidence,
    iou,
    dice,
    output_path,
):
    image_np = np.array(image.resize((IMG_SIZE, IMG_SIZE)))

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    axes[0].imshow(image_np)
    axes[0].set_title(
        f"Original\nTrue: {sample['class_name']}"
    )

    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title("Grad-CAM")

    axes[2].imshow(image_np)
    axes[2].imshow(cam, cmap="jet", alpha=0.5)
    axes[2].set_title(
        f"Overlay\nPred: {CLASS_NAMES[predicted_index]}\n"
        f"Conf: {confidence:.3f}"
    )

    axes[3].imshow(pseudo_mask, cmap="gray")
    axes[3].set_title("Pseudo-mask")

    axes[4].imshow(image_np)
    axes[4].imshow(
        pseudo_mask,
        cmap="Greens",
        alpha=0.35,
    )
    axes[4].imshow(
        attention_mask,
        cmap="Reds",
        alpha=0.35,
    )
    axes[4].set_title(
        f"Mask overlap\nIoU: {iou:.3f} | Dice: {dice:.3f}"
    )

    for axis in axes:
        axis.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ─── MAIN ──────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Grad-CAM vs Pseudo-mask: Full Test Evaluation")
    print("=" * 70)
    print(f"Device: {DEVICE}")

    split = json.load(open(SPLIT_FILE))

    valid_samples = [
        sample
        for sample in split["test"]
        if is_mask_valid(get_seg_path(sample))
    ]

    print(f"\nClassifier test images: {len(split['test'])}")
    print(f"Valid pseudo-mask pairs: {len(valid_samples)}")

    selected_samples = valid_samples if NUM_IMAGES is None else valid_samples[:NUM_IMAGES]
    print(f"Images selected for evaluation: {len(selected_samples)}")

    model = build_resnet34()
    checkpoint = torch.load(
        CLASSIFIER_CHECKPOINT,
        map_location="cpu",
    )

    state_dict = (
        checkpoint.get("model_state_dict", checkpoint)
        if isinstance(checkpoint, dict)
        else checkpoint
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    all_results = []

    for index, sample in enumerate(selected_samples, start=1):
        image = Image.open(sample["path"]).convert("RGB")
        pseudo_mask = load_binary_pseudomask(get_seg_path(sample))

        cam, predicted_index, confidence = make_gradcam(model, image)

        attention_mask = (
            cam >= GRADCAM_THRESHOLD
        ).astype(np.uint8)

        iou, dice = calculate_overlap(
            attention_mask,
            pseudo_mask,
        )

        output_path = OUTPUT_DIR / (
            f"{index:02d}_"
            f"{Path(sample['path']).stem}_"
            f"iou_{iou:.3f}.png"
        )

        save_visualization(
            image=image,
            cam=cam,
            attention_mask=attention_mask,
            pseudo_mask=pseudo_mask,
            sample=sample,
            predicted_index=predicted_index,
            confidence=confidence,
            iou=iou,
            dice=dice,
            output_path=output_path,
        )

        result = {
            "image": Path(sample["path"]).name,
            "true_class": sample["class_name"],
            "predicted_class": CLASS_NAMES[predicted_index],
            "confidence": round(confidence, 6),
            "iou": round(iou, 6),
            "dice": round(dice, 6),
        }

        all_results.append(result)

        print(
            f"[{index:02d}/{len(selected_samples)}] "
            f"{result['image']} | "
            f"True: {result['true_class']} | "
            f"Pred: {result['predicted_class']} | "
            f"IoU: {iou:.4f} | Dice: {dice:.4f}"
        )

    average_iou = float(np.mean([r["iou"] for r in all_results]))
    average_dice = float(np.mean([r["dice"] for r in all_results]))

    summary = {
        "gradcam_threshold": GRADCAM_THRESHOLD,
        "num_images": len(all_results),
        "average_iou": round(average_iou, 6),
        "average_dice": round(average_dice, 6),
        "per_image": all_results,
    }

    summary_path = OUTPUT_DIR / "full_evaluation_summary.json"

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 70)
    print("FULL EVALUATION COMPLETE")
    print("=" * 70)
    print(f"Average IoU : {average_iou:.4f}")
    print(f"Average Dice: {average_dice:.4f}")
    print(f"\nVisualizations saved to: {OUTPUT_DIR}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
