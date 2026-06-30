import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
import matplotlib.pyplot as plt

PROJECT_ROOT = Path.home() / "leukemia_project"
SPLIT_FILE = PROJECT_ROOT / "data/leukemia_data/stratified_split.json"
CHECKPOINT_PATH = PROJECT_ROOT / "models/classifier_comparison/resnet34_best.pth"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 256
CLASS_NAMES = ["Benign", "Early", "Pre", "Pro"]
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Same preprocessing as training - confirmed from train_classifier_comparison.py
image_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def build_resnet34():
    # weights=None: we overwrite every weight with our own checkpoint anyway
    model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def get_seg_path(sample):
    # Same mapping confirmed from train_unetpp.py:
    # same filename, Segmented/<class>/ instead of Original/<class>/
    filename = Path(sample["path"]).name
    return PROJECT_ROOT / "data/leukemia_data/Segmented" / sample["class_name"] / filename


def is_mask_valid(seg_path, min_coverage=0.02):
    if not seg_path.exists():
        return False
    seg_arr = np.array(Image.open(seg_path).convert("RGB"))
    binary = (seg_arr.sum(axis=2) > 30)
    coverage = binary.sum() / binary.size
    return coverage >= min_coverage


# ─── Pick the first valid test image, just for this single-image check ───
split = json.load(open(SPLIT_FILE))
sample = next(s for s in split["test"] if is_mask_valid(get_seg_path(s)))
print(f"Using test image: {sample['path']}")
print(f"True class: {sample['class_name']}")

# ─── Load model + our trained weights ───
model = build_resnet34()
checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# ─── Hooks: grab activations going forward, gradients going backward ───
activations = {}
gradients = {}

def forward_hook(module, input, output):
    activations["value"] = output.detach()

def backward_hook(module, grad_input, grad_output):
    gradients["value"] = grad_output[0].detach()

target_layer = model.layer4  # last conv block - richest spatial info
target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# ─── Forward pass ───
image = Image.open(sample["path"]).convert("RGB")
input_tensor = image_transform(image).unsqueeze(0).to(DEVICE)

output = model(input_tensor)
pred_class = output.argmax(dim=1).item()
confidence = F.softmax(output, dim=1)[0, pred_class].item()
print(f"Predicted class: {CLASS_NAMES[pred_class]} (confidence={confidence:.4f})")

# ─── Backward pass from the predicted class's score ───
# This is what makes it "Grad-CAM for the predicted class":
# we ask "what spatial regions, if changed, would most change THIS score?"
model.zero_grad()
output[0, pred_class].backward()

# ─── Combine activations + gradients into a heatmap ───
acts = activations["value"][0]    # shape: [channels, h, w], e.g. [512, 8, 8]
grads = gradients["value"][0]     # same shape

weights = grads.mean(dim=(1, 2))  # how important is each channel, on average
cam = torch.zeros(acts.shape[1:], dtype=torch.float32, device=acts.device)
for c, w in enumerate(weights):
    cam += w * acts[c]

cam = F.relu(cam)                 # keep only positive (supporting) evidence
cam = cam.cpu().numpy()
cam = cam - cam.min()
cam = cam / (cam.max() + 1e-8)    # normalize to [0, 1]

# ─── Resize the small heatmap (e.g. 8x8) up to full 256x256 ───
cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
    (IMG_SIZE, IMG_SIZE), resample=Image.BILINEAR
)
cam_resized = np.array(cam_img).astype(np.float32) / 255.0

# ─── Save original | heatmap | overlay for visual sanity-check ───
img_resized = np.array(image.resize((IMG_SIZE, IMG_SIZE)))

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(img_resized)
axes[0].set_title("Original")
axes[1].imshow(cam_resized, cmap="jet")
axes[1].set_title("Grad-CAM heatmap")
axes[2].imshow(img_resized)
axes[2].imshow(cam_resized, cmap="jet", alpha=0.5)
axes[2].set_title(f"Overlay (pred: {CLASS_NAMES[pred_class]})")
for ax in axes:
    ax.axis("off")

out_path = RESULTS_DIR / "gradcam_single_test.png"
plt.savefig(out_path, bbox_inches="tight", dpi=150)
print(f"Saved visualization to {out_path}")
