import torch
import torch.nn as nn
from torchvision import models

CONFIG = {"num_classes": 4}

def build_resnet34():
    # weights=None here on purpose: we're about to overwrite every weight
    # with our own fine-tuned checkpoint anyway, so there's no need to
    # download ImageNet weights first.
    model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, CONFIG["num_classes"])
    return model

CHECKPOINT_PATH = "/home/intern_vk26/leukemia_project/models/classifier_comparison/resnet34_best.pth"

model = build_resnet34()
checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

missing, unexpected = model.load_state_dict(state_dict, strict=False)
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)

model.eval()
print("Loaded OK. Model is in eval mode.")
