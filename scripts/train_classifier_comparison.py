import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ─── CONFIG ───────────────────────────────────────────────
PROJECT_ROOT = Path("/home/intern_vk26/leukemia_project")

CONFIG = {
    "split_file": PROJECT_ROOT / "data/leukemia_data/stratified_split.json",
    "model_dir": PROJECT_ROOT / "models/classifier_comparison",
    "results_dir": PROJECT_ROOT / "results/classifier_comparison",
    "batch_size": 16,
    "num_epochs": 50,
    "lr": 1e-4,
    "img_size": 256,
    "seed": 42,
    "device": "cuda:0",
    "num_classes": 4,
    "num_workers": 4,
}

CLASS_NAMES = ["Benign", "Early", "Pre", "Pro"]

CONFIG["model_dir"].mkdir(parents=True, exist_ok=True)
CONFIG["results_dir"].mkdir(parents=True, exist_ok=True)


# ─── REPRODUCIBILITY ──────────────────────────────────────
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─── DATASET ──────────────────────────────────────────────
class FixedSplitLeukemiaDataset(Dataset):
    def __init__(self, split_name, transform=None):
        self.transform = transform

        with open(CONFIG["split_file"], "r") as file:
            split_data = json.load(file)

        self.samples = split_data[split_name]

        print(f"  {split_name:5s}: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        image = Image.open(sample["path"]).convert("RGB")
        label = sample["label"]

        if self.transform:
            image = self.transform(image)

        return image, label


# ─── IMAGE PREPROCESSING ──────────────────────────────────
image_transform = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ─── METRICS ──────────────────────────────────────────────
def calculate_accuracy(outputs, labels):
    predictions = outputs.argmax(dim=1)
    correct = (predictions == labels).sum().item()
    total = labels.size(0)
    return correct, total
# ─── MODEL BUILDERS ───────────────────────────────────────
def build_resnet18():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, CONFIG["num_classes"])
    return model


def build_resnet34():
    model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, CONFIG["num_classes"])
    return model


def build_resnet50():
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, CONFIG["num_classes"])
    return model


def build_efficientnet_b0():
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        CONFIG["num_classes"],
    )
    return model


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out = torch.relu(out + identity)
        return out


class ResNet14(nn.Module):
    """
    Custom shallow residual network.

    Layer count:
    - initial convolution = 1 layer
    - 6 residual blocks × 2 convolutions = 12 layers
    - final fully connected layer = 1 layer
    Total = 14 learnable layers.
    """

    def __init__(self, num_classes=4):
        super().__init__()

        self.in_channels = 64

        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # 6 residual blocks total:
        # 2 + 2 + 1 + 1 = 6 blocks
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=1, stride=2)
        self.layer4 = self._make_layer(512, blocks=1, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, blocks, stride):
        layers = [BasicBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels

        for _ in range(1, blocks):
            layers.append(
                BasicBlock(self.in_channels, out_channels, stride=1)
            )

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def build_resnet14():
    return ResNet14(num_classes=CONFIG["num_classes"])


MODEL_BUILDERS = {
    "resnet14": build_resnet14,
    "resnet18": build_resnet18,
    "resnet34": build_resnet34,
    "resnet50": build_resnet50,
    "efficientnet_b0": build_efficientnet_b0,
}
# ─── TRAINING AND VALIDATION ──────────────────────────────
def get_class_weights(device):
    # Counts come from the fixed stratified training split:
    # Benign 403, Early 787, Pre 771, Pro 643
    class_counts = torch.tensor(
        [403, 787, 771, 643],
        dtype=torch.float32,
        device=device,
    )

    weights = 1.0 / class_counts
    weights = weights / weights.sum() * CONFIG["num_classes"]

    return weights


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()

    running_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch}/{CONFIG['num_epochs']} [Train]",
        leave=False,
    )

    for images, labels in progress_bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        correct, total = calculate_accuracy(outputs, labels)
        total_correct += correct
        total_samples += total

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{total_correct / total_samples:.4f}",
        )

    average_loss = running_loss / len(loader)
    accuracy = total_correct / total_samples

    return average_loss, accuracy


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    total_correct = 0
    total_samples = 0

    class_correct = [0] * CONFIG["num_classes"]
    class_total = [0] * CONFIG["num_classes"]

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        total_correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)

        for prediction, label in zip(predictions, labels):
            label_index = label.item()
            class_total[label_index] += 1

            if prediction.item() == label_index:
                class_correct[label_index] += 1

    average_loss = running_loss / len(loader)
    accuracy = total_correct / total_samples

    per_class_accuracy = {
        CLASS_NAMES[index]: round(
            class_correct[index] / class_total[index]
            if class_total[index] > 0
            else 0.0,
            4,
        )
        for index in range(CONFIG["num_classes"])
    }

    return average_loss, accuracy, per_class_accuracy
# ─── MAIN TRAINING CONTROLLER ─────────────────────────────
def train_model(model_name):
    if model_name not in MODEL_BUILDERS:
        available_models = ", ".join(MODEL_BUILDERS.keys())
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Choose one of: {available_models}"
        )

    set_seed(CONFIG["seed"])

    device = torch.device(CONFIG["device"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU was not found.")

    print("\n" + "=" * 70)
    print(f"Training model: {model_name}")
    print(f"Device: {device} ({torch.cuda.get_device_name(device)})")
    print("=" * 70)

    print("\nLoading fixed stratified datasets...")
    train_dataset = FixedSplitLeukemiaDataset(
        split_name="train",
        transform=image_transform,
    )
    val_dataset = FixedSplitLeukemiaDataset(
        split_name="val",
        transform=image_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )

    print("\nBuilding model...")
    model = MODEL_BUILDERS[model_name]()
    model = model.to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"Trainable parameters: {parameter_count:,}")

    class_weights = get_class_weights(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CONFIG["lr"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=5,
        factor=0.5,
    )

    model_path = CONFIG["model_dir"] / f"{model_name}_best.pth"
    history_path = CONFIG["results_dir"] / f"{model_name}_history.json"

    best_val_accuracy = 0.0
    history = []

    print(f"\nStarting training for {CONFIG['num_epochs']} epochs...\n")

    for epoch in range(1, CONFIG["num_epochs"] + 1):
        epoch_start_time = time.time()

        train_loss, train_accuracy = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )

        val_loss, val_accuracy, per_class_accuracy = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step(val_accuracy)

        epoch_time = time.time() - epoch_start_time

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_accuracy, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_accuracy, 6),
            "per_class_accuracy": per_class_accuracy,
            "epoch_time_seconds": round(epoch_time, 2),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }

        history.append(epoch_record)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy

            checkpoint = {
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
                "best_val_accuracy": best_val_accuracy,
                "config": {
                    key: str(value)
                    if isinstance(value, Path)
                    else value
                    for key, value in CONFIG.items()
                },
                "class_names": CLASS_NAMES,
                "parameter_count": parameter_count,
            }

            torch.save(checkpoint, model_path)

        print(
            f"Epoch {epoch:03d}/{CONFIG['num_epochs']} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"Time: {epoch_time:.1f}s | "
            f"{per_class_accuracy}"
        )

        with open(history_path, "w") as file:
            json.dump(history, file, indent=2)

    print("\n" + "=" * 70)
    print(f"Finished training: {model_name}")
    print(f"Best validation accuracy: {best_val_accuracy:.4f}")
    print(f"Best model saved to: {model_path}")
    print(f"Training history saved to: {history_path}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a leukemia classifier for the model comparison study."
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_BUILDERS.keys()),
        help="Classifier architecture to train.",
    )

    arguments = parser.parse_args()

    train_model(arguments.model)
