import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG = {
    "data_dir": PROJECT_ROOT / "data/leukemia_data/Original",
    "split_file": PROJECT_ROOT / "data/leukemia_data/stratified_split.json",
    "model_dir": PROJECT_ROOT / "models/classifier_comparison",
    "results_dir": PROJECT_ROOT / "results/classifier_comparison",
    "batch_size": 32,
    "num_workers": 4,
}

CLASS_NAMES = ["Benign", "Early", "Pre", "Pro"]

TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class FixedSplitLeukemiaDataset(Dataset):
    def __init__(self, split_name, transform=None):
        self.transform = transform

        with open(CONFIG["split_file"], "r") as file:
            split_data = json.load(file)

        self.samples = split_data[split_name]

        print(f"  {split_name}: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        image_path = PROJECT_ROOT / sample["path"]
        label = sample["label"]

        from PIL import Image
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def build_model(model_name, num_classes=4):
    if model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "resnet34":
        model = models.resnet34(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes,
        )

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model


def evaluate_model(model_name, test_loader, device):
    checkpoint_path = CONFIG["model_dir"] / f"{model_name}_best.pth"

    print("\n" + "=" * 70)
    print(f"Evaluating: {model_name}")
    print("=" * 70)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = build_model(model_name)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0,
    )

    per_class_precision, per_class_recall, per_class_f1, support = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            labels=[0, 1, 2, 3],
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3],
    )

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    print(f"\nTest Accuracy : {accuracy:.4f}")
    print(f"Precision     : {precision:.4f}")
    print(f"Recall        : {recall:.4f}")
    print(f"F1-score      : {f1:.4f}")

    print("\nPer-class metrics:")
    for index, class_name in enumerate(CLASS_NAMES):
        print(
            f"  {class_name:7s} | "
            f"Precision: {per_class_precision[index]:.4f} | "
            f"Recall: {per_class_recall[index]:.4f} | "
            f"F1: {per_class_f1[index]:.4f} | "
            f"Support: {support[index]}"
        )

    print("\nConfusion Matrix:")
    print(matrix)

    return {
        "model": model_name,
        "test_accuracy": round(float(accuracy), 6),
        "weighted_precision": round(float(precision), 6),
        "weighted_recall": round(float(recall), 6),
        "weighted_f1": round(float(f1), 6),
        "per_class": {
            CLASS_NAMES[index]: {
                "precision": round(float(per_class_precision[index]), 6),
                "recall": round(float(per_class_recall[index]), 6),
                "f1_score": round(float(per_class_f1[index]), 6),
                "support": int(support[index]),
            }
            for index in range(len(CLASS_NAMES))
        },
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("Classifier Comparison: Final Test Evaluation")
    print(f"Device: {device}")
    print("=" * 70)

    print("\nLoading untouched test split...")
    test_dataset = FixedSplitLeukemiaDataset(
        split_name="test",
        transform=TEST_TRANSFORM,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )

    model_names = [
        "resnet18",
        "resnet34",
        "resnet50",
        "efficientnet_b0",
    ]

    all_results = []

    for model_name in model_names:
        result = evaluate_model(model_name, test_loader, device)
        all_results.append(result)

    CONFIG["results_dir"].mkdir(parents=True, exist_ok=True)

    output_path = CONFIG["results_dir"] / "final_test_comparison.json"

    with open(output_path, "w") as file:
        json.dump(all_results, file, indent=4)

    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)

    for result in all_results:
        print(
            f"{result['model']:16s} | "
            f"Accuracy: {result['test_accuracy']:.4f} | "
            f"F1-score: {result['weighted_f1']:.4f}"
        )

    print(f"\nResults saved to:\n{output_path}")


if __name__ == "__main__":
    main()