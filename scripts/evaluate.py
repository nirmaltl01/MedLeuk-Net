import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as models
import json
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ─── CONFIG ───────────────────────────────────────────────
DATA_ROOT  = '/home/intern_vk26/leukemia_project/data/leukemia_data'
MODEL_PATH = '/home/intern_vk26/leukemia_project/models/classifier_best.pth'
RESULTS    = '/home/intern_vk26/leukemia_project/results'
DEVICE     = 'cuda:1'
CLASS_NAMES = ['Benign', 'Early', 'Pre', 'Pro']

# ─── DATASET ──────────────────────────────────────────────
class LeukemiaDataset(Dataset):
    def __init__(self, root_dir, split='test',
                 transform=None,
                 val_split=0.15, test_split=0.05, seed=42):
        self.transform = transform
        self.class_map = {
            'Benign':0, 'Early':1, 'Pre':2, 'Pro':3
        }
        self.samples = []

        original_root = Path(root_dir) / 'Original'
        all_samples = []
        for cls, idx in self.class_map.items():
            for img_path in sorted(
                    (original_root/cls).glob('*.jpg')):
                all_samples.append((str(img_path), idx))

        rng     = np.random.default_rng(seed)
        indices = rng.permutation(len(all_samples))
        n       = len(all_samples)
        n_test  = int(n * test_split)
        n_val   = int(n * val_split)
        n_train = n - n_val - n_test

        splits  = {
            'train': indices[:n_train],
            'val':   indices[n_train:n_train+n_val],
            'test':  indices[n_train+n_val:]
        }
        self.samples = [all_samples[i] for i in splits[split]]
        print(f"  {split}: {len(self.samples)} samples")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

# ─── TRANSFORM ────────────────────────────────────────────
img_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

def main():
    device = torch.device(DEVICE)
    print(f"Device: {device}")

    # Load test set
    test_ds = LeukemiaDataset(DATA_ROOT, 'test', img_tf)
    test_loader = DataLoader(test_ds, batch_size=16,
                             shuffle=False, num_workers=4)

    # Load model
    model = models.resnet34(pretrained=False)
    model.fc = nn.Linear(512, 4)
    model.load_state_dict(torch.load(MODEL_PATH,
                          map_location=device))
    model = model.to(device)
    model.eval()
    print("Model loaded.")

    # Run inference
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images  = images.to(device)
            outputs = model(images)
            preds   = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Metrics
    accuracy = (all_preds == all_labels).mean()
    print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    print("\nClassification Report:")
    print(classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:")
    print(cm)

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES,
                cmap='Blues')
    plt.title('ResNet34 Test Set Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{RESULTS}/confusion_matrix.png', dpi=100)
    print(f"\nConfusion matrix saved.")

    # Save results
    results = {
        'test_accuracy': float(accuracy),
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(
            all_labels, all_preds,
            target_names=CLASS_NAMES,
            output_dict=True)
    }
    with open(f'{RESULTS}/test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("Results saved.")

if __name__ == '__main__':
    main()
