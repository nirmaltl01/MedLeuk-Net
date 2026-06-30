import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
import segmentation_models_pytorch as smp
from tqdm import tqdm
import json

# ─── CONFIG ───────────────────────────────────────────────
CONFIG = {
    'data_root':   '/home/intern_vk26/leukemia_project/data/leukemia_data',
    'model_dir':   '/home/intern_vk26/leukemia_project/models',
    'results_dir': '/home/intern_vk26/leukemia_project/results',
    'batch_size':  16,
    'num_epochs':  50,
    'lr':          1e-4,
    'img_size':    256,
    'seed':        42,
    'device':      'cuda:0',
}
os.makedirs(CONFIG['model_dir'],   exist_ok=True)
os.makedirs(CONFIG['results_dir'], exist_ok=True)


# ─── DATASET ──────────────────────────────────────────────
class LeukemiaDataset(Dataset):
    def __init__(self, root_dir, split='train',
                 transform=None,
                 val_split=0.15, test_split=0.05, seed=42):
        self.transform = transform
        self.class_map = {
            'Benign': 0, 'Early': 1, 'Pre': 2, 'Pro': 3
        }
        self.samples = []

        original_root = Path(root_dir) / 'Original'

        all_samples = []
        for cls, idx in self.class_map.items():
            folder = original_root / cls
            for img_path in sorted(folder.glob('*.jpg')):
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
        print(f"  {split:5s}: {len(self.samples)} samples")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


# ─── TRANSFORMS ───────────────────────────────────────────
img_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ─── METRICS ──────────────────────────────────────────────
def compute_metrics(outputs, labels):
    preds   = outputs.argmax(dim=1)
    correct = (preds == labels).sum().item()
    total   = labels.size(0)

    # Per class accuracy
    class_correct = [0] * 4
    class_total   = [0] * 4
    for p, l in zip(preds, labels):
        class_total[l.item()]   += 1
        if p == l:
            class_correct[l.item()] += 1

    return correct, total, class_correct, class_total


# ─── MAIN ─────────────────────────────────────────────────
def main():
    torch.manual_seed(CONFIG['seed'])
    device = torch.device(CONFIG['device'])
    print(f"\nDevice: {device} "
          f"({torch.cuda.get_device_name(device)})\n")

    print("Loading datasets...")
    train_ds = LeukemiaDataset(
        CONFIG['data_root'], 'train', img_tf)
    val_ds   = LeukemiaDataset(
        CONFIG['data_root'], 'val',   img_tf)

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG['batch_size'],
        shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(
        val_ds,   batch_size=CONFIG['batch_size'],
        shuffle=False, num_workers=4, pin_memory=True)

    # Class weights for imbalance
    class_counts  = torch.tensor(
        [504, 985, 963, 804], dtype=torch.float)
    class_weights = (1.0 / class_counts)
    class_weights = class_weights / class_weights.sum() * 4
    class_weights = class_weights.to(device)

    # ResNet34 classifier
    import torchvision.models as models
    model = models.resnet34(pretrained=True)
    model.fc = nn.Linear(512, 4)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=CONFIG['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=5,
        factor=0.5, verbose=True)

    best_acc = 0.0
    history  = []

    print(f"\nStarting training for "
          f"{CONFIG['num_epochs']} epochs...\n")

    for epoch in range(1, CONFIG['num_epochs']+1):
        # Train
        model.train()
        train_loss    = 0
        train_correct = 0
        train_total   = 0

        for images, labels in tqdm(
                train_loader,
                desc=f'Epoch {epoch}/{CONFIG["num_epochs"]}',
                leave=False):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item()
            c, t, _, _     = compute_metrics(outputs, labels)
            train_correct += c
            train_total   += t

        train_loss /= len(train_loader)
        train_acc   = train_correct / train_total

        # Validate
        model.eval()
        val_loss    = 0
        val_correct = 0
        val_total   = 0
        vc = [0]*4
        vt = [0]*4

        with torch.no_grad():
            for images, labels in val_loader:
                images  = images.to(device)
                labels  = labels.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                c, t, cc, ct = compute_metrics(outputs, labels)
                val_correct += c
                val_total   += t
                for i in range(4):
                    vc[i] += cc[i]
                    vt[i] += ct[i]

        val_loss /= len(val_loader)
        val_acc   = val_correct / val_total

        scheduler.step(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(),
                f"{CONFIG['model_dir']}/classifier_best.pth")

        class_names = ['Benign','Early','Pre','Pro']
        per_class   = {class_names[i]:
                       round(vc[i]/vt[i] if vt[i]>0 else 0, 4)
                       for i in range(4)}

        history.append({
            'epoch':      epoch,
            'train_loss': train_loss,
            'train_acc':  train_acc,
            'val_loss':   val_loss,
            'val_acc':    val_acc,
            'per_class':  per_class
        })

        print(f"Epoch {epoch:03d}/{CONFIG['num_epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | "
              f"{per_class}")

    with open(
            f"{CONFIG['results_dir']}/classifier_history.json",
            'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nBest Val Accuracy: {best_acc:.4f}")
    print(f"Model saved to: {CONFIG['model_dir']}/classifier_best.pth")


if __name__ == '__main__':
    main()
