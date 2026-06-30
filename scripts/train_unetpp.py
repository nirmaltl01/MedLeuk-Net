import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
from tqdm import tqdm
import json
import random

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
    'min_coverage': 0.02,  # skip masks with less than 2% cell
}
os.makedirs(CONFIG['model_dir'],   exist_ok=True)
os.makedirs(CONFIG['results_dir'], exist_ok=True)


# ─── DATASET ──────────────────────────────────────────────
class LeukemiaSegDataset(Dataset):
    def __init__(self, root_dir, split='train',
                 val_split=0.15, test_split=0.05,
                 seed=42, min_coverage=0.02,
                 img_size=256):
        self.img_size    = img_size
        self.split       = split
        self.class_map   = {
            'Benign':0, 'Early':1, 'Pre':2, 'Pro':3
        }
        self.samples = []

        original_root  = Path(root_dir) / 'Original'
        segmented_root = Path(root_dir) / 'Segmented'

        all_samples = []
        skipped     = 0

        for cls, idx in self.class_map.items():
            orig_folder = original_root  / cls
            seg_folder  = segmented_root / cls

            for img_path in sorted(orig_folder.glob('*.jpg')):
                seg_path = seg_folder / img_path.name
                if not seg_path.exists():
                    skipped += 1
                    continue

                # Check mask is not black
                seg_arr  = np.array(
                    Image.open(seg_path).convert('RGB'))
                binary   = (seg_arr.sum(axis=2) > 30)
                coverage = binary.sum() / binary.size

                if coverage < min_coverage:
                    skipped += 1
                    continue

                all_samples.append((
                    str(img_path),
                    str(seg_path),
                    idx
                ))

        print(f"Total usable pairs: {len(all_samples)} "
              f"(skipped {skipped} black masks)")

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
        img_path, seg_path, label = self.samples[idx]

        image = Image.open(img_path).convert('RGB')
        seg   = Image.open(seg_path).convert('RGB')

        # Convert segmented image to binary mask
        seg_arr = np.array(seg)
        binary  = (seg_arr.sum(axis=2) > 30).astype(np.uint8)
        mask    = Image.fromarray(binary * 255, mode='L')

        # Resize
        image = image.resize(
            (self.img_size, self.img_size),
            Image.BILINEAR
        )

        mask = mask.resize(
            (self.img_size, self.img_size),
            Image.NEAREST
        )

        # Random augmentation during training
        if self.split == 'train':
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)

        # Convert to tensor
        image = TF.to_tensor(image)

        image = TF.normalize(
            image,
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )

        mask = TF.to_tensor(mask)

        return image, mask, label

 


# ─── METRICS ──────────────────────────────────────────────
def compute_metrics(preds, masks, threshold=0.5):
    preds = (torch.sigmoid(preds) > threshold).float()
    masks = masks.float()

    intersection = (preds * masks).sum(dim=(1,2,3))
    union        = (preds + masks -
                    preds * masks).sum(dim=(1,2,3))

    dice      = ((2 * intersection) /
                 (preds.sum(dim=(1,2,3)) +
                  masks.sum(dim=(1,2,3)) + 1e-8)).mean().item()
    iou       = (intersection /
                 (union + 1e-8)).mean().item()
    accuracy  = (preds == masks).float().mean().item()
    precision = (intersection /
                 (preds.sum(dim=(1,2,3)) + 1e-8)).mean().item()
    recall    = (intersection /
                 (masks.sum(dim=(1,2,3)) + 1e-8)).mean().item()

    return {
        'dice': dice, 'iou': iou,
        'accuracy': accuracy,
        'precision': precision, 'recall': recall
    }


# ─── MAIN ─────────────────────────────────────────────────
def main():
    torch.manual_seed(CONFIG['seed'])
    device = torch.device(CONFIG['device'])
    print(f"\nDevice: {device} "
          f"({torch.cuda.get_device_name(device)})\n")

    print("Loading datasets...")
    train_ds = LeukemiaSegDataset(
        CONFIG['data_root'], 'train',
        min_coverage=CONFIG['min_coverage'],
        img_size=CONFIG['img_size'])
    val_ds   = LeukemiaSegDataset(
        CONFIG['data_root'], 'val',
        min_coverage=CONFIG['min_coverage'],
        img_size=CONFIG['img_size'])

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG['batch_size'],
        shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(
        val_ds,   batch_size=CONFIG['batch_size'],
        shuffle=False, num_workers=4, pin_memory=True)

    print("\nBuilding UNet model...")
    model = smp.UnetPlusPlus(
        encoder_name='resnet34',
        encoder_weights='imagenet',
        in_channels=3,
        classes=1,
        activation=None,
    ).to(device)

    criterion = smp.losses.DiceLoss(mode='binary')
    optimizer = torch.optim.Adam(
        model.parameters(), lr=CONFIG['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max',
        patience=5, factor=0.5, verbose=True)

    best_dice = 0.0
    history   = []

    print(f"\nStarting training "
          f"for {CONFIG['num_epochs']} epochs...\n")

    for epoch in range(1, CONFIG['num_epochs']+1):
        # Train
        model.train()
        train_loss = 0
        for images, masks, _ in tqdm(
                train_loader,
                desc=f'Epoch {epoch}/{CONFIG["num_epochs"]}',
                leave=False):
            images = images.to(device)
            masks  = masks.to(device).float()
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validate
        model.eval()
        val_loss    = 0
        val_metrics = []
        with torch.no_grad():
            for images, masks, _ in val_loader:
                images  = images.to(device)
                masks   = masks.to(device).float()
                outputs = model(images)
                val_loss += criterion(outputs, masks).item()
                val_metrics.append(
                    compute_metrics(outputs, masks))
        val_loss /= len(val_loader)
        avg = {k: np.mean([m[k] for m in val_metrics])
               for k in val_metrics[0]}

        scheduler.step(avg['dice'])

        if avg['dice'] > best_dice:
            best_dice = avg['dice']
            torch.save(
                model.state_dict(),
                f"{CONFIG['model_dir']}/unetpp_best.pth")

        history.append({
            'epoch':      epoch,
            'train_loss': train_loss,
            'val_loss':   val_loss,
            **avg
        })

        print(f"Epoch {epoch:03d}/{CONFIG['num_epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Dice: {avg['dice']:.4f} | "
              f"IoU: {avg['iou']:.4f} | "
              f"Acc: {avg['accuracy']:.4f}")

    with open(
            f"{CONFIG['results_dir']}/unet_seg_history.json",
            'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nBest Dice Score: {best_dice:.4f}")
    print(f"Model saved: "
          f"{CONFIG['model_dir']}/unetpp_best.pth")


if __name__ == '__main__':
    main()

