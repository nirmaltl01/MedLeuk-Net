import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as TF
import torchvision.models as models
import segmentation_models_pytorch as smp
from ultralytics import YOLO
from sklearn.metrics import (confusion_matrix,
                              classification_report,
                              accuracy_score)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time

# ─── CONFIG ───────────────────────────────────────────────
DEVICE           = 'cuda:0'
YOLO_MODEL       = '/home/intern_vk26/leukemia_project/models/yolov8_leukemia/weights/best.pt'
UNET_MODEL       = '/home/intern_vk26/leukemia_project/models/unetpp_best.pth'
CLASSIFIER_MODEL = '/home/intern_vk26/leukemia_project/models/classifier_best.pth'
DATA_ROOT        = '/home/intern_vk26/leukemia_project/data/leukemia_data'
RESULTS_DIR      = '/home/intern_vk26/leukemia_project/results'
CLASS_NAMES      = ['Benign', 'Early', 'Pre', 'Pro']
SEED             = 42
VAL_SPLIT        = 0.15
TEST_SPLIT       = 0.05
MIN_COVERAGE     = 0.02

# ─── LOAD MODELS ──────────────────────────────────────────
print("Loading models...")
device = torch.device(DEVICE)

detector = YOLO(YOLO_MODEL)
print("  YOLOv8 loaded.")

segmentor = smp.UnetPlusPlus(
    encoder_name='resnet34',
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None
).to(device)
segmentor.load_state_dict(torch.load(UNET_MODEL,
    map_location=device, weights_only=False))
segmentor.eval()
print("  UNet++ loaded.")

classifier = models.resnet34(weights=None)
classifier.fc = nn.Linear(512, 4)
classifier.load_state_dict(torch.load(CLASSIFIER_MODEL,
    map_location=device, weights_only=False))
classifier = classifier.to(device)
classifier.eval()
print("  ResNet34 loaded.")


# ─── GET TEST SET ─────────────────────────────────────────
def get_test_samples():
    class_map     = {'Benign':0,'Early':1,'Pre':2,'Pro':3}
    original_root = Path(DATA_ROOT) / 'Original'

    all_samples = []
    for cls, idx in class_map.items():
        for img_path in sorted(
                (original_root/cls).glob('*.jpg')):
            all_samples.append((str(img_path), idx))

    rng     = np.random.default_rng(SEED)
    indices = rng.permutation(len(all_samples))
    n       = len(all_samples)
    n_test  = int(n * TEST_SPLIT)
    n_val   = int(n * VAL_SPLIT)
    n_train = n - n_val - n_test

    test_indices = indices[n_train+n_val:]
    test_samples = [all_samples[i] for i in test_indices]
    print(f"Test samples: {len(test_samples)}")
    return test_samples


# ─── PIPELINE INFERENCE ───────────────────────────────────
def pipeline_predict(image_path):
    orig_img = Image.open(image_path).convert('RGB')
    orig_arr = np.array(orig_img)
    h, w     = orig_arr.shape[:2]

    # Stage 1 — Detection
    det_results = detector(image_path, verbose=False)
    boxes       = det_results[0].boxes

    if boxes is None or len(boxes) == 0:
        x1, y1, x2, y2 = 0, 0, w, h
    else:
        conf_scores     = boxes.conf.cpu().numpy()
        best_idx        = int(conf_scores.argmax())
        best_box        = boxes.xyxy[best_idx].cpu().numpy()
        x1,y1,x2,y2    = [int(v) for v in best_box[:4]]
        x1,y1           = max(0,x1), max(0,y1)
        x2,y2           = min(w,x2), min(h,y2)

    # Stage 2 — Segmentation
    crop         = orig_img.crop((x1,y1,x2,y2))
    crop_resized = crop.resize((256,256), Image.BILINEAR)
    seg_tensor   = TF.to_tensor(crop_resized)
    seg_tensor   = TF.normalize(seg_tensor,
                                [0.485,0.456,0.406],
                                [0.229,0.224,0.225])
    seg_tensor   = seg_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        seg_out = segmentor(seg_tensor)
        mask    = (torch.sigmoid(seg_out)>0.5).float()
        mask    = mask.squeeze().cpu().numpy()

    # Stage 3 — Classification on full image
    full_img   = orig_img.resize((256,256), Image.BILINEAR)
    cls_tensor = TF.to_tensor(full_img)
    cls_tensor = TF.normalize(cls_tensor,
                              [0.485,0.456,0.406],
                              [0.229,0.224,0.225])
    cls_tensor = cls_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        cls_out    = classifier(cls_tensor)
        probs      = torch.softmax(cls_out, dim=1)
        pred_cls   = probs.argmax(dim=1).item()
        confidence = probs.max().item()

    return pred_cls, confidence, mask


# ─── CLASSIFIER ONLY ──────────────────────────────────────
def classifier_predict(image_path):
    orig_img   = Image.open(image_path).convert('RGB')
    full_img   = orig_img.resize((256,256), Image.BILINEAR)
    cls_tensor = TF.to_tensor(full_img)
    cls_tensor = TF.normalize(cls_tensor,
                              [0.485,0.456,0.406],
                              [0.229,0.224,0.225])
    cls_tensor = cls_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        cls_out  = classifier(cls_tensor)
        probs    = torch.softmax(cls_out, dim=1)
        pred_cls = probs.argmax(dim=1).item()
    return pred_cls


# ─── PLOT CONFUSION MATRIX ────────────────────────────────
def plot_cm(cm, title, filename):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES,
                cmap='Blues')
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/{filename}', dpi=100)
    plt.close()
    print(f"  Saved: {filename}")


# ─── MAIN ─────────────────────────────────────────────────
def main():
    test_samples = get_test_samples()

    # ── Variant 1: Classifier alone ───────────────────────
    print("\nVariant 1: ResNet34 alone...")
    cls_preds  = []
    cls_labels = []
    for img_path, label in test_samples:
        pred = classifier_predict(img_path)
        cls_preds.append(pred)
        cls_labels.append(label)

    cls_acc = accuracy_score(cls_labels, cls_preds)
    print(f"  Accuracy: {cls_acc:.4f}")
    plot_cm(confusion_matrix(cls_labels, cls_preds),
            'ResNet34 Alone', 'cm_classifier_only.png')

    # ── Variant 2: Full pipeline ───────────────────────────
    print("\nVariant 2: Full Pipeline (YOLO+UNet+++ResNet34)...")
    pip_preds  = []
    pip_labels = []
    times      = []

    for i, (img_path, label) in enumerate(test_samples):
        start = time.time()
        pred, conf, mask = pipeline_predict(img_path)
        elapsed = time.time() - start

        pip_preds.append(pred)
        pip_labels.append(label)
        times.append(elapsed)

        if i % 20 == 0:
            print(f"  {i}/{len(test_samples)}")

    pip_acc = accuracy_score(pip_labels, pip_preds)
    avg_time = np.mean(times) * 1000
    print(f"  Accuracy: {pip_acc:.4f}")
    print(f"  Avg inference time: {avg_time:.1f}ms per image")
    plot_cm(confusion_matrix(pip_labels, pip_preds),
            'Full Pipeline', 'cm_pipeline.png')

    # ── Summary ───────────────────────────────────────────
    print("\n" + "="*60)
    print("ABLATION STUDY RESULTS")
    print("="*60)
    print(f"{'Variant':<35} {'Accuracy':>10}")
    print("-"*60)
    print(f"{'ResNet34 alone':<35} {cls_acc:>10.4f}")
    print(f"{'Full Pipeline (YOLO+UNet+++ResNet)':<35} {pip_acc:>10.4f}")
    print("="*60)

    print("\nFull Pipeline Classification Report:")
    print(classification_report(pip_labels, pip_preds,
                                 target_names=CLASS_NAMES))

    # Save results
    results = {
        'classifier_only_accuracy': float(cls_acc),
        'pipeline_accuracy':        float(pip_acc),
        'avg_inference_time_ms':    float(avg_time),
        'pipeline_report': classification_report(
            pip_labels, pip_preds,
            target_names=CLASS_NAMES,
            output_dict=True)
    }
    with open(f'{RESULTS_DIR}/ablation_results.json','w') as f:
        json.dump(results, f, indent=2)
    print("\nAll results saved.")


if __name__ == '__main__':
    main()



