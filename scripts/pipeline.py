import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as TF
import torchvision.models as models
import segmentation_models_pytorch as smp
from ultralytics import YOLO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import json
DEVICE           = 'cuda:0'
YOLO_MODEL       = '/home/intern_vk26/leukemia_project/models/yolov8_leukemia/weights/best.pt'
UNET_MODEL       = '/home/intern_vk26/leukemia_project/models/unetpp_best.pth'
CLASSIFIER_MODEL = '/home/intern_vk26/leukemia_project/models/classifier_best.pth'
DATA_ROOT        = '/home/intern_vk26/leukemia_project/data/leukemia_data'
RESULTS_DIR      = '/home/intern_vk26/leukemia_project/results'
CLASS_NAMES      = ['Benign', 'Early', 'Pre', 'Pro']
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
print("  UNet loaded.")
classifier = models.resnet34(weights=None)
classifier.fc = nn.Linear(512, 4)
classifier.load_state_dict(torch.load(CLASSIFIER_MODEL,
    map_location=device, weights_only=False))
classifier = classifier.to(device)
classifier.eval()
print("  ResNet34 loaded.")
def run_pipeline(image_path):
    image_path = str(image_path)
    orig_img   = Image.open(image_path).convert('RGB')
    orig_arr   = np.array(orig_img)
    h, w       = orig_arr.shape[:2]
    det_results = detector(image_path, verbose=False)
    boxes       = det_results[0].boxes
    if boxes is None or len(boxes) == 0:
        x1, y1, x2, y2 = 0, 0, w, h
    else:
        conf_scores = boxes.conf.cpu().numpy()
        best_idx    = int(conf_scores.argmax())
        best_box    = boxes.xyxy[best_idx].cpu().numpy()
        x1, y1, x2, y2 = [int(v) for v in best_box[:4]]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
    crop         = orig_img.crop((x1, y1, x2, y2))
    crop_resized = crop.resize((256, 256), Image.BILINEAR)
    seg_tensor = TF.to_tensor(crop_resized)
    seg_tensor = TF.normalize(seg_tensor,
                              [0.485, 0.456, 0.406],
                              [0.229, 0.224, 0.225])
    seg_tensor = seg_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        seg_out = segmentor(seg_tensor)
        mask    = (torch.sigmoid(seg_out) > 0.5).float()
        mask    = mask.squeeze().cpu().numpy()
    full_img   = orig_img.resize((256, 256), Image.BILINEAR)
    cls_tensor = TF.to_tensor(full_img)
    cls_tensor = TF.normalize(cls_tensor,
                              [0.485, 0.456, 0.406],
                              [0.229, 0.224, 0.225])
    cls_tensor = cls_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        cls_out    = classifier(cls_tensor)
        probs      = torch.softmax(cls_out, dim=1)
        pred_cls   = probs.argmax(dim=1).item()
        confidence = probs.max().item()
    result = {
        'box':        [x1, y1, x2, y2],
        'mask':       mask,
        'class_id':   pred_cls,
        'class_name': CLASS_NAMES[pred_cls],
        'confidence': confidence,
        'crop':       crop_resized,
    }
    return orig_img, result
def visualise_result(orig_img, result, true_class, save_path):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(orig_img)
    x1, y1, x2, y2 = result['box']
    rect = patches.Rectangle(
        (x1, y1), x2-x1, y2-y1,
        linewidth=2, edgecolor='red', facecolor='none')
    axes[0].add_patch(rect)
    axes[0].set_title('Stage 1: Detection')
    axes[0].axis('off')
    axes[1].imshow(result['crop'])
    axes[1].set_title('Stage 2: Crop')
    axes[1].axis('off')
    axes[2].imshow(result['mask'], cmap='gray')
    axes[2].set_title('Stage 2: UNet Mask')
    axes[2].axis('off')
    correct = result['class_name'] == true_class
    color   = 'green' if correct else 'red'
    axes[3].imshow(result['crop'])
    axes[3].set_title(
        f"Stage 3: {result['class_name']}\n"
        f"Conf: {result['confidence']*100:.1f}% "
        f"({'CORRECT' if correct else 'WRONG'})",
        color=color)
    axes[3].axis('off')
    plt.suptitle(f"MedLeuk-Net | True: {true_class}", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")
print("\nRunning pipeline...\n")
samples = {
    'Benign': 'WBC-Benign-010.jpg',
    'Early':  'WBC-Malignant-Early-010.jpg',
    'Pre':    'WBC-Malignant-Pre-010.jpg',
    'Pro':    'WBC-Malignant-Pro-010.jpg',
}
pipeline_results = []
for cls, fname in samples.items():
    img_path = Path(DATA_ROOT) / 'Original' / cls / fname
    if not img_path.exists():
        print(f"Skipping {cls} - file not found")
        continue
    print(f"Processing {cls}...")
    orig_img, result = run_pipeline(img_path)
    print(f"  Predicted: {result['class_name']} "
          f"({result['confidence']*100:.1f}%)")
    pipeline_results.append({
        'true_class': cls,
        'pred_class': result['class_name'],
        'confidence': result['confidence'],
        'correct':    cls == result['class_name']
    })
    visualise_result(orig_img, result, cls,
                     f"{RESULTS_DIR}/pipeline_{cls}.png")
print("\n" + "="*50)
print("PIPELINE SUMMARY")
print("="*50)
correct = sum(r['correct'] for r in pipeline_results)
total   = len(pipeline_results)
print(f"Correct: {correct}/{total}")
print()
for r in pipeline_results:
    status = "✓" if r['correct'] else "✗"
    print(f"  {status} True: {r['true_class']:8s} "
          f"-> Pred: {r['pred_class']:8s} "
          f"({r['confidence']*100:.1f}%)")
with open(f'{RESULTS_DIR}/pipeline_results.json', 'w') as f:
    json.dump(pipeline_results, f, indent=2)
print("\nResults saved.")
