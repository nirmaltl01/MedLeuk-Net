from ultralytics import YOLO
import json

# ─── CONFIG ───────────────────────────────────────────────
DATA_YAML   = '/home/intern_vk26/leukemia_project/data/yolo_dataset/leukemia.yaml'
RESULTS_DIR = '/home/intern_vk26/leukemia_project/results'
MODEL_DIR   = '/home/intern_vk26/leukemia_project/models'

# Load pretrained YOLOv8 small model
model = YOLO('yolov8s.pt')

# Train
results = model.train(
    data    = DATA_YAML,
    epochs  = 50,
    imgsz   = 256,
    batch   = 16,
    device  = 0,
    project = MODEL_DIR,
    name    = 'yolov8_leukemia',
    verbose = True,
)

# Evaluate on test set
metrics = model.val(
    data   = DATA_YAML,
    split  = 'test',
    device = 0,
)

print("\n" + "="*50)
print("YOLO TEST RESULTS")
print("="*50)
print(f"mAP@0.5:      {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"Precision:    {metrics.box.mp:.4f}")
print(f"Recall:       {metrics.box.mr:.4f}")
print("="*50)

# Save results
output = {
    'map50':     float(metrics.box.map50),
    'map50_95':  float(metrics.box.map),
    'precision': float(metrics.box.mp),
    'recall':    float(metrics.box.mr),
}

with open(f'{RESULTS_DIR}/yolo_results.json', 'w') as f:
    json.dump(output, f, indent=2)

print("Results saved.")
