import os
import numpy as np
from pathlib import Path
from PIL import Image
import cv2
from skimage.feature import graycomatrix, graycoprops
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score,
                              classification_report,
                              confusion_matrix)
import xgboost as xgb
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ─── CONFIG ───────────────────────────────────────────────
DATA_ROOT   = '/home/intern_vk26/leukemia_project/data/leukemia_data'
RESULTS_DIR = '/home/intern_vk26/leukemia_project/results'
CLASS_NAMES = ['Benign', 'Early', 'Pre', 'Pro']
SEED        = 42

os.makedirs(RESULTS_DIR, exist_ok=True)


# ─── FEATURE EXTRACTION ───────────────────────────────────
def extract_features(image_path):
    """
    Extract colour, texture, and shape features from one image.
    Returns a 1D numpy array of numbers representing the image.
    """
    img     = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    features = []

    # ── 1. Colour histograms (HSV) ─────────────────────────
    # Count pixel distribution across colour ranges
    for channel in cv2.split(img_hsv):
        hist = cv2.calcHist(
            [channel], [0], None, [32], [0, 256])
        hist = hist.flatten() / (hist.sum() + 1e-8)
        features.extend(hist)
    # Adds 96 features (32 bins x 3 channels)

    # ── 2. Texture — GLCM ─────────────────────────────────
    # Measures how pixels relate to their neighbours
    glcm = graycomatrix(
        gray, distances=[1],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        symmetric=True, normed=True)

    for prop in ['contrast','dissimilarity',
                 'homogeneity','energy','correlation']:
        values = graycoprops(glcm, prop).flatten()
        features.extend(values)
    # Adds 20 features (5 properties x 4 angles)

    # ── 3. Shape features ─────────────────────────────────
    # Basic morphological measurements of the cell
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest   = max(contours, key=cv2.contourArea)
        area      = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)
        circ      = (4 * np.pi * area /
                     (perimeter**2 + 1e-8))
        x,y,w,h   = cv2.boundingRect(largest)
        aspect    = w / (h + 1e-8)
        extent    = area / (w * h + 1e-8)
        features.extend([area, perimeter, circ,
                          aspect, extent])
    else:
        features.extend([0, 0, 0, 0, 0])
    # Adds 5 features

    return np.array(features, dtype=np.float32)
    # Total: ~121 features per image


# ─── LOAD DATASET ─────────────────────────────────────────
def load_dataset(root_dir, split='train',
                 val_split=0.15, test_split=0.05, seed=42):
    original_root = Path(root_dir) / 'Original'
    class_map     = {'Benign':0,'Early':1,'Pre':2,'Pro':3}

    all_samples = []
    for cls, idx in class_map.items():
        for img_path in sorted(
                (original_root/cls).glob('*.jpg')):
            all_samples.append((img_path, idx))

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
    selected = [all_samples[i] for i in splits[split]]

    print(f"Extracting features for {split} "
          f"({len(selected)} images)...")

    X, y = [], []
    for i, (img_path, label) in enumerate(selected):
        if i % 200 == 0:
            print(f"  {i}/{len(selected)}")
        X.append(extract_features(img_path))
        y.append(label)

    return np.array(X), np.array(y)


# ─── PLOT CONFUSION MATRIX ────────────────────────────────
def plot_cm(cm, title, filename):
    plt.figure(figsize=(8, 6))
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
    print(f"Saved: {filename}")


# ─── MAIN ─────────────────────────────────────────────────
def main():
    # Load all splits
    X_train, y_train = load_dataset(DATA_ROOT, 'train')
    X_val,   y_val   = load_dataset(DATA_ROOT, 'val')
    X_test,  y_test  = load_dataset(DATA_ROOT, 'test')

    # Combine train+val for final ML training
    X_trainval = np.concatenate([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])
    print(f"\nTrain+Val: {len(X_trainval)} | "
          f"Test: {len(X_test)}")

    # Normalise features — important for SVM
    scaler     = StandardScaler()
    X_trainval = scaler.fit_transform(X_trainval)
    X_test_sc  = scaler.transform(X_test)

    results = {}

    # ── SVM ───────────────────────────────────────────────
    print("\nTraining SVM...")
    svm = SVC(kernel='rbf', C=10,
              gamma='scale', random_state=SEED)
    svm.fit(X_trainval, y_trainval)
    svm_preds = svm.predict(X_test_sc)
    svm_acc   = accuracy_score(y_test, svm_preds)
    print(f"SVM Test Accuracy: {svm_acc:.4f}")
    print(classification_report(
        y_test, svm_preds, target_names=CLASS_NAMES))
    plot_cm(confusion_matrix(y_test, svm_preds),
            'SVM Confusion Matrix', 'cm_svm.png')
    results['SVM'] = float(svm_acc)

    # ── Random Forest ─────────────────────────────────────
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(X_trainval, y_trainval)
    rf_preds = rf.predict(X_test_sc)
    rf_acc   = accuracy_score(y_test, rf_preds)
    print(f"Random Forest Test Accuracy: {rf_acc:.4f}")
    print(classification_report(
        y_test, rf_preds, target_names=CLASS_NAMES))
    plot_cm(confusion_matrix(y_test, rf_preds),
            'Random Forest Confusion Matrix', 'cm_rf.png')
    results['RandomForest'] = float(rf_acc)

    # ── XGBoost ───────────────────────────────────────────
    print("\nTraining XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, max_depth=6,
        learning_rate=0.1, random_state=SEED,
        use_label_encoder=False,
        eval_metric='mlogloss', n_jobs=-1)
    xgb_model.fit(X_trainval, y_trainval)
    xgb_preds = xgb_model.predict(X_test_sc)
    xgb_acc   = accuracy_score(y_test, xgb_preds)
    print(f"XGBoost Test Accuracy: {xgb_acc:.4f}")
    print(classification_report(
        y_test, xgb_preds, target_names=CLASS_NAMES))
    plot_cm(confusion_matrix(y_test, xgb_preds),
            'XGBoost Confusion Matrix', 'cm_xgb.png')
    results['XGBoost'] = float(xgb_acc)

    # ── Summary ───────────────────────────────────────────
    print("\n" + "="*50)
    print("CLASSICAL ML SUMMARY")
    print("="*50)
    for name, acc in results.items():
        print(f"{name:15s}: {acc:.4f} ({acc*100:.2f}%)")
    print(f"{'ResNet34':15s}: 0.9938 (99.38%)")
    print("="*50)

    with open(f'{RESULTS_DIR}/ml_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\nAll results saved.")


if __name__ == '__main__':
    main()
