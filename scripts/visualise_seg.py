import torch
import numpy as np
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE     = 'cuda:0'
MODEL_PATH = '/home/intern_vk26/leukemia_project/models/unet_seg_best.pth'
DATA_ROOT  = '/home/intern_vk26/leukemia_project/data/leukemia_data'
RESULTS    = '/home/intern_vk26/leukemia_project/results'

# Load model
device = torch.device(DEVICE)
model  = smp.Unet(
    encoder_name='resnet34',
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None
).to(device)
model.load_state_dict(torch.load(MODEL_PATH,
                      map_location=device))
model.eval()

# Sample one image from each class
samples = {
    'Benign': 'WBC-Benign-001.jpg',
    'Early':  'WBC-Malignant-Early-001.jpg',
    'Pre':    'WBC-Malignant-Pre-001.jpg',
    'Pro':    'WBC-Malignant-Pro-001.jpg',
}

fig, axes = plt.subplots(3, 4, figsize=(16, 12))

for col, (cls, fname) in enumerate(samples.items()):
    orig_path = f"{DATA_ROOT}/Original/{cls}/{fname}"
    seg_path  = f"{DATA_ROOT}/Segmented/{cls}/{fname}"

    # Load original image
    orig  = Image.open(orig_path).convert('RGB')
    image = orig.resize((256, 256), Image.BILINEAR)

    # Prepare tensor
    tensor = TF.to_tensor(image)
    tensor = TF.normalize(tensor,
                          [0.485,0.456,0.406],
                          [0.229,0.224,0.225])
    tensor = tensor.unsqueeze(0).to(device)

    # Get prediction
    with torch.no_grad():
        output = model(tensor)
        pred   = (torch.sigmoid(output) > 0.5).float()
        pred   = pred.squeeze().cpu().numpy()

    # Load true mask
    seg     = np.array(Image.open(seg_path).convert('RGB'))
    true_mask = (seg.sum(axis=2) > 30).astype(np.uint8) * 255

    # Plot
    axes[0][col].imshow(orig.resize((256,256)))
    axes[0][col].set_title(f'{cls}\nOriginal')
    axes[0][col].axis('off')

    axes[1][col].imshow(true_mask, cmap='gray')
    axes[1][col].set_title(f'{cls}\nTrue Mask')
    axes[1][col].axis('off')

    axes[2][col].imshow(pred, cmap='gray')
    axes[2][col].set_title(f'{cls}\nUNet Prediction')
    axes[2][col].axis('off')

plt.suptitle('Row 1: Original | Row 2: True Mask | Row 3: UNet Prediction',
             fontsize=12)
plt.tight_layout()
plt.savefig(f'{RESULTS}/unet_predictions.png', dpi=100)
print("Saved unet_predictions.png")

