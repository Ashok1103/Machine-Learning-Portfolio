# regen_cnn_confusion.py
# Regenerates results/cnn_confusion.png from the custom CNN's seed 0 checkpoint,
# matching the seed 0 choice used for the ResNet-18 confusion matrix.
# Run from the notebooks folder:   python regen_cnn_confusion.py

import numpy as np
import h5py
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")

CLASS_NAMES = ["Smooth", "Spiral", "Edge-on / Disturbed"]

remap = {2: 0, 3: 0, 4: 0, 5: 1, 6: 1, 7: 1, 0: 2, 1: 2, 8: 2, 9: 2}

with h5py.File("../data/Galaxy10_DECals.h5", "r") as f:
    X_all = f["images"][:]
    y_all = np.array([remap[l] for l in f["ans"][:]], dtype=np.int64)

X_tv, X_test, y_tv, y_test = train_test_split(
    X_all, y_all, test_size=0.15, stratify=y_all, random_state=42
)


class GalaxyDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        return self.transform(img), self.labels[idx]


# 128x128, 0.5/0.5/0.5 normalisation, same as the custom CNN training setup
eval_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
test_dl = DataLoader(GalaxyDataset(X_test, y_test, eval_tf), batch_size=64, shuffle=False)


class GalaxyCNN(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.4), nn.Linear(128, n_classes)
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


model = GalaxyCNN().to(device)
model.load_state_dict(torch.load("../checkpoints/custom_cnn_seed0.pth", map_location=device))
model.eval()
print("Loaded checkpoints/custom_cnn_seed0.pth")

preds, trues = [], []
with torch.no_grad():
    for imgs, labels in test_dl:
        out = model(imgs.to(device)).argmax(1).cpu().numpy()
        preds.extend(out)
        trues.extend(labels.numpy())

preds, trues = np.array(preds), np.array(trues)
acc = (preds == trues).mean()
print(f"Custom CNN (seed 0) test accuracy: {acc * 100:.2f}%  (expect 87.22%)")

cm = confusion_matrix(trues, preds)
print("Confusion matrix:")
print(cm)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, linewidths=0.5, ax=ax)
ax.set_ylabel("True label")
ax.set_xlabel("Predicted label")
ax.set_title("Confusion matrix — Custom CNN (seed 0)")
plt.tight_layout()
plt.savefig("../results/cnn_confusion.png", bbox_inches="tight", dpi=150)
print("Saved ../results/cnn_confusion.png")