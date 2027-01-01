# regen_confusion.py
# Regenerates results/resnet_confusion.png from the seed 0 checkpoint, no retraining.
# Run from the notebooks folder:   python regen_confusion.py

import numpy as np
import h5py
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")

CLASS_NAMES = ["Smooth", "Spiral", "Edge-on / Disturbed"]

# same remap and same split seed as pytorch_cnn.ipynb, so this is the exact same test set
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


eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
test_dl = DataLoader(GalaxyDataset(X_test, y_test, eval_tf), batch_size=32, shuffle=False)

# load the seed 0 checkpoint, no training happens here
resnet = models.resnet18(weights=None)
resnet.fc = nn.Linear(512, 3)
resnet.load_state_dict(torch.load("../checkpoints/resnet18_seed0.pth", map_location=device))
resnet = resnet.to(device)
resnet.eval()
print("Loaded checkpoints/resnet18_seed0.pth")

preds, trues = [], []
with torch.no_grad():
    for imgs, labels in test_dl:
        out = resnet(imgs.to(device)).argmax(1).cpu().numpy()
        preds.extend(out)
        trues.extend(labels.numpy())

preds, trues = np.array(preds), np.array(trues)
acc = (preds == trues).mean()
print(f"ResNet-18 (seed 0) test accuracy: {acc * 100:.2f}%  (expect 90.23%)")

cm = confusion_matrix(trues, preds)
print("Confusion matrix:")
print(cm)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=0.5, ax=ax)
ax.set_ylabel("True label")
ax.set_xlabel("Predicted label")
ax.set_title("Confusion matrix — ResNet-18 (seed 0)")
plt.tight_layout()
plt.savefig("../results/resnet_confusion.png", bbox_inches="tight", dpi=150)
print("Saved ../results/resnet_confusion.png")
