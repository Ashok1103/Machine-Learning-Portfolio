# regen_gradcam.py
# Regenerates results/gradcam_correct.png, gradcam_wrong.png and gradcam_spirals.png
# from the seed 0 checkpoint. Same selection logic as gradcam.ipynb, so it picks the
# same example galaxies, just scored with the seed 0 weights.
# Run from the notebooks folder:   python regen_gradcam.py

import numpy as np
import h5py
import torch
import torch.nn as nn
from torchvision import transforms, models
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from sklearn.model_selection import train_test_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")

CLASS_NAMES = ["Smooth", "Spiral", "Edge-on / Disturbed"]

remap = {2: 0, 3: 0, 4: 0, 5: 1, 6: 1, 7: 1, 0: 2, 1: 2, 8: 2, 9: 2}

with h5py.File("../data/Galaxy10_DECals.h5", "r") as f:
    X_all = f["images"][:]
    y_all = np.array([remap[l] for l in f["ans"][:]], dtype=np.int64)

_, X_test, _, y_test = train_test_split(
    X_all, y_all, test_size=0.15, stratify=y_all, random_state=42
)
print(f"Test set: {len(X_test)} images")

resnet = models.resnet18(weights=None)
resnet.fc = nn.Linear(512, 3)
resnet.load_state_dict(torch.load("../checkpoints/resnet18_seed0.pth", map_location=device))
resnet = resnet.to(device)
resnet.eval()
print("Loaded checkpoints/resnet18_seed0.pth")


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.grads = None
        self.feats = None
        target_layer.register_forward_hook(self._save_feats)
        target_layer.register_full_backward_hook(self._save_grads)

    def _save_feats(self, module, input, output):
        self.feats = output.detach()

    def _save_grads(self, module, grad_in, grad_out):
        self.grads = grad_out[0].detach()

    def __call__(self, img_tensor, class_idx=None):
        self.model.zero_grad()
        out = self.model(img_tensor)
        if class_idx is None:
            class_idx = out.argmax(dim=1).item()
        out[0, class_idx].backward()
        weights = self.grads[0].mean(dim=(1, 2))
        cam = (weights[:, None, None] * self.feats[0]).sum(dim=0)
        cam = torch.relu(cam)
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam.cpu().numpy(), class_idx, out.softmax(dim=1)[0].detach().cpu().numpy()


gradcam = GradCAM(resnet, resnet.layer4)
print("GradCAM ready, hooked into resnet.layer4")

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def overlay_cam(img_np, cam_map, alpha=0.45):
    img_resized = np.array(Image.fromarray(img_np).resize((224, 224)))
    heatmap = Image.fromarray(np.uint8(255 * cam_map)).resize((224, 224), Image.BILINEAR)
    heatmap = np.array(heatmap) / 255.0
    coloured = cm.jet(heatmap)[..., :3]
    overlay = (1 - alpha) * img_resized / 255.0 + alpha * coloured
    return np.clip(overlay, 0, 1)


def predict_single(img_np):
    img_pil = Image.fromarray(img_np)
    img_tensor = preprocess(img_pil).unsqueeze(0).to(device)
    cam_map, pred_cls, probs = gradcam(img_tensor)
    return cam_map, pred_cls, probs


def show_gradcam_grid(indices, title, fname):
    n = len(indices)
    fig, axes = plt.subplots(n, 2, figsize=(7, n * 3.2))
    fig.suptitle(title, fontweight="bold", fontsize=13, y=1.01)
    if n == 1:
        axes = [axes]
    for ax_row, idx in zip(axes, indices):
        img_np = X_test[idx]
        true_cls = y_test[idx]
        cam_map, pred_cls, probs = predict_single(img_np)
        ax_row[0].imshow(Image.fromarray(img_np).resize((224, 224)))
        ax_row[0].set_title(f"True: {CLASS_NAMES[true_cls]}", fontsize=9)
        ax_row[0].axis("off")
        overlay = overlay_cam(img_np, cam_map)
        correct = pred_cls == true_cls
        color = "#2E7D52" if correct else "#C0392B"
        status = "correct" if correct else "wrong"
        ax_row[1].imshow(overlay)
        ax_row[1].set_title(
            f"{status} Pred: {CLASS_NAMES[pred_cls]} ({probs[pred_cls] * 100:.0f}%)",
            fontsize=9, color=color, fontweight="bold"
        )
        ax_row[1].axis("off")
    plt.tight_layout()
    plt.savefig(f"../results/{fname}", bbox_inches="tight", dpi=150)
    print(f"Saved ../results/{fname}")


# 1. one confident correct prediction per class
rng = np.random.default_rng(0)
correct_idxs = []
for cls in range(3):
    cls_idxs = np.where(y_test == cls)[0]
    for idx in rng.permutation(cls_idxs):
        cam_map, pred, probs = predict_single(X_test[idx])
        if pred == cls and probs[cls] > 0.85:
            correct_idxs.append(idx)
            break

show_gradcam_grid(correct_idxs, "Grad-CAM correctly classified (one per class)", "gradcam_correct.png")

# 2. misclassified examples, prioritising edge-on predicted as smooth
wrong_idxs = []
for idx in rng.permutation(np.where(y_test == 2)[0]):
    cam_map, pred, probs = predict_single(X_test[idx])
    if pred == 0:
        wrong_idxs.append(idx)
        if len(wrong_idxs) == 2:
            break

for idx in rng.permutation(np.arange(len(y_test))):
    if len(wrong_idxs) == 4:
        break
    cam_map, pred, probs = predict_single(X_test[idx])
    if pred != y_test[idx] and idx not in wrong_idxs:
        wrong_idxs.append(idx)

show_gradcam_grid(wrong_idxs, "Grad-CAM misclassified examples", "gradcam_wrong.png")

# 3. top 6 most confident spiral predictions
spiral_idxs, spiral_confs = [], []
for idx in np.where(y_test == 1)[0]:
    cam_map, pred, probs = predict_single(X_test[idx])
    if pred == 1:
        spiral_idxs.append(idx)
        spiral_confs.append(probs[1])

top6 = np.argsort(spiral_confs)[-6:][::-1]
top_spiral_idxs = [spiral_idxs[i] for i in top6]

fig, axes = plt.subplots(2, 6, figsize=(16, 6))
fig.suptitle("Grad-CAM on top-6 most confident spiral predictions. Does the model see the arms?",
             fontweight="bold")
for col, idx in enumerate(top_spiral_idxs):
    img_np = X_test[idx]
    cam_map, pred, probs = predict_single(img_np)
    axes[0, col].imshow(Image.fromarray(img_np).resize((224, 224)))
    axes[0, col].set_title(f"{probs[1] * 100:.0f}%", fontsize=9)
    axes[0, col].axis("off")
    axes[1, col].imshow(overlay_cam(img_np, cam_map))
    axes[1, col].axis("off")
axes[0, 0].set_ylabel("Original", fontsize=9, fontweight="bold")
axes[1, 0].set_ylabel("Grad-CAM", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.savefig("../results/gradcam_spirals.png", bbox_inches="tight", dpi=150)
print("Saved ../results/gradcam_spirals.png")

print("\nAll Grad-CAM figures regenerated from seed 0 weights.")
