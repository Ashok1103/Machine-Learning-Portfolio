# seeded_runs.py
# Retrains the ResNet-18 two-stage model with 3 fixed seeds and reports mean +/- std
# of test accuracy. Same data split, model and settings as pytorch_cnn.ipynb.
#
# Run from the notebooks folder:   python seeded_runs.py
# Add the custom CNN too:          python seeded_runs.py --cnn
# It saves results after every run, so if it stops you can run it again and it
# skips the seeds that are already done.

import os, sys, json, time, random
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from PIL import Image
import mlflow

SEEDS = [0, 1, 2]
DO_CNN = "--cnn" in sys.argv
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("../results", exist_ok=True)
os.makedirs("../checkpoints", exist_ok=True)
RESULTS_FILE = "../results/seeded_runs.json"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# data: same remap and same fixed split as the notebook (split seed stays 42,
# only the training seed changes between runs)
remap = {2: 0, 3: 0, 4: 0, 5: 1, 6: 1, 7: 1, 0: 2, 1: 2, 8: 2, 9: 2}
with h5py.File("../data/Galaxy10_DECals.h5", "r") as f:
    X_all = f["images"][:]
    y_all = np.array([remap[l] for l in f["ans"][:]], dtype=np.int64)

X_tv, X_test, y_tv, y_test = train_test_split(X_all, y_all, test_size=0.15, stratify=y_all, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.15 / 0.85, stratify=y_tv, random_state=42)
print(f"train {len(y_train)}  val {len(y_val)}  test {len(y_test)}")


class GalaxyDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def make_tfs(size, mean, std):
    train_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(), transforms.RandomRotation(30),
        transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)])
    return train_tf, eval_tf


def make_loaders(size, mean, std, batch, seed):
    train_tf, eval_tf = make_tfs(size, mean, std)
    g = torch.Generator()
    g.manual_seed(seed)   # controls the shuffle order
    train_dl = DataLoader(GalaxyDataset(X_train, y_train, train_tf), batch_size=batch,
                          shuffle=True, num_workers=0, pin_memory=True, generator=g)
    val_dl = DataLoader(GalaxyDataset(X_val, y_val, eval_tf), batch_size=batch, shuffle=False, num_workers=0, pin_memory=True)
    test_dl = DataLoader(GalaxyDataset(X_test, y_test, eval_tf), batch_size=batch, shuffle=False, num_workers=0, pin_memory=True)
    return train_dl, val_dl, test_dl


def train_model(model, train_dl, val_dl, epochs, lr, label):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val, best_state = 0, None
    for epoch in range(epochs):
        model.train()
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in val_dl:
                imgs, labels = imgs.to(device), labels.to(device)
                correct += (model(imgs).argmax(1) == labels).sum().item()
                total += len(labels)
        val_acc = correct / total
        scheduler.step()
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 5 == 0:
            print(f"[{label}] epoch {epoch + 1}  val acc {val_acc:.4f}")
    model.load_state_dict(best_state)   # best validation epoch, never chosen on test
    return best_val


def test_accuracy(model, test_dl):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in test_dl:
            correct += (model(imgs.to(device)).argmax(1).cpu() == labels).sum().item()
            total += len(labels)
    return correct, total


class GalaxyCNN(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def run_resnet(seed):
    set_seed(seed)
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_dl, val_dl, test_dl = make_loaders(224, mean, std, 32, seed)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(512, 3)
    model = model.to(device)
    for name, p in model.named_parameters():          # stage 1: head only
        if "fc" not in name:
            p.requires_grad = False
    train_model(model, train_dl, val_dl, 5, 1e-3, f"ResNet s{seed} head")
    for name, p in model.named_parameters():          # stage 2: layer3, layer4, head
        if any(k in name for k in ["layer3", "layer4", "fc"]):
            p.requires_grad = True
    val_acc = train_model(model, train_dl, val_dl, 25, 3e-4, f"ResNet s{seed} ft")
    c, t = test_accuracy(model, test_dl)
    torch.save(model.state_dict(), f"../checkpoints/resnet18_seed{seed}.pth")
    return val_acc, c, t


def run_cnn(seed):
    set_seed(seed)
    train_dl, val_dl, test_dl = make_loaders(128, [0.5] * 3, [0.5] * 3, 64, seed)
    model = GalaxyCNN().to(device)
    val_acc = train_model(model, train_dl, val_dl, 30, 1e-3, f"CNN s{seed}")
    c, t = test_accuracy(model, test_dl)
    torch.save(model.state_dict(), f"../checkpoints/custom_cnn_seed{seed}.pth")
    return val_acc, c, t


results = json.load(open(RESULTS_FILE)) if os.path.exists(RESULTS_FILE) else {}
mlflow.set_experiment("galaxy-morphology")

jobs = [("resnet18", run_resnet)] + ([("custom_cnn", run_cnn)] if DO_CNN else [])
for name, fn in jobs:
    results.setdefault(name, {})
    for seed in SEEDS:
        if str(seed) in results[name]:
            print(f"{name} seed {seed} already done, skipping")
            continue
        t0 = time.time()
        with mlflow.start_run(run_name=f"{name}-seed{seed}"):
            val_acc, c, t = fn(seed)
            mlflow.log_params({"seed": seed, "model": name})
            mlflow.log_metrics({"val_acc": val_acc, "test_acc": c / t})
        results[name][str(seed)] = {"val_acc": val_acc, "test_correct": c, "test_total": t, "test_acc": c / t}
        json.dump(results, open(RESULTS_FILE, "w"), indent=2)
        print(f"{name} seed {seed}: test {c}/{t} = {c / t * 100:.2f}%  ({(time.time() - t0) / 60:.1f} min)")

print("\nSummary (test accuracy, mean +/- std over seeds, std uses n-1)")
for name in results:
    accs = np.array([r["test_acc"] for r in results[name].values()]) * 100
    if len(accs) > 1:
        print(f"{name}: {accs.mean():.2f} +/- {accs.std(ddof=1):.2f}  "
              f"(runs: {', '.join(f'{a:.2f}' for a in accs)})")