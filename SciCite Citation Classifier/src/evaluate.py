"""
Evaluate the fine-tuned DistilBERT model on the SciCite test set.

Loads the best run from train.py (lr2e-5_bs16, the highest val accuracy),
runs it on the held-out test set, and saves a classification report and
confusion matrix, same pattern as the galaxy classifier evaluation.
"""

import os

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_from_disk
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification

# change this if a different run ends up winning
BEST_MODEL_DIR = "models/lr2e-5_bs16/final"
DATA_DIR = "data/tokenized"
RESULTS_DIR = "results"
BATCH_SIZE = 32

# class order comes from the dataset's own label feature, see preprocess.py output
LABEL_NAMES = ["method", "background", "result"]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Loading model from {BEST_MODEL_DIR}")
    model = AutoModelForSequenceClassification.from_pretrained(BEST_MODEL_DIR)
    model.to(device)
    model.eval()

    dataset = load_from_disk(DATA_DIR)
    test_set = dataset["test"]
    loader = DataLoader(test_set, batch_size=BATCH_SIZE)

    all_preds = []
    all_labels = []

    print("Running inference on test set...")
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    # classification report: precision, recall, f1 per class
    report = classification_report(all_labels, all_preds, target_names=LABEL_NAMES)
    print("\nClassification Report:")
    print(report)

    with open(f"{RESULTS_DIR}/classification_report.txt", "w") as f:
        f.write(report)

    # confusion matrix as a heatmap, saved as a PNG for the README
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - SciCite Test Set")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/confusion_matrix.png", dpi=150)
    print(f"\nSaved confusion matrix to {RESULTS_DIR}/confusion_matrix.png")


if __name__ == "__main__":
    main()