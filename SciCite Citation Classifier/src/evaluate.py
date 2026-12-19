"""
Evaluate the fine-tuned DistilBERT model on the SciCite test set, across
the 3 seed runs from train.py, and report mean and standard deviation
instead of a single number.

Loads each seed's final model from lr2e-5_bs16 (the config picked by
validation accuracy in the original sweep), runs each on the held-out
test set, and aggregates. Nothing here is selected using the test set,
we just average over the three seeds.
"""

import os

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
from datasets import load_from_disk
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification

# one final model per seed, all from the lr2e-5_bs16 config
SEED_MODEL_DIRS = {
    42: "models/lr2e-5_bs16_seed42/final",
    123: "models/lr2e-5_bs16_seed123/final",
    2024: "models/lr2e-5_bs16_seed2024/final",
}
DATA_DIR = "data/tokenized"
RESULTS_DIR = "results"
BATCH_SIZE = 32

# class order comes from the dataset's own label feature, see preprocess.py output
LABEL_NAMES = ["method", "background", "result"]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


def evaluate_one_model(model_dir, test_set):
    print(f"Loading model from {model_dir}")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    loader = DataLoader(test_set, batch_size=BATCH_SIZE)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_preds)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    mlflow.set_experiment("scicite-distilbert")

    dataset = load_from_disk(DATA_DIR)
    test_set = dataset["test"]

    # collect per-seed results so we can average them after
    seed_reports = []
    confusion_matrices = []

    for seed, model_dir in SEED_MODEL_DIRS.items():
        print(f"\n=== Evaluating seed {seed} ===")
        all_labels, all_preds = evaluate_one_model(model_dir, test_set)

        report = classification_report(
            all_labels, all_preds, target_names=LABEL_NAMES, output_dict=True
        )
        test_accuracy = report["accuracy"]
        macro_f1 = report["macro avg"]["f1-score"]

        print(f"seed {seed}: test accuracy = {test_accuracy:.4f}, macro F1 = {macro_f1:.4f}")

        # log this seed's test results as its own MLflow run
        with mlflow.start_run(run_name=f"eval_lr2e-5_bs16_seed{seed}"):
            mlflow.log_param("seed", seed)
            mlflow.log_metric("test_accuracy", test_accuracy)
            mlflow.log_metric("test_macro_f1", macro_f1)

        seed_reports.append(report)
        confusion_matrices.append(confusion_matrix(all_labels, all_preds))

    # aggregate test accuracy and macro F1 across seeds
    accuracies = np.array([r["accuracy"] for r in seed_reports])
    macro_f1s = np.array([r["macro avg"]["f1-score"] for r in seed_reports])

    print("\n=== Aggregated over 3 seeds ===")
    print(f"Test accuracy: {accuracies.mean():.4f} +/- {accuracies.std():.4f}")
    print(f"Macro F1: {macro_f1s.mean():.4f} +/- {macro_f1s.std():.4f}")

    # per-class precision, recall, F1 averaged over seeds
    lines = []
    lines.append(f"Test accuracy: {accuracies.mean():.4f} +/- {accuracies.std():.4f}")
    lines.append(f"Macro F1: {macro_f1s.mean():.4f} +/- {macro_f1s.std():.4f}")
    lines.append("")
    lines.append(f"{'Class':<12}{'Precision':<18}{'Recall':<18}{'F1-score':<18}")

    for class_name in LABEL_NAMES:
        precisions = np.array([r[class_name]["precision"] for r in seed_reports])
        recalls = np.array([r[class_name]["recall"] for r in seed_reports])
        f1s = np.array([r[class_name]["f1-score"] for r in seed_reports])

        lines.append(
            f"{class_name:<12}"
            f"{precisions.mean():.3f} +/- {precisions.std():.3f}   "
            f"{recalls.mean():.3f} +/- {recalls.std():.3f}   "
            f"{f1s.mean():.3f} +/- {f1s.std():.3f}"
        )

    report_text = "\n".join(lines)
    print("\n" + report_text)

    with open(f"{RESULTS_DIR}/classification_report.txt", "w") as f:
        f.write(report_text)

    # average the confusion matrices across seeds and plot that
    avg_cm = np.mean(confusion_matrices, axis=0)
    plt.figure(figsize=(6, 5))
    sns.heatmap(avg_cm, annot=True, fmt=".1f", cmap="Blues", xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - SciCite Test Set (averaged over 3 seeds)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/confusion_matrix.png", dpi=150)
    print(f"\nSaved confusion matrix to {RESULTS_DIR}/confusion_matrix.png")


if __name__ == "__main__":
    main()