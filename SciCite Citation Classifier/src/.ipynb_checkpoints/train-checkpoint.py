"""
Fine-tune DistilBERT on SciCite citation intent classification.

Runs 3 experiments with different learning rates and batch sizes, logs
everything to MLflow so the runs can be compared side by side, the same
way the galaxy classifier runs were tracked.
"""

import numpy as np
import mlflow
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)

MODEL_NAME = "distilbert-base-uncased"
DATA_DIR = "data/tokenized"
NUM_LABELS = 3
OUTPUT_DIR = "models"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}


class MLflowEpochLogger(TrainerCallback):
    """Logs train loss, val loss, and val accuracy to MLflow after each epoch.

    The Trainer calls on_log separately for the training step and for the
    eval step, so we just check which keys are present each time and log
    whatever is there.
    """

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        step = int(state.epoch) if state.epoch is not None else state.global_step
        for key in ["loss", "eval_loss", "eval_accuracy"]:
            if key in logs:
                mlflow.log_metric(key, logs[key], step=step)


def run_experiment(run_name, learning_rate, batch_size, num_epochs=3):
    print(f"\n=== Running experiment: {run_name} (lr={learning_rate}, batch_size={batch_size}) ===")

    dataset = load_from_disk(DATA_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
    model.to(device)

    training_args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/{run_name}",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_epochs,
        eval_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="no",  # no need for checkpoints every epoch, we save the final model ourselves
        report_to="none",  # logging to mlflow manually below, don't double up
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=compute_metrics,
        callbacks=[MLflowEpochLogger()],
    )

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "model": MODEL_NAME,
        })

        trainer.train()

        eval_results = trainer.evaluate()
        mlflow.log_metric("final_val_accuracy", eval_results["eval_accuracy"])

        # save so we can pick the best run later for evaluation and deployment
        trainer.save_model(f"{OUTPUT_DIR}/{run_name}/final")

    return eval_results["eval_accuracy"]


def main():
    mlflow.set_experiment("scicite-distilbert")

    # 3 runs varying learning rate and batch size, the two hyperparameters
    # that usually move the needle most for fine-tuning a small transformer
    experiments = [
        {"run_name": "lr2e-5_bs16", "learning_rate": 2e-5, "batch_size": 16},
        {"run_name": "lr5e-5_bs16", "learning_rate": 5e-5, "batch_size": 16},
        {"run_name": "lr2e-5_bs32", "learning_rate": 2e-5, "batch_size": 32},
    ]

    results = {}
    for exp in experiments:
        acc = run_experiment(**exp)
        results[exp["run_name"]] = acc

    print("\n=== Summary ===")
    for name, acc in results.items():
        print(f"{name}: val accuracy = {acc:.4f}")

    best_run = max(results, key=results.get)
    print(f"\nBest run: {best_run} with val accuracy {results[best_run]:.4f}")
    print("Run 'mlflow ui' in your terminal to compare all 3 runs visually.")


if __name__ == "__main__":
    main()